/**
 * feature_extractor.cpp
 * ----------------------
 * HLS kernel: FAST corner detection + ORB descriptor computation.
 *
 * Pipeline stages:
 *   1. Sliding-window Gaussian blur (3x3, BRAM line buffer)
 *   2. FAST-9 corner score at each pixel (16-pixel Bresenham circle)
 *   3. Non-maximum suppression in 7x7 window
 *   4. Orientation via intensity centroid (patch moments)
 *   5. ORB descriptor via steered BRIEF bit-pairs
 *
 * Interfaces:
 *   - image_in  : AXI-Stream of grayscale pixels, row-major
 *   - kp_out    : array of KeyPoint (up to MAX_FEATURES)
 *   - desc_out  : array of descriptor_t (one per keypoint)
 *   - n_kp      : number of valid keypoints found
 *
 * Target: Vitis HLS, Xilinx UltraScale+ / Zynq
 */

#include "../include/slam_types.h"

// ORB BRIEF pattern: 256 bit-pairs (x0,y0,x1,y1) sampled at compile time.
// These are the standard ORB-256 learned bit-pair offsets (subset).
static const ap_int<5> BRIEF_PATTERN[256][4] = {
    #include "orb_pattern.h"
};

// ---------------------------------------------------------------------------
// Stage 1: 3×3 Gaussian smooth (approximated as box filter for area-efficiency)
// ---------------------------------------------------------------------------
static void gaussian_blur(
    const upixel_t img[IMG_HEIGHT][IMG_WIDTH],
          upixel_t out[IMG_HEIGHT][IMG_WIDTH])
{
    // Line buffers — synthesize to BRAM
    static upixel_t lb0[IMG_WIDTH], lb1[IMG_WIDTH];
    #pragma HLS ARRAY_PARTITION variable=lb0 cyclic factor=4
    #pragma HLS ARRAY_PARTITION variable=lb1 cyclic factor=4

    // 3x3 window registers
    upixel_t win[3][3];
    #pragma HLS ARRAY_PARTITION variable=win complete

blur_rows:
    for (int r = 0; r < IMG_HEIGHT; r++) {
    blur_cols:
        for (int c = 0; c < IMG_WIDTH; c++) {
            #pragma HLS PIPELINE II=1

            // Shift window
            win[0][0] = win[0][1]; win[0][1] = win[0][2];
            win[1][0] = win[1][1]; win[1][1] = win[1][2];
            win[2][0] = win[2][1]; win[2][1] = win[2][2];

            // Load new column into window
            win[0][2] = lb0[c];
            win[1][2] = lb1[c];
            win[2][2] = img[r][c];

            // Update line buffers
            lb0[c] = lb1[c];
            lb1[c] = img[r][c];

            // Box filter sum (shift right by 4 ≈ /16 for uniform weights;
            // real Gaussian: [1,2,1]⊗[1,2,1] = sum×16)
            ap_uint<12> sum =
                (ap_uint<12>)win[0][0] + (ap_uint<12>)win[0][1]*2 + (ap_uint<12>)win[0][2] +
                (ap_uint<12>)win[1][0]*2 + (ap_uint<12>)win[1][1]*4 + (ap_uint<12>)win[1][2]*2 +
                (ap_uint<12>)win[2][0] + (ap_uint<12>)win[2][1]*2 + (ap_uint<12>)win[2][2];

            // Skip border pixels
            if (r < 1 || c < 1 || r >= IMG_HEIGHT-1 || c >= IMG_WIDTH-1)
                out[r][c] = img[r][c];
            else
                out[r][c] = (upixel_t)(sum >> 4);
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 2: FAST-9 corner response
// Precomputed Bresenham circle offsets for radius=3
// ---------------------------------------------------------------------------
static const ap_int<4> CIRCLE_DX[16] = { 0, 1, 2, 3, 3, 3, 2, 1, 0,-1,-2,-3,-3,-3,-2,-1};
static const ap_int<4> CIRCLE_DY[16] = {-3,-3,-2,-1, 0, 1, 2, 3, 3, 3, 2, 1, 0,-1,-2,-3};

static upixel_t fast_score(
    const upixel_t img[IMG_HEIGHT][IMG_WIDTH],
    int r, int c)
{
    #pragma HLS INLINE
    upixel_t center = img[r][c];
    int brighter = 0, darker = 0;
    upixel_t score = 0;

    // Test 16 pixels on Bresenham circle
fast_circle:
    for (int i = 0; i < 16; i++) {
        #pragma HLS UNROLL
        int nr = r + (int)CIRCLE_DY[i];
        int nc = c + (int)CIRCLE_DX[i];
        if (nr < 0 || nr >= IMG_HEIGHT || nc < 0 || nc >= IMG_WIDTH) continue;

        upixel_t p = img[nr][nc];
        if (p > center + FAST_THRESHOLD) brighter++;
        else if (p < center - FAST_THRESHOLD) darker++;
    }

    int consecutive = (brighter > darker) ? brighter : darker;
    if (consecutive >= 9)
        score = (upixel_t)((brighter > darker) ? brighter : darker);
    return score;
}

// ---------------------------------------------------------------------------
// Stage 3: Compute FAST scores for whole image
// ---------------------------------------------------------------------------
static void compute_fast_scores(
    const upixel_t img[IMG_HEIGHT][IMG_WIDTH],
          upixel_t scores[IMG_HEIGHT][IMG_WIDTH])
{
fast_r:
    for (int r = 3; r < IMG_HEIGHT - 3; r++) {
    fast_c:
        for (int c = 3; c < IMG_WIDTH - 3; c++) {
            #pragma HLS PIPELINE II=1
            scores[r][c] = fast_score(img, r, c);
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 4: Non-maximum suppression in 7x7 window
// ---------------------------------------------------------------------------
static int nms_and_select(
    const upixel_t scores[IMG_HEIGHT][IMG_WIDTH],
          KeyPoint kp_out[MAX_FEATURES])
{
    int count = 0;
nms_r:
    for (int r = 7; r < IMG_HEIGHT - 7 && count < MAX_FEATURES; r++) {
    nms_c:
        for (int c = 7; c < IMG_WIDTH - 7 && count < MAX_FEATURES; c++) {
            #pragma HLS PIPELINE II=1
            upixel_t s = scores[r][c];
            if (s == 0) continue;

            bool is_max = true;
        nms_check:
            for (int dr = -3; dr <= 3; dr++) {
                #pragma HLS UNROLL
                for (int dc = -3; dc <= 3; dc++) {
                    #pragma HLS UNROLL
                    if (dr == 0 && dc == 0) continue;
                    if (scores[r+dr][c+dc] >= s) { is_max = false; }
                }
            }

            if (is_max) {
                kp_out[count].x        = (ap_uint<11>)c;
                kp_out[count].y        = (ap_uint<10>)r;
                kp_out[count].response = s;
                kp_out[count].octave   = 0;
                kp_out[count].valid    = true;
                count++;
            }
        }
    }
    return count;
}

// ---------------------------------------------------------------------------
// Stage 5: ORB orientation — intensity centroid in patch
// ---------------------------------------------------------------------------
static fixed_t compute_orientation(
    const upixel_t img[IMG_HEIGHT][IMG_WIDTH],
    int r, int c)
{
    #pragma HLS INLINE
    fixed_wide m10 = 0, m01 = 0;
    const int HALF = ORB_PATCH_SIZE / 2;

orient_r:
    for (int dr = -HALF; dr <= HALF; dr++) {
        #pragma HLS UNROLL factor=4
    orient_c:
        for (int dc = -HALF; dc <= HALF; dc++) {
            #pragma HLS UNROLL factor=4
            int nr = r + dr, nc = c + dc;
            if (nr < 0 || nr >= IMG_HEIGHT || nc < 0 || nc >= IMG_WIDTH) continue;
            upixel_t p = img[nr][nc];
            m10 += p * dc;
            m01 += p * dr;
        }
    }
    // atan2 approximation using CORDIC-style lookup
    return (fixed_t)hls::atan2((float)m01, (float)m10);
}

// ---------------------------------------------------------------------------
// Stage 6: Steered BRIEF descriptor computation
// ---------------------------------------------------------------------------
static descriptor_t compute_orb_descriptor(
    const upixel_t img[IMG_HEIGHT][IMG_WIDTH],
    int r, int c, fixed_t angle)
{
    #pragma HLS INLINE
    descriptor_t desc = 0;

    float cos_a = hls::cos((float)angle);
    float sin_a = hls::sin((float)angle);

desc_bits:
    for (int i = 0; i < DESC_BITS; i++) {
        #pragma HLS UNROLL factor=16
        // Rotate bit-pair pattern by orientation
        int x0 = (int)(cos_a * BRIEF_PATTERN[i][0] - sin_a * BRIEF_PATTERN[i][1]);
        int y0 = (int)(sin_a * BRIEF_PATTERN[i][0] + cos_a * BRIEF_PATTERN[i][1]);
        int x1 = (int)(cos_a * BRIEF_PATTERN[i][2] - sin_a * BRIEF_PATTERN[i][3]);
        int y1 = (int)(sin_a * BRIEF_PATTERN[i][2] + cos_a * BRIEF_PATTERN[i][3]);

        int r0 = r + y0, c0 = c + x0;
        int r1 = r + y1, c1 = c + x1;

        // Clamp to image bounds
        r0 = (r0 < 0) ? 0 : (r0 >= IMG_HEIGHT ? IMG_HEIGHT-1 : r0);
        c0 = (c0 < 0) ? 0 : (c0 >= IMG_WIDTH  ? IMG_WIDTH-1  : c0);
        r1 = (r1 < 0) ? 0 : (r1 >= IMG_HEIGHT ? IMG_HEIGHT-1 : r1);
        c1 = (c1 < 0) ? 0 : (c1 >= IMG_WIDTH  ? IMG_WIDTH-1  : c1);

        if (img[r0][c0] < img[r1][c1])
            desc[i] = 1;
    }
    return desc;
}

// ---------------------------------------------------------------------------
// Top-level feature extraction kernel
// ---------------------------------------------------------------------------
void feature_extractor(
    const upixel_t   image_in[IMG_HEIGHT][IMG_WIDTH],
          KeyPoint   kp_out[MAX_FEATURES],
          descriptor_t desc_out[MAX_FEATURES],
          ap_uint<10> *n_kp)
{
    #pragma HLS INTERFACE m_axi     port=image_in  bundle=gmem0 depth=IMG_PIXELS
    #pragma HLS INTERFACE m_axi     port=kp_out    bundle=gmem1 depth=MAX_FEATURES
    #pragma HLS INTERFACE m_axi     port=desc_out  bundle=gmem2 depth=MAX_FEATURES
    #pragma HLS INTERFACE s_axilite port=n_kp
    #pragma HLS INTERFACE s_axilite port=return

    // On-chip buffers
    static upixel_t blurred[IMG_HEIGHT][IMG_WIDTH];
    static upixel_t scores[IMG_HEIGHT][IMG_WIDTH];
    static KeyPoint kp_local[MAX_FEATURES];
    #pragma HLS ARRAY_PARTITION variable=blurred  cyclic factor=8 dim=2
    #pragma HLS ARRAY_PARTITION variable=scores   cyclic factor=8 dim=2
    #pragma HLS ARRAY_PARTITION variable=kp_local complete

    // Stage 1: smooth
    gaussian_blur(image_in, blurred);

    // Stage 2: FAST scores
    compute_fast_scores(blurred, scores);

    // Stage 3: NMS + keypoint selection
    int n = nms_and_select(scores, kp_local);

    // Stage 4+5: orientation + descriptor for each keypoint
desc_loop:
    for (int i = 0; i < n; i++) {
        #pragma HLS PIPELINE II=4
        int r = (int)kp_local[i].y;
        int c = (int)kp_local[i].x;
        fixed_t ang = compute_orientation(blurred, r, c);
        desc_out[i] = compute_orb_descriptor(blurred, r, c, ang);
        kp_out[i]   = kp_local[i];
    }

    *n_kp = (ap_uint<10>)n;
}
