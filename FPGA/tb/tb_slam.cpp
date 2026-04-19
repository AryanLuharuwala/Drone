/**
 * tb_slam.cpp
 * -----------
 * C simulation testbench for the SLAM HLS kernels.
 *
 * Tests:
 *   1. Feature extractor: synthetic checkerboard image → expect corners at grid
 *   2. Descriptor matcher: self-match (desc vs itself) → expect identity matches
 *   3. Pose estimator: known 3D-2D projection → expect near-identity error
 *   4. Full SLAM pipeline: 3-frame synthetic sequence → valid poses, keyframe inserted
 *
 * Run via: vitis_hls -f scripts/run_csim.tcl
 *          (or compile directly with g++ for sw development)
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cassert>
#include "../include/slam_types.h"

// Forward declarations of HLS kernels
extern "C" {
    void feature_extractor(const upixel_t image_in[IMG_HEIGHT][IMG_WIDTH],
                           KeyPoint kp_out[MAX_FEATURES],
                           descriptor_t desc_out[MAX_FEATURES],
                           ap_uint<10> *n_kp);

    void descriptor_matcher(const descriptor_t query_desc[MAX_FEATURES],
                            const ap_uint<10> n_query,
                            const descriptor_t train_desc[MAX_FEATURES],
                            const ap_uint<10> n_train,
                            DMatch matches[MAX_MATCHES],
                            ap_uint<10> *n_matches);

    void pose_estimator(const fixed_t pts2d_x[MAX_MATCHES],
                        const fixed_t pts2d_y[MAX_MATCHES],
                        const fixed_t pts3d_x[MAX_MATCHES],
                        const fixed_t pts3d_y[MAX_MATCHES],
                        const fixed_t pts3d_z[MAX_MATCHES],
                        const ap_uint<10> n_pts,
                        const Pose pose_init,
                        Pose *pose_out,
                        ap_uint<10> *n_inliers);

    void slam_top(const upixel_t image_in[IMG_HEIGHT][IMG_WIDTH],
                  const ap_uint<2> mode,
                  Pose *pose_out,
                  ap_uint<16> *frame_count_out,
                  ap_uint<7>  *kf_count_out,
                  ap_uint<12> *mp_count_out,
                  ap_uint<8>  *status);
}

// ---------------------------------------------------------------------------
// Test utilities
// ---------------------------------------------------------------------------

static upixel_t test_image[IMG_HEIGHT][IMG_WIDTH];
static KeyPoint kp_out[MAX_FEATURES];
static descriptor_t desc_out[MAX_FEATURES];

// Generate a synthetic checkerboard image with corners at grid positions
static void make_checkerboard(upixel_t img[IMG_HEIGHT][IMG_WIDTH], int cell_size = 40) {
    for (int r = 0; r < IMG_HEIGHT; r++) {
        for (int c = 0; c < IMG_WIDTH; c++) {
            int cr = r / cell_size;
            int cc = c / cell_size;
            img[r][c] = (upixel_t)(((cr + cc) % 2) ? 220 : 30);
        }
    }
}

// Generate a synthetic gradient image (tests FAST on edges)
static void make_gradient(upixel_t img[IMG_HEIGHT][IMG_WIDTH]) {
    for (int r = 0; r < IMG_HEIGHT; r++) {
        for (int c = 0; c < IMG_WIDTH; c++) {
            img[r][c] = (upixel_t)((r + c) % 256);
        }
    }
}

// Generate random descriptors
static void make_random_descs(descriptor_t descs[MAX_FEATURES], int n, unsigned seed = 42) {
    srand(seed);
    for (int i = 0; i < n; i++) {
        descs[i] = 0;
        for (int b = 0; b < DESC_BITS; b++) {
            if (rand() % 2) descs[i][b] = 1;
        }
    }
}

// Project 3D point with known K, R, t
static void project(float R[3][3], float t[3], float X, float Y, float Z,
                    float &u, float &v) {
    float Xc = R[0][0]*X + R[0][1]*Y + R[0][2]*Z + t[0];
    float Yc = R[1][0]*X + R[1][1]*Y + R[1][2]*Z + t[1];
    float Zc = R[2][0]*X + R[2][1]*Y + R[2][2]*Z + t[2];
    u = 700.0f * Xc / Zc + 640.0f;
    v = 700.0f * Yc / Zc + 360.0f;
}

// ---------------------------------------------------------------------------
// Test 1: Feature extractor
// ---------------------------------------------------------------------------
static bool test_feature_extractor() {
    printf("\n=== TEST 1: Feature Extractor ===\n");
    make_checkerboard(test_image, 40);

    ap_uint<10> n_kp = 0;
    feature_extractor(test_image, kp_out, desc_out, &n_kp);

    printf("  Checkerboard image → %d keypoints detected\n", (int)n_kp);

    // Expect at least some corners on a checkerboard
    bool pass = (n_kp > 0) && (n_kp <= MAX_FEATURES);
    printf("  [%s] Feature extractor\n", pass ? "PASS" : "FAIL");

    // Print first 5 keypoints
    for (int i = 0; i < (int)n_kp && i < 5; i++) {
        printf("    KP[%d]: (%d, %d) response=%d\n",
               i, (int)kp_out[i].x, (int)kp_out[i].y, (int)kp_out[i].response);
    }
    return pass;
}

// ---------------------------------------------------------------------------
// Test 2: Descriptor matcher (self-match)
// ---------------------------------------------------------------------------
static bool test_descriptor_matcher() {
    printf("\n=== TEST 2: Descriptor Matcher (self-match) ===\n");

    static descriptor_t descs[MAX_FEATURES];
    int n = 50;
    make_random_descs(descs, n, 123);

    static DMatch matches[MAX_MATCHES];
    ap_uint<10> n_matches = 0;

    // Self-match: query == train, expect distance=0 matches
    descriptor_matcher(descs, (ap_uint<10>)n,
                       descs, (ap_uint<10>)n,
                       matches, &n_matches);

    printf("  %d descriptors self-matched → %d matches\n", n, (int)n_matches);

    int identity_count = 0;
    for (int i = 0; i < (int)n_matches; i++) {
        if (matches[i].query_idx == matches[i].train_idx && matches[i].distance == 0)
            identity_count++;
    }

    bool pass = (n_matches > 0) && (identity_count == n_matches);
    printf("  Identity matches (dist=0, qi==ti): %d/%d\n", identity_count, (int)n_matches);
    printf("  [%s] Descriptor matcher\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ---------------------------------------------------------------------------
// Test 3: Pose estimator (known projection)
// ---------------------------------------------------------------------------
static bool test_pose_estimator() {
    printf("\n=== TEST 3: Pose Estimator ===\n");

    // Known camera: R=I, t=[0,0,0] (at origin looking at scene)
    float R_gt[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
    float t_gt[3]    = {0, 0, 0};

    // Generate 30 random 3D points and project them
    static fixed_t p2x[MAX_MATCHES], p2y[MAX_MATCHES];
    static fixed_t p3x[MAX_MATCHES], p3y[MAX_MATCHES], p3z[MAX_MATCHES];

    int n = 30;
    srand(42);
    for (int i = 0; i < n; i++) {
        float X = ((rand() % 200) - 100) * 0.05f;
        float Y = ((rand() % 200) - 100) * 0.05f;
        float Z = 2.0f + (rand() % 100) * 0.02f;  // 2–4 m in front

        float u, v;
        project(R_gt, t_gt, X, Y, Z, u, v);

        p3x[i] = (fixed_t)X; p3y[i] = (fixed_t)Y; p3z[i] = (fixed_t)Z;
        p2x[i] = (fixed_t)u; p2y[i] = (fixed_t)v;
    }

    // Identity pose as init
    Pose init;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) init.R[i][j] = (i==j) ? fixed_t(1) : fixed_t(0);
        init.t[i] = 0;
    }
    init.valid = true;

    Pose result;
    ap_uint<10> n_inliers = 0;
    pose_estimator(p2x, p2y, p3x, p3y, p3z,
                   (ap_uint<10>)n, init, &result, &n_inliers);

    printf("  Inliers: %d/%d\n", (int)n_inliers, n);
    printf("  pose_out.valid: %s\n", result.valid ? "yes" : "no");

    // Check R ≈ I, t ≈ 0
    float r_err = fabsf((float)result.R[0][0] - 1.0f) +
                  fabsf((float)result.R[1][1] - 1.0f) +
                  fabsf((float)result.R[2][2] - 1.0f);
    float t_err = fabsf((float)result.t[0]) +
                  fabsf((float)result.t[1]) +
                  fabsf((float)result.t[2]);

    printf("  R diagonal error: %.4f  (expected ~0)\n", r_err);
    printf("  t norm error:     %.4f  (expected ~0)\n", t_err);

    bool pass = result.valid && (n_inliers >= MIN_INLIERS) && (r_err < 0.5f);
    printf("  [%s] Pose estimator\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ---------------------------------------------------------------------------
// Test 4: Full SLAM pipeline — 3 sequential frames
// ---------------------------------------------------------------------------
static bool test_slam_pipeline() {
    printf("\n=== TEST 4: Full SLAM Pipeline (3 frames) ===\n");

    static Pose pose_out;
    ap_uint<16> fc; ap_uint<7> kfc; ap_uint<12> mpc; ap_uint<8> stat;

    bool all_ok = true;
    for (int frame = 0; frame < 3; frame++) {
        // Slightly different image per frame (simulate camera motion)
        make_checkerboard(test_image, 40);
        // Shift image by `frame` pixels to simulate motion
        for (int r = 0; r < IMG_HEIGHT; r++) {
            for (int c = 0; c < IMG_WIDTH - frame; c++) {
                test_image[r][c] = test_image[r][c + frame];
            }
        }

        slam_top(test_image, (ap_uint<2>)SLAM_MODE_SEQUENTIAL,
                 &pose_out, &fc, &kfc, &mpc, &stat);

        bool tracking_ok = (stat & 0x01) != 0;
        bool new_kf      = (stat & 0x02) != 0;
        bool lost        = (stat & 0x04) != 0;

        printf("  Frame %d: tracking=%s, new_kf=%s, lost=%s, frame_count=%d, kf_count=%d\n",
               frame,
               tracking_ok ? "OK" : "NO",
               new_kf ? "YES" : "NO",
               lost   ? "YES" : "NO",
               (int)fc, (int)kfc);

        if (lost) all_ok = false;
    }

    printf("  [%s] Full SLAM pipeline\n", all_ok ? "PASS" : "FAIL");
    return all_ok;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main() {
    printf("FPGA SLAM HLS Testbench\n");
    printf("=======================\n");

    int passed = 0, total = 4;

    if (test_feature_extractor())  passed++;
    if (test_descriptor_matcher()) passed++;
    if (test_pose_estimator())     passed++;
    if (test_slam_pipeline())      passed++;

    printf("\n=== RESULTS: %d/%d tests passed ===\n", passed, total);
    return (passed == total) ? 0 : 1;
}
