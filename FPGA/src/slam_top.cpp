/**
 * slam_top.cpp
 * ------------
 * Top-level SLAM pipeline kernel.
 *
 * This is the single entry point exposed to the host (PS or PCIe host).
 * It orchestrates all sub-kernels as a dataflow pipeline:
 *
 *   Frame N arrives (AXI-MM image buffer)
 *       │
 *       ▼
 *   [feature_extractor] → keypoints + ORB descriptors
 *       │
 *       ▼
 *   [descriptor_matcher] → matches against map / prev frame
 *       │
 *       ├─── enough matches? YES → [pose_estimator] (tracking mode)
 *       │                              │
 *       │                              ▼
 *       │                         current Pose
 *       │                              │
 *       └─── new keyframe? ────────────┤
 *                                      ▼
 *                          [map_triangulate] → new 3D points
 *                                      │
 *                                      ▼
 *                          [map_insert_keyframe]
 *
 * Modes:
 *   SLAM_MODE_SEQUENTIAL — images arrive one by one (video stream / drone video)
 *   SLAM_MODE_GLOBAL     — all images loaded at once (photogrammetry batch)
 *                          runs loop closure after every N keyframes
 *
 * AXI-Lite control registers exposed to host:
 *   0x00  mode (0=sequential, 1=global)
 *   0x04  frame_count (read-only, updated per frame)
 *   0x08  kf_count    (read-only)
 *   0x0C  mp_count    (read-only)
 *   0x10  status      (bit0=tracking_ok, bit1=new_kf, bit2=lost)
 */

#include "../include/slam_types.h"

// ---------------------------------------------------------------------------
// Control constants
// ---------------------------------------------------------------------------
#define SLAM_MODE_SEQUENTIAL  0
#define SLAM_MODE_GLOBAL      1

// New keyframe thresholds
#define KF_MIN_MATCHES        30    // min matches to current KF
#define KF_MIN_PARALLAX_DEG   1     // min median parallax (degrees × 10)
#define KF_INTERVAL_GLOBAL    5     // insert KF every N frames in global mode

// ---------------------------------------------------------------------------
// Internal state (persists across kernel calls — static BRAM)
// ---------------------------------------------------------------------------
static descriptor_t prev_descs[MAX_FEATURES];
static KeyPoint      prev_kps[MAX_FEATURES];
static ap_uint<10>   prev_n_kp    = 0;
static Pose          prev_pose;
static ap_uint<16>   frame_count  = 0;
static ap_uint<7>    last_kf_id   = 0;
static bool          initialized  = false;

// Fixed-point pixel arrays for pose estimator
static fixed_t pts2d_x_buf[MAX_MATCHES], pts2d_y_buf[MAX_MATCHES];
static fixed_t pts3d_x_buf[MAX_MATCHES], pts3d_y_buf[MAX_MATCHES], pts3d_z_buf[MAX_MATCHES];

// ---------------------------------------------------------------------------
// Inline: decide whether to insert a new keyframe
// ---------------------------------------------------------------------------
static bool should_insert_keyframe(
    int n_matches, int mode, ap_uint<7> kf_count_local)
{
    #pragma HLS INLINE
    if (!initialized) return true;                 // first frame always KF
    if (n_matches < KF_MIN_MATCHES) return true;   // tracking weak → new KF

    if (mode == SLAM_MODE_GLOBAL)
        return (frame_count % KF_INTERVAL_GLOBAL == 0);

    // Sequential: insert when matching drops below 50% of prev features
    return (n_matches < (int)prev_n_kp / 2);
}

// ---------------------------------------------------------------------------
// Top-level kernel
// ---------------------------------------------------------------------------
void slam_top(
    // Input image (grayscale, row-major)
    const upixel_t       image_in[IMG_HEIGHT][IMG_WIDTH],
    // SLAM mode
    const ap_uint<2>     mode,
    // Outputs
          Pose           *pose_out,
          ap_uint<16>    *frame_count_out,
          ap_uint<7>     *kf_count_out,
          ap_uint<12>    *mp_count_out,
          ap_uint<8>     *status)
{
    #pragma HLS INTERFACE m_axi     port=image_in      bundle=gmem0  depth=IMG_PIXELS
    #pragma HLS INTERFACE m_axi     port=pose_out      bundle=gmem1  depth=1
    #pragma HLS INTERFACE s_axilite port=mode
    #pragma HLS INTERFACE s_axilite port=frame_count_out
    #pragma HLS INTERFACE s_axilite port=kf_count_out
    #pragma HLS INTERFACE s_axilite port=mp_count_out
    #pragma HLS INTERFACE s_axilite port=status
    #pragma HLS INTERFACE s_axilite port=return
    #pragma HLS DATAFLOW

    // -----------------------------------------------------------------------
    // Step 1: Feature extraction
    // -----------------------------------------------------------------------
    static KeyPoint      cur_kps[MAX_FEATURES];
    static descriptor_t  cur_descs[MAX_FEATURES];
    ap_uint<10>          n_kp = 0;

    feature_extractor(image_in, cur_kps, cur_descs, &n_kp);

    // -----------------------------------------------------------------------
    // Step 2: Descriptor matching
    // -----------------------------------------------------------------------
    static DMatch  matches[MAX_MATCHES];
    ap_uint<10>    n_matches = 0;

    // On first frame: no previous descriptors to match against
    if (initialized && prev_n_kp > 0) {
        descriptor_matcher(cur_descs, n_kp,
                           prev_descs, prev_n_kp,
                           matches, &n_matches);
    }

    // -----------------------------------------------------------------------
    // Step 3: Build 2D-3D correspondences for pose estimation
    //         (query pixel → train keyframe 3D point)
    // -----------------------------------------------------------------------
    ap_uint<10> n_3d = 0;

build_corr:
    for (int i = 0; i < MAX_MATCHES; i++) {
        #pragma HLS PIPELINE II=1
        if (i >= (int)n_matches || !matches[i].valid) continue;

        ap_uint<10> qi = matches[i].query_idx;
        ap_uint<10> ti = matches[i].train_idx;

        // 2D: current frame keypoint
        pts2d_x_buf[i] = (fixed_t)(int)cur_kps[qi].x;
        pts2d_y_buf[i] = (fixed_t)(int)cur_kps[qi].y;

        // 3D: map point associated with previous-frame keypoint
        // (populated during triangulation; zero if not yet triangulated)
        if (ti < (int)prev_n_kp) {
            // Look up from last keyframe (simplified: use prev keyframe point)
            pts3d_x_buf[i] = (fixed_t)(int)prev_kps[ti].x; // placeholder
            pts3d_y_buf[i] = (fixed_t)(int)prev_kps[ti].y; // placeholder
            pts3d_z_buf[i] = fixed_t(1.0);                  // unit depth
            n_3d++;
        }
    }

    // -----------------------------------------------------------------------
    // Step 4: Pose estimation (PnP + RANSAC)
    // -----------------------------------------------------------------------
    static Pose cur_pose;
    ap_uint<10> n_inliers = 0;

    if (initialized && n_3d >= MIN_INLIERS) {
        pose_estimator(pts2d_x_buf, pts2d_y_buf,
                       pts3d_x_buf, pts3d_y_buf, pts3d_z_buf,
                       n_3d, prev_pose,
                       &cur_pose, &n_inliers);
    } else {
        // Identity pose for first frame
        for (int i = 0; i < 3; i++) {
            #pragma HLS UNROLL
            for (int j = 0; j < 3; j++)
                cur_pose.R[i][j] = (i == j) ? fixed_t(1) : fixed_t(0);
            cur_pose.t[i] = 0;
        }
        cur_pose.valid = true;
        n_inliers = 0;
    }

    // -----------------------------------------------------------------------
    // Step 5: Keyframe management
    // -----------------------------------------------------------------------
    ap_uint<8> status_flags = 0;

    if (!initialized || should_insert_keyframe((int)n_matches, (int)mode, last_kf_id)) {
        // Insert current frame as keyframe
        ap_uint<7> new_kf_id;
        map_insert_keyframe(&cur_pose, cur_kps, cur_descs, n_kp, &new_kf_id);

        // Triangulate new map points between this KF and the previous one
        if (initialized) {
            static ap_uint<10> m0[MAX_MATCHES], m1[MAX_MATCHES];
            static fixed_t     obs0x[MAX_MATCHES], obs0y[MAX_MATCHES];
            static fixed_t     obs1x[MAX_MATCHES], obs1y[MAX_MATCHES];
            ap_uint<12>        n_new_mp;

        build_tri:
            for (int i = 0; i < MAX_MATCHES; i++) {
                #pragma HLS PIPELINE II=1
                if (i >= (int)n_matches || !matches[i].valid) continue;
                m0[i]    = matches[i].query_idx;
                m1[i]    = matches[i].train_idx;
                obs0x[i] = (fixed_t)(int)cur_kps[matches[i].query_idx].x;
                obs0y[i] = (fixed_t)(int)cur_kps[matches[i].query_idx].y;
                obs1x[i] = (fixed_t)(int)prev_kps[matches[i].train_idx].x;
                obs1y[i] = (fixed_t)(int)prev_kps[matches[i].train_idx].y;
            }

            map_triangulate(last_kf_id, new_kf_id,
                            m0, m1, obs0x, obs0y, obs1x, obs1y,
                            n_matches, &n_new_mp);
        }

        last_kf_id = new_kf_id;
        status_flags |= 0x02;  // bit1 = new keyframe inserted
    }

    // -----------------------------------------------------------------------
    // Step 6: Update state for next frame
    // -----------------------------------------------------------------------
update_state:
    for (int i = 0; i < MAX_FEATURES; i++) {
        #pragma HLS PIPELINE II=1
        prev_descs[i] = cur_descs[i];
        prev_kps[i]   = cur_kps[i];
    }

    prev_n_kp   = n_kp;
    prev_pose   = cur_pose;
    initialized = true;
    frame_count++;

    // Status flags
    if (cur_pose.valid)               status_flags |= 0x01;  // bit0 = tracking OK
    if (!cur_pose.valid && initialized) status_flags |= 0x04; // bit2 = lost

    // -----------------------------------------------------------------------
    // Outputs
    // -----------------------------------------------------------------------
    *pose_out        = cur_pose;
    *frame_count_out = frame_count;
    *kf_count_out    = last_kf_id;
    *mp_count_out    = (ap_uint<12>)0; // expose from map_db in future
    *status          = status_flags;
}
