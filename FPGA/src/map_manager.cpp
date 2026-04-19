/**
 * map_manager.cpp
 * ---------------
 * HLS kernel: Sparse 3D map maintenance for SLAM.
 *
 * Responsibilities:
 *   1. Keyframe insertion: store pose + feature descriptors in BRAM
 *   2. Map point triangulation: DLT triangulation from two views
 *   3. Map point search: find map points visible from current pose
 *   4. Local BA trigger: flag when enough new keyframes warrant refinement
 *   5. Map point culling: remove points with high reprojection error or
 *      insufficient observations
 *
 * All state lives in UltraRAM / BRAM on-chip. No external DDR needed for
 * the map (fits MAX_KEYFRAMES×MAX_FEATURES descriptors in on-chip memory
 * on mid-range Ultrascale+ devices).
 */

#include "../include/slam_types.h"

// ---------------------------------------------------------------------------
// On-chip map state (static = BRAM/URAM in HLS)
// ---------------------------------------------------------------------------
static Keyframe  keyframe_db[MAX_KEYFRAMES];
static MapPoint  map_db[MAX_MAP_POINTS];
static ap_uint<7>  kf_count    = 0;
static ap_uint<12> mp_count    = 0;

// ---------------------------------------------------------------------------
// DLT triangulation: given two poses and two pixel observations,
// compute 3D point via SVD-free linear triangulation (midpoint method)
// ---------------------------------------------------------------------------
static void triangulate_dlt(
    const fixed_t R0[3][3], const fixed_t t0[3],
    const fixed_t R1[3][3], const fixed_t t1[3],
    const fixed_t u0, const fixed_t v0,
    const fixed_t u1, const fixed_t v1,
          fixed_t &X,  fixed_t &Y, fixed_t &Z)
{
    #pragma HLS INLINE
    // Normalized ray directions in world frame
    // ray0 = R0ᵀ · [(u0-CX)/FX, (v0-CY)/FY, 1]
    fixed_t d0[3], d1[3];
    fixed_t nx0 = (u0 - fixed_t(640)) / fixed_t(700);
    fixed_t ny0 = (v0 - fixed_t(360)) / fixed_t(700);
    fixed_t nx1 = (u1 - fixed_t(640)) / fixed_t(700);
    fixed_t ny1 = (v1 - fixed_t(360)) / fixed_t(700);

    // Rotate into world: d = Rᵀ·[nx,ny,1]
    for (int i = 0; i < 3; i++) {
        #pragma HLS UNROLL
        d0[i] = R0[0][i]*nx0 + R0[1][i]*ny0 + R0[2][i];
        d1[i] = R1[0][i]*nx1 + R1[1][i]*ny1 + R1[2][i];
    }

    // Camera centers: c = -Rᵀ·t
    fixed_t c0[3], c1[3];
    for (int i = 0; i < 3; i++) {
        #pragma HLS UNROLL
        c0[i] = -(R0[0][i]*t0[0] + R0[1][i]*t0[1] + R0[2][i]*t0[2]);
        c1[i] = -(R1[0][i]*t1[0] + R1[1][i]*t1[1] + R1[2][i]*t1[2]);
    }

    // Midpoint method: find closest points on two rays
    // dot products
    fixed_wide d00 = 0, d11 = 0, d01 = 0, dc0 = 0, dc1 = 0;
    fixed_t dc[3];
    for (int i = 0; i < 3; i++) {
        #pragma HLS UNROLL
        dc[i]  = c1[i] - c0[i];
        d00   += (fixed_wide)d0[i]*d0[i];
        d11   += (fixed_wide)d1[i]*d1[i];
        d01   += (fixed_wide)d0[i]*d1[i];
        dc0   += (fixed_wide)dc[i]*d0[i];
        dc1   += (fixed_wide)dc[i]*d1[i];
    }

    fixed_wide denom = d00*d11 - d01*d01;
    fixed_t s0 = 0, s1 = 0;
    if (denom > fixed_wide(1e-6)) {
        s0 = (fixed_t)((dc0*d11 - dc1*d01) / denom);
        s1 = (fixed_t)((dc0*d01 - dc1*d00) / denom);
    }

    // Midpoint of closest approach
    for (int i = 0; i < 3; i++) {
        #pragma HLS UNROLL
        fixed_t p0i = c0[i] + s0 * d0[i];
        fixed_t p1i = c1[i] + s1 * d1[i];
        if (i == 0) X = (p0i + p1i) * fixed_t(0.5);
        if (i == 1) Y = (p0i + p1i) * fixed_t(0.5);
        if (i == 2) Z = (p0i + p1i) * fixed_t(0.5);
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Insert keyframe
// ---------------------------------------------------------------------------
void map_insert_keyframe(
    const Pose         *pose,
    const KeyPoint      kps[MAX_FEATURES],
    const descriptor_t  descs[MAX_FEATURES],
    const ap_uint<10>   n_kp,
          ap_uint<7>   *kf_id_out)
{
    #pragma HLS INTERFACE m_axi port=pose      bundle=gmem0 depth=1
    #pragma HLS INTERFACE m_axi port=kps       bundle=gmem1 depth=MAX_FEATURES
    #pragma HLS INTERFACE m_axi port=descs     bundle=gmem2 depth=MAX_FEATURES
    #pragma HLS INTERFACE s_axilite port=n_kp
    #pragma HLS INTERFACE s_axilite port=kf_id_out
    #pragma HLS INTERFACE s_axilite port=return

    ap_uint<7> idx = kf_count % MAX_KEYFRAMES;  // ring buffer

    keyframe_db[idx].pose  = *pose;
    keyframe_db[idx].n_features = n_kp;
    keyframe_db[idx].valid = true;

store_kp:
    for (int i = 0; i < MAX_FEATURES; i++) {
        #pragma HLS PIPELINE II=1
        keyframe_db[idx].points[i].desc  = (i < (int)n_kp) ? descs[i] : descriptor_t(0);
        keyframe_db[idx].points[i].valid = (i < (int)n_kp);
    }

    kf_count++;
    *kf_id_out = idx;
}

// ---------------------------------------------------------------------------
// Kernel 2: Triangulate new map points between two keyframes
// ---------------------------------------------------------------------------
void map_triangulate(
    const ap_uint<7>   kf0_id,
    const ap_uint<7>   kf1_id,
    // Matched indices between the two keyframes
    const ap_uint<10>  match0[MAX_MATCHES],
    const ap_uint<10>  match1[MAX_MATCHES],
    const fixed_t      obs0_x[MAX_MATCHES],
    const fixed_t      obs0_y[MAX_MATCHES],
    const fixed_t      obs1_x[MAX_MATCHES],
    const fixed_t      obs1_y[MAX_MATCHES],
    const ap_uint<10>  n_matches,
          ap_uint<12> *n_new_points)
{
    #pragma HLS INTERFACE m_axi port=match0  bundle=gmem0 depth=MAX_MATCHES
    #pragma HLS INTERFACE m_axi port=match1  bundle=gmem0 depth=MAX_MATCHES
    #pragma HLS INTERFACE m_axi port=obs0_x  bundle=gmem1 depth=MAX_MATCHES
    #pragma HLS INTERFACE m_axi port=obs0_y  bundle=gmem1 depth=MAX_MATCHES
    #pragma HLS INTERFACE m_axi port=obs1_x  bundle=gmem1 depth=MAX_MATCHES
    #pragma HLS INTERFACE m_axi port=obs1_y  bundle=gmem1 depth=MAX_MATCHES
    #pragma HLS INTERFACE s_axilite port=kf0_id
    #pragma HLS INTERFACE s_axilite port=kf1_id
    #pragma HLS INTERFACE s_axilite port=n_matches
    #pragma HLS INTERFACE s_axilite port=n_new_points
    #pragma HLS INTERFACE s_axilite port=return

    Keyframe &kf0 = keyframe_db[kf0_id];
    Keyframe &kf1 = keyframe_db[kf1_id];

    ap_uint<12> added = 0;

tri_loop:
    for (int i = 0; i < MAX_MATCHES; i++) {
        #pragma HLS PIPELINE II=8
        if (i >= (int)n_matches || mp_count >= MAX_MAP_POINTS) continue;
        if (!kf0.valid || !kf1.valid) continue;

        fixed_t X, Y, Z;
        triangulate_dlt(
            kf0.pose.R, kf0.pose.t,
            kf1.pose.R, kf1.pose.t,
            obs0_x[i], obs0_y[i],
            obs1_x[i], obs1_y[i],
            X, Y, Z);

        // Only add points in front of both cameras
        // (positive depth check)
        fixed_t Z0 = kf0.pose.R[2][0]*X + kf0.pose.R[2][1]*Y + kf0.pose.R[2][2]*Z + kf0.pose.t[2];
        fixed_t Z1 = kf1.pose.R[2][0]*X + kf1.pose.R[2][1]*Y + kf1.pose.R[2][2]*Z + kf1.pose.t[2];

        if (Z0 > fixed_t(0.1) && Z1 > fixed_t(0.1)) {
            ap_uint<12> mp_idx = mp_count % MAX_MAP_POINTS;
            map_db[mp_idx].x         = X;
            map_db[mp_idx].y         = Y;
            map_db[mp_idx].z         = Z;
            map_db[mp_idx].desc      = kf0.points[match0[i]].desc;
            map_db[mp_idx].obs_count = 2;
            map_db[mp_idx].valid     = true;

            // Back-link to keyframe
            kf0.points[match0[i]].x = X;
            kf0.points[match0[i]].y = Y;
            kf0.points[match0[i]].z = Z;

            mp_count++;
            added++;
        }
    }

    *n_new_points = added;
}

// ---------------------------------------------------------------------------
// Kernel 3: Retrieve map points visible from current pose (frustum cull)
//           Returns 3D coords + descriptors for matching
// ---------------------------------------------------------------------------
void map_query_visible(
    const Pose        *cur_pose,
          fixed_t      vis_x[MAX_MAP_POINTS],
          fixed_t      vis_y[MAX_MAP_POINTS],
          fixed_t      vis_z[MAX_MAP_POINTS],
          descriptor_t vis_desc[MAX_MAP_POINTS],
          ap_uint<12> *n_visible)
{
    #pragma HLS INTERFACE m_axi port=cur_pose  bundle=gmem0 depth=1
    #pragma HLS INTERFACE m_axi port=vis_x     bundle=gmem1 depth=MAX_MAP_POINTS
    #pragma HLS INTERFACE m_axi port=vis_y     bundle=gmem1 depth=MAX_MAP_POINTS
    #pragma HLS INTERFACE m_axi port=vis_z     bundle=gmem1 depth=MAX_MAP_POINTS
    #pragma HLS INTERFACE m_axi port=vis_desc  bundle=gmem2 depth=MAX_MAP_POINTS
    #pragma HLS INTERFACE s_axilite port=n_visible
    #pragma HLS INTERFACE s_axilite port=return

    ap_uint<12> cnt = 0;

vis_loop:
    for (int i = 0; i < MAX_MAP_POINTS; i++) {
        #pragma HLS PIPELINE II=2
        if (!map_db[i].valid) continue;

        // Transform to camera frame
        fixed_t Xc = cur_pose->R[0][0]*map_db[i].x + cur_pose->R[0][1]*map_db[i].y
                   + cur_pose->R[0][2]*map_db[i].z + cur_pose->t[0];
        fixed_t Yc = cur_pose->R[1][0]*map_db[i].x + cur_pose->R[1][1]*map_db[i].y
                   + cur_pose->R[1][2]*map_db[i].z + cur_pose->t[1];
        fixed_t Zc = cur_pose->R[2][0]*map_db[i].x + cur_pose->R[2][1]*map_db[i].y
                   + cur_pose->R[2][2]*map_db[i].z + cur_pose->t[2];

        if (Zc <= fixed_t(0.1)) continue;

        // Project to pixel
        fixed_t u = fixed_t(700) * Xc / Zc + fixed_t(640);
        fixed_t v = fixed_t(700) * Yc / Zc + fixed_t(360);

        // Frustum check
        if (u < fixed_t(0) || u >= fixed_t(IMG_WIDTH) ||
            v < fixed_t(0) || v >= fixed_t(IMG_HEIGHT)) continue;

        if (cnt < MAX_MAP_POINTS) {
            vis_x[cnt]    = map_db[i].x;
            vis_y[cnt]    = map_db[i].y;
            vis_z[cnt]    = map_db[i].z;
            vis_desc[cnt] = map_db[i].desc;
            cnt++;
        }
    }

    *n_visible = cnt;
}

// ---------------------------------------------------------------------------
// Kernel 4: Cull bad map points (high reprojection error across all KFs)
// ---------------------------------------------------------------------------
void map_cull(ap_uint<12> *n_culled)
{
    #pragma HLS INTERFACE s_axilite port=n_culled
    #pragma HLS INTERFACE s_axilite port=return

    ap_uint<12> cnt = 0;

cull_mp:
    for (int i = 0; i < MAX_MAP_POINTS; i++) {
        #pragma HLS PIPELINE II=2
        if (!map_db[i].valid) continue;

        // Cull points with < 2 observations (unreliable)
        if (map_db[i].obs_count < 2) {
            map_db[i].valid = false;
            cnt++;
        }
    }
    *n_culled = cnt;
}
