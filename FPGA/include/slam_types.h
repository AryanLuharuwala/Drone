#ifndef SLAM_TYPES_H
#define SLAM_TYPES_H

// Use real Vitis HLS headers when synthesizing, stubs when compiling with g++
#ifdef __SYNTHESIS__
#  include <ap_int.h>
#  include <ap_fixed.h>
#  include <hls_stream.h>
#  include <hls_math.h>
#else
#  include "hls_stub/ap_int.h"
#  include "hls_stub/ap_fixed.h"
#  include "hls_stub/hls_stream.h"
#  include "hls_stub/hls_math.h"
// Silence HLS pragmas under g++
#  define HLS_PIPELINE
#  define HLS_UNROLL
#  pragma GCC diagnostic ignored "-Wunused-variable"
#endif

// HLS interface pragmas are no-ops outside synthesis
#ifndef __SYNTHESIS__
#  define PRAGMA_HLS(x)
#endif

// ---------------------------------------------------------------------------
// Image / sensor parameters (adjust per camera)
// ---------------------------------------------------------------------------
#define IMG_WIDTH       1280
#define IMG_HEIGHT      720
#define IMG_PIXELS      (IMG_WIDTH * IMG_HEIGHT)

// ---------------------------------------------------------------------------
// Feature detection parameters
// ---------------------------------------------------------------------------
#define MAX_FEATURES    512     // max keypoints per frame
#define FAST_THRESHOLD  20      // FAST corner detection threshold
#define ORB_PATCH_SIZE  31      // ORB descriptor patch diameter
#define DESC_BITS       256     // ORB descriptor size in bits

// ---------------------------------------------------------------------------
// Matching / pose parameters
// ---------------------------------------------------------------------------
#define MATCH_THRESH    50      // Hamming distance threshold for descriptor match
#define MAX_MATCHES     256     // max matches per frame pair
#define MIN_INLIERS     8       // min inliers for valid pose

// ---------------------------------------------------------------------------
// Map parameters
// ---------------------------------------------------------------------------
#define MAX_KEYFRAMES   64      // keyframes held in on-chip BRAM
#define MAX_MAP_POINTS  4096    // 3D map points in BRAM

// ---------------------------------------------------------------------------
// Fixed-point types  (balance precision vs. DSP usage)
// ---------------------------------------------------------------------------
typedef ap_fixed<18, 10>    fixed_t;    // general fixed-point (10 int, 8 frac)
typedef ap_fixed<32, 16>    fixed_wide; // high-precision accumulator
typedef ap_int<8>           pixel_t;    // unsigned 8-bit pixel
typedef ap_uint<8>          upixel_t;
typedef ap_uint<32>         u32;
typedef ap_int<32>          i32;

// Descriptor: 256-bit packed binary
typedef ap_uint<DESC_BITS>  descriptor_t;

// ---------------------------------------------------------------------------
// Structs
// ---------------------------------------------------------------------------

struct KeyPoint {
    ap_uint<11>  x;         // pixel column (0–1279)
    ap_uint<10>  y;         // pixel row    (0–719)
    ap_uint<8>   response;  // FAST response score
    ap_uint<4>   octave;    // scale level
    bool         valid;
};

struct DMatch {
    ap_uint<10>  query_idx;
    ap_uint<10>  train_idx;
    ap_uint<9>   distance;  // Hamming distance 0–256
    bool         valid;
};

// 3×3 rotation + 3×1 translation (column-major)
struct Pose {
    fixed_t  R[3][3];
    fixed_t  t[3];
    bool     valid;
};

// 3D map point
struct MapPoint {
    fixed_t  x, y, z;
    descriptor_t desc;
    ap_uint<16>  obs_count;
    bool         valid;
};

// Keyframe
struct Keyframe {
    Pose            pose;
    ap_uint<10>     n_features;
    MapPoint        points[MAX_FEATURES]; // 2D->3D association
    bool            valid;
};

// ---------------------------------------------------------------------------
// AXI stream pixel type (used as top-level interface)
// ---------------------------------------------------------------------------
struct PixelStream {
    ap_uint<8>   data;
    ap_uint<1>   last;   // end of frame
    ap_uint<1>   user;   // start of frame
};

#endif // SLAM_TYPES_H
