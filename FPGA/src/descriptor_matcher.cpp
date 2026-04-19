/**
 * descriptor_matcher.cpp
 * -----------------------
 * HLS kernel: brute-force Hamming distance matching for ORB descriptors.
 *
 * Architecture:
 *   - Stores the "train" (previous frame) descriptors in BRAM
 *   - For each "query" (current frame) descriptor, computes Hamming distance
 *     against ALL train descriptors in parallel (fully unrolled popcount)
 *   - Returns the best match (lowest Hamming distance) per query
 *   - Lowe's ratio test: rejects if best/second-best < 0.75
 *
 * Throughput:
 *   - With II=1 inner loop and UNROLL on popcount, one match per ~10 cycles
 *   - 512 queries × 512 train = 262K comparisons, ~2.6M cycles @ 200MHz = 13ms
 */

#include "../include/slam_types.h"

// ---------------------------------------------------------------------------
// Popcount for 256-bit descriptor (XOR then count ones)
// Fully unrolled → single cycle via LUT carry chain
// ---------------------------------------------------------------------------
static ap_uint<9> hamming256(descriptor_t a, descriptor_t b)
{
    #pragma HLS INLINE
    descriptor_t x = a ^ b;
    ap_uint<9> count = 0;

popcount:
    for (int i = 0; i < DESC_BITS; i++) {
        #pragma HLS UNROLL
        count += (ap_uint<1>)x[i];
    }
    return count;
}

// ---------------------------------------------------------------------------
// Find best and second-best match for one query descriptor
// ---------------------------------------------------------------------------
static void match_one(
    const descriptor_t query,
    const descriptor_t train[MAX_FEATURES],
    const ap_uint<10>  n_train,
          ap_uint<10> &best_idx,
          ap_uint<9>  &best_dist,
          ap_uint<9>  &second_dist)
{
    #pragma HLS INLINE
    best_dist   = 0xFF;
    second_dist = 0xFF;
    best_idx    = 0;

match_inner:
    for (int j = 0; j < MAX_FEATURES; j++) {
        #pragma HLS PIPELINE II=1
        if (j >= (int)n_train) continue;

        ap_uint<9> d = hamming256(query, train[j]);

        if (d < best_dist) {
            second_dist = best_dist;
            best_dist   = d;
            best_idx    = (ap_uint<10>)j;
        } else if (d < second_dist) {
            second_dist = d;
        }
    }
}

// ---------------------------------------------------------------------------
// Top-level descriptor matching kernel
//
// Implements Lowe's ratio test:
//   match is valid if best_dist < MATCH_THRESH AND
//                      best_dist < 0.75 * second_best_dist
// ---------------------------------------------------------------------------
void descriptor_matcher(
    // Query (current frame)
    const descriptor_t query_desc[MAX_FEATURES],
    const ap_uint<10>  n_query,
    // Train (previous frame / map)
    const descriptor_t train_desc[MAX_FEATURES],
    const ap_uint<10>  n_train,
    // Outputs
          DMatch        matches[MAX_MATCHES],
          ap_uint<10>  *n_matches)
{
    #pragma HLS INTERFACE m_axi port=query_desc bundle=gmem0 depth=MAX_FEATURES
    #pragma HLS INTERFACE m_axi port=train_desc bundle=gmem1 depth=MAX_FEATURES
    #pragma HLS INTERFACE m_axi port=matches    bundle=gmem2 depth=MAX_MATCHES
    #pragma HLS INTERFACE s_axilite port=n_query
    #pragma HLS INTERFACE s_axilite port=n_train
    #pragma HLS INTERFACE s_axilite port=n_matches
    #pragma HLS INTERFACE s_axilite port=return

    // Cache train descriptors in BRAM for random access
    static descriptor_t train_buf[MAX_FEATURES];
    #pragma HLS ARRAY_PARTITION variable=train_buf cyclic factor=16

    // DMA train into BRAM
load_train:
    for (int j = 0; j < MAX_FEATURES; j++) {
        #pragma HLS PIPELINE II=1
        if (j < (int)n_train) train_buf[j] = train_desc[j];
    }

    ap_uint<10> cnt = 0;

match_outer:
    for (int i = 0; i < MAX_FEATURES; i++) {
        #pragma HLS PIPELINE II=1 rewind
        if (i >= (int)n_query || cnt >= MAX_MATCHES) continue;

        ap_uint<10> best_idx;
        ap_uint<9>  best_dist, second_dist;

        match_one(query_desc[i], train_buf, n_train,
                  best_idx, best_dist, second_dist);

        // Lowe's ratio test (×100 to avoid float: 75/100 = 0.75)
        bool ratio_ok = (second_dist == 0xFF) ||
                        ((ap_uint<16>)best_dist * 100 < (ap_uint<16>)second_dist * 75);

        if (best_dist < MATCH_THRESH && ratio_ok) {
            matches[cnt].query_idx = (ap_uint<10>)i;
            matches[cnt].train_idx = best_idx;
            matches[cnt].distance  = best_dist;
            matches[cnt].valid     = true;
            cnt++;
        }
    }

    *n_matches = cnt;
}
