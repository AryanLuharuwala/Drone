#!/usr/bin/env python3
"""
Generate minimal HLS stub headers so the testbench compiles with g++
without installing Vitis HLS. These stubs mimic ap_int, ap_fixed, hls::math.
"""
import pathlib

stub_dir = pathlib.Path(__file__).parent.parent / "include" / "hls_stub"
stub_dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# ap_int.h  (integer with arbitrary bit-width → use native int types)
# ---------------------------------------------------------------------------
(stub_dir / "ap_int.h").write_text("""\
#pragma once
#include <cstdint>
#include <type_traits>

// Stub: map ap_uint<N>/ap_int<N> to the closest native type
template<int W> struct ap_uint {
    using T = typename std::conditional<W<=8,uint8_t,
              typename std::conditional<W<=16,uint16_t,
              typename std::conditional<W<=32,uint32_t,uint64_t>::type>::type>::type;
    T v = 0;
    ap_uint() = default;
    ap_uint(T x) : v(x) {}
    ap_uint(int x)  : v((T)x) {}
    ap_uint(long x) : v((T)x) {}
    ap_uint(long long x) : v((T)x) {}
    operator T() const { return v; }
    operator int() const { return (int)v; }
    operator long long() const { return (long long)v; }
    ap_uint operator+(ap_uint o) const { return ap_uint(v+o.v); }
    ap_uint operator-(ap_uint o) const { return ap_uint(v-o.v); }
    ap_uint operator*(ap_uint o) const { return ap_uint(v*o.v); }
    ap_uint operator/(ap_uint o) const { return ap_uint(v/o.v); }
    ap_uint operator%(ap_uint o) const { return ap_uint(v%o.v); }
    ap_uint operator&(ap_uint o) const { return ap_uint(v&o.v); }
    ap_uint operator|(ap_uint o) const { return ap_uint(v|o.v); }
    ap_uint operator^(ap_uint o) const { return ap_uint(v^o.v); }
    ap_uint operator>>(int s)    const { return ap_uint(v>>s); }
    ap_uint operator<<(int s)    const { return ap_uint(v<<s); }
    bool operator==(ap_uint o)   const { return v==o.v; }
    bool operator!=(ap_uint o)   const { return v!=o.v; }
    bool operator< (ap_uint o)   const { return v< o.v; }
    bool operator<=(ap_uint o)   const { return v<=o.v; }
    bool operator> (ap_uint o)   const { return v> o.v; }
    bool operator>=(ap_uint o)   const { return v>=o.v; }
    ap_uint& operator+=(ap_uint o){ v+=o.v; return *this; }
    ap_uint& operator-=(ap_uint o){ v-=o.v; return *this; }
    ap_uint& operator=(T x){ v=x; return *this; }
    ap_uint& operator=(int x){ v=(T)x; return *this; }
    // Bit access (returns bool)
    bool operator[](int b) const { return (v>>b)&1; }
    struct BitRef { T &v; int b;
        operator bool() const { return (v>>b)&1; }
        BitRef& operator=(int x){ if(x) v|=(T(1)<<b); else v&=~(T(1)<<b); return *this; }
    };
    BitRef operator[](int b){ return BitRef{v,b}; }
};

template<int W> struct ap_int {
    using T = typename std::conditional<W<=8,int8_t,
              typename std::conditional<W<=16,int16_t,
              typename std::conditional<W<=32,int32_t,int64_t>::type>::type>::type;
    T v = 0;
    ap_int() = default;
    ap_int(T x) : v(x) {}
    ap_int(int x) : v((T)x) {}
    ap_int(long x) : v((T)x) {}
    ap_int(long long x) : v((T)x) {}
    operator T() const { return v; }
    operator int() const { return (int)v; }
    ap_int operator+(ap_int o) const { return ap_int(v+o.v); }
    ap_int operator-(ap_int o) const { return ap_int(v-o.v); }
    ap_int operator*(ap_int o) const { return ap_int(v*o.v); }
    ap_int operator-() const { return ap_int(-v); }
    bool operator< (ap_int o) const { return v< o.v; }
    bool operator<=(ap_int o) const { return v<=o.v; }
    bool operator> (ap_int o) const { return v> o.v; }
    bool operator>=(ap_int o) const { return v>=o.v; }
    bool operator==(ap_int o) const { return v==o.v; }
};
""")

# ---------------------------------------------------------------------------
# ap_fixed.h
# ---------------------------------------------------------------------------
(stub_dir / "ap_fixed.h").write_text("""\
#pragma once
#include <cmath>

// Stub: ap_fixed<W,I> → double (float arithmetic for simulation)
template<int W, int I, int Q=0, int O=0, int N=0>
struct ap_fixed {
    double v = 0;
    ap_fixed() = default;
    ap_fixed(double x) : v(x) {}
    ap_fixed(float  x) : v(x) {}
    ap_fixed(int    x) : v(x) {}
    ap_fixed(long long x) : v((double)x) {}
    template<int W2,int I2> ap_fixed(ap_fixed<W2,I2> o) : v(o.v) {}
    operator double() const { return v; }
    operator float()  const { return (float)v; }
    operator int()    const { return (int)v; }
    operator long long() const { return (long long)v; }
    ap_fixed operator+(ap_fixed o) const { return ap_fixed(v+o.v); }
    ap_fixed operator-(ap_fixed o) const { return ap_fixed(v-o.v); }
    ap_fixed operator*(ap_fixed o) const { return ap_fixed(v*o.v); }
    ap_fixed operator/(ap_fixed o) const { return ap_fixed(o.v!=0 ? v/o.v : 0); }
    ap_fixed operator-() const { return ap_fixed(-v); }
    ap_fixed& operator+=(ap_fixed o){ v+=o.v; return *this; }
    ap_fixed& operator-=(ap_fixed o){ v-=o.v; return *this; }
    ap_fixed& operator*=(ap_fixed o){ v*=o.v; return *this; }
    ap_fixed& operator=(double x){ v=x; return *this; }
    ap_fixed& operator=(int    x){ v=x; return *this; }
    bool operator< (ap_fixed o) const { return v< o.v; }
    bool operator<=(ap_fixed o) const { return v<=o.v; }
    bool operator> (ap_fixed o) const { return v> o.v; }
    bool operator>=(ap_fixed o) const { return v>=o.v; }
    bool operator==(ap_fixed o) const { return v==o.v; }
    bool operator!=(ap_fixed o) const { return v!=o.v; }
};
""")

# ---------------------------------------------------------------------------
# hls_stream.h (stub — not used in top-level but included transitively)
# ---------------------------------------------------------------------------
(stub_dir / "hls_stream.h").write_text("""\
#pragma once
#include <queue>
template<typename T>
struct hls_stream { std::queue<T> q;
    void write(T v){ q.push(v); }
    T    read()    { T v=q.front(); q.pop(); return v; }
    bool empty()   { return q.empty(); }
};
namespace hls { template<typename T> using stream = hls_stream<T>; }
""")

# ---------------------------------------------------------------------------
# hls_math.h
# ---------------------------------------------------------------------------
(stub_dir / "hls_math.h").write_text("""\
#pragma once
#include <cmath>
namespace hls {
    inline float sqrt (float x)         { return ::sqrtf(x); }
    inline float sin  (float x)         { return ::sinf(x);  }
    inline float cos  (float x)         { return ::cosf(x);  }
    inline float atan2(float y, float x){ return ::atan2f(y,x); }
    inline float abs  (float x)         { return ::fabsf(x); }
}
""")

# ---------------------------------------------------------------------------
# HLS pragma stubs (no-ops for g++ compilation)
# ---------------------------------------------------------------------------
(stub_dir / "hls_pragma_stubs.h").write_text("""\
#pragma once
// HLS pragmas are ignored by g++ — define them away
#define PRAGMA_HLS(...)
""")

# Create a master include that g++ uses instead of Vitis headers
(stub_dir.parent / "hls_stubs.h").write_text("""\
#pragma once
// Use this in software simulation builds
#include "hls_stub/ap_int.h"
#include "hls_stub/ap_fixed.h"
#include "hls_stub/hls_stream.h"
#include "hls_stub/hls_math.h"
""")

print("HLS stub headers generated in include/hls_stub/")
