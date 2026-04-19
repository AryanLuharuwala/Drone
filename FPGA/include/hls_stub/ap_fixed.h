#pragma once
#include <cmath>
#include <cstdint>

// Forward declarations so ap_fixed can accept ap_uint/ap_int
template<int W> struct ap_uint;
template<int W> struct ap_int;

// Stub: ap_fixed<W,I> → double (float arithmetic for simulation)
template<int W, int I, int Q=0, int O=0, int N=0>
struct ap_fixed {
    double v = 0;
    ap_fixed() = default;
    ap_fixed(double   x) : v(x) {}
    ap_fixed(float    x) : v((double)x) {}
    ap_fixed(int      x) : v((double)x) {}
    ap_fixed(long     x) : v((double)x) {}
    ap_fixed(unsigned x) : v((double)x) {}
    ap_fixed(long long x): v((double)x) {}
    // Cross-width ap_fixed
    template<int W2,int I2> ap_fixed(ap_fixed<W2,I2> o) : v(o.v) {}
    // From ap_uint / ap_int (need full definition — resolved at instantiation)
    template<int W2> ap_fixed(ap_uint<W2> o) : v((double)(uint64_t)o.v) {}
    template<int W2> ap_fixed(ap_int<W2>  o) : v((double)(int64_t) o.v) {}

    operator double()    const { return v; }
    operator float()     const { return (float)v; }
    operator int()       const { return (int)v; }
    operator long long() const { return (long long)v; }

    ap_fixed operator+(ap_fixed o) const { return ap_fixed(v+o.v); }
    ap_fixed operator-(ap_fixed o) const { return ap_fixed(v-o.v); }
    ap_fixed operator*(ap_fixed o) const { return ap_fixed(v*o.v); }
    ap_fixed operator/(ap_fixed o) const { return ap_fixed(o.v!=0 ? v/o.v : 0.0); }
    ap_fixed operator-() const { return ap_fixed(-v); }
    ap_fixed& operator+=(ap_fixed o){ v+=o.v; return *this; }
    ap_fixed& operator-=(ap_fixed o){ v-=o.v; return *this; }
    ap_fixed& operator*=(ap_fixed o){ v*=o.v; return *this; }
    ap_fixed& operator=(double   x) { v=x; return *this; }
    ap_fixed& operator=(int      x) { v=x; return *this; }
    bool operator< (ap_fixed o) const { return v< o.v; }
    bool operator<=(ap_fixed o) const { return v<=o.v; }
    bool operator> (ap_fixed o) const { return v> o.v; }
    bool operator>=(ap_fixed o) const { return v>=o.v; }
    bool operator==(ap_fixed o) const { return v==o.v; }
    bool operator!=(ap_fixed o) const { return v!=o.v; }
    // Mixed comparisons with literals
    bool operator> (double x) const { return v>x; }
    bool operator< (double x) const { return v<x; }
};
