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
    // Single templated constructor handles all arithmetic + other ap_uint widths
    template<typename U,
             typename = typename std::enable_if<std::is_arithmetic<U>::value>::type>
    ap_uint(U x) : v((T)(uint64_t)x) {}
    // Cross-width copy
    template<int W2> ap_uint(ap_uint<W2> o) : v((T)(uint64_t)(typename ap_uint<W2>::T)o.v) {}
    operator T() const { return v; }
    operator int() const { return (int)v; }
    operator long long() const { return (long long)v; }
    ap_uint operator+(ap_uint o) const { return ap_uint(v+o.v); }
    ap_uint operator-(ap_uint o) const { return ap_uint(v-o.v); }
    ap_uint operator*(ap_uint o) const { return ap_uint(v*o.v); }
    ap_uint operator/(ap_uint o) const { return ap_uint(v/o.v); }
    ap_uint operator%(ap_uint o) const { return ap_uint(v%o.v); }
    // Mixed int overloads to avoid ambiguity with built-in operators
    ap_uint operator+(int o) const { return ap_uint((uint64_t)v+(uint64_t)o); }
    ap_uint operator-(int o) const { return ap_uint((uint64_t)v-(uint64_t)o); }
    ap_uint operator*(int o) const { return ap_uint((uint64_t)v*(uint64_t)o); }
    ap_uint operator/(int o) const { return ap_uint((uint64_t)v/(uint64_t)o); }
    ap_uint operator%(int o) const { return ap_uint((uint64_t)v%(uint64_t)o); }
    friend ap_uint operator+(int a, ap_uint b) { return ap_uint((uint64_t)a+b.v); }
    friend ap_uint operator*(int a, ap_uint b) { return ap_uint((uint64_t)a*b.v); }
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
    // Mixed comparisons with int to avoid ambiguity
    bool operator==(int o) const { return (int64_t)v==(int64_t)o; }
    bool operator!=(int o) const { return (int64_t)v!=(int64_t)o; }
    bool operator< (int o) const { return (int64_t)v< (int64_t)o; }
    bool operator<=(int o) const { return (int64_t)v<=(int64_t)o; }
    bool operator> (int o) const { return (int64_t)v> (int64_t)o; }
    bool operator>=(int o) const { return (int64_t)v>=(int64_t)o; }
    friend bool operator==(int a, ap_uint b) { return (int64_t)a==(int64_t)b.v; }
    friend bool operator!=(int a, ap_uint b) { return (int64_t)a!=(int64_t)b.v; }
    friend bool operator< (int a, ap_uint b) { return (int64_t)a< (int64_t)b.v; }
    friend bool operator>=(int a, ap_uint b) { return (int64_t)a>=(int64_t)b.v; }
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
