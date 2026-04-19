#pragma once
#include <queue>
template<typename T>
struct hls_stream { std::queue<T> q;
    void write(T v){ q.push(v); }
    T    read()    { T v=q.front(); q.pop(); return v; }
    bool empty()   { return q.empty(); }
};
namespace hls { template<typename T> using stream = hls_stream<T>; }
