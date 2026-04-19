#pragma once
#include <cmath>
namespace hls {
    inline float sqrt (float x)         { return ::sqrtf(x); }
    inline float sin  (float x)         { return ::sinf(x);  }
    inline float cos  (float x)         { return ::cosf(x);  }
    inline float atan2(float y, float x){ return ::atan2f(y,x); }
    inline float abs  (float x)         { return ::fabsf(x); }
}
