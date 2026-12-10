#pragma once

#include <math.h>

static inline float sigmoid(float x)
{
    if (x >= 0.f)
    {
        return 1.f / (1.f + expf(-x));
    }
    float e = expf(x);
    return e / (1.f + e);
}
