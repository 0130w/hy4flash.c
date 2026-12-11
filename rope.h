#pragma once

#include <stddef.h>

static inline void rope(float *x, const float *cos, const float *sin, size_t n)
{
    for (size_t i = 0; i < n; ++i)
    {
        const float even = x[2 * i];
        const float odd  = x[2 * i + 1];
        x[2 * i]         = even * cos[i] - odd * sin[i];
        x[2 * i + 1]     = even * sin[i] + odd * cos[i];
    }
}
