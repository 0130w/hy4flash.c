#include "rms_norm.h"
#include <math.h>

static bool cpu_inv_rms(const float *x, size_t n, float eps, float *out)
{
    if (x == NULL || out == NULL || n == 0 || !(eps > 0.f))
    {
        return false;
    }

    float sum_sq = 0.f;

    for (size_t i = 0; i < n; ++i)
    {
        sum_sq += x[i] * x[i];
    }

    *out = 1.f / sqrtf(sum_sq / (float)n + eps);
    return out;
}

bool inv_rms(const float *x, size_t n, float eps, float *out)
{
    return cpu_inv_rms(x, n, eps, out);
}
