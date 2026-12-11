#include "rms_norm.h"
#include "byte_read.h"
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

bool rms_norm(const float *x, size_t n, const TensorView *weight, float eps, float *out)
{
    if (out == NULL ||
        (weight != NULL && (weight->data == NULL || n > weight->nbytes / sizeof(float))))
    {
        return false;
    }

    float scale;
    if (!inv_rms(x, n, eps, &scale))
    {
        return false;
    }

    if (weight == NULL)
    {
        for (size_t i = 0; i < n; ++i)
        {
            out[i] = x[i] * scale;
        }
    }
    else
    {
        for (size_t i = 0; i < n; ++i)
        {
            out[i] = x[i] * scale * read_f32_le(&weight->data[i * sizeof(float)]);
        }
    }
    return true;
}
