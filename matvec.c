#include "matvec.h"
#include "byte_read.h"
#include <stdint.h>

static bool cpu_matvec_f32(const TensorView *weight, const float *x, size_t x_count, float *out,
                           size_t out_count)
{
    if (weight == 0 || x == 0 || out == 0 || weight->type != TENSOR_TYPE_F32 || weight->n_dims != 2)
    {
        return false;
    }

    uint64_t hidden = weight->dims[0];
    uint64_t len    = weight->dims[1];
    if (hidden != x_count || len != out_count)
    {
        return false;
    }

    for (uint64_t l = 0; l < len; ++l)
    {
        float sum = 0.f;
        for (uint64_t i = 0; i < hidden; ++i)
        {
            size_t offset = (l * hidden + i) * sizeof(float);
            sum += read_f32_le(weight->data + offset) * x[i];
        }
        out[l] = sum;
    }

    return true;
}

bool matvec(const TensorView *weight, const float *x, size_t x_count, float *out, size_t out_count)
{
    return cpu_matvec_f32(weight, x, x_count, out, out_count);
}
