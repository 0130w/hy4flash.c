#include "matvec.h"
#include "byte_read.h"
#include "quant.h"

static bool cpu_matvec_f32(const TensorView *weight, const float *input, size_t input_count,
                           float *output, size_t output_count)
{
    if (input_count > weight->nbytes / sizeof(float) / output_count)
    {
        return false;
    }

    for (size_t row = 0; row < output_count; ++row)
    {
        float sum = 0.f;
        for (size_t col = 0; col < input_count; ++col)
        {
            size_t byte_offset = (row * input_count + col) * sizeof(float);
            sum += read_f32_le(weight->data + byte_offset) * input[col];
        }
        output[row] = sum;
    }

    return true;
}

static bool cpu_matvec_q8_0(const TensorView *weight, const float *input, size_t input_count,
                            float *output, size_t output_count)
{
    const size_t blocks_per_row = input_count / Q8_0_BLOCK_ELEMENTS;
    if (input_count % Q8_0_BLOCK_ELEMENTS != 0 ||
        blocks_per_row > weight->nbytes / Q8_0_BLOCK_BYTES / output_count)
    {
        return false;
    }

    float block_weights[Q8_0_BLOCK_ELEMENTS];
    for (size_t row = 0; row < output_count; ++row)
    {
        float sum = 0.f;
        for (size_t block = 0; block < blocks_per_row; ++block)
        {
            const size_t byte_offset = (row * blocks_per_row + block) * Q8_0_BLOCK_BYTES;
            const size_t first_col   = block * Q8_0_BLOCK_ELEMENTS;
            dequantize_q8_0_block(weight->data + byte_offset, block_weights);

            for (size_t i = 0; i < Q8_0_BLOCK_ELEMENTS; ++i)
            {
                sum += block_weights[i] * input[first_col + i];
            }
        }
        output[row] = sum;
    }

    return true;
}

bool matvec(const TensorView *weight, const float *input, size_t input_count, float *output,
            size_t output_count)
{
    if (weight == NULL || weight->data == NULL || input == NULL || output == NULL ||
        input_count == 0 || output_count == 0 || weight->n_dims != 2 ||
        weight->dims[0] != input_count || weight->dims[1] != output_count)
    {
        return false;
    }

    switch (weight->type)
    {
        case TENSOR_TYPE_F32:
            return cpu_matvec_f32(weight, input, input_count, output, output_count);
        case TENSOR_TYPE_Q8_0:
            return cpu_matvec_q8_0(weight, input, input_count, output, output_count);
        default:
            return false;
    }
}
