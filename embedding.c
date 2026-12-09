#include "embedding.h"
#include "quant.h"

static bool cpu_embedding_q8_0(const TensorView *weight, Token token, float *out, size_t out_count)
{
    if (weight == NULL || weight->data == NULL || weight->type != TENSOR_TYPE_Q8_0 ||
        weight->n_dims != 2)
    {
        return false;
    }

    if (out == NULL)
    {
        return false;
    }

    // Each row holds the embedding for one token.
    uint64_t hidden = weight->dims[0];
    uint64_t vocab  = weight->dims[1];
    if (token < 0 || (uint64_t)token >= vocab || hidden == 0 || hidden % 32 != 0 ||
        hidden > out_count)
    {
        return false;
    }

    size_t blocks = (size_t)hidden / 32;
    if (blocks > SIZE_MAX / 34)
    {
        return false;
    }

    size_t row_bytes = blocks * 34;
    if (vocab > weight->nbytes / row_bytes)
    {
        return false;
    }
    const uint8_t *row = weight->data + (size_t)token * row_bytes;
    for (size_t b = 0; b < blocks; ++b)
    {
        dequantize_q8_0_block(row + b * 34, out + b * 32);
    }
    return true;
}

bool embedding(const TensorView *weight, Token token, float *out, size_t out_count)
{
    return cpu_embedding_q8_0(weight, token, out, out_count);
}
