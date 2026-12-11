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
    const uint64_t embedding_width = weight->dims[0];
    const uint64_t vocab_size      = weight->dims[1];
    if (token < 0 || (uint64_t)token >= vocab_size || embedding_width == 0 ||
        embedding_width % Q8_0_BLOCK_ELEMENTS != 0 || embedding_width > out_count)
    {
        return false;
    }

    const size_t blocks_per_row = (size_t)embedding_width / Q8_0_BLOCK_ELEMENTS;
    if (blocks_per_row > SIZE_MAX / Q8_0_BLOCK_BYTES)
    {
        return false;
    }

    const size_t row_bytes = blocks_per_row * Q8_0_BLOCK_BYTES;
    if (vocab_size > weight->nbytes / row_bytes)
    {
        return false;
    }

    const uint8_t *row = weight->data + (size_t)token * row_bytes;
    for (size_t block = 0; block < blocks_per_row; ++block)
    {
        dequantize_q8_0_block(row + block * Q8_0_BLOCK_BYTES, out + block * Q8_0_BLOCK_ELEMENTS);
    }
    return true;
}

bool embedding(const TensorView *weight, Token token, float *out, size_t out_count)
{
    return cpu_embedding_q8_0(weight, token, out, out_count);
}
