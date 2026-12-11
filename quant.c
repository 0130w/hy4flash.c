#include "quant.h"
#include "byte_read.h"

void dequantize_q8_0_block(const uint8_t block[Q8_0_BLOCK_BYTES], float out[Q8_0_BLOCK_ELEMENTS])
{
    float scale = read_f16_le(block);
    for (size_t i = 0; i < Q8_0_BLOCK_ELEMENTS; ++i)
    {
        int q = block[2 + i];
        if (q >= 128)
        {
            q -= 256;
        }
        out[i] = scale * q;
    }
}
