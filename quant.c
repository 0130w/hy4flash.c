#include "quant.h"
#include "byte_read.h"

void dequantize_q8_0_block(const uint8_t block[34], float out[32])
{
    float scale = read_f16_le(block);
    for (int i = 0; i < 32; ++i)
    {
        int q = block[2 + i];
        if (q >= 128)
        {
            q -= 256;
        }
        out[i] = scale * q;
    }
}
