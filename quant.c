#include <math.h>

#include "quant.h"

static float read_f16_le(const uint8_t *p)
{
    uint16_t bits = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    int sign      = bits >> 15;
    int exponent  = (bits >> 10) & 0x1f;
    int fraction  = bits & 0x3ff;

    float value = 0;
    if (exponent == 0)
    {
        // For zeros and subnormals, each unit of the fraction is worth 2^-24.
        value = ldexpf((float)fraction, -24);
    }
    else if (exponent == 31)
    {
        value = fraction == 0 ? INFINITY : NAN;
    }
    else
    {
        float significand = 1.0f + (float)fraction / 1024.f;
        value             = ldexpf(significand, exponent - 15);
    }
    return sign ? -value : value;
}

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
