#pragma once

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Decode up to eight little-endian bytes.
static inline uint64_t decode_le(const uint8_t *bytes, size_t n)
{
    uint64_t value = 0;
    for (size_t i = 0; i < n; ++i)
    {
        value |= (uint64_t)bytes[i] << (8 * i);
    }
    return value;
}

static inline float read_f16_le(const uint8_t *p)
{
    uint16_t bits = (uint16_t)decode_le(p, 2);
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

static inline float read_f32_le(const uint8_t *p)
{
    _Static_assert(sizeof(float) == sizeof(uint32_t), "GGUF F32 requires a 32-bit float");
    uint32_t bits = (uint32_t)decode_le(p, 4);
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}
