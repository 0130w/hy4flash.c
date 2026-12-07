#pragma once

#include <stdint.h>

// A Q8_0 block contains a little-endian FP16 scale followed by 32 signed bytes.
void dequantize_q8_0_block(const uint8_t block[34], float out[32]);
