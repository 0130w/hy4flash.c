#pragma once

#include "engine.h" // Token
#include "tensor.h" // TensorView
#include <stdbool.h>

// Decode the embedding row for token into out, which has room for out_count floats.
bool cpu_embedding_q8_0(const TensorView *weight, Token token, float *out, size_t out_count);
