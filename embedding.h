#pragma once

#include "engine.h" // Token
#include "tensor.h" // TensorView
#include <stdbool.h>

bool embedding(const TensorView *weight, Token token, float *out, size_t out_count);
