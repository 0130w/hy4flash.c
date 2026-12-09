#pragma once

#include "tensor.h"
#include <stdbool.h>

bool matvec(const TensorView *weight, const float *x, size_t x_count, float *out, size_t out_count);
