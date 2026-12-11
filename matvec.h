#pragma once

#include "tensor.h"
#include <stdbool.h>

bool matvec(const TensorView *weight, const float *input, size_t input_count, float *output,
            size_t output_count);
