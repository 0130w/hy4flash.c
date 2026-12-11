#pragma once

#include "tensor.h"
#include <stdbool.h>
#include <stddef.h>

bool inv_rms(const float *x, size_t n, float eps, float *out);

bool rms_norm(const float *x, size_t n, const TensorView *weight, float eps, float *out);
