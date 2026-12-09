#pragma once

#include <stdbool.h>
#include <stddef.h>

bool cpu_inv_rms(const float *x, size_t n, float eps, float *out);
