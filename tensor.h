#pragma once

#include <stddef.h>
#include <stdint.h>

// see https://github.com/ggml-org/ggml/blob/master/include/ggml.h
enum tensor_type
{
    TENSOR_TYPE_F32     = 0,
    TENSOR_TYPE_F16     = 1,
    TENSOR_TYPE_Q4_0    = 2,
    TENSOR_TYPE_Q4_1    = 3,
    TENSOR_TYPE_Q5_0    = 6,
    TENSOR_TYPE_Q5_1    = 7,
    TENSOR_TYPE_Q8_0    = 8,
    TENSOR_TYPE_Q8_1    = 9,
    TENSOR_TYPE_Q2_K    = 10,
    TENSOR_TYPE_Q3_K    = 11,
    TENSOR_TYPE_Q4_K    = 12,
    TENSOR_TYPE_Q5_K    = 13,
    TENSOR_TYPE_Q6_K    = 14,
    TENSOR_TYPE_Q8_K    = 15,
    TENSOR_TYPE_IQ2_XXS = 16,
    TENSOR_TYPE_IQ2_XS  = 17,
    TENSOR_TYPE_IQ3_XXS = 18,
    TENSOR_TYPE_IQ1_S   = 19,
    TENSOR_TYPE_IQ4_NL  = 20,
    TENSOR_TYPE_IQ3_S   = 21,
    TENSOR_TYPE_IQ2_S   = 22,
    TENSOR_TYPE_IQ4_XS  = 23,
    TENSOR_TYPE_I8      = 24,
    TENSOR_TYPE_I16     = 25,
    TENSOR_TYPE_I32     = 26,
    TENSOR_TYPE_I64     = 27,
    TENSOR_TYPE_F64     = 28,
    TENSOR_TYPE_IQ1_M   = 29,
    TENSOR_TYPE_BF16    = 30,
    TENSOR_TYPE_TQ1_0   = 34,
    TENSOR_TYPE_TQ2_0   = 35,
    TENSOR_TYPE_MXFP4   = 39, // MXFP4 (1 block)
    TENSOR_TYPE_NVFP4   = 40, // NVFP4 (4 blocks, E4M3 scale)
    TENSOR_TYPE_Q1_0    = 41,
    TENSOR_TYPE_Q2_0    = 42,
    TENSOR_TYPE_F8_E4M3 = 43, // FP8 with 1 sign bit, 4 exponent bits and 3 fraction bits.
    TENSOR_TYPE_COUNT   = 44,
};

typedef struct
{
    const uint8_t *data;
    size_t nbytes;
    enum tensor_type type;
    uint32_t n_dims;
    uint64_t dims[4];
} TensorView;
