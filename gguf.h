#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

// see https://github.com/ggml-org/ggml/blob/master/docs/gguf.md#file-structure
typedef struct
{
    uint32_t version;
    uint64_t tensor_count;
    uint64_t metadata_kv_count;
} GgufHeader;

// see https://github.com/ggml-org/ggml/blob/master/docs/gguf.md#standardized-key-value-pairs
typedef struct
{
    char architecture[128];
    uint32_t alignment;
} GgufMetadata;

static const uint8_t MAX_DEPTH = 16;

enum gguf_metadata_type
{
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
    GGUF_TYPE_COUNT,
};

static const uint8_t gguf_value_width[GGUF_TYPE_COUNT] = {
    [GGUF_TYPE_UINT8]   = 1,
    [GGUF_TYPE_INT8]    = 1,
    [GGUF_TYPE_UINT16]  = 2,
    [GGUF_TYPE_INT16]   = 2,
    [GGUF_TYPE_UINT32]  = 4,
    [GGUF_TYPE_INT32]   = 4,
    [GGUF_TYPE_FLOAT32] = 4,
    [GGUF_TYPE_BOOL]    = 1,
    [GGUF_TYPE_STRING]  = 0, // Variable length.
    [GGUF_TYPE_ARRAY]   = 0, // Variable length.
    [GGUF_TYPE_UINT64]  = 8,
    [GGUF_TYPE_INT64]   = 8,
    [GGUF_TYPE_FLOAT64] = 8,
};

typedef struct
{
    char name[65]; // Up to 64 bytes plus the terminating NUL.
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t type;
    uint64_t offset;
} GgufTensorInfo;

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
    TENSOR_TYPE_F8_E4M3 = 43,
    TENSOR_TYPE_COUNT   = 44,
};

typedef struct
{
    uint16_t elements;
    uint16_t bytes;
} BlockLayout;

static const BlockLayout layouts[TENSOR_TYPE_COUNT] = {
    [TENSOR_TYPE_F32]     = {1, 4},
    [TENSOR_TYPE_F16]     = {1, 2},
    [TENSOR_TYPE_Q4_0]    = {32, 18},
    [TENSOR_TYPE_Q4_1]    = {32, 20},
    [TENSOR_TYPE_Q5_0]    = {32, 22},
    [TENSOR_TYPE_Q5_1]    = {32, 24},
    [TENSOR_TYPE_Q8_0]    = {32, 34},
    [TENSOR_TYPE_Q8_1]    = {32, 36},
    [TENSOR_TYPE_Q2_K]    = {256, 84},
    [TENSOR_TYPE_Q3_K]    = {256, 110},
    [TENSOR_TYPE_Q4_K]    = {256, 144},
    [TENSOR_TYPE_Q5_K]    = {256, 176},
    [TENSOR_TYPE_Q6_K]    = {256, 210},
    [TENSOR_TYPE_Q8_K]    = {256, 292},
    [TENSOR_TYPE_IQ2_XXS] = {256, 66},
    [TENSOR_TYPE_IQ2_XS]  = {256, 74},
    [TENSOR_TYPE_IQ3_XXS] = {256, 98},
    [TENSOR_TYPE_IQ1_S]   = {256, 50},
    [TENSOR_TYPE_IQ4_NL]  = {32, 18},
    [TENSOR_TYPE_IQ3_S]   = {256, 110},
    [TENSOR_TYPE_IQ2_S]   = {256, 82},
    [TENSOR_TYPE_IQ4_XS]  = {256, 136},
    [TENSOR_TYPE_I8]      = {1, 1},
    [TENSOR_TYPE_I16]     = {1, 2},
    [TENSOR_TYPE_I32]     = {1, 4},
    [TENSOR_TYPE_I64]     = {1, 8},
    [TENSOR_TYPE_F64]     = {1, 8},
    [TENSOR_TYPE_IQ1_M]   = {256, 56},
    [TENSOR_TYPE_BF16]    = {1, 2},
    [TENSOR_TYPE_TQ1_0]   = {256, 54},
    [TENSOR_TYPE_TQ2_0]   = {256, 66},
    [TENSOR_TYPE_MXFP4]   = {32, 17},
    [TENSOR_TYPE_NVFP4]   = {64, 36},
    [TENSOR_TYPE_Q1_0]    = {128, 18},
    [TENSOR_TYPE_Q2_0]    = {64, 18},
    [TENSOR_TYPE_F8_E4M3] = {1, 1},
};

bool gguf_read_header(FILE *file, GgufHeader *header);

bool gguf_read_metadata(FILE *file, uint64_t count, GgufMetadata *out);

bool gguf_read_tensor_info(FILE *file, GgufTensorInfo *out);

uint8_t *gguf_read_tensor(FILE *file, uint64_t data_offset, const GgufTensorInfo *info,
                          size_t *out_size);
