#pragma once

#include "quant.h"
#include "tensor.h"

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

typedef struct
{
    uint64_t file_offset; // Absolute byte offset from the start of this GGUF file.
    size_t nbytes;
} GgufTensorRange;

// One storage unit encodes either one scalar or one complete quantization block.
typedef struct
{
    uint16_t elements_per_unit;
    uint16_t bytes_per_unit;
} TensorTypeLayout;

typedef struct
{
    GgufHeader header;
    GgufMetadata meta;
    GgufTensorInfo *tensors;
    uint64_t data_offset; // File offset where tensor data begins

    uint8_t *base;
    uint64_t mapped_size;
} GgufShard;

// clang-format off
static const TensorTypeLayout tensor_type_layouts[TENSOR_TYPE_COUNT] = {
    [TENSOR_TYPE_F32]     = {1, 4},
    [TENSOR_TYPE_F16]     = {1, 2},
    [TENSOR_TYPE_Q4_0]    = {Q4_0_BLOCK_ELEMENTS, Q4_0_BLOCK_BYTES},
    [TENSOR_TYPE_Q4_1]    = {Q4_1_BLOCK_ELEMENTS, Q4_1_BLOCK_BYTES},
    [TENSOR_TYPE_Q5_0]    = {Q5_0_BLOCK_ELEMENTS, Q5_0_BLOCK_BYTES},
    [TENSOR_TYPE_Q5_1]    = {Q5_1_BLOCK_ELEMENTS, Q5_1_BLOCK_BYTES},
    [TENSOR_TYPE_Q8_0]    = {Q8_0_BLOCK_ELEMENTS, Q8_0_BLOCK_BYTES},
    [TENSOR_TYPE_Q8_1]    = {Q8_1_BLOCK_ELEMENTS, Q8_1_BLOCK_BYTES},
    [TENSOR_TYPE_Q2_K]    = {Q2_K_BLOCK_ELEMENTS, Q2_K_BLOCK_BYTES},
    [TENSOR_TYPE_Q3_K]    = {Q3_K_BLOCK_ELEMENTS, Q3_K_BLOCK_BYTES},
    [TENSOR_TYPE_Q4_K]    = {Q4_K_BLOCK_ELEMENTS, Q4_K_BLOCK_BYTES},
    [TENSOR_TYPE_Q5_K]    = {Q5_K_BLOCK_ELEMENTS, Q5_K_BLOCK_BYTES},
    [TENSOR_TYPE_Q6_K]    = {Q6_K_BLOCK_ELEMENTS, Q6_K_BLOCK_BYTES},
    [TENSOR_TYPE_Q8_K]    = {Q8_K_BLOCK_ELEMENTS, Q8_K_BLOCK_BYTES},
    [TENSOR_TYPE_IQ2_XXS] = {IQ2_XXS_BLOCK_ELEMENTS, IQ2_XXS_BLOCK_BYTES},
    [TENSOR_TYPE_IQ2_XS]  = {IQ2_XS_BLOCK_ELEMENTS, IQ2_XS_BLOCK_BYTES},
    [TENSOR_TYPE_IQ3_XXS] = {IQ3_XXS_BLOCK_ELEMENTS, IQ3_XXS_BLOCK_BYTES},
    [TENSOR_TYPE_IQ1_S]   = {IQ1_S_BLOCK_ELEMENTS, IQ1_S_BLOCK_BYTES},
    [TENSOR_TYPE_IQ4_NL]  = {IQ4_NL_BLOCK_ELEMENTS, IQ4_NL_BLOCK_BYTES},
    [TENSOR_TYPE_IQ3_S]   = {IQ3_S_BLOCK_ELEMENTS, IQ3_S_BLOCK_BYTES},
    [TENSOR_TYPE_IQ2_S]   = {IQ2_S_BLOCK_ELEMENTS, IQ2_S_BLOCK_BYTES},
    [TENSOR_TYPE_IQ4_XS]  = {IQ4_XS_BLOCK_ELEMENTS, IQ4_XS_BLOCK_BYTES},
    [TENSOR_TYPE_I8]      = {1, 1},
    [TENSOR_TYPE_I16]     = {1, 2},
    [TENSOR_TYPE_I32]     = {1, 4},
    [TENSOR_TYPE_I64]     = {1, 8},
    [TENSOR_TYPE_F64]     = {1, 8},
    [TENSOR_TYPE_IQ1_M]   = {IQ1_M_BLOCK_ELEMENTS, IQ1_M_BLOCK_BYTES},
    [TENSOR_TYPE_BF16]    = {1, 2},
    [TENSOR_TYPE_TQ1_0]   = {TQ1_0_BLOCK_ELEMENTS, TQ1_0_BLOCK_BYTES},
    [TENSOR_TYPE_TQ2_0]   = {TQ2_0_BLOCK_ELEMENTS, TQ2_0_BLOCK_BYTES},
    [TENSOR_TYPE_MXFP4]   = {MXFP4_BLOCK_ELEMENTS, MXFP4_BLOCK_BYTES},
    [TENSOR_TYPE_NVFP4]   = {NVFP4_BLOCK_ELEMENTS, NVFP4_BLOCK_BYTES},
    [TENSOR_TYPE_Q1_0]    = {Q1_0_BLOCK_ELEMENTS, Q1_0_BLOCK_BYTES},
    [TENSOR_TYPE_Q2_0]    = {Q2_0_BLOCK_ELEMENTS, Q2_0_BLOCK_BYTES},
    [TENSOR_TYPE_F8_E4M3] = {1, 1},
};
// clang-format on

size_t gguf_tensor_nbytes(const GgufTensorInfo *info);

bool gguf_tensor_range(const GgufTensorInfo *info, uint64_t data_offset, uint64_t file_size,
                       GgufTensorRange *out);

bool gguf_read_header(FILE *file, GgufHeader *header);

bool gguf_read_metadata(FILE *file, uint64_t count, GgufMetadata *out);

bool gguf_read_tensor_info(FILE *file, GgufTensorInfo *out);
