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

enum gguf_type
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

bool gguf_read_header(FILE *file, GgufHeader *header);

bool gguf_read_metadata(FILE *file, uint64_t count, GgufMetadata *out);

bool gguf_read_tensor_info(FILE *file, GgufTensorInfo *out);
