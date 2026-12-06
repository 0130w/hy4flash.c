#include "gguf.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t decode_le(const uint8_t *bytes, size_t n)
{
    uint64_t value = 0;
    for (size_t i = 0; i < n; ++i)
    {
        value |= (uint64_t)bytes[i] << (8 * i);
    }
    return value;
}

static bool read_u32(FILE *file, uint32_t *out)
{
    uint8_t bytes[4];
    if (fread(bytes, 1, sizeof bytes, file) != sizeof bytes)
    {
        return false;
    }
    *out = (uint32_t)decode_le(bytes, sizeof bytes);
    return true;
}

static bool read_u64(FILE *file, uint64_t *out)
{
    uint8_t bytes[8];
    if (fread(bytes, 1, sizeof bytes, file) != sizeof bytes)
    {
        return false;
    }
    *out = decode_le(bytes, sizeof bytes);
    return true;
}

static bool read_name(FILE *file, char *out, size_t capacity)
{
    uint64_t length;
    // Leave room for the terminating NUL byte.
    if (!read_u64(file, &length) || length >= capacity)
    {
        return false;
    }
    size_t n = (size_t)length;
    if (fread(out, 1, n, file) != n || memchr(out, '\0', n) != NULL)
    {
        return false;
    }
    out[n] = '\0';
    return true;
}

static bool skip_bytes(FILE *file, uint64_t n)
{
    uint8_t buf[4096];
    while (n > 0)
    {
        size_t chunk = n < sizeof buf ? (size_t)n : sizeof buf;
        if (fread(buf, 1, chunk, file) != chunk)
        {
            return false;
        }
        n -= chunk;
    }
    return true;
}

static bool skip_value(FILE *file, uint32_t type, unsigned depth)
{
    if (type >= GGUF_TYPE_COUNT)
    {
        return false;
    }

    if (depth > MAX_DEPTH)
    {
        return false;
    }

    uint8_t width = gguf_value_width[type];
    if (width != 0)
    {
        return skip_bytes(file, width);
    }

    if (type == GGUF_TYPE_STRING)
    {
        uint64_t length;
        return read_u64(file, &length) && skip_bytes(file, length);
    }

    if (type == GGUF_TYPE_ARRAY)
    {
        uint32_t elem_type;
        uint64_t count;
        if (!read_u32(file, &elem_type) || !read_u64(file, &count))
        {
            return false;
        }
        if (elem_type >= GGUF_TYPE_COUNT)
        {
            return false;
        }
        uint8_t elem_width = gguf_value_width[elem_type];
        if (elem_width != 0)
        {
            if (count > UINT64_MAX / elem_width)
            {
                return false;
            }
            return skip_bytes(file, count * elem_width);
        }

        for (uint64_t i = 0; i < count; ++i)
        {
            if (!skip_value(file, elem_type, depth + 1))
            {
                return false;
            }
        }
    }
    return true;
}

bool gguf_read_header(FILE *file, GgufHeader *header)
{
    uint8_t raw[24];

    if (fread(raw, 1, sizeof raw, file) != sizeof raw)
    {
        return false;
    }

    if (memcmp(raw, "GGUF", 4) != 0)
    {
        return false;
    }

    uint32_t version = (uint32_t)decode_le(raw + 4, 4);
    if (version != 3)
    {
        return false;
    }

    *header = (GgufHeader){.version           = version,
                           .tensor_count      = decode_le(raw + 8, 8),
                           .metadata_kv_count = decode_le(raw + 16, 8)};

    return true;
}

bool gguf_read_metadata(FILE *file, uint64_t count, GgufMetadata *out)
{
    GgufMetadata meta = {.alignment = 32};

    char key[65536]; // Up to 65535 bytes plus the terminating NUL.

    for (uint64_t i = 0; i < count; ++i)
    {
        uint32_t type;
        if (!read_name(file, key, sizeof key) || !read_u32(file, &type))
        {
            return false;
        }

        if (strcmp(key, "general.architecture") == 0)
        {
            if (type != GGUF_TYPE_STRING ||
                !read_name(file, meta.architecture, sizeof meta.architecture))
            {
                return false;
            }
        }
        else if (strcmp(key, "general.alignment") == 0)
        {
            if (type != GGUF_TYPE_UINT32 || !read_u32(file, &meta.alignment))
            {
                return false;
            }
            if (meta.alignment == 0 || meta.alignment % 8 != 0)
            {
                return false;
            }
        }
        else if (!skip_value(file, type, 0))
        {
            return false;
        }
    }

    *out = meta;
    return true;
}

bool gguf_read_tensor_info(FILE *file, GgufTensorInfo *out)
{
    GgufTensorInfo info = {0};

    if (!read_name(file, info.name, sizeof info.name))
    {
        return false;
    }

    if (!read_u32(file, &info.n_dims) || info.n_dims > 4)
    {
        return false;
    }

    for (uint32_t i = 0; i < info.n_dims; ++i)
    {
        if (!read_u64(file, &info.dims[i]))
        {
            return false;
        }
    }

    if (!read_u32(file, &info.type))
    {
        return false;
    }

    if (!read_u64(file, &info.offset))
    {
        return false;
    }
    *out = info;
    return true;
}

static size_t tensor_nbytes(const GgufTensorInfo *info)
{
    if (info->n_dims == 0 || info->n_dims > 4 || info->type >= sizeof layouts / sizeof(BlockLayout))
    {
        return 0;
    }
    BlockLayout block = layouts[info->type];
    uint64_t width    = info->dims[0];

    if (block.elements == 0 || width == 0 || width % block.elements != 0)
    {
        return 0;
    }

    uint64_t blocks = width / block.elements;

    for (uint32_t i = 1; i < info->n_dims; ++i)
    {
        uint64_t dim = info->dims[i];
        if (dim == 0 || blocks > SIZE_MAX / dim)
        {
            return 0;
        }
        blocks *= dim;
    }

    if (blocks > SIZE_MAX / block.bytes)
    {
        return 0;
    }

    return (size_t)blocks * block.bytes;
}

uint8_t *gguf_read_tensor(FILE *file, uint64_t data_offset, const GgufTensorInfo *info,
                          size_t *out_size)
{
    *out_size   = 0;
    size_t size = tensor_nbytes(info);
    if (size == 0 || fseek(file, 0, SEEK_END))
    {
        return NULL;
    }
    long end = ftell(file);
    if (end < 0 || data_offset > (uint64_t)end)
    {
        return NULL;
    }
    uint64_t available = (uint64_t)end - data_offset;
    if (info->offset > available || size > available - info->offset)
    {
        return NULL;
    }
    long pos = (long)(data_offset + info->offset);
    if (fseek(file, pos, SEEK_SET) != 0)
    {
        return NULL;
    }
    uint8_t *data = malloc(size);
    if (data == NULL)
    {
        return NULL;
    }
    if (fread(data, 1, size, file) != size)
    {
        free(data);
        return NULL;
    }
    *out_size = size;
    return data;
}
