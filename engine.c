#define _POSIX_C_SOURCE 200809L

#include "engine.h"
#include "gguf.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>

typedef struct
{
    FILE *model_file;
    GgufHeader header;
    GgufMetadata meta;
    GgufTensorInfo *tensors;
    uint64_t data_offset; // File offset where tensor data begins

    uint8_t *base;
    uint64_t mapped_size;
} GgufShard;

struct Engine
{
    const EngineConfig *config;
    GgufShard *shards;
    size_t shard_count;
};

static bool align_offset(uint64_t old_offset, uint32_t align, uint64_t *new_offset)
{
    uint64_t alignment = (uint64_t)align;
    uint64_t padding   = (alignment - (old_offset % alignment)) % alignment;
    if (old_offset > UINT64_MAX - padding)
    {
        return false;
    }
    *new_offset = old_offset + padding;
    return true;
}

static bool read_shard_index(GgufShard *shard)
{
    if (!gguf_read_header(shard->model_file, &shard->header))
    {
        return false;
    }

    if (!gguf_read_metadata(shard->model_file, shard->header.metadata_kv_count, &shard->meta))
    {
        return false;
    }

    uint64_t count = shard->header.tensor_count;

    if (count > SIZE_MAX / sizeof *shard->tensors)
    {
        return false;
    }

    if (count > 0)
    {
        shard->tensors = malloc((size_t)count * sizeof *shard->tensors);
        if (shard->tensors == NULL)
        {
            return false;
        }
    }

    for (uint64_t i = 0; i < count; ++i)
    {
        if (!gguf_read_tensor_info(shard->model_file, &shard->tensors[i]))
        {
            return false;
        }
    }

    long end = ftell(shard->model_file);
    if (end < 0)
    {
        return false;
    }
    if (!align_offset((uint64_t)end, shard->meta.alignment, &shard->data_offset))
    {
        return false;
    }
    return true;
}

static const GgufTensorInfo *find_tensor(const GgufShard *shard, const char *name)
{
    for (uint64_t i = 0; i < shard->header.tensor_count; ++i)
    {
        GgufTensorInfo *info = &shard->tensors[i];
        if (strcmp(info->name, name) == 0)
        {
            return info;
        }
    }
    return NULL;
}

static bool open_shard(GgufShard *shard, const char *path)
{
    if (path == NULL)
    {
        return false;
    }

    shard->model_file = fopen(path, "rb");
    if (shard->model_file == NULL)
    {
        return false;
    }

    int fd = fileno(shard->model_file);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0 || st.st_size <= 0 || (uintmax_t)st.st_size > SIZE_MAX)
    {
        return false;
    }

    size_t size = (size_t)st.st_size;
    if (!read_shard_index(shard) || shard->data_offset > size)
    {
        return false;
    }

    void *base = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED)
    {
        return false;
    }
    shard->base        = base;
    shard->mapped_size = size;
    return true;
}

Engine *engine_open(const char *const paths[], size_t count, const EngineConfig *config)
{
    if (paths == NULL || count == 0 || config == NULL)
    {
        return NULL;
    }

    Engine *engine = calloc(1, sizeof *engine);
    if (engine == NULL)
    {
        return NULL;
    }

    engine->shards = calloc(count, sizeof *engine->shards);
    if (engine->shards == NULL)
    {
        free(engine);
        return NULL;
    }

    engine->config      = config;
    engine->shard_count = count;

    for (size_t i = 0; i < count; ++i)
    {
        if (!open_shard(&engine->shards[i], paths[i]))
        {
            engine_close(engine);
            return NULL;
        }
    }

    return engine;
}

void engine_close(Engine *e)
{
    if (e == NULL)
    {
        return;
    }
    for (size_t i = 0; i < e->shard_count; ++i)
    {
        GgufShard *shard = &e->shards[i];
        if (shard->mapped_size != 0)
        {
            munmap(shard->base, shard->mapped_size);
        }
        if (shard->model_file != NULL)
        {
            fclose(shard->model_file);
        }
        free(shard->tensors);
    }
    free(e->shards);
    free(e);
}
