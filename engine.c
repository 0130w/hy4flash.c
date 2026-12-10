#define _POSIX_C_SOURCE 200809L

#include "engine.h"
#include "bind.h"
#include "gguf.h"
#include "model.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>

typedef struct
{
    RequestId id;
    Token *prompt;
    size_t prompt_len;
    size_t prompt_pos;
} Request;

struct Engine
{
    EngineConfig config;
    GgufShard *shards;
    size_t shard_count;
    Model model;
    Request *reqs;
    RequestId next_request_id;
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

static bool read_shard_index(FILE *file, GgufShard *shard)
{
    if (!gguf_read_header(file, &shard->header))
    {
        return false;
    }

    if (!gguf_read_metadata(file, shard->header.metadata_kv_count, &shard->meta))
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
        if (!gguf_read_tensor_info(file, &shard->tensors[i]))
        {
            return false;
        }
    }

    long end = ftell(file);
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

static bool open_shard(GgufShard *shard, const char *path)
{
    if (path == NULL)
    {
        return false;
    }

    FILE *file = fopen(path, "rb");
    if (file == NULL)
    {
        return false;
    }

    int fd = fileno(file);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0 || st.st_size <= 0 || (uintmax_t)st.st_size > SIZE_MAX)
    {
        fclose(file);
        return false;
    }

    size_t size = (size_t)st.st_size;
    if (!read_shard_index(file, shard) || shard->data_offset > size)
    {
        fclose(file);
        return false;
    }

    void *base = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED)
    {
        fclose(file);
        return false;
    }
    shard->base        = base;
    shard->mapped_size = size;
    fclose(file);
    return true;
}

static int step_prefill(Engine *e, Request *req)
{
    Token token = req->prompt[req->prompt_pos];

    if (!model_forward_one(&e->model, token, true))
    {
        return ENGINE_ERR_FORWARD;
    }

    ++req->prompt_pos;
    return 0;
}

static int step_decode(Engine *e, Request *req)
{
    (void)e;
    (void)req;
    return ENGINE_ERR_NOT_IMPLEMENTED;
}

Engine *engine_open(const char *const paths[], size_t count, const EngineConfig *config)
{
    if (paths == NULL || count == 0 || config == NULL)
    {
        return NULL;
    }

    if (config->max_active_requests == 0)
    {
        return NULL;
    }

    Engine *engine = calloc(1, sizeof *engine);
    if (engine == NULL)
    {
        return NULL;
    }

    ModelConfig model_config = {.layer_count = 42};
    if (!model_init(&engine->model, model_config))
    {
        engine_close(engine);
        return NULL;
    }

    engine->shards = calloc(count, sizeof *engine->shards);
    if (engine->shards == NULL)
    {
        engine_close(engine);
        return NULL;
    }

    engine->reqs = calloc(config->max_active_requests, sizeof *engine->reqs);
    if (engine->reqs == NULL)
    {
        engine_close(engine);
        return NULL;
    }

    engine->config      = *config;
    engine->shard_count = count;

    for (size_t i = 0; i < count; ++i)
    {
        if (!open_shard(&engine->shards[i], paths[i]))
        {
            engine_close(engine);
            return NULL;
        }
    }

    if (!bind_model(&engine->model, engine->shards, engine->shard_count))
    {
        engine_close(engine);
        return NULL;
    }

    return engine;
}

void engine_close(Engine *e)
{
    if (e == NULL)
    {
        return;
    }
    model_destroy(&e->model);
    for (size_t i = 0; i < e->shard_count; ++i)
    {
        GgufShard *shard = &e->shards[i];
        if (shard->mapped_size != 0)
        {
            munmap(shard->base, shard->mapped_size);
        }
        free(shard->tensors);
    }
    free(e->shards);
    for (size_t i = 0; i < e->config.max_active_requests; ++i)
    {
        free(e->reqs[i].prompt);
    }
    free(e->reqs);
    free(e);
}

int engine_submit(Engine *e, const Token *prompt, size_t n, RequestId *id)
{
    if (e == NULL || prompt == NULL || id == NULL || n == 0 || n > e->config.max_context_tokens ||
        n > SIZE_MAX / sizeof *prompt)
    {
        return ENGINE_ERR_INVALID_ARG;
    }

    for (size_t i = 0; i < e->config.max_active_requests; ++i)
    {
        Request *req = &e->reqs[i];
        if (req->prompt != NULL)
        {
            continue;
        }

        size_t bytes = n * sizeof *prompt;
        Token *copy  = malloc(bytes);
        if (copy == NULL)
        {
            return ENGINE_ERR_OUT_OF_MEMORY;
        }
        memcpy(copy, prompt, bytes);

        *req = (Request){.id = e->next_request_id++, .prompt = copy, .prompt_len = n};
        *id  = req->id;
        return ENGINE_OK;
    }
    return ENGINE_ERR_NO_REQUEST_SLOT;
}

int engine_step(Engine *e, EngineEvent *events, size_t capacity)
{
    if (e == NULL || (events == NULL && capacity > 0))
    {
        return ENGINE_ERR_INVALID_ARG;
    }

    if (capacity == 0)
    {
        return 0;
    }

    for (size_t i = 0; i < e->config.max_active_requests; ++i)
    {
        Request *req = &e->reqs[i];
        if (req->prompt == NULL)
        {
            continue;
        }

        if (req->prompt_pos < req->prompt_len)
        {
            return step_prefill(e, req);
        }

        return step_decode(e, req);
    }
    return 0;
}
