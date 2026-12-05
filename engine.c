#include "engine.h"
#include "gguf.h"
#include <stdio.h>
#include <stdlib.h>

struct Engine
{
    const EngineConfig *config;
    FILE *model_file;
};

static bool load_weights(Engine *engine)
{
    GgufHeader header;
    if (!gguf_read_header(engine->model_file, &header))
    {
        return false;
    }

    GgufMetadata meta;
    if (!gguf_read_metadata(engine->model_file, header.metadata_kv_count, &meta))
    {
        return false;
    }

    for (uint64_t i = 0; i < header.tensor_count; ++i)
    {
        GgufTensorInfo info;
        if (!gguf_read_tensor_info(engine->model_file, &info))
        {
            return false;
        }
    }

    return true;
}

Engine *engine_open(const char *model_path, const EngineConfig *config)
{
    if (model_path == NULL || config == NULL)
    {
        return NULL;
    }

    Engine *engine = malloc(sizeof *engine);

    if (engine == NULL)
    {
        return NULL;
    }

    engine->config = config;

    engine->model_file = fopen(model_path, "rb");
    if (engine->model_file == NULL)
    {
        free(engine);
        return NULL;
    }

    if (!load_weights(engine))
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
    fclose(e->model_file);
    free(e);
    e = NULL;
}
