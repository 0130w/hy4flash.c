#include "model.h"
#include "embedding.h"
#include <stdlib.h>
#include <string.h>

static bool hc_attn_mixes(const TensorView *weight, const float *hidden, size_t hidden_count)
{
    if (weight == NULL || hidden == NULL)
    {
        return false;
    }
    return true;
}

static bool block_forward(const TransformerBlock *block, const float *hidden, size_t hidden_count,
                          float *out)
{
    if (block == NULL || hidden == NULL || out == NULL || hidden_count == 0)
    {
        return false;
    }

    if (!hc_attn_mixes(&block->hc_attn_fn, hidden, hidden_count))
    {
        return false;
    }

    return true;
}

bool model_forward_one(const Model *model, Token token)
{
    uint64_t width            = model->token_embd.dims[0];
    const size_t stream_count = 4;
    if (width == 0 || width > SIZE_MAX / sizeof(float) / stream_count)
    {
        return false;
    }

    size_t hidden_count = (size_t)width;
    size_t flat_count   = stream_count * hidden_count;
    float *streams      = malloc(flat_count * sizeof *streams);
    if (streams == NULL)
    {
        return false;
    }

    if (!embedding(&model->token_embd, token, streams, hidden_count))
    {
        free(streams);
        return false;
    }

    for (size_t i = 1; i < stream_count; ++i)
    {
        memcpy(streams + i * hidden_count, streams, hidden_count * sizeof *streams);
    }

    for (uint32_t i = 0; i < model->config.block_count; ++i)
    {
        TransformerBlock *block = &model->blocks[i];
        if (!block_forward(block, streams, flat_count, NULL))
        {
            return false;
        }
    }

    free(streams);
    return false;
}

bool model_init(Model *model, ModelConfig config)
{
    if (config.block_count == 0)
    {
        return false;
    }

    TransformerBlock *blocks = calloc(config.block_count, sizeof *blocks);
    if (blocks == NULL)
    {
        return false;
    }
    *model = (Model){.config = config, .blocks = blocks};
    return true;
}

void model_destroy(Model *model)
{
    free(model->blocks);
    *model = (Model){0};
}
