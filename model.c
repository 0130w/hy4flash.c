#include "model.h"
#include "embedding.h"
#include "matvec.h"
#include "rms_norm.h"
#include <stdlib.h>
#include <string.h>

static bool hc_attn_mixes(const TensorView *weight, const float *streams, size_t flat_count,
                          float rms_eps, float mixes[8])
{
    if (weight == NULL || streams == NULL || flat_count == 0 || !(rms_eps > 0.f))
    {
        return false;
    }

    float rms_scale;
    if (!inv_rms(streams, flat_count, rms_eps, &rms_scale))
    {
        return false;
    }

    if (!matvec(weight, streams, flat_count, mixes, 8))
    {
        return false;
    }

    for (size_t i = 0; i < 8; ++i)
    {
        mixes[i] *= rms_scale;
    }

    return true;
}

static bool block_forward(const TransformerBlock *block, float *streams, size_t flat_count)
{
    if (block == NULL || streams == NULL || flat_count == 0)
    {
        return false;
    }
    float mixes[8];
    if (!hc_attn_mixes(&block->hc_attn_fn, streams, flat_count, 1e-5f, mixes))
    {
        return false;
    }

    return false;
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
        if (!block_forward(block, streams, flat_count))
        {
            free(streams);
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
