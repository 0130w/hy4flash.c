#include "model.h"
#include "byte_read.h"
#include "embedding.h"
#include "matvec.h"
#include "rms_norm.h"
#include "sigmoid.h"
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

static bool attn_hc(const DecoderLayer *layer, const float *streams, size_t hidden_count,
                    float *hidden, float post[4])
{
    if (layer == NULL || streams == NULL || hidden == NULL || hidden_count == 0)
    {
        return false;
    }

    size_t flat_count = 4 * hidden_count;
    float mixes[8];
    if (!hc_attn_mixes(&layer->hc_attn_fn, streams, flat_count, 1e-5f, mixes))
    {
        return false;
    }

    float pre[4];
    float scale[2] = {read_f32_le(layer->hc_attn_scale.data),
                      read_f32_le(layer->hc_attn_scale.data + sizeof(float))};

    for (size_t r = 0; r < 4; ++r)
    {
        pre[r]  = sigmoid(scale[0] * mixes[r] +
                          read_f32_le(layer->hc_attn_base.data + r * sizeof(float))) +
                  1e-6f;
        post[r] = 2 * sigmoid(scale[1] * mixes[4 + r] +
                              read_f32_le(layer->hc_attn_base.data + (4 + r) * sizeof(float))) +
                  1e-6f;
    }

    for (size_t i = 0; i < hidden_count; ++i)
    {
        float sum = 0.f;
        for (size_t r = 0; r < 4; ++r)
        {
            sum += pre[r] * streams[r * hidden_count + i];
        }
        hidden[i] = sum;
    }
    return true;
}

static bool attn()
{
    return true;
}

static bool decoder_layer_forward(const DecoderLayer *layer, float *streams, size_t hidden_count,
                                  float *hidden)
{
    if (layer == NULL || streams == NULL || hidden_count == 0 || hidden == NULL)
    {
        return false;
    }

    // hidden_states += engram_layer(hidden_states)
    float post[4];
    if (!attn_hc(layer, streams, hidden_count, hidden, post))
    {
        return false;
    }

    float rms_scale;
    if (!inv_rms(hidden, hidden_count, 1e-5f, &rms_scale))
    {
        return false;
    }

    if (!attn())
    {
        return false;
    }

    if (!inv_rms(hidden, hidden_count, 1e-5f, &rms_scale))
    {
        return false;
    }

    return false;
}

bool model_forward_one(const Model *model, Token token, bool use_cache)
{
    uint64_t width            = model->token_embd.dims[0];
    const size_t stream_count = 4;
    if (width == 0 || width > SIZE_MAX / sizeof(float) / stream_count)
    {
        return false;
    }

    if (use_cache)
    {
        // TODO: support dynamic cache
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

    float *hidden = malloc(hidden_count * sizeof *hidden);
    if (hidden == NULL)
    {
        free(streams);
        return false;
    }

    for (uint32_t i = 0; i < model->config.layer_count; ++i)
    {
        DecoderLayer *layer = &model->layers[i];
        if (!decoder_layer_forward(layer, streams, hidden_count, hidden))
        {
            free(streams);
            free(hidden);
            return false;
        }
    }

    free(streams);
    free(hidden);
    return false;
}

bool model_init(Model *model, ModelConfig config)
{
    if (config.layer_count == 0)
    {
        return false;
    }

    DecoderLayer *layers = calloc(config.layer_count, sizeof *layers);
    if (layers == NULL)
    {
        return false;
    }
    *model = (Model){.config = config, .layers = layers};
    return true;
}

void model_destroy(Model *model)
{
    free(model->layers);
    *model = (Model){0};
}
