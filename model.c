#include "model.h"
#include "byte_read.h"
#include "embedding.h"
#include "matvec.h"
#include "rms_norm.h"
#include "rope.h"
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

    const float pre_scale  = read_f32_le(layer->hc_attn_scale.data);
    const float post_scale = read_f32_le(layer->hc_attn_scale.data + sizeof(float));
    const float hc_eps     = 1e-6f;

    float pre[4];
    for (size_t r = 0; r < 4; ++r)
    {
        const float pre_base  = read_f32_le(layer->hc_attn_base.data + r * sizeof(float));
        const float post_base = read_f32_le(layer->hc_attn_base.data + (4 + r) * sizeof(float));

        pre[r]  = sigmoid(pre_scale * mixes[r] + pre_base) + hc_eps;
        post[r] = 2.f * sigmoid(post_scale * mixes[4 + r] + post_base) + hc_eps;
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

static bool attn_project_q(const DecoderLayer *layer, const float *hidden, size_t hidden_count,
                           float *q, size_t q_count)
{
    const uint64_t q_lora_rank = layer->attn_q_a.dims[1];
    if (q_lora_rank == 0 || q_lora_rank > SIZE_MAX / sizeof(float))
    {
        return false;
    }

    float *q_a = malloc((size_t)q_lora_rank * sizeof *q_a);
    if (q_a == NULL)
    {
        return false;
    }

    if (!matvec(&layer->attn_q_a, hidden, hidden_count, q_a, (size_t)q_lora_rank))
    {
        free(q_a);
        return false;
    }

    if (!rms_norm(q_a, (size_t)q_lora_rank, &layer->attn_q_a_norm, 1e-5f, q_a))
    {
        free(q_a);
        return false;
    }

    if (!matvec(&layer->attn_q_b, q_a, (size_t)q_lora_rank, q, q_count))
    {
        free(q_a);
        return false;
    }

    free(q_a);
    return true;
}

static bool attn_project_kv(const DecoderLayer *layer, const float *hidden, size_t hidden_count,
                            const float *rope_cos, const float *rope_sin, size_t rope_pairs,
                            float *k, size_t k_count, float *v, size_t v_count)
{
    if (layer == NULL || hidden == NULL || hidden_count == 0 || rope_cos == NULL ||
        rope_sin == NULL || v == NULL)
    {
        return false;
    }

    const uint64_t projected_count = layer->attn_kv_a_mqa.dims[1];
    const TensorView *kv_a_norm    = &layer->attn_kv_a_norm;
    const uint64_t kv_lora_rank    = kv_a_norm->dims[0];
    if (projected_count > SIZE_MAX / sizeof(float) || kv_lora_rank == 0 ||
        kv_lora_rank >= projected_count)
    {
        return false;
    }

    const uint64_t rope_dim = projected_count - kv_lora_rank;
    if (rope_dim % 2 != 0 || rope_pairs != rope_dim / 2)
    {
        return false;
    }

    const TensorView *v_b     = &layer->attn_v_b;
    const uint64_t head_count = v_b->dims[2];
    const uint64_t v_head_dim = v_b->dims[1];
    if (v_b->data == NULL || head_count == 0 || v_head_dim == 0 ||
        v_head_dim > v_count / head_count || v_b->nbytes % head_count != 0)
    {
        return false;
    }

    float *kv_a = malloc(projected_count * sizeof *kv_a);
    if (kv_a == NULL)
    {
        return false;
    }

    if (!matvec(&layer->attn_kv_a_mqa, hidden, hidden_count, kv_a, projected_count))
    {
        free(kv_a);
        return false;
    }

    // Normalize the first 512 values (the shared KV latent) in place.
    // The trailing 64 key components receive RoPE later and are shared across heads.
    if (!rms_norm(kv_a, kv_lora_rank, kv_a_norm, 1e-5f, kv_a))
    {
        free(kv_a);
        return false;
    }

    const float *kv_latent = kv_a;
    float *kv_rot          = kv_a + kv_lora_rank;

    rope(kv_rot, rope_cos, rope_sin, rope_pairs);

    const size_t head_bytes = v_b->nbytes / head_count;

    for (size_t h = 0; h < head_count; ++h)
    {
        TensorView weight = *v_b;
        weight.data       = v_b->data + h * head_bytes;
        weight.n_dims     = 2;
        weight.nbytes     = head_bytes;
        float *v_head     = v + h * v_head_dim;
        if (!matvec(&weight, kv_latent, kv_lora_rank, v_head, v_head_dim))
        {
            free(kv_a);
            return false;
        }
    }

    free(kv_a);
    return true;
}

static bool attn_forward(const DecoderLayer *layer, const float *hidden, size_t hidden_count)
{
    if (layer == NULL || hidden == NULL || hidden_count == 0)
    {
        return false;
    }

    const uint64_t q_count = layer->attn_q_b.dims[1];
    if (q_count == 0 || q_count > SIZE_MAX / sizeof(float))
    {
        return false;
    }

    float *q = malloc((size_t)q_count * sizeof *q);
    if (q == NULL)
    {
        return false;
    }

    if (!attn_project_q(layer, hidden, hidden_count, q, (size_t)q_count))
    {
        free(q);
        return false;
    }

    free(q);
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

    if (!rms_norm(hidden, hidden_count, &layer->attn_norm, 1e-5f, hidden))
    {
        return false;
    }

    if (!attn_forward(layer, hidden, hidden_count))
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
