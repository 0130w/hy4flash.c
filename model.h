#pragma once

#include "engine.h"
#include "tensor.h"
#include <stdbool.h>

typedef struct
{
    TensorView weight;
    TensorView hc_base;
    TensorView hc_fn;
    TensorView hc_scale;
    TensorView norm;
} OutputHead;

typedef struct
{
    TensorView hc_attn_fn;
    TensorView hc_attn_base;
    TensorView hc_attn_scale;
    TensorView attn_norm;
    TensorView attn_q_a;
    TensorView attn_q_a_norm;
    TensorView attn_q_b;
    TensorView attn_kv_a_mqa;
    TensorView attn_kv_a_norm;
    TensorView attn_k_b;
    TensorView attn_v_b;
} DecoderLayer;

typedef struct
{
    uint32_t layer_count;
} ModelConfig;

// see https://huggingface.co/AngelSlim/Hy4-flash-GGUF/
typedef struct
{
    ModelConfig config;
    TensorView token_embd;
    TensorView per_layer_token_embd;
    DecoderLayer *layers;
    OutputHead output;
} Model;

bool model_forward_one(const Model *model, Token token, bool use_cache);

bool model_init(Model *model, ModelConfig config);

void model_destroy(Model *model);
