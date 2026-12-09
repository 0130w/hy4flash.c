#pragma once

#include "engine.h"
#include "tensor.h"
#include <stdbool.h>
#include <stdlib.h>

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
} TransformerBlock;

typedef struct
{
    uint32_t block_count;
} ModelConfig;

// see https://huggingface.co/AngelSlim/Hy4-flash-GGUF/
typedef struct
{
    ModelConfig config;
    TensorView token_embd;
    TensorView per_layer_token_embd;
    TransformerBlock *blocks;
    OutputHead output;
} Model;

bool model_forward_one(const Model *model, Token token);

bool model_init(Model *model, ModelConfig config);

void model_destroy(Model *model);
