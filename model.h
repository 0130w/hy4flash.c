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
} TransformerBlock;

typedef struct
{
    uint32_t block_count;
} ModelConfig;

// see https://huggingface.co/AngelSlim/Hy4-flash-GGUF/
typedef struct
{
    TensorView token_embd;
    TensorView per_layer_token_embd;
    TransformerBlock *blocks;
    OutputHead output;
} Model;

bool model_forward_one(const Model *model, Token token);
