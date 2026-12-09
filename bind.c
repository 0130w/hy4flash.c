#include "bind.h"
#include "gguf.h"
#include "model.h"
#include "tensor.h"
#include <stdio.h>
#include <string.h>

static bool bind_tensor(const GgufShard *shards, size_t shard_count, const char *name,
                        TensorView *out)
{
    for (size_t s = 0; s < shard_count; ++s)
    {
        const GgufShard *shard = &shards[s];
        for (uint64_t i = 0; i < shard->header.tensor_count; ++i)
        {
            const GgufTensorInfo *info = &shard->tensors[i];
            if (strcmp(info->name, name) != 0)
            {
                continue;
            }

            GgufTensorRange range;
            if (out->data != NULL ||
                !gguf_tensor_range(info, shard->data_offset, shard->mapped_size, &range))
            {
                return false;
            }

            *out =
                (TensorView){.data   = shard->base + range.file_offset,
                             .nbytes = range.nbytes,
                             .type   = (enum tensor_type)info->type,
                             .n_dims = info->n_dims,
                             .dims = {info->dims[0], info->dims[1], info->dims[2], info->dims[3]}};
        }
    }

    if (out->data == NULL)
    {
        return false;
    }

    return true;
}

static bool bind_transformer_block(TransformerBlock *block, size_t layer, const GgufShard *shards,
                                   size_t shard_count)
{
    char name[64];
    int n = snprintf(name, sizeof name, "blk.%zu.hc_attn_fn.weight", layer);
    if (n == 0 || (size_t)n >= sizeof name)
    {
        return false;
    }
    if (!bind_tensor(shards, shard_count, name, &block->hc_attn_fn))
    {
        return false;
    }

    memset(name, 0, sizeof name);
    return true;
}

static bool bind_output_head(const GgufShard *shards, size_t shard_count)
{
    return true;
}

bool bind_model(Model *model, const GgufShard *shards, size_t shard_count)
{
    if (!bind_tensor(shards, shard_count, "token_embd.weight", &model->token_embd))
    {
        return false;
    }

    if (!bind_tensor(
            shards, shard_count, "per_layer_token_embd.weight", &model->per_layer_token_embd))
    {
        return false;
    }

    for (size_t i = 0; i < model->config.block_count; ++i)
    {
        if (!bind_transformer_block(&model->blocks[i], i, shards, shard_count))
        {
            return false;
        }
    }

    if (!bind_output_head(shards, shard_count))
    {
        return false;
    }

    return true;
}
