#pragma once

#include "gguf.h"
#include "model.h"

#include <stdbool.h>

bool bind_model(Model *model, const GgufShard *shards, size_t shard_count);
