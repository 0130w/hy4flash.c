#include "model.h"
#include "embedding.h"
#include <stdlib.h>

bool model_forward_one(const Model *model, Token token)
{
    uint64_t width = model->token_embd.dims[0];

    if (width == 0 || width > SIZE_MAX / sizeof(float))
    {
        return false;
    }

    size_t hidden_count = (size_t)width;
    float *hidden       = malloc(hidden_count * sizeof *hidden);
    if (hidden == NULL)
    {
        return false;
    }

    if (!cpu_embedding_q8_0(&model->token_embd, token, hidden, hidden_count))
    {
        free(hidden);
        return false;
    }

    free(hidden);
    return false;
}
