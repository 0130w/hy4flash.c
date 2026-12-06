#include "engine.h"
#include <stdio.h>
#include <stdlib.h>

int main(void)
{
    const EngineConfig config = {
        .max_context_tokens  = 4096,
        .max_active_requests = 4,
        .max_batch_tokens    = 128,
        .max_new_tokens      = 256,
    };

    const char *paths[] = {
        "Hy4-flash-Q4_K_M-00001-of-00002.gguf",
        "Hy4-flash-Q4_K_M-00002-of-00002.gguf",
    };

    Engine *engine = engine_open(paths, sizeof paths / sizeof paths[0], &config);

    if (engine == NULL)
    {
        fputs("failed to load model\n", stderr);
        return EXIT_FAILURE;
    }

    const Token prompts[][3] = {
        {101, 102, 103},
        {201, 202, 203},
        {301, 302, 303},
    };

    const size_t total = sizeof prompts / sizeof prompts[0];

    size_t next = 0; // Index of the next request to submit.
    size_t live = 0; // Number of submitted requests still in progress.
    int status  = EXIT_SUCCESS;

    while (next < total || live)
    {
        while (next < total && live < config.max_active_requests)
        {
            RequestId id;
            if (engine_submit(engine, prompts[next], 3, &id) != 0)
            {
                fputs("failed to submit request\n", stderr);
                status = EXIT_FAILURE;
                goto cleanup;
            }
            ++next;
            ++live;
        }

        EngineEvent events[16];
        int count = engine_step(engine, events, 16);
        if (count < 0)
        {
            fputs("failed to forward inference\n", stderr);
            status = EXIT_FAILURE;
            goto cleanup;
        }

        for (int i = 0; i < count; ++i)
        {
            const EngineEvent *engine_event = &events[i];

            switch (engine_event->kind)
            {
                case ENGINE_EVENT_GENTOKEN:
                    break;

                case ENGINE_EVENT_FINISHED:
                    --live;
                    break;
            }
        }
    }
cleanup:
    engine_close(engine);
    return status;
}
