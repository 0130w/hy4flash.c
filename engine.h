#pragma once

#include <stddef.h>
#include <stdint.h>

typedef int32_t Token;

typedef uint64_t RequestId;

typedef struct Engine Engine;

typedef struct
{
    uint32_t max_context_tokens;
    uint32_t max_active_requests;
    uint32_t max_batch_tokens;
    uint32_t max_new_tokens;
} EngineConfig;

typedef enum
{
    ENGINE_EVENT_GENTOKEN,
    ENGINE_EVENT_FINISHED
} EngineEventKind;

typedef enum
{
    ENGINE_FINISH_EOS,
    ENGINE_FINISH_LENGTH,
    ENGINE_FINISH_CANCELLED
} EngineFinishReason;

typedef struct
{
    RequestId request_id;
    EngineEventKind kind;

    union
    {
        Token token;               // kind == ENGINE_EVENT_GENTOKEN
        EngineFinishReason reason; // kind == ENGINE_EVENT_FINISHED
    } as;
} EngineEvent;

typedef enum
{
    ENGINE_OK                  = 0,
    ENGINE_ERR_INVALID_ARG     = -1,
    ENGINE_ERR_NO_REQUEST_SLOT = -2,
    ENGINE_ERR_OUT_OF_MEMORY   = -3,
    ENGINE_ERR_FORWARD         = -4,
    ENGINE_ERR_NOT_IMPLEMENTED = -5
} EngineStatus;

Engine *engine_open(const char *const paths[], size_t count, const EngineConfig *config);

int engine_submit(Engine *e, const Token *prompt, size_t n, RequestId *id);

int engine_step(Engine *e, EngineEvent *events, size_t capacity);

void engine_close(Engine *e);
