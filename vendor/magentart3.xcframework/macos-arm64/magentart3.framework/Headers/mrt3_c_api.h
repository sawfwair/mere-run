#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MRT3_EXPORT __attribute__((visibility("default")))

typedef struct mrt3_engine mrt3_engine_t;

typedef struct {
    float temperature;
    int32_t top_k;
    float style_guidance;
    float audio_guidance;
    float role_guidance;
    int32_t role;
    int32_t style_levels;
} mrt3_controls_t;

MRT3_EXPORT mrt3_engine_t *mrt3_engine_create(const char *root, char *error, size_t error_capacity);
MRT3_EXPORT void mrt3_engine_destroy(mrt3_engine_t *engine);
MRT3_EXPORT int mrt3_engine_set_text(mrt3_engine_t *engine, const char *prompt, char *error, size_t error_capacity);
MRT3_EXPORT int mrt3_engine_set_style_audio(mrt3_engine_t *engine, const float *mono_16khz, size_t count,
                                          char *error, size_t error_capacity);

// Input and generated output each hold 1,920 interleaved stereo samples per channel.
// Returns 1 for a generated frame, 0 during encoder priming, or -1 on error.
MRT3_EXPORT int mrt3_engine_process(mrt3_engine_t *engine, const float *input, float *output,
                                  mrt3_controls_t controls, char *error, size_t error_capacity);

#ifdef __cplusplus
}
#endif
