// Implements the published MRT3 batch-one MLX export contract.
// Reference: magenta-realtime/magenta_rt/mlx/system.py (Apache-2.0).

#include "mrt3_c_api.h"
#include <magentart/mlx_engine.h>
#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

namespace mx = mlx::core;
namespace fs = std::filesystem;

namespace {
constexpr int frame_samples = 1920;
constexpr int input_codebooks = 8;
constexpr int output_codebooks = 12;
constexpr int style_codebooks = 12;
constexpr int token_offset = 7;
constexpr int masked = token_offset - 1;

using Arrays = std::vector<mx::array>;
using Model = std::function<Arrays(const Arrays &)>;

void report(char *error, size_t capacity, const std::exception &exception) {
    if (capacity > 0) {
        std::snprintf(error, capacity, "%s", exception.what());
    }
}

Model import_model(const fs::path &path) {
    return [model = mx::import_function(path.string())](const Arrays &args) {
        return model(args);
    };
}

Arrays load_state(const fs::path &path, bool transformer) {
    auto [tensors, metadata] = mx::load_safetensors(path.string());
    if (transformer &&
        (metadata["signature_cond_size"] != "21" ||
         metadata["signature_num_float_scales"] != "3" ||
         metadata["signature_num_negative_inputs"] != "0" ||
         metadata["signature_has_dad_alpha"] != "true" ||
         metadata["signature_supports_batch1"] != "true" ||
         metadata["output_tokens"] != "true")) {
        throw std::runtime_error("Unsupported MRT3 batch-one export signature");
    }
    Arrays state;
    state.reserve(tensors.size());
    for (size_t index = 0; index < tensors.size(); ++index) {
        state.push_back(tensors.at("state_" + std::to_string(index)));
    }
    mx::eval(state);
    return state;
}
}  // namespace

struct mrt3_engine {
    explicit mrt3_engine(const fs::path &root)
        : encoder(import_model(root / "resources/spectrostream/spectrostream_encoder_step.mlxfn")),
          model(import_model(root / "models/mrt3_base/mrt3_base.mlxfn")),
          encoder_state(load_state(root / "resources/spectrostream/spectrostream_encoder_step_state.safetensors", false)),
          model_state(load_state(root / "models/mrt3_base/mrt3_base_state.safetensors", true)) {
        if (!musiccoca.init_assets((root / "resources").c_str())) {
            throw std::runtime_error("Failed to initialize MRT3 MusicCoCa assets");
        }
        musiccoca.set_use_musiccoca_mapper(true);
        style.fill(-1);

        // Materialize the imported weights before compilation. Warm up both
        // graphs on copies so the first real input retains its initial state.
        std::array<float, frame_samples * 2> silence{};
        auto encoder_copy = encoder_state;
        auto model_copy = model_state;
        encode(silence.data(), encoder_copy);
        synthesize(mrt3_controls_t{1, 30, 1.4f, 0.6f, 3.6f, -1, 6}, nullptr, model_copy);
        encoder = mx::compile(encoder);
        model = mx::compile(model);
        encoder_copy = encoder_state;
        model_copy = model_state;
        encode(silence.data(), encoder_copy);
        synthesize(mrt3_controls_t{1, 30, 1.4f, 0.6f, 3.6f, -1, 6}, nullptr, model_copy);
    }

    std::array<int32_t, input_codebooks> encode(const float *input, Arrays &state) {
        Arrays args{mx::array(input, {1, frame_samples, 2}, mx::float32)};
        args.insert(args.end(), state.begin(), state.end());
        auto outputs = encoder(args);
        outputs[0] = mx::astype(outputs[0], mx::int32);
        mx::eval(outputs);
        std::array<int32_t, input_codebooks> codes;
        std::copy_n(outputs[0].data<int32_t>(), input_codebooks, codes.begin());
        state.assign(outputs.begin() + 1, outputs.end());
        return codes;
    }

    mx::array synthesize(mrt3_controls_t controls, const int32_t *codes, Arrays &state) {
        std::array<int32_t, style_codebooks + input_codebooks + 1> condition;
        condition.fill(masked);
        for (int i = 0; i < controls.style_levels; ++i) {
            condition[i] = style[i] + token_offset;
        }
        if (codes) {
            for (int i = 0; i < input_codebooks; ++i) {
                condition[style_codebooks + i] = codes[i] + token_offset;
            }
        }
        condition.back() = controls.role + token_offset;
        Arrays args{
            mx::array(condition.data(), {1, 1, static_cast<int>(condition.size())}, mx::int32),
            mx::array({controls.temperature}, mx::float32),
            mx::array({controls.top_k}, mx::int32),
            mx::array({1.0f}, mx::float32),  // DAD alpha
            mx::array({controls.style_guidance}, mx::float32),
            mx::array({controls.audio_guidance}, mx::float32),
            mx::array({controls.role_guidance}, mx::float32),
            mx::full({1, output_codebooks}, -1, mx::int32),  // sample each output codebook
        };
        args.insert(args.end(), state.begin(), state.end());
        auto outputs = model(args);
        outputs[0] = mx::reshape(mx::astype(outputs[0], mx::float32), {2, frame_samples});
        mx::eval(outputs);
        auto audio = outputs[0];
        state.assign(outputs.begin() + 2, outputs.end());
        return audio;
    }

    void set_style(const std::vector<int> &tokens) {
        if (tokens.size() != style.size()) {
            throw std::runtime_error("MusicCoCa returned the wrong number of tokens");
        }
        std::copy(tokens.begin(), tokens.end(), style.begin());
    }

    Model encoder;
    Model model;
    Arrays encoder_state;
    Arrays model_state;
    magentart::core::MLXEngine musiccoca;
    std::array<int32_t, style_codebooks> style;
    bool primed = false;
};

mrt3_engine_t *mrt3_engine_create(const char *root, char *error, size_t capacity) {
    try {
        return new mrt3_engine(root);
    } catch (const std::exception &exception) {
        report(error, capacity, exception);
        return nullptr;
    }
}

void mrt3_engine_destroy(mrt3_engine_t *engine) {
    delete engine;
}

int mrt3_engine_set_text(mrt3_engine_t *engine, const char *prompt, char *error, size_t capacity) {
    try {
        std::array<float, magentart::core::kMusicCoCaEmbeddingDim> embedding;
        std::vector<int> tokens;
        if (!engine->musiccoca.encode_text_embedding(prompt, embedding.data()) ||
            !engine->musiccoca.quantize_musiccoca_embedding(embedding.data(), tokens)) {
            throw std::runtime_error("MRT3 text style encoding failed");
        }
        engine->set_style(tokens);
        return 0;
    } catch (const std::exception &exception) {
        report(error, capacity, exception);
        return -1;
    }
}

int mrt3_engine_set_style_audio(mrt3_engine_t *engine, const float *samples, size_t count,
                              char *error, size_t capacity) {
    try {
        std::array<float, magentart::core::kMusicCoCaEmbeddingDim> embedding;
        std::vector<int> tokens;
        if (!engine->musiccoca.encode_audio_embedding(samples, count, embedding.data()) ||
            !engine->musiccoca.quantize_musiccoca_embedding(embedding.data(), tokens)) {
            throw std::runtime_error("MRT3 audio style encoding failed");
        }
        engine->set_style(tokens);
        return 0;
    } catch (const std::exception &exception) {
        report(error, capacity, exception);
        return -1;
    }
}

int mrt3_engine_process(mrt3_engine_t *engine, const float *input, float *output,
                       mrt3_controls_t controls, char *error, size_t capacity) {
    try {
        auto codes = engine->encode(input, engine->encoder_state);
        if (!engine->primed) {
            engine->primed = true;
            return 0;
        }
        const auto audio = engine->synthesize(controls, codes.data(), engine->model_state);
        const auto *samples = audio.data<float>();
        for (int i = 0; i < frame_samples; ++i) {
            output[i * 2] = samples[i] / 32768.0f;
            output[i * 2 + 1] = samples[i + frame_samples] / 32768.0f;
        }
        return 1;
    } catch (const std::exception &exception) {
        report(error, capacity, exception);
        return -1;
    }
}
