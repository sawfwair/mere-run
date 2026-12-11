import Foundation
import MereRunCore
import MLX
import MLXNN
import MLXRandom
@preconcurrency import Tokenizers

struct ACEMusicDiT {
    private struct Backbone: Decodable {
        let text: Q35TextConfig
        init(from decoder: any Swift.Decoder) throws { text = try Q35TextConfig(from: decoder, aceMusicDiffusion: true) }
    }

    private struct Configuration: Decodable {
        struct Sampler: Decodable {
            let shift: Float
            let guidanceMode: String
            let apgMomentum: Float
            let apgEta: Float
            let apgNormThreshold: Float
            let cfgIntervalStart: Float
            let cfgIntervalEnd: Float

            enum CodingKeys: String, CodingKey {
                case shift, guidanceMode = "guidance_mode", apgMomentum = "apg_momentum", apgEta = "apg_eta",
                     apgNormThreshold = "apg_norm_threshold", cfgIntervalStart = "cfg_interval_start",
                     cfgIntervalEnd = "cfg_interval_end"
            }
        }
        let patchSize: Int
        let tower: Backbone
        let textTower: Q35TextConfig
        let sampler: Sampler

        enum CodingKeys: String, CodingKey {
            case patchSize = "patch_size", tower, textTower = "text_tower", sampler
        }
    }

    private struct TextEncoder {
        let embedding: Embedding
        let tower: Q35ACEMusicTower

        init(_ weights: inout ACEMusicWeights, prefix: String, config: Q35TextConfig) throws {
            let norm = try weights.take(prefix + ".norm.weight", [1024], dtype: .bfloat16)
            let table = try weights.take(prefix + ".embed_tokens.weight", [248320, 1024], dtype: .bfloat16)
            embedding = QuantizedEmbedding(weight: table, groupSize: 64, bits: 4, mode: .affine)
            eval(embedding.parameters())
            tower = try Q35ACEMusicTower(
                config: config, weights: weights.extract(prefix + ".transformer."), finalNorm: norm, quantize: true
            )
        }

        func callAsFunction(_ ids: [Int]) throws -> MLXArray {
            guard !ids.isEmpty, ids.allSatisfy({ (0..<248320).contains($0) }) else {
                throw ACEMusicError.invalidCheckpoint("The renderer tokenizer returned invalid input IDs.")
            }
            return tower(embedding(MLXArray(ids).reshaped(1, ids.count)), mask: .causal)[0]
        }
    }

    private let promptEncoder: TextEncoder
    private let lyricEncoder: TextEncoder
    private let backbone: Q35ACEMusicTower
    private let silence: MLXArray
    private let src: ACEMusicLinear
    private let target: ACEMusicLinear
    private let prompt: ACEMusicLinear
    private let lyric: ACEMusicLinear
    private let timeIn: ACEMusicLinear
    private let timeOut: ACEMusicLinear
    private let flow: ACEMusicLinear
    private let projectInWeight: MLXArray
    private let projectInBias: MLXArray
    private let projectOutWeight: MLXArray
    private let projectOutBias: MLXArray
    private let maskTable: MLXArray
    private let timeTable: MLXArray
    private let musicTable: MLXArray
    private let musicProjection: MLXArray
    private let vocal: MLXArray
    private let frequencies: MLXArray
    private let sampler: Configuration.Sampler
    private let promptNull: MLXArray
    private let lyricNull: MLXArray

    struct Condition {
        let text: MLXArray
        let unconditional: MLXArray?
    }

    init(directory: URL) throws {
        let config = try JSONDecoder().decode(
            Configuration.self, from: Data(contentsOf: directory.appendingPathComponent("config.json"))
        )
        guard config.patchSize == 1, config.tower.text.hiddenSize == 2048, config.tower.text.intermediateSize == 6144,
              config.textTower.hiddenSize == 1024, config.textTower.intermediateSize == 3584,
              config.textTower.vocabSize == 248320, config.sampler.shift.isFinite, config.sampler.shift > 0 else {
            throw ACEMusicError.invalidCheckpoint("Unsupported Flash DiT configuration.")
        }
        self.sampler = config.sampler
        var weights = ACEMusicWeights(arrays: try loadArrays(url: directory.appendingPathComponent("weights.safetensors")))
        promptEncoder = try TextEncoder(&weights, prefix: "prompt_encoder", config: config.textTower)
        lyricEncoder = try TextEncoder(&weights, prefix: "lyrics_encoder", config: config.textTower)
        let norm = try weights.take("model.final_norm.weight", [2048], dtype: .bfloat16)
        let refiners = try Self.extractRefiners(from: &weights)
        backbone = try Q35ACEMusicTower(config: config.tower.text, weights: weights.extract("model.transformer."),
                                        finalNorm: norm, refiners: refiners)
        silence = try weights.take("silence_latents", [1, 10000, 128], dtype: .float32)[0, 0..<768, 0...].asType(.bfloat16)
        src = try ACEMusicLinear(&weights, "model.src_proj", input: 128, output: 2048, dtype: .bfloat16)
        target = try ACEMusicLinear(&weights, "model.target_proj", input: 128, output: 2048, dtype: .bfloat16)
        prompt = try ACEMusicLinear(&weights, "model.prompt_proj", input: 1024, output: 2048, dtype: .bfloat16)
        lyric = try ACEMusicLinear(&weights, "model.lyric_proj", input: 1024, output: 2048, dtype: .bfloat16)
        timeIn = try ACEMusicLinear(&weights, "model.t_embed.mlp.0", input: 256, output: 2048, dtype: .bfloat16)
        timeOut = try ACEMusicLinear(&weights, "model.t_embed.mlp.2", input: 2048, output: 2048, dtype: .bfloat16)
        flow = try ACEMusicLinear(&weights, "model.flow_head", input: 2048, output: 128, dtype: .bfloat16)
        projectInWeight = try weights.take("model.proj_in.weight", [2048, 8192, 1], dtype: .bfloat16)[.ellipsis, 0].T
        projectInBias = try weights.take("model.proj_in.bias", [2048], dtype: .bfloat16)
        projectOutWeight = try weights.take("model.proj_out.weight", [2048, 2048, 1], dtype: .bfloat16)[.ellipsis, 0]
        projectOutBias = try weights.take("model.proj_out.bias", [2048], dtype: .bfloat16)
        maskTable = try weights.take("model.embeddings.mask_embed.weight", [2, 2048], dtype: .bfloat16)
        timeTable = try weights.take("model.embeddings.time_embed.weight", [4096, 2048], dtype: .bfloat16)
        musicTable = try weights.take("model.embeddings.ace_music_token_embed.weight", [32768, 512], dtype: .bfloat16)
        musicProjection = try weights.take("model.embeddings.ace_music_token_proj.weight", [2048, 512], dtype: .bfloat16).T
        vocal = try weights.take("model.vocal_ref_encoder.null_token", [1, 1, 2048], dtype: .bfloat16).reshaped(1, 2048)
        promptNull = try weights.take("prompt_null_emb", [1, 1024], dtype: .bfloat16)
        lyricNull = try weights.take("lyrics_null_emb", [1, 1024], dtype: .bfloat16)
        try weights.finish()
        frequencies = exp(arange(128, dtype: .float32) * (-log(Float(10_000)) / 128))
        eval(silence, projectInWeight, projectOutWeight, frequencies)
    }

    private static func extractRefiners(from weights: inout ACEMusicWeights) throws -> [Int: Q35ACEMusicRefiner] {
        var result: [Int: Q35ACEMusicRefiner] = [:]
        for index in 18..<24 {
            let prefix = "model.transformer.layers.\(index).refiner_"
            let key = try weights.take(prefix + "key", [16, 2048], dtype: .bfloat16)
            let value = try weights.take(prefix + "value", [16, 2048], dtype: .bfloat16)
            let scale = try weights.take(prefix + "scale", [], dtype: .float32)
            result[index] = Q35ACEMusicRefiner(key: key, value: value, scale: scale, heads: index % 4 == 3 ? 8 : 16)
        }
        return result
    }

    func condition(_ plan: ACEMusicPlan, tokenizer: any Tokenizer) throws -> Condition {
        let (caption, words) = plan.rendererPrompts()
        let captionIDs = Array(tokenizer.encode(text: caption, addSpecialTokens: false).prefix(512))
        let lyricIDs = Array(tokenizer.encode(text: words, addSpecialTokens: false).prefix(2048))
        let states = try [prompt(promptEncoder(captionIDs)), lyric(lyricEncoder(lyricIDs)), vocal]
        let text = concatenated(states, axis: 0)
        let unconditional: MLXArray? = plan.request.options.guidance == 1 ? nil : concatenated([
            prompt(broadcast(promptNull, to: [captionIDs.count, 1024])),
            lyric(broadcast(lyricNull, to: [lyricIDs.count, 1024])), vocal,
        ], axis: 0)
        eval([text] + [unconditional].compactMap { $0 })
        return Condition(text: text, unconditional: unconditional)
    }

    func render(
        _ codes: ArraySlice<Int>, condition: Condition, reference: MLXArray, seed: UInt64,
        options: ACEMusicOptions, lockedReference: Bool = false
    ) throws -> MLXArray {
        let frames = codes.count
        let size = 768
        guard (1...size).contains(frames), let last = codes.last, reference.dim(0) < frames,
              codes.allSatisfy({ (0..<32768).contains($0) }) else {
            throw ACEMusicError.invalidRequest("Invalid Flash DiT window.")
        }
        let musicIDs = MLXArray(Array(codes) + Array(repeating: last, count: size - frames))
        let music = matmul(musicTable[musicIDs], musicProjection)
        let marks = MLXArray((0..<size).map { $0.isMultiple(of: 5) ? $0 / 5 + 1 : 0 })
        let fixed = concatenated([src(silence), broadcast(maskTable[1], to: [size, 2048]), timeTable[marks]], axis: 1)
        let audioStart = condition.text.dim(0) + 1
        let endpoint = audioStart + frames
        let positions = arange(audioStart + size)
        let reverse = MLX.where(positions .< endpoint, endpoint - 1 - positions, positions)
        let valid = (arange(size) .< frames).reshaped(1, size, 1)
        let attention = MLX.where(positions .< endpoint, MLXArray(Float(0)), MLXArray(-Float.infinity))
            .asType(.bfloat16).reshaped(1, 1, 1, audioStart + size)
        let noise = MLXRandom.normal([size, 128], key: MLXRandom.key(seed))
        let overlap = reference.dim(0)
        let redo = lockedReference ? 0 : min(overlap, options.redoFrames)
        let locked = overlap - redo
        eval(fixed, music, attention, noise, reverse)
        var momentum = MLXArray.zeros([size, 128], dtype: .bfloat16)
        let steps = options.steps ?? options.solver.defaultSteps
        let validRows = valid.reshaped(size, 1)
        let result = try ACEMusicSolver.integrate(
            noise, shift: sampler.shift, kind: options.solver, steps: steps
        ) { current, time, step, midpoint in
            let input = locked == 0 ? current : concatenated([
                (1 - time) * reference[0..<locked, 0...] + time * noise[0..<locked, 0...],
                current[locked..., 0...],
            ], axis: 0)
            let joined = concatenated([target(input.asType(.bfloat16)), fixed], axis: 1)
            let embedded = addMM(projectInBias, joined, projectInWeight) + music
            let angles = frequencies * time
            let t = concatenated([cos(angles), sin(angles)], axis: 0).reshaped(1, 256).asType(.bfloat16)
            let timeState = timeOut(silu(timeIn(t)))
            func prediction(text: MLXArray) -> MLXArray {
                let sequence = concatenated([text, timeState, embedded], axis: 0).expandedDimensions(axis: 0)
                let hidden = backbone(sequence, mask: .array(attention), reverse: reverse, audioStart: audioStart, valid: valid)
                return flow(addMM(projectOutBias, hidden[0, audioStart..., 0...], projectOutWeight))
            }
            let conditional = prediction(text: condition.text)
            let fraction = Float(step) / Float(steps)
            var velocity = conditional
            if let unconditionalText = condition.unconditional,
               fraction >= sampler.cfgIntervalStart, fraction < sampler.cfgIntervalEnd {
                let unconditional = prediction(text: unconditionalText)
                if sampler.guidanceMode == "cfg" {
                    velocity = unconditional + options.guidance * (conditional - unconditional)
                } else {
                    let delta = ((conditional - unconditional) + sampler.apgMomentum * momentum) * validRows
                    let original = delta.asType(.float32)
                    let magnitude = sqrt(square(original).sum(axis: 0))
                    let factor = sampler.apgNormThreshold > 0
                        ? minimum(1, sampler.apgNormThreshold / maximum(magnitude, 1e-12)).asType(delta.dtype)
                        : MLXArray(1).asType(delta.dtype)
                    let limited = (delta * factor).asType(.float32)
                    let direction = conditional.asType(.float32) * validRows
                    let unit = direction / maximum(sqrt(square(direction).sum(axis: 0)), 1e-12)
                    let parallel = (limited * unit).sum(axis: 0) * unit
                    let perpendicular = (limited - parallel).asType(conditional.dtype)
                    velocity = conditional + (options.guidance - 1) * (perpendicular + sampler.apgEta * parallel.asType(conditional.dtype))
                    if !midpoint {
                        momentum = delta
                        eval(momentum)
                    }
                }
            }
            return MLX.where(validRows, velocity.asType(.float32), MLXArray.zeros([size, 128]))
        }
        guard redo > 0 else {
            return concatenated([reference, result[locked..<frames, 0...]], axis: 0)
        }
        let blend = linspace(0.0, 1.0, count: redo).reshaped(redo, 1)
        return concatenated([
            reference[0..<locked, 0...],
            reference[locked..<overlap, 0...] * (1 - blend) + result[locked..<overlap, 0...] * blend,
            result[overlap..<frames, 0...],
        ], axis: 0)
    }
}
