#if os(macOS)
// Adapted from ming-image-swift (MIT), Copyright (c) 2026 Xocialize.
// Layer decomposition (Ming-Image-0.2-Design-Layer), mirroring infer.py (task "layer-decompose"),
// BailingMM2NativeForConditionalGeneration.generate and the pipeline's multi-frame path:
//
//   frames   F = N + 1: frame 0 is the composite, frames 1…N the RGBA layers (infer.py saves 1…N)
//   size     resolution bucket 512 or 1024; diffusion size = process_ratio(input).closest,
//            outputs LANCZOS-resized (premultiplied RGBA) to process_ratio(input).resize (the input's aspect)
//   cond     ViT(image) → linear_proj → unit-norm rows spliced into the prompt's image block, then the usual
//            learnable + direct-VLM streams (Conditioner)
//   ref      VAE encode MODE of the bilinear-resized RGBA reference, (z − shift)·scaling → one extra DiT frame
//   sampler  noise [F, 16, h, w] → latents [16, F, h, w]; DiT sees [16, F + 1, h, w] (reference frame last) and
//            returns every frame (multi_frame_output) → keep the first F; CFG 2.0 as pos + s·(pos − neg) with
//            zeroed conditioning for neg (both branches keep the reference frame)
//   decode   frames → batch; each frame decoded independently (T = 1)
import Foundation
import Hub
import MLX
import MLXRandom
import Tokenizers

public struct MingLayerInputs {
    public let numLayers: Int
    public var frames: Int { numLayers + 1 }
    public let diffusionSize: MingSize          // process_ratio(input).closest
    public let outputSize: MingSize             // process_ratio(input).resize — the input's aspect
    public let conditioning: MingConditioning
    public let refPixels: MLXArray              // [1, 4, H, W] in [−1, 1]
}

extension MingLayerPipeline {

    /// Stage 1 for a Layer request — ViT, then the conditioner, each loaded → used → released.
    public static func encodeLayer(rgba: [UInt8], width: Int, height: Int, prompt: String, numLayers: Int,
                                   resolution: Int? = nil, root: URL, dtype: DType = .bfloat16) async throws -> MingLayerInputs {
        let res = MingTask.layerDecompose.resolve(resolution)
        let vin = try MingVisionPreprocess.run(rgba: rgba, width: width, height: height)
        let tokenizerFiles = LanguageModelConfigurationFromHub(modelFolder: root.appendingPathComponent("mllm"))
        guard var tokenizerConfig = try await tokenizerFiles.tokenizerConfig?.dictionary() else {
            throw MingError.config("Missing Bailing tokenizer configuration.")
        }
        // Bailing's published tokenizer.json uses the standard byte-pair encoding backend.
        tokenizerConfig["tokenizer_class"] = Config("PreTrainedTokenizerFast")
        let tok = try await AutoTokenizer.from(
            tokenizerConfig: Config(tokenizerConfig), tokenizerData: tokenizerFiles.tokenizerData
        )
        let ids = tok.encode(text: MingPromptTemplate.render(prompt, imageTokens: [vin.tokenCount]), addSpecialTokens: false)
        func vision() throws -> MLXArray {
            let v = try MingWeights.loadVisionEncoder(root: root, dtype: dtype)
            let embeddings = try v(vin.patches, grid: vin.grid)
            eval(embeddings)
            return embeddings
        }
        try Task.checkCancellation()
        let embeds = try vision()
        MLX.Memory.clearCache()
        func condition() throws -> MingConditioning {
            let c = try MingWeights.loadConditioner(root: root, dtype: dtype)
            let o = c(c.inputs(promptIds: ids, inputGrids: [(vin.grid.temporal, vin.grid.height, vin.grid.width)]), imageEmbeds: embeds)
            eval([o.learnable, o.directVLM].compactMap { $0 }); return o
        }
        try Task.checkCancellation()
        let cond = try condition()
        MLX.Memory.clearCache()
        let (closest, resize) = MingSizes.processRatio(oriH: height, oriW: width, highres: res)
        return MingLayerInputs(numLayers: numLayers, diffusionSize: closest, outputSize: resize,
                               conditioning: cond,
                               refPixels: MingReferenceImage.pixels(rgba: rgba, width: width, height: height, to: closest))
    }

    /// Seeded f32 noise [F, 16, H/8, W/8] for an F-frame Layer run (MLX RNG — not torch's; parity runs
    /// inject the golden noise).
    public static func layerNoise(frames: Int, size: MingSize, seed: UInt64) -> MLXArray {
        precondition(size.width % 16 == 0 && size.height % 16 == 0, "size must be a multiple of 16")
        return MLXRandom.normal([frames, 16, size.height / 8, size.width / 8], key: MLXRandom.key(seed))
    }

    /// The reference frame: [1, 4, H, W] pixels → VAE mode → latent space → [16, 1, h, w].
    public func referenceLatents(_ refPixels: MLXArray) -> MLXArray {
        let mode = vae.encodeMode(refPixels.expandedDimensions(axis: 2))             // [1, 16, 1, h, w]
        let z = vae.toLatentSpace(mode.asType(.float32))[0]
        eval(z)
        return z
    }

    /// Multi-frame denoise. noise: [F, 16, h, w] (the reference draws F frames on the batch axis);
    /// refLatents: [16, 1, h, w]. Returns f32 latents [16, F, h, w].
    public func denoiseLayers(_ cond: MingConditioning, refLatents: MLXArray, noise: MLXArray, steps: Int = 12,
                              guidance: Float = 2.0, progress: ((Int, Int) -> Void)? = nil) throws -> MLXArray {
        let sched = MingScheduler(config: schedulerConfig, steps: steps)
        let dt = ditDtype
        let F = noise.dim(0)
        let c1 = cond.learnable.map { $0[0].asType(dt) }
        let c2 = cond.directVLM.map { $0[0].asType(dt) }
        let r = refLatents.asType(dt)
        var latents = noise.asType(.float32).transposed(1, 0, 2, 3)                 // [16, F, h, w]
        let n = sched.effectiveSteps
        for i in 0..<n {
            try Task.checkCancellation()
            let x = latents.asType(dt)
            let tv = sched.ditTime(i)
            var v: MLXArray
            if guidance > 1 {
                // Evaluate guidance as separate passes over the same reference frame.
                let t = MLXArray([tv])
                let pos = dit([x], t: t, capFeats: [c1], capFeats2: [c2], refX: [r])[0][0..., ..<F].asType(.float32)
                let neg = dit([x], t: t, capFeats: [c1.map { $0 * 0 }], capFeats2: [c2.map { $0 * 0 }], refX: [r])[0][0..., ..<F]
                    .asType(.float32)
                v = pos + guidance * (pos - neg)
            } else {
                v = dit([x], t: MLXArray([tv]), capFeats: [c1], capFeats2: [c2], refX: [r])[0][0..., ..<F].asType(.float32)
            }
            latents = sched.step(i, sample: latents, modelOutput: v)
            eval(latents)
            progress?(i + 1, n)
        }
        return latents
    }

    /// LANCZOS (premultiplied RGBA) resize of decoded frames to the output size — the reference's final step.
    public static func resizeOutputs(_ frames: [MLXArray], to size: MingSize) -> [[UInt8]] {
        frames.map { f in
            let (h, w) = (f.dim(0), f.dim(1))
            return MingPIL.resizeRGBA(f.asArray(UInt8.self), width: w, height: h, outWidth: size.width, outHeight: size.height,
                                      filter: .lanczos)
        }
    }
}

#endif
