#if os(macOS)
import Foundation
import MLX

package enum MingLayerDecomposition {
    package struct Result: Sendable {
        package let pngs: [Data]
        package let width: Int
        package let height: Int
    }

    package static func run(
        input: URL, root: URL, prompt: String, layerCount: Int, resolution: Int, seed: UInt64, steps: Int, guidance: Float,
        progress: (@Sendable (String, Int, Int) -> Void)? = nil
    ) async throws -> Result {
        defer { MLX.Memory.clearCache() }
        try Task.checkCancellation()
        let image = try MingImageIO.straightRGBA(at: input)
        progress?("encoding", 0, 1)
        let inputs = try await MingLayerPipeline.encodeLayer(
            rgba: image.pixels, width: image.width, height: image.height, prompt: prompt,
            numLayers: layerCount, resolution: resolution, root: root
        )
        try Task.checkCancellation()
        progress?("loading_model", 0, 1)
        let pipeline = try MingLayerPipeline(root: root)
        let reference = pipeline.referenceLatents(inputs.refPixels)
        let noise = MingLayerPipeline.layerNoise(frames: inputs.frames, size: inputs.diffusionSize, seed: seed)
        let samplingSteps = MingScheduler(config: pipeline.schedulerConfig, steps: steps).effectiveSteps
        progress?("denoising", 0, samplingSteps)
        let latents = try pipeline.denoiseLayers(
            inputs.conditioning, refLatents: reference, noise: noise, steps: steps, guidance: guidance
        ) { completed, total in
            progress?("denoising", completed, total)
        }
        let size = inputs.outputSize
        progress?("decoding", 0, inputs.frames)
        let pngs = try (0..<inputs.frames).map { frame in
            try Task.checkCancellation()
            let rgba = pipeline.decode(latents[0..., frame].expandedDimensions(axis: 0)).rgba
            let pixels = MingLayerPipeline.resizeOutputs([rgba], to: size)[0]
            let png = try MingImageIO.encodePNG(rgba: pixels, width: size.width, height: size.height)
            progress?("decoding", frame + 1, inputs.frames)
            return png
        }
        return Result(pngs: pngs, width: size.width, height: size.height)
    }
}
#endif
