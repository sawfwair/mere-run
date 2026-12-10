#if os(macOS)
// Adapted from ming-image-swift (MIT), Copyright (c) 2026 Xocialize.
import Foundation
import MLX

public final class MingLayerPipeline {
    public let root: URL
    public let dit: MingDiffusionTransformer
    public let vae: MingVAE
    public let schedulerConfig: MingSchedulerConfig
    public var ditDtype: DType { ditWeightDtype }
    let ditWeightDtype: DType

    public init(root: URL, ditDtype: DType = .bfloat16, vaeDtype: DType = .float32) throws {
        self.root = root
        self.ditWeightDtype = ditDtype
        dit = try MingWeights.loadTransformer(root: root, dtype: ditDtype)
        vae = try MingWeights.loadVAE(root: root, dtype: vaeDtype)
        schedulerConfig = try MingConfigs.load(MingSchedulerConfig.self,
                                               root.appendingPathComponent("scheduler/scheduler_config.json"))
    }

    // MARK: stage 3 — decode

    /// latents [1, 16, h, w] → (vaeIn [1, 16, 1, h, w], rgba [H, W, 4] uint8) with the reference's
    /// VaeImageProcessor postprocess (denormalize, clamp, ×255, round half-to-even).
    public func decode(_ latents: MLXArray) -> (vaeIn: MLXArray, rgba: MLXArray) {
        let z = vae.toVAESpace(latents.asType(.float32)).expandedDimensions(axis: 2)
        let img = vae.decodeTiled(z)[0, 0..., 0].asType(.float32)              // [4, H, W] in [−1, 1]; untiled ≤ 1024 bucket
        let u8 = round(clip(img / 2 + 0.5, min: 0, max: 1) * 255).asType(.uint8).transposed(1, 2, 0)
        eval(u8)
        return (z, u8)
    }
}
#endif
