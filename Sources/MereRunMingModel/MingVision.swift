#if os(macOS)
// Adapted from ming-image-swift (MIT), Copyright (c) 2026 Xocialize.
// Layer / edit path — the input image through the MLLM's vision tower, mirroring
// BailingMM2NativeForConditionalGeneration.extract_image_feature (reference modeling_bailingmm2.py):
//
//   preprocess  RGBA → convert("RGB") (alpha DROPPED, not composited) → fetch_image smart_resize
//               (factor 28, 4·28²…1024·28² px) + PIL bicubic → image-processor smart_resize (min = max =
//               451,584 px from preprocessor_config) + PIL bicubic → /255 → CLIP mean/std → Qwen2-VL patchify
//               (temporal patch 2 duplicates the frame; merge 2) — Pillow-exact via MingPIL (PILResampleTests)
//   ViT         Qwen2.5-ViT (depth 32, hidden 1280, window 112, full-attn blocks 7/15/23/31) + merger →
//               out_hidden 8192 — LIFTED from qwen25vl-mlx-swift's parity-locked public QwenVisionTower
//   head        linear_proj = Linear(8192→2048) · GELU(erf) · Linear(2048→2048), then F.normalize (unit L2 rows)
//
// Keys: `vision.*` (patch_embed conv3d transposed by the loader) and `linear_proj.{0,2}.*` in mllm/.
import Foundation
import MLX
import MLXNN
import MereRunTextEncoder

/// linear_proj — Sequential(Linear, GELU, Linear). The checkpoint's indices 0 and 2 are remapped to
/// named children by MingWeights.mapVisionKey: mlx-swift unflattens numeric path components into ARRAY
/// slots, so named keys "0"/"2" would never receive them (a header-only key contract cannot see this —
/// flattened strings match either way; the S4b load caught it).
public final class MingLinearProj: Module {
    @ModuleInfo(key: "fc0") var fc0: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    init(inDim: Int, hidden: Int) {
        _fc0.wrappedValue = Linear(inDim, hidden, bias: true)
        _fc2.wrappedValue = Linear(hidden, hidden, bias: true)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { fc2(gelu(fc0(x))) }
}

/// The vision encoder as it sits in the checkpoint: `vision.*` + `linear_proj.*`.
public final class MingVisionEncoder: Module {
    @ModuleInfo(key: "vision") var vision: QwenVisionTower
    @ModuleInfo(key: "linear_proj") var linearProj: MingLinearProj

    public init(vision c: MingVisionConfig, llmHidden: Int) {
        let tower = QwenVisionTower(configuration: .init(
            depth: c.depth, embedDim: c.hiddenSize, mlpHiddenDim: c.intermediateSize,
            mlpStyle: .gated, numHeads: c.numHeads, patchSize: c.patchSize,
            temporalPatchSize: c.temporalPatchSize, spatialMergeSize: c.spatialMergeSize,
            inChannels: c.inChannels, outHiddenDim: c.outHiddenSize, windowSize: c.windowSize,
            fullAttentionBlockIndices: c.fullattBlockIndexes, normBias: false, usesRMSNorm: true
        ))
        tower.useCheckpointPatchProjection()
        _vision.wrappedValue = tower
        _linearProj.wrappedValue = MingLinearProj(inDim: c.outHiddenSize, hidden: llmHidden)
    }

    /// patches [N, 3·2·14·14], grid (t, h, w) → (ViT merger output [N/4, 8192], unit-norm embeddings [N/4, llmHidden] f32).
    public func features(_ patches: MLXArray, grid: QwenVisionGrid) throws -> (vit: MLXArray, embeds: MLXArray) {
        let dt = linearProj.fc0.weight.dtype
        let vit = try vision(patchInputs: patches.asType(dt), grid: [grid]).hiddenStates
        let feats = linearProj(vit).asType(.float32)
        return (vit, feats / maximum(sqrt((feats * feats).sum(axis: -1, keepDims: true)), MLXArray(Float(1e-12))))
    }

    public func callAsFunction(_ patches: MLXArray, grid: QwenVisionGrid) throws -> MLXArray { try features(patches, grid: grid).embeds }
}

public struct MingVisionInput {
    public let patches: MLXArray       // [gridT·gridH·gridW, 1176] f32
    public let grid: QwenVisionGrid               // ViT grid (before the 2×2 merge)
    public var tokenCount: Int { grid.temporal * grid.height * grid.width / 4 }
}

public enum MingVisionPreprocess {
    public static let imageMean: [Float] = [0.48145466, 0.4578275, 0.40821073]
    public static let imageStd: [Float] = [0.26862954, 0.26130258, 0.27577711]

    /// rgba: interleaved RGBA8 (straight alpha), row-major.
    public static func run(rgba: [UInt8], width: Int, height: Int) throws -> MingVisionInput {
        var rgb = MingPIL.dropAlpha(rgba), w = width, h = height
        let s1 = try MingSizes.smartResizeFetch(height: h, width: w)
        rgb = MingPIL.resampleBands(rgb, width: w, height: h, channels: 3, outWidth: s1.width, outHeight: s1.height, filter: .bicubic)
        (w, h) = (s1.width, s1.height)
        let s2 = try MingSizes.smartResizeProcessor(height: h, width: w)
        rgb = MingPIL.resampleBands(rgb, width: w, height: h, channels: 3, outWidth: s2.width, outHeight: s2.height, filter: .bicubic)
        (w, h) = (s2.width, s2.height)
        // HF rescale: (uint8 as f64) · (1/255) → f32; normalize (x − mean)/std in f32; channels-first for patchify
        var x = MLXArray(rgb.map { Float(Double($0) * (1.0 / 255.0)) }, [h, w, 3])
        x = (x - MLXArray(imageMean)) / MLXArray(imageStd)
        let grid = QwenVisionGrid(temporal: 1, height: h / 14, width: w / 14)
        let patches = x.transposed(2, 0, 1)
            .reshaped(3, h / 28, 2, 14, w / 28, 2, 14)
            .transposed(1, 4, 2, 5, 0, 3, 6)
            .reshaped(grid.height * grid.width, 3, 1, 14, 14)
        let frames = concatenated([patches, patches], axis: 2).reshaped(1, grid.height * grid.width, 1176)
        return MingVisionInput(patches: frames, grid: grid)
    }
}

/// The VAE-side reference image: transform_reference_images (RGBA, torchvision→PIL bilinear resize to the
/// diffusion bucket, to_tensor /255 in f32, (x − 0.5)·2) → [1, 4, H, W] f32 in [−1, 1].
public enum MingReferenceImage {
    public static func pixels(rgba: [UInt8], width: Int, height: Int, to size: MingSize) -> MLXArray {
        let r = MingPIL.resizeRGBA(rgba, width: width, height: height, outWidth: size.width, outHeight: size.height, filter: .bilinear)
        let f = r.map { (Float($0) / 255 - 0.5) * 2 }
        return MLXArray(f, [size.height, size.width, 4]).transposed(2, 0, 1).expandedDimensions(axis: 0)
    }
}

#endif
