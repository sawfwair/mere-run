#if os(macOS)
// Adapted from ming-image-swift (MIT), Copyright (c) 2026 Xocialize.
// Ming RGBA VAE — AutoencoderKLQwenImage (Wan-2.1-family causal 3-D VAE) with input_channels = 4.
// Lifted from qwen-image-edit-swift QwenVAE.swift (parity-locked there vs diffusers). The deltas are
// all config-driven:
//   - in/out channels = config.inputChannels (4: RGBA)
//   - latent normalization is SCALAR (scaling_factor 8.0064, shift 0), not Qwen-Image's per-channel
//     mean/std. The pipeline decodes latents/scaling + shift and encodes (mode − shift)·scaling
//   - encode = the posterior MODE (argmax): the first zDim of quant_conv's 2·zDim channels
// Single-frame (T = 1) only, exactly like the donor. Ming decodes each latent frame independently
// (the Layer model's frames are batched on B, never on T), and time_conv never runs at T = 1.
// Internal layout is channels-last (B,T,H,W,C), with one transpose at the decode/encode boundary.
import Foundation
import MLX
import MLXNN

public final class MingCausalConv3d: Module {
    @ModuleInfo(key: "conv") var conv: Conv3d
    let padT: Int, padHW: Int
    public init(inChannels: Int, outChannels: Int, kernel: (Int, Int, Int), padding: (Int, Int)) {
        self._conv.wrappedValue = Conv3d(inputChannels: inChannels, outputChannels: outChannels,
                                         kernelSize: IntOrTriple([kernel.0, kernel.1, kernel.2]), padding: 0)
        self.padT = padding.0; self.padHW = padding.1
        super.init()
    }
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var x = x
        if padT > 0 || padHW > 0 {
            x = padded(x, widths: [IntOrPair([0, 0]), IntOrPair([2 * padT, 0]), IntOrPair([padHW, padHW]),
                                   IntOrPair([padHW, padHW]), IntOrPair([0, 0])])
        }
        // mlx-swift 0.32 splits small-depth conv3d into per-frame conv2d that can take the lossy
        // Winograd path (mlx#3785); MLXExactConv keeps those shapes on implicit GEMM.
        return MingExactConv.conv3d(x, weight: conv.weight, bias: conv.bias)
    }
}

/// WanRMS_norm: x / max(‖x‖₂ over channels, eps) · √C · γ (eps 1e-12) — NOT mean-square RMSNorm.
public final class MingWanRMSNorm: Module {
    @ParameterInfo(key: "gamma") var gamma: MLXArray
    let scale: Float, eps: Float
    public init(channels: Int, eps: Float = 1e-12) {
        self._gamma.wrappedValue = MLXArray.ones([channels])
        self.scale = Float(channels).squareRoot(); self.eps = eps
        super.init()
    }
    /// Ming's reference normalizes in fp32 when x is half precision (then casts back) — mirrored here.
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let xf = x.dtype == .float32 ? x : x.asType(.float32)
        let l2 = sqrt(sum(xf * xf, axis: -1, keepDims: true))
        let normalized = (xf / maximum(l2, MLXArray(eps))).asType(x.dtype)
        return normalized * scale * gamma
    }
}

public final class MingWanResBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: MingWanRMSNorm
    @ModuleInfo(key: "conv1") var conv1: MingCausalConv3d
    @ModuleInfo(key: "norm2") var norm2: MingWanRMSNorm
    @ModuleInfo(key: "conv2") var conv2: MingCausalConv3d
    @ModuleInfo(key: "conv_shortcut") var convShortcut: MingCausalConv3d?
    public init(inChannels: Int, outChannels: Int) {
        self._norm1.wrappedValue = MingWanRMSNorm(channels: inChannels)
        self._conv1.wrappedValue = MingCausalConv3d(inChannels: inChannels, outChannels: outChannels, kernel: (3, 3, 3), padding: (1, 1))
        self._norm2.wrappedValue = MingWanRMSNorm(channels: outChannels)
        self._conv2.wrappedValue = MingCausalConv3d(inChannels: outChannels, outChannels: outChannels, kernel: (3, 3, 3), padding: (1, 1))
        self._convShortcut.wrappedValue = inChannels != outChannels
            ? MingCausalConv3d(inChannels: inChannels, outChannels: outChannels, kernel: (1, 1, 1), padding: (0, 0)) : nil
        super.init()
    }
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let residual = convShortcut.map { $0(x) } ?? x
        return conv2(silu(norm2(conv1(silu(norm1(x)))))) + residual
    }
}

public final class MingWanAttentionBlock: Module {
    @ModuleInfo(key: "norm") var norm: MingWanRMSNorm
    @ModuleInfo(key: "to_qkv") var toQKV: Conv2d
    @ModuleInfo(key: "proj") var proj: Conv2d
    /// Query rows per chunk, or nil for the reference's single softmax(QKᵀ)V. The score matrix is (h·w)² f32 — 17 GB
    /// for a 2048² decode's 256² latent — so `MingVAE.decodeTiled` sets this above the 1024 bucket. Softmax is per
    /// query row, so row chunks compute the same formula without ever holding the whole matrix.
    var queryChunk: Int?
    public init(dim: Int) {
        self._norm.wrappedValue = MingWanRMSNorm(channels: dim)
        self._toQKV.wrappedValue = Conv2d(inputChannels: dim, outputChannels: dim * 3, kernelSize: 1)
        self._proj.wrappedValue = Conv2d(inputChannels: dim, outputChannels: dim, kernelSize: 1)
        super.init()
    }
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (b, t, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3), x.dim(4))
        let qkv = toQKV(norm(x.reshaped(b * t, h, w, c))).reshaped(b * t, h * w, 3, c)
        let (q, k, v) = (qkv[0..., 0..., 0], qkv[0..., 0..., 1], qkv[0..., 0..., 2])
        let kT = k.transposed(0, 2, 1)
        let attended: MLXArray
        if let chunk = queryChunk, h * w > chunk {
            var parts: [MLXArray] = []
            for r in stride(from: 0, to: h * w, by: chunk) {
                let scores = softmax(matmul(q[0..., r ..< min(r + chunk, h * w)], kT) * (1.0 / sqrt(Float(c))), axis: -1)
                let part = matmul(scores, v)
                eval(part)                                               // one chunk's scores at a time
                parts.append(part)
            }
            attended = concatenated(parts, axis: 1)
        } else {
            attended = matmul(softmax(matmul(q, kT) * (1.0 / sqrt(Float(c))), axis: -1), v)
        }
        let out = proj(attended.reshaped(b * t, h, w, c))
        return out.reshaped(b, t, h, w, c) + x
    }
}

public final class MingWanUpsample: Module {
    @ModuleInfo(key: "resample") var resample: [Conv2d]
    @ModuleInfo(key: "time_conv") var timeConv: MingCausalConv3d?
    public init(dim: Int, mode: String) {
        self._resample.wrappedValue = [Conv2d(inputChannels: dim, outputChannels: dim / 2, kernelSize: 3, padding: 1)]
        self._timeConv.wrappedValue = mode == "upsample3d"
            ? MingCausalConv3d(inChannels: dim, outChannels: dim * 2, kernel: (3, 1, 1), padding: (1, 0)) : nil
        super.init()
    }
    /// T = 1: nearest-2× spatial + conv; time_conv is not applied (first-chunk semantics).
    /// The 3×3 conv takes MLXExactConv's exact route, not plain conv2d: mlx's fp32 Metal Winograd conv2d
    /// loses ~7 bits at these shapes (relL2 6.4e-3 at 384→192 and 192→96; 96→96 is outside the window).
    /// The old kT = 1 conv3d form of this route went back to Winograd on mlx-swift 0.32 (mlx#3785).
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (b, t, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3), x.dim(4))
        let y = repeated(repeated(x.reshaped(b * t, h, w, c), count: 2, axis: 1), count: 2, axis: 2)
        let conv = resample[0]
        let out = MingExactConv.conv2d(y, weight: conv.weight, bias: conv.bias, padding: (1, 1), route: .exact)
        return out.reshaped(b, t, 2 * h, 2 * w, out.dim(-1))
    }
}

public final class MingWanMidBlock: Module {
    @ModuleInfo(key: "resnets") var resnets: [MingWanResBlock]
    @ModuleInfo(key: "attentions") var attentions: [MingWanAttentionBlock]
    public init(dim: Int) {
        self._resnets.wrappedValue = [MingWanResBlock(inChannels: dim, outChannels: dim), MingWanResBlock(inChannels: dim, outChannels: dim)]
        self._attentions.wrappedValue = [MingWanAttentionBlock(dim: dim)]
        super.init()
    }
    public func callAsFunction(_ x: MLXArray) -> MLXArray { resnets[1](attentions[0](resnets[0](x))) }
}

public final class MingWanUpBlock: Module {
    @ModuleInfo(key: "resnets") var resnets: [MingWanResBlock]
    @ModuleInfo(key: "upsamplers") var upsamplers: [MingWanUpsample]?
    public init(inChannels: Int, outChannels: Int, numResBlocks: Int, upsampleMode: String?) {
        var blocks: [MingWanResBlock] = []
        var dim = inChannels
        for _ in 0..<(numResBlocks + 1) { blocks.append(MingWanResBlock(inChannels: dim, outChannels: outChannels)); dim = outChannels }
        self._resnets.wrappedValue = blocks
        self._upsamplers.wrappedValue = upsampleMode.map { [MingWanUpsample(dim: outChannels, mode: $0)] }
        super.init()
    }
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var x = x
        for r in resnets { x = r(x) }
        if let upsamplers { x = upsamplers[0](x) }
        return x
    }
}

public final class MingVAEDecoder: Module {
    @ModuleInfo(key: "conv_in") var convIn: MingCausalConv3d
    @ModuleInfo(key: "mid_block") var midBlock: MingWanMidBlock
    @ModuleInfo(key: "up_blocks") var upBlocks: [MingWanUpBlock]
    @ModuleInfo(key: "norm_out") var normOut: MingWanRMSNorm
    @ModuleInfo(key: "conv_out") var convOut: MingCausalConv3d

    /// diffusers QwenImageDecoder3d: dims = [base·u for u in [dim_mult[-1]] + dim_mult[::-1]]
    /// → [384, 384, 384, 192, 96]; upsample modes from temporal_downsample reversed.
    public init(_ c: MingVAEConfig) {
        let dims = ([c.dimMult.last!] + c.dimMult.reversed()).map { c.baseDim * $0 }
        self._convIn.wrappedValue = MingCausalConv3d(inChannels: c.zDim, outChannels: dims[0], kernel: (3, 3, 3), padding: (1, 1))
        self._midBlock.wrappedValue = MingWanMidBlock(dim: dims[0])
        let tUp = Array(c.temperalDownsample.reversed())
        var blocks: [MingWanUpBlock] = []
        for i in 0..<(dims.count - 1) {
            // up_blocks after the first take in_dim // 2 (the previous upsampler halved the channels)
            let inDim = i > 0 ? dims[i] / 2 : dims[i]
            let mode: String? = i == dims.count - 2 ? nil : (tUp[i] ? "upsample3d" : "upsample2d")
            blocks.append(MingWanUpBlock(inChannels: inDim, outChannels: dims[i + 1], numResBlocks: c.numResBlocks, upsampleMode: mode))
        }
        self._upBlocks.wrappedValue = blocks
        self._normOut.wrappedValue = MingWanRMSNorm(channels: dims.last!)
        self._convOut.wrappedValue = MingCausalConv3d(inChannels: dims.last!, outChannels: c.inputChannels, kernel: (3, 3, 3), padding: (1, 1))
        super.init()
    }
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var x = midBlock(convIn(x))
        for b in upBlocks { x = b(x) }
        return convOut(silu(normOut(x)))
    }
}

/// One entry of the flat `encoder.down_blocks` list: a resnet, or a spatial downsample.
public final class MingWanDownEntry: Module {
    @ModuleInfo(key: "norm1") var norm1: MingWanRMSNorm?
    @ModuleInfo(key: "conv1") var conv1: MingCausalConv3d?
    @ModuleInfo(key: "norm2") var norm2: MingWanRMSNorm?
    @ModuleInfo(key: "conv2") var conv2: MingCausalConv3d?
    @ModuleInfo(key: "conv_shortcut") var convShortcut: MingCausalConv3d?
    @ModuleInfo(key: "resample") var resample: [Conv2d]?
    @ModuleInfo(key: "time_conv") var timeConv: MingCausalConv3d?

    public init(resnetIn: Int, resnetOut: Int) {
        self._norm1.wrappedValue = MingWanRMSNorm(channels: resnetIn)
        self._conv1.wrappedValue = MingCausalConv3d(inChannels: resnetIn, outChannels: resnetOut, kernel: (3, 3, 3), padding: (1, 1))
        self._norm2.wrappedValue = MingWanRMSNorm(channels: resnetOut)
        self._conv2.wrappedValue = MingCausalConv3d(inChannels: resnetOut, outChannels: resnetOut, kernel: (3, 3, 3), padding: (1, 1))
        self._convShortcut.wrappedValue = resnetIn != resnetOut
            ? MingCausalConv3d(inChannels: resnetIn, outChannels: resnetOut, kernel: (1, 1, 1), padding: (0, 0)) : nil
        self._resample.wrappedValue = nil
        self._timeConv.wrappedValue = nil
        super.init()
    }
    public init(downsample dim: Int, temporal: Bool) {
        self._norm1.wrappedValue = nil; self._conv1.wrappedValue = nil; self._norm2.wrappedValue = nil
        self._conv2.wrappedValue = nil; self._convShortcut.wrappedValue = nil
        self._resample.wrappedValue = [Conv2d(inputChannels: dim, outputChannels: dim, kernelSize: 3, stride: 2, padding: 0)]
        self._timeConv.wrappedValue = temporal
            ? MingCausalConv3d(inChannels: dim, outChannels: dim, kernel: (3, 1, 1), padding: (0, 0)) : nil
        super.init()
    }
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        if let resample {
            let (b, t, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3), x.dim(4))
            var y = padded(x.reshaped(b * t, h, w, c),
                           widths: [IntOrPair([0, 0]), IntOrPair([0, 1]), IntOrPair([0, 1]), IntOrPair([0, 0])])
            y = resample[0](y)
            return y.reshaped(b, t, y.dim(1), y.dim(2), y.dim(3))
        }
        let residual = convShortcut.map { $0(x) } ?? x
        return conv2!(silu(norm2!(conv1!(silu(norm1!(x)))))) + residual
    }
}

public final class MingVAEEncoder: Module {
    @ModuleInfo(key: "conv_in") var convIn: MingCausalConv3d
    @ModuleInfo(key: "down_blocks") var downBlocks: [MingWanDownEntry]
    @ModuleInfo(key: "mid_block") var midBlock: MingWanMidBlock
    @ModuleInfo(key: "norm_out") var normOut: MingWanRMSNorm
    @ModuleInfo(key: "conv_out") var convOut: MingCausalConv3d

    /// diffusers QwenImageEncoder3d: dims = [base·1] + [base·m for m in dim_mult] = [96, 96, 192, 384, 384];
    /// per stage: num_res_blocks resnets, then a downsample except on the last stage.
    public init(_ c: MingVAEConfig) {
        let dims = [c.baseDim] + c.dimMult.map { c.baseDim * $0 }
        self._convIn.wrappedValue = MingCausalConv3d(inChannels: c.inputChannels, outChannels: dims[0], kernel: (3, 3, 3), padding: (1, 1))
        var entries: [MingWanDownEntry] = []
        for i in 0..<(dims.count - 1) {
            var inDim = dims[i]
            for _ in 0..<c.numResBlocks { entries.append(MingWanDownEntry(resnetIn: inDim, resnetOut: dims[i + 1])); inDim = dims[i + 1] }
            if i != dims.count - 2 { entries.append(MingWanDownEntry(downsample: dims[i + 1], temporal: c.temperalDownsample[i])) }
        }
        self._downBlocks.wrappedValue = entries
        self._midBlock.wrappedValue = MingWanMidBlock(dim: dims.last!)
        self._normOut.wrappedValue = MingWanRMSNorm(channels: dims.last!)
        self._convOut.wrappedValue = MingCausalConv3d(inChannels: dims.last!, outChannels: 2 * c.zDim, kernel: (3, 3, 3), padding: (1, 1))
        super.init()
    }
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var x = convIn(x)
        for b in downBlocks { x = b(x) }
        return convOut(silu(normOut(midBlock(x))))
    }
}

public final class MingVAE: Module {
    public let config: MingVAEConfig
    @ModuleInfo(key: "post_quant_conv") var postQuantConv: MingCausalConv3d
    @ModuleInfo(key: "quant_conv") var quantConv: MingCausalConv3d
    @ModuleInfo(key: "decoder") var decoder: MingVAEDecoder
    @ModuleInfo(key: "encoder") var encoder: MingVAEEncoder
    /// Compute dtype of the loaded weights (set by the loader); decode/encode cast inputs to it.
    public var weightDtype: DType = .float32

    public init(_ c: MingVAEConfig) {
        self.config = c
        self._postQuantConv.wrappedValue = MingCausalConv3d(inChannels: c.zDim, outChannels: c.zDim, kernel: (1, 1, 1), padding: (0, 0))
        self._quantConv.wrappedValue = MingCausalConv3d(inChannels: 2 * c.zDim, outChannels: 2 * c.zDim, kernel: (1, 1, 1), padding: (0, 0))
        self._decoder.wrappedValue = MingVAEDecoder(c)
        self._encoder.wrappedValue = MingVAEEncoder(c)
        super.init()
    }

    /// z: (B, zDim, 1, h, w) ALREADY de-normalized (latents/scaling + shift) → (B, C, 1, 8h, 8w),
    /// clamped to [-1, 1] exactly as the reference `_decode` does.
    public func decode(_ z: MLXArray) -> MLXArray {
        var x = z.asType(weightDtype).transposed(0, 2, 3, 4, 1)
        x = decoder(postQuantConv(x))
        return clip(x.transposed(0, 4, 1, 2, 3), min: -1, max: 1)
    }

    /// `decode` in bounded memory above the 1024 bucket: the mid block's global attention runs in query-row chunks
    /// (its (h·w)² score matrix is 17 GB at 2048²), and the up path is tiled over the latent grid. A 2048² f32 decode
    /// otherwise holds ~21 GB of activations, the peak of the quantized tiers.
    ///
    /// Exact by construction: the mid block (whose attention is global) runs on the whole latent; everything after it
    /// is local — 3×3 convs, per-pixel channel norms, nearest 2× upsampling — with a receptive radius of ≈ 12.3 latent
    /// pixels (6 convs at 1×, then 1 + 6 at each of 2×, 4×, 8×, then conv_out). Each tile carries `halo` ≥ that
    /// radius of neighbouring latent, and only its interior is kept, so the result equals the untiled decode up to
    /// the rounding of shape-dependent kernel choices. Canvases up to `maxUntiledArea` latent pixels (the 1024
    /// bucket: 160² ≥ every 1024-bucket size) take the untiled path, bit-identical to `decode`.
    public func decodeTiled(_ z: MLXArray, tile: Int = 128, halo: Int = 16, maxUntiledArea: Int = 160 * 160) -> MLXArray {
        let (h, w) = (z.dim(3), z.dim(4))
        guard h * w > maxUntiledArea else { return decode(z) }
        var x = z.asType(weightDtype).transposed(0, 2, 3, 4, 1)
        let attention = decoder.midBlock.attentions[0]
        attention.queryChunk = 4096                                      // ≈ 1 GB of scores per chunk at 2048²
        x = decoder.midBlock(decoder.convIn(postQuantConv(x)))
        eval(x)
        attention.queryChunk = nil
        let s = 8                                                        // latent → pixel scale of the up path
        var rows: [MLXArray] = []
        for y0 in stride(from: 0, to: h, by: tile) {
            var cols: [MLXArray] = []
            for x0 in stride(from: 0, to: w, by: tile) {
                let (ys, ye) = (max(0, y0 - halo), min(h, y0 + tile + halo))
                let (xs, xe) = (max(0, x0 - halo), min(w, x0 + tile + halo))
                var t = x[0..., 0..., ys ..< ye, xs ..< xe, 0...]
                for b in decoder.upBlocks { t = b(t) }
                t = decoder.convOut(silu(decoder.normOut(t)))
                let (ky, kx) = ((y0 - ys) * s, (x0 - xs) * s)
                let (ny, nx) = (min(tile, h - y0) * s, min(tile, w - x0) * s)
                let kept = t[0..., 0..., ky ..< (ky + ny), kx ..< (kx + nx), 0...]
                eval(kept)                                               // bound the transient to this tile
                cols.append(kept)
            }
            rows.append(concatenated(cols, axis: 3))
        }
        return clip(concatenated(rows, axis: 2).transposed(0, 4, 1, 2, 3), min: -1, max: 1)
    }

    /// image: (B, C, 1, H, W) in [-1, 1] → posterior MODE (B, zDim, 1, H/8, W/8) — NOT yet normalized.
    public func encodeMode(_ image: MLXArray) -> MLXArray {
        var x = image.asType(weightDtype).transposed(0, 2, 3, 4, 1)
        x = quantConv(encoder(x)).transposed(0, 4, 1, 2, 3)
        return x[0..., ..<config.zDim]
    }

    /// Pipeline normalization (scalar): latents ↔ VAE space.
    public func toVAESpace(_ latents: MLXArray) -> MLXArray { latents / config.scalingFactor + config.shiftFactor }
    public func toLatentSpace(_ mode: MLXArray) -> MLXArray { (mode - config.shiftFactor) * config.scalingFactor }
}

#endif
