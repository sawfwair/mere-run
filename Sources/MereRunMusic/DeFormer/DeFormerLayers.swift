import Foundation
import MereRunCore
@preconcurrency import MLX
import MLXFast
import MLXNN

final class DeFormerRMSNorm: Module {
    @ParameterInfo(key: "scale") var scale: MLXArray
    private let eps: Float

    init(dimensions: Int, eps: Float = 1e-6) {
        self.eps = eps
        self._scale.wrappedValue = MLX.ones([dimensions], dtype: .float32)
        super.init()
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        let xf = input.asType(.float32)
        let rms = MLX.rsqrt(MLX.mean(xf * xf, axis: -1, keepDims: true) + eps)
        return (xf * rms).asType(input.dtype) * scale
    }
}

struct DeFormerFISRoPE {
    let cosTable: MLXArray
    let sinTable: MLXArray

    init(headDim: Int, numStreams: Int, numTokens: Int, maxPeriod: Double = 10_000.0) {
        let numAxes = 2
        let axisDim = headDim / numAxes
        precondition(axisDim * numAxes == headDim && axisDim.isMultiple(of: 2))

        let halfAxis = axisDim / 2
        let invFreq = (0..<halfAxis).map { idx in
            Float(1.0 / pow(maxPeriod, Double(idx * 2) / Double(axisDim)))
        }
        let seqLen = numStreams * numTokens
        var cosValues = [Float](repeating: 0, count: seqLen * headDim)
        var sinValues = [Float](repeating: 0, count: seqLen * headDim)

        for stream in 0..<numStreams {
            for token in 0..<numTokens {
                let row = stream * numTokens + token
                let flatPos = Float(row)
                let inStreamPos = Float(token)
                let base = row * headDim
                for idx in 0..<halfAxis {
                    let angle0 = flatPos * invFreq[idx]
                    let c0 = Foundation.cos(angle0)
                    let s0 = Foundation.sin(angle0)
                    cosValues[base + idx * 2] = c0
                    cosValues[base + idx * 2 + 1] = c0
                    sinValues[base + idx * 2] = s0
                    sinValues[base + idx * 2 + 1] = s0

                    let angle1 = inStreamPos * invFreq[idx]
                    let c1 = Foundation.cos(angle1)
                    let s1 = Foundation.sin(angle1)
                    cosValues[base + axisDim + idx * 2] = c1
                    cosValues[base + axisDim + idx * 2 + 1] = c1
                    sinValues[base + axisDim + idx * 2] = s1
                    sinValues[base + axisDim + idx * 2 + 1] = s1
                }
            }
        }
        self.cosTable = MLXArray(cosValues).reshaped(1, 1, seqLen, headDim)
        self.sinTable = MLXArray(sinValues).reshaped(1, 1, seqLen, headDim)
    }

    func rotate(_ x: MLXArray) -> MLXArray {
        let shape = x.shape
        let pairs = x.reshaped(shape[0], shape[1], shape[2], shape[3] / 2, 2)
        let even = pairs[.ellipsis, 0]
        let odd = pairs[.ellipsis, 1]
        let rotated = MLX.stacked([-odd, even], axis: -1).reshaped(shape)
        return x * cosTable.asType(x.dtype) + rotated * sinTable.asType(x.dtype)
    }
}

final class DeFormerFeedForward: Module {
    @ModuleInfo(key: "0") var up: Linear
    @ModuleInfo(key: "2") var down: Linear

    init(dimensions: Int, mlpRatio: Double) {
        let hidden = Int((Double(dimensions) * mlpRatio).rounded())
        self._up.wrappedValue = Linear(dimensions, hidden, bias: true)
        self._down.wrappedValue = Linear(hidden, dimensions, bias: true)
        super.init()
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        down(MLXNN.gelu(up(input)))
    }
}

final class DeFormerJointAttention: Module {
    @ModuleInfo(key: "qkv") var qkv: Linear
    @ModuleInfo(key: "out") var out: Linear
    @ModuleInfo(key: "q_norm") var qNorm: DeFormerRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: DeFormerRMSNorm

    private let numHeads: Int
    private let headDim: Int
    private let scale: Float
    private let rope: DeFormerFISRoPE

    init(dimensions: Int, numStreams: Int, numTokens: Int) throws {
        let heads = try DeFormerConfiguration.pickNumHeads(dim: dimensions)
        self.numHeads = heads
        self.headDim = dimensions / heads
        self.scale = 1.0 / Float(headDim).squareRoot()
        self.rope = DeFormerFISRoPE(headDim: headDim, numStreams: numStreams, numTokens: numTokens)
        self._qkv.wrappedValue = Linear(dimensions, 3 * dimensions, bias: true)
        self._out.wrappedValue = Linear(dimensions, dimensions, bias: true)
        self._qNorm.wrappedValue = DeFormerRMSNorm(dimensions: headDim)
        self._kNorm.wrappedValue = DeFormerRMSNorm(dimensions: headDim)
        super.init()
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        let batch = input.dim(0)
        let seqLen = input.dim(1)
        let channels = input.dim(2)

        let projected = qkv(input)
            .reshaped(batch, seqLen, 3, numHeads, headDim)
            .transposed(2, 0, 3, 1, 4)
        let q = rope.rotate(qNorm(projected[0]))
        let k = rope.rotate(kNorm(projected[1]))
        let v = projected[2]

        let attended = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: k,
            values: v,
            scale: scale,
            mask: .none
        )
        return out(attended.transposed(0, 2, 1, 3).reshaped(batch, seqLen, channels))
    }
}

final class DeFormerResidualAttention: Module {
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "attn") var attn: DeFormerJointAttention

    init(dimensions: Int, numStreams: Int, numTokens: Int) throws {
        self._norm.wrappedValue = LayerNorm(dimensions: dimensions)
        self._attn.wrappedValue = try DeFormerJointAttention(
            dimensions: dimensions,
            numStreams: numStreams,
            numTokens: numTokens
        )
        super.init()
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        input + attn(norm(input))
    }
}

final class DeFormerResidualMLP: Module {
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: DeFormerFeedForward

    init(dimensions: Int, mlpRatio: Double) {
        self._norm.wrappedValue = LayerNorm(dimensions: dimensions)
        self._mlp.wrappedValue = DeFormerFeedForward(dimensions: dimensions, mlpRatio: mlpRatio)
        super.init()
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        input + mlp(norm(input))
    }
}

final class DeFormerGroupNorm1: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "bias") var bias: MLXArray
    private let eps: Float

    init(channels: Int, eps: Float = 1e-5) {
        self.eps = eps
        self._weight.wrappedValue = MLX.ones([channels], dtype: .float32)
        self._bias.wrappedValue = MLX.zeros([channels], dtype: .float32)
        super.init()
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        // input is [N, T, C]; PyTorch GroupNorm(1, C) normalizes across both T and C in fp32.
        let xf = input.asType(.float32)
        let mean = MLX.mean(xf, axes: [1, 2], keepDims: true)
        let centered = xf - mean
        let variance = MLX.mean(centered * centered, axes: [1, 2], keepDims: true)
        let normalized = centered * MLX.rsqrt(variance + eps)
        return normalized.asType(input.dtype) * weight + bias
    }
}

final class DeFormerGatedConvLayer: Module {
    @ModuleInfo(key: "norm_in") var normIn: DeFormerGroupNorm1
    @ModuleInfo(key: "expand") var expand: Conv1d
    @ModuleInfo(key: "depthwise") var depthwise: Conv1d
    @ModuleInfo(key: "norm_hidden") var normHidden: DeFormerGroupNorm1
    @ModuleInfo(key: "project") var project: Conv1d

    init(channels: Int, hidden: Int, kernel: Int) {
        let padding = kernel / 2
        self._normIn.wrappedValue = DeFormerGroupNorm1(channels: channels)
        self._expand.wrappedValue = Conv1d(
            inputChannels: channels,
            outputChannels: 2 * hidden,
            kernelSize: kernel,
            stride: 1,
            padding: padding,
            bias: true
        )
        self._depthwise.wrappedValue = Conv1d(
            inputChannels: hidden,
            outputChannels: hidden,
            kernelSize: kernel,
            stride: 1,
            padding: padding,
            groups: hidden,
            bias: true
        )
        self._normHidden.wrappedValue = DeFormerGroupNorm1(channels: hidden)
        self._project.wrappedValue = Conv1d(
            inputChannels: hidden,
            outputChannels: channels,
            kernelSize: 1,
            stride: 1,
            padding: 0,
            bias: true
        )
        super.init()
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        let expanded = expand(normIn(input))
        let parts = MLX.split(expanded, parts: 2, axis: -1)
        let gated = parts[0] * MLX.sigmoid(parts[1])
        let hidden = normHidden(depthwise(gated))
        return project(hidden * MLX.sigmoid(hidden))
    }
}

final class DeFormerGatedConvStack: Module {
    @ModuleInfo(key: "layers") var layers: [DeFormerGatedConvLayer]

    init(channels: Int, depth: Int, compress: Double, kernel: Int) {
        let hidden = Int(Double(channels) / compress)
        self._layers.wrappedValue = (0..<depth).map { _ in
            DeFormerGatedConvLayer(channels: channels, hidden: hidden, kernel: kernel)
        }
        super.init()
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        var hidden = input
        for layer in layers {
            hidden = hidden + layer(hidden)
        }
        return hidden
    }
}

struct DeFormerEncoderLevelState {
    let skip: MLXArray
    let sizesAfter: [Int]
    let sizesBefore: [Int]
}

final class DeFormerBandSplitDown: Module {
    @ModuleInfo(key: "band_convs") var bandConvs: [Conv2d]
    @ModuleInfo(key: "band_mixers") var bandMixers: [DeFormerGatedConvStack]
    @ModuleInfo(key: "merge") var merge: Conv2d

    private let bands: [DeFormerBandSpec]

    init(
        channelsIn: Int,
        channelsOut: Int,
        bands: [DeFormerBandSpec],
        depths: [Int],
        compress: [Double],
        kernel: Int,
        mergeKernel: Int = 3
    ) {
        self.bands = bands
        self._bandConvs.wrappedValue = bands.map { spec in
            Conv2d(
                inputChannels: channelsIn,
                outputChannels: channelsOut,
                kernelSize: IntOrPair((spec.kernel, 1)),
                stride: IntOrPair((spec.stride, 1)),
                padding: IntOrPair((0, 0)),
                bias: true
            )
        }
        self._bandMixers.wrappedValue = zip(depths, compress).map { depth, factor in
            DeFormerGatedConvStack(channels: channelsOut, depth: depth, compress: factor, kernel: kernel)
        }
        let mergePad = (mergeKernel - 1) / 2
        self._merge.wrappedValue = Conv2d(
            inputChannels: channelsOut,
            outputChannels: channelsOut,
            kernelSize: IntOrPair((mergeKernel, mergeKernel)),
            stride: IntOrPair((1, 1)),
            padding: IntOrPair((mergePad, mergePad)),
            bias: true
        )
        super.init()
    }

    func callAsFunction(_ input: MLXArray) -> (output: MLXArray, state: DeFormerEncoderLevelState) {
        // input is NHWC: [B, F, T, Cin]
        let batch = input.dim(0)
        let numFreq = input.dim(1)
        let numTime = input.dim(2)
        let sizesBefore = DeFormerConfiguration.bandSizes(numFreq: numFreq, ratios: bands.map(\.ratio))
        let splitIndices = [sizesBefore[0], sizesBefore[0] + sizesBefore[1]]
        let slices = MLX.split(input, indices: splitIndices, axis: 1)

        var bandOutputs: [MLXArray] = []
        bandOutputs.reserveCapacity(bands.count)
        var sizesAfter: [Int] = []
        sizesAfter.reserveCapacity(bands.count)

        for idx in 0..<bands.count {
            let spec = bands[idx]
            var band = slices[idx]
            let pad = DeFormerConfiguration.bandPadding(
                numBins: band.dim(1),
                stride: spec.stride,
                kernel: spec.kernel
            )
            if pad.before > 0 || pad.after > 0 {
                band = MLX.padded(
                    band,
                    widths: [
                        IntOrPair((0, 0)),
                        IntOrPair((pad.before, pad.after)),
                        IntOrPair((0, 0)),
                        IntOrPair((0, 0)),
                    ]
                )
            }
            let convolved = bandConvs[idx](band) // [B, f', T, Cout]
            let freqOut = convolved.dim(1)
            let channelsOut = convolved.dim(3)
            let rows = bandMixers[idx](convolved.reshaped(batch * freqOut, numTime, channelsOut))
            let activated = MLXNN.gelu(rows).reshaped(batch, freqOut, numTime, channelsOut)
            bandOutputs.append(activated)
            sizesAfter.append(freqOut)
        }

        let skip = MLX.concatenated(bandOutputs, axis: 1)
        let merged = merge(skip)
        return (merged, DeFormerEncoderLevelState(skip: skip, sizesAfter: sizesAfter, sizesBefore: sizesBefore))
    }
}

final class DeFormerBandSplitUp: Module {
    @ModuleInfo(key: "band_convs") var bandConvs: [ConvTransposed2d]

    init(channelsIn: Int, channelsOut: Int, bands: [DeFormerBandSpec]) {
        self._bandConvs.wrappedValue = bands.map { spec in
            ConvTransposed2d(
                inputChannels: channelsIn,
                outputChannels: channelsOut,
                kernelSize: IntOrPair((spec.kernel, 1)),
                stride: IntOrPair((spec.stride, 1)),
                padding: IntOrPair((0, 0)),
                bias: true
            )
        }
        super.init()
    }

    func callAsFunction(_ input: MLXArray, sizes: [Int], sizesOut: [Int]) -> MLXArray {
        // input is NHWC: [N, sum(sizes), T, Cin]
        let splitIndices = [sizes[0], sizes[0] + sizes[1]]
        let slices = MLX.split(input, indices: splitIndices, axis: 1)
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(bandConvs.count)
        for idx in 0..<bandConvs.count {
            let up = bandConvs[idx](slices[idx])
            let target = sizesOut[idx]
            let start = abs(target - up.dim(1)) / 2
            outputs.append(up[0..., start..<(start + target), 0..., 0...])
        }
        return MLX.concatenated(outputs, axis: 1)
    }
}

final class DeFormerJointFusionLayer: Module {
    @ModuleInfo(key: "attn") var attn: DeFormerResidualAttention
    @ModuleInfo(key: "mlp") var mlp: DeFormerResidualMLP
    @ModuleInfo(key: "proj") var proj: Linear

    init(channels: Int, numTime: Int, mlpRatio: Double) throws {
        self._attn.wrappedValue = try DeFormerResidualAttention(
            dimensions: channels,
            numStreams: 2,
            numTokens: numTime
        )
        self._mlp.wrappedValue = DeFormerResidualMLP(dimensions: channels, mlpRatio: mlpRatio)
        self._proj.wrappedValue = Linear(2 * channels, channels, bias: true)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, skip: MLXArray) -> MLXArray {
        // x, skip are NHWC: [N, Fr, T, C]
        let batch = x.dim(0)
        let numFreq = x.dim(1)
        let numTime = x.dim(2)
        let channels = x.dim(3)

        // Stack along stream axis -> [N, 2, Fr, T, C] -> [N, Fr, 2, T, C] -> [N * Fr, 2 * T, C]
        let stacked = MLX.stacked([x, skip], axis: 1)
            .transposed(0, 2, 1, 3, 4)
            .reshaped(batch * numFreq, 2 * numTime, channels)
        let fused = mlp(attn(stacked))
            .reshaped(batch * numFreq, 2, numTime, channels)
            .transposed(0, 2, 1, 3)
            .reshaped(batch * numFreq, numTime, 2 * channels)
        return proj(fused).reshaped(batch, numFreq, numTime, channels)
    }
}

final class DeFormerAxialJointBlock: Module {
    @ModuleInfo(key: "time_attn") var timeAttn: DeFormerResidualAttention
    @ModuleInfo(key: "freq_attn") var freqAttn: DeFormerResidualAttention
    @ModuleInfo(key: "mlp") var mlp: DeFormerResidualMLP

    init(dimensions: Int, numSlots: Int, numFreq: Int, numTime: Int, mlpRatio: Double) throws {
        self._timeAttn.wrappedValue = try DeFormerResidualAttention(
            dimensions: dimensions,
            numStreams: numSlots,
            numTokens: numTime
        )
        self._freqAttn.wrappedValue = try DeFormerResidualAttention(
            dimensions: dimensions,
            numStreams: numSlots,
            numTokens: numFreq
        )
        self._mlp.wrappedValue = DeFormerResidualMLP(dimensions: dimensions, mlpRatio: mlpRatio)
        super.init()
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        // input: [B, K, Fr, T, C]
        let batch = input.dim(0)
        let slots = input.dim(1)
        let numFreq = input.dim(2)
        let numTime = input.dim(3)
        let channels = input.dim(4)

        let overTime = timeAttn(
            input.transposed(0, 2, 1, 3, 4).reshaped(batch * numFreq, slots * numTime, channels)
        ).reshaped(batch, numFreq, slots, numTime, channels).transposed(0, 2, 1, 3, 4)

        let overFreq = freqAttn(
            overTime.transposed(0, 3, 1, 2, 4).reshaped(batch * numTime, slots * numFreq, channels)
        ).reshaped(batch, numTime, slots, numFreq, channels).transposed(0, 2, 3, 1, 4)

        return mlp(overFreq)
    }
}

final class DeFormerDeMixBottleneck: Module {
    @ModuleInfo(key: "expand") var expand: Linear
    @ParameterInfo(key: "embed") var embed: MLXArray
    @ParameterInfo(key: "affine_scale") var affineScale: MLXArray
    @ParameterInfo(key: "affine_shift") var affineShift: MLXArray
    @ModuleInfo(key: "blocks") var blocks: [DeFormerAxialJointBlock]
    @ModuleInfo(key: "contract") var contract: Linear

    private let numSlots: Int
    private let width: Int

    init(
        channels: Int,
        numSlots: Int,
        width: Int,
        numFreq: Int,
        numTime: Int,
        numLayers: Int,
        mlpRatio: Double
    ) throws {
        self.numSlots = numSlots
        self.width = width
        self._expand.wrappedValue = Linear(channels, numSlots * width, bias: true)
        self._embed.wrappedValue = MLX.zeros([numSlots, 1, 1, width], dtype: .float32)
        self._affineScale.wrappedValue = MLX.ones([numSlots, 1, 1, channels], dtype: .float32)
        self._affineShift.wrappedValue = MLX.zeros([numSlots, 1, 1, channels], dtype: .float32)
        self._blocks.wrappedValue = try (0..<numLayers).map { _ in
            try DeFormerAxialJointBlock(
                dimensions: width,
                numSlots: numSlots,
                numFreq: numFreq,
                numTime: numTime,
                mlpRatio: mlpRatio
            )
        }
        self._contract.wrappedValue = Linear(width, channels, bias: true)
        super.init()
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        // input is NHWC: [B, Fr, T, C] -> [B, K, Fr, T, C]
        let batch = input.dim(0)
        let numFreq = input.dim(1)
        let numTime = input.dim(2)

        var hidden = expand(input)
            .reshaped(batch, numFreq, numTime, numSlots, width)
            .transposed(0, 3, 1, 2, 4) + embed
        for block in blocks {
            hidden = block(hidden)
            MLX.eval(hidden)
        }
        return contract(hidden) * affineScale + affineShift
    }
}

final class DeFormerPerSlotReadout: Module {
    @ModuleInfo(key: "slots") var slots: [DeFormerBandSplitUp]

    init(channelsIn: Int, channelsOut: Int, bands: [DeFormerBandSpec], numSlots: Int) {
        self._slots.wrappedValue = (0..<numSlots).map { _ in
            DeFormerBandSplitUp(channelsIn: channelsIn, channelsOut: channelsOut, bands: bands)
        }
        super.init()
    }

    func callAsFunction(_ input: MLXArray, sizes: [Int], sizesOut: [Int]) -> MLXArray {
        // input is NHWC: [B * K, Fr', T, Cin] -> [B * K, F, T, Cout]
        let numSlots = slots.count
        let batch = input.dim(0) / numSlots
        let grouped = input.reshaped(batch, numSlots, input.dim(1), input.dim(2), input.dim(3))
        let outputs = slots.enumerated().map { index, upsampler in
            upsampler(grouped[0..., index, 0..., 0..., 0...], sizes: sizes, sizesOut: sizesOut)
        }
        let stacked = MLX.stacked(outputs, axis: 1)
        return stacked.reshaped(
            batch * numSlots,
            stacked.dim(2),
            stacked.dim(3),
            stacked.dim(4)
        )
    }
}
