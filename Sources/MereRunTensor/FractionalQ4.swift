import MLX
import MLXNN

/// Unsigned, low-nibble-first Q4. The FP16 offset is in code units and is
/// generally nonintegral. Rounding it, or requantizing subgroups, changes the model.
package enum FractionalQ4 {
    package static func unpack(_ packed: MLXArray) -> MLXArray {
        let low = packed & 15
        let high = packed >> 4
        return stacked([low, high], axis: -1).flattened(start: -2).asType(.float32)
    }

    package static func restore(_ packed: MLXArray, scale: MLXArray, offset: MLXArray) -> MLXArray {
        let codes = unpack(packed)
        let groups = codes.reshaped(-1, 256)
        let decoded = (groups + offset.asType(.float32).reshaped(-1, 1)) * scale.asType(.float32).reshaped(-1, 1)
        return decoded.reshaped(codes.shape).asType(.bfloat16)
    }

    private static func scale(_ value: MLXArray) -> MLXArray {
        maximum(value, Float(0x1p-24)).asType(.float16).asType(.float32)
    }

    /// Dynamic symmetric INT8, one scale per token.
    static func activation(_ input: MLXArray) -> (codes: MLXArray, step: MLXArray) {
        let x = input.asType(.float32)
        let step = scale(abs(x).max(axis: -1, keepDims: true) / 127)
        return (clip((x / step).round(), min: -127, max: 127), step)
    }
}

package final class FractionalQ4Embedding: Embedding {
    let scale: MLXArray
    let offset: MLXArray

    package init(packed: MLXArray, scale: MLXArray, offset: MLXArray) {
        self.scale = scale
        self.offset = offset
        super.init(weight: packed)
    }

    override package var shape: (Int, Int) { (weight.dim(0), weight.dim(1) * 2) }

    override package func callAsFunction(_ x: MLXArray) -> MLXArray {
        FractionalQ4.restore(weight[x], scale: scale[x], offset: offset[x])
    }
}

/// Prepare once for projections sharing an input, such as Q/K/V and the gate.
/// Target projections use dynamic INT8. The drafter consumes BF16.
package struct FractionalQ4Input {
    fileprivate let input: MLXArray
    fileprivate let quantize: Bool
    fileprivate let activation: (codes: MLXArray, step: MLXArray)?
    #if os(macOS)
    fileprivate let tile: M5FractionalQ4.Input?
    #endif

    package init(_ x: MLXArray, for layer: Linear, quantize: Bool = true) {
        input = x
        self.quantize = quantize
        let packed = layer as? FractionalQ4Linear
        #if os(macOS)
        if packed?.accelerated == true {
            tile = M5FractionalQ4.Input(x, quantize: quantize)
            activation = nil
            return
        }
        tile = nil
        #endif
        activation = packed != nil && quantize ? FractionalQ4.activation(x) : nil
    }

    package func callAsFunction(_ projection: Linear) -> MLXArray {
        guard let packed = projection as? FractionalQ4Linear else { return projection(input) }
        return packed.project(self)
    }
}

package final class FractionalQ4Linear: Linear {
    private let scales: MLXArray
    private let offsets: MLXArray
    fileprivate let accelerated: Bool

    package init(packed: MLXArray, scale: MLXArray, offset: MLXArray, accelerate: Bool = true) {
        #if os(macOS)
        accelerated = accelerate && M5FractionalQ4.isSupported && packed.dim(0).isMultiple(of: 32)
        #else
        accelerated = false
        #endif
        if accelerated {
            scales = scale.T.contiguous()
            offsets = offset.T.contiguous()
        } else {
            // MLX affine kernels accept groups of 64. Replicate the original grid
            // across four subgroups without rounding the fractional zero point.
            scales = repeated(scale.asType(.float32), count: 4, axis: 1)
            offsets = repeated(scale.asType(.float32) * offset.asType(.float32), count: 4, axis: 1)
        }
        #if os(macOS)
        super.init(weight: accelerated ? M5FractionalQ4.weightPanels(packed) : packed)
        #else
        super.init(weight: packed)
        #endif
    }

    override package var shape: (Int, Int) { (weight.dim(0), weight.dim(1) * 2) }

    override package func callAsFunction(_ x: MLXArray) -> MLXArray {
        project(FractionalQ4Input(x, for: self, quantize: false))
    }

    fileprivate func project(_ prepared: FractionalQ4Input) -> MLXArray {
        let x = prepared.input
        #if os(macOS)
        if accelerated {
            let tile = prepared.tile ?? M5FractionalQ4.Input(x, quantize: prepared.quantize)
            var outputShape = x.shape
            outputShape[outputShape.count - 1] = shape.0
            return tile.projected(weight: weight, scales: scales, offsets: offsets)
                .reshaped(outputShape).asType(x.dtype)
        }
        #endif
        let activation = prepared.activation ?? (prepared.quantize ? FractionalQ4.activation(x) : nil)
        let values = activation?.codes ?? x.asType(.float32)
        let words = weight.view(dtype: .uint32)
        var output = quantizedMM(values, words, scales: scales, biases: offsets, groupSize: 64, bits: 4)
        if let activation { output = output * activation.step }
        return output.asType(x.dtype)
    }
}
