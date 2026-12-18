import MLX

/// ModelOpt stores dequantization multipliers. MLX's NVFP4 global scales
/// represent the corresponding amax (E2M1 max times E4M3 max times multiplier).
struct DecisionProjection {
    let weight: MLXArray
    let scales: MLXArray?
    private let inputScale: MLXArray
    // NVFP4 needs the weight amax before accumulation. FP8 uses the
    // combined input and weight multiplier after the BF16 product.
    private let projectionScale: MLXArray
    private let inputBits: UInt32
    private let optimized: Bool

    init(_ name: String, weights: [String: MLXArray], optimized: Bool = false) throws {
        guard let bytes = weights[name + ".weight"], let scale = weights[name + ".weight_scale"],
              let input = weights[name + ".input_scale"] else {
            throw NemotronDecisionError("Incomplete projection \(name).")
        }
        self.optimized = optimized
        inputBits = optimized ? input.item(Float.self).bitPattern : 0
        if let global = weights[name + ".weight_scale_2"] {
            weight = bytes.view(dtype: .uint32)
            scales = scale
            inputScale = input * Float(6 * 448)
            projectionScale = global * Float(6 * 448)
        } else {
            weight = optimized ? fromFP8(bytes, dtype: .bfloat16) : bytes
            scales = nil
            inputScale = input
            projectionScale = input * scale
        }
    }

    private func usePackedKernel(_ x: MLXArray) -> Bool {
        optimized && x.ndim == 2 && x.dtype == .bfloat16 && x.dim(0) > 64
            && x.dim(1).isMultiple(of: 32) && weight.dim(0).isMultiple(of: 32)
    }

    private func roundedFP8(_ x: MLXArray) -> MLXArray {
        #if os(macOS)
        if optimized { return DecisionKernels.fp8(x, scale: inputScale) }
        #endif
        let normalized = clip(x.asType(.float32) / inputScale, min: -448, max: 448)
        return fromFP8(toFP8(normalized), dtype: x.dtype)
    }

    /// Q/K/V and gate/up can share the activation only for identical input
    /// scales and formats. The snapshot header alone cannot establish this.
    func sharedActivation(_ x: MLXArray, with others: DecisionProjection...) -> MLXArray? {
        guard optimized, others.allSatisfy({
            $0.optimized && $0.inputBits == inputBits && ($0.scales == nil) == (scales == nil)
        }) else { return nil }
        if scales == nil { return roundedFP8(x) }
        #if os(macOS)
        if usePackedKernel(x) { return DecisionKernels.round(x, amax: inputScale) }
        #endif
        return nil
    }

    func callAsFunction(_ x: MLXArray, activation: MLXArray? = nil) -> MLXArray {
        if let scales {
            #if os(macOS)
            if usePackedKernel(x) {
                let rounded = activation ?? DecisionKernels.round(x, amax: inputScale)
                return DecisionKernels.project(rounded, weight: weight, scales: scales, amax: projectionScale)
            }
            #endif
            return quantizedQuantizedMM(x, weight, scales: scales, groupSize: 16, bits: 4, mode: .nvfp4,
                                        globalScaleX: inputScale, globalScaleW: projectionScale)
        }
        let decoded = optimized ? weight : fromFP8(weight, dtype: x.dtype)
        let product = matmul(activation ?? roundedFP8(x), decoded.T)
        #if os(macOS)
        if optimized { return DecisionKernels.rescale(product, projectionScale) }
        #endif
        return (product.asType(.float32) * projectionScale).asType(x.dtype)
    }
}
