import Foundation
import MLX
import MLXFast
import MLXNN

final class Q35RMSNorm: Module {
    @ModuleInfo(key: "weight") var weight: MLXArray

    private let eps: Float
    private let groupSize: Int?
    private let zeroCenteredWeight: Bool
    private let useFloat32Scale: Bool
    private let scaleAfterGroupNormalization: Bool
    private var usesUnroundedOffset = false
    private var effectiveWeight: MLXArray?

    init(
        dimensions: Int, eps: Float, groupSize: Int? = nil, zeroCenteredWeight: Bool = true,
        useFloat32Scale: Bool = false, scaleAfterGroupNormalization: Bool = false, addOffsetInFloat32: Bool = false
    ) {
        self._weight.wrappedValue = zeroCenteredWeight
            ? MLXArray.zeros([dimensions])
            : MLXArray.ones([dimensions])
        self.eps = eps
        self.groupSize = groupSize
        self.useFloat32Scale = useFloat32Scale
        self.scaleAfterGroupNormalization = scaleAfterGroupNormalization
        self.usesUnroundedOffset = addOffsetInFloat32
        self.zeroCenteredWeight = zeroCenteredWeight
        super.init()
    }

    // Transformers applies the zero-centered offset before casting the normalized output back.
    func useUnroundedOffset() {
        usesUnroundedOffset = true
        effectiveWeight = nil
    }

    func resolvedWeight() -> MLXArray {
        if effectiveWeight == nil {
            let source = usesUnroundedOffset ? weight.asType(.float32) : weight
            let scale = zeroCenteredWeight || usesUnroundedOffset
                ? source + MLXArray(1.0).asType(source.dtype)
                : source
            MLX.eval(scale)
            effectiveWeight = scale
        }
        return effectiveWeight ?? weight
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let scale = resolvedWeight()
        if groupSize == nil && (useFloat32Scale || usesUnroundedOffset) {
            return MLXFast.rmsNorm(x.asType(.float32), weight: scale, eps: eps).asType(x.dtype)
        }
        guard let groupSize else {
            return MLXFast.rmsNorm(x, weight: scale, eps: eps)
        }
        precondition(x.dim(-1).isMultiple(of: groupSize))
        let groupCount = x.dim(-1) / groupSize
        let grouped = x.reshaped(Array(x.shape.dropLast()) + [groupCount, groupSize])
        if scaleAfterGroupNormalization && !usesUnroundedOffset {
            // The released Qwen4 checkpoint applies the learned scale after the unweighted RMSNorm rounds.
            let unitScale = MLXArray.ones([groupSize], dtype: x.dtype)
            return MLXFast.rmsNorm(grouped, weight: unitScale, eps: eps).reshaped(x.shape) * scale
        }
        let groupedFloat = grouped.asType(.float32)
        let variance = MLX.square(groupedFloat).mean(axis: -1, keepDims: true)
        let normalized = groupedFloat * MLX.rsqrt(
            variance + MLXArray(eps).asType(.float32)
        )
        let groupedWeight = scale
            .asType(.float32)
            .reshaped(groupCount, groupSize)
        return (normalized * groupedWeight).asType(x.dtype).reshaped(x.shape)
    }
}

extension Q35Model {
    /// Transformers Qwen4 uses (1 + weight) in float32 for ordinary RMSNorm.
    /// Gated DeltaNet normalization is a different module with direct scales.
    package func useTransformersQwen4Norms() {
        for case let norm as Q35RMSNorm in modules() {
            norm.useUnroundedOffset()
        }
    }
}
