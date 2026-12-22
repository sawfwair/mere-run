import MLX
import MLXNN
#if os(macOS)
import Metal
#endif

/// A fused view over several `QuantizedLinear` projections that share one input,
/// so decode issues a single quantized matmul instead of N and splits the output.
///
/// Quantized weights pack each output row independently. Row-wise concatenation
/// preserves the packed values. Fused and separate matmuls can dispatch
/// different kernels, so their outputs can differ in rounding. Source identity
/// and backend policy both invalidate this cache.
///
/// The fusion lives outside the module tree: LoRA injection, weight export, and
/// re-quantization keep operating on the original modules. `matches(_:)` compares
/// source-module identity so any module replacement (e.g. LoRA wrapping) makes
/// the caller drop the fusion and fall back to the unfused path.
package final class FusedQuantizedProjection {
    private let projection: PortableQuantizedLinear
    private let splitIndices: [Int]
    private let sourceIDs: [ObjectIdentifier]
    private let sourceBackend: QuantizedVerificationBackend

    private init(
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray?,
        groupSize: Int,
        bits: Int,
        mode: QuantizationMode,
        splitIndices: [Int],
        sourceIDs: [ObjectIdentifier],
        backend: QuantizedVerificationBackend
    ) {
        self.projection = PortableQuantizedLinear(
            weight: weight,
            bias: nil,
            scales: scales,
            biases: biases,
            groupSize: groupSize,
            bits: bits,
            mode: mode
        )
        self.splitIndices = splitIndices
        self.sourceIDs = sourceIDs
        self.sourceBackend = backend
        self.projection.verificationBackend = backend
    }

    /// Only these exact classes carry plain `quantizedMM` semantics on Metal.
    /// Subclasses with extra math (ResidualQuantizedLinear's correction term)
    /// or wrapped behavior (LoRA layers)
    /// must never fuse — the fused matmul would silently drop their deltas.
    private static func isFusableClass(_ module: Linear) -> Bool {
        type(of: module) == QuantizedLinear.self
            || type(of: module) == PortableQuantizedLinear.self
    }

    /// Builds a fusion over the given projections, or nil when any projection is
    /// missing, biased, not an exactly-fusable quantized class, or when the
    /// quantization layouts disagree.
    /// Share source storage only during inference model preparation, before any
    /// forward pass or adapter attachment can retain the original arrays.
    package static func fuse(_ projections: [Linear?], shareSourceStorage: Bool = false) -> FusedQuantizedProjection? {
        var quantized: [QuantizedLinear] = []
        quantized.reserveCapacity(projections.count)
        for module in projections {
            guard let module,
                  isFusableClass(module),
                  let projection = module as? QuantizedLinear,
                  projection.bias == nil else {
                return nil
            }
            quantized.append(projection)
        }
        guard quantized.count >= 2, let first = quantized.first else { return nil }
        let backend = verificationBackend(first)
        guard quantized.allSatisfy({ verificationBackend($0) == backend }) else { return nil }

        let packedWidth = first.weight.dim(-1)
        let scaleWidth = first.scales.dim(-1)
        let layoutMatches = quantized.allSatisfy {
            $0.groupSize == first.groupSize
                && $0.bits == first.bits
                && $0.mode == first.mode
                && $0.weight.ndim == 2
                && $0.weight.dim(-1) == packedWidth
                && $0.weight.dtype == first.weight.dtype
                && $0.scales.dim(-1) == scaleWidth
        }
        guard layoutMatches else { return nil }

        let biasesPresent = quantized.allSatisfy { $0.biases != nil }
        let biasesAbsent = quantized.allSatisfy { $0.biases == nil }
        guard biasesPresent || biasesAbsent else { return nil }

        let sourceIDs = quantized.map(ObjectIdentifier.init)
        if shareSourceStorage {
            guard first.mode == .affine, first.bits == 4, first.groupSize == 64,
                  backend == .reference, biasesPresent, Set(sourceIDs).count == quantized.count,
                  quantized.allSatisfy({
                      $0.scales.shape == [$0.weight.dim(0), scaleWidth] && $0.scales.dtype == first.scales.dtype
                          && $0.biases?.shape == $0.scales.shape && $0.biases?.dtype == first.biases?.dtype
                          && $0.globalScale == nil
                  }) else { return nil }
        }

        let outputDims = quantized.map { $0.weight.dim(0) }
        var splitIndices: [Int] = []
        var runningTotal = 0
        for dim in outputDims.dropLast() {
            runningTotal += dim
            splitIndices.append(runningTotal)
        }

        let weight = concatenated(quantized.map(\.weight), axis: 0)
        let scales = concatenated(quantized.map(\.scales), axis: 0)
        let biases = biasesPresent
            ? concatenated(quantized.compactMap(\.biases), axis: 0)
            : nil
        var toEvaluate = [weight, scales]
        if let biases {
            toEvaluate.append(biases)
        }
        MLX.eval(toEvaluate)
        if shareSourceStorage, let biases {
            shareRows(weight: weight, scales: scales, biases: biases, at: splitIndices, with: quantized)
        }

        return FusedQuantizedProjection(
            weight: weight,
            scales: scales,
            biases: biases,
            groupSize: first.groupSize,
            bits: first.bits,
            mode: first.mode,
            splitIndices: splitIndices,
            sourceIDs: sourceIDs,
            backend: backend
        )
    }

    private static func shareRows(
        weight: MLXArray, scales: MLXArray, biases: MLXArray, at boundaries: [Int], with sources: [QuantizedLinear]
    ) {
        let weights = split(weight, indices: boundaries, axis: 0)
        let scales = split(scales, indices: boundaries, axis: 0)
        let biases = split(biases, indices: boundaries, axis: 0)
        MLX.eval(weights + scales + biases)
        for (index, source) in sources.enumerated() {
            source.update(parameters: ModuleParameters.unflattened([
                ("weight", weights[index]), ("scales", scales[index]), ("biases", biases[index]),
            ]))
        }
    }

    /// True while the fusion still mirrors exactly these module instances.
    package func matches(_ projections: [Linear?]) -> Bool {
        guard projections.count == sourceIDs.count else { return false }
        for (module, id) in zip(projections, sourceIDs) {
            guard let module, ObjectIdentifier(module) == id,
                  Self.verificationBackend(module) == sourceBackend else { return false }
        }
        return true
    }

    private static func verificationBackend(_ module: Linear) -> QuantizedVerificationBackend {
        (module as? PortableQuantizedLinear)?.verificationBackend ?? .reference
    }

    #if os(macOS)
    @available(macOS 26.0, *)
    package func nativeWeights(device: any MTLDevice) throws -> M5NativeFFN.Projection? {
        try PortableQuantizedLinear.nativeProjectionWeights(projection, device: device)
    }

    @available(macOS 26.0, *)
    package func nativeSerialWeights(device: any MTLDevice) throws -> M5NativeSmallProjection.Weights? {
        try PortableQuantizedLinear.nativeSmallProjectionWeights(projection, device: device)
    }
    #endif

    /// One fused quantized matmul, split back into per-projection outputs.
    package func callSplit(_ x: MLXArray) -> [MLXArray] {
        split(callFused(x), indices: splitIndices, axis: -1)
    }

    /// The fused quantized matmul without the split — for consumers (fused
    /// decode kernels) that index the concatenated row directly.
    package func callFused(_ x: MLXArray) -> MLXArray {
        projection(x)
    }
}
