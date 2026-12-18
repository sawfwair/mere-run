import Foundation
import MereRunCore
@preconcurrency import MLX
import MLXNN

public final class DeFormerModel: Module {
    public let configuration: DeFormerConfiguration

    @ModuleInfo(key: "encoder") var encoder: [DeFormerBandSplitDown]
    @ModuleInfo(key: "bottleneck") var bottleneck: DeFormerDeMixBottleneck
    @ModuleInfo(key: "fusions") var fusions: [DeFormerJointFusionLayer]
    @ModuleInfo(key: "upsamplers") var upsamplers: [Module]

    public init(configuration: DeFormerConfiguration) throws {
        try configuration.validate()
        self.configuration = configuration
        let dims = configuration.dims
        let bands = configuration.bands
        let latent = configuration.latentShape

        self._encoder.wrappedValue = (0..<(dims.count - 1)).map { level in
            DeFormerBandSplitDown(
                channelsIn: dims[level],
                channelsOut: dims[level + 1],
                bands: bands,
                depths: configuration.bandDepths,
                compress: configuration.bandCompress,
                kernel: configuration.convKernel
            )
        }
        self._bottleneck.wrappedValue = try DeFormerDeMixBottleneck(
            channels: dims[dims.count - 1],
            numSlots: configuration.numSlots,
            width: configuration.slotWidth,
            numFreq: latent.freq,
            numTime: latent.time,
            numLayers: configuration.numDeMixLayers,
            mlpRatio: configuration.mlpRatio
        )
        self._fusions.wrappedValue = try (1..<dims.count).reversed().map { level in
            try DeFormerJointFusionLayer(
                channels: dims[level],
                numTime: latent.time,
                mlpRatio: configuration.mlpRatio
            )
        }
        var decoderUpsamplers: [Module] = (2..<dims.count).reversed().map { level in
            DeFormerBandSplitUp(
                channelsIn: dims[level],
                channelsOut: dims[level - 1],
                bands: bands
            )
        }
        decoderUpsamplers.append(
            DeFormerPerSlotReadout(
                channelsIn: dims[1],
                channelsOut: dims[0],
                bands: bands,
                numSlots: configuration.numSlots
            )
        )
        self._upsamplers.wrappedValue = decoderUpsamplers
        super.init()
    }

    public static func load(
        checkpoint: DeFormerCheckpoint,
        dtype: DType = .bfloat16
    ) throws -> DeFormerModel {
        let archive = try PyTorchStateDictArchive(
            url: checkpoint.weightsURL,
            verifyEntryChecksums: !checkpoint.weightsSHA256Verified
        )
        if let version = archive.formatVersion, version > 1 {
            throw DeFormerError.unsupportedCheckpointFormatVersion(version)
        }
        guard let embeddedConfig = try archive.decodeConfig(DeFormerConfiguration.self) else {
            throw DeFormerError.missingCheckpointConfiguration
        }
        if embeddedConfig != checkpoint.configuration {
            throw DeFormerError.checkpointConfigurationMismatch
        }
        if let profile = checkpoint.profile {
            guard archive.tensors.count == profile.expectedTensorCount else {
                throw DeFormerError.invalidCheckpointInventory(
                    expected: profile.expectedTensorCount,
                    actual: archive.tensors.count
                )
            }
        }
        let model = try DeFormerModel(configuration: checkpoint.configuration)
        try model.loadWeights(from: archive, dtype: dtype)
        return model
    }

    public func loadWeights(
        from archive: PyTorchStateDictArchive,
        dtype: DType = .bfloat16
    ) throws {
        let expected = Dictionary(uniqueKeysWithValues: parameters().flattened())
        let archiveNames = Set(archive.tensors.map(\.name))
        let expectedNames = Set(expected.keys)
        if archiveNames != expectedNames {
            let missing = expectedNames.subtracting(archiveNames).sorted()
            let unexpected = archiveNames.subtracting(expectedNames).sorted()
            throw DeFormerError.checkpointKeyMismatch(missing: missing, unexpected: unexpected)
        }

        var mapped: [String: MLXArray] = [:]
        mapped.reserveCapacity(archive.tensors.count)
        var pending: [MLXArray] = []
        var pendingBytes = 0
        let elementByteCount = Self.byteCount(dtype)

        for descriptor in archive.tensors {
            guard let target = expected[descriptor.name] else { continue }
            var tensor = try archive.loadArray(for: descriptor, dtype: dtype)
            if Self.isTransposedConv2dWeight(descriptor.name) {
                tensor = MLX.contiguous(tensor.transposed(1, 2, 3, 0))
            } else if descriptor.shape.count == 4, descriptor.name.hasSuffix(".weight") {
                tensor = MLX.contiguous(tensor.transposed(0, 2, 3, 1))
            } else if descriptor.shape.count == 3, descriptor.name.hasSuffix(".weight") {
                tensor = MLX.contiguous(tensor.transposed(0, 2, 1))
            }
            guard tensor.shape == target.shape else {
                throw DeFormerError.checkpointShapeMismatch(
                    key: descriptor.name,
                    expected: target.shape,
                    actual: tensor.shape
                )
            }
            mapped[descriptor.name] = tensor
            pending.append(tensor)
            pendingBytes += tensor.size * elementByteCount
            if pendingBytes >= 64 * 1_024 * 1_024 {
                MLX.eval(pending)
                pending.removeAll(keepingCapacity: true)
                pendingBytes = 0
            }
        }
        if !pending.isEmpty {
            MLX.eval(pending)
        }
        let updated = try parameters().mapValues { key, _ in
            guard let value = mapped[key] else {
                throw DeFormerError.checkpointKeyMismatch(missing: [key], unexpected: [])
            }
            return value
        }
        try update(parameters: updated, verify: .all)
    }

    /// Separate a fixed-length mixture `[B, C, segmentSamples]` into `[B, K, C, segmentSamples]`.
    public func callAsFunction(_ mixture: MLXArray, computeDType: DType? = nil) -> MLXArray {
        precondition(mixture.ndim == 3)
        let batch = mixture.dim(0)
        let channels = mixture.dim(1)
        let length = mixture.dim(2)
        precondition(channels == configuration.audioChannels)
        precondition(length == configuration.segmentSamples)

        let bodyDType = computeDType ?? bottleneck.embed.dtype
        let pad = configuration.stftPadding
        let paddedMix = pad > 0
            ? MLX.padded(
                mixture.asType(.float32),
                widths: [IntOrPair((0, 0)), IntOrPair((0, 0)), IntOrPair((0, pad))]
            )
            : mixture.asType(.float32)

        // STFT in float32 -> NHWC [B, F, T, 2 * C]
        let specFP32 = DeFormerDSP.stft(
            paddedMix,
            nfft: configuration.nfft,
            hopSize: configuration.hopSize
        )
        var x = specFP32.asType(bodyDType)

        // Encoder
        var levels: [DeFormerEncoderLevelState] = []
        levels.reserveCapacity(encoder.count)
        for block in encoder {
            let result = block(x)
            x = result.output
            MLX.eval(x, result.state.skip)
            levels.append(result.state)
        }

        // De-Mix bottleneck: [B, Fr, T, C] -> [B, K, Fr, T, C]
        let slots = bottleneck(x)
        MLX.eval(slots)

        // Shared decoder (deepest-first), evaluated per slot to keep peak activation memory bounded.
        let numSlots = configuration.numSlots
        var stemWaveforms: [MLXArray] = []
        stemWaveforms.reserveCapacity(numSlots)
        for slotIndex in 0..<numSlots {
            var slotHidden = slots[0..., slotIndex, 0..., 0..., 0...]
            for index in 0..<fusions.count {
                let levelState = levels[levels.count - 1 - index]
                slotHidden = fusions[index](slotHidden, skip: levelState.skip)
                if let readout = upsamplers[index] as? DeFormerPerSlotReadout {
                    slotHidden = readout.slots[slotIndex](
                        slotHidden,
                        sizes: levelState.sizesAfter,
                        sizesOut: levelState.sizesBefore
                    )
                } else if let upsample = upsamplers[index] as? DeFormerBandSplitUp {
                    slotHidden = upsample(
                        slotHidden,
                        sizes: levelState.sizesAfter,
                        sizesOut: levelState.sizesBefore
                    )
                }
            }
            let stemAudio = DeFormerDSP.istft(
                slotHidden,
                batch: batch,
                channels: channels,
                nfft: configuration.nfft,
                hopSize: configuration.hopSize,
                outputLength: length
            )
            MLX.eval(stemAudio)
            stemWaveforms.append(stemAudio)
        }

        return MLX.concatenated(stemWaveforms, axis: 1)
    }

    private static func isTransposedConv2dWeight(_ key: String) -> Bool {
        key.hasPrefix("upsamplers.") && key.hasSuffix(".weight")
    }

    private static func byteCount(_ dtype: DType) -> Int {
        switch dtype {
        case .float16, .bfloat16: 2
        default: 4
        }
    }
}
