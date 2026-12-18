import Foundation

public struct DeFormerBandSpec: Equatable, Sendable {
    public let ratio: Double
    public let stride: Int
    public let kernel: Int

    public init(ratio: Double, stride: Int, kernel: Int) {
        self.ratio = ratio
        self.stride = stride
        self.kernel = kernel
    }
}

public struct DeFormerConfiguration: Codable, Equatable, Sendable {
    public static let defaultSources: [String] = [
        "drums",
        "bass",
        "vocals",
        "piano",
        "ac_guitar",
        "e_guitar",
        "wind",
        "pitched_perc",
        "keys",
        "sitar",
        "sfx",
        "strings",
    ]

    public let sources: [String]
    public let sampleRate: Int
    public let audioChannels: Int
    public let segmentSamples: Int
    public let dims: [Int]
    public let nfft: Int
    public let hopSize: Int
    public let bandRatios: [Double]
    public let bandStrides: [Int]
    public let bandKernels: [Int]
    public let bandDepths: [Int]
    public let bandCompress: [Double]
    public let convKernel: Int
    public let slotWidth: Int
    public let numDeMixLayers: Int
    public let mlpRatio: Double

    public init(
        sources: [String] = DeFormerConfiguration.defaultSources,
        sampleRate: Int = 44_100,
        audioChannels: Int = 2,
        segmentSamples: Int = 176_400,
        dims: [Int] = [4, 240, 480, 960],
        nfft: Int = 4_096,
        hopSize: Int = 1_024,
        bandRatios: [Double] = [0.175, 0.392, 0.433],
        bandStrides: [Int] = [1, 4, 16],
        bandKernels: [Int] = [3, 4, 16],
        bandDepths: [Int] = [3, 2, 1],
        bandCompress: [Double] = [4, 4, 4],
        convKernel: Int = 3,
        slotWidth: Int = 896,
        numDeMixLayers: Int = 6,
        mlpRatio: Double = 4.0
    ) {
        self.sources = sources
        self.sampleRate = sampleRate
        self.audioChannels = audioChannels
        self.segmentSamples = segmentSamples
        self.dims = dims
        self.nfft = nfft
        self.hopSize = hopSize
        self.bandRatios = bandRatios
        self.bandStrides = bandStrides
        self.bandKernels = bandKernels
        self.bandDepths = bandDepths
        self.bandCompress = bandCompress
        self.convKernel = convKernel
        self.slotWidth = slotWidth
        self.numDeMixLayers = numDeMixLayers
        self.mlpRatio = mlpRatio
    }

    public var bands: [DeFormerBandSpec] {
        zip(bandRatios, zip(bandStrides, bandKernels)).map { ratio, pair in
            DeFormerBandSpec(ratio: ratio, stride: pair.0, kernel: pair.1)
        }
    }

    public var defaultOverlap: Int { 2 }

    public var numSlots: Int { sources.count }

    public var stftPadding: Int {
        var pad = hopSize - (segmentSamples % hopSize)
        if ((segmentSamples + pad) / hopSize).isMultiple(of: 2) {
            pad += hopSize
        }
        return pad
    }

    public var latentShape: (freq: Int, time: Int) {
        let timeFrames = (segmentSamples + stftPadding) / hopSize + 1
        var freqBins = nfft / 2 + 1
        for _ in 0..<max(0, dims.count - 1) {
            let sizes = Self.bandSizes(numFreq: freqBins, ratios: bandRatios)
            freqBins = zip(sizes, bands).reduce(0) { partial, item in
                partial + Self.downsampledSize(
                    numBins: item.0,
                    stride: item.1.stride,
                    kernel: item.1.kernel
                )
            }
        }
        return (freqBins, timeFrames)
    }

    public static func bandSizes(numFreq: Int, ratios: [Double]) -> [Int] {
        let lowEnd = Int(Foundation.ceil(Double(numFreq) * ratios[0]))
        let midEnd = Int(Foundation.ceil(Double(numFreq) * (ratios[0] + ratios[1])))
        return [lowEnd, midEnd - lowEnd, numFreq - midEnd]
    }

    public static func bandPadding(numBins: Int, stride: Int, kernel: Int) -> (before: Int, after: Int) {
        let total = stride == 1 ? (kernel - 1) : ((stride - (numBins % stride)) % stride)
        let before = total / 2
        return (before, total - before)
    }

    public static func downsampledSize(numBins: Int, stride: Int, kernel: Int) -> Int {
        let padding = bandPadding(numBins: numBins, stride: stride, kernel: kernel)
        return (numBins + padding.before + padding.after - kernel) / stride + 1
    }

    public static func pickNumHeads(dim: Int, targetHeadDim: Int = 64) throws -> Int {
        let legal = (1...max(dim, 1)).filter { heads in
            dim.isMultiple(of: heads) && (dim / heads).isMultiple(of: 4)
        }
        guard let best = legal.min(by: { lhs, rhs in
            let lhsDistance = abs(dim / lhs - targetHeadDim)
            let rhsDistance = abs(dim / rhs - targetHeadDim)
            if lhsDistance != rhsDistance {
                return lhsDistance < rhsDistance
            }
            return lhs > rhs
        }) else {
            throw DeFormerError.invalidConfiguration(
                "dim=\(dim) admits no head count with head dim divisible by 4"
            )
        }
        return best
    }

    public func validate() throws {
        guard !sources.isEmpty, sources.allSatisfy({ !$0.isEmpty }),
              Set(sources).count == sources.count else {
            throw DeFormerError.invalidConfiguration("sources must be non-empty and unique")
        }
        guard sampleRate > 0, audioChannels > 0 else {
            throw DeFormerError.invalidConfiguration("sample_rate and audio_channels must be positive")
        }
        guard segmentSamples > 0, nfft > 0, nfft.isMultiple(of: 2), hopSize > 0 else {
            throw DeFormerError.invalidConfiguration("invalid STFT or segment geometry")
        }
        guard dims.count >= 2, dims[0] == 2 * audioChannels, dims.allSatisfy({ $0 > 0 }) else {
            throw DeFormerError.invalidConfiguration("dims must start at 2 * audio_channels with at least one level")
        }
        guard bandRatios.count == 3, bandStrides.count == 3, bandKernels.count == 3,
              bandDepths.count == 3, bandCompress.count == 3 else {
            throw DeFormerError.invalidConfiguration("band specifications must define exactly three bands")
        }
        guard bandStrides.allSatisfy({ $0 > 0 }),
              bandKernels.allSatisfy({ $0 > 0 }),
              bandDepths.allSatisfy({ $0 > 0 }),
              bandCompress.allSatisfy({ $0 > 0 }) else {
            throw DeFormerError.invalidConfiguration("band strides, kernels, depths, and compress must be positive")
        }
        guard convKernel > 0, !convKernel.isMultiple(of: 2) else {
            throw DeFormerError.invalidConfiguration("conv_kernel must be a positive odd integer")
        }
        guard slotWidth > 0, numDeMixLayers > 0, mlpRatio > 0 else {
            throw DeFormerError.invalidConfiguration("slot_width, n_demix_layers, and mlp_ratio must be positive")
        }
        _ = try Self.pickNumHeads(dim: slotWidth)
        for dim in dims.dropFirst() {
            _ = try Self.pickNumHeads(dim: dim)
        }
        let latent = latentShape
        guard latent.freq > 0, latent.time > 0 else {
            throw DeFormerError.invalidConfiguration("degenerate latent grid \(latent)")
        }
    }

    private enum CodingKeys: String, CodingKey {
        case sources
        case sampleRate = "sample_rate"
        case audioChannels = "audio_channels"
        case segmentSamples = "segment_samples"
        case dims
        case nfft
        case hopSize = "hop_size"
        case bandRatios = "band_ratios"
        case bandStrides = "band_strides"
        case bandKernels = "band_kernels"
        case bandDepths = "band_depths"
        case bandCompress = "band_compress"
        case convKernel = "conv_kernel"
        case slotWidth = "slot_width"
        case numDeMixLayers = "n_demix_layers"
        case mlpRatio = "mlp_ratio"
    }
}

public enum DeFormerError: Error, Equatable, LocalizedError, Sendable {
    case invalidConfiguration(String)
    case unsupportedCheckpointFormatVersion(Int)
    case missingCheckpointConfiguration
    case checkpointConfigurationMismatch
    case invalidCheckpointInventory(expected: Int, actual: Int)
    case checkpointKeyMismatch(missing: [String], unexpected: [String])
    case checkpointShapeMismatch(key: String, expected: [Int], actual: [Int])
    case unsupportedAudio(sampleRate: Int, channels: Int)
    case invalidOverlap(Double)
    case invalidAudioBuffer
    case unknownStem(String)

    public var errorDescription: String? {
        switch self {
        case .invalidConfiguration(let detail):
            "Invalid DeFormer configuration: \(detail)."
        case .unsupportedCheckpointFormatVersion(let version):
            "Unsupported DeFormer checkpoint format version \(version); expected 1."
        case .missingCheckpointConfiguration:
            "DeFormer checkpoint does not contain a typed architecture configuration."
        case .checkpointConfigurationMismatch:
            "DeFormer checkpoint configuration does not match the selected managed profile."
        case .invalidCheckpointInventory(let expected, let actual):
            "DeFormer checkpoint contains \(actual) tensors; expected \(expected)."
        case .checkpointKeyMismatch(let missing, let unexpected):
            "DeFormer checkpoint keys do not match the native model (missing: \(missing.joined(separator: ", ")); unexpected: \(unexpected.joined(separator: ", ")))."
        case .checkpointShapeMismatch(let key, let expected, let actual):
            "DeFormer checkpoint tensor \(key) has shape \(actual); expected \(expected)."
        case .unsupportedAudio(let sampleRate, let channels):
            "DeFormer separation requires \(sampleRate) Hz stereo audio matching the model configuration (received \(sampleRate) Hz, \(channels) channels)."
        case .invalidOverlap(let overlap):
            "DeFormer overlap must lie in [0, 1); received \(overlap)."
        case .invalidAudioBuffer:
            "DeFormer input must contain complete interleaved stereo frames."
        case .unknownStem(let stem):
            "Unknown DeFormer stem '\(stem)'."
        }
    }
}
