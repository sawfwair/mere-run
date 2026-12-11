import Foundation

/// Typed configuration for `Gemma4MultiLayerSubPixelProjector`.
public struct Gemma4SubPixelProjectorConfig: Codable, Sendable, Hashable {
    public let encoderDim: Int
    public let melStatsDim: Int
    public let acousticDim: Int
    public let subPixelDim: Int
    public let hiddenDim: Int
    public let outputDim: Int
    public let numTaps: Int
    public let useMultiLayer: Bool
    public let temporalKernelSize: Int
    public let initOutScale: Float
    public let rmsNormEps: Float

    private enum CodingKeys: String, CodingKey {
        case encoderDim = "encoder_dim"
        case melStatsDim = "mel_stats_dim"
        case acousticDim = "acoustic_dim"
        case subPixelDim = "sub_pixel_dim"
        case hiddenDim = "hidden_dim"
        case outputDim = "output_dim"
        case numTaps = "num_taps"
        case useMultiLayer = "use_multi_layer"
        case temporalKernelSize = "temporal_kernel_size"
        case initOutScale = "init_out_scale"
        case rmsNormEps = "rms_norm_eps"
    }

    public init(
        encoderDim: Int = 1_024,
        melStatsDim: Int = 384,
        acousticDim: Int = 512,
        subPixelDim: Int = 1_024,
        hiddenDim: Int = 1_280,
        outputDim: Int = 2_560,
        numTaps: Int = 4,
        useMultiLayer: Bool = true,
        temporalKernelSize: Int = 5,
        initOutScale: Float = 2.3134,
        rmsNormEps: Float = 1e-6
    ) {
        self.encoderDim = encoderDim
        self.melStatsDim = melStatsDim
        self.acousticDim = acousticDim
        self.subPixelDim = subPixelDim
        self.hiddenDim = hiddenDim
        self.outputDim = outputDim
        self.numTaps = numTaps
        self.useMultiLayer = useMultiLayer
        self.temporalKernelSize = temporalKernelSize
        self.initOutScale = initOutScale
        self.rmsNormEps = rmsNormEps
    }

    public func validate() throws {
        guard encoderDim > 0, melStatsDim > 0, acousticDim > 0,
              subPixelDim > 0, hiddenDim > 0, outputDim > 0,
              numTaps > 0, temporalKernelSize > 0, temporalKernelSize % 2 == 1 else {
            throw Gemma4Error.unsupportedConfiguration(
                "Invalid Gemma4SubPixelProjectorConfig dimensions or kernel size."
            )
        }
    }
}

/// Typed configuration for `Gemma4AcousticCueResidual`.
public struct Gemma4AcousticCueResidualConfig: Codable, Sendable, Hashable {
    public let melStatsDim: Int
    public let encoderDim: Int
    public let midDim: Int
    public let outputDim: Int
    public let temporalKernelSize: Int
    public let initGate: Float
    public let rmsNormEps: Float

    private enum CodingKeys: String, CodingKey {
        case melStatsDim = "mel_stats_dim"
        case encoderDim = "encoder_dim"
        case midDim = "mid_dim"
        case outputDim = "output_dim"
        case temporalKernelSize = "temporal_kernel_size"
        case initGate = "init_gate"
        case rmsNormEps = "rms_norm_eps"
    }

    public init(
        melStatsDim: Int = 384,
        encoderDim: Int = 1_024,
        midDim: Int = 512,
        outputDim: Int = 2_560,
        temporalKernelSize: Int = 5,
        initGate: Float = 0.5,
        rmsNormEps: Float = 1e-6
    ) {
        self.melStatsDim = melStatsDim
        self.encoderDim = encoderDim
        self.midDim = midDim
        self.outputDim = outputDim
        self.temporalKernelSize = temporalKernelSize
        self.initGate = initGate
        self.rmsNormEps = rmsNormEps
    }

    public func validate() throws {
        guard melStatsDim > 0, encoderDim > 0, midDim > 0, outputDim > 0,
              temporalKernelSize > 0, temporalKernelSize % 2 == 1 else {
            throw Gemma4Error.unsupportedConfiguration(
                "Invalid Gemma4AcousticCueResidualConfig dimensions or kernel size."
            )
        }
    }
}

/// Typed configuration for `Gemma4GatedAcousticSubPixelProjector`.
public struct Gemma4GatedAcousticSubPixelConfig: Codable, Sendable, Hashable {
    public let base: Gemma4SubPixelProjectorConfig
    public let residual: Gemma4AcousticCueResidualConfig

    public init(
        base: Gemma4SubPixelProjectorConfig = Gemma4SubPixelProjectorConfig(),
        residual: Gemma4AcousticCueResidualConfig = Gemma4AcousticCueResidualConfig()
    ) {
        self.base = base
        self.residual = residual
    }

    public func validate() throws {
        try base.validate()
        try residual.validate()
        guard base.outputDim == residual.outputDim,
              base.encoderDim == residual.encoderDim,
              base.melStatsDim == residual.melStatsDim else {
            throw Gemma4Error.unsupportedConfiguration(
                "Gated sub-pixel base and residual projector dimensions must match."
            )
        }
    }
}

/// Typed configuration for the 16-token Perceiver `Gemma4AcousticPrefixProjector`
/// targeting Gemma 4 backbones without a native audio tower (e.g. Gemma 4 26B-A4B MoE).
public struct Gemma4AcousticPrefixProjectorConfig: Codable, Sendable, Hashable {
    public let melStatsDim: Int
    public let encoderDim: Int
    public let hiddenDim: Int
    public let outputDim: Int
    public let numQueries: Int
    public let numHeads: Int
    public let useMultiLayer: Bool
    public let temporalKernelSize: Int
    public let initOutScale: Float
    public let rmsNormEps: Float

    private enum CodingKeys: String, CodingKey {
        case melStatsDim = "mel_stats_dim"
        case encoderDim = "encoder_dim"
        case hiddenDim = "hidden_dim"
        case outputDim = "output_dim"
        case numQueries = "num_queries"
        case numHeads = "num_heads"
        case useMultiLayer = "use_multi_layer"
        case temporalKernelSize = "temporal_kernel_size"
        case initOutScale = "init_out_scale"
        case rmsNormEps = "rms_norm_eps"
    }

    public init(
        melStatsDim: Int = 384,
        encoderDim: Int = 1_024,
        hiddenDim: Int = 512,
        outputDim: Int = 2_816,
        numQueries: Int = 16,
        numHeads: Int = 8,
        useMultiLayer: Bool = true,
        temporalKernelSize: Int = 5,
        initOutScale: Float = 1.6079,
        rmsNormEps: Float = 1e-6
    ) {
        self.melStatsDim = melStatsDim
        self.encoderDim = encoderDim
        self.hiddenDim = hiddenDim
        self.outputDim = outputDim
        self.numQueries = numQueries
        self.numHeads = numHeads
        self.useMultiLayer = useMultiLayer
        self.temporalKernelSize = temporalKernelSize
        self.initOutScale = initOutScale
        self.rmsNormEps = rmsNormEps
    }

    public func validate() throws {
        guard melStatsDim > 0, encoderDim > 0, hiddenDim > 0, outputDim > 0,
              numQueries > 0, numHeads > 0, hiddenDim % numHeads == 0,
              temporalKernelSize > 0, temporalKernelSize % 2 == 1 else {
            throw Gemma4Error.unsupportedConfiguration(
                "Invalid Gemma4AcousticPrefixProjectorConfig dimensions, head count, or kernel size."
            )
        }
    }
}
