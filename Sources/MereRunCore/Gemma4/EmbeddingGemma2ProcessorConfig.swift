import Foundation

package struct EmbeddingGemma2ProcessorConfig: Decodable {
    package let imageProcessor: Vision
    package let videoProcessor: Vision
    package let featureExtractor: Audio
    enum CodingKeys: String, CodingKey {
        case imageProcessor = "image_processor", videoProcessor = "video_processor", featureExtractor = "feature_extractor"
    }
    package struct Vision: Decodable {
        package let patchSize: Int
        package let poolingKernelSize: Int
        package let maxSoftTokens: Int
        package let doResize: Bool
        package let doRescale: Bool
        package let doNormalize: Bool
        package let resample: Int
        package let rescaleFactor: Float
        let numFrames: Int?
        let imageMean: [Float]?
        let imageStd: [Float]?
        package let fps: Double?
        package let maxFrames: Int?
        package let addTimestamps: Bool?
        package let overflowStrategy: String?
        enum CodingKeys: String, CodingKey {
            case patchSize = "patch_size", poolingKernelSize = "pooling_kernel_size", maxSoftTokens = "max_soft_tokens"
            case doResize = "do_resize", doRescale = "do_rescale", doNormalize = "do_normalize", resample
            case rescaleFactor = "rescale_factor", fps, maxFrames = "max_frames", addTimestamps = "add_timestamps"
            case overflowStrategy = "overflow_strategy"
            case numFrames = "num_frames", imageMean = "image_mean", imageStd = "image_std"
        }
    }
    package struct Audio: Decodable {
        package let samplingRate: Int
        package let featureSize: Int
        package let frameLength: Int
        package let hopLength: Int
        package let fftLength: Int
        package let melFloor: Double
        package let minFrequency: Double
        package let maxFrequency: Double
        package let dither: Double
        package let preemphasis: Double
        package let inputScaleFactor: Double
        package let perBinMean: [Double]?
        package let perBinStddev: [Double]?
        enum CodingKeys: String, CodingKey {
            case samplingRate = "sampling_rate", featureSize = "feature_size", frameLength = "frame_length"
            case hopLength = "hop_length", fftLength = "fft_length", melFloor = "mel_floor"
            case minFrequency = "min_frequency", maxFrequency = "max_frequency", dither, preemphasis
            case inputScaleFactor = "input_scale_factor", perBinMean = "per_bin_mean", perBinStddev = "per_bin_stddev"
        }
    }
    package func validate(vision: EmbeddingGemma2VisionConfig) throws {
        try imageProcessor.validate(tower: vision)
        try videoProcessor.validate(tower: vision)
        try featureExtractor.validate()
        guard videoProcessor.fps == 1, videoProcessor.maxFrames == 32,
              videoProcessor.addTimestamps == false, videoProcessor.overflowStrategy == "uniform" else {
            throw EmbeddingGemma2Error.invalidConfiguration("Unsupported video preprocessing configuration.")
        }
    }
}

extension EmbeddingGemma2ProcessorConfig.Vision {
    func validate(tower: EmbeddingGemma2VisionConfig) throws {
        let identityNormalization = !doNormalize || (imageMean == [0, 0, 0] && imageStd == [1, 1, 1])
        guard patchSize == tower.patchSize, poolingKernelSize == tower.poolingKernelSize,
              maxSoftTokens > 0, doResize, doRescale, identityNormalization,
              (1...32).contains(numFrames ?? 32), resample == 3, rescaleFactor == Float(1.0 / 255) else {
            throw EmbeddingGemma2Error.invalidConfiguration("Unsupported vision preprocessing configuration.")
        }
    }
}

extension EmbeddingGemma2ProcessorConfig.Audio {
    func validate() throws {
        guard samplingRate == 16_000, featureSize == 128, frameLength == 320,
              hopLength == 160, fftLength == 512, melFloor > 0,
              minFrequency == 0, maxFrequency == 8_000, dither == 0,
              preemphasis == 0, inputScaleFactor == 1,
              perBinMean == nil, perBinStddev == nil else {
            throw EmbeddingGemma2Error.invalidConfiguration("Unsupported audio preprocessing configuration.")
        }
    }
}
