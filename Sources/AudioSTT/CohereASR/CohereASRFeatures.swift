import AudioCodecs
import Foundation
import MLX

struct CohereASRProcessor: Decodable {
    struct Features: Decodable {
        let samplingRate: Int
        let nFft: Int
        let winLength: Int
        let hopLength: Int
        let preemphasis: Float
        let dither: Float
        let maxAudioClipS: Int
        let overlapChunkSecond: Int
        let featureSize: Int
    }

    let featureExtractor: Features
    let subsamplingFactor: Int
    let wordBoundaryWindowFrames: Int
    let wordBoundaryPenalty: Float
    let wordBoundaryMinDurationFrames: Int

    static func load(from root: URL) throws -> Self {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let settings = try decoder.decode(Self.self, from: Data(contentsOf: root.appendingPathComponent("processor_config.json")))
        let features = settings.featureExtractor
        guard features.samplingRate == 16_000, features.featureSize == 128,
              features.nFft == 512, features.winLength == 400, features.hopLength == 160,
              features.maxAudioClipS == 35, features.overlapChunkSecond == 5,
              settings.subsamplingFactor == 8, settings.wordBoundaryWindowFrames > 0,
              settings.wordBoundaryPenalty >= 0, settings.wordBoundaryMinDurationFrames > 0 else {
            throw CohereASRError.processor
        }
        return settings
    }

    /// The five-second search window locates a quiet cut without repeating audio.
    func chunks(_ samples: [Float]) throws -> [Range<Int>] {
        let rate = featureExtractor.samplingRate
        let maximum = featureExtractor.maxAudioClipS * rate
        let search = featureExtractor.overlapChunkSecond * rate
        let window = rate / 10
        var chunks: [Range<Int>] = []
        var start = 0
        while samples.count - start > maximum {
            try Task.checkCancellation()
            let end = start + maximum
            var quietest = end - search
            var minimum = Float.infinity
            for point in stride(from: end - search, to: end - window, by: window) {
                let energy = samples[point..<(point + window)].reduce(Float.zero) { $0 + $1 * $1 }
                if energy < minimum {
                    quietest = point
                    minimum = energy
                }
            }
            chunks.append(start..<quietest)
            start = quietest
        }
        if start < samples.count { chunks.append(start..<samples.count) }
        return chunks
    }
}

struct CohereASRFeatures {
    let config: CohereASRProcessor.Features
    let filterbank: MLXArray
    let fft: RealFFTPlan
    let window: [Float]

    init(config: CohereASRProcessor.Features, filterbank: MLXArray) throws {
        self.config = config
        self.filterbank = filterbank
        fft = try RealFFTPlan(size: config.nFft)
        window = (0..<config.winLength).map { 0.5 - 0.5 * cos(Float(2 * Double.pi * Double($0) / Double(config.winLength - 1))) }
    }

    func extract(_ samples: ArraySlice<Float>) throws -> MLXArray {
        let count = samples.count
        let frames = max(1, count / config.hopLength)
        let waveform = MLXArray(Array(samples))
        let noise = MLXRandom.normal([count], key: MLXRandom.key(UInt64(count)))
        var emphasized = (waveform + config.dither * noise).asArray(Float.self)
        for index in stride(from: count - 1, to: 0, by: -1) {
            emphasized[index] -= config.preemphasis * emphasized[index - 1]
        }

        let bins = config.nFft / 2 + 1
        var powers: [Float] = []
        powers.reserveCapacity(frames * bins)
        var buffer = [Float](repeating: 0, count: config.nFft)
        for frame in 0..<frames {
            if frame.isMultiple(of: 64) { try Task.checkCancellation() }
            let start = frame * config.hopLength - config.winLength / 2
            for index in window.indices {
                let source = start + index
                buffer[index] = emphasized.indices.contains(source) ? emphasized[source] * window[index] : 0
            }
            let power = fft.powerSpectrum(buffer)
            #if canImport(Accelerate)
            powers.append(contentsOf: power.lazy.map { $0 * 0.25 })
            #else
            powers.append(contentsOf: power)
            #endif
        }
        let mel = log(matmul(MLXArray(powers, [frames, bins]), filterbank.T) + Float(0x1p-24))
        let centered = mel - mean(mel, axis: 0, keepDims: true)
        let variance = sum(square(centered), axis: 0, keepDims: true) / Float(max(1, frames - 1))
        return (centered / (sqrt(variance) + 1e-5)).expandedDimensions(axis: 0)
    }
}
