import AudioCore
import Foundation
import MLX
import MLXFFT
import MLXFast

/// The released Flash spectral decoder. Latents are float32 rows at 25 Hz.
public struct ACEMusicDecoder {
    public static let sampleRate = 48_000
    public static let samplesPerFrame = 1920
    public static let latentChannels = 128

    struct Configuration: Decodable {
        let width: Int
        let latentChannels: Int
        let fftSize: Int
        let hopSize: Int
        let samplesPerLatent: Int
        let chunkFrames: Int
        let chunkOverlap: Int

        static func load(_ root: URL) throws -> Self {
            let decoder = JSONDecoder()
            decoder.keyDecodingStrategy = .convertFromSnakeCase
            let config = try decoder.decode(Self.self, from: Data(contentsOf: root.appendingPathComponent("config.json")))
            guard config.width == 128, config.latentChannels == ACEMusicDecoder.latentChannels,
                  config.fftSize == 4096, config.hopSize == 480,
                  config.samplesPerLatent == ACEMusicDecoder.samplesPerFrame,
                  config.chunkFrames == 128, config.chunkOverlap == 32 else {
                throw ACEMusicError.invalidCheckpoint("Unsupported spectral decoder configuration.")
            }
            return config
        }
    }

    private let config: Configuration
    private let bottleneck: ACEMusicDecoderBottleneck
    private let preSplit: ACEMusicDecoderBlock
    private let blocks: [ACEMusicDecoderBlock]
    private let outputWeight: MLXArray
    private let outputBias: MLXArray
    private let hann: MLXArray
    private let dtype: DType

    public init(directory: URL) throws {
        self.config = try Configuration.load(directory)
        var weights = ACEMusicWeights(arrays: try loadArrays(url: directory.appendingPathComponent("weights.safetensors")))
        let dtype: DType = Device.defaultDevice().deviceType == .gpu ? .float16 : .float32
        self.dtype = dtype
        let width = config.width
        bottleneck = try ACEMusicDecoderBottleneck(weights: &weights, width: width, dtype: dtype)
        preSplit = try ACEMusicDecoderBlock(&weights, "pre_split_block", spec: .init(8, 16, 8, 1, 1), width: width, dtype: dtype)
        let specs: [ACEMusicDecoderBlock.Spec] = [
            .init(8, 8, 8, 2, 2), .init(8, 4, 16, 2, 2), .init(4, 4, 32, 1, 2), .init(4, 4, 64, 1, 2),
            .init(4, 2, 128, 1, 4), .init(2, 2, 512, 1, 2), .init(2, 1, 1024, 1, 2),
        ]
        blocks = try specs.enumerated().map { index, spec in
            try ACEMusicDecoderBlock(&weights, "decoder_stream.\(index)", spec: spec, width: width, dtype: dtype)
        }
        outputWeight = try weights.take("output_conv.weight", [2, 7, 7, width], dtype: .float32).asType(dtype)
        outputBias = try weights.take("output_conv.bias", [2], dtype: .float32).asType(dtype)
        try weights.finish()
        hann = RoFormerDSP.periodicHannWindow(length: config.fftSize)
        eval(outputWeight, outputBias, hann)
    }

    /// Decode contiguous PCM. A partial read preserves the original chunk grid.
    public func decode(_ latents: MLXArray, startSample: Int = 0) throws -> AudioWaveform {
        let pieces = try pcm(latents, startSample: startSample)
        return try AudioWaveform(
            interleaved: pieces, channels: 2, sampleRate: Self.sampleRate
        )
    }

    func pcm(_ latents: MLXArray, startSample: Int = 0) throws -> [Float] {
        guard latents.ndim == 2, latents.dim(1) == Self.latentChannels, latents.dim(0) > 0,
              latents.dtype == .float32, all(isFinite(latents)).item(Bool.self) else {
            throw ACEMusicError.invalidRequest("Expected finite float32 audio latents shaped [frames, 128].")
        }
        let count = latents.dim(0)
        let totalSamples = count * Self.samplesPerFrame
        guard (0..<totalSamples).contains(startSample) else {
            throw ACEMusicError.invalidRequest("The PCM start sample is outside the latent window.")
        }
        var result: [Float] = []
        result.reserveCapacity(2 * (totalSamples - startSample))
        var position = startSample
        for chunk in Self.chunks(frames: count, size: config.chunkFrames, overlap: config.chunkOverlap) {
            try Task.checkCancellation()
            let stableEnd = chunk.stableEnd * Self.samplesPerFrame
            guard stableEnd > position else { continue }
            let start = chunk.frames.lowerBound * Self.samplesPerFrame
            let wave = decodeChunk(latents[chunk.frames, 0...])
            let values = wave[(position - start)..<(stableEnd - start), 0...].asArray(Float.self)
            guard values.allSatisfy(\.isFinite) else {
                throw ACEMusicError.generationFailed("The spectral decoder produced non-finite audio.")
            }
            result.append(contentsOf: values)
            position = stableEnd
        }
        return result
    }

    struct Chunk: Equatable {
        let frames: Range<Int>
        let stableEnd: Int
    }

    static func chunks(frames: Int, size: Int, overlap: Int) -> [Chunk] {
        let last = max(0, frames - size)
        let starts = Array(stride(from: 0, to: last, by: size - overlap)) + [last]
        return starts.map { start in
            let end = min(frames, start + size)
            return Chunk(frames: start..<end, stableEnd: start == last ? end : end - overlap / 2)
        }
    }

    private func decodeChunk(_ latents: MLXArray) -> MLXArray {
        let frames = latents.dim(0)
        let low = bottleneck(latents.asType(dtype).expandedDimensions(axis: 0))
            .reshaped(1, frames, 8 * config.width, 8).transposed(0, 1, 3, 2)
        let shared = preSplit(low)
        let stereo = shared.split(parts: 2, axis: -1)
        let features = blocks.reduce(concatenated(stereo, axis: 0)) { $1($0) }
        let spectrum = (conv2d(features, outputWeight, padding: 3) + outputBias).asType(.float32)
        let complex = spectrum[.ellipsis, 0].asType(.complex64)
            + MLXArray(real: 0, imaginary: 1) * spectrum[.ellipsis, 1].asType(.complex64)
        let nyquist = MLXArray.zeros([2, 4 * frames, 1], dtype: .complex64)
        let signals = irfft(concatenated([complex, nyquist], axis: -1), n: config.fftSize, axis: -1)
        return Self.overlapAdd(signals, window: hann, hop: config.hopSize, length: frames * Self.samplesPerFrame).T
    }

    static func overlapAdd(_ frames: MLXArray, window: MLXArray, hop: Int, length: Int) -> MLXArray {
        let size = window.dim(0)
        let count = frames.dim(1)
        #if os(macOS)
        if Device.defaultDevice().deviceType == .gpu {
            return aceMusicOverlapAdd(
                [frames, window],
                template: [("CHANNELS", frames.dim(0)), ("SAMPLES", length),
                           ("FRAMES", count), ("FFT_SIZE", size), ("HOP", hop)],
                grid: (frames.dim(0) * length, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[frames.dim(0), length]], outputDTypes: [.float32]
            )[0]
        }
        #endif
        let positions = MLXArray((0..<count).flatMap { frame in Array(frame * hop..<(frame * hop + size)) })
        let padded = size + (count - 1) * hop
        let accumulated = MLXArray.zeros([frames.dim(0), padded]).at[0..., positions]
            .add((frames * window).reshaped(frames.dim(0), count * size))
        let power = MLXArray.zeros([padded]).at[positions].add(tiled(square(window), repetitions: [count]))
        let crop = size / 2..<(size / 2 + length)
        return accumulated[0..., crop] / power[crop]
    }
}

#if os(macOS)
private let aceMusicOverlapAdd = MLXFast.metalKernel(
    name: "ace_music_overlap_add",
    inputNames: ["frames", "window"], outputNames: ["audio"],
    source: """
        uint index = thread_position_in_grid.x;
        if (index >= CHANNELS * SAMPLES) return;
        uint channel = index / SAMPLES;
        int sample = int(index % SAMPLES) + FFT_SIZE / 2;
        int first = max(0, (sample - FFT_SIZE + HOP) / HOP);
        int last = min(FRAMES - 1, sample / HOP);
        float signal = 0.0f;
        float norm = 0.0f;
        for (int frame = first; frame <= last; ++frame) {
            int offset = sample - frame * HOP;
            float w = window[offset];
            signal += frames[(channel * FRAMES + frame) * FFT_SIZE + offset] * w;
            norm += w * w;
        }
        audio[index] = signal / norm;
        """
)
#endif
