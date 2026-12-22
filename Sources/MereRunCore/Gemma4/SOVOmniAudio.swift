import AudioCodecs
import AudioSOVTranscribeModel
import Foundation
import MediaIO
import MLX

struct SOVOmniAudio {
    static let sampleRate = 16_000
    static let windowSamples = 480_000
    static let hopLength = 160

    let samples: [Float]

    init(reference: String, context: Int, stackFactor: Int) throws {
        let maximumSamples = context * 2 * stackFactor * Self.hopLength
        let decoded = try Gemma4ChatAudio.withLocalFile(reference, model: "SOV-Omni") { url in
            let duration = try MediaAudioIO.probe(url).durationSeconds
            guard context > 0, duration <= Double(maximumSamples) / Double(Self.sampleRate) else {
                throw ChatRequestIssue("audio", "The audio exceeds the remaining model context.")
            }
            return try MediaAudioIO.decode(url, targetSampleRate: Self.sampleRate, channels: 1)
        }
        guard !decoded.samples.isEmpty, decoded.samples.allSatisfy(\.isFinite),
              Self.tokenCount(samples: decoded.samples.count, stackFactor: stackFactor) <= context else {
            throw ChatRequestIssue("audio", "SOV-Omni requires finite audio that fits in the model context.")
        }
        samples = decoded.samples
    }

    static func tokenCount(samples: Int, stackFactor: Int) -> Int {
        let samplesPerToken = hopLength * 2 * stackFactor
        let fullWindows = samples / windowSamples
        let tail = samples % windowSamples
        return fullWindows * ((windowSamples + samplesPerToken - 1) / samplesPerToken)
            + (tail + samplesPerToken - 1) / samplesPerToken
    }

    func embed(using checkpoint: SOVOmniCheckpoint, stackFactor: Int) throws -> MLXArray {
        let frontend = MelSpectrogram()
        var embeddings: [MLXArray] = []
        for offset in stride(from: 0, to: samples.count, by: Self.windowSamples) {
            try Task.checkCancellation()
            let end = min(offset + Self.windowSamples, samples.count)
            // Upstream runs attention over a full padded window before trimming projected rows.
            let states = try checkpoint.encoder(Self.melFeatures(samples[offset..<end], frontend: frontend))
            let projected = checkpoint.projector(states)
            let count = Self.tokenCount(samples: end - offset, stackFactor: stackFactor)
            let valid = contiguous(projected[0..., 0..<count, 0...])
            try MLX.checkedEval(valid)
            embeddings.append(valid)
        }
        return concatenated(embeddings, axis: 1)
    }

    static func melFeatures(_ samples: ArraySlice<Float>, frontend: MelSpectrogram) -> MLXArray {
        let frames = windowSamples / hopLength
        // Include a full silent FFT window so the final column has the same log-Mel value as the padded tail.
        let fftSamples = min(windowSamples, ((samples.count + 400 + hopLength - 1) / hopLength) * hopLength)
        let padded = Array(samples) + Array(repeating: Float(0), count: fftSamples - samples.count)
        let mel = frontend.extract(from: padded)
        guard mel.dim(2) < frames else { return mel }
        let silence = mel[0..., 0..., (-1)...]
        return concatenated([mel, broadcast(silence, to: [1, mel.dim(1), frames - mel.dim(2)])], axis: 2)
    }
}

typealias SOVOmniPrompt = Gemma4AudioPrompt<SOVOmniAudio>

extension Gemma4AudioPrompt where Clip == SOVOmniAudio {
    init(
        messages: [ChatMessage], request: ChatRequest, tokenizer: Gemma4TokenizerAndTemplate,
        config: SOVOmniConfig, context: Int
    ) throws {
        try self.init(messages: messages, request: request, tokenizer: tokenizer, model: "SOV-Omni",
                      markers: .init(soft: config.audioTokenIndex), context: context) { reference, remaining in
            let clip = try SOVOmniAudio(reference: reference, context: remaining, stackFactor: config.stackFactor)
            return (clip, SOVOmniAudio.tokenCount(samples: clip.samples.count, stackFactor: config.stackFactor))
        }
    }
}
