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
        let decoded = try Self.withLocalAudioFile(reference) { url in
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

    private static func withLocalAudioFile<Result>(
        _ reference: String, _ body: (URL) throws -> Result
    ) throws -> Result {
        if reference.hasPrefix("data:") {
            let parts = reference.split(separator: ",", maxSplits: 1, omittingEmptySubsequences: false)
            let types: [Substring: String] = ["data:audio/wav;base64": "wav", "data:audio/mpeg;base64": "mp3"]
            guard parts.count == 2, let ext = types[parts[0]],
                  let bytes = Data(base64Encoded: String(parts[1])), !bytes.isEmpty else {
                throw ChatRequestIssue("audio", "Inline audio must contain base64-encoded WAV or MP3 data.")
            }
            let fileManager = FileManager.default
            let directory = fileManager.temporaryDirectory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
            try fileManager.createDirectory(at: directory, withIntermediateDirectories: false,
                                            attributes: [.posixPermissions: 0o700])
            defer { try? fileManager.removeItem(at: directory) }
            let url = directory.appending(path: "audio.\(ext)")
            try bytes.write(to: url)
            return try body(url)
        }
        let url: URL
        if let location = URL(string: reference), location.scheme != nil {
            guard location.isFileURL else { throw ChatRequestIssue("audio", "SOV-Omni expects a local audio file.") }
            url = location
        } else {
            url = URL(fileURLWithPath: reference)
        }
        return try body(url)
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

struct SOVOmniPrompt {
    let tokens: [Int]
    let audio: [SOVOmniAudio]

    init(
        messages: [ChatMessage], request: ChatRequest, tokenizer: Gemma4TokenizerAndTemplate,
        config: SOVOmniConfig, context: Int
    ) throws {
        guard messages.allSatisfy({ $0.imageUrl == nil && $0.videoUrl == nil }) else {
            throw ChatRequestIssue("messages", "SOV-Omni supports text and audio inputs.")
        }
        var clips: [SOVOmniAudio] = []
        var remaining = context
        for message in messages {
            guard let reference = message.audioUrl else { continue }
            let clip = try SOVOmniAudio(reference: reference, context: remaining, stackFactor: config.stackFactor)
            remaining -= SOVOmniAudio.tokenCount(samples: clip.samples.count, stackFactor: config.stackFactor)
            clips.append(clip)
        }
        let base = try tokenizer.encodeForGeneration(
            messages: messages, tools: NativeChatToolPolicy.templateTools(request), includeThinking: request.showThinking,
            maxLength: context, truncate: false, renderAudio: true
        )
        let counts = clips.map { SOVOmniAudio.tokenCount(samples: $0.samples.count, stackFactor: config.stackFactor) }
        tokens = try Self.expand(base, marker: config.audioTokenIndex, counts: counts, context: context)
        audio = clips
    }

    static func expand(_ tokens: [Int], marker: Int, counts: [Int], context: Int) throws -> [Int] {
        let markers = tokens.count(where: { $0 == marker })
        guard markers == counts.count else {
            throw ChatRequestIssue("audio", "The chat template must emit one audio marker per clip.")
        }
        guard counts.reduce(0, +) + tokens.count - markers < context else {
            throw ChatRequestIssue("messages", "SOV-Omni needs room for the complete prompt and at least one output token.")
        }
        var result: [Int] = []
        var next = counts.makeIterator()
        for token in tokens {
            if token == marker, let count = next.next() {
                result.append(contentsOf: repeatElement(marker, count: count))
            } else {
                result.append(token)
            }
        }
        return result
    }
}
