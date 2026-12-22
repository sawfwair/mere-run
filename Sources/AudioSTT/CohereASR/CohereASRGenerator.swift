import AudioCohereASRModel
import AudioCore
import Foundation
import MediaIO
import MereRunCore
import MLX
@preconcurrency import Tokenizers

/// Runs one file with one resident checkpoint and a fresh decoder cache per audio chunk.
actor CohereASRGenerator {
    static let languages: Set<String> = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]

    static func validate(task: ASRTask, language: String?) throws -> String? {
        guard task == .transcribe else {
            throw SpeechTranscriptionIssue("unsupported_task", "Cohere Transcribe 2 supports speech transcription.")
        }
        guard let raw = language?.trimmingCharacters(in: .whitespacesAndNewlines),
              !raw.isEmpty, raw.lowercased() != "auto" else { return nil }
        guard let code = ASRBackendRouting.normalizeLanguageHint(raw), languages.contains(code) else {
            throw SpeechTranscriptionIssue("unsupported_language", "Cohere Transcribe 2 does not support the language hint \(raw).")
        }
        return code
    }

    func transcribe(_ request: ASRRequest, modelID: String, modelPath: String?,
                    progress: (@Sendable (ASRProgress) -> Void)?) async throws -> ASRResult {
        let language = try Self.validate(task: request.task, language: request.language)
        let options = request.cohere ?? CohereASROptions()
        let resolved = try await ManagedModelResolver.resolveForRuntime(
            requestedModel: modelPath ?? modelID, defaultModelID: CohereASRResources.nanoID)
        try Task.checkCancellation()
        progress?(ASRProgress(stage: .loadingModel, message: "Loading native Cohere Transcribe 2 weights..."))
        let settings = try CohereASRProcessor.load(from: resolved.url)
        let tokenizer = try await AutoTokenizer.from(modelFolder: resolved.url)
        let alignmentTokenizer = options.wordTimestamps
            ? try await AutoTokenizer.from(modelFolder: resolved.url.appendingPathComponent("alignment_tokenizer")) : nil
        progress?(ASRProgress(stage: .loadingAudio, message: "Reading audio at 16 kHz..."))
        let audio = try MediaAudioIO.decode(request.audioURL, targetSampleRate: 16_000, channels: 1)
        return try await MLXRequestStreams.withStream(isolation: self) {
            defer { Memory.clearCache() }
            return try generate(samples: audio.samples, root: resolved.url, maxTokens: request.maxTokens,
                                language: language, options: options, settings: settings, tokenizer: tokenizer,
                                alignmentTokenizer: alignmentTokenizer, progress: progress)
        }
    }

    private func generate(
        samples: [Float], root: URL, maxTokens: Int, language: String?, options: CohereASROptions,
        settings: CohereASRProcessor, tokenizer: any Tokenizer, alignmentTokenizer: (any Tokenizer)?,
        progress: (@Sendable (ASRProgress) -> Void)?
    ) throws -> ASRResult {
        try Task.checkCancellation()
        guard !samples.isEmpty, samples.allSatisfy(\.isFinite) else {
            throw SpeechTranscriptionIssue("invalid_audio", "Cohere Transcribe 2 expects nonempty, finite audio.")
        }
        let model = try CohereASRModel(root: root)
        let prompt = try Self.prompt(tokenizer: tokenizer, config: model.config, language: language, mode: options.mode)
        let features = try CohereASRFeatures(config: settings.featureExtractor, filterbank: model.filterbank)
        let chunks = try settings.chunks(samples)
        var transcripts: [String] = []
        var alignments: [ASRTokenAlignment] = []
        for (index, chunk) in chunks.enumerated() {
            progress?(ASRProgress(stage: .extractingFeatures, message: "Encoding audio chunk \(index + 1)/\(chunks.count)..."))
            let mel = try features.extract(samples[chunk])
            let encoded = try model.encode(mel, timestamps: options.wordTimestamps)
            progress?(ASRProgress(stage: .transcribing, message: "Decoding audio chunk \(index + 1)/\(chunks.count)..."))
            let tokens = try model.generate(audio: encoded, prompt: prompt, maxTokens: min(maxTokens, model.config.maxDecoderPositions - prompt.count))
            let text = tokenizer.decode(tokens: tokens, skipSpecialTokens: true).trimmingCharacters(in: .whitespacesAndNewlines)
            if text.isEmpty { continue }
            transcripts.append(text)
            if let alignmentTokenizer, let ctc = encoded.ctc, let boundaries = encoded.boundaries {
                let noSpace = Self.usesUnspacedText(text, language: language)
                let words = noSpace ? tokenizer.encode(text: text, addSpecialTokens: false)
                    .map { tokenizer.decode(tokens: [$0], skipSpecialTokens: true) }
                    : text.split(whereSeparator: \.isWhitespace).map(String.init)
                alignments += try CohereASRAlignment.align(
                    words, tokenizer: alignmentTokenizer, ctc: ctc, boundaries: boundaries, settings: settings, sampleOffset: chunk.lowerBound)
            }
        }
        try Task.checkCancellation()
        let separator = Self.usesUnspacedText(transcripts.joined(), language: language) ? "" : " "
        return ASRResult(text: transcripts.joined(separator: separator), language: language,
                         duration: Double(samples.count) / 16_000, tokenAlignments: options.wordTimestamps ? alignments : nil)
    }

    static func prompt(tokenizer: any Tokenizer, config: CohereASRConfig, language: String?, mode: CohereASROptions.Mode) throws -> [Int] {
        let control = ["<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|\(mode.rawValue)|>", "<|\(language ?? "unklang")|>"]
        let ids = control.compactMap { tokenizer.convertTokenToId($0) }
        guard ids.count == control.count, tokenizer.convertTokenToId("▁") == config.decoderStartTokenId,
              tokenizer.eosTokenId == config.eosTokenId else {
            throw CohereASRError.tokenizer
        }
        return [config.decoderStartTokenId] + ids
    }

    private static func usesUnspacedText(_ text: String, language: String?) -> Bool {
        if let language { return language == "ja" || language == "zh" }
        let letters = text.unicodeScalars.filter { CharacterSet.letters.contains($0) }
        let ranges: [ClosedRange<UInt32>] = [0x3040...0x30ff, 0x31f0...0x31ff, 0x3400...0x4dbf, 0x4e00...0x9fff,
                                            0xf900...0xfaff, 0xff66...0xff9f, 0x20000...0x2ceaf, 0x2f800...0x2fa1f]
        return letters.count < 2 * letters.filter { letter in ranges.contains { $0.contains(letter.value) } }.count
    }
}

enum CohereASRError: LocalizedError {
    case processor
    case tokenizer

    var errorDescription: String? {
        switch self {
        case .processor: "Unsupported Cohere Transcribe 2 processor configuration."
        case .tokenizer: "Tokenizer does not match the Cohere Transcribe 2 checkpoint."
        }
    }
}
