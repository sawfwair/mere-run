import ArgumentParser
import Foundation
import AudioCore
import AudioCodecs
import AudioSTT
import MereRunCore

// MARK: - Speech Transcribe Command

enum SpeechBackendOption: String, ExpressibleByArgument {
    case auto
    case parakeet
    case qwen
    case whistle
    case nemotron
    case sov
    case cohere

    var backend: ASRBackend {
        switch self {
        case .cohere: return .cohere
        case .sov: return .sov
        case .nemotron: return .nemotron
        case .whistle: return .whistle
        case .auto: return .auto
        case .parakeet: return .parakeet
        case .qwen: return .qwen
        }
    }
}

enum SpeechParakeetProviderOption: String, ExpressibleByArgument {
    case mlx
    case coreml
}

enum SpeechTaskOption: String, ExpressibleByArgument {
    case transcribe
    case translate

    var task: ASRTask {
        switch self {
        case .transcribe: return .transcribe
        case .translate: return .translate
        }
    }
}

struct SpeechTranscribe: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "transcribe",
        abstract: "Transcribe or translate speech to text using native ASR backends.",
        discussion: """
        Supports native Parakeet, Qwen, Whistle, Nemotron Transcribe, SOV-Transcribe-1, and Cohere Transcribe 2 backends with policy routing.
        Cohere Transcribe 2 and Nano transcribe files in 14 languages with automatic language detection and optional clean output.
        SOV-Transcribe-1 transcribes files in seven languages with optional instructions and DFlash decoding.
        Nemotron Transcribe defaults to 4-bit routed experts, with an explicit BF16 option. It transcribes and translates to English, and streams one utterance at a time.
        Whistle supports packed CQ2/CQ4 weights, beam search, word timestamps, and seven European languages.
        In auto mode, transcription prefers Parakeet while translation routes to Qwen.

        Example:
          mere.run speech transcribe audio.wav
          mere.run speech transcribe - --stream --input-format pcm-s16le --sample-rate 16000 --jsonl
          mere.run speech transcribe audio.wav --backend parakeet
          mere.run speech transcribe audio.wav --backend parakeet --provider coreml --coreml-encoder /path/to/parakeet-coreml
          mere.run speech transcribe audio.wav --task translate --backend auto
          mere.run speech transcribe audio.wav --backend qwen --model speech-asr-qwen3-1.7b-8bit
        """
    )

    @Argument(help: "Input audio file, or '-' for raw streaming stdin.")
    var audio: String

    @Option(name: [.customShort("o"), .long], help: "Output file for transcript (optional, prints to stdout if omitted).")
    var output: String?

    @Option(name: [.customLong("run-dir")], help: "Keep a durable file-transcription run in a new directory.")
    var runDirectory: String?

    @Option(name: [.customShort("m"), .long], help: "Model ID or local model path override for the selected backend.")
    var model: String?

    @Option(name: [.long], help: "ASR backend: auto, parakeet, qwen, whistle, nemotron, sov, or cohere.")
    var backend: SpeechBackendOption = .auto

    @Option(name: .customLong("cohere-mode"), help: "Cohere transcript mode: verbatim (default) or clean.")
    var cohereMode: String?

    @Option(name: .long, help: "Natural-language transcription instruction for SOV-Transcribe-1.")
    var instruction: String?

    @Option(name: .customLong("draft-model"), help: "SOV DFlash companion model ID or local directory; omitted uses target-only decoding.")
    var draftModel: String?

    @Option(name: .customLong("sov-packed-weights"), help: "Opt-in Q8 expert pack directory; stream and save once, then reuse. Can change recognition output.")
    var sovPackedWeights: String?

    @Option(
        name: [.long],
        help: "Encoder provider: mlx or coreml. Core ML supports --backend parakeet or sov."
    )
    var provider: SpeechParakeetProviderOption = .mlx

    @Option(
        name: [.customLong("coreml-encoder")],
        help: "Mere-built Core ML encoder artifact directory (required with --provider coreml)."
    )
    var coremlEncoder: String?

    @Option(name: [.long], help: "Task: transcribe or translate.")
    var task: SpeechTaskOption = .transcribe

    @Option(name: [.long], help: "Language hint (optional, e.g. 'en', 'zh').")
    var language: String?

    @Option(name: [.long], help: "Maximum tokens to generate (default: 448).")
    var maxTokens: Int = 448

    @Option(name: [.customLong("whistle-weights")], help: "Whistle weights: cactus (packed CQ2/CQ4) or fp32 (local original checkpoint).")
    var whistleWeights: String = "cactus"

    @Option(name: [.customLong("beam-size")], help: "Whistle beam size, 1...8 (1 selects greedy decoding).")
    var beamSize: Int = 5

    @Option(name: [.customLong("decoder-depth")], help: "Whistle decoder depth, 2...8 physical layers selected by bisection.")
    var decoderDepth: Int = 8

    @Option(name: [.customLong("keyword")], help: "Whistle keyword or phrase to bias; repeat for multiple phrases.")
    var keywords: [String] = []

    private var whistleOptions: WhistleOptions {
        WhistleOptions(weights: WhistleOptions.Weights(rawValue: whistleWeights)!, beamSize: beamSize,
                       decoderDepth: decoderDepth, keywords: keywords, wordTimestamps: timestamps)
    }

    @Flag(name: [.long], help: "Enable streaming ASR mode using the selected backend.")
    var stream: Bool = false

    @Option(name: [.customLong("stream-chunk-ms")], help: "Audio feed chunk size in ms for streaming mode.")
    var streamChunkMs: Int = 200

    @Option(name: [.customLong("stream-decode-ms")], help: "Decode interval in ms for streaming mode.")
    var streamDecodeMs: Int = 2_000

    @Option(name: [.customLong("input-format")], help: "Raw stdin format. Protocol v1 accepts pcm-s16le.")
    var inputFormat: String?

    @Option(name: [.customLong("sample-rate")], help: "Raw stdin sample rate. Protocol v1 requires 16000.")
    var sampleRate: Int?

    @Flag(name: [.long], help: "Emit versioned live ASR events as JSON Lines on stdout.")
    var jsonl: Bool = false

    @Flag(
        name: [.customLong("timestamps")],
        inversion: .prefixedNo,
        help: "Include timestamped alignment lines in output when available (default: enabled)."
    )
    var timestamps: Bool = true

    @Flag(name: [.short, .long], help: "Quiet mode (suppress progress output).")
    var quiet: Bool = false

    @Flag(name: [.customLong(RunReceipt.flagName)], help: RunReceipt.flagHelp)
    var receipt: Bool = false

    /// Test seam: forwarded to `CLIASRRouting.transcribe` so the file path can
    /// run against a fixture backend. Setting it also skips the Metal bundle
    /// check, which the fixture does not need. Tests set and clear it around
    /// one `run()`; the CLI never touches it.
    nonisolated(unsafe) static var transcriptionExecutorOverride: (any CLIASRTranscriptionExecutor)?

    private var transcriptionExecutor: (any CLIASRTranscriptionExecutor)? { Self.transcriptionExecutorOverride }

    func validate() throws {
        guard WhistleOptions.Weights(rawValue: whistleWeights) != nil else {
            throw ValidationError("--whistle-weights must be cactus or fp32.")
        }
        try whistleOptions.validate()
        guard maxTokens > 0 else {
            throw ValidationError("--max-tokens must be positive.")
        }
        let selected = try SpeechTranscriptionResolver.route(
            task: task.task, language: language, preferredBackend: backend.backend, modelOverride: model)
        if selected.decision.backend == .cohere, stream {
            throw ValidationError("Cohere Transcribe 2 supports file transcription. Omit --stream.")
        }
        if let cohereMode {
            guard selected.decision.backend == .cohere, CohereASROptions.Mode(rawValue: cohereMode) != nil else {
                throw ValidationError("--cohere-mode accepts verbatim or clean on the Cohere backend.")
            }
        }
        if selected.decision.backend == .sov, stream {
            throw ValidationError("SOV-Transcribe-1 supports file transcription; omit --stream.")
        }
        if instruction != nil || draftModel != nil || sovPackedWeights != nil {
            guard selected.decision.backend == .sov else {
                throw ValidationError("--instruction, --draft-model, and --sov-packed-weights require the SOV backend.")
            }
        }
        let readsStandardInput = audio == "-"
        if let runDirectory {
            guard !stream, !readsStandardInput else {
                throw ValidationError("--run-dir supports non-streaming audio files only.")
            }
            if let output {
                try SpeechTranscriptionRunSession.validateOutput(
                    URL(fileURLWithPath: output), in: URL(fileURLWithPath: runDirectory)
                )
            }
        }
        if receipt && readsStandardInput {
            throw ValidationError("--receipt is not available for raw streaming stdin ('-'); use --jsonl.")
        }
        if stream {
            guard streamChunkMs > 0 else {
                throw ValidationError("--stream-chunk-ms must be > 0.")
            }
            guard streamDecodeMs > 0 else {
                throw ValidationError("--stream-decode-ms must be > 0.")
            }
        }

        if readsStandardInput {
            guard stream else {
                throw ValidationError("Raw stdin requires --stream.")
            }
            guard inputFormat == "pcm-s16le" else {
                throw ValidationError("Raw stdin requires --input-format pcm-s16le.")
            }
            guard sampleRate == 16_000 else {
                throw ValidationError("Raw stdin requires --sample-rate 16000.")
            }
            guard output == nil else {
                throw ValidationError("Raw streaming stdin cannot be combined with --output.")
            }
        } else if inputFormat != nil || sampleRate != nil {
            throw ValidationError("--input-format and --sample-rate are only valid when reading raw stdin ('-').")
        }
        if jsonl && !stream {
            throw ValidationError("--jsonl requires --stream.")
        }
        if jsonl && !readsStandardInput {
            throw ValidationError("--jsonl is only valid with raw streaming stdin ('-').")
        }
        // The capability gate refuses Core ML wherever the options select Qwen3-ASR, translation
        // included; Core ML requires an explicit Parakeet or SOV backend and an artifact.
        if provider == .coreml {
            guard !stream else {
                throw ValidationError("--provider coreml is currently limited to non-streaming transcription.")
            }
            guard backend == .parakeet || backend == .sov else {
                throw ValidationError("--provider coreml requires --backend parakeet or sov.")
            }
            guard let coremlEncoder, !coremlEncoder.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--provider coreml requires --coreml-encoder <artifact-directory>.")
            }
        } else if coremlEncoder != nil {
            throw ValidationError("--coreml-encoder requires --provider coreml.")
        }
    }

    func run() async throws {
        let readsStandardInput = audio == "-"

        if transcriptionExecutor == nil, readsStandardInput || stream {
            try MLXBundleSupport.ensureAvailable(quiet: quiet)
        }
        if readsStandardInput {
            try await runStandardInput()
            return
        }
        let audioURL = URL(fileURLWithPath: audio).standardizedFileURL

        guard FileManager.default.fileExists(atPath: audioURL.path) else {
            throw ValidationError("Audio file not found: \(audioURL.path)")
        }

        if !quiet {
            CLIStderr.write(
                "Task=\(task.rawValue) backend=\(backend.rawValue) provider=\(provider.rawValue)\n"
            )
        }

        let progressHandler: (@Sendable (ASRProgress) -> Void)?
        if quiet {
            progressHandler = nil
        } else {
            progressHandler = { progress in
                var message = "[\(progress.stage.rawValue)]"
                if progress.tokensGenerated > 0 {
                    message += " \(progress.tokensGenerated) tokens"
                }
                if let msg = progress.message {
                    message += " \(msg)"
                }
                CLIStderr.write("\(message)\n")
            }
        }

        let requestRoute = try SpeechTranscriptionResolver.route(
            task: task.task, language: language, preferredBackend: backend.backend, modelOverride: model
        )
        let request = ASRRequest(
            audioURL: audioURL,
            language: language,
            task: task.task,
            maxTokens: maxTokens,
            whistle: requestRoute.decision.backend == .whistle ? whistleOptions : nil,
            sov: instruction != nil || draftModel != nil || sovPackedWeights != nil
                ? SOVTranscribeOptions(instruction: instruction, draftModel: draftModel, packedWeights: sovPackedWeights) : nil,
            cohere: requestRoute.decision.backend == .cohere
                ? CohereASROptions(mode: cohereMode.flatMap(CohereASROptions.Mode.init(rawValue:)) ?? .verbatim,
                                   wordTimestamps: timestamps) : nil
        )

        if stream {
            try await runStreaming(
                request: request,
                audioURL: audioURL,
                progressHandler: progressHandler
            )
            return
        }

        let execution = try await transcribeFile(request, progressHandler: progressHandler)
        let result = execution.result
        let outputText = renderOutput(result: result, includeTimestamps: timestamps)

        if !quiet {
            let durationStr = String(format: "%.2f", result.duration)
            CLIStderr.write(
                "Resolved backend: \(execution.backend.rawValue) (\(execution.decision.reason))\n"
            )
            CLIStderr.write("Audio duration: \(durationStr)s\n")
            if let lang = result.language {
                CLIStderr.write("Language: \(lang)\n")
            }
        }

        let transcriptURL = try writeTranscriptIfRequested(outputText)
        print(outputText)
        try emitReceipt(transcriptURL: transcriptURL)
    }

    private func transcribeFile(
        _ request: ASRRequest, progressHandler: (@Sendable (ASRProgress) -> Void)?
    ) async throws -> SpeechTranscriptionOutcome {
        let executionProvider = try resolvedParakeetExecutionProvider()
        let recording = try runDirectory.map { directory in
            try SpeechTranscriptionRunSession(
                directory: URL(fileURLWithPath: directory),
                requested: SpeechTranscriptionRunOptions(
                    request: request, preferredBackend: backend.backend, modelOverride: model, provider: executionProvider
                )
            )
        }
        do {
            if transcriptionExecutor == nil { try MLXBundleSupport.ensureAvailable(quiet: quiet) }
            return try await CLIASRRouting.transcribe(
                request: request, preferredBackend: backend.backend, modelOverride: model,
                parakeetExecutionProvider: executionProvider, progressHandler: progressHandler,
                recording: recording, executor: transcriptionExecutor
            )
        } catch {
            try recording?.fail(error)
            throw error
        }
    }

    /// Writes the transcript to `--output` when set and returns its URL. The
    /// receipt lists no outputs when the transcript only went to stdout.
    private func writeTranscriptIfRequested(_ outputText: String) throws -> URL? {
        guard let outputPath = output else { return nil }
        let outputURL = URL(fileURLWithPath: outputPath).standardizedFileURL
        if let runDirectory {
            try SpeechTranscriptionRunSession.validateOutput(outputURL, in: URL(fileURLWithPath: runDirectory))
        }
        let outputDir = outputURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)
        try outputText.write(to: outputURL, atomically: true, encoding: .utf8)
        if !quiet {
            CLIStderr.write("Transcript saved to: \(outputURL.path)\n")
        }
        return outputURL
    }

    private func emitReceipt(transcriptURL: URL?) throws {
        try RunReceipt.emit(RunReceipt.transcriptOutputs(transcriptURL), enabled: receipt)
    }

    private func resolvedParakeetExecutionProvider() throws -> ParakeetExecutionProvider {
        switch provider {
        case .mlx:
            return .mlx
        case .coreml:
            guard let coremlEncoder else {
                throw ValidationError("--provider coreml requires --coreml-encoder <artifact-directory>.")
            }
            let artifactURL = URL(fileURLWithPath: coremlEncoder).standardizedFileURL
            var isDirectory: ObjCBool = false
            guard FileManager.default.fileExists(
                atPath: artifactURL.path,
                isDirectory: &isDirectory
            ), isDirectory.boolValue else {
                throw ValidationError("Core ML artifact directory not found: \(artifactURL.path)")
            }
            return .coreML(artifactURL: artifactURL)
        }
    }

    private func runStandardInput() async throws {
        let progressHandler: (@Sendable (ASRProgress) -> Void)?
        if quiet {
            progressHandler = nil
        } else {
            progressHandler = { progress in
                if let message = progress.message {
                    CLIStderr.write("[\(progress.stage.rawValue)] \(message)\n")
                }
            }
        }
        let live = try await makeLiveSession(progressHandler: progressHandler)
        if jsonl {
            try LiveASRCLIWriter.write(.ready())
        } else if !quiet {
            CLIStderr.write("Ready: \(live.backend.rawValue) live ASR (pcm-s16le/16000/mono).\n")
        }
        let eventTask = Task {
            try await LiveASRCLIWriter.consume(live.events, jsonl: jsonl, quiet: quiet)
        }

        var decoder = PCM16LittleEndianDecoder()
        do {
            while let data = try FileHandle.standardInput.read(upToCount: 32_000), !data.isEmpty {
                let samples = decoder.decode(data)
                if !samples.isEmpty {
                    try await live.feed(samples)
                }
            }
            try decoder.validateEOF()
            try await live.finish(.eof)
            try await eventTask.value
        } catch {
            eventTask.cancel()
            await live.cancel()
            if jsonl {
                try? LiveASRCLIWriter.write(.error(
                    code: LiveASRCLIWriter.errorCode(for: error),
                    message: error.localizedDescription
                ))
            }
            throw error
        }
    }

    private func runStreaming(
        request: ASRRequest,
        audioURL: URL,
        progressHandler: (@Sendable (ASRProgress) -> Void)?
    ) async throws {
        let live = try await makeLiveSession(progressHandler: progressHandler)
        let chunkSamples = max(1, (16_000 * streamChunkMs) / 1_000)
        let audioSamples = try AudioReader.readAudio(from: audioURL)

        let eventTask = Task { () throws -> [String] in
            var commits: [String] = []
            for try await event in live.events {
                switch event {
                case .partial(let transcript):
                    if !quiet {
                        CLIStderr.write("[partial] \(transcript.text)\n")
                    }
                case .commit(let transcript):
                    commits.append(transcript.text)
                case .stats:
                    break
                case .final:
                    break
                }
            }
            return commits
        }

        do {
            var start = 0
            while start < audioSamples.count {
                let end = min(audioSamples.count, start + chunkSamples)
                try await live.feed(Array(audioSamples[start..<end]))
                start = end
                try await Task.sleep(for: .milliseconds(streamChunkMs))
            }
            try await live.finish(.eof)

            let text = try await eventTask.value.joined(separator: "\n")
            let result = ASRResult(
                text: text,
                language: request.language,
                duration: Double(audioSamples.count) / 16_000
            )
            let outputText = renderOutput(result: result, includeTimestamps: timestamps)

            if !quiet {
                let durationStr = String(format: "%.2f", result.duration)
                CLIStderr.write("Resolved backend: \(live.backend.rawValue) (streaming_policy_v1)\n")
                CLIStderr.write("Audio duration: \(durationStr)s\n")
                if let lang = result.language {
                    CLIStderr.write("Language: \(lang)\n")
                }
            }

            let transcriptURL = try writeTranscriptIfRequested(outputText)
            print(outputText)
            try emitReceipt(transcriptURL: transcriptURL)
        } catch {
            eventTask.cancel()
            await live.cancel()
            throw error
        }
    }

    private func makeLiveSession(
        progressHandler: (@Sendable (ASRProgress) -> Void)?
    ) async throws -> CLILiveASRSession {
        // Streaming routes like a file (the same backend, and the same model override), except
        // that a local model folder runs whatever the language hint says, as streams always did.
        let route: SpeechTranscriptionRoute
        do {
            route = try SpeechTranscriptionResolver.route(
                task: task.task, language: language, preferredBackend: backend.backend, modelOverride: model,
                followsLocalModel: true
            )
        } catch let issue as SpeechTranscriptionIssue {
            throw ValidationError(issue.message)
        }
        let request = ASRStreamingRequest(
            language: language,
            task: task.task,
            maxTokens: maxTokens,
            sampleRate: 16_000,
            decodeIntervalMs: streamDecodeMs,
            minDecodeAudioMs: 1_600
        )
        let configuration = Qwen3ASRLiveConfiguration(decodeIntervalMs: streamDecodeMs)

        switch route.decision.backend {
        case .cohere:
            throw ValidationError("Cohere Transcribe 2 supports file transcription. Omit --stream.")
        case .sov:
            throw ValidationError("SOV-Transcribe-1 supports file transcription; omit --stream.")
        case .nemotron:
            return try await CLINemotronLiveSession.make(model: route.modelOverride, request: request, configuration: configuration,
                                                         progressHandler: progressHandler)
        case .whistle:
            let generator = WhistleGenerator()
            var liveOptions = whistleOptions
            liveOptions.wordTimestamps = false
            try await generator.prepare(modelPath: route.modelOverride, options: liveOptions, progressHandler: progressHandler)
            var whistleConfiguration = configuration
            whistleConfiguration.maxUtteranceMs = min(whistleConfiguration.maxUtteranceMs, 30_000)
            let live = ASRUtteranceLiveSession(request: request, configuration: whistleConfiguration, redecodeWholeUtterance: true) { samples, language in
                try await generator.transcribePrepared(samples: samples, language: language, maxTokens: request.maxTokens)
            }
            return CLILiveASRSession(backend: .whistle, events: live.events,
                                     feed: { try await live.feed(samples: $0) },
                                     finish: { try await live.finish(reason: $0) }, cancel: { await live.cancel() })
        case .parakeet:
            var parakeetConfiguration = configuration
            parakeetConfiguration.silenceMs = min(configuration.silenceMs, 600)
            let generator = try await CLIParakeetASRLoader.prepare(
                model: route.modelOverride,
                progressHandler: progressHandler
            )
            let live = ParakeetASRLiveSession(
                generator: generator,
                request: request,
                configuration: parakeetConfiguration
            )
            return CLILiveASRSession(
                backend: .parakeet,
                events: live.events,
                feed: { try await live.feed(samples: $0) },
                finish: { try await live.finish(reason: $0) },
                cancel: { await live.cancel() }
            )
        case .qwen:
            let generator = try await CLIQwenASRLoader.prepare(
                model: route.modelOverride,
                progressHandler: progressHandler
            )
            let live = Qwen3ASRLiveSession(
                generator: generator,
                request: request,
                configuration: configuration
            )
            return CLILiveASRSession(
                backend: .qwen,
                events: live.events,
                feed: { try await live.feed(samples: $0) },
                finish: { try await live.finish(reason: $0) },
                cancel: { await live.cancel() }
            )
        }
    }

    private func renderOutput(result: ASRResult, includeTimestamps: Bool) -> String {
        guard includeTimestamps else { return result.text }

        if let sentences = result.sentenceAlignments, !sentences.isEmpty {
            let lines = sentences.map { sentence in
                let text = sentence.text.trimmingCharacters(in: .whitespacesAndNewlines)
                return "[\(formatTimestamp(sentence.startSeconds)) --> \(formatTimestamp(sentence.endSeconds))] \(text)"
            }
            return result.text + "\n\n" + lines.joined(separator: "\n")
        }

        if let tokens = result.tokenAlignments, !tokens.isEmpty {
            let lines = tokens.map { token in
                "[\(formatTimestamp(token.startSeconds)) --> \(formatTimestamp(token.endSeconds))] \(token.text)"
            }
            return result.text + "\n\n" + lines.joined(separator: "\n")
        }

        return result.text
    }

    private func formatTimestamp(_ seconds: TimeInterval) -> String {
        let clamped = max(0, seconds)
        let totalMilliseconds = Int((clamped * 1000).rounded())

        let milliseconds = totalMilliseconds % 1000
        let totalSeconds = totalMilliseconds / 1000
        let secs = totalSeconds % 60
        let totalMinutes = totalSeconds / 60
        let minutes = totalMinutes % 60
        let hours = totalMinutes / 60

        if hours > 0 {
            return String(format: "%02d:%02d:%02d.%03d", hours, minutes, secs, milliseconds)
        }
        return String(format: "%02d:%02d.%03d", minutes, secs, milliseconds)
    }
}
