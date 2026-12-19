import ArgumentParser
import Foundation
import AudioCore
import AudioCodecs
import AudioSTT
import AudioTTS
import MereRunCore

// MARK: - Speech Synthesize Command

enum TalkModeOption: String, ExpressibleByArgument {
    case style
    case clone
}

struct SpeechSynthesize: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "synthesize",
        abstract: "Generate speech from text using a native TTS model.",
        discussion: """
        Converts text to speech using Qwen3-TTS, Breeze TTS 2, Phonon 31m, or DRAMA-3.
        Qwen3-TTS is downloaded from Hugging Face on first use. Breeze TTS 2
        and DRAMA-3 require an explicit license-reviewed model pull.
        DRAMA-3 uses inline event and speaker tags for delivery control.

        The CustomVoice checkpoint (speech-tts-qwen3-1.7b-customvoice) also speaks as a named speaker in
        style mode: \(Qwen3TTSResources.customVoiceSpeakers.joined(separator: ", ")).
        A local CustomVoice checkpoint lists its own in config.json (talker_config.spk_id).

        Example:
          mere.run speech synthesize "Hello, world!" -o hello.wav
          mere.run speech synthesize "Welcome to mere.run." --voice "A calm British male voice" -o welcome.wav
          mere.run speech synthesize "Welcome to mere.run." --model speech-tts-qwen3-1.7b-customvoice --speaker ryan -o welcome.wav
          mere.run speech synthesize "Hello." --model speech-tts-phonon-31m -o phonon.wav
          mere.run speech synthesize "Hello." --model speech-tts-breeze-2 --voice "A warm voice" -o breeze.wav
          mere.run speech synthesize "[excited] Hello!" --model speech-tts-drama-3 --seed 42 -o drama.wav
        """
    )

    @Argument(help: "Text to convert to speech.")
    var text: String

    @Option(name: [.customShort("o"), .long], help: "Output WAV file path (required).")
    var output: String

    @Option(name: [.customShort("m"), .long], help: "TTS model id (Qwen3, speech-tts-breeze-2, speech-tts-phonon-31m, or speech-tts-drama-3) or a local model path.")
    var model: String = Qwen3TTSResources.defaultModelId

    @Option(
        name: [.customShort("v"), .long],
        help: "Voice description for speech style. With --speaker, an optional delivery instruction; the default description is not sent."
    )
    var voice: String = TTSRequest.defaultVoiceDescription

    @Option(name: [.long], help: "Named speaker of a CustomVoice checkpoint (style mode), such as ryan or vivian. See the discussion for the list.")
    var speaker: String?

    @Option(name: [.long], help: "Voice mode: style or clone.")
    var mode: TalkModeOption = .style

    @Option(name: [.long], help: "Saved profile id or name (clone mode).")
    var profile: String?

    @Option(name: [.long], help: "Reference audio file path (clone mode).")
    var refAudio: String?

    @Option(name: [.long], help: "Reference transcript override (clone mode).")
    var refText: String?

    @Option(name: [.long], help: "Language hint (default: auto).")
    var language: String = TTSRequest.defaultLanguage

    @Option(name: [.long], help: "Save this reference as a reusable profile name.")
    var saveProfile: String?

    @Option(name: [.long], help: "Sampling temperature (DRAMA-3 defaults to 1.0, other models to 0.6).")
    var temperature: Float?

    @Option(name: [.long], help: "DRAMA-3 acoustic frames per text chunk (1–4096, default 1024).")
    var maxNewTokens: Int?

    @Option(name: [.long], help: "Breeze TTS 2, Phonon, or DRAMA-3 sampling seed (unsigned integer).")
    var seed: UInt64?

    @Option(name: [.customLong("cfg-scale")], help: "Breeze TTS 2 voice guidance scale (0–20; default: 4).")
    var cfgScale: Float?

    @Flag(name: [.long], help: "Enable streaming TTS mode.")
    var stream: Bool = false

    @Option(name: [.customLong("stream-chunk-tokens")], help: "Streaming interval (7 frames for DRAMA-3, otherwise 25 tokens).")
    var streamChunkTokens: Int?

    @Flag(name: [.short, .long], help: "Quiet mode (suppress progress output).")
    var quiet: Bool = false

    @Flag(name: [.customLong(CLIGenerationProgressPrinter.flagName)], help: CLIGenerationProgressPrinter.flagHelp)
    var progressJson: Bool = false

    @Flag(name: [.customLong(RunReceipt.flagName)], help: RunReceipt.flagHelp)
    var receipt: Bool = false

    /// Supplies fixture audio without loading a model. Tests restore it after each run.
    nonisolated(unsafe) static var synthesizerOverride: (any SpeechSynthesisExecutor)?

    private func streamingOptions(drama3: Bool) -> TTSStreamingOptions? {
        guard stream else { return nil }
        return TTSStreamingOptions(chunkTokenInterval: streamChunkTokens ?? (drama3 ? 7 : 25),
                                   emitTokenEvents: !quiet || progressJson)
    }

    /// A named speaker already has a voice, so the default description would only fight it: with
    /// `--speaker`, `--voice` is sent only when it says something else, as upstream's CustomVoice
    /// takes no instruction unless one is given.
    private var voiceDescription: String {
        if mode == .clone && voice == TTSRequest.defaultVoiceDescription { return "" }
        return normalized(speaker) != nil && voice == TTSRequest.defaultVoiceDescription ? "" : voice
    }

    private func validatedSelection() throws -> SpeechSynthesisModelSelection {
        let selection = try SpeechSynthesisModelSelection.resolve(model)
        if selection.backend == .drama3 {
            try Drama3Segments.validateFrameLimit(maxNewTokens)
            _ = try Drama3Segments.split(text)
        } else if maxNewTokens != nil {
            throw ValidationError("--max-new-tokens requires DRAMA-3.")
        }
        return selection
    }

    func synthesisPlan(outputURL: URL, cloneReference: TTSCloneReference? = nil,
                       selection: SpeechSynthesisModelSelection? = nil) throws -> SpeechSynthesisPlan {
        let drama3 = try (selection ?? validatedSelection()).backend == .drama3
        return try SpeechSynthesisPlan(
            request: TTSRequest(
                text: text, voiceDescription: voiceDescription, voiceMode: mode == .clone ? .clone : .style,
                speaker: normalized(speaker), cloneReference: cloneReference, language: normalizedLanguageOrAuto(language),
                temperature: temperature ?? (drama3 ? 1 : TTSRequest.defaultTemperature), seed: seed,
                cfgScale: cfgScale, maxNewTokens: maxNewTokens, outputURL: outputURL
            ),
            streamingOptions: streamingOptions(drama3: drama3)
        )
    }

    func run() async throws {
        try SpeechSynthesisPlan.validateParameters(text: text, temperature: temperature ?? TTSRequest.defaultTemperature, speed: TTSRequest.defaultSpeed)
        try SpeechSynthesisPlan.validateStreamingOptions(streamingOptions(drama3: false))
        try SpeechSynthesisPlan.validateCFGScale(cfgScale)
        let selection = try validatedSelection()
        if selection.backend == .qwen3 && seed != nil {
            throw ValidationError("--seed requires Breeze TTS 2, Phonon 31m, or DRAMA-3.")
        }
        if selection.backend != .breeze && cfgScale != nil {
            throw ValidationError("--cfg-scale is supported only by Breeze TTS 2.")
        }
        if selection.backend == .phonon {
            try PhononGenerator.validate(synthesisPlan(outputURL: URL(fileURLWithPath: output), selection: selection).request)
        }
        if (selection.backend == .breeze || selection.backend == .drama3) && mode == .clone
            && normalized(profile) == nil && normalized(refText) == nil {
            throw ValidationError("This model requires --ref-text with the exact reference transcript or a saved profile.")
        }
        if Self.synthesizerOverride == nil {
            try MLXBundleSupport.ensureAvailable(quiet: quiet)
        }
        let outputURL = URL(fileURLWithPath: output).standardizedFileURL
        let reference = mode == .clone ? try await resolveCloneReference(profileStore: VoiceProfileStore()) : nil
        let plan = try synthesisPlan(outputURL: outputURL, cloneReference: reference, selection: selection)
        try plan.validateForExecution()
        if let executor = Self.synthesizerOverride {
            try await run(plan: plan, executor: executor, modelName: selection.displayName)
            return
        }
        let generator = selection.makeGenerator { [progressJson] limit in
            if progressJson {
                JSONProgressStream().mark(stage: "frameLimitReached", step: limit, totalSteps: limit)
            } else {
                CLIStderr.write("Warning: a DRAMA-3 chunk reached \(limit) frames and may end early. Shorten the text or increase --max-new-tokens.\n")
            }
        }
        do {
            try await run(plan: plan, executor: selection.executor(using: generator),
                          modelName: selection.displayName)
            await generator.unload()
        } catch {
            await generator.unload()
            throw error
        }
    }

    private func run(plan: SpeechSynthesisPlan, executor: any SpeechSynthesisExecutor, modelName: String) async throws {
        if !quiet {
            let suffix = plan.streamingOptions == nil ? "" : " (streaming)"
            FileHandle.standardError.write(Data("Generating speech with native \(modelName)\(suffix)...\n".utf8))
        }
        let result: TTSResult
        if plan.streamingOptions != nil {
            result = try await runStreaming(plan: plan, executor: executor)
        } else {
            result = try await SpeechSynthesisOperation.execute(plan, executor: executor, progressHandler: progressHandler()).result
        }
        if !quiet {
            let durationStr = String(format: "%.2f", result.duration)
            FileHandle.standardError.write(Data("Audio saved to: \(result.audioURL.path)\n".utf8))
            FileHandle.standardError.write(Data("Duration: \(durationStr)s @ \(result.sampleRate)Hz\n".utf8))
        }
        print(result.audioURL.path)
        try RunReceipt.emit(RunReceipt.generatedAudioOutputs(audio: result.audioURL), enabled: receipt)
    }

    private func progressHandler() -> (@Sendable (TTSProgress) -> Void)? {
        if progressJson {
            let progressStream = JSONProgressStream()
            return { progress in
                progressStream.report(stage: progress.stage.rawValue, step: progress.tokensGenerated, totalSteps: 0)
            }
        }
        if quiet { return nil }
        return { progress in
            var message = "[\(progress.stage.rawValue)]"
            if progress.tokensGenerated > 0 { message += " \(progress.tokensGenerated) tokens" }
            if let detail = progress.message { message += " \(detail)" }
            FileHandle.standardError.write(Data("\(message)\n".utf8))
        }
    }

    private func runStreaming(plan: SpeechSynthesisPlan, executor: any SpeechSynthesisExecutor) async throws -> TTSResult {
        var tokenCount = 0
        var streamedSamples = 0
        let progressStream = progressJson ? JSONProgressStream() : nil
        for try await event in try SpeechSynthesisOperation.stream(plan, executor: executor) {
            switch event {
            case .token:
                tokenCount += 1
                if tokenCount % 25 == 0 {
                    if let progressStream {
                        progressStream.report(stage: TTSStage.generating.rawValue, step: tokenCount, totalSteps: 0)
                    } else if !quiet {
                        FileHandle.standardError.write(Data("[generating] \(tokenCount) tokens\n".utf8))
                    }
                }
            case .audioChunk(let samples, _):
                streamedSamples += samples.count
                if let progressStream {
                    progressStream.mark(stage: "audioChunk", step: streamedSamples, totalSteps: 0)
                } else if !quiet {
                    FileHandle.standardError.write(Data("[audioChunk] \(streamedSamples) samples\n".utf8))
                }
            case .completed(let result):
                return result
            }
        }
        try Task.checkCancellation()
        throw SpeechSynthesisError.invalidStream("Streaming TTS completed without a final result.")
    }

    private func resolveCloneReference(profileStore: VoiceProfileStore) async throws -> TTSCloneReference {
        if let profile = normalized(profile) {
            guard let saved = try await profileStore.profile(matching: profile) else {
                throw ValidationError("Profile not found: \(profile)")
            }

            let audioURL = await profileStore.referenceAudioURL(for: saved)
            let transcript = try await resolveTranscript(
                refText: refText,
                fallback: saved.transcript,
                audioURL: audioURL
            )

            return TTSCloneReference(
                audioURL: audioURL,
                transcript: transcript,
                language: saved.language ?? normalizedLanguage(language),
                profileID: saved.id
            )
        }

        guard let refAudio = normalized(refAudio) else {
            throw ValidationError("Clone mode requires --profile or --ref-audio.")
        }

        let audioURL = URL(fileURLWithPath: refAudio).standardizedFileURL
        guard FileManager.default.fileExists(atPath: audioURL.path) else {
            throw ValidationError("Reference audio not found: \(audioURL.path)")
        }

        let transcript = try await resolveTranscript(refText: refText, fallback: nil, audioURL: audioURL)

        var profileID: UUID?
        if let saveProfileName = normalized(saveProfile) {
            let created = try await profileStore.createProfile(
                name: saveProfileName,
                referenceAudioURL: audioURL,
                transcript: transcript,
                language: normalizedLanguage(language)
            )
            profileID = created.id
            if !quiet {
                FileHandle.standardError.write(Data("Saved profile '\(created.name)' (\(created.id.uuidString))\n".utf8))
            }
        }

        return TTSCloneReference(
            audioURL: audioURL,
            transcript: transcript,
            language: normalizedLanguage(language),
            profileID: profileID
        )
    }

    private func resolveTranscript(refText: String?, fallback: String?, audioURL: URL) async throws -> String {
        if let provided = normalized(refText) {
            return provided
        }

        if let fallback = normalized(fallback) {
            return fallback
        }

        if !quiet {
                    FileHandle.standardError.write(Data("Transcribing reference audio with the speech transcriber...\n".utf8))
                }
        let asrRequest = ASRRequest(
            audioURL: audioURL,
            language: normalizedLanguage(language),
            task: .transcribe,
            maxTokens: 448
        )
        let execution = try await CLIASRRouting.transcribe(
            request: asrRequest,
            preferredBackend: .auto,
            modelOverride: nil,
            progressHandler: nil
        )
        let result = execution.result
        let transcript = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !transcript.isEmpty else {
            throw ValidationError("Auto-transcription returned empty text. Use --ref-text.")
        }
        return transcript
    }

    private func normalized(_ value: String?) -> String? {
        guard let value else { return nil }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private func normalizedLanguage(_ value: String?) -> String? {
        guard let normalized = normalized(value) else { return nil }
        if normalized.lowercased() == "auto" {
            return nil
        }
        return normalized
    }

    private func normalizedLanguageOrAuto(_ value: String?) -> String {
        normalized(value) ?? "auto"
    }
}
