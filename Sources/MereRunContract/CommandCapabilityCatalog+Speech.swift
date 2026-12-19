import Foundation

extension MereRunCapabilityCatalog {
    public static let speechSynthesize = MereRunCommandCapability(
        id: "speech.synthesize",
        command: ["speech", "synthesize"],
        title: "Synthesize speech",
        summary: "Create styled or cloned speech, including streaming output.",
        arguments: [
            .init(name: "text", label: "Text", kind: .string, required: true)
        ],
        options: [
            .init(flag: "--output", aliases: ["-o"], label: "Output", kind: .file, required: true, group: Group.output, tier: .essential),
            .init(
                flag: "--model", aliases: ["-m"], label: "Model", kind: .string,
                defaultValue: "speech-tts-qwen3-1.7b-voicedesign", group: Group.modelAndAdapters, tier: .essential
            ),
            .init(
                flag: "--voice", aliases: ["-v"], label: "Voice", kind: .string,
                defaultValue: "A calm female voice with clear pronunciation", group: Group.prompt, tier: .essential
            ).scoped(SpeechSynthesizeFamily.only(.style, .customVoice, .breeze, .breezeClone, ignoredBy: [.clone])),
            // The published CustomVoice checkpoint's speakers (`talker_config.spk_id`). The gate
            // compares no value: the command checks the name against the checkpoint that runs, so
            // a local CustomVoice folder can name its own.
            .init(
                flag: "--speaker", label: "Speaker", kind: .choice,
                choices: ["aiden", "dylan", "eric", "ono_anna", "ryan", "serena", "sohee", "uncle_fu", "vivian"],
                group: Group.prompt, tier: .essential, choiceSpellings: .caseInsensitive
            ).scoped(SpeechSynthesizeFamily.only(.customVoice, ignoredBy: [.style, .clone])),
            .init(
                flag: "--mode", label: "Mode", kind: .choice, choices: ["style", "clone"],
                defaultValue: "style", group: Group.inputs, tier: .standard, choiceSpellings: .exact
            ).scoped(SpeechSynthesizeFamily.rule(.phonon, values: ["style"])),
            .init(flag: "--profile", label: "Profile", kind: .string, group: Group.inputs, tier: .standard)
                .scoped(SpeechSynthesizeFamily.only(.clone, .breezeClone, .drama3Clone, ignoredBy: [.style, .breeze])),
            .init(flag: "--ref-audio", label: "Reference audio", kind: .file, group: Group.inputs, tier: .standard)
                .scoped(SpeechSynthesizeFamily.only(.clone, .breezeClone, .drama3Clone, ignoredBy: [.style, .breeze])),
            .init(
                flag: "--ref-text", label: "Reference text", kind: .string,
                group: Group.inputs, tier: .standard, dependsOn: "--ref-audio"
            ).scoped(SpeechSynthesizeFamily.only(.clone, .breezeClone, .drama3Clone, ignoredBy: [.style, .breeze])),
            .init(flag: "--language", label: "Language", kind: .string, defaultValue: "auto", group: Group.prompt, tier: .standard)
                .scoped(SpeechSynthesizeFamily.only(.style, .customVoice, .clone, .breeze, .breezeClone, .phonon,
                    ignoredBy: [.drama3, .drama3Clone])),
            .init(
                flag: "--save-profile", label: "Save profile", kind: .string,
                group: Group.inputs, tier: .expert, dependsOn: "--ref-audio"
            ).scoped(SpeechSynthesizeFamily.only(.clone, .breezeClone, .drama3Clone, ignoredBy: [.style, .breeze])),
            .init(
                flag: "--temperature", label: "Temperature", kind: .number,
                group: Group.sampling, tier: .standard, range: .init(min: 0, max: 2, step: 0.05)
            ).scoped(
                SpeechSynthesizeFamily.rule(.drama3, defaultValue: "1"), .rule(.drama3Clone, defaultValue: "1"),
                .rule(.style, defaultValue: "0.6"), .rule(.clone, defaultValue: "0.6"),
                .rule(.customVoice, defaultValue: "0.6"), .rule(.phonon, defaultValue: "0.6"),
                .rule(.breeze, defaultValue: "0.6"), .rule(.breezeClone, defaultValue: "0.6")
            ),
            .init(flag: "--max-new-tokens", label: "Max frames per chunk", kind: .integer,
                  group: Group.sampling, tier: .expert, range: .init(min: 1, max: 4096, step: 1))
                .scoped(SpeechSynthesizeFamily.only(.drama3, .drama3Clone),
                        .rule(.drama3, defaultValue: "1024"), .rule(.drama3Clone, defaultValue: "1024")),
            .init(flag: "--seed", label: "Seed", kind: .integer, group: Group.sampling, tier: .expert,
                  range: .init(min: 0, max: 2_147_483_647, step: 1))
                .scoped(SpeechSynthesizeFamily.only(.breeze, .breezeClone, .phonon, .drama3, .drama3Clone)),
            .init(flag: "--cfg-scale", label: "CFG scale", kind: .number,
                  group: Group.sampling, tier: .expert, range: .init(min: 0, max: 20, step: 0.1))
                .scoped(SpeechSynthesizeFamily.only(.breeze, .breezeClone)),
            .init(flag: "--stream", label: "Stream", kind: .boolean, group: Group.output, tier: .expert),
            .init(
                flag: "--stream-chunk-tokens", label: "Chunk tokens", kind: .integer,
                group: Group.output, tier: .expert, range: .init(min: 1, max: 500, step: 1), dependsOn: "--stream"
            ).scoped(
                SpeechSynthesizeFamily.except(.phonon), .rule(.drama3, defaultValue: "7"), .rule(.drama3Clone, defaultValue: "7"),
                .rule(.style, defaultValue: "25"), .rule(.clone, defaultValue: "25"), .rule(.customVoice, defaultValue: "25"),
                .rule(.breeze, defaultValue: "25"), .rule(.breezeClone, defaultValue: "25")
            ),
            .init(flag: "--quiet", aliases: ["-q"], label: "Quiet", kind: .boolean, group: Group.run, tier: .expert),
            progressJSONOption,
            receiptOption
        ],
        output: .init(kind: .file, fileExtension: "wav", flag: "--output"),
        routing: speechSynthesizeRouting
    )

    public static let speechTranscribe = MereRunCommandCapability(
        id: "speech.transcribe",
        command: ["speech", "transcribe"],
        title: "Transcribe speech",
        summary: "Transcribe files or raw streaming audio with optional JSONL events.",
        arguments: [
            .init(name: "audio", label: "Audio", kind: .file, required: true)
        ],
        options: [
            .init(flag: "--run-dir", label: "Run directory", kind: .directory, group: Group.output, tier: .expert),
            .init(flag: "--timestamps", label: "Include timestamps", kind: .boolean)
                .scoped(SpeechTranscribeFamily.only(.parakeet, .whistle, .cohereTranscribe, ignoredBy: [.qwen3ASR, .nemotronTranscribe, .sovTranscribe])),
            .init(flag: "--output", aliases: ["-o"], label: "Output", kind: .file, group: Group.output, tier: .standard),
            .init(flag: "--model", aliases: ["-m"], label: "Model", kind: .string, group: Group.modelAndAdapters, tier: .standard),
            .init(
                flag: "--backend", label: "Backend", kind: .choice, choices: ["auto", "parakeet", "qwen", "whistle", "nemotron", "sov", "cohere"],
                defaultValue: "auto", group: Group.modelAndAdapters, tier: .essential, choiceSpellings: .exact
            ).scoped(SpeechTranscribeFamily.rule(.qwen3ASR, values: ["auto", "qwen"], severity: .warning)),
            .init(
                flag: "--provider", label: "Encoder provider", kind: .choice, choices: ["mlx", "coreml"],
                defaultValue: "mlx", group: Group.modelAndAdapters, tier: .standard, choiceSpellings: .exact
            ).scoped(
                // Qwen3-ASR always runs MLX: the default passes with no effect, Core ML is refused.
                SpeechTranscribeFamily.only(.parakeet, .sovTranscribe, ignoredBy: [.qwen3ASR, .whistle, .nemotronTranscribe, .cohereTranscribe]),
                .rule(.qwen3ASR, values: ["mlx"]), .rule(.whistle, values: ["mlx"]), .rule(.nemotronTranscribe, values: ["mlx"]),
                .rule(.cohereTranscribe, values: ["mlx"])
            ),
            .init(
                flag: "--coreml-encoder", label: "Core ML artifact", kind: .directory,
                group: Group.modelAndAdapters, tier: .expert, dependsOn: "--provider"
            ).scoped(SpeechTranscribeFamily.only(.parakeet, .sovTranscribe)),
            .init(
                flag: "--task", label: "Task", kind: .choice, choices: ["transcribe", "translate"],
                defaultValue: "transcribe", group: Group.prompt, tier: .essential, choiceSpellings: .exact
            ).scoped(SpeechTranscribeFamily.rule(.cohereTranscribe, values: ["transcribe"])),
            // Translation always targets English, whatever language the audio is in.
            .init(
                flag: "--language", label: "Language", kind: .string, group: Group.prompt, tier: .standard,
                overriddenBy: [.init(flag: "--task", values: ["translate"])]
            ),
            .init(
                flag: "--max-tokens", label: "Max tokens", kind: .integer,
                defaultValue: "448", group: Group.sampling, tier: .standard, range: .init(min: 1, max: 8_192, step: 1)
            ).scoped(SpeechTranscribeFamily.only(.qwen3ASR, .whistle, .nemotronTranscribe, .sovTranscribe, .cohereTranscribe, ignoredBy: [.parakeet])),
            .init(flag: "--instruction", label: "Transcription instruction", kind: .string, group: Group.prompt, tier: .standard)
                .scoped(SpeechTranscribeFamily.only(.sovTranscribe)),
            .init(flag: "--draft-model", label: "DFlash model", kind: .string, group: Group.modelAndAdapters, tier: .expert)
                .scoped(SpeechTranscribeFamily.only(.sovTranscribe)),
            .init(flag: "--sov-packed-weights", label: "Q8 packed weights", kind: .string, group: Group.modelAndAdapters, tier: .expert)
                .scoped(SpeechTranscribeFamily.only(.sovTranscribe)),
            .init(flag: "--cohere-mode", label: "Cohere transcript mode", kind: .choice, choices: ["verbatim", "clean"],
                  group: Group.prompt, tier: .standard, choiceSpellings: .exact)
                .scoped(SpeechTranscribeFamily.only(.cohereTranscribe)),
            .init(flag: "--whistle-weights", label: "Whistle weights", kind: .choice, choices: ["cactus", "fp32"],
                  defaultValue: "cactus", group: Group.modelAndAdapters, tier: .expert, choiceSpellings: .exact)
                .scoped(SpeechTranscribeFamily.only(.whistle)),
            .init(flag: "--beam-size", label: "Beam size", kind: .integer, defaultValue: "5",
                  group: Group.sampling, tier: .standard, range: .init(min: 1, max: 8, step: 1))
                .scoped(SpeechTranscribeFamily.only(.whistle)),
            .init(flag: "--decoder-depth", label: "Decoder depth", kind: .integer, defaultValue: "8",
                  group: Group.sampling, tier: .expert, range: .init(min: 2, max: 8, step: 1))
                .scoped(SpeechTranscribeFamily.only(.whistle)),
            .init(flag: "--keyword", label: "Keyword bias", kind: .string, repeatable: true, group: Group.prompt, tier: .expert)
                .scoped(SpeechTranscribeFamily.only(.whistle)),
            .init(flag: "--stream", label: "Stream", kind: .boolean, group: Group.run, tier: .expert)
                .scoped(SpeechTranscribeFamily.only(.parakeet, .qwen3ASR, .whistle, .nemotronTranscribe)),
            .init(
                flag: "--stream-chunk-ms", label: "Feed interval", kind: .integer,
                defaultValue: "200", group: Group.run, tier: .expert, range: .init(min: 10, max: 5_000, step: 10), dependsOn: "--stream"
            ).scoped(SpeechTranscribeFamily.only(.parakeet, .qwen3ASR, .whistle, .nemotronTranscribe)),
            .init(
                flag: "--stream-decode-ms", label: "Decode interval", kind: .integer,
                defaultValue: "2000", group: Group.run, tier: .expert, range: .init(min: 100, max: 10_000, step: 100), dependsOn: "--stream"
            ).scoped(SpeechTranscribeFamily.only(.parakeet, .qwen3ASR, .whistle, .nemotronTranscribe)),
            .init(flag: "--input-format", label: "Input format", kind: .string, group: Group.inputs, tier: .expert, dependsOn: "--stream")
                .scoped(SpeechTranscribeFamily.only(.parakeet, .qwen3ASR, .whistle, .nemotronTranscribe)),
            // Raw stdin protocol v1 accepts exactly 16 kHz, so the range pins
            // the single value a shell may send rather than a span.
            .init(
                flag: "--sample-rate", label: "Sample rate", kind: .integer,
                group: Group.inputs, tier: .expert, range: .init(min: 16_000, max: 16_000, step: 1),
                dependsOn: "--stream"
            ).scoped(SpeechTranscribeFamily.only(.parakeet, .qwen3ASR, .whistle, .nemotronTranscribe)),
            .init(flag: "--jsonl", label: "JSON Lines", kind: .boolean, group: Group.output, tier: .expert, dependsOn: "--stream")
                .scoped(SpeechTranscribeFamily.only(.parakeet, .qwen3ASR, .whistle, .nemotronTranscribe)),
            .init(flag: "--no-timestamps", label: "No timestamps", kind: .boolean, group: Group.output, tier: .standard)
                .scoped(SpeechTranscribeFamily.only(.parakeet, .whistle, .cohereTranscribe, ignoredBy: [.qwen3ASR, .nemotronTranscribe, .sovTranscribe])),
            .init(flag: "--quiet", aliases: ["-q"], label: "Quiet", kind: .boolean, group: Group.run, tier: .expert),
            receiptOption
        ],
        output: .init(kind: .text, fileExtension: "txt", flag: "--output", optional: true),
        routing: speechTranscribeRouting
    )

    public static let speechDiarize = MereRunCommandCapability(
        id: "speech.diarize",
        command: ["speech", "diarize"],
        title: "Diarize speech",
        summary: "Identify speaker activity in a local audio file as JSON or RTTM.",
        arguments: [
            .init(name: "audio", label: "Audio", kind: .file, required: true)
        ],
        options: [
            .init(flag: "--model", aliases: ["-m"], label: "Model", kind: .string, group: Group.modelAndAdapters, tier: .essential),
            .init(
                flag: "--format", aliases: ["-f"], label: "Format", kind: .choice, choices: ["json", "rttm"],
                defaultValue: "json", tier: .essential
            ),
            .init(flag: "--output", aliases: ["-o"], label: "Output", kind: .file, group: Group.output, tier: .standard),
            .init(
                flag: "--threshold", label: "Activity threshold", kind: .number,
                defaultValue: "0.5", tier: .standard, range: .init(min: 0, max: 1, step: 0.01)
            ),
            .init(
                flag: "--min-duration", label: "Minimum segment", kind: .number,
                defaultValue: "0.25", tier: .standard, range: .init(min: 0, max: 5, step: 0.05)
            ),
            .init(
                flag: "--merge-gap", label: "Merge gap", kind: .number,
                defaultValue: "0.25", tier: .standard, range: .init(min: 0, max: 5, step: 0.05)
            ),
            .init(
                flag: "--latency",
                label: "Input buffer",
                kind: .choice,
                choices: ["offline", "1.04", "0.64", "0.32"],
                defaultValue: "offline",
                tier: .essential
            ).scoped(
                // Sortformer runs offline: the default passes with no effect, a buffer is refused.
                SpeechDiarizeFamily.only(.nemotron3, ignoredBy: [.sortformer]), .rule(.sortformer, values: ["offline"])
            ),
            .init(flag: "--quiet", aliases: ["-q"], label: "Quiet", kind: .boolean, group: Group.run, tier: .expert)
        ],
        output: .init(kind: .text, flag: "--output", optional: true),
        routing: speechDiarizeRouting
    )

    public static let speechDiarizeLive = MereRunCommandCapability(
        id: "speech.diarize-live",
        command: ["speech", "diarize-live"],
        title: "Live speaker diarization",
        summary: "Stream Nemotron 3 speaker activity from a microphone or 16 kHz PCM stdin.",
        options: [
            .init(flag: "--model", aliases: ["-m"], label: "Model", kind: .string, group: Group.modelAndAdapters, tier: .essential),
            .init(flag: "--device", label: "Input device", kind: .string, group: Group.inputs, tier: .standard),
            .init(flag: "--list-devices", label: "List devices", kind: .boolean, group: Group.run, tier: .expert),
            .init(flag: "--stdin", label: "PCM stdin", kind: .boolean, group: Group.run, tier: .expert),
            .init(
                flag: "--latency", label: "Input buffer", kind: .choice,
                choices: ["1.04", "0.64", "0.32"], defaultValue: "1.04", tier: .essential
            ),
            .init(
                flag: "--threshold", label: "Activity threshold", kind: .number,
                defaultValue: "0.5", tier: .essential, range: .init(min: 0, max: 1, step: 0.01)
            ),
            .init(flag: "--quiet", aliases: ["-q"], label: "Quiet", kind: .boolean, group: Group.run, tier: .expert)
        ],
        output: .init(kind: .text),
        routing: speechDiarizeLiveRouting
    )

    public static let speechProfileList = MereRunCommandCapability(
        id: "speech.profile.list",
        command: ["speech", "profile", "list"],
        title: "Voice profiles",
        summary: "List saved voice-cloning profiles.",
        options: [],
        output: .init(kind: .text)
    )

    public static let speechProfileCreate = MereRunCommandCapability(
        id: "speech.profile.create",
        command: ["speech", "profile", "create"],
        title: "Create voice profile",
        summary: "Create a reusable voice-cloning profile.",
        options: [
            .init(flag: "--name", label: "Name", kind: .string, required: true, group: Group.prompt, tier: .essential),
            .init(flag: "--audio", label: "Reference audio", kind: .file, required: true, group: Group.inputs, tier: .essential),
            .init(flag: "--text", label: "Transcript", kind: .string, group: Group.prompt, tier: .standard),
            .init(flag: "--language", label: "Language", kind: .string, defaultValue: "auto", tier: .standard),
            .init(flag: "--quiet", aliases: ["-q"], label: "Quiet", kind: .boolean, group: Group.run, tier: .expert)
        ],
        output: .init(kind: .text)
    )

    public static let speechProfileDelete = MereRunCommandCapability(
        id: "speech.profile.delete",
        command: ["speech", "profile", "delete"],
        title: "Delete voice profile",
        summary: "Delete one saved voice profile.",
        options: [
            .init(flag: "--id", label: "Profile id", kind: .string, required: true)
        ],
        output: .init(kind: .text)
    )

    enum RealtimeFamily: String, MereRunFamilyID {
        case atd, thinker
    }

    public static let speechRealtime = MereRunCommandCapability(
        id: "speech.realtime",
        command: ["speech", "realtime"],
        title: "Fish Realtime1-Mini",
        summary: "Detect speech turns or answer spoken questions with Fish Realtime1-Mini.",
        options: [
            .init(flag: "--model", aliases: ["-m"], label: "Model", kind: .string,
                  defaultValue: "speech-fish-realtime1-mini-atd", group: Group.modelAndAdapters, tier: .essential),
            .init(flag: "--input", label: "Recording", kind: .file, group: Group.inputs, tier: .essential),
            .init(flag: "--live", label: "Microphone", kind: .boolean, group: Group.inputs, tier: .essential),
            .init(flag: "--resident", label: "JSON requests on stdin", kind: .boolean, group: Group.run, tier: .expert),
            .init(flag: "--paced", label: "Real-time replay", kind: .boolean, group: Group.run, tier: .expert)
                .scoped(RealtimeFamily.only(.thinker)),
            .init(flag: "--expert-cache", label: "Packed expert cache", kind: .directory,
                  group: Group.modelAndAdapters, tier: .expert)
                .scoped(RealtimeFamily.only(.thinker)),
            .init(flag: "--playing", label: "Assistant playing", kind: .boolean, group: Group.inputs, tier: .standard)
                .scoped(RealtimeFamily.only(.atd)),
            .init(flag: "--atd-model", label: "Turn detector", kind: .string, group: Group.modelAndAdapters, tier: .standard)
                .scoped(RealtimeFamily.only(.thinker)),
            .init(flag: "--system", label: "System prompt", kind: .string, group: Group.prompt, tier: .standard)
                .scoped(RealtimeFamily.only(.thinker)),
            .init(flag: "--max-tokens", label: "Maximum tokens", kind: .integer, group: Group.sampling, tier: .standard)
                .scoped(RealtimeFamily.only(.thinker)),
            .init(flag: "--temperature", label: "Temperature", kind: .number, group: Group.sampling, tier: .standard)
                .scoped(RealtimeFamily.only(.thinker)),
        ],
        output: .init(kind: .text),
        routing: .init(
            modelFlags: ["--model"], defaultModels: [.always("speech-fish-realtime1-mini-atd")],
            families: [
                .init(id: "atd", title: "Automatic turn detection", models: ["speech-fish-realtime1-mini-atd"]),
                .init(id: "thinker", title: "Spoken questions", models: ["speech-fish-realtime1-mini-thinker"])
            ]
        )
    )

    public static let speechConverse = MereRunCommandCapability(
        id: "speech.converse",
        command: ["speech", "converse"],
        title: "Full-duplex conversation",
        summary: "Run a full-duplex spoken conversation with Haru-4B.",
        options: [
            .init(flag: "--model", aliases: ["-m"], label: "Model", kind: .string, defaultValue: "speech-haru-4b",
                  group: Group.modelAndAdapters, tier: .standard),
            .init(flag: "--input", label: "User audio", kind: .file, group: Group.inputs, tier: .essential),
            .init(flag: "--live", label: "Microphone and playback", kind: .boolean, group: Group.inputs, tier: .essential),
            .init(flag: "--output", aliases: ["-o"], label: "Output WAV", kind: .file, group: Group.output, tier: .essential),
            .init(flag: "--system-prompt-file", label: "Character card", kind: .file, group: Group.prompt, tier: .standard),
            .init(flag: "--reference-audio", label: "Voice reference", kind: .file, group: Group.inputs, tier: .standard),
            .init(flag: "--speak-first", label: "Haru speaks first", kind: .boolean, tier: .standard),
            .init(flag: "--seed", label: "Sampling seed", kind: .integer, group: Group.sampling, tier: .expert),
            .init(flag: "--temperature", label: "Text temperature", kind: .number, defaultValue: "0.7",
                  group: Group.sampling, tier: .expert),
            .init(flag: "--max-frames", label: "Maximum output frames", kind: .integer, defaultValue: "27000", tier: .expert),
        ],
        output: .init(kind: .text, fileExtension: "wav", flag: "--output", optional: true),
        routing: .init(
            modelFlags: ["--model"],
            defaultModels: [.always("speech-haru-4b")],
            families: [.init(id: "haru", title: "Haru-4B", models: ["speech-haru-4b"])]
        )
    )

    public static let speechDecide = MereRunCommandCapability(
        id: "speech.decide",
        command: ["speech", "decide"],
        title: "Audio decision (Dialog-DCN)",
        summary: "Evaluate real-time audio multiple-choice decisions with Dialog-DCN-1 on the Apple Neural Engine.",
        arguments: [
            .init(name: "audio", label: "Audio file", kind: .file, required: false)
        ],
        options: [
            .init(flag: "--model", aliases: ["-m"], label: "Model", kind: .string,
                  defaultValue: "speech-dialog-dcn-1-7b-coreml", group: Group.modelAndAdapters, tier: .essential),
            .init(flag: "--variant", label: "Core ML variant", kind: .choice, choices: ["faithful", "imperceptible"],
                  group: Group.modelAndAdapters, tier: .standard, choiceSpellings: .exact),
            .init(flag: "--input", aliases: ["-i"], label: "JSON request file", kind: .file,
                  group: Group.inputs, tier: .standard),
            .init(flag: "--system", label: "System prompt", kind: .string, group: Group.prompt, tier: .standard),
            .init(flag: "--question", label: "Question", kind: .string, group: Group.prompt, tier: .essential),
            .init(flag: "--option", label: "Option", kind: .string, repeatable: true, group: Group.prompt, tier: .essential),
            .init(flag: "--voice-turn", label: "Voice Router turn preset", kind: .boolean, group: Group.inputs, tier: .standard),
            .init(flag: "--resident", label: "Resident NDJSON mode", kind: .boolean, group: Group.run, tier: .expert),
            .init(flag: "--preflight", label: "Preflight budget only", kind: .boolean, group: Group.run, tier: .expert),
            .init(flag: "--output", aliases: ["-o"], label: "Output JSON file", kind: .file, group: Group.output, tier: .standard),
            .init(flag: "--pretty", label: "Pretty-print JSON", kind: .boolean, group: Group.output, tier: .standard),
        ],
        output: .init(kind: .text, fileExtension: "json", flag: "--output", optional: true),
        routing: .init(
            modelFlags: ["--model"],
            defaultModels: [.always("speech-dialog-dcn-1-7b-coreml")],
            families: [
                .init(id: "dialog-dcn", title: "Dialog-DCN-1 1.7B Core ML",
                      models: ["speech-dialog-dcn-1-7b-coreml", "speech-dialog-dcn-1-7b-coreml-small"])
            ]
        )
    )

    public static let speechRoute = MereRunCommandCapability(
        id: "speech.route",
        command: ["speech", "route"],
        title: "Route a recorded conversation",
        summary: "Route a recorded conversation between compact speech models and SOV Mixed.",
        arguments: [
            .init(name: "conversation", label: "Conversation JSON manifest", kind: .file, required: true)
        ],
        options: [
            .init(flag: "--compact-endpoint", label: "Compact endpoint", kind: .string,
                  defaultValue: "http://127.0.0.1:18970", group: Group.inputs, tier: .standard),
            .init(flag: "--fallback-endpoint", label: "Fallback endpoint", kind: .string,
                  defaultValue: "http://127.0.0.1:18971", group: Group.inputs, tier: .standard),
            .init(flag: "--compact-model", label: "Compact chat model", kind: .string,
                  group: Group.modelAndAdapters, tier: .expert),
            .init(flag: "--max-tokens", label: "Maximum reply tokens", kind: .integer,
                  defaultValue: "512", group: Group.sampling, tier: .standard),
            .init(flag: "--timeout", label: "Request timeout in seconds", kind: .integer,
                  defaultValue: "180", group: Group.inputs, tier: .standard),
            .init(flag: "--release-transcription", label: "Release Parakeet after transcription", kind: .boolean,
                  group: Group.inputs, tier: .expert),
            .init(flag: "--verify-bystanders", label: "Verify bystander speech experimentally", kind: .boolean,
                  group: Group.inputs, tier: .expert),
            .init(flag: "--attach-audio", label: "Attach user audio for acoustic projector", kind: .boolean,
                  group: Group.inputs, tier: .expert),
            .init(flag: "--decision-model", label: "Dialog-DCN ANE decision model", kind: .string,
                  group: Group.modelAndAdapters, tier: .expert),
        ],
        output: .init(kind: .text)
    )

    public static let speechListen = MereRunCommandCapability(
        id: "speech.listen",
        command: ["speech", "listen"],
        title: "Live transcription",
        summary: "Transcribe a macOS microphone with live Qwen, Parakeet, Whistle, or Nemotron ASR.",
        options: [
            .init(flag: "--device", label: "Input device", kind: .string, group: Group.inputs, tier: .standard),
            .init(flag: "--list-devices", label: "List devices", kind: .boolean, group: Group.run, tier: .expert),
            .init(flag: "--language", label: "Language", kind: .string, tier: .essential),
            .init(flag: "--model", aliases: ["-m"], label: "Model", kind: .string, group: Group.modelAndAdapters, tier: .essential),
            .init(flag: "--whistle-weights", label: "Whistle weights", kind: .choice, choices: ["cactus", "fp32"],
                  defaultValue: "cactus", group: Group.modelAndAdapters, tier: .expert, choiceSpellings: .exact)
                .scoped(SpeechListenFamily.only(.whistle)),
            .init(flag: "--beam-size", label: "Beam size", kind: .integer, defaultValue: "5",
                  group: Group.sampling, tier: .standard, range: .init(min: 1, max: 8, step: 1))
                .scoped(SpeechListenFamily.only(.whistle)),
            .init(flag: "--decoder-depth", label: "Decoder depth", kind: .integer, defaultValue: "8",
                  group: Group.sampling, tier: .expert, range: .init(min: 2, max: 8, step: 1))
                .scoped(SpeechListenFamily.only(.whistle)),
            .init(flag: "--keyword", label: "Keyword bias", kind: .string, repeatable: true, group: Group.prompt, tier: .expert)
                .scoped(SpeechListenFamily.only(.whistle)),
            .init(
                flag: "--decode-ms", label: "Decode window (ms)", kind: .integer,
                defaultValue: "2000", tier: .standard, range: .init(min: 1, max: 10_000, step: 100)
            ),
            .init(
                flag: "--silence-ms", label: "Silence to commit (ms)", kind: .integer,
                defaultValue: "900", tier: .standard, range: .init(min: 1, max: 5_000, step: 100)
            ),
            .init(flag: "--quiet", aliases: ["-q"], label: "Quiet", kind: .boolean, group: Group.run, tier: .expert),
            .init(flag: "--jsonl", label: "JSONL", kind: .boolean, group: Group.run, tier: .expert)
        ],
        output: .init(kind: .text),
        routing: speechListenRouting
    )
}
