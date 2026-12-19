import Foundation

/// Errors raised by the native Dialog-DCN-1 Core ML runtime.
public enum DialogDCNError: LocalizedError, Sendable {
    case unsupportedPlatform(String)
    case missingFile(String)
    case invalidCheckpoint(String)
    case invalidInput(String)
    case promptTooLong(tokens: Int, maximum: Int)
    case inferenceFailed(String)

    public var errorDescription: String? {
        switch self {
        case .unsupportedPlatform(let detail): return detail
        case .missingFile(let path): return "Missing Dialog-DCN file: \(path)"
        case .invalidCheckpoint(let detail): return "Invalid Dialog-DCN checkpoint: \(detail)"
        case .invalidInput(let detail): return detail
        case .promptTooLong(let tokens, let maximum):
            return "Dialog-DCN prompt is \(tokens) tokens, exceeding the maximum supported length of \(maximum)."
        case .inferenceFailed(let detail): return "Dialog-DCN inference failed: \(detail)"
        }
    }
}

/// Core ML weight quantization variant inside `typealias/Dialog-DCN-1-1.7B-CoreML`.
public enum DialogDCNVariant: String, Codable, CaseIterable, Sendable {
    case faithful
    case imperceptible
}

/// Typed `meta.json` inside each Dialog-DCN Core ML variant directory.
public struct DialogDCNMetadata: Codable, Equatable, Sendable {
    public let lengths: [Int]
    public let chunks: Int
    public let audioTokenID: Int
    public let headDim: Int
    public let ropeTheta: Double
    public let source: String?

    private enum CodingKeys: String, CodingKey {
        case lengths
        case chunks
        case audioTokenID = "audio_token_id"
        case headDim = "head_dim"
        case ropeTheta = "rope_theta"
        case source
    }

    public init(
        lengths: [Int],
        chunks: Int,
        audioTokenID: Int,
        headDim: Int,
        ropeTheta: Double,
        source: String? = nil
    ) {
        self.lengths = lengths
        self.chunks = chunks
        self.audioTokenID = audioTokenID
        self.headDim = headDim
        self.ropeTheta = ropeTheta
        self.source = source
    }
}

/// One conversational turn passed to Dialog-DCN. Only `.user` turns may carry audio.
public struct DialogDCNMessage: Sendable {
    public enum Role: String, Codable, Sendable {
        case system
        case user
        case assistant
        case tool
    }

    public let role: Role
    public let text: String
    /// 16 kHz mono Float32 PCM samples (valid only when `role == .user`).
    public let audio: [Float]?

    public init(role: Role, text: String = "", audio: [Float]? = nil) throws {
        if audio != nil && role != .user {
            throw DialogDCNError.invalidInput("Only user messages may carry audio.")
        }
        self.role = role
        self.text = text
        self.audio = audio
    }
}

/// Multiple-choice question evaluated over the latest user audio in a conversation.
public struct DialogDCNQuestion: Codable, Equatable, Sendable {
    public static let maxOptions = 26

    public let id: String?
    public let text: String
    public let options: [String]

    public init(id: String? = nil, text: String, options: [String]) throws {
        let trimmedText = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedText.isEmpty else {
            throw DialogDCNError.invalidInput("Dialog-DCN question text must not be empty.")
        }
        guard (2...Self.maxOptions).contains(options.count) else {
            throw DialogDCNError.invalidInput("Each Dialog-DCN question requires 2 to \(Self.maxOptions) options.")
        }
        let cleanedOptions = options.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        guard cleanedOptions.allSatisfy({ !$0.isEmpty }) else {
            throw DialogDCNError.invalidInput("Dialog-DCN question options must not be empty.")
        }
        self.id = id
        self.text = trimmedText
        self.options = cleanedOptions
    }
}

/// Calibrated option probabilities for one Dialog-DCN question.
public struct DialogDCNAnswer: Codable, Equatable, Sendable {
    public struct OptionScore: Codable, Equatable, Sendable {
        public let option: String
        public let probability: Double

        public init(option: String, probability: Double) {
            self.option = option
            self.probability = probability
        }
    }

    public let id: String?
    public let question: String
    public let topOption: String
    public let topProbability: Double
    public let options: [OptionScore]

    private enum CodingKeys: String, CodingKey {
        case id
        case question
        case topOption = "top_option"
        case topProbability = "top_probability"
        case options
    }

    public init(id: String?, question: String, options: [OptionScore]) {
        self.id = id
        self.question = question
        self.options = options
        let best = options.max(by: { $0.probability < $1.probability })
        self.topOption = best?.option ?? ""
        self.topProbability = best?.probability ?? 0
    }
}

/// Complete machine-readable response from a Dialog-DCN evaluation call.
public struct DialogDCNResponse: Codable, Equatable, Sendable {
    public let model: String
    public let variant: String
    public let promptTokens: Int
    public let bucketLength: Int
    public let latencyMs: Double
    public let answers: [DialogDCNAnswer]

    private enum CodingKeys: String, CodingKey {
        case model
        case variant
        case promptTokens = "prompt_tokens"
        case bucketLength = "bucket_length"
        case latencyMs = "latency_ms"
        case answers
    }

    public init(
        model: String,
        variant: String,
        promptTokens: Int,
        bucketLength: Int,
        latencyMs: Double,
        answers: [DialogDCNAnswer]
    ) {
        self.model = model
        self.variant = variant
        self.promptTokens = promptTokens
        self.bucketLength = bucketLength
        self.latencyMs = latencyMs
        self.answers = answers
    }
}

/// Preflight budget summary computed without loading Core ML model weights.
public struct DialogDCNPreflight: Codable, Equatable, Sendable {
    public let model: String
    public let variant: String
    public let audioClipCount: Int
    public let totalAudioTokens: Int
    public let promptTokens: Int
    public let bucketLength: Int
    public let batchesRequired: Int
    public let availableBuckets: [Int]

    private enum CodingKeys: String, CodingKey {
        case model
        case variant
        case audioClipCount = "audio_clip_count"
        case totalAudioTokens = "total_audio_tokens"
        case promptTokens = "prompt_tokens"
        case bucketLength = "bucket_length"
        case batchesRequired = "batches_required"
        case availableBuckets = "available_buckets"
    }
}

/// High-level live voice-turn analysis returned in a single batched ANE pass.
public struct DialogDCNVoiceTurnAnalysis: Codable, Equatable, Sendable {
    public let endOfTurnStatus: String
    public let endOfTurnProbability: Double
    public let shouldRespond: Bool
    public let stillSpeakingProbability: Double
    public let addressee: String
    public let talkingToSomeoneElseProbability: Double
    public let tone: String
    public let toneProbability: Double
    public let latencyMs: Double

    private enum CodingKeys: String, CodingKey {
        case endOfTurnStatus = "end_of_turn_status"
        case endOfTurnProbability = "end_of_turn_probability"
        case shouldRespond = "should_respond"
        case stillSpeakingProbability = "still_speaking_probability"
        case addressee
        case talkingToSomeoneElseProbability = "talking_to_someone_else_probability"
        case tone
        case toneProbability = "tone_probability"
        case latencyMs = "latency_ms"
    }

    public static func standardQuestions(includeBargeIn: Bool = false) throws -> [DialogDCNQuestion] {
        var questions = [
            try DialogDCNQuestion(
                id: "turn_completion",
                text: "Has the caller finished their turn?",
                options: [
                    "The caller has finished; the agent should respond.",
                    "The caller is still speaking or will continue.",
                    "Nothing for the agent to respond to.",
                ]
            ),
            try DialogDCNQuestion(
                id: "addressee",
                text: "Who is the caller talking to?",
                options: [
                    "The agent.",
                    "Someone else in the room.",
                    "Themselves.",
                ]
            ),
            try DialogDCNQuestion(
                id: "tone",
                text: "How does the caller sound?",
                options: [
                    "Calm or neutral.",
                    "Frustrated, annoyed, or upset.",
                    "Rushed, urgent, or stressed.",
                    "Happy, playful, or joking.",
                    "Unsure, hesitant, or confused.",
                ]
            ),
        ]
        if includeBargeIn {
            questions.append(
                try DialogDCNQuestion(
                    id: "barge_in",
                    text: "Is the caller interrupting the agent or just acknowledging?",
                    options: [
                        "Interrupting to change topic, correct, or ask something.",
                        "Just a brief acknowledgment like uh-huh, okay, or mm-hm.",
                        "Background noise or unrelated sound.",
                    ]
                )
            )
        }
        return questions
    }
}
