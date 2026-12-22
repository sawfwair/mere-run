import Foundation

/// A legacy OpenAI text completion request, for base checkpoints that continue a raw prompt.
/// `mere_` fields add branching controls that the OpenAI API does not define.
public struct OpenAICompletionRequest: Codable, Sendable {
    public var model: String
    public var prompt: String
    public var max_tokens: Int?
    public var temperature: Double?
    public var top_p: Double?
    public var top_k: Int?
    public var min_p: Double?
    public var n: Int?
    public var stop: OpenAIStopSequence?
    public var seed: Int?
    public var presence_penalty: Double?
    public var frequency_penalty: Double?
    public var repetition_penalty: Double?
    /// Top alternatives to report per token, 0 through 20. Zero reports only the chosen token.
    public var logprobs: Int?
    public var stream: Bool?
    public var stream_options: OpenAIStreamOptions?
    public var echo: Bool?
    public var suffix: String?
    public var best_of: Int?
    public var user: String?
    /// `exact`, `natural` or `fork`; see `RawCompletionStopMode`.
    public var mere_stop_mode: RawCompletionStopMode?
    /// Entropy in nats above which `fork` stops a continuation.
    public var mere_fork_entropy: Double?
    /// Loop passes for generated tokens, 1 through 3.
    public var mere_loop_passes: Int?
    /// Alternatives to report from each earlier loop pass, 0 through 20.
    public var mere_pass_logprobs: Int?

    public init(model: String, prompt: String, max_tokens: Int? = nil, temperature: Double? = nil, top_p: Double? = nil,
                top_k: Int? = nil, min_p: Double? = nil, n: Int? = nil, stop: OpenAIStopSequence? = nil, seed: Int? = nil,
                presence_penalty: Double? = nil, frequency_penalty: Double? = nil, repetition_penalty: Double? = nil,
                logprobs: Int? = nil, stream: Bool? = nil, stream_options: OpenAIStreamOptions? = nil,
                mere_stop_mode: RawCompletionStopMode? = nil, mere_fork_entropy: Double? = nil,
                mere_loop_passes: Int? = nil, mere_pass_logprobs: Int? = nil) {
        self.model = model
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.n = n
        self.stop = stop
        self.seed = seed
        self.presence_penalty = presence_penalty
        self.frequency_penalty = frequency_penalty
        self.repetition_penalty = repetition_penalty
        self.logprobs = logprobs
        self.stream = stream
        self.stream_options = stream_options
        self.mere_stop_mode = mere_stop_mode
        self.mere_fork_entropy = mere_fork_entropy
        self.mere_loop_passes = mere_loop_passes
        self.mere_pass_logprobs = mere_pass_logprobs
    }
}

public struct OpenAICompletionResponse: Codable, Sendable {
    public var id: String
    public var object: String
    public var created: Int
    public var model: String
    public var choices: [OpenAICompletionChoice]
    public var usage: OpenAIUsage?

    public init(id: String, object: String = "text_completion", created: Int, model: String,
                choices: [OpenAICompletionChoice], usage: OpenAIUsage? = nil) {
        self.id = id
        self.object = object
        self.created = created
        self.model = model
        self.choices = choices
        self.usage = usage
    }
}

public struct OpenAICompletionChoice: Codable, Sendable {
    public var index: Int
    public var text: String
    public var logprobs: OpenAICompletionLogprobs?
    public var finish_reason: String?

    public init(index: Int, text: String, logprobs: OpenAICompletionLogprobs? = nil, finish_reason: String? = nil) {
        self.index = index
        self.text = text
        self.logprobs = logprobs
        self.finish_reason = finish_reason
    }
}

/// The legacy parallel arrays, plus `mere_tokens` with the text each token completes,
/// its entropy and, when requested, each earlier loop pass's view.
public struct OpenAICompletionLogprobs: Codable, Sendable {
    public var tokens: [String]
    public var token_logprobs: [Double]
    public var top_logprobs: [[String: Double]]
    public var text_offset: [Int]
    public var mere_tokens: [OpenAICompletionTokenDetail]

    /// Logprobs for `tokens`, whose texts start `offset` characters into the choice.
    public init(_ tokens: [RawCompletionToken], offset: Int = 0) {
        var position = offset
        var offsets: [Int] = []
        for token in tokens {
            offsets.append(position)
            position += token.text.count
        }
        self.tokens = tokens.map { $0.logprob?.token ?? $0.text }
        self.token_logprobs = tokens.map { $0.logprob?.rawLogprob ?? 0 }
        self.top_logprobs = tokens.map { token in
            Dictionary((token.logprob?.topLogprobs ?? []).map { ($0.token ?? String($0.tokenID), $0.rawLogprob) },
                       uniquingKeysWith: max)
        }
        self.text_offset = offsets
        self.mere_tokens = tokens.map(OpenAICompletionTokenDetail.init)
    }
}

public struct OpenAICompletionTokenDetail: Codable, Sendable {
    public var token_id: Int
    /// Text this token completes; it can be empty inside a multibyte character.
    public var text: String
    public var logprob: Double?
    public var entropy: Double?
    public var top_logprobs: [OpenAICompletionAlternative]?
    public var passes: [OpenAICompletionPass]?

    public init(_ token: RawCompletionToken) {
        token_id = token.tokenID
        text = token.text
        logprob = token.logprob?.rawLogprob
        entropy = token.logprob?.rawEntropy
        top_logprobs = token.logprob.map { $0.topLogprobs.map(OpenAICompletionAlternative.init) }
        passes = token.passes?.map(OpenAICompletionPass.init)
    }
}

public struct OpenAICompletionAlternative: Codable, Sendable {
    public var token_id: Int
    public var token: String
    public var logprob: Double

    public init(_ alternative: ChatTopLogprob) {
        token_id = alternative.tokenID
        token = alternative.token ?? ""
        logprob = alternative.rawLogprob
    }
}

public struct OpenAICompletionPass: Codable, Sendable {
    public var pass: Int
    public var logprob: Double
    public var entropy: Double
    public var top_logprobs: [OpenAICompletionAlternative]

    public init(_ pass: RawCompletionPassLogprobs) {
        self.pass = pass.pass
        logprob = pass.logprob
        entropy = pass.entropy
        top_logprobs = pass.topLogprobs.map(OpenAICompletionAlternative.init)
    }
}
