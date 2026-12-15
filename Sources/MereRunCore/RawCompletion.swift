import Foundation

/// How each continuation of a raw completion decides to stop.
public enum RawCompletionStopMode: String, Codable, Sendable, Hashable, CaseIterable {
    /// Run to the token budget.
    case exact
    /// Past half the budget, stop at the end of a sentence or paragraph; past the budget,
    /// keep going for a short grace window to reach one.
    case natural
    /// Stop early where the model is uncertain about the next token, so a writer can choose.
    case fork
}

/// Options for sibling continuations of one raw prompt. Only base checkpoints without a chat
/// template accept them.
public struct RawCompletionOptions: Sendable, Hashable {
    public static let maximumChoices = 8
    public static let maximumPassTopLogprobs = 20
    /// Default policy entropy, in nats, above which the fork stop mode ends a continuation.
    public static let defaultForkEntropy = 2.5

    /// Continuations to generate from the same prompt, decoded together as a batch.
    public var choices: Int
    public var stopMode: RawCompletionStopMode
    /// Entropy threshold for the fork stop mode, in nats.
    public var forkEntropy: Double
    /// Loop passes for generated tokens; nil runs every trained pass. The prompt always uses them all.
    public var loopPasses: Int?
    /// Top alternatives to report from each loop pass; zero reports none.
    public var passTopLogprobs: Int
    /// Report every token through `ChatProgress.rawCompletionToken` as it is decoded.
    public var streamTokens: Bool

    public init(
        choices: Int = 1,
        stopMode: RawCompletionStopMode = .exact,
        forkEntropy: Double = Self.defaultForkEntropy,
        loopPasses: Int? = nil,
        passTopLogprobs: Int = 0,
        streamTokens: Bool = false
    ) {
        self.choices = choices
        self.stopMode = stopMode
        self.forkEntropy = forkEntropy
        self.loopPasses = loopPasses
        self.passTopLogprobs = passTopLogprobs
        self.streamTokens = streamTokens
    }

    /// The first problem with these options, as a field and a message.
    public func validationIssue() -> ChatRequestIssue? {
        if !(1...Self.maximumChoices).contains(choices) {
            return ChatRequestIssue("n", "must be between 1 and \(Self.maximumChoices)")
        }
        if !forkEntropy.isFinite || forkEntropy <= 0 {
            return ChatRequestIssue("fork_entropy", "must be a positive number of nats")
        }
        if let loopPasses, !(1...3).contains(loopPasses) {
            return ChatRequestIssue("loop_passes", "must be 1, 2 or 3")
        }
        if !(0...Self.maximumPassTopLogprobs).contains(passTopLogprobs) {
            return ChatRequestIssue("pass_logprobs", "must be between 0 and \(Self.maximumPassTopLogprobs)")
        }
        return nil
    }

    /// Whether decoding needs each token's distribution even when logprobs were not requested.
    public var measuresTokens: Bool { stopMode == .fork }
}

/// The model's view of one token after an earlier loop pass.
public struct RawCompletionPassLogprobs: Codable, Sendable, Hashable {
    /// One-based pass number.
    public var pass: Int
    /// Log probability of the token that was finally chosen, under this pass's distribution.
    public var logprob: Double
    public var entropy: Double
    /// This pass's most likely tokens.
    public var topLogprobs: [ChatTopLogprob]

    public init(pass: Int, logprob: Double, entropy: Double, topLogprobs: [ChatTopLogprob]) {
        self.pass = pass
        self.logprob = logprob
        self.entropy = entropy
        self.topLogprobs = topLogprobs
    }
}

/// One decoded token of one continuation.
public struct RawCompletionToken: Sendable, Hashable {
    public var choice: Int
    public var tokenID: Int
    /// Text this token completes. It can be empty when the token ends inside a multibyte
    /// character; the next token then carries the whole character.
    public var text: String
    public var logprob: ChatTokenLogprob?
    /// Earlier loop passes, first pass first; the final pass is `logprob`.
    public var passes: [RawCompletionPassLogprobs]?

    public init(choice: Int, tokenID: Int, text: String, logprob: ChatTokenLogprob? = nil,
                passes: [RawCompletionPassLogprobs]? = nil) {
        self.choice = choice
        self.tokenID = tokenID
        self.text = text
        self.logprob = logprob
        self.passes = passes
    }
}

/// A finished continuation.
public struct RawCompletionChoice: Sendable, Hashable {
    public var index: Int
    public var text: String
    public var finishReason: ChatFinishReason
    public var matchedStopSequence: String?
    public var tokens: [RawCompletionToken]

    public init(index: Int, text: String, finishReason: ChatFinishReason, matchedStopSequence: String? = nil,
                tokens: [RawCompletionToken]) {
        self.index = index
        self.text = text
        self.finishReason = finishReason
        self.matchedStopSequence = matchedStopSequence
        self.tokens = tokens
    }
}
