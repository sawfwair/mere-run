import Foundation
import MereRunCore

extension APIServerContract {
    /// The chat request a text completion runs as: the prompt as the single user message that
    /// raw-completion checkpoints continue, plus the branching options.
    static func chatRequest(fromCompletion request: OpenAICompletionRequest) throws -> OpenAIChatRequest {
        if request.prompt.isEmpty {
            throw APIRequestValidationError.invalidField("prompt", "must not be empty")
        }
        if request.echo == true {
            throw APIRequestValidationError.invalidField("echo", "echoing the prompt is not supported")
        }
        if request.suffix != nil {
            throw APIRequestValidationError.invalidField("suffix", "insertion with a suffix is not supported")
        }
        if let bestOf = request.best_of, bestOf != (request.n ?? 1) {
            throw APIRequestValidationError.invalidField("best_of", "must equal n when set")
        }
        if let logprobs = request.logprobs, !(0...20).contains(logprobs) {
            throw APIRequestValidationError.invalidField("logprobs", "must be between 0 and 20")
        }
        var chat = OpenAIChatRequest(
            model: request.model,
            messages: [OpenAIChatMessage(role: "user", content: request.prompt)],
            temperature: request.temperature,
            top_p: request.top_p,
            top_k: request.top_k,
            min_p: request.min_p,
            max_tokens: request.max_tokens,
            stream: request.stream,
            stop: request.stop,
            seed: request.seed,
            presence_penalty: request.presence_penalty,
            frequency_penalty: request.frequency_penalty,
            repetition_penalty: request.repetition_penalty,
            logprobs: request.logprobs == nil ? nil : true,
            top_logprobs: request.logprobs.flatMap { $0 > 0 ? $0 : nil },
            stream_options: request.stream_options,
            user: request.user
        )
        chat.rawCompletion = RawCompletionOptions(
            choices: request.n ?? 1,
            stopMode: request.mere_stop_mode ?? .exact,
            forkEntropy: request.mere_fork_entropy ?? RawCompletionOptions.defaultForkEntropy,
            loopPasses: request.mere_loop_passes,
            passTopLogprobs: request.mere_pass_logprobs ?? 0,
            streamTokens: request.stream == true
        )
        return chat
    }

    /// The response body for finished continuations, choices in index order.
    static func completionResponse(_ result: ChatResponse, modelID: String, logprobs: Bool) -> OpenAICompletionResponse {
        let choices = (result.rawCompletionChoices ?? []).map { choice in
            OpenAICompletionChoice(
                index: choice.index, text: choice.text,
                logprobs: logprobs || choice.tokens.contains { $0.passes != nil } ? OpenAICompletionLogprobs(choice.tokens) : nil,
                finish_reason: completionFinishReason(choice.finishReason))
        }
        let prompt = result.promptTokens ?? 0
        return OpenAICompletionResponse(
            id: "cmpl-\(UUID().uuidString.prefix(8))", created: Int(Date().timeIntervalSince1970), model: modelID,
            choices: choices,
            usage: OpenAIUsage(prompt_tokens: prompt, completion_tokens: result.tokensGenerated,
                               total_tokens: prompt + result.tokensGenerated))
    }

    static func completionFinishReason(_ reason: ChatFinishReason) -> String {
        reason == .length ? "length" : "stop"
    }
}
