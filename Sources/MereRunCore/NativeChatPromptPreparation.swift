import Foundation

extension Q35Generator {
    public func preparePrompt(_ request: ChatRequest, modelPath: String?) async throws -> ChatPreparedPrompt {
        guard request.messages.allSatisfy({ $0.imageUrl == nil && $0.audioUrl == nil && $0.videoUrl == nil }) else {
            throw ChatRequestIssue("count_tokens", "Qwen media expansion is not qualified for Messages counting")
        }
        try await prepare(modelPath: modelPath)
        guard let tokenizerAndTemplate, let loadedConfig else { throw Q35Error.modelNotLoaded }
        let context = min(request.maxContextTokens ?? loadedConfig.textConfig.maxPositionEmbeddings,
                          loadedConfig.textConfig.maxPositionEmbeddings, tokenizerAndTemplate.tokenizer.maxLength)
        let tokens = try tokenizerAndTemplate.encodeForGeneration(messages: NativeChatToolPolicy.requestMessages(request), tools: NativeChatToolPolicy.templateTools(request),
            includeThinking: request.showThinking && !request.requiresJSON,
            reasoningEffort: Q35Resources.nativeReasoningEffort(for: request.reasoningEffort, modelId: modelId),
            maxLength: context, truncate: false)
        return try ChatPreparedPrompt(tokens: tokens, contextLimit: context)
    }
}

extension Gemma4Generator {
    public func preparePrompt(_ request: ChatRequest, modelPath: String?) async throws -> ChatPreparedPrompt {
        if SOVOmniResources.handles(modelSpec: modelId) {
            try await prepare(modelPath: modelPath)
            guard let tokenizerAndTemplate, let sovOmniConfig else { throw Gemma4Error.modelNotLoaded }
            let context = min(request.maxContextTokens ?? tokenizerAndTemplate.maxLength, tokenizerAndTemplate.maxLength)
            let prompt = try SOVOmniPrompt(messages: NativeChatToolPolicy.requestMessages(request), request: request,
                                          tokenizer: tokenizerAndTemplate, config: sovOmniConfig, context: context)
            return try ChatPreparedPrompt(tokens: prompt.tokens, contextLimit: context)
        }
        let isMedGemma2 = Gemma4Resources.isMedGemma2(modelId)
        guard request.messages.allSatisfy({
            $0.imageUrl == nil && $0.videoUrl == nil && (!isMedGemma2 || $0.audioUrl == nil)
        }) else {
            throw ChatRequestIssue("count_tokens", "Gemma media expansion is not qualified for Messages counting")
        }
        try await prepare(modelPath: modelPath)
        guard let tokenizerAndTemplate, let loadedConfig else { throw Gemma4Error.modelNotLoaded }
        let context = min(request.maxContextTokens ?? loadedConfig.textConfig.maxPositionEmbeddings,
                          loadedConfig.textConfig.maxPositionEmbeddings, tokenizerAndTemplate.maxLength)
        if request.messages.contains(where: { $0.audioUrl != nil }) {
            guard model is Gemma4TextCausalLM, let frontend = loadedConfig.unifiedAudioConfig else {
                throw ChatRequestIssue("audio", "This Gemma4 checkpoint does not support direct audio inputs.")
            }
            let prompt = try Gemma4UnifiedAudioPrompt(
                messages: NativeChatToolPolicy.requestMessages(request), request: request, tokenizer: tokenizerAndTemplate,
                config: loadedConfig, frontend: frontend, context: context
            )
            return try ChatPreparedPrompt(tokens: prompt.tokens, contextLimit: context)
        }
        let tokens = try tokenizerAndTemplate.encodeForGeneration(messages: NativeChatToolPolicy.requestMessages(request), tools: NativeChatToolPolicy.templateTools(request),
            includeThinking: request.showThinking && !request.requiresJSON, maxLength: context, truncate: false)
        return try ChatPreparedPrompt(tokens: tokens, contextLimit: context)
    }
}
