#if os(macOS) && arch(arm64)
import Foundation
import MereRunDecode
import MereRunEnvironment
import MereRunQwenModel

extension Q35Generator {
    struct NativeTextSession {
        let root: URL
        let tokenizer: Q35TokenizerAndTemplate
        let decoder: QwenMetalDecoder
        let stops: Set<Int>
    }

    static func acceptsNativeText(_ request: ChatRequest) -> Bool {
        let sampling = Q35Sampling.generationConfig(for: request, promptTokenCount: 0)
        guard sampling.temperature == 0, !sampling.hasActivePenalties, sampling.bannedTokens.isEmpty,
              request.maxTokens > 0, request.maxTokens < QwenMetalDecoder.capacity,
              request.noRepeatNgramSize == nil, !request.logprobCapture.isEnabled,
              request.outputConstraint == nil, !request.requiresJSON, request.tools?.isEmpty != false,
              request.lora == nil, !request.cacheWarmOnly, request.prefixCachePolicy == nil,
              request.contextEdits.isEmpty, request.preparedPrompt == nil else { return false }
        return request.kvCacheMode == nil || request.kvCacheMode == .auto || request.kvCacheMode == .default
    }

    private var allowsNativeSession: Bool {
        modelId == Q35Resources.qwen4ThirtyFiveB4BitModelId
            && MereRunEnvironmentSwitch.isEnabled("MERERUN_QWEN4_NATIVE_METAL", default: false)
            && activeModelUsers == 0 && defaultLoRA == nil && !prefixKVCacheEnabled && !continuousBatchingEnabled
    }

    /// The server prepares a model before receiving a request. Use the selected
    /// backend here too, so a warm start does not allocate both runtime graphs.
    func prepareNativeText(
        root: URL, progress: (@Sendable (ChatProgress) -> Void)?
    ) throws -> Bool {
        guard allowsNativeSession else { return false }
        let url = Q35Resources.normalizedRootURL(root)
        if nativeTextSession?.root == url { return true }
        let config = try JSONDecoder().decode(Q35Config.self, from: Data(contentsOf: url.appendingPathComponent("config.json")))
        guard QwenMetalDecoder.supports(config) else { return false }
        let tokenizer = try Q35TokenizerAndTemplate.loadQwen4(from: url, maxLengthOverride: config.textConfig.maxPositionEmbeddings)
        return try openNativeText(url, config, tokenizer, progress) != nil
    }

    private func openNativeText(
        _ url: URL, _ config: Q35Config, _ tokenizer: Q35TokenizerAndTemplate,
        _ progress: (@Sendable (ChatProgress) -> Void)?
    ) throws -> NativeTextSession? {
        let resources = Q35Resources(rootURL: url)
        guard try Self.usesQwen4MLXLMLayout(config: config, resources: resources) else { return nil }
        let settings = url.appendingPathComponent("generation_config.json")
        var stops = Set(config.eosTokenIds)
        if let eos = tokenizer.eosTokenId { stops.insert(eos) }
        if FileManager.default.fileExists(atPath: settings.path) {
            stops.formUnion(try JSONDecoder().decode(Q35GenerationConfig.self, from: Data(contentsOf: settings)).eosTokenIds)
        }
        unload()
        let path = ProcessInfo.processInfo.environment["MERERUN_QWEN4_NATIVE_DFLASH2_PATH"]
        let draftRoot = path.flatMap { dflash2Enabled && !$0.isEmpty ? URL(fileURLWithPath: $0) : nil }
        let suffix = draftRoot == nil ? "" : " with DFlash2"
        progress?(.init(stage: .loadingModel, message: "Loading native Qwen4 Metal weights" + suffix))
        let decoder = try QwenMetalDecoder(root: url, config: config, draftRoot: draftRoot)
        let session = NativeTextSession(root: url, tokenizer: tokenizer, decoder: decoder, stops: stops)
        nativeTextSession = session
        return session
    }

    func tryNativeText(
        _ request: ChatRequest, root: URL, progress: (@Sendable (ChatProgress) -> Void)?
    ) throws -> ChatResponse? {
        guard allowsNativeSession, Self.acceptsNativeText(request) else { return nil }
        let messages = NativeChatToolPolicy.requestMessages(request)
        guard collectImageURLs(from: messages).isEmpty else { return nil }
        let start = Date()
        let url = Q35Resources.normalizedRootURL(root)
        let config = try JSONDecoder().decode(Q35Config.self, from: Data(contentsOf: url.appendingPathComponent("config.json")))
        guard QwenMetalDecoder.supports(config) else { return nil }
        let current = nativeTextSession?.root == url ? nativeTextSession : nil
        let tokenizer = try current?.tokenizer ?? Q35TokenizerAndTemplate.loadQwen4(
            from: url, maxLengthOverride: config.textConfig.maxPositionEmbeddings
        )
        let effort = Q35Resources.nativeReasoningEffort(
            for: request.reasoningEffort, modelId: modelId, includeThinking: request.showThinking
        )
        let prompt = try tokenizer.encodeForGeneration(
            messages: messages, tools: nil, addGenerationPrompt: true,
            includeThinking: request.showThinking, reasoningEffort: effort,
            maxLength: config.textConfig.maxPositionEmbeddings, imageTokenCounts: [], truncate: false
        )
        let context = min(request.maxContextTokens ?? QwenMetalDecoder.capacity, QwenMetalDecoder.capacity)
        guard !prompt.isEmpty, prompt.count + request.maxTokens <= context else { return nil }

        guard let session = try current ?? openNativeText(url, config, tokenizer, progress) else { return nil }
        let ready = Date()
        let initialReasoning = tokenizer.decode(tokens: prompt)
            .trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix("<think>")
        let observer = NativeChatOutputObserver(initialReasoning: initialReasoning, parseTools: false)
        progress?(.init(stage: .encoding, event: .usage(input: prompt.count, output: 0, cacheRead: 0, cacheWrite: 0)))
        var first: Date?
        var tokens: [Int] = []
        var stream = IncrementalTokenTextDecoder()
        try session.decoder.generate(prompt: prompt, limit: request.maxTokens, eos: request.stopOnEOS ? session.stops : []) { id in
            if first == nil { first = Date() }
            tokens.append(id)
            let text = tokenizer.decode(tokens: tokens)
            let delta = stream.append(decodedText: text)
            if !delta.isEmpty {
                observer.observe(.init(stage: .generating, message: delta, decodedText: text), handler: progress)
            }
        }
        let end = Date()
        let result = Q35BatchedDecodeResult(
            generatedTokens: tokens, decodeSeconds: end.timeIntervalSince(first ?? end),
            firstTokenSeconds: first.map { _ in 0 },
            acceleration: .init(route: session.decoder.usesDraft ? "qwen4-native-metal-dflash2" : "qwen4-native-metal")
        )
        var response = try assembleResponse(
            request, result: result, tokenizer: tokenizer, observer: observer, progress: progress,
            thinking: request.showThinking, prompt: prompt, budget: request.maxTokens,
            prefill: (first ?? end).timeIntervalSince(ready), mode: .default, read: 0, stored: 0
        )
        response.timing?.loadSeconds = ready.timeIntervalSince(start)
        return response
    }
}
#endif
