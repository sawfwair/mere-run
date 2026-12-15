#if os(macOS) && arch(arm64)
import Foundation
import MereRunDecode
import MereRunEnvironment
import MereRunQwenModel
import MLX

extension Q35Generator {
    struct NativeTextSession {
        let root: URL
        let tokenizer: Q35TokenizerAndTemplate
        let decoder: QwenMetalDecoder
        let stops: Set<Int>
    }

    struct NativeDFlash2Resolution: Equatable {
        let url: URL
        let verifyChecksum: Bool
    }

    static func acceptsNativeText(_ request: ChatRequest) -> Bool {
        guard request.maxTokens > 0, request.maxTokens < QwenMetalDecoder.maxCapacity,
              request.lora == nil, !request.cacheWarmOnly, request.prefixCachePolicy == nil,
              request.contextEdits.isEmpty else { return false }
        return request.kvCacheMode == nil || request.kvCacheMode == .auto || request.kvCacheMode == .default
    }

    static func usesFastGreedyNativePath(_ request: ChatRequest, sampling: GenerationConfig) -> Bool {
        sampling.temperature == 0 && !sampling.hasActivePenalties && sampling.bannedTokens.isEmpty
            && !request.logprobCapture.isEnabled && request.outputConstraint == nil && !request.requiresJSON
    }

    static func resolveNativeDFlash2Root(
        modelRoot: URL,
        configuredPath: String?,
        dflash2Enabled: Bool,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> NativeDFlash2Resolution? {
        let disabled = ["0", "false", "no", "off"].contains(
            environment["MERERUN_Q35_DFLASH2"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        )
        guard dflash2Enabled, !disabled else { return nil }
        if let envPath = environment["MERERUN_QWEN4_NATIVE_DFLASH2_PATH"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !envPath.isEmpty {
            return NativeDFlash2Resolution(url: URL(fileURLWithPath: envPath, isDirectory: true), verifyChecksum: false)
        }
        if let configuredPath = configuredPath?.trimmingCharacters(in: .whitespacesAndNewlines),
           !configuredPath.isEmpty {
            return NativeDFlash2Resolution(url: URL(fileURLWithPath: configuredPath, isDirectory: true), verifyChecksum: false)
        }
        let managedRoot = modelRoot.appendingPathComponent(Q35Resources.qwen4DFlash2ComponentPath, isDirectory: true)
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: managedRoot.path, isDirectory: &isDir), isDir.boolValue {
            return NativeDFlash2Resolution(url: managedRoot, verifyChecksum: true)
        }
        return nil
    }

    private var allowsNativeSession: Bool {
        modelId == Q35Resources.qwen4ThirtyFiveB4BitModelId
            && MereRunEnvironmentSwitch.isEnabled("MERERUN_QWEN4_NATIVE_METAL", default: true)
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
        let draftResolution = Self.resolveNativeDFlash2Root(
            modelRoot: url, configuredPath: dflash2ModelPath, dflash2Enabled: dflash2Enabled
        )
        let suffix = draftResolution == nil ? "" : " with DFlash2"
        progress?(.init(stage: .loadingModel, message: "Loading native Qwen4 Metal weights" + suffix))
        let decoder = try QwenMetalDecoder(
            root: url, config: config,
            draftRoot: draftResolution?.url,
            expectedDraftWeightsSHA256: draftResolution?.verifyChecksum == true ? Q35Resources.qwen4DFlash2WeightsSHA256 : nil
        )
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
        let jsonConstrained = request.requiresJSON
        let includeThinking = request.showThinking && !jsonConstrained
        let effort = Q35Resources.nativeReasoningEffort(
            for: request.reasoningEffort, modelId: modelId, includeThinking: includeThinking
        )
        let hasTools = request.tools?.isEmpty == false
        let prompt: [Int] = if let prepared = request.preparedPrompt {
            prepared.tokens
        } else {
            try tokenizer.encodeForGeneration(
                messages: messages, tools: NativeChatToolPolicy.templateTools(request), addGenerationPrompt: true,
                includeThinking: includeThinking, reasoningEffort: effort,
                maxLength: config.textConfig.maxPositionEmbeddings, imageTokenCounts: [], truncate: false
            )
        }
        let context = min(request.maxContextTokens ?? QwenMetalDecoder.maxCapacity, QwenMetalDecoder.maxCapacity)
        guard !prompt.isEmpty, prompt.count + request.maxTokens <= context else { return nil }

        guard let session = try current ?? openNativeText(url, config, tokenizer, progress) else { return nil }
        let ready = Date()
        let eosSet = request.stopOnEOS ? session.stops : Set<Int>()
        let sampling = Q35Sampling.generationConfig(for: request, promptTokenCount: prompt.count)
        let stopAtCompletedToolCall = hasTools && !request.parallelToolCalls
        let initialReasoning = tokenizer.decode(tokens: prompt)
            .trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix("<think>")
        let observer = NativeChatOutputObserver(initialReasoning: initialReasoning, parseTools: hasTools)
        progress?(.init(stage: .encoding, event: .usage(input: prompt.count, output: 0, cacheRead: 0, cacheWrite: 0)))

        let draftModelID = session.decoder.usesDraft ? Q35Resources.qwen4DFlash2UpstreamRepoId : nil
        let result: Q35BatchedDecodeResult
        let prefillSeconds: Double

        if Self.usesFastGreedyNativePath(request, sampling: sampling) {
            var first: Date?
            var tokens: [Int] = []
            var stream = IncrementalTokenTextDecoder()
            var toolDetector = Q35ToolParser.StreamingCompletionDetector()
            var stopTriggered = false
            try session.decoder.generate(
                prompt: prompt, limit: request.maxTokens, eos: eosSet,
                shouldContinue: stopAtCompletedToolCall ? { _ in !stopTriggered } : nil
            ) { id in
                if first == nil { first = Date() }
                tokens.append(id)
                let text = tokenizer.decode(tokens: tokens)
                let delta = stream.append(decodedText: text)
                if !delta.isEmpty {
                    observer.observe(.init(stage: .generating, message: delta, decodedText: text), handler: progress)
                    if stopAtCompletedToolCall, toolDetector.feed(delta) { stopTriggered = true }
                }
            }
            let end = Date()
            prefillSeconds = (first ?? end).timeIntervalSince(ready)
            result = Q35BatchedDecodeResult(
                generatedTokens: tokens, decodeSeconds: end.timeIntervalSince(first ?? end),
                firstTokenSeconds: first.map { _ in 0 },
                acceleration: .init(
                    route: session.decoder.usesDraft ? "qwen4-native-metal-dflash2" : "qwen4-native-metal",
                    draftModel: draftModelID
                )
            )
        } else {
            let decodeResult = try Q35Sampling.withRequestState(seed: request.seed) {
                try Self.runNativeLogitsDecode(
                    request: request, session: session, tokenizer: tokenizer, prompt: prompt,
                    sampling: sampling, eosSet: eosSet, jsonConstrained: jsonConstrained,
                    stopAtCompletedToolCall: stopAtCompletedToolCall, observer: observer,
                    progress: progress, ready: ready
                )
            }
            prefillSeconds = decodeResult.prefillSeconds
            result = decodeResult.result
        }

        var response = try assembleResponse(
            request, result: result, tokenizer: tokenizer, observer: observer, progress: progress,
            thinking: includeThinking, prompt: prompt, budget: request.maxTokens,
            prefill: prefillSeconds, mode: .default, read: 0, stored: 0
        )
        response.timing?.loadSeconds = ready.timeIntervalSince(start)
        return response
    }

    private static func runNativeLogitsDecode(
        request: ChatRequest,
        session: NativeTextSession,
        tokenizer: Q35TokenizerAndTemplate,
        prompt: [Int],
        sampling: GenerationConfig,
        eosSet: Set<Int>,
        jsonConstrained: Bool,
        stopAtCompletedToolCall: Bool,
        observer: NativeChatOutputObserver,
        progress: (@Sendable (ChatProgress) -> Void)?,
        ready: Date
    ) throws -> (prefillSeconds: Double, result: Q35BatchedDecodeResult) {
        let initialPtr = try session.decoder.prefillLogits(
            prompt: prompt, maxTotalTokens: prompt.count + request.maxTokens
        )
        let initialLogits = MLXArray(Array(initialPtr), [1, 1, 248320])
        let prefillSeconds = Date().timeIntervalSince(ready)
        let decodeProgress: @Sendable (ChatProgress) -> Void = { event in
            observer.observe(event, handler: progress)
        }
        let route = "qwen4-native-metal-logits"

        if let constraint = request.outputConstraint {
            let res = try schemaConstrainedDecode(
                constraint: constraint, initialLogits: initialLogits, sampling: sampling,
                eos: eosSet, budget: request.maxTokens, history: prompt,
                decode: { tokenizer.decode(tokens: $0) },
                forward: { token in
                    let ptr = try session.decoder.decodeNextLogits(token: token)
                    return MLXArray(Array(ptr), [1, 1, 248320])
                },
                progress: progress
            )
            return (prefillSeconds, Q35BatchedDecodeResult(
                generatedTokens: res.tokens, decodeSeconds: res.decodeSeconds,
                firstTokenSeconds: res.firstTokenSeconds,
                acceleration: .init(route: route)
            ))
        }

        if jsonConstrained {
            var logits = initialLogits
            var generated: [Int] = []
            generated.reserveCapacity(request.maxTokens)
            var history = prompt
            var grammar = JSONObjectPrefixGrammar()
            var streamed = ""
            var first: Double?
            let started = Date()
            while generated.count < request.maxTokens {
                try Task.checkCancellation()
                let initial = sampleToken(logits: logits[0, -1, 0...], config: sampling, previousTokens: history)
                guard let next = jsonConstrainedToken(
                    initial: initial,
                    logits: applyingSamplingPenalties(
                        logits[0, -1, 0...], config: sampling,
                        history: repetitionHistoryArray(promptTokens: history, config: sampling)
                    ),
                    config: sampling, eosSet: eosSet, grammar: &grammar,
                    decode: { tokenizer.decode(token: $0) }
                ) else { break }
                if eosSet.contains(next) { break }
                generated.append(next)
                history.append(next)
                if first == nil { first = Date().timeIntervalSince(started) }
                var stable = tokenizer.decode(tokens: generated)
                while stable.last == "\u{FFFD}" { stable.removeLast() }
                if stable.hasPrefix(streamed) {
                    let delta = String(stable[stable.index(stable.startIndex, offsetBy: streamed.count)...])
                    streamed = stable
                    if !delta.isEmpty {
                        decodeProgress(.init(stage: .generating, message: delta, decodedText: stable))
                    }
                }
                if grammar.isComplete || generated.count >= request.maxTokens { break }
                let ptr = try session.decoder.decodeNextLogits(token: next)
                logits = MLXArray(Array(ptr), [1, 1, 248320])
            }
            return (prefillSeconds, Q35BatchedDecodeResult(
                generatedTokens: generated, decodeSeconds: Date().timeIntervalSince(started),
                firstTokenSeconds: first, acceleration: .init(route: route)
            ))
        }

        let banMask = tokenBanMask(vocabularySize: 248320, dtype: .float32, tokens: sampling.bannedTokens)
        var progressTokens: [Int] = []
        var toolDetector = Q35ToolParser.StreamingCompletionDetector()
        let engineResult = try AutoregressiveDecodeEngine.decode(
            AutoregressiveDecodeRequest(
                initialLogits: initialLogits, generationConfig: sampling, eosTokens: eosSet,
                tokenBudget: request.maxTokens, historySeedTokens: prompt, banMask: banMask,
                logprobCapture: request.logprobCapture, logprobRegion: request.logprobRegionHint ?? .visible
            ),
            stepForward: { tokenArray in
                let ptr = try session.decoder.decodeNextLogits(token: Int(tokenArray.item(Int32.self)))
                return MLXArray(Array(ptr), [1, 1, 248320])
            },
            decodeToken: { tokenizer.decode(token: $0) },
            decodeTokens: { progressTokens = $0; return tokenizer.decode(tokens: $0) },
            emitPiece: { _, piece in
                decodeProgress(.init(stage: .generating, message: piece, decodedText: tokenizer.decode(tokens: progressTokens)))
            },
            shouldContinue: { _, piece in
                guard stopAtCompletedToolCall else { return true }
                return !toolDetector.feed(piece)
            },
            checkCancellation: { try Task.checkCancellation() }
        )
        return (prefillSeconds, Q35BatchedDecodeResult(
            generatedTokens: engineResult.generatedTokens,
            decodeSeconds: engineResult.decodeSeconds,
            firstTokenSeconds: engineResult.firstTokenSeconds,
            logprobs: engineResult.logprobs,
            acceleration: .init(route: route)
        ))
    }
}
#endif
