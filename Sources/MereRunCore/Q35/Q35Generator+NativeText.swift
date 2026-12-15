#if os(macOS) && arch(arm64)
import Foundation
import MereRunDecode
import MereRunEnvironment
import MereRunQwenModel
import MLX

extension Q35Generator {
    final class NativeSlotBox {
        let id = UUID()
        let totalLimit: Int
        let lora: QwenMetalLoRA?
        let captureDraft: Bool
        var anchorToken: Int?
        var snapshot: QwenMetalStateSnapshot?

        init(totalLimit: Int, lora: QwenMetalLoRA?, captureDraft: Bool) {
            self.totalLimit = totalLimit
            self.lora = lora
            self.captureDraft = captureDraft
        }
    }

    final class NativeTextSession {
        let root: URL
        let config: Q35Config
        let tokenizer: Q35TokenizerAndTemplate
        let decoder: QwenMetalDecoder
        let stops: Set<Int>
        let prefixCache: QwenMetalPrefixCache
        var visionTower: Q35VisionTower?
        var cachedLoRAs: [String: QwenMetalLoRA] = [:]
        var activeSlots = 0
        var activeOwner: NativeSlotBox?

        init(
            root: URL,
            config: Q35Config,
            tokenizer: Q35TokenizerAndTemplate,
            decoder: QwenMetalDecoder,
            stops: Set<Int>
        ) {
            self.root = root
            self.config = config
            self.tokenizer = tokenizer
            self.decoder = decoder
            self.stops = stops
            self.prefixCache = QwenMetalPrefixCache(maxEntries: Q35Generator.prefixKVCacheMaxEntries)
        }

        /// Lazily snapshots the previous active slot ONLY when a different concurrent slot claims the GPU.
        func claimGPU(for slot: NativeSlotBox) throws {
            if let current = activeOwner, current.id != slot.id, decoder.committedTokenCount > 0 {
                current.snapshot = try decoder.captureSnapshot(
                    anchorToken: current.anchorToken,
                    captureDraftProposals: current.captureDraft
                )
            }
            if let snap = slot.snapshot {
                try decoder.restoreSnapshot(snap, maxTotalTokens: slot.totalLimit, lora: slot.lora)
                slot.snapshot = nil
            }
            activeOwner = slot
        }

        func releaseGPU(for slot: NativeSlotBox) {
            if activeOwner?.id == slot.id { activeOwner = nil }
        }
    }

    struct NativeDFlash2Resolution: Equatable {
        let url: URL
        let verifyChecksum: Bool
    }

    static func nativeKVPrecision(for mode: RuntimeKVCacheMode?) -> NativeKVCachePrecision? {
        switch mode {
        case nil, .auto, .default: return .bf16
        case .affine8: return .affine8
        case .affine4: return .affine4
        case .polar2: return nil
        }
    }

    static func acceptsNativeText(_ request: ChatRequest) -> Bool {
        guard request.cacheWarmOnly || request.maxTokens > 0,
              request.maxTokens < QwenMetalDecoder.maxCapacity,
              request.contextEdits.isEmpty,
              nativeKVPrecision(for: request.kvCacheMode) != nil else { return false }
        if let lora = request.lora {
            guard case .local = lora else { return false }
        }
        return true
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
            && activeModelUsers == 0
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
        let session = NativeTextSession(root: url, config: config, tokenizer: tokenizer, decoder: decoder, stops: stops)
        nativeTextSession = session
        return session
    }

    private func resolveNativeLoRA(
        for request: ChatRequest, session: NativeTextSession, progress: (@Sendable (ChatProgress) -> Void)?
    ) throws -> QwenMetalLoRA? {
        guard let lora = request.lora ?? defaultLoRA else { return nil }
        guard case .local(let path, let scale) = lora else {
            throw Q35Error.generationFailed("Native Metal Qwen4 LoRA requires a local adapter path.")
        }
        let key = "\(URL(fileURLWithPath: path).standardizedFileURL.path)@\(scale)"
        if let cached = session.cachedLoRAs[key] { return cached }
        progress?(.init(stage: .loadingModel, message: "Loading native Qwen4 Metal LoRA"))
        let loaded = try QwenMetalLoRA(url: URL(fileURLWithPath: path), scale: scale, device: session.decoder.device)
        session.cachedLoRAs[key] = loaded
        return loaded
    }

    private func prepareNativeMultimodal(
        request: ChatRequest,
        messages: [ChatMessage],
        imageURLs: [String],
        session: NativeTextSession,
        includeThinking: Bool,
        effort: String?,
        effectiveContext: Int,
        progress: (@Sendable (ChatProgress) -> Void)?
    ) throws -> (prompt: [Int], multimodal: QwenMetalMultimodalInput) {
        let config = session.config
        let tokenizer = session.tokenizer
        guard config.visionConfig != nil else {
            throw Q35Error.generationFailed("Model \(modelId) does not include a vision tower; use text-only prompts.")
        }
        guard let imageTokenId = config.imageTokenId ?? tokenizer.tokenizer.imageTokenId else {
            throw Q35Error.generationFailed("Qwen-family tokenizer is missing the image placeholder token.")
        }
        progress?(.init(stage: .encoding, message: "Encoding images"))
        let probePrompt = try tokenizer.encodeForGeneration(
            messages: messages, tools: NativeChatToolPolicy.templateTools(request), addGenerationPrompt: true,
            includeThinking: includeThinking, reasoningEffort: effort,
            maxLength: config.textConfig.maxPositionEmbeddings,
            imageTokenCounts: Array(repeating: 1, count: imageURLs.count)
        )
        let placeholderCount = probePrompt.filter { $0 == imageTokenId }.count
        guard placeholderCount == imageURLs.count else {
            throw Q35Error.generationFailed("Qwen-family prompt did not preserve one placeholder for each encoded image.")
        }
        let nonVisionCount = probePrompt.count - placeholderCount
        guard let perImageLimit = Self.visionTokenLimitPerImage(
            contextLength: effectiveContext,
            generationTokenCount: request.maxTokens,
            nonVisionPromptTokenCount: nonVisionCount,
            imageCount: imageURLs.count
        ) else {
            throw Q35Error.generationFailed(
                "Qwen-family prompt and requested generation leave no context for \(imageURLs.count) image(s); "
                    + "increase maxContextTokens or lower maxTokens."
            )
        }
        let tower: Q35VisionTower
        if let existing = session.visionTower {
            tower = existing
        } else {
            progress?(.init(stage: .loadingModel, message: "Loading Qwen4 vision tower"))
            let created = Q35VisionTower(config: config)
            try created.loadWeights(from: Q35Resources(rootURL: session.root))
            session.visionTower = created
            tower = created
        }
        let replacements = try buildVisionReplacements(
            imageURLs: imageURLs, visionTower: tower, maximumTokensPerImage: perImageLimit
        )
        let promptTokens = try tokenizer.encodeForGeneration(
            messages: messages, tools: NativeChatToolPolicy.templateTools(request), addGenerationPrompt: true,
            includeThinking: includeThinking, reasoningEffort: effort,
            maxLength: config.textConfig.maxPositionEmbeddings,
            imageTokenCounts: replacements.map { max(1, $0.embeddings.dim(0)) }
        )
        guard promptTokens.count <= effectiveContext else {
            throw Q35Error.generationFailed("Qwen-family vision prompt exceeded maxContextTokens after resizing.")
        }
        let inputIds = MLXArray(promptTokens.map(Int32.init)).reshaped(1, promptTokens.count)
        guard let mropeData = try buildMRoPEPositionData(
            inputIds: inputIds, imageTokenId: imageTokenId,
            replacements: replacements, spatialMergeSize: tower.spatialMergeSize
        ) else {
            throw Q35Error.generationFailed("Failed to build Qwen4 3D M-RoPE positions for image prompt.")
        }
        let posArray = mropeData.positionIds.asType(.int32)
        MLX.eval(posArray)
        let flatPos = posArray.asArray(Int32.self)
        let seqLen = promptTokens.count
        var mropePositions: [SIMD3<UInt32>] = []
        mropePositions.reserveCapacity(seqLen)
        for i in 0..<seqLen {
            mropePositions.append(SIMD3(
                UInt32(max(0, flatPos[i])),
                UInt32(max(0, flatPos[seqLen + i])),
                UInt32(max(0, flatPos[2 * seqLen + i]))
            ))
        }
        var visionMap: [Int: [UInt16]] = [:]
        var replacementIdx = 0
        var cursor = 0
        while cursor < seqLen {
            if promptTokens[cursor] != imageTokenId { cursor += 1; continue }
            let runStart = cursor
            while cursor < seqLen && promptTokens[cursor] == imageTokenId { cursor += 1 }
            let runLen = cursor - runStart
            guard replacementIdx < replacements.count else { break }
            let embF32 = replacements[replacementIdx].embeddings.asType(.bfloat16).asType(.float32)
            MLX.eval(embF32)
            let flatFloats = embF32.asArray(Float.self)
            for offset in 0..<min(runLen, flatFloats.count / 2048) {
                let base = offset * 2048
                var rowBits = [UInt16](repeating: 0, count: 2048)
                for c in 0..<2048 { rowBits[c] = UInt16(flatFloats[base + c].bitPattern >> 16) }
                visionMap[runStart + offset] = rowBits
            }
            replacementIdx += 1
        }
        return (promptTokens, QwenMetalMultimodalInput(
            visionEmbeddingsByPosition: visionMap,
            mropePositions: mropePositions,
            ropeDelta: mropeData.ropeDelta
        ))
    }

    private func nativePrefixCheckpoints(
        request: ChatRequest,
        messages: [ChatMessage],
        tokenizer: Q35TokenizerAndTemplate,
        includeThinking: Bool,
        effort: String?,
        prompt: [Int],
        maxContext: Int
    ) -> Set<Int> {
        var checkpoints = semanticPrefixCheckpoints(
            tokenizerAndTemplate: tokenizer, messages: messages,
            tools: NativeChatToolPolicy.templateTools(request),
            includeThinking: includeThinking, reasoningEffort: effort,
            promptTokens: prompt, maxContextLength: maxContext
        )
        if let policy = request.prefixCachePolicy {
            for boundary in policy.boundaries {
                let endMsg = min(messages.count, boundary.messageIndex + 1)
                guard endMsg > 0 else { continue }
                if let prefixToks = try? tokenizer.encodeForGeneration(
                    messages: Array(messages.prefix(endMsg)),
                    tools: NativeChatToolPolicy.templateTools(request),
                    addGenerationPrompt: false,
                    includeThinking: includeThinking, reasoningEffort: effort,
                    maxLength: maxContext
                ), prefixToks.count < prompt.count, prompt.starts(with: prefixToks) {
                    checkpoints.insert(prefixToks.count)
                }
            }
        }
        return checkpoints
    }

    func tryNativeText(
        _ request: ChatRequest, root: URL, progress: (@Sendable (ChatProgress) -> Void)?
    ) async throws -> ChatResponse? {
        guard allowsNativeSession, Self.acceptsNativeText(request),
              let kvPrecision = Self.nativeKVPrecision(for: request.kvCacheMode) else { return nil }
        let start = Date()
        let url = Q35Resources.normalizedRootURL(root)
        let current = nativeTextSession?.root == url ? nativeTextSession : nil
        let config: Q35Config
        if let current {
            config = current.config
        } else {
            config = try JSONDecoder().decode(Q35Config.self, from: Data(contentsOf: url.appendingPathComponent("config.json")))
        }
        guard QwenMetalDecoder.supports(config) else { return nil }
        let tokenizer = try current?.tokenizer ?? Q35TokenizerAndTemplate.loadQwen4(
            from: url, maxLengthOverride: config.textConfig.maxPositionEmbeddings
        )
        guard let session = try current ?? openNativeText(url, config, tokenizer, progress) else { return nil }
        let lora = try resolveNativeLoRA(for: request, session: session, progress: progress)

        let messages = NativeChatToolPolicy.requestMessages(request)
        let imageURLs = collectImageURLs(from: messages)
        let jsonConstrained = request.requiresJSON
        let includeThinking = request.showThinking && !jsonConstrained
        let effort = Q35Resources.nativeReasoningEffort(
            for: request.reasoningEffort, modelId: modelId, includeThinking: includeThinking
        )
        let hasTools = request.tools?.isEmpty == false
        let context = min(
            request.maxContextTokens ?? config.textConfig.maxPositionEmbeddings,
            QwenMetalDecoder.maxCapacity
        )

        let prompt: [Int]
        let multimodal: QwenMetalMultimodalInput?
        if !imageURLs.isEmpty {
            let mm = try prepareNativeMultimodal(
                request: request, messages: messages, imageURLs: imageURLs,
                session: session, includeThinking: includeThinking, effort: effort,
                effectiveContext: context, progress: progress
            )
            prompt = mm.prompt
            multimodal = mm.multimodal
        } else if let prepared = request.preparedPrompt {
            prompt = prepared.tokens
            multimodal = nil
        } else {
            prompt = try tokenizer.encodeForGeneration(
                messages: messages, tools: NativeChatToolPolicy.templateTools(request), addGenerationPrompt: true,
                includeThinking: includeThinking, reasoningEffort: effort,
                maxLength: config.textConfig.maxPositionEmbeddings, imageTokenCounts: [], truncate: false
            )
            multimodal = nil
        }

        let effectiveBudget = request.cacheWarmOnly ? 0 : request.maxTokens
        guard !prompt.isEmpty, prompt.count + effectiveBudget <= context else { return nil }

        let usePrefixCache = (prefixKVCacheEnabled || request.prefixCachePolicy != nil || request.cacheWarmOnly)
            && multimodal == nil
        let checkpoints = usePrefixCache
            ? nativePrefixCheckpoints(
                request: request, messages: messages, tokenizer: tokenizer,
                includeThinking: includeThinking, effort: effort, prompt: prompt, maxContext: context
            )
            : Set<Int>()
        let execOptions = QwenMetalExecutionOptions(
            kvPrecision: kvPrecision,
            multimodal: multimodal,
            lora: lora,
            prefixCache: usePrefixCache ? session.prefixCache : nil,
            readPrefixCache: usePrefixCache,
            writePrefixCache: usePrefixCache,
            semanticCheckpoints: checkpoints
        )

        let ready = Date()
        let isGreedyFastPath = Self.usesFastGreedyNativePath(
            request, sampling: Q35Sampling.generationConfig(for: request, promptTokenCount: prompt.count)
        )
        let slot = NativeSlotBox(
            totalLimit: prompt.count + effectiveBudget,
            lora: lora,
            captureDraft: isGreedyFastPath && session.decoder.usesDraft
        )
        session.activeSlots += 1
        defer {
            session.activeSlots = max(0, session.activeSlots - 1)
            session.releaseGPU(for: slot)
        }
        try session.claimGPU(for: slot)

        let initialReasoning = tokenizer.decode(tokens: prompt)
            .trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix("<think>")
        let observer = NativeChatOutputObserver(initialReasoning: initialReasoning, parseTools: hasTools)
        let responseMode = request.kvCacheMode ?? .default

        if request.cacheWarmOnly {
            let warmStats = try session.decoder.warmPrefixCache(prompt: prompt, options: execOptions)
            recordPrefixCacheStats(warmStats, enabled: usePrefixCache)
            let prefillSeconds = Date().timeIntervalSince(ready)
            progress?(.init(stage: .encoding, event: .usage(
                input: prompt.count, output: 0,
                cacheRead: warmStats.cacheReadTokens, cacheWrite: warmStats.cacheWrittenTokens
            )))
            let warmResult = Q35BatchedDecodeResult(
                generatedTokens: [], decodeSeconds: 0, firstTokenSeconds: nil,
                acceleration: .init(route: "qwen4-native-metal")
            )
            var response = try assembleResponse(
                request, result: warmResult, tokenizer: tokenizer, observer: observer, progress: progress,
                thinking: includeThinking, prompt: prompt, budget: 0,
                prefill: prefillSeconds, mode: responseMode,
                read: warmStats.cacheReadTokens, stored: warmStats.cacheWrittenTokens
            )
            response.timing?.loadSeconds = ready.timeIntervalSince(start)
            return response
        }

        let eosSet = request.stopOnEOS ? session.stops : Set<Int>()
        let sampling = Q35Sampling.generationConfig(for: request, promptTokenCount: prompt.count)
        let stopAtCompletedToolCall = hasTools && !request.parallelToolCalls
        let draftModelID = session.decoder.usesDraft ? Q35Resources.qwen4DFlash2UpstreamRepoId : nil
        let result: Q35BatchedDecodeResult
        let prefillSeconds: Double
        let prefixStats: QwenMetalPrefixStats

        if isGreedyFastPath {
            let greedy = try await runNativeGreedyCooperative(
                slot: slot, session: session, tokenizer: tokenizer,
                prompt: prompt, limit: effectiveBudget, eosSet: eosSet,
                options: execOptions, stopAtCompletedToolCall: stopAtCompletedToolCall,
                observer: observer, progress: progress, ready: ready,
                draftModelID: draftModelID, usePrefixCache: usePrefixCache
            )
            prefillSeconds = greedy.prefillSeconds
            result = greedy.result
            prefixStats = greedy.prefixStats
        } else {
            let decodeResult = try Q35Sampling.withSyncRequestState(seed: request.seed) {
                try Self.runNativeLogitsDecode(
                    request: request, session: session, tokenizer: tokenizer, prompt: prompt,
                    options: execOptions, sampling: sampling, eosSet: eosSet,
                    jsonConstrained: jsonConstrained, stopAtCompletedToolCall: stopAtCompletedToolCall,
                    observer: observer, progress: progress, ready: ready
                )
            }
            prefillSeconds = decodeResult.prefillSeconds
            result = decodeResult.result
            prefixStats = decodeResult.prefixStats
            recordPrefixCacheStats(prefixStats, enabled: usePrefixCache)
            singleDecodeSteps += result.generatedTokens.count
        }

        var response = try assembleResponse(
            request, result: result, tokenizer: tokenizer, observer: observer, progress: progress,
            thinking: includeThinking, prompt: prompt, budget: effectiveBudget,
            prefill: prefillSeconds, mode: responseMode,
            read: prefixStats.cacheReadTokens, stored: prefixStats.cacheWrittenTokens
        )
        response.timing?.loadSeconds = ready.timeIntervalSince(start)
        return response
    }

    private func recordPrefixCacheStats(_ stats: QwenMetalPrefixStats, enabled: Bool) {
        guard enabled else { return }
        if stats.hit {
            prefixKVCacheHits += 1
            prefixKVCacheReusedTokens += stats.cacheReadTokens
        } else {
            prefixKVCacheMisses += 1
        }
        if stats.cacheWrittenTokens > 0 {
            prefixKVCacheStores += 1
        }
    }

    private func runNativeGreedyCooperative(
        slot: NativeSlotBox,
        session: NativeTextSession,
        tokenizer: Q35TokenizerAndTemplate,
        prompt: [Int],
        limit: Int,
        eosSet: Set<Int>,
        options: QwenMetalExecutionOptions,
        stopAtCompletedToolCall: Bool,
        observer: NativeChatOutputObserver,
        progress: (@Sendable (ChatProgress) -> Void)?,
        ready: Date,
        draftModelID: String?,
        usePrefixCache: Bool
    ) async throws -> (prefillSeconds: Double, result: Q35BatchedDecodeResult, prefixStats: QwenMetalPrefixStats) {
        var (anchor, prefixStats) = try session.decoder.prefillGreedy(prompt: prompt, limit: limit, options: options)
        slot.anchorToken = anchor
        recordPrefixCacheStats(prefixStats, enabled: usePrefixCache)
        progress?(.init(stage: .encoding, event: .usage(
            input: prompt.count, output: 0,
            cacheRead: prefixStats.cacheReadTokens, cacheWrite: prefixStats.cacheWrittenTokens
        )))
        var first: Date?
        var tokens: [Int] = []
        var stream = IncrementalTokenTextDecoder()
        var toolDetector = Q35ToolParser.StreamingCompletionDetector()
        var stopTriggered = false
        var remaining = limit
        let quantumTokens = 16
        var quantumProgress = 0

        while remaining > 0 {
            try session.claimGPU(for: slot)
            let step = try session.decoder.stepGreedy(
                anchor: anchor,
                remaining: remaining,
                eos: eosSet,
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
            remaining -= step.emitted
            quantumProgress += step.emitted
            anchor = step.nextAnchor
            slot.anchorToken = anchor
            if session.activeSlots > 1 {
                batchedDecodeSteps += 1
                variablePositionBatchedSteps += 1
                totalBatchedRows += session.activeSlots
                maxObservedBatchSize = max(maxObservedBatchSize, session.activeSlots)
            } else {
                singleDecodeSteps += 1
            }
            if step.finished || remaining == 0 { break }

            // Yield cheaply between quanta when continuous batching or multiple clients are active.
            // Snapshot capture is lazy: zero bytes copied unless another client claims the GPU.
            if (session.activeSlots > 1 || continuousBatchingEnabled) && quantumProgress >= quantumTokens {
                quantumProgress = 0
                await Task.yield()
            }
        }
        let end = Date()
        let prefillSeconds = (first ?? end).timeIntervalSince(ready)
        let route = session.decoder.usesDraft ? "qwen4-native-metal-dflash2" : "qwen4-native-metal"
        return (
            prefillSeconds,
            Q35BatchedDecodeResult(
                generatedTokens: tokens,
                decodeSeconds: end.timeIntervalSince(first ?? end),
                firstTokenSeconds: first.map { _ in 0 },
                acceleration: .init(route: route, draftModel: draftModelID)
            ),
            prefixStats
        )
    }

    private static func runNativeLogitsDecode(
        request: ChatRequest,
        session: NativeTextSession,
        tokenizer: Q35TokenizerAndTemplate,
        prompt: [Int],
        options: QwenMetalExecutionOptions,
        sampling: GenerationConfig,
        eosSet: Set<Int>,
        jsonConstrained: Bool,
        stopAtCompletedToolCall: Bool,
        observer: NativeChatOutputObserver,
        progress: (@Sendable (ChatProgress) -> Void)?,
        ready: Date
    ) throws -> (prefillSeconds: Double, result: Q35BatchedDecodeResult, prefixStats: QwenMetalPrefixStats) {
        let prefill = try session.decoder.prefillLogits(
            prompt: prompt, maxTotalTokens: prompt.count + request.maxTokens, options: options
        )
        progress?(.init(stage: .encoding, event: .usage(
            input: prompt.count, output: 0,
            cacheRead: prefill.stats.cacheReadTokens, cacheWrite: prefill.stats.cacheWrittenTokens
        )))
        let initialLogits = MLXArray(Array(prefill.logits), [1, 1, 248320])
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
            ), prefill.stats)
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
            ), prefill.stats)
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
        ), prefill.stats)
    }
}
#endif
