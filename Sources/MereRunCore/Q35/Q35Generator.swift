import Foundation
import MereRunEnvironment
import MediaIO
import MLX
import MLXNN
#if canImport(Darwin)
import Darwin
#endif

public actor Q35Generator: ChatGenerator {
    static let contendedPrefillChunkSize = 512
    static let q38LowPrefillHeadroomBytes = UInt64(16) * 1_024 * 1_024 * 1_024
    static let minimumReclaimableCacheBytes = 256 * 1_024 * 1_024
    static let maximumReusableCacheBytes = 4 * 1_024 * 1_024 * 1_024
    static let prefixKVCacheMaxEntries = 4
    static let defaultMTPBlockSize = 4
    /// One committed token plus up to seven Qwen3.8 proposal tokens. Wider
    /// target verification is split only at SDPA, preserving one weight pass.
    static let q38MTPBlockSize = 8

    /// Continuous-batching decode samples every row on GPU (the same sampler
    /// the serial pipelined path uses) and reads the whole batch back in one
    /// sync per step; the legacy path performed one blocking readback per row
    /// per step. MERERUN_Q35_BATCHED_GPU_SAMPLING=0 restores per-row host
    /// sampling.
    static let batchedGPUSamplingEnabled: Bool = MereRunEnvironmentSwitch.isEnabled("MERERUN_Q35_BATCHED_GPU_SAMPLING", default: true)
    public static let qwen3VLMinPixels = 2_048
    public static let qwen3VLMaxPixels = 16_777_216

    #if os(macOS) && arch(arm64)
    var nativeTextSession: NativeTextSession?
    #endif
    var model: Q35Model?
    var tokenizerAndTemplate: Q35TokenizerAndTemplate?
    var visionTower: Q35VisionTower?
    var mtpModel: (any Q35MTPDraftModel)?
    var dflash2Model: Q35DFlash2Model?
    var loadedModelPath: String?
    var loadedLoRA: LoRA?
    var activeModelUsers = 0
    var loadedConfig: Q35Config?
    var loadedGenerationEOSTokenIds: [Int] = []
    var loadedResources: Q35Resources?
    var loadedVisionResources: Q35Resources?

    #if DEBUG || MERERUN_RELEASE_REPLAY
    var lastGeneratedTokenIDsForTesting: [Int] = []
    #endif

    #if DEBUG
    var checkpointTransformForTesting: (@Sendable (Q35Model) throws -> Void)?

    /// Installed-checkpoint experiments run before fusion releases source weights.
    /// This hook is absent from production builds and never changes source files.
    func setCheckpointTransformForTesting(_ transform: @escaping @Sendable (Q35Model) throws -> Void) {
        precondition(model == nil, "Install checkpoint transforms before loading the model")
        checkpointTransformForTesting = transform
    }

    #endif
    let modelId: String
    let prefixKVCacheEnabled: Bool
    let continuousBatchingEnabled: Bool
    let dflash2ModelPath: String?
    let dflash2Enabled: Bool
    let defaultLoRA: LoRA?
    let visionMinPixels: Int
    let visionMaxPixels: Int

    var prefixKVCache: [Q35PrefixKVCacheKey: Q35PrefixKVCacheEntry] = [:]
    var prefixKVCacheHits = 0
    var prefixKVCacheMisses = 0
    var prefixKVCacheStores = 0
    var prefixKVCacheReusedTokens = 0

    var decodeQueue: [Q35BatchedDecodeRow] = []
    var activeDecodeRows: [Q35BatchedDecodeRow] = []
    var decodeLoopRunning = false
    var activeChatRequestCount = 0
    private var availableStreamContexts: [MLX.Stream.Context] = []
    var batchedDecodeSteps = 0
    var samePositionBatchedSteps = 0
    var variablePositionBatchedSteps = 0
    var singleDecodeSteps = 0
    var totalBatchedRows = 0
    var maxObservedBatchSize = 0

    public init(
        modelId: String = Q35Resources.defaultModelId,
        prefixKVCacheEnabled: Bool = MereRunEnvironmentSwitch.isEnabled("MERERUN_Q35_PREFIX_KV_CACHE", default: false),
        continuousBatchingEnabled: Bool = MereRunEnvironmentSwitch.isEnabled("MERERUN_Q35_CONTINUOUS_BATCHING", default: false),
        dflash2ModelPath: String? = ProcessInfo.processInfo.environment["MERERUN_Q35_DFLASH2_PATH"],
        dflash2Enabled: Bool = true,
        visionMinPixels: Int? = nil,
        visionMaxPixels: Int? = nil,
        defaultLoRA: LoRA? = nil
    ) {
        let visionPixelBounds = Q35Resources.visionPixelBounds(forModelId: modelId)
        self.modelId = modelId
        self.prefixKVCacheEnabled = prefixKVCacheEnabled
        self.continuousBatchingEnabled = continuousBatchingEnabled
        self.dflash2ModelPath = dflash2ModelPath
        self.dflash2Enabled = dflash2Enabled
        self.defaultLoRA = defaultLoRA
        self.visionMinPixels = visionMinPixels ?? visionPixelBounds.minimum
        self.visionMaxPixels = visionMaxPixels ?? visionPixelBounds.maximum
    }
    /// Lease a context until the request ends. Actor reentrancy can admit another
    /// request while this one is suspended, so active requests need distinct
    /// contexts. Completed requests reuse them instead of accumulating MLX
    /// backend streams, which live until process exit.
    func withRequestStream<Result>(
        _ operation: () async throws -> Result
    ) async rethrows -> Result {
        let context = availableStreamContexts.popLast() ?? MLX.Stream.Context()
        defer {
            context.synchronize()
            clearMLXCacheUnderPressureIfNeeded()
            Q35MemoryTrace.record(modelID: modelId)
            availableStreamContexts.append(context)
        }
        return try await Q35CompiledOperations.withDefaultStream(
            context,
            scoped: Q35RuntimeTuning.isEnabled(.scopedCompilation, modelID: modelId),
            operation
        )
    }

    public func chat(
        _ request: ChatRequest,
        progressHandler: (@Sendable (ChatProgress) -> Void)?
    ) async throws -> ChatResponse {
        try await chat(request, modelPath: nil, progressHandler: progressHandler)
    }

    public func chat(
        _ request: ChatRequest,
        modelPath: String?,
        progressHandler: (@Sendable (ChatProgress) -> Void)?
    ) async throws -> ChatResponse {
        activeChatRequestCount += 1
        defer { activeChatRequestCount = max(0, activeChatRequestCount - 1) }
        return try await withRequestStream {
            let rootURL = try await resolveModelRoot(modelPath: modelPath, progressHandler: progressHandler)
            #if os(macOS) && arch(arm64)
            if let native = try await tryNativeText(request, root: rootURL, progress: progressHandler) { return native }
            #endif
            let loadStart = Date()
            try ensureLoaded(rootURL: rootURL, lora: request.lora ?? defaultLoRA, progressHandler: progressHandler)
            let loadSeconds = Date().timeIntervalSince(loadStart)

            activeModelUsers += 1
            defer { activeModelUsers -= 1 }
            var response = try await generate(
                request,
                progressHandler: progressHandler,
                maxContextLength: request.maxContextTokens
                    ?? Q35Resources.defaultContextLength(forModelId: modelId)
            )
            if var timing = response.timing {
                timing.loadSeconds = loadSeconds
                response.timing = timing
            } else {
                response.timing = ChatTiming(loadSeconds: loadSeconds)
            }
            return response
        }
    }

    public func prepare(
        modelPath: String? = nil,
        progressHandler: (@Sendable (ChatProgress) -> Void)? = nil
    ) async throws {
        try await withRequestStream {
            let rootURL = try await resolveModelRoot(
                modelPath: modelPath,
                progressHandler: progressHandler
            )
            #if os(macOS) && arch(arm64)
            if try prepareNativeText(root: rootURL, progress: progressHandler) { return }
            #endif
            try ensureLoaded(rootURL: rootURL, lora: defaultLoRA, progressHandler: progressHandler)
        }
    }

    public func unload() {
        #if os(macOS) && arch(arm64)
        nativeTextSession = nil
        #endif
        failQueuedDecodeRows(CancellationError())
        resetPrefixKVCache()
        model = nil
        tokenizerAndTemplate = nil
        visionTower = nil
        mtpModel = nil
        dflash2Model = nil
        loadedModelPath = nil
        loadedLoRA = nil
        loadedConfig = nil
        loadedGenerationEOSTokenIds = []
        loadedResources = nil
        loadedVisionResources = nil
        Memory.clearCache()
    }

    public func prefixKVCacheStats() -> PrefixKVCacheStats {
        #if os(macOS) && arch(arm64)
        let nativeEntries = nativeTextSession?.prefixCache.count ?? 0
        let nativeStoredTokens = nativeTextSession?.prefixCache.storedTokens ?? 0
        #else
        let nativeEntries = 0
        let nativeStoredTokens = 0
        #endif
        return PrefixKVCacheStats(
            enabled: prefixKVCacheEnabled,
            entries: prefixKVCache.count + nativeEntries,
            maxEntries: Self.prefixKVCacheMaxEntries,
            hits: prefixKVCacheHits,
            misses: prefixKVCacheMisses,
            storedPrefixes: prefixKVCacheStores,
            reusedTokens: prefixKVCacheReusedTokens,
            storedTokens: prefixKVCache.keys.reduce(0) { $0 + $1.tokens.count } + nativeStoredTokens
        )
    }

    public func continuousBatchingStats() -> Q35ContinuousBatchingStats {
        Q35ContinuousBatchingStats(
            enabled: continuousBatchingEnabled,
            activeRows: activeDecodeRows.count,
            queuedRows: decodeQueue.count,
            batchedDecodeSteps: batchedDecodeSteps,
            samePositionBatchedSteps: samePositionBatchedSteps,
            variablePositionBatchedSteps: variablePositionBatchedSteps,
            singleDecodeSteps: singleDecodeSteps,
            totalBatchedRows: totalBatchedRows,
            maxBatchSize: maxObservedBatchSize
        )
    }
}
