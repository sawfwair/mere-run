import Foundation
import MereRunEnvironment
import MLX
import MereRunContract
import MereRunCore
#if canImport(Darwin)
import Darwin
#endif

struct RuntimeContinuousBatchingConfiguration: Equatable, Sendable {
    let gemma4: Bool
    let laguna: Bool
    let q35: Bool
    let lfm2: Bool

    init(
        maxActiveRequests: Int,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) {
        let defaultEnabled = maxActiveRequests > 1
        gemma4 = MereRunEnvironmentSwitch.value(
            "MERERUN_GEMMA4_CONTINUOUS_BATCHING",
            environment: environment
        ) ?? defaultEnabled
        laguna = MereRunEnvironmentSwitch.value(
            "MERERUN_LAGUNA_CONTINUOUS_BATCHING",
            environment: environment
        ) ?? defaultEnabled
        q35 = MereRunEnvironmentSwitch.value(
            "MERERUN_Q35_CONTINUOUS_BATCHING",
            environment: environment
        ) ?? defaultEnabled
        lfm2 = MereRunEnvironmentSwitch.value(
            "MERERUN_LFM2_CONTINUOUS_BATCHING",
            environment: environment
        ) ?? defaultEnabled
    }
}

struct RuntimeModelPoolStatus: Codable, Equatable, Sendable {
    let object: String
    let defaultModel: String
    let settingsPath: String
    let activeRequests: Int
    let admission: RuntimeRequestAdmissionSnapshot?
    let capabilities: RuntimeControlPlaneCapabilities
    let memory: RuntimeMemorySnapshot
    let models: [RuntimeModelPoolEntrySnapshot]
    let cacheStats: RuntimeCacheStatsSummary
    let benchmarkStats: RuntimeBenchmarkStatsSummary?
    var sidecars: RuntimeSidecarPoolStatus? = nil
    /// Additive process/device telemetry. Older servers omit it and older clients ignore it.
    var process: RuntimeProcessTelemetry? = nil
    /// Model locations the last installed-model scan skipped. Older servers omit it.
    var modelLocationIssues: [ModelLocationIssue]? = nil
    /// Active `MERERUN_*` environment overrides and validation warnings. Secret, path, and
    /// free-form string values are redacted. Older servers omit it and empty audits stay `nil`.
    var environment: MereRunEnvironmentAudit? = nil
}

enum RuntimeSidecarKind: String, Codable, Equatable, Sendable {
    case image
    case speech
    case transcription
    case embedding
    case decision
}

struct RuntimeSidecarResidentSnapshot: Codable, Equatable, Sendable {
    let kind: RuntimeSidecarKind
    let modelID: String?
    let modelPath: String?
    let variant: String?
    let loaded: Bool
    /// A resident generator can exist while its first model load is still in
    /// progress or after that load failed. Older payloads omit this field.
    var ready: Bool? = nil
    let activeRequests: Int
    let queuedRequests: Int
    let loadedAt: Date?
    let lastAccess: Date?
    let lastEvictedAt: Date?
    let lastEvictionReason: RuntimeSidecarEvictionReason?
    let pinned: Bool
    let ttlSeconds: Int
    let loadCount: Int
    let replacementCount: Int
    let evictionCount: Int
    let completedRequests: Int
    let failedRequests: Int
}

struct RuntimeSidecarPoolStatus: Codable, Equatable, Sendable {
    let defaultIdleTTLSeconds: Int
    let pressure: String
    let loadedCount: Int
    let activeRequests: Int
    let queuedRequests: Int
    let residents: [RuntimeSidecarResidentSnapshot]
}

struct RuntimeControlPlaneCapabilities: Codable, Equatable, Sendable {
    let requestAdmission: RuntimeCapabilityStatus
    let chunkedPrefill: RuntimeCapabilityStatus
    let continuousBatching: RuntimeCapabilityStatus
    let prefixKVReuse: RuntimeCapabilityStatus
    let ssdKVCache: RuntimeCapabilityStatus

    static func current(
        gemma4PrefixKVCacheEnabled: Bool,
        gemma4ContinuousBatchingEnabled: Bool,
        lagunaContinuousBatchingEnabled: Bool = false,
        q35ContinuousBatchingEnabled: Bool,
        q35PrefixKVCacheEnabled: Bool,
        lfm2ContinuousBatchingEnabled: Bool = false,
        lfm2PrefixKVCacheEnabled: Bool = false,
        inkling2PrefixKVCacheEnabled: Bool = false,
        nemoChonkPrefixKVCacheEnabled: Bool = false
    ) -> RuntimeControlPlaneCapabilities {
        let prefixKVCacheEnabled = gemma4PrefixKVCacheEnabled
            || q35PrefixKVCacheEnabled
            || lfm2PrefixKVCacheEnabled
            || inkling2PrefixKVCacheEnabled
            || nemoChonkPrefixKVCacheEnabled
        let continuousBatchingEnabled = gemma4ContinuousBatchingEnabled
            || lagunaContinuousBatchingEnabled
            || q35ContinuousBatchingEnabled
            || lfm2ContinuousBatchingEnabled
        return RuntimeControlPlaneCapabilities(
            requestAdmission: RuntimeCapabilityStatus(
                available: true,
                enabled: true,
                detail: "Fair FIFO request admission is active."
            ),
            chunkedPrefill: RuntimeCapabilityStatus(
                available: true,
                enabled: true,
                detail: "Gemma4, Laguna, Qwen-family, LFM2, Inkling 2, and native NemoChonk Metal models prefill long prompts in cancellable chunks."
            ),
            continuousBatching: RuntimeCapabilityStatus(
                available: true,
                enabled: continuousBatchingEnabled,
                detail: continuousBatchingEnabled
                    ? "Gemma4, Laguna, Qwen-family, and LFM2 decode rows are packed when typed cache state is compatible; Laguna, Qwen-family, and LFM2 rows may batch across decode positions."
                    : "Decode batching engages automatically when --max-active-requests is above 1; the per-engine MERERUN_*_CONTINUOUS_BATCHING flags override it."
            ),
            prefixKVReuse: RuntimeCapabilityStatus(
                available: true,
                enabled: prefixKVCacheEnabled,
                detail: prefixKVCacheEnabled
                    ? "In-memory prefix KV reuse is enabled for matching Gemma4, Qwen-family, LFM2, Inkling 2, or native NemoChonk Metal text token prefixes."
                    : "In-memory prefix KV reuse is disabled by " +
                        "the per-engine MERERUN_*_PREFIX_KV_CACHE flags."
            ),
            ssdKVCache: RuntimeCapabilityStatus(
                available: false,
                enabled: false,
                detail: "Unavailable until in-memory prefix reuse shows measured TTFT or throughput wins."
            )
        )
    }
}

struct RuntimeCapabilityStatus: Codable, Equatable, Sendable {
    let available: Bool
    let enabled: Bool
    let detail: String
}

struct RuntimeFutureStats: Codable, Equatable, Sendable {
    let available: Bool
    let detail: String

    static let notImplemented = RuntimeFutureStats(
        available: false,
        detail: "not implemented"
    )
}

struct RuntimeModelBenchmarkStats: Codable, Equatable, Sendable {
    let completedRequests: Int
    let failedRequests: Int
    let generatedTokens: Int
    let averageLoadSeconds: Double?
    let averagePrefillSeconds: Double?
    let averageDecodeSeconds: Double?
    let averageTotalSeconds: Double?
    let decodeTokensPerSecond: Double?
    /// Decode throughput over the most recent completions (rolling window of
    /// 10) — lifetime averages hide mid-flight regressions on long-running
    /// servers.
    let recentDecodeTokensPerSecond: Double?
    let lastCompletedAt: Date?
    var lastRequest: RuntimeRequestTimingSnapshot? = nil

    init(
        completedRequests: Int,
        failedRequests: Int,
        generatedTokens: Int,
        totalLoadSeconds: Double,
        totalPrefillSeconds: Double,
        totalDecodeSeconds: Double,
        recentDecodeTokens: Int = 0,
        recentDecodeSeconds: Double = 0,
        lastCompletedAt: Date?,
        lastRequest: RuntimeRequestTimingSnapshot? = nil
    ) {
        self.completedRequests = completedRequests
        self.failedRequests = failedRequests
        self.generatedTokens = generatedTokens
        self.averageLoadSeconds = Self.average(totalLoadSeconds, count: completedRequests)
        self.averagePrefillSeconds = Self.average(totalPrefillSeconds, count: completedRequests)
        self.averageDecodeSeconds = Self.average(totalDecodeSeconds, count: completedRequests)
        self.averageTotalSeconds = Self.average(
            totalLoadSeconds + totalPrefillSeconds + totalDecodeSeconds,
            count: completedRequests
        )
        self.decodeTokensPerSecond = totalDecodeSeconds > 0
            ? Double(generatedTokens) / totalDecodeSeconds
            : nil
        self.recentDecodeTokensPerSecond = recentDecodeSeconds > 0
            ? Double(recentDecodeTokens) / recentDecodeSeconds
            : nil
        self.lastCompletedAt = lastCompletedAt
        self.lastRequest = lastRequest
    }

    private static func average(_ value: Double, count: Int) -> Double? {
        guard count > 0 else { return nil }
        return value / Double(count)
    }
}

struct RuntimeRequestTimingSnapshot: Codable, Equatable, Sendable {
    let promptTokens: Int
    let generatedTokens: Int
    let loadSeconds: Double
    let prefillSeconds: Double
    let cacheConversionSeconds: Double?
    let decodeSeconds: Double
    let timeToFirstTokenSeconds: Double?
    let prefillTokensPerSecond: Double?
    let decodeTokensPerSecond: Double?
    let prefillKVCache: String?
    let decodeKVCache: String?

    init(response: ChatResponse) {
        let timing = response.timing
        promptTokens = response.promptTokens ?? 0
        generatedTokens = response.tokensGenerated
        loadSeconds = timing?.loadSeconds ?? 0
        prefillSeconds = timing?.prefillSeconds ?? 0
        cacheConversionSeconds = timing?.cacheConversionSeconds
        decodeSeconds = timing?.decodeSeconds ?? 0
        if let timing, let firstTokenSeconds = timing.firstTokenSeconds {
            timeToFirstTokenSeconds = timing.loadSeconds
                + timing.prefillSeconds
                + (timing.cacheConversionSeconds ?? 0)
                + firstTokenSeconds
        } else {
            timeToFirstTokenSeconds = nil
        }
        prefillTokensPerSecond = timing?.prefillTokensPerSecond
        decodeTokensPerSecond = timing?.decodeTokensPerSecond
        prefillKVCache = timing?.prefillKVCache
        decodeKVCache = timing?.decodeKVCache
    }
}

struct RuntimeBenchmarkStatsSummary: Codable, Equatable, Sendable {
    let available: Bool
    let detail: String
    let reportedModelCount: Int
    let completedRequests: Int
    let failedRequests: Int
    let generatedTokens: Int
    let averageLoadSeconds: Double?
    let averagePrefillSeconds: Double?
    let averageDecodeSeconds: Double?
    let averageTotalSeconds: Double?
    let decodeTokensPerSecond: Double?

    init(stats: [RuntimeModelBenchmarkStats]) {
        available = true
        detail = "Aggregated from completed native chat requests observed by this runtime pool."
        reportedModelCount = stats.count
        completedRequests = stats.reduce(0) { $0 + $1.completedRequests }
        failedRequests = stats.reduce(0) { $0 + $1.failedRequests }
        generatedTokens = stats.reduce(0) { $0 + $1.generatedTokens }

        let loadSeconds = stats.weightedTotal(\.averageLoadSeconds, count: \.completedRequests)
        let prefillSeconds = stats.weightedTotal(\.averagePrefillSeconds, count: \.completedRequests)
        let decodeSeconds = stats.weightedTotal(\.averageDecodeSeconds, count: \.completedRequests)
        let totalSeconds = stats.weightedTotal(\.averageTotalSeconds, count: \.completedRequests)
        averageLoadSeconds = Self.average(loadSeconds, count: completedRequests)
        averagePrefillSeconds = Self.average(prefillSeconds, count: completedRequests)
        averageDecodeSeconds = Self.average(decodeSeconds, count: completedRequests)
        averageTotalSeconds = Self.average(totalSeconds, count: completedRequests)
        decodeTokensPerSecond = decodeSeconds > 0 ? Double(generatedTokens) / decodeSeconds : nil
    }

    private static func average(_ value: Double, count: Int) -> Double? {
        guard count > 0 else { return nil }
        return value / Double(count)
    }
}

private extension Array where Element == RuntimeModelBenchmarkStats {
    func weightedTotal(
        _ value: KeyPath<RuntimeModelBenchmarkStats, Double?>,
        count: KeyPath<RuntimeModelBenchmarkStats, Int>
    ) -> Double {
        reduce(0) { partial, stats in
            guard let average = stats[keyPath: value] else { return partial }
            return partial + average * Double(stats[keyPath: count])
        }
    }
}

struct RuntimeCacheStatsSummary: Codable, Equatable, Sendable {
    let available: Bool
    let detail: String
    let prefixKVReuse: RuntimePrefixKVCacheSummary
    let decodeBatching: RuntimeDecodeBatchingSummary
    let ssdKVCache: RuntimeFutureStats

    static let empty = RuntimeCacheStatsSummary(
        prefixKVCaches: [],
        decodeBatchers: []
    )

    init(
        prefixKVCaches: [PrefixKVCacheStats],
        decodeBatchers: [RuntimeDecodeBatchingStats]
    ) {
        available = true
        detail = "Aggregated from loaded model runtime counters."
        prefixKVReuse = RuntimePrefixKVCacheSummary(stats: prefixKVCaches)
        decodeBatching = RuntimeDecodeBatchingSummary(stats: decodeBatchers)
        ssdKVCache = RuntimeFutureStats(
            available: false,
            detail: "Unavailable until in-memory prefix reuse shows measured TTFT or throughput wins."
        )
    }
}

struct RuntimePrefixKVCacheSummary: Codable, Equatable, Sendable {
    let reportedModelCount: Int
    let enabledModelCount: Int
    let entries: Int
    let maxEntries: Int
    let hits: Int
    let misses: Int
    let storedPrefixes: Int
    let reusedTokens: Int
    let storedTokens: Int

    init(stats: [PrefixKVCacheStats]) {
        reportedModelCount = stats.count
        enabledModelCount = stats.filter(\.enabled).count
        entries = stats.reduce(0) { $0 + $1.entries }
        maxEntries = stats.reduce(0) { $0 + $1.maxEntries }
        hits = stats.reduce(0) { $0 + $1.hits }
        misses = stats.reduce(0) { $0 + $1.misses }
        storedPrefixes = stats.reduce(0) { $0 + $1.storedPrefixes }
        reusedTokens = stats.reduce(0) { $0 + $1.reusedTokens }
        storedTokens = stats.reduce(0) { $0 + $1.storedTokens }
    }
}

struct RuntimeDecodeBatchingSummary: Codable, Equatable, Sendable {
    let reportedModelCount: Int
    let enabledModelCount: Int
    let activeRows: Int
    let queuedRows: Int
    let batchedDecodeSteps: Int
    let samePositionBatchedSteps: Int
    let variablePositionBatchedSteps: Int
    let singleDecodeSteps: Int
    let totalBatchedRows: Int
    let maxBatchSize: Int

    init(stats: [RuntimeDecodeBatchingStats]) {
        reportedModelCount = stats.count
        enabledModelCount = stats.filter(\.enabled).count
        activeRows = stats.reduce(0) { $0 + $1.activeRows }
        queuedRows = stats.reduce(0) { $0 + $1.queuedRows }
        batchedDecodeSteps = stats.reduce(0) { $0 + $1.batchedDecodeSteps }
        samePositionBatchedSteps = stats.reduce(0) { $0 + $1.samePositionBatchedSteps }
        variablePositionBatchedSteps = stats.reduce(0) { $0 + $1.variablePositionBatchedSteps }
        singleDecodeSteps = stats.reduce(0) { $0 + $1.singleDecodeSteps }
        totalBatchedRows = stats.reduce(0) { $0 + $1.totalBatchedRows }
        maxBatchSize = stats.map(\.maxBatchSize).max() ?? 0
    }
}

struct RuntimeMemorySnapshot: Codable, Equatable, Sendable {
    let physicalBytes: UInt64
    let residentBytes: UInt64?
    let currentBytes: UInt64?
    let availableBytes: UInt64?
    let ceilingBytes: UInt64?
    let softLimitBytes: UInt64?
    let hardLimitBytes: UInt64?
    let activeRequests: Int
    let activeModelCount: Int
    let guardTier: RuntimeMemoryGuardTier
    let pressure: String

    init(
        physicalBytes: UInt64,
        residentBytes: UInt64? = nil,
        currentBytes: UInt64? = nil,
        availableBytes: UInt64? = nil,
        ceilingBytes: UInt64? = nil,
        softLimitBytes: UInt64? = nil,
        hardLimitBytes: UInt64? = nil,
        activeRequests: Int,
        activeModelCount: Int,
        guardTier: RuntimeMemoryGuardTier = .balanced,
        pressure: String
    ) {
        self.physicalBytes = physicalBytes
        self.residentBytes = residentBytes
        self.currentBytes = currentBytes
        self.availableBytes = availableBytes
        self.ceilingBytes = ceilingBytes
        self.softLimitBytes = softLimitBytes
        self.hardLimitBytes = hardLimitBytes
        self.activeRequests = activeRequests
        self.activeModelCount = activeModelCount
        self.guardTier = guardTier
        self.pressure = pressure
    }

    enum CodingKeys: String, CodingKey {
        case physicalBytes
        case residentBytes
        case currentBytes
        case availableBytes
        case ceilingBytes
        case softLimitBytes
        case hardLimitBytes
        case activeRequests
        case activeModelCount
        case guardTier
        case pressure
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        physicalBytes = try container.decode(UInt64.self, forKey: .physicalBytes)
        residentBytes = try container.decodeIfPresent(UInt64.self, forKey: .residentBytes)
        currentBytes = try container.decodeIfPresent(UInt64.self, forKey: .currentBytes)
        availableBytes = try container.decodeIfPresent(UInt64.self, forKey: .availableBytes)
        ceilingBytes = try container.decodeIfPresent(UInt64.self, forKey: .ceilingBytes)
        softLimitBytes = try container.decodeIfPresent(UInt64.self, forKey: .softLimitBytes)
        hardLimitBytes = try container.decodeIfPresent(UInt64.self, forKey: .hardLimitBytes)
        activeRequests = try container.decode(Int.self, forKey: .activeRequests)
        activeModelCount = try container.decode(Int.self, forKey: .activeModelCount)
        guardTier = try container.decodeIfPresent(RuntimeMemoryGuardTier.self, forKey: .guardTier) ?? .balanced
        pressure = try container.decode(String.self, forKey: .pressure)
    }
}

struct RuntimeModelPoolEntrySnapshot: Codable, Equatable, Sendable {
    let id: String
    let category: String
    let engine: RuntimeServingEngine
    let installPath: String?
    let loaded: Bool
    /// `loaded` remains the compatibility field for resident model objects.
    /// `ready` distinguishes a resident still preparing from one that can
    /// serve requests. Optional decoding preserves older status payloads.
    var ready: Bool? = nil
    let activeRequests: Int
    let lastAccess: Date?
    let lastError: String?
    let pinned: Bool
    let alias: String?
    let ttlSeconds: Int?
    let maxContextTokens: Int?
    let maxTokens: Int?
    let temperature: Double?
    let topP: Double?
    let minP: Double?
    let engineOverride: RuntimeServingEngine?
    let kvCacheMode: RuntimeKVCacheMode?
    let prefixKVCache: PrefixKVCacheStats?
    let continuousBatching: RuntimeDecodeBatchingStats?
    let mtp: Gemma4MTPStats?
    let benchmarkStats: RuntimeModelBenchmarkStats?
    /// Startup load and optional graph-warmup timing. Older servers omit it.
    var startupTiming: RuntimeModelStartupTiming? = nil
}

struct RuntimeModelStartupTiming: Codable, Equatable, Sendable {
    let loadSeconds: Double
    let warmupSeconds: Double?
    let warmupPrefillSeconds: Double?
    let warmupDecodeSeconds: Double?
    let warmupTimeToFirstTokenSeconds: Double?
    let graphCompilationAccounting: String?
    let completedAt: Date
}

struct RuntimeChatPlan: Sendable {
    let lease: any RuntimeChatModelLease
    let request: ChatRequest
    let modelID: String
    let engine: RuntimeServingEngine
    let includeUsage: Bool
    let scope: APIModelScope
}

enum RuntimeModelPoolError: LocalizedError, Equatable {
    case unknownModel(String)
    case unsupportedModel(String)
    case modelNotInstalled(String)
    case incompatibleEngine(String)
    case unloadConflict(String, activeRequests: Int)
    case invalidSettings(String)
    case rawProxyUnavailable(String)

    var errorDescription: String? {
        switch self {
        case .unknownModel(let id):
            return "Unknown model '\(id)'. Use a configured alias or a managed model id."
        case .unsupportedModel(let id):
            return "Model '\(id)' is not supported by `mere.run api serve`."
        case .modelNotInstalled(let id):
            return "Model '\(id)' is not installed. Run `\(CLICommandDisplay.modelPullCommand(for: id))` first."
        case .incompatibleEngine(let detail):
            return detail
        case .unloadConflict(let id, let activeRequests):
            return "Model '\(id)' has \(activeRequests) active request(s); unload it after they finish."
        case .invalidSettings(let detail):
            return detail
        case .rawProxyUnavailable(let id):
            return "Model '\(id)' is not backed by a raw OpenAI proxy."
        }
    }
}

actor RuntimeModelPool {
    private struct MutableState {
        var lastAccess: Date?
        var lastError: String?
        var completedRequests = 0
        var failedRequests = 0
        var generatedTokens = 0
        var totalLoadSeconds: Double = 0
        var totalPrefillSeconds: Double = 0
        var totalDecodeSeconds: Double = 0
        var recentDecodeSamples: [(tokens: Int, seconds: Double)] = []
        var lastCompletedAt: Date?
        var startupTiming: RuntimeModelStartupTiming?
        var lastRequestTiming: RuntimeRequestTimingSnapshot?

        var benchmarkStats: RuntimeModelBenchmarkStats {
            RuntimeModelBenchmarkStats(
                completedRequests: completedRequests,
                failedRequests: failedRequests,
                generatedTokens: generatedTokens,
                totalLoadSeconds: totalLoadSeconds,
                totalPrefillSeconds: totalPrefillSeconds,
                totalDecodeSeconds: totalDecodeSeconds,
                recentDecodeTokens: recentDecodeSamples.reduce(0) { $0 + $1.tokens },
                recentDecodeSeconds: recentDecodeSamples.reduce(0) { $0 + $1.seconds },
                lastCompletedAt: lastCompletedAt,
                lastRequest: lastRequestTiming
            )
        }
    }

    private struct ResolvedModel: Sendable {
        let id: String
        let category: String
        let engine: RuntimeServingEngine
        let installPath: String?
        let settings: RuntimeModelSettings
        let spec: ManagedModelSpec?

        var apiProfile: ManagedModelAPIProfile {
            spec?.apiProfile ?? .runtimeFallback(for: engine)
        }

        var openAICompatibility: APIEngineCapabilities {
            .catalog(apiProfile)
        }
    }

    private let defaultModelID: String
    private let defaultEngine: RuntimeServingEngine
    private let startupModelPath: String?
    private let settingsStore: RuntimeModelSettingsStore
    private let gemma4KVCacheQuantization: Gemma4KVCacheQuantization
    private let gemma4PrefixKVCacheEnabled: Bool
    private let gemma4ContinuousBatchingEnabled: Bool
    private let supportsAcousticProjector: Bool
    private let lagunaContinuousBatchingEnabled: Bool
    private let q35PrefixKVCacheEnabled: Bool
    private let q35ContinuousBatchingEnabled: Bool
    private let defaultQwenLoRA: LoRA?
    private let lfm2PrefixKVCacheEnabled: Bool
    private let lfm2ContinuousBatchingEnabled: Bool
    private let inkling2PrefixKVCacheEnabled: Bool
    private let nemoChonkPrefixKVCacheEnabled: Bool
    private let currentDate: @Sendable () -> Date
    private let currentMemorySample: @Sendable () -> RuntimeMemorySample
    private let memoryPressurePolicy: RuntimeMemoryPressurePolicy
    private let ensureMLXAvailable: @Sendable () throws -> Void
    private let prepareLoadedModel: @Sendable (RuntimeLoadedModel) async throws -> Void
    private let clearMLXCache: @Sendable () -> Void

    private let residency: ResidentRuntimeCache<String, RuntimeLoadedModel>
    private let installedModels: RuntimeInstalledModelsCache
    private var states: [String: MutableState] = [:]

    init(
        defaultModelID: String,
        defaultEngine: RuntimeServingEngine,
        startupModelPath: String?,
        fallbackLoraPath: String? = nil,
        settingsStore: RuntimeModelSettingsStore = RuntimeModelSettingsStore(),
        gemma4KVCacheQuantization: Gemma4KVCacheQuantization = Gemma4KVCacheQuantization(),
        gemma4PrefixKVCacheEnabled: Bool = MereRunEnvironmentSwitch.isEnabled("MERERUN_GEMMA4_PREFIX_KV_CACHE", default: true),
        gemma4ContinuousBatchingEnabled: Bool = MereRunEnvironmentSwitch.isEnabled("MERERUN_GEMMA4_CONTINUOUS_BATCHING", default: false),
        supportsAcousticProjector: Bool = false,
        lagunaContinuousBatchingEnabled: Bool =
            MereRunEnvironmentSwitch.isEnabled("MERERUN_LAGUNA_CONTINUOUS_BATCHING", default: false),
        q35PrefixKVCacheEnabled: Bool = MereRunEnvironmentSwitch.isEnabled("MERERUN_Q35_PREFIX_KV_CACHE", default: true),
        q35ContinuousBatchingEnabled: Bool = MereRunEnvironmentSwitch.isEnabled("MERERUN_Q35_CONTINUOUS_BATCHING", default: false),
        lfm2PrefixKVCacheEnabled: Bool = MereRunEnvironmentSwitch.isEnabled("MERERUN_LFM2_PREFIX_KV_CACHE", default: true),
        lfm2ContinuousBatchingEnabled: Bool =
            MereRunEnvironmentSwitch.isEnabled("MERERUN_LFM2_CONTINUOUS_BATCHING", default: false),
        inkling2PrefixKVCacheEnabled: Bool = MereRunEnvironmentSwitch.isEnabled("MERERUN_INKLING2_PREFIX_KV_CACHE", default: true),
        nemoChonkPrefixKVCacheEnabled: Bool = MereRunEnvironmentSwitch.isEnabled("MERERUN_NEMOCHONK_PREFIX_KV_CACHE", default: true),
        currentDate: @escaping @Sendable () -> Date = { Date() },
        currentMemorySample: @escaping @Sendable () -> RuntimeMemorySample = { RuntimeMemorySample.current() },
        memoryPressurePolicy: RuntimeMemoryPressurePolicy = .default,
        ensureMLXAvailable: @escaping @Sendable () throws -> Void = {
            try MLXBundleSupport.ensureAvailable(quiet: true)
        },
        prepareLoadedModel: @escaping @Sendable (RuntimeLoadedModel) async throws -> Void = { loaded in
            try await loaded.prepare { progress in
                CLIStderr.write("[\(progress.stage.rawValue)] \(progress.message ?? "")\n")
            }
        },
        unloadLoadedModel: @escaping @Sendable (RuntimeLoadedModel) async -> Void = { loaded in
            await loaded.unload()
        },
        clearMLXCache: @escaping @Sendable () -> Void = {
            Memory.clearCache()
        },
        installedModels: RuntimeInstalledModelsCache = RuntimeInstalledModelsCache()
    ) {
        self.defaultModelID = defaultModelID
        self.defaultEngine = defaultEngine
        self.startupModelPath = startupModelPath
        self.defaultQwenLoRA = defaultEngine.isCompatible(with: .textChatQ35)
            ? fallbackLoraPath.map { .local(path: $0, scale: 1) }
            : nil
        self.settingsStore = settingsStore
        self.gemma4KVCacheQuantization = gemma4KVCacheQuantization
        self.gemma4PrefixKVCacheEnabled = gemma4PrefixKVCacheEnabled
        self.gemma4ContinuousBatchingEnabled = gemma4ContinuousBatchingEnabled
        self.supportsAcousticProjector = supportsAcousticProjector
        self.lagunaContinuousBatchingEnabled = lagunaContinuousBatchingEnabled
        self.q35PrefixKVCacheEnabled = q35PrefixKVCacheEnabled
        self.q35ContinuousBatchingEnabled = q35ContinuousBatchingEnabled
        self.lfm2PrefixKVCacheEnabled = lfm2PrefixKVCacheEnabled
        self.lfm2ContinuousBatchingEnabled = lfm2ContinuousBatchingEnabled
        self.inkling2PrefixKVCacheEnabled = inkling2PrefixKVCacheEnabled
        self.nemoChonkPrefixKVCacheEnabled = nemoChonkPrefixKVCacheEnabled
        self.currentDate = currentDate
        self.currentMemorySample = currentMemorySample
        self.memoryPressurePolicy = memoryPressurePolicy
        self.ensureMLXAvailable = ensureMLXAvailable
        self.prepareLoadedModel = prepareLoadedModel
        self.residency = ResidentRuntimeCache(currentDate: currentDate, unload: unloadLoadedModel)
        self.clearMLXCache = clearMLXCache
        self.installedModels = installedModels
    }

    func preloadDefault(warmup: Bool = false) async throws {
        let resolved = try resolveModel(defaultModelID)
        let loadStart = currentDate()
        let lease = try await acquireResident(resolved)
        try await withResidentRuntimeLease(using: lease) { loaded in
            let loadSeconds = currentDate().timeIntervalSince(loadStart)
            var startupTiming = RuntimeModelStartupTiming(
                loadSeconds: loadSeconds,
                warmupSeconds: nil,
                warmupPrefillSeconds: nil,
                warmupDecodeSeconds: nil,
                warmupTimeToFirstTokenSeconds: nil,
                graphCompilationAccounting: nil,
                completedAt: currentDate()
            )
            if warmup, Self.shouldWarmDefaultModel(modelID: resolved.id, engine: resolved.engine) {
                let isQwen4Exp = Self.isQwen4ExpWarmupModel(resolved.id)
                let isDiffusionGemma = resolved.engine == .textChatDiffusionGemma
                let isGlimmer = resolved.engine == .textChatMuseGlimmer
                let warmupStart = currentDate()
                let response = try await loaded.chat(
                    ChatRequest(
                        messages: [ChatMessage(
                            role: .user,
                            content: isQwen4Exp
                                ? "Reply with the numbers 1 through 8 separated by spaces and nothing else."
                                : "Reply with ready."
                        )],
                        maxTokens: isQwen4Exp ? 8 : 1,
                        temperature: 0,
                        topP: 1,
                        seed: isDiffusionGemma ? 0 : nil,
                        showThinking: false
                    ),
                    progressHandler: nil
                )
                let timing = response.timing
                startupTiming = RuntimeModelStartupTiming(
                    loadSeconds: loadSeconds,
                    warmupSeconds: currentDate().timeIntervalSince(warmupStart),
                    warmupPrefillSeconds: timing?.prefillSeconds,
                    warmupDecodeSeconds: timing?.decodeSeconds,
                    warmupTimeToFirstTokenSeconds: timing.map(Self.timeToFirstToken),
                    graphCompilationAccounting: isGlimmer ? "included_in_warmup_load" : (
                        isQwen4Exp || isDiffusionGemma ? "included_in_warmup_prefill_and_decode" : "included_in_warmup_prefill"
                    ),
                    completedAt: currentDate()
                )
            }
            var state = state(for: resolved.id)
            state.startupTiming = startupTiming
            states[resolved.id] = state
        }
    }

    static func shouldWarmDefaultModel(
        modelID: String,
        engine: RuntimeServingEngine
    ) -> Bool {
        if engine == .textChatMuseGlimmer { return true }
        if engine == .textChatDiffusionGemma,
           modelID == DiffusionGemmaResources.modelID {
            return true
        }
        if engine == .textChatGemma4,
           Gemma4Resources.usesTurboDefaults(modelSpec: modelID) {
            return true
        }
        return engine.isCompatible(with: .textChatQ35)
            && isQwen4ExpWarmupModel(modelID)
    }

    private static func isQwen4ExpWarmupModel(_ modelID: String) -> Bool {
        modelID == Q35Resources.q38FlashNextMixedModelId
            || modelID == Q35Resources.q38FlashNext3BitModelId
            || modelID == Q35Resources.q38FlashNext3BitNativePLEModelId
            || modelID == Q35Resources.q38FlashNext4BitModelId
    }

    private static func timeToFirstToken(_ timing: ChatTiming) -> Double {
        timing.loadSeconds
            + timing.prefillSeconds
            + (timing.cacheConversionSeconds ?? 0)
            + (timing.firstTokenSeconds ?? 0)
    }

    func messagesCapabilities(for modelIDs: [String]) throws -> [String: MessagesCapabilities] {
        try Dictionary(uniqueKeysWithValues: modelIDs.map { id in
            let resolved = try resolveModel(id, requireInstalled: false)
            return (id, MessagesCapabilities.adapter(resolved.engine, profile: resolved.apiProfile))
        })
    }

    func modelsResponse(
        installedModelIDs: Set<String>,
        serverContextSize: Int = 32_768,
        createdAt: Date = Date()
    ) throws -> OpenAIModelsResponse {
        let models = try listedOpenAIModelIDs(installedModelIDs: installedModelIDs).map { listedID in
            let resolved = try resolveModel(listedID, requireInstalled: false)
            let profile = resolved.apiProfile
            let configuredContextWindow = resolved.settings.maxContextTokens ?? serverContextSize
            let contextWindow = min(
                profile.contextWindow ?? configuredContextWindow,
                configuredContextWindow
            )
            let catalogOutputLimit = profile.maximumOutputTokens ?? contextWindow
            let configuredOutputLimit = resolved.settings.maxTokens ?? catalogOutputLimit
            let maximumOutputTokens = min(
                min(catalogOutputLimit, configuredOutputLimit),
                contextWindow
            )
            let name = resolved.spec?.upstreamRepoId ?? resolved.id
            return APIServerContract.chatModel(
                id: listedID,
                name: name,
                profile: profile,
                contextWindow: contextWindow,
                maximumOutputTokens: maximumOutputTokens,
                createdAt: createdAt
            )
        }
        return OpenAIModelsResponse(object: "list", data: models)
    }

    func status() async -> RuntimeModelPoolStatus {
        await status(admission: nil, sidecars: nil)
    }

    func status(
        admission: RuntimeRequestAdmissionSnapshot?,
        sidecars: RuntimeSidecarPoolStatus? = nil
    ) async -> RuntimeModelPoolStatus {
        await evictIdleModels()
        let memorySample = currentMemorySample()
        let memoryLimits = memoryPressurePolicy.limits(for: memorySample)
        let settings = (try? settingsStore.load())?.models ?? [:]
        let installed = await installedModels.models()
        var ids = Set<String>(installed.installPaths.keys)
        let residents = await residency.snapshots()
        ids.formUnion(residents.keys)
        ids.formUnion(states.keys)
        ids.insert(defaultModelID)
        ids.formUnion(settings.keys)
        var prefixStats: [String: PrefixKVCacheStats] = [:]
        var batchingStats: [String: RuntimeDecodeBatchingStats] = [:]
        var mtpStats: [String: Gemma4MTPStats] = [:]
        for (id, resident) in residents {
            let loaded = resident.value
            // Generator actors can spend tens of seconds inside one evaluated
            // prefill chunk. Keep the control plane responsive while a model
            // is active; its cached counters return on the next idle status poll.
            guard resident.activeRequests == 0 else { continue }
            if let stats = await loaded.prefixKVCacheStats() {
                prefixStats[id] = stats
            }
            if let stats = await loaded.continuousBatchingStats() {
                batchingStats[id] = stats
            }
            if let stats = await loaded.mtpStats() {
                mtpStats[id] = stats
            }
        }
        let snapshots: [RuntimeModelPoolEntrySnapshot] = ids.sorted().compactMap { id in
            snapshot(
                for: id,
                resident: residents[id],
                settings: settings,
                installPaths: installed.installPaths,
                prefixKVCache: prefixStats[id],
                continuousBatching: batchingStats[id],
                mtp: mtpStats[id]
            )
        }
        let activeRequests = snapshots.reduce(0) { $0 + $1.activeRequests }
            + (sidecars?.activeRequests ?? 0)
        let loadedCount = snapshots.filter { $0.loaded }.count
            + (sidecars?.loadedCount ?? 0)
        // Served to API clients, so local paths and free-form strings are redacted.
        let environmentAudit = MereRunEnvironmentRegistry.redactingFreeformValues(CLIEnvironmentGate.audit())
        return RuntimeModelPoolStatus(
            object: "runtime.status",
            defaultModel: defaultModelID,
            settingsPath: settingsStore.url.path,
            activeRequests: activeRequests,
            admission: admission,
            capabilities: .current(
                gemma4PrefixKVCacheEnabled: gemma4PrefixKVCacheEnabled,
                gemma4ContinuousBatchingEnabled: gemma4ContinuousBatchingEnabled,
                lagunaContinuousBatchingEnabled: lagunaContinuousBatchingEnabled,
                q35ContinuousBatchingEnabled: q35ContinuousBatchingEnabled,
                q35PrefixKVCacheEnabled: q35PrefixKVCacheEnabled,
                lfm2ContinuousBatchingEnabled: lfm2ContinuousBatchingEnabled,
                lfm2PrefixKVCacheEnabled: lfm2PrefixKVCacheEnabled,
                inkling2PrefixKVCacheEnabled: inkling2PrefixKVCacheEnabled,
                nemoChonkPrefixKVCacheEnabled: nemoChonkPrefixKVCacheEnabled
            ),
            memory: RuntimeMemorySnapshot(
                physicalBytes: memorySample.physicalBytes,
                residentBytes: memorySample.residentBytes,
                currentBytes: memoryPressurePolicy.currentBytes(for: memorySample),
                availableBytes: memorySample.availableBytes,
                ceilingBytes: memoryLimits?.ceiling,
                softLimitBytes: memoryLimits?.soft,
                hardLimitBytes: memoryLimits?.hard,
                activeRequests: activeRequests,
                activeModelCount: loadedCount,
                guardTier: memoryPressurePolicy.tier,
                pressure: memoryPressurePolicy.pressure(for: memorySample).rawValue
            ),
            models: snapshots,
            cacheStats: RuntimeCacheStatsSummary(
                prefixKVCaches: Array(prefixStats.values),
                decodeBatchers: Array(batchingStats.values)
            ),
            benchmarkStats: RuntimeBenchmarkStatsSummary(
                stats: snapshots.compactMap { $0.benchmarkStats }.filter {
                    $0.completedRequests > 0 || $0.failedRequests > 0
                }
            ),
            sidecars: sidecars,
            modelLocationIssues: installed.locationIssues,
            environment: environmentAudit.isEmpty ? nil : environmentAudit
        )
    }

    func loadModel(idOrAlias: String) async throws -> RuntimeModelPoolEntrySnapshot {
        let resolved = try resolveModel(idOrAlias)
        await evictIdleModels(excluding: [resolved.id])
        let lease = try await acquireResident(resolved)
        await lease.release()
        touch(id: resolved.id, error: nil)
        return try await snapshot(idOrAlias: resolved.id)
    }

    func unloadModel(idOrAlias: String) async throws -> RuntimeModelPoolEntrySnapshot {
        let resolved = try resolveModel(idOrAlias)
        do {
            try await residency.unload(key: resolved.id)
        } catch ResidentRuntimeError.activeLeases(let count) {
            throw RuntimeModelPoolError.unloadConflict(resolved.id, activeRequests: count)
        }
        touch(id: resolved.id, error: nil)
        return try await snapshot(idOrAlias: resolved.id)
    }

    func settings(idOrAlias: String) async throws -> RuntimeModelSettings {
        await evictIdleModels()
        let resolved = try resolveModel(idOrAlias)
        return resolved.settings
    }

    func updateSettings(idOrAlias: String, settings: RuntimeModelSettings) async throws -> RuntimeModelSettings {
        let resolved = try resolveModel(idOrAlias, requireInstalled: false)
        guard let spec = resolved.spec else {
            throw RuntimeModelPoolError.invalidSettings("Runtime settings require a managed catalog model id.")
        }
        do {
            try settingsStore.writeSettings(settings, for: spec.id)
            await evictIdleModels()
            return try settingsStore.settings(for: spec.id)
        } catch {
            throw RuntimeModelPoolError.invalidSettings(error.localizedDescription)
        }
    }

    func currentMemoryPressure() -> RuntimeMemoryPressureLevel {
        memoryPressurePolicy.pressure(for: currentMemorySample())
    }

    /// Releases idle text runtimes one at a time, sampling pressure again
    /// after every unload. Sidecar admission uses `preserveDefault: false`
    /// before considering its own residents: an idle startup model is cheaper
    /// to reload than keeping its full footprint beside a large media model.
    @discardableResult
    func relieveMemoryPressure(
        excluding excludedIDs: Set<String> = [],
        preserveDefault: Bool = true
    ) async -> [String] {
        var protectedIDs = excludedIDs
        if preserveDefault {
            protectedIDs.insert(defaultModelID)
        }
        var evicted: [String] = []
        var clearedReusableBuffers = false
        while true {
            let pressure = memoryPressurePolicy.pressure(for: currentMemorySample())
            switch pressure {
            case .disabled, .unknown, .nominal:
                return evicted.sorted()
            case .elevated, .critical:
                break
            }
            if !clearedReusableBuffers {
                clearMLXCache()
                clearedReusableBuffers = true
                await Task.yield()
                continue
            }
            guard let id = await evictOldestIdleUnpinnedModel(excluding: protectedIDs) else {
                return evicted.sorted()
            }
            evicted.append(id)
            await Task.yield()
        }
    }

    /// Proactively releases one least-recently-used idle, unpinned text
    /// resident for a cold sidecar whose projected load exceeds the memory
    /// guard. The caller re-samples after each eviction, preserving every warm
    /// model that is not needed for headroom.
    @discardableResult
    func releaseOneIdleModelForSidecarLoad(
        excluding excludedIDs: Set<String> = []
    ) async -> String? {
        await evictOldestIdleUnpinnedModel(excluding: excludedIDs)
    }

    func makeChatPlan(
        for openAIRequest: OpenAIChatRequest,
        fallbackLoraPath: String?,
        serverContextSize: Int
    ) async throws -> RuntimeChatPlan {
        try await makeChatPlan(
            for: .openAI(openAIRequest), fallbackLoraPath: fallbackLoraPath,
            serverContextSize: serverContextSize
        )
    }

    func makeChatPlan(
        for input: RuntimeChatRequest,
        fallbackLoraPath: String?,
        serverContextSize: Int
    ) async throws -> RuntimeChatPlan {
        let resolved = try resolveModel(input.model)
        await evictIdleModels(excluding: [resolved.id])
        let prepared = try input.prepare(RuntimeChatConfiguration(
            modelID: resolved.id, engine: resolved.engine, settings: resolved.settings,
            profile: resolved.apiProfile,
            contextSize: resolved.settings.maxContextTokens ?? serverContextSize,
            fallbackLoraPath: defaultQwenLoRA == nil || resolved.id == defaultModelID ? fallbackLoraPath : nil,
            supportsAcousticProjector: supportsAcousticProjector
        ))
        var chatRequest = prepared.request
        chatRequest.kvCacheMode = resolved.settings.kvCacheMode
        let residentLease = try await acquireResident(resolved)
        retainLease(id: resolved.id)
        let lease = RuntimeModelLease(
            modelID: resolved.id,
            engine: resolved.engine,
            residentLease: residentLease,
            pool: self
        )
        return RuntimeChatPlan(
            lease: lease,
            request: chatRequest,
            modelID: resolved.id,
            engine: resolved.engine,
            includeUsage: prepared.includeUsage,
            scope: prepared.scope
        )
    }

    fileprivate func releaseLease(modelID: String) {
        var state = state(for: modelID)
        state.lastAccess = currentDate()
        states[modelID] = state
    }

    fileprivate func recordChatCompletion(modelID: String, response: ChatResponse) {
        var state = state(for: modelID)
        state.completedRequests += 1
        state.generatedTokens += response.tokensGenerated
        if let timing = response.timing {
            state.totalLoadSeconds += timing.loadSeconds
            state.totalPrefillSeconds += timing.prefillSeconds
            state.totalDecodeSeconds += timing.decodeSeconds
            state.recentDecodeSamples.append((tokens: response.tokensGenerated, seconds: timing.decodeSeconds))
            if state.recentDecodeSamples.count > 10 {
                state.recentDecodeSamples.removeFirst(state.recentDecodeSamples.count - 10)
            }
        }
        state.lastCompletedAt = currentDate()
        state.lastRequestTiming = RuntimeRequestTimingSnapshot(response: response)
        state.lastError = nil
        states[modelID] = state
    }

    fileprivate func recordChatFailure(modelID: String, error: Error) {
        var state = state(for: modelID)
        state.failedRequests += 1
        state.lastError = error.localizedDescription
        states[modelID] = state
    }

    @discardableResult
    func evictIdleModels(
        now: Date? = nil,
        memorySample: RuntimeMemorySample? = nil,
        excluding excludedIDs: Set<String> = []
    ) async -> [String] {
        let expired = await evictExpiredIdleModels(now: now, excluding: excludedIDs)
        let lru = await evictIdleModelsForMemoryPressure(sample: memorySample, excluding: excludedIDs)
        return Array(Set(expired + lru)).sorted()
    }

    @discardableResult
    func evictExpiredIdleModels(
        now: Date? = nil,
        excluding excludedIDs: Set<String> = []
    ) async -> [String] {
        let referenceDate = now ?? currentDate()
        let settings = (try? settingsStore.load())?.models ?? [:]
        let residents = await residency.snapshots()
        let expired = RuntimeEvictionPlanner.expired(
            evictionCandidates(residents: residents, settings: settings),
            now: referenceDate, excluding: excludedIDs
        )
        var evicted: [String] = []
        for id in expired {
            guard let resident = residents[id] else { continue }
            if await residency.evictIfIdle(
                key: id, generation: resident.generation, accessGeneration: resident.accessGeneration
            ) {
                evicted.append(id)
            }
        }

        return evicted.sorted()
    }

    @discardableResult
    func evictIdleModelsForMemoryPressure(
        sample: RuntimeMemorySample? = nil,
        excluding excludedIDs: Set<String> = []
    ) async -> [String] {
        var memorySample = sample ?? currentMemorySample()
        var pressure = memoryPressurePolicy.pressure(for: memorySample)
        if pressure == .elevated || pressure == .critical {
            clearMLXCache()
            if sample == nil {
                memorySample = currentMemorySample()
                pressure = memoryPressurePolicy.pressure(for: memorySample)
            }
        }
        let settings = (try? settingsStore.load())?.models ?? [:]
        let residents = await residency.snapshots()
        let candidates = RuntimeEvictionPlanner.memoryPressure(
            evictionCandidates(residents: residents, settings: settings),
            pressure: pressure, excluding: excludedIDs.union([defaultModelID])
        )
        var evicted: [String] = []
        for id in candidates {
            guard let resident = residents[id] else { continue }
            if await residency.evictIfIdle(
                key: id, generation: resident.generation, accessGeneration: resident.accessGeneration
            ) {
                evicted.append(id)
            }
        }
        return evicted.sorted()
    }

    private func evictOldestIdleUnpinnedModel(excluding excludedIDs: Set<String>) async -> String? {
        let settings = (try? settingsStore.load())?.models ?? [:]
        let residents = await residency.snapshots()
        let candidates = RuntimeEvictionPlanner.memoryPressure(
            evictionCandidates(residents: residents, settings: settings),
            pressure: .elevated, excluding: excludedIDs
        )
        guard let id = candidates.first, let resident = residents[id],
              await residency.evictIfIdle(
                key: id, generation: resident.generation, accessGeneration: resident.accessGeneration
              ) else { return nil }
        return id
    }

    private func evictionCandidates(
        residents: [String: ResidentRuntimeSnapshot<RuntimeLoadedModel>],
        settings: [String: RuntimeModelSettings]
    ) -> [RuntimeEvictionCandidate<String>] {
        residents.map { id, resident in
            let policy = settings[id] ?? RuntimeModelSettings()
            return RuntimeEvictionCandidate(
                key: id, sortKey: id, loaded: true, ready: resident.ready,
                lastAccess: resident.lastAccess, activeRequests: resident.activeRequests,
                queuedRequests: resident.waitingRequests, pinned: policy.pinned, ttlSeconds: policy.ttlSeconds
            )
        }
    }

    private func acquireResident(_ resolved: ResolvedModel) async throws -> ResidentRuntimeLease<String, RuntimeLoadedModel> {
        let ensureAvailable = ensureMLXAvailable
        do {
            let lease = try await residency.acquire(
                for: resolved.id,
                make: {
                    try ensureAvailable()
                    return self.makeLoadedModel(for: resolved)
                },
                prepare: prepareLoadedModel
            )
            touch(id: resolved.id, error: nil)
            return lease
        } catch {
            if !(error is CancellationError) { touch(id: resolved.id, error: error.localizedDescription) }
            throw error
        }
    }

    private nonisolated func makeLoadedModel(for resolved: ResolvedModel) -> RuntimeLoadedModel {
        let prefixCache: Bool?
        let batching: Bool?
        switch resolved.engine.known {
        case .textChatGemma4:
            prefixCache = gemma4PrefixKVCacheEnabled
            batching = gemma4ContinuousBatchingEnabled
        case .textChatLaguna:
            prefixCache = nil
            batching = lagunaContinuousBatchingEnabled
        case .textChatQ35, .textChatQ36:
            prefixCache = q35PrefixKVCacheEnabled
            batching = q35ContinuousBatchingEnabled
        case .textChatLFM2:
            prefixCache = lfm2PrefixKVCacheEnabled
            batching = lfm2ContinuousBatchingEnabled
        case .textChatInkling2:
            prefixCache = inkling2PrefixKVCacheEnabled
            batching = nil
        case .textChatNemoChonk:
            prefixCache = nemoChonkPrefixKVCacheEnabled
            batching = nil
        case .textCode, .textChatKlein, .textChatDiffusionGemma, .textChatDeepseekV4Flash,
             .textChatMuseGlimmer, .textChatNemotronH, .textChatNemotronOmni, .textChatFlint, .textChatKolibri, .textChatLFM3:
            prefixCache = nil
            batching = nil
        }
        return NativeChatRuntime.make(
            engine: resolved.engine, modelID: resolved.id, modelPath: resolved.installPath,
            gemma4KVCacheQuantization: gemma4KVCacheQuantization,
            prefixKVCacheEnabled: prefixCache, continuousBatchingEnabled: batching,
            defaultQwenLoRA: resolved.id == defaultModelID ? defaultQwenLoRA : nil
        )
    }

    private func resolveModel(
        _ requested: String?,
        requireInstalled: Bool = true
    ) throws -> ResolvedModel {
        let requestedName = requested?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .nilIfEmpty ?? defaultModelID
        let resolvedID = try resolveAliasOrID(requestedName)
        if let spec = ManagedModelCatalog.spec(for: resolvedID) {
            guard spec.isAPIServableRuntimeModel,
                  let defaultEngine = spec.defaultRuntimeServingEngine else {
                throw RuntimeModelPoolError.unsupportedModel(spec.id)
            }
            let settings = try settingsForSpec(spec)
            let engine = settings.engineOverride ?? defaultEngine
            guard engine.isCompatible(with: defaultEngine) else {
                throw RuntimeModelPoolError.incompatibleEngine(
                    "Engine '\(engine.rawValue)' is not compatible with model '\(spec.id)'."
                )
            }
            let installPath = try installPath(for: spec, requireInstalled: requireInstalled)
            return ResolvedModel(
                id: spec.id,
                category: spec.category.rawValue,
                engine: engine,
                installPath: installPath,
                settings: settings,
                spec: spec
            )
        }

        guard resolvedID == defaultModelID else {
            throw RuntimeModelPoolError.unknownModel(resolvedID)
        }
        guard let startupModelPath else {
            throw RuntimeModelPoolError.unknownModel(resolvedID)
        }
        return ResolvedModel(
            id: resolvedID,
            category: category(for: defaultEngine),
            engine: defaultEngine,
            installPath: startupModelPath,
            settings: RuntimeModelSettings(),
            spec: nil
        )
    }

    private func resolveAliasOrID(_ requestedName: String) throws -> String {
        let document = try settingsStore.load()
        if let match = document.models.first(where: { _, settings in
            settings.alias?.caseInsensitiveCompare(requestedName) == .orderedSame
        }) {
            return match.key
        }
        if let spec = ManagedModelCatalog.spec(for: requestedName) {
            return spec.id
        }
        if requestedName == defaultModelID {
            return defaultModelID
        }
        throw RuntimeModelPoolError.unknownModel(requestedName)
    }

    private func settingsForSpec(_ spec: ManagedModelSpec) throws -> RuntimeModelSettings {
        do {
            return try settingsStore.settings(for: spec.id).validated(for: spec)
        } catch {
            throw RuntimeModelPoolError.invalidSettings(error.localizedDescription)
        }
    }

    private func installPath(for spec: ManagedModelSpec, requireInstalled: Bool) throws -> String? {
        if spec.id == defaultModelID, let startupModelPath {
            return startupModelPath
        }
        guard requireInstalled else {
            return nil
        }
        if let runtimeURL = spec.managedRuntimeURL() {
            return runtimeURL.path
        }
        if spec.id == defaultModelID {
            return nil
        }
        if requireInstalled {
            throw RuntimeModelPoolError.modelNotInstalled(spec.id)
        }
        return nil
    }

    private func listedOpenAIModelIDs(installedModelIDs: Set<String>) throws -> [String] {
        let settings = try settingsStore.load().models
        var ids = Set(installedServableCatalogIDs(in: installedModelIDs))
        ids.insert(defaultModelID)
        for (modelID, modelSettings) in settings {
            guard modelSettings.alias != nil,
                  ids.contains(modelID) || modelID == defaultModelID else {
                continue
            }
            if let alias = modelSettings.alias {
                ids.insert(alias)
            }
        }
        return ids.sorted()
    }

    private func installedServableCatalogIDs(in installedModelIDs: Set<String>) -> [String] {
        ManagedModelCatalog.allSpecs.compactMap { spec in
            guard spec.isAPIServableRuntimeModel,
                  installedModelIDs.contains(spec.id) else {
                return nil
            }
            return spec.id
        }
    }

    private func snapshot(idOrAlias: String) async throws -> RuntimeModelPoolEntrySnapshot {
        let resolved = try resolveModel(idOrAlias, requireInstalled: false)
        let settings = try settingsStore.load().models
        let residents = await residency.snapshots()
        let installPaths = await installedModels.models().installPaths
        guard let snapshot = snapshot(
            for: resolved.id,
            resident: residents[resolved.id],
            settings: settings,
            installPaths: installPaths
        ) else {
            throw RuntimeModelPoolError.unknownModel(idOrAlias)
        }
        return snapshot
    }

    private func snapshot(
        for id: String,
        resident: ResidentRuntimeSnapshot<RuntimeLoadedModel>?,
        settings: [String: RuntimeModelSettings],
        installPaths: [String: String],
        prefixKVCache: PrefixKVCacheStats? = nil,
        continuousBatching: RuntimeDecodeBatchingStats? = nil,
        mtp: Gemma4MTPStats? = nil
    ) -> RuntimeModelPoolEntrySnapshot? {
        let spec = ManagedModelCatalog.spec(for: id)
        let engine = settings[id]?.engineOverride
            ?? spec?.defaultRuntimeServingEngine
            ?? (id == defaultModelID ? defaultEngine : nil)
        guard let engine else { return nil }
        guard spec?.isAPIServableRuntimeModel != false else { return nil }

        let state = state(for: id)
        let modelSettings = settings[id] ?? RuntimeModelSettings()
        let installPath: String?
        if id == defaultModelID, let startupModelPath {
            installPath = startupModelPath
        } else {
            installPath = installPaths[id]
        }
        var snapshot = RuntimeModelPoolEntrySnapshot(
            id: id,
            category: spec?.category.rawValue ?? category(for: engine),
            engine: engine,
            installPath: installPath,
            loaded: resident != nil,
            activeRequests: resident?.activeRequests ?? 0,
            lastAccess: resident?.lastAccess ?? state.lastAccess,
            lastError: state.lastError,
            pinned: modelSettings.pinned,
            alias: modelSettings.alias,
            ttlSeconds: modelSettings.ttlSeconds,
            maxContextTokens: modelSettings.maxContextTokens,
            maxTokens: modelSettings.maxTokens,
            temperature: modelSettings.temperature,
            topP: modelSettings.topP,
            minP: modelSettings.minP,
            engineOverride: modelSettings.engineOverride,
            kvCacheMode: modelSettings.kvCacheMode,
            prefixKVCache: prefixKVCache,
            continuousBatching: continuousBatching,
            mtp: mtp,
            benchmarkStats: state.benchmarkStats
        )
        snapshot.ready = resident?.ready ?? false
        snapshot.startupTiming = state.startupTiming
        return snapshot
    }

    private func state(for id: String) -> MutableState {
        states[id] ?? MutableState()
    }

    private func touch(id: String, error: String?) {
        var state = state(for: id)
        state.lastAccess = currentDate()
        state.lastError = error
        states[id] = state
    }

    private func retainLease(id: String) {
        var state = state(for: id)
        state.lastAccess = currentDate()
        states[id] = state
    }

    private func category(for engine: RuntimeServingEngine) -> String {
        switch engine.known {
        case .textCode:
            return ManagedModelCategory.textCode.rawValue
        case .textChatKlein,
             .textChatGemma4,
             .textChatDiffusionGemma,
             .textChatLaguna,
             .textChatFlint, .textChatKolibri,
             .textChatQ36,
             .textChatQ35,
             .textChatLFM2,
             .textChatLFM3,
             .textChatDeepseekV4Flash,
             .textChatNemotronH:
            return ManagedModelCategory.textChat.rawValue
        case .textChatNemoChonk, .textChatInkling2, .textChatMuseGlimmer:
            return ManagedModelCategory.visionChat.rawValue
        case .textChatNemotronOmni:
            return ManagedModelCategory.omniChat.rawValue
        }
    }

    #if DEBUG
    func seedLoadedModelForTesting(
        id: String,
        lastAccess: Date,
        activeRequests: Int = 0
    ) async {
        await residency.seedForTesting(
            key: id, value: .textCode(CodeGenGenerator(modelId: id), modelPath: nil),
            lastAccess: lastAccess, activeRequests: activeRequests
        )
        var state = state(for: id)
        state.lastAccess = lastAccess
        states[id] = state
    }

    func seedLoadedLFM2ForTesting(
        id: String,
        continuousBatchingEnabled: Bool
    ) async {
        let loaded = RuntimeLoadedModel.textChatLFM2(
            LFM2Generator(
                modelId: id,
                prefixKVCacheEnabled: lfm2PrefixKVCacheEnabled,
                continuousBatchingEnabled: continuousBatchingEnabled
            ),
            modelPath: nil
        )
        await residency.seedForTesting(key: id, value: loaded, lastAccess: currentDate())
        var state = state(for: id)
        state.lastAccess = currentDate()
        states[id] = state
    }
    #endif
}

final class RuntimeModelLease: RuntimeChatModelLease, @unchecked Sendable {
    let modelID: String
    let engine: RuntimeServingEngine

    private let residentLease: ResidentRuntimeLease<String, RuntimeLoadedModel>
    private var loaded: RuntimeLoadedModel { residentLease.value }
    private let pool: RuntimeModelPool
    private let lock = NSLock()
    private var released = false

    init(
        modelID: String,
        engine: RuntimeServingEngine,
        residentLease: ResidentRuntimeLease<String, RuntimeLoadedModel>,
        pool: RuntimeModelPool
    ) {
        self.modelID = modelID
        self.engine = engine
        self.residentLease = residentLease
        self.pool = pool
    }

    deinit {
        guard markReleased() else { return }
        let pool = pool
        let modelID = modelID
        let residentLease = residentLease
        Task {
            await residentLease.release()
            await pool.releaseLease(modelID: modelID)
        }
    }

    func preparePrompt(_ request: ChatRequest) async throws -> ChatPreparedPrompt {
        try await loaded.preparePrompt(request)
    }

    func chat(
        _ request: ChatRequest,
        progressHandler: (@Sendable (ChatProgress) -> Void)?
    ) async throws -> ChatResponse {
        do {
            let response = try await loaded.chat(request, progressHandler: progressHandler)
            await pool.recordChatCompletion(modelID: modelID, response: response)
            return response
        } catch {
            if !(error is CancellationError) {
                await pool.recordChatFailure(modelID: modelID, error: error)
            }
            throw error
        }
    }

    func deepseekChatCompletionsURL(
        progressHandler: (@Sendable (ChatProgress) -> Void)? = nil
    ) async throws -> URL {
        guard loaded.generator(as: DeepseekV4FlashGenerator.self) != nil else {
            throw RuntimeModelPoolError.rawProxyUnavailable("")
        }
        return try await loaded.deepseekChatCompletionsURL(progressHandler: progressHandler)
    }

    func release() async {
        guard markReleased() else { return }
        await residentLease.release()
        await pool.releaseLease(modelID: modelID)
    }

    private func markReleased() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard !released else { return false }
        released = true
        return true
    }
}

typealias RuntimeLoadedModel = NativeChatRuntime

extension RuntimeServingEngine {
    var openAICompatibility: APIEngineCapabilities {
        .catalog(.runtimeFallback(for: self))
    }
}

private extension String {
    var nilIfEmpty: String? {
        isEmpty ? nil : self
    }
}
