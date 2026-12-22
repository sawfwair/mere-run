#if os(macOS) || os(Linux)
import Foundation

/// Native runtime invocation shared by command sessions and resident API models.
/// The adapter owns the concrete generator. Adding an adapter leaves clients' selection code intact.
public struct NativeChatRuntime: Sendable {
    let adapter: any NativeChatRuntimeAdapter

    public var modelPath: String? { adapter.modelPath }

    /// Whether the Klein generator uses its standalone chat path.
    public var useStandalone: Bool { adapter.useStandalone }

    /// Access the original generator when using a generator-specific API.
    public func generator<Generator: Sendable>(as type: Generator.Type) -> Generator? {
        adapter.generator as? Generator
    }

    public static func textChatPsi(_ generator: Psi3ChatGenerator, modelPath: String?) -> Self {
        Self(adapter: BoundChatRuntimeAdapter(generator: generator, modelPath: modelPath))
    }

    public static func textChatInkling(_ generator: InklingGenerator, modelPath: String?) -> Self {
        Self(adapter: BoundChatRuntimeAdapter(generator: generator, modelPath: modelPath))
    }

    public static func textCode(_ generator: CodeGenGenerator, modelPath: String?) -> Self {
        Self(adapter: BoundChatRuntimeAdapter(generator: generator, modelPath: modelPath))
    }

    public static func textChatKlein(
        _ generator: Flux2KleinGenerator, modelPath: String?, useStandalone: Bool
    ) -> Self {
        Self(adapter: KleinChatRuntimeAdapter(generator: generator, modelPath: modelPath, useStandalone: useStandalone))
    }

    public static func textChatGemma4(_ generator: Gemma4Generator, modelPath: String?) -> Self {
        Self(adapter: BoundChatRuntimeAdapter(generator: generator, modelPath: modelPath))
    }

    public static func textChatDiffusionGemma(_ generator: DiffusionGemmaGenerator, modelPath: String?) -> Self {
        Self(adapter: BoundChatRuntimeAdapter(generator: generator, modelPath: modelPath))
    }

    public static func textChatInkling2(_ generator: Inkling2Generator, modelPath: String?) -> Self {
        Self(adapter: BoundChatRuntimeAdapter(generator: generator, modelPath: modelPath))
    }

    public static func textChatNemoChonk(_ generator: NemoChonkGenerator, modelPath: String?) -> Self {
        Self(adapter: BoundChatRuntimeAdapter(generator: generator, modelPath: modelPath))
    }

    public static func textChatFlint(_ generator: FlintGenerator, modelPath: String?) -> Self {
        Self(adapter: BoundChatRuntimeAdapter(generator: generator, modelPath: modelPath))
    }

    public static func textChatKolibri(_ generator: KolibriGenerator, modelPath: String?) -> Self {
        Self(adapter: BoundChatRuntimeAdapter(generator: generator, modelPath: modelPath))
    }

    public static func textChatLaguna(_ generator: LagunaGenerator, modelPath: String?) -> Self {
        Self(adapter: LagunaChatRuntimeAdapter(generator: generator, modelPath: modelPath))
    }

    public static func textChatQ35(_ generator: Q35Generator, modelPath: String?) -> Self {
        Self(adapter: BoundChatRuntimeAdapter(generator: generator, modelPath: modelPath))
    }

    public static func textChatLFM2(_ generator: LFM2Generator, modelPath: String?) -> Self {
        Self(adapter: BoundChatRuntimeAdapter(generator: generator, modelPath: modelPath))
    }

    public static func textChatLFM3(_ generator: LFM3Generator, modelPath: String?) -> Self {
        Self(adapter: BoundChatRuntimeAdapter(generator: generator, modelPath: modelPath))
    }

    public static func textChatDeepseekV4Flash(_ generator: DeepseekV4FlashGenerator, modelPath: String?) -> Self {
        Self(adapter: DeepseekChatRuntimeAdapter(generator: generator, modelPath: modelPath))
    }

    public static func textChatMuseGlimmer(_ generator: MuseGlimmerGenerator, modelPath: String?) -> Self {
        Self(adapter: BoundChatRuntimeAdapter(generator: generator, modelPath: modelPath))
    }

    public static func textChatNemotronH(_ generator: NemotronHGenerator, modelPath: String?) -> Self {
        Self(adapter: BoundChatRuntimeAdapter(generator: generator, modelPath: modelPath))
    }

    public static func textChatNemotronBolt(_ generator: NemotronBoltGenerator, modelPath: String?) -> Self {
        Self(adapter: BoundChatRuntimeAdapter(generator: generator, modelPath: modelPath))
    }

    public static func textChatNemotronOmni(_ generator: NemotronOmniGenerator, modelPath: String?) -> Self {
        Self(adapter: BoundChatRuntimeAdapter(generator: generator, modelPath: modelPath))
    }

    public func prepare(progressHandler: (@Sendable (ChatProgress) -> Void)?) async throws {
        try await adapter.prepare(progressHandler: progressHandler)
    }

    public func unload() async {
        await adapter.unload()
    }

    public func prefixKVCacheStats() async -> PrefixKVCacheStats? {
        await adapter.prefixKVCacheStats()
    }

    public func continuousBatchingStats() async -> RuntimeDecodeBatchingStats? {
        await adapter.continuousBatchingStats()
    }

    public func mtpStats() async -> Gemma4MTPStats? {
        await adapter.mtpStats()
    }

    public func preparePrompt(_ request: ChatRequest) async throws -> ChatPreparedPrompt {
        try await adapter.preparePrompt(request)
    }

    public func chat(
        _ request: ChatRequest,
        progressHandler: (@Sendable (ChatProgress) -> Void)?
    ) async throws -> ChatResponse {
        try await ChatGenerationOperation.run(request) {
            try await adapter.generate(request, progressHandler: progressHandler)
        }
    }

    public func deepseekChatCompletionsURL(
        progressHandler: (@Sendable (ChatProgress) -> Void)?
    ) async throws -> URL {
        try await adapter.deepseekChatCompletionsURL(progressHandler: progressHandler)
    }
}
#endif
