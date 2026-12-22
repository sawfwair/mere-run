import Foundation
import MereRunCore

extension ImageGenerationOperation {
    /// Executes a plan with the built-in desktop generators, including Cosmos3-Super.
    public static func execute(
        _ plan: ImageGenerationPlan,
        id: UUID = UUID(),
        recording: ImageRunSession? = nil,
        progressHandler: (@Sendable (GenerationProgress) -> Void)? = nil,
        eventHandler: (@Sendable (ImageGenerationEvent) -> Void)? = nil
    ) async throws -> ImageGenerationOutcome {
        try await execute(
            plan, id: id, recording: recording, progressHandler: progressHandler,
            eventHandler: eventHandler, executor: generate
        )
    }

    public static func generate(
        backend: ImageGenerationBackend,
        request: GenerationRequest,
        progressHandler: (@Sendable (GenerationProgress) -> Void)?
    ) async throws -> GenerationResult {
        switch backend {
        case .nemotronImage:
            return try await NemotronImageGenerator().generate(request, progressHandler: progressHandler)
        case .miniMaxH3Image:
            return try await MiniMaxH3ImageGenerator().generate(request, progressHandler: progressHandler)
        case .flux3:
            return try await Flux3Generator().generate(request, progressHandler: progressHandler)
        case .flux1:
            let generator = Flux1Generator()
            return try await withCleanup {
                try await generator.generate(request, progressHandler: progressHandler)
            } cleanup: { await generator.unload() }
        case .flux2Klein:
            let generator = Flux2KleinGenerator()
            return try await withCleanup {
                try await generator.generate(request, progressHandler: progressHandler)
            } cleanup: { await generator.unload() }
        case .zImageTurbo:
            let generator = ZImageTurboGenerator()
            return try await withCleanup {
                try await generator.generate(request, progressHandler: progressHandler)
            } cleanup: { await generator.unload() }
        case .hiDreamO1:
            let generator = HiDreamO1Generator()
            defer { generator.unload() }
            return try await generator.generate(request, progressHandler: progressHandler)
        case .senseNovaU15:
            let generator = SenseNovaU15Generator()
            defer { generator.unload() }
            return try await generator.generate(request, progressHandler: progressHandler)
        case .krea2:
            let generator = Krea2Generator()
            defer { generator.unload() }
            return try await generator.generate(request, progressHandler: progressHandler)
        case .ideogram4:
            let generator = Ideogram4Generator()
            defer { generator.unload() }
            return try await generator.generate(request, progressHandler: progressHandler)
        case .qwenImage21:
            return try await QwenImage21Generator().generate(request, progressHandler: progressHandler)
        case .cosmos3Super:
            let generator = Cosmos3SuperImageGenerator()
            defer { generator.unload() }
            return try await generator.generate(request, progressHandler: progressHandler)
        case .qwenImageEdit:
            let generator = QwenImageEditGenerator()
            return try await withCleanup {
                try await generator.generate(request, progressHandler: progressHandler)
            } cleanup: { await generator.clearCache() }
        }
    }

    private static func withCleanup(
        operation: () async throws -> GenerationResult,
        cleanup: () async -> Void
    ) async throws -> GenerationResult {
        do {
            let result = try await operation()
            await cleanup()
            return result
        } catch {
            await cleanup()
            throw error
        }
    }
}
