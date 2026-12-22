import Foundation
import AudioCore

/// Owns a temporary native generator and unloads it on every terminal path.
/// Long-lived callers can supply their own resident executor to the operation.
public struct NativeSpeechTranscriptionExecutor: SpeechTranscriptionExecutor {
    private let parakeetExecutionProvider: ParakeetExecutionProvider

    public init(parakeetExecutionProvider: ParakeetExecutionProvider = .mlx) {
        self.parakeetExecutionProvider = parakeetExecutionProvider
    }

    public func transcribeCohere(
        request: ASRRequest, modelID: String, modelPath: String?,
        progressHandler: (@Sendable (ASRProgress) -> Void)?
    ) async throws -> ASRResult {
        guard case .mlx = parakeetExecutionProvider else {
            throw SpeechTranscriptionIssue("incompatible_execution_provider", "Cohere Transcribe 2 requires MLX execution.")
        }
        return try await CohereASRGenerator().transcribe(request, modelID: modelID, modelPath: modelPath, progress: progressHandler)
    }

    public func transcribeSOV(
        request: ASRRequest, modelID: String, modelPath: String?,
        progressHandler: (@Sendable (ASRProgress) -> Void)?
    ) async throws -> ASRResult {
        let generator = SOVTranscribeGenerator(executionProvider: parakeetExecutionProvider,
            decoderExperts: request.sov?.packedWeights == nil ? .bf16 : .q8Metal,
            packedWeights: request.sov?.packedWeights.map { URL(fileURLWithPath: $0) })
        do {
            let result = try await generator.transcribe(request, modelID: modelID, modelPath: modelPath, progressHandler: progressHandler)
            await generator.unload()
            return result
        } catch {
            await generator.unload()
            throw error
        }
    }

    public func transcribeNemotron(
        request: ASRRequest, modelID: String, modelPath: String?,
        progressHandler: (@Sendable (ASRProgress) -> Void)?
    ) async throws -> ASRResult {
        guard case .mlx = parakeetExecutionProvider else {
            throw SpeechTranscriptionIssue("incompatible_execution_provider", "Nemotron Transcribe requires MLX execution.")
        }
        let generator = NemotronTranscribeGenerator()
        do {
            let result = try await generator.transcribe(request, modelID: modelID, modelPath: modelPath, progressHandler: progressHandler)
            await generator.unload()
            return result
        } catch {
            await generator.unload()
            throw error
        }
    }

    public func transcribeWhistle(
        request: ASRRequest, modelID: String, modelPath: String?,
        progressHandler: (@Sendable (ASRProgress) -> Void)?
    ) async throws -> ASRResult {
        guard case .mlx = parakeetExecutionProvider else {
            throw SpeechTranscriptionIssue("incompatible_execution_provider", "Whistle requires MLX execution.")
        }
        let generator = WhistleGenerator()
        do {
            let result = try await generator.transcribe(request, modelID: modelID, modelPath: modelPath, progressHandler: progressHandler)
            await generator.unload()
            return result
        } catch {
            await generator.unload()
            throw error
        }
    }

    public func transcribeQwen(
        request: ASRRequest, modelID: String, modelPath: String?,
        progressHandler: (@Sendable (ASRProgress) -> Void)?
    ) async throws -> ASRResult {
        guard case .mlx = parakeetExecutionProvider else {
            throw SpeechTranscriptionIssue("incompatible_execution_provider", "Core ML execution requires the Parakeet backend.")
        }
        let generator = Qwen3ASRGenerator(modelId: modelID)
        do {
            let result = try await generator.transcribe(request, modelPath: modelPath, progressHandler: progressHandler)
            await generator.unload()
            return result
        } catch {
            await generator.unload()
            throw error
        }
    }

    public func transcribeParakeet(
        request: ASRRequest, modelID: String, modelPath: String?,
        progressHandler: (@Sendable (ASRProgress) -> Void)?
    ) async throws -> ASRResult {
        let generator = ParakeetGenerator(modelId: modelID, executionProvider: parakeetExecutionProvider)
        do {
            let result = try await generator.transcribe(request, modelPath: modelPath, progressHandler: progressHandler)
            await generator.unload()
            return result
        } catch {
            await generator.unload()
            throw error
        }
    }
}
