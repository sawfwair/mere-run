import Foundation
import MLX

/// Multi-layer encoder output from a single Parakeet FastConformer pass, aligned to
/// the encoder's subsampled temporal grid (80 ms for Parakeet's 8x subsampling).
public struct ParakeetMultiLayerOutput: @unchecked Sendable {
    public let finalFeatures: MLXArray
    public let lengths: [Int]
    public let tapLayers: [Int]
    /// Stacked 1-indexed FastConformer layer activations shaped `[numTaps, B, T, D]` in float32.
    public let stackedTaps: MLXArray
    /// Subsampled log-mel spectral statistics `[mean, max, std]` shaped `[B, T, 3 * featIn]` in float32.
    public let melFrameStats: MLXArray

    public init(
        finalFeatures: MLXArray,
        lengths: [Int],
        tapLayers: [Int],
        stackedTaps: MLXArray,
        melFrameStats: MLXArray
    ) {
        self.finalFeatures = finalFeatures
        self.lengths = lengths
        self.tapLayers = tapLayers
        self.stackedTaps = stackedTaps
        self.melFrameStats = melFrameStats
    }
}

/// Pools 10 ms log-mel spectrogram frames onto Parakeet's subsampled encoder grid (80 ms at 8x).
public enum ParakeetMelFrameStats {
    public static let defaultTapLayers: [Int] = [4, 12, 18, 24]

    public static func pool(
        _ mel: MLXArray,
        frameCount: Int,
        subsamplingFactor: Int = 8,
        eps: Float = 1e-6
    ) -> MLXArray {
        precondition(frameCount > 0, "frameCount must be positive.")
        precondition(subsamplingFactor > 0, "subsamplingFactor must be positive.")

        let batched: MLXArray
        if mel.ndim == 2 {
            batched = mel.expandedDimensions(axis: 0).asType(.float32)
        } else {
            precondition(mel.ndim == 3, "Expected mel tensor with shape [T, F] or [B, T, F].")
            batched = mel.asType(.float32)
        }

        let batch = batched.dim(0)
        let melFrames = batched.dim(1)
        let featDim = batched.dim(2)
        let needed = frameCount * subsamplingFactor

        let aligned: MLXArray
        if melFrames < needed {
            let lastFrame = batched[0..., (melFrames - 1)..., 0...]
            let pad = repeated(lastFrame, count: needed - melFrames, axis: 1)
            aligned = concatenated([batched, pad], axis: 1)
        } else {
            aligned = batched[0..., 0..<needed, 0...]
        }

        let windowed = aligned.reshaped(batch, frameCount, subsamplingFactor, featDim)
        let meanStats = windowed.mean(axis: 2)
        let maxStats = windowed.max(axis: 2)
        let varianceStats = windowed.variance(axis: 2)
        let stdStats = sqrt(maximum(varianceStats, MLXArray(eps)))
        return concatenated([meanStats, maxStats, stdStats], axis: -1)
    }
}
