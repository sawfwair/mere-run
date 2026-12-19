import Foundation
import MereRunCore
@preconcurrency import MLX

enum DeFormerDSP {
    static func flooredPeriodicHannWindow(length: Int, floor: Float = 1e-2) -> [Float] {
        guard length > 0 else { return [] }
        let scale = 2.0 * Double.pi / Double(length)
        return (0..<length).map { index in
            let hann = Float(0.5 - 0.5 * Foundation.cos(Double(index) * scale))
            return max(hann, floor)
        }
    }

    /// PyTorch-compatible centered, reflect-padded, normalized rectangular-window STFT.
    ///
    /// Input: `[B, C, L]` float32 waveform (already right-padded to `segment_samples + stft_padding`).
    /// Output: `[B, F, T, 2 * C]` float32 spectrogram in channel-last NHWC layout where channels are
    /// ordered `[ch0_re, ch0_im, ch1_re, ch1_im, ...]`.
    static func stft(
        _ audio: MLXArray,
        nfft: Int,
        hopSize: Int
    ) -> MLXArray {
        precondition(audio.ndim == 3)
        let batch = audio.dim(0)
        let channels = audio.dim(1)
        let sampleCount = audio.dim(2)
        let flattened = audio.asType(.float32).reshaped(batch * channels, sampleCount)
        let padding = nfft / 2
        let leftIndices = MLXArray(Array(stride(from: padding, through: 1, by: -1)))
        let rightIndices = MLXArray(Array(stride(
            from: sampleCount - 2,
            through: sampleCount - padding - 1,
            by: -1
        )))
        let padded = MLX.concatenated([
            MLX.take(flattened, leftIndices, axis: 1),
            flattened,
            MLX.take(flattened, rightIndices, axis: 1),
        ], axis: 1)
        let paddedCount = sampleCount + 2 * padding
        let frameCount = 1 + (paddedCount - nfft) / hopSize
        let frames = MLX.asStrided(
            padded,
            [batch * channels, frameCount, nfft],
            strides: [paddedCount, hopSize, 1]
        )
        let normScale = MLXArray(1.0 / Float(nfft).squareRoot())
        let spectrum = MLX.rfft(frames, n: nfft, axis: -1) * normScale
        let freqBins = nfft / 2 + 1
        // spectrum is [B * C, T, F] complex -> [B, C, T, F, 2] -> [B, F, T, C, 2] -> [B, F, T, 2 * C]
        let realImag = MLX.stacked([spectrum.realPart(), spectrum.imaginaryPart()], axis: -1)
        return realImag
            .reshaped(batch, channels, frameCount, freqBins, 2)
            .transposed(0, 3, 2, 1, 4)
            .reshaped(batch, freqBins, frameCount, 2 * channels)
    }

    /// PyTorch-compatible centered, normalized rectangular-window iSTFT.
    ///
    /// Input: `[N, F, T, 2 * C]` spectrogram in NHWC layout where `N = batch * slots`.
    /// Output: `[batch, slots, C, outputLength]` float32 waveforms.
    static func istft(
        _ spectrogram: MLXArray,
        batch: Int,
        channels: Int,
        nfft: Int,
        hopSize: Int,
        outputLength: Int
    ) -> MLXArray {
        precondition(spectrogram.ndim == 4)
        let rows = spectrogram.dim(0)
        let freqBins = spectrogram.dim(1)
        let frameCount = spectrogram.dim(2)
        let slots = rows / batch

        let realImag = spectrogram.asType(.float32)
            .reshaped(rows, freqBins, frameCount, channels, 2)
            .transposed(0, 3, 2, 1, 4)
            .reshaped(rows * channels, frameCount, freqBins, 2)
        let real = realImag[.ellipsis, 0]
        let imag = realImag[.ellipsis, 1]
        let spectrum = real.asType(.complex64)
            + MLXArray(real: 0, imaginary: 1) * imag.asType(.complex64)

        let invScale = MLXArray(Float(nfft).squareRoot())
        let frames = MLX.irfft(spectrum, n: nfft, axis: -1) * invScale

        let paddedLength = nfft + hopSize * (frameCount - 1)
        let overlapAdded: MLXArray
        let denominator: MLXArray
        if nfft.isMultiple(of: hopSize) {
            let ratio = nfft / hopSize
            let blocks = frames.reshaped(rows * channels, frameCount, ratio, hopSize)
            var sum = MLX.zeros([rows * channels, frameCount + ratio - 1, hopSize], dtype: .float32)
            var denom = MLX.zeros([frameCount + ratio - 1], dtype: .float32)
            let frameOnes = MLX.ones([frameCount], dtype: .float32)
            for part in 0..<ratio {
                let before = part
                let after = ratio - 1 - part
                let slice = blocks[0..., 0..., part, 0...]
                let paddedSlice = MLX.padded(
                    slice,
                    widths: [
                        IntOrPair((0, 0)),
                        IntOrPair((before, after)),
                        IntOrPair((0, 0)),
                    ]
                )
                sum = sum + paddedSlice
                denom = denom + MLX.padded(frameOnes, widths: [IntOrPair((before, after))])
            }
            overlapAdded = sum.reshaped(rows * channels, paddedLength)
            denominator = MLX.broadcast(
                denom.expandedDimensions(axis: 1),
                to: [frameCount + ratio - 1, hopSize]
            ).reshaped(paddedLength)
        } else {
            let positions = (0..<frameCount).flatMap { frame in
                let start = frame * hopSize
                return Array(start..<(start + nfft))
            }
            let positionArray = MLXArray(positions)
            let flattenedFrames = frames.reshaped(rows * channels, frameCount * nfft)
            overlapAdded = MLX.zeros([rows * channels, paddedLength], dtype: .float32)
                .at[0..., positionArray]
                .add(flattenedFrames)
            let ones = MLX.ones([frameCount * nfft], dtype: .float32)
            denominator = MLX.zeros([paddedLength], dtype: .float32)
                .at[positionArray]
                .add(ones)
        }
        let normalized = overlapAdded / MLX.maximum(denominator, MLXArray(Float(1e-11)))
        let padding = nfft / 2
        return normalized[0..., padding..<(padding + outputLength)]
            .reshaped(batch, slots, channels, outputLength)
    }
}
