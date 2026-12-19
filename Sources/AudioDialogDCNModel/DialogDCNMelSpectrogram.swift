import Foundation
#if canImport(Accelerate)
import Accelerate
#endif

/// Exact port of Dialog-DCN-1's 128-bin log-mel frontend (400-sample Hann window, hop 160,
/// reflect padding of 200 samples, 400-point real DFT power spectrum, `mel_filters.npy` projection,
/// `log10(max(x, 1e-10))`, clamped at -7.0, normalized `(logm + 4.0) / 4.0`, dropping final frame).
public struct DialogDCNMelSpectrogram: Sendable {
    public static let sampleRate = 16_000
    public static let fftSize = 400
    public static let hopLength = 160
    public static let padLength = 200
    public static let freqBins = 201
    public static let melBins = 128
    public static let windowFrames = 800
    public static let windowTokens = 104
    public static let minClipSamples = 8_000

    /// Shape `[201, 128]` row-major Float32 loaded from `mel_filters.npy`.
    public let filters: [Float]
    /// Precomputed 400-sample periodic Hann window.
    private let window: [Float]
    /// Precomputed DFT cosine basis `[400, 201]` row-major.
    private let cosBasis: [Float]
    /// Precomputed DFT sine basis `[400, 201]` row-major.
    private let sinBasis: [Float]

    public init(filters: [Float]) throws {
        guard filters.count == Self.freqBins * Self.melBins else {
            throw DialogDCNError.invalidCheckpoint(
                "Expected mel_filters.npy of shape [\(Self.freqBins), \(Self.melBins)], got \(filters.count) elements."
            )
        }
        self.filters = filters

        var hann = [Float](repeating: 0, count: Self.fftSize)
        for n in 0..<Self.fftSize {
            hann[n] = Float(0.5 - 0.5 * cos(2.0 * Double.pi * Double(n) / Double(Self.fftSize)))
        }
        self.window = hann

        var cosT = [Float](repeating: 0, count: Self.fftSize * Self.freqBins)
        var sinT = [Float](repeating: 0, count: Self.fftSize * Self.freqBins)
        let twoPiOverN = 2.0 * Double.pi / Double(Self.fftSize)
        for n in 0..<Self.fftSize {
            let w = Double(hann[n])
            let row = n * Self.freqBins
            for k in 0..<Self.freqBins {
                let angle = twoPiOverN * Double(k * n)
                cosT[row + k] = Float(w * cos(angle))
                sinT[row + k] = Float(-w * sin(angle))
            }
        }
        self.cosBasis = cosT
        self.sinBasis = sinT
    }

    /// Computes `[128, frameCount]` row-major Float32 mel features for a 16 kHz mono clip.
    public func extract(audio: [Float]) -> (features: [Float], frameCount: Int) {
        let paddedAudio: [Float]
        if audio.count < Self.minClipSamples {
            paddedAudio = audio + [Float](repeating: 0, count: Self.minClipSamples - audio.count)
        } else {
            paddedAudio = audio
        }

        let reflected = Self.reflectPad(paddedAudio, pad: Self.padLength)
        let totalFrames = 1 + (reflected.count - Self.fftSize) / Self.hopLength
        let frameCount = max(0, totalFrames - 1) // Matches `spec[:-1]` in dialog_dcn_coreml.py
        guard frameCount > 0 else { return ([], 0) }

        // Build contiguous frame matrix `[frameCount, 400]`
        var frames = [Float](repeating: 0, count: frameCount * Self.fftSize)
        reflected.withUnsafeBufferPointer { src in
            frames.withUnsafeMutableBufferPointer { dst in
                guard let srcBase = src.baseAddress, let dstBase = dst.baseAddress else { return }
                for f in 0..<frameCount {
                    let srcStart = f * Self.hopLength
                    let dstStart = f * Self.fftSize
                    memcpy(dstBase.advanced(by: dstStart), srcBase.advanced(by: srcStart), Self.fftSize * MemoryLayout<Float>.size)
                }
            }
        }

        // Real & Imag parts of 400-point rfft: `[frameCount, 201]`
        var realPart = [Float](repeating: 0, count: frameCount * Self.freqBins)
        var imagPart = [Float](repeating: 0, count: frameCount * Self.freqBins)
        Self.matmul(frames, cosBasis, into: &realPart, m: frameCount, n: Self.freqBins, k: Self.fftSize)
        Self.matmul(frames, sinBasis, into: &imagPart, m: frameCount, n: Self.freqBins, k: Self.fftSize)

        // Power spectrum `real^2 + imag^2`: `[frameCount, 201]`
        var powerSpec = [Float](repeating: 0, count: frameCount * Self.freqBins)
        for i in 0..<powerSpec.count {
            powerSpec[i] = realPart[i] * realPart[i] + imagPart[i] * imagPart[i]
        }

        // Mel filterbank projection: `[frameCount, 128]`
        var melFrames = [Float](repeating: 0, count: frameCount * Self.melBins)
        Self.matmul(powerSpec, filters, into: &melFrames, m: frameCount, n: Self.melBins, k: Self.freqBins)

        // Log-compress, clamp, normalize, and transpose to `[128, frameCount]`
        var transposed = [Float](repeating: 0, count: Self.melBins * frameCount)
        for f in 0..<frameCount {
            let rowOffset = f * Self.melBins
            for m in 0..<Self.melBins {
                let val = max(melFrames[rowOffset + m], 1e-10)
                let logm = max(log10f(val), -7.0)
                transposed[m * frameCount + f] = (logm + 4.0) / 4.0
            }
        }
        return (transposed, frameCount)
    }

    /// Exact port of `_audio_tokens(frames)` from `dialog_dcn_coreml.py`.
    public static func audioTokenCount(frames: Int) -> Int {
        guard frames > 0 else { return 0 }
        let blocks = frames / 100
        var rest = frames % 100
        for _ in 0..<3 {
            rest = rest > 0 ? ((rest - 1) / 2 + 1) : 0
        }
        return 13 * blocks + rest
    }

    /// Total audio tokens for a clip after minimum-length padding and windowing.
    public static func totalAudioTokens(sampleCount: Int) -> Int {
        let paddedSamples = max(sampleCount, minClipSamples)
        let reflectedLen = paddedSamples + 2 * padLength
        let totalFrames = 1 + (reflectedLen - fftSize) / hopLength
        let frameCount = max(0, totalFrames - 1)
        var total = 0
        var start = 0
        while start < frameCount {
            let partFrames = min(windowFrames, frameCount - start)
            total += audioTokenCount(frames: partFrames)
            start += windowFrames
        }
        return total
    }

    /// Exact match for `np.pad(x, (pad, pad), mode="reflect")`.
    public static func reflectPad(_ input: [Float], pad: Int) -> [Float] {
        guard !input.isEmpty else { return [Float](repeating: 0, count: pad * 2) }
        if input.count == 1 {
            return [Float](repeating: input[0], count: 1 + pad * 2)
        }
        let n = input.count
        let period = 2 * (n - 1)
        var output = [Float](repeating: 0, count: n + 2 * pad)
        for i in 0..<output.count {
            let raw = i - pad
            var m = raw % period
            if m < 0 { m += period }
            let idx = m < n ? m : (period - m)
            output[i] = input[idx]
        }
        return output
    }

    private static func matmul(_ a: [Float], _ b: [Float], into c: inout [Float], m: Int, n: Int, k: Int) {
        #if canImport(Accelerate)
        vDSP_mmul(a, 1, b, 1, &c, 1, vDSP_Length(m), vDSP_Length(n), vDSP_Length(k))
        #else
        for row in 0..<m {
            let aRow = row * k
            let cRow = row * n
            for col in 0..<n {
                var acc: Float = 0
                for inner in 0..<k {
                    acc += a[aRow + inner] * b[inner * n + col]
                }
                c[cRow + col] = acc
            }
        }
        #endif
    }
}
