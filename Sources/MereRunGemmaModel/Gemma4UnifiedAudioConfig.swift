import MLX

package struct Gemma4UnifiedAudioConfig: Decodable, Hashable, Sendable {
    package static let sampleRate = 16_000

    package let samplesPerToken: Int
    private let projectionInputWidth: Int
    private let rmsNormEps: Float

    private enum CodingKeys: String, CodingKey {
        case samplesPerToken = "audio_samples_per_token"
        case projectionInputWidth = "output_proj_dims"
        case rmsNormEps = "rms_norm_eps"
    }

    package func tokenCount(for sampleCount: Int) -> Int {
        sampleCount / samplesPerToken + (sampleCount % samplesPerToken == 0 ? 0 : 1)
    }

    package func validate() throws {
        guard samplesPerToken > 0, samplesPerToken == projectionInputWidth,
              rmsNormEps.isFinite, rmsNormEps > 0 else {
            throw Gemma4Error.unsupportedConfiguration("Invalid Gemma4 Unified audio projection configuration.")
        }
    }

    package func frames(from samples: [Float]) -> MLXArray {
        let count = tokenCount(for: samples.count)
        let padded = samples + Array(repeating: Float(0), count: count * samplesPerToken - samples.count)
        return MLXArray(padded).reshaped(1, count, samplesPerToken)
    }

    package func makeProjector(hiddenSize: Int) -> Gemma4UnifiedMultimodalEmbedder {
        Gemma4UnifiedMultimodalEmbedder(embeddingDim: projectionInputWidth, textHiddenSize: hiddenSize, eps: rmsNormEps)
    }
}
