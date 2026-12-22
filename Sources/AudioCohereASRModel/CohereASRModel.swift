import Foundation
import MLX
import MLXNN
import MereRunKVCache

package struct CohereASRModel {
    package let config: CohereASRConfig
    package let filterbank: MLXArray

    private let encoder: CohereASREncoder
    private let alignment: CohereASRAlignmentHead
    private let embedding: MLXArray
    private let bridge: Linear
    private let decoder: [CohereDecoderLayer]
    private let finalNorm: (MLXArray) -> MLXArray

    package init(root: URL) throws {
        let config = try CohereASRConfig.load(from: root)
        self.config = config
        let weights = try CohereWeights(arrays: MLX.loadArrays(url: root.appendingPathComponent("model.safetensors")))
        filterbank = try weights.tensor("preprocessor.featurizer.fb", [1, 128, 257]).reshaped(128, 257).asType(.float32)
        encoder = try CohereASREncoder(weights.child("encoder"), config.encoderConfig)
        alignment = try CohereASRAlignmentHead(weights.child("aux_ctc"), config: config)
        let textWeights = weights.child("transf_decoder._decoder")
        let text = config.decoderConfig
        embedding = try textWeights.tensor("embedding.token_embedding.weight", [config.vocabSize, text.hiddenSize])
        bridge = try textWeights.linear("encoder_bridge", config.encoderConfig.hiddenSize, text.hiddenSize)
        decoder = try (0..<text.numHiddenLayers).map { try CohereDecoderLayer(textWeights.child("layers.\($0)"), text) }
        finalNorm = try textWeights.norm("final_norm", text.hiddenSize, text.rmsNormEps)
    }

    package struct EncodedAudio {
        fileprivate let features: MLXArray
        package let ctc: MLXArray?
        package let boundaries: MLXArray?
    }

    package func encode(_ features: MLXArray, timestamps: Bool) throws -> EncodedAudio {
        let mel = features.asType(embedding.dtype)
        let settings = config.alignmentHeadConfig
        let (hidden, states) = try encoder(mel, capture: timestamps ? [settings.wordTimestampLayer, settings.wordBoundaryLayer] : [])
        let ctc = states[settings.wordTimestampLayer].map(alignment.ctc)
        let boundaries = states[settings.wordBoundaryLayer].map { alignment.boundaries($0, mel: mel) }
        return EncodedAudio(features: bridge(hidden), ctc: ctc, boundaries: boundaries)
    }

    package func generate(audio: EncodedAudio, prompt: [Int], maxTokens: Int) throws -> [Int] {
        let caches = decoder.map { _ in KVCacheSimple() }
        let cross = decoder.map { $0.crossAttention.keyValue(audio.features) }
        var tokens: [Int] = []
        var input = prompt
        for _ in 0..<maxTokens {
            try Task.checkCancellation()
            var hidden = embedding[MLXArray(input)].expandedDimensions(axis: 0)
            for index in decoder.indices {
                hidden = decoder[index](hidden, cross: cross[index], cache: caches[index])
            }
            let last = finalNorm(hidden[0, -1])
            let token = argMax(matmul(last, embedding.T)).item(Int.self)
            if token == config.eosTokenId { break }
            tokens.append(token)
            input = [token]
        }
        return tokens
    }
}

private struct CohereDecoderLayer {
    let selfAttention: CohereAttention
    let crossAttention: CohereAttention
    let feedForward: CohereFeedForward
    let preSelf: (MLXArray) -> MLXArray
    let preCross: (MLXArray) -> MLXArray
    let preFeedForward: (MLXArray) -> MLXArray

    init(_ weights: CohereWeights, _ config: CohereASRConfig.Stack) throws {
        selfAttention = try CohereAttention(weights.child("self_attention"), config, layout: .decoder)
        crossAttention = try CohereAttention(weights.child("cross_attention"), config, layout: .cross)
        feedForward = try CohereFeedForward(weights.child("ffn"), config)
        preSelf = try weights.norm("self_norm", config.hiddenSize, config.rmsNormEps)
        preCross = try weights.norm("cross_norm", config.hiddenSize, config.rmsNormEps)
        preFeedForward = try weights.norm("ffn_norm", config.hiddenSize, config.rmsNormEps)
    }

    func callAsFunction(_ x: MLXArray, cross: CohereAttention.KV, cache: KVCacheSimple) -> MLXArray {
        let normalized = preSelf(x)
        let position = cache.offset
        let mask = cache.makeMask(n: x.dim(1))
        let kv = selfAttention.keyValue(normalized, position: position)
        let (keys, values) = cache.update(keys: kv.keys, values: kv.values)
        let attended = x + selfAttention.attend(selfAttention.query(normalized, position: position), (keys, values), mask: mask)
        let crossed = attended + crossAttention.attend(crossAttention.query(preCross(attended)), cross)
        return crossed + feedForward(preFeedForward(crossed))
    }
}
