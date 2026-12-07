import Foundation

package struct CohereASRConfig: Decodable {
    package struct Alignment: Decodable {
        let wordTimestampLayer: Int
        let wordBoundaryLayer: Int
        let vocabSize: Int
        let hiddenSize: Int
        let kernelSize: Int
        let wordBoundaryDilations: [Int]
    }

    struct RoPE: Decodable {
        let ropeType: String
        let ropeTheta: Float
    }

    struct Stack: Decodable {
        let hiddenSize: Int
        let numHiddenLayers: Int
        let numAttentionHeads: Int
        let numKeyValueHeads: Int?
        let headDim: Int?
        let maxPositionEmbeddings: Int?
        let intermediateSize: Int
        let rmsNormEps: Float
        let ropeParameters: RoPE
        let hiddenAct: String

        var dimensions: Int { headDim ?? hiddenSize / numAttentionHeads }
    }

    let modelType: String
    let encoderConfig: Stack
    let decoderConfig: Stack
    let alignmentHeadConfig: Alignment
    let vocabSize: Int
    let tieWordEmbeddings: Bool
    package let decoderStartTokenId: Int
    package let eosTokenId: Int
    package var maxDecoderPositions: Int { decoderConfig.maxPositionEmbeddings ?? 4096 }

    package static func load(from root: URL) throws -> Self {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let config = try decoder.decode(Self.self, from: Data(contentsOf: root.appendingPathComponent("config.json")))
        let encoder = config.encoderConfig
        let text = config.decoderConfig
        let alignment = config.alignmentHeadConfig
        guard config.modelType == "cohere_asr_v2", config.tieWordEmbeddings,
              [encoder, text].allSatisfy({ stack in
                  stack.numAttentionHeads > 0 && stack.numHiddenLayers > 0 && stack.hiddenSize > 0
                      && stack.intermediateSize > 0 && stack.dimensions > 0 && stack.dimensions.isMultiple(of: 2)
                      && stack.numAttentionHeads.isMultiple(of: max(1, stack.numKeyValueHeads ?? stack.numAttentionHeads))
                      && stack.hiddenAct == "silu" && stack.ropeParameters.ropeType == "default"
              }),
              (0..<encoder.numHiddenLayers).contains(alignment.wordTimestampLayer),
              (0..<encoder.numHiddenLayers).contains(alignment.wordBoundaryLayer),
              alignment.vocabSize > 0, alignment.hiddenSize > 0, alignment.kernelSize == 5,
              config.maxDecoderPositions > 6,
              alignment.wordBoundaryDilations.allSatisfy({ $0 > 0 }),
              config.vocabSize > 0, (0..<config.vocabSize).contains(config.decoderStartTokenId),
              (0..<config.vocabSize).contains(config.eosTokenId) else {
            throw CohereASRCheckpointError.invalidConfiguration
        }
        return config
    }
}

enum CohereASRCheckpointError: LocalizedError {
    case invalidConfiguration
    case invalidTensor(String)

    var errorDescription: String? {
        switch self {
        case .invalidConfiguration: "Unsupported Cohere Transcribe 2 checkpoint configuration."
        case .invalidTensor(let name): "Missing or incompatible Cohere Transcribe 2 tensor \(name)."
        }
    }
}
