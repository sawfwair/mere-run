import Foundation
import MereRunCore
import MLX
import MLXNN

extension LTXDiffusionVideoDecoder {
    public static func load(
        weightsURL: URL,
        dtype: DType = .bfloat16,
        fileManager: FileManager = .default
    ) throws -> LTXDiffusionVideoDecoder {
        guard fileManager.fileExists(atPath: weightsURL.path) else {
            throw LTXDiffusionVideoDecoderError.missingWeights(weightsURL)
        }
        let decoder = LTXDiffusionVideoDecoder()
        let statistics = try loadLTXVideoLatentStatistics(weightsURL: weightsURL)
        if let mean = statistics.mean { decoder.latentsMean = mean }
        if let std = statistics.std { decoder.latentsStd = std }
        try SafetensorsStreamingLoader.applyWeightsStreaming(
            url: weightsURL,
            to: decoder,
            dtype: dtype,
            verify: [.noUnusedKeys, .shapeMismatch],
            include: { $0.hasPrefix("decoder.") && $0 != "decoder.type_emb" },
            mapper: { key, value in
                mapLTXDiffusionVideoDecoderWeight(key: key, value: value, dtype: dtype)
            },
            batchSize: 16
        )
        return decoder
    }
}
