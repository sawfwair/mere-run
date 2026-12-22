#if !os(iOS)
import Foundation
import MereRunQwenModel
import MLX

extension Clef2Catalog {
    // The original Transformers checkpoint has separate residual injections,
    // zero-centered RMSNorm weights and fused gate/up experts. PLE uses disk rows and
    // deterministic hash buffers. Neither vision nor MTP is part of text loading.
    static func mapWeight(_ key: String, _ value: MLXArray) -> [(String, MLXArray)] {
        guard !key.contains(".ple.ple_embedding."), let mapped = Q35Generator.mapTextWeightKey(key) else { return [] }
        if let split = Q35Generator.splitMappedExpertGateUpWeight(mapped, value) { return split }
        if mapped.hasSuffix(".conv1d.weight") {
            return [(mapped, Q35Generator.normalizedLinearAttentionConv1DWeight(value))]
        }
        return [(Q35Generator.normalizeMappedExpertWeightKey(mapped), value)]
    }

    static func expectedParameters(_ model: Q35Model) -> Set<String> {
        // Hyper-connections replace the ordinary decoder and final RMS norms.
        Set(model.hybridCheckpointParameters().map(\.0).filter {
            $0 != "model.norm.weight" && !$0.hasSuffix(".input_layernorm.weight") && !$0.hasSuffix(".post_attention_layernorm.weight")
        })
    }

    package static func loadWeights(into model: Q35Model, root: URL) throws {
        let indexURL = root.appending(path: "model.safetensors.index.json")
        let index = try JSONDecoder().decode(HFSafetensorsIndex.self, from: Data(contentsOf: indexURL))
        let text = model.config.textConfig
        let packing = model.config.quantization
        let layout: Q38DiskNGramTable.Layout = packing == nil ? .bf16RowShards(text.splitNgramParts) : .rowShards(text.splitNgramParts)
        for (layer, target) in zip(text.pleLayerIds, model.q38NGramEmbeddings) {
            let table = try Q38DiskNGramTable(
                indexURL: indexURL, base: "model.language_model.layers.\(layer - 1).ple.ple_embedding.ngram_embedding",
                layout: layout,
                dimensions: text.pleEmbeddingDimensions / target.headRowCounts.count, minimumRowCount: target.minimumRowCount
            )
            if let packing, table.groupSize != packing.groupSize || table.bits != packing.bits {
                throw ClefError.invalidWeights("Clef 2 n-gram packing differs from config.json.")
            }
            target.installDiskTable(table)
        }
        model.useTransformersQwen4Norms()
        var pending = expectedParameters(model)
        func loadShard(_ name: String) throws {
            try SafetensorsStreamingLoader.applyWeightsStreaming(
                url: root.appending(path: name), to: model, verify: [.shapeMismatch],
                include: { key in
                    index.weightMap[key] == name && !key.contains(".ple.ple_embedding.") && Q35Generator.mapTextWeightKey(key) != nil
                },
                mapper: { key, value in
                    let updates = mapWeight(key, value).filter { path, array in
                        let packed = packing != nil && path.contains(".switch_mlp.") && path.hasSuffix(".weight")
                        return array.dtype == (packed ? .uint32 : .bfloat16)
                    }
                    for (path, _) in updates { pending.remove(path) }
                    return updates
                }, batchSize: 8
            )
        }
        for name in index.shardFilenames {
            try Task.checkCancellation()
            // FileHandle reads can keep autoreleased copies of all 70 GB
            // of dense weights alive until the outer inference task returns.
            #if canImport(ObjectiveC)
            try autoreleasepool { try loadShard(name) }
            #else
            try loadShard(name)
            #endif
        }
        if let missing = pending.sorted().first {
            throw ClefError.invalidWeights("Missing Clef 2 backbone parameter: \(missing)")
        }
    }
}
#endif
