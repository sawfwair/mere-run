import MLX
import MLXNN

extension Gemma4TextCausalLM {
    /// Explicit prefix-vocabulary screen; token IDs retain their global row numbers.
    package func makeRestrictedDraftHead(count: Int) -> Linear {
        Linear(weight: languageModel.embedTokens.weight[..<min(count, config.vocabSize)], bias: nil)
    }
    package func makeRestrictedDraftHead(tokenIDs: MLXArray) -> Linear {
        Linear(weight: take(languageModel.embedTokens.weight, tokenIDs, axis: 0), bias: nil)
    }
    /// A separate draft-only head. Target embedding and output parameters remain unchanged.
    package func makeQuantizedDraftHead(groupSize: Int = 64) -> QuantizedLinear {
        QuantizedLinear(weight: languageModel.embedTokens.weight, bias: nil, groupSize: groupSize, bits: 8)
    }

    package func softcapOutputLogits(_ logits: MLXArray) -> MLXArray { applyFinalSoftcap(logits) }

    /// Unscaled embedding rows for external diffusion drafters.
    package func rawInputEmbeddings(_ ids: MLXArray) -> MLXArray {
        languageModel.embedTokens(ids.asType(.int32))
    }

    /// Project already-normalized external hidden states, without applying target RMSNorm.
    package func outputLogits(_ hidden: MLXArray) -> MLXArray {
        applyFinalSoftcap(languageModel.embedTokens.asLinear(hidden))
    }

    package func forwardEmbeddings(
        _ embeddings: MLXArray, inputIDs: MLXArray,
        cache: [Gemma4AttentionCache], captureLayerIndices: Set<Int> = [], lastLogitsOnly: Bool = false
    ) -> (logits: MLXArray, states: [Int: MLXArray]) {
        let result = languageModel.forwardDetailed(
            embeddings: embeddings, inputIds: inputIDs, cache: cache,
            captureSharedKV: false, captureLayerIndices: captureLayerIndices
        )
        let hidden = lastLogitsOnly ? result.hidden[0..., (-1)..., 0...] : result.hidden
        return (outputLogits(hidden), result.capturedLayerStates)
    }

}

extension Gemma4TextCausalLM {
    /// Media rows replace the corresponding prompt tokens. PLE uses the pad token
    /// for their token-identity term and the projected media for its context term.
    package func prefillMedia(
        tokens: [Int], media: [(tokenID: Int, embeddings: MLXArray)],
        visionTokenIDs: Set<Int>, cache: [Gemma4AttentionCache]
    ) throws -> MLXArray {
        var nextRow: [Int: Int] = [:]
        var endRow: [Int: Int] = [:]
        var rowCount = 0
        for (tokenID, features) in media {
            nextRow[tokenID] = rowCount
            rowCount += features.dim(0)
            endRow[tokenID] = rowCount
        }

        var ids: [Int32] = []
        var replacementRows: [Int32] = []
        for token in tokens {
            if let row = nextRow[token], let limit = endRow[token], row < limit {
                replacementRows.append(Int32(row))
                nextRow[token] = row + 1
                ids.append(Int32(config.padTokenId ?? 0))
            } else {
                replacementRows.append(-1)
                ids.append(Int32(token))
            }
        }
        guard nextRow == endRow else {
            throw Gemma4Error.unsupportedConfiguration("The prompt is missing MedGemma media tokens.")
        }
        let input = MLXArray(ids, [1, ids.count])
        let text = languageModel.embeddings(inputIds: input)
        let rows = MLXArray(replacementRows)
        let features = concatenated(media.map(\.embeddings), axis: 0).asType(text.dtype)
        let mediaRows = take(features, maximum(rows, MLXArray(Int32(0))), axis: 0)
        let mask = (rows .>= MLXArray(Int32(0))).reshaped(1, ids.count, 1)
        let merged = MLX.where(mask, mediaRows.expandedDimensions(axis: 0), text)
        let tokenTypes: MLXArray? = if config.useBidirectionalAttention == "vision" {
            MLXArray(tokens.map { Int32(visionTokenIDs.contains($0) ? 1 : 0) }, [1, ids.count])
        } else {
            nil
        }
        let hidden = languageModel.forwardDetailed(
            embeddings: merged, inputIds: input, cache: cache, mmTokenTypeIds: tokenTypes, captureSharedKV: false
        ).hidden
        return outputLogits(hidden[0..., (-1)..., 0...])
    }
}
