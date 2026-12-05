import MLX

extension Gemma4Generator {
    func sovOmniPrefill(
        prompt: SOVOmniPrompt, checkpoint: SOVOmniCheckpoint, config: SOVOmniConfig,
        cache: [Gemma4AttentionCache], progress: (@Sendable (ChatProgress) -> Void)?
    ) async throws -> Gemma4PrefillResult {
        let clips = try prompt.audio.enumerated().map { index, audio in
            progress?(.init(stage: .encoding, message: "Encoding audio clip \(index + 1)/\(prompt.audio.count)"))
            return try audio.embed(using: checkpoint, stackFactor: config.stackFactor)
        }
        let audio = concatenated(clips, axis: 1)
        let model = checkpoint.decoder
        var audioOffset = 0
        var logits: MLXArray?
        for start in stride(from: 0, to: prompt.tokens.count, by: Self.prefillChunkSize) {
            try Task.checkCancellation()
            let end = min(start + Self.prefillChunkSize, prompt.tokens.count)
            let tokens = prompt.tokens[start..<end]
            let input = MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count)
            var rows: [Int32] = []
            for token in tokens {
                let isAudio = token == config.audioTokenIndex
                rows.append(isAudio ? Int32(audioOffset) : 0)
                if isAudio { audioOffset += 1 }
            }
            let text = model.inputEmbeddings(for: input)
            let embedded = Self.mergeSOVOmniEmbeddings(
                text: text, audio: audio, input: input, rows: rows, marker: config.audioTokenIndex
            )
            let output = model.forwardEmbeddings(embedded, inputIDs: input, cache: cache, lastLogitsOnly: true)
            try MLX.checkedEval(output.logits)
            logits = output.logits
            await Task.yield()
        }
        guard let logits else { throw ChatRequestIssue("messages", "SOV-Omni needs a prompt.") }
        return Gemma4PrefillResult(logits: logits, hidden: nil, sharedKVStates: [:])
    }

    static func mergeSOVOmniEmbeddings(
        text: MLXArray, audio: MLXArray, input: MLXArray, rows: [Int32], marker: Int
    ) -> MLXArray {
        let projected = take(audio, MLXArray(rows), axis: 1).asType(text.dtype)
        // Gemma scales text embeddings. The projector already emits decoder-space audio embeddings.
        return which((input .== Int32(marker)).expandedDimensions(axis: -1), projected, text)
    }
}
