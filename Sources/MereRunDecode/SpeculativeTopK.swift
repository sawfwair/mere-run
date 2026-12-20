import MLX

/// Verify a block of sparse proposals against independent target distributions.
/// Top-k is a threshold, so ties can extend the support past k. Keep extra
/// columns and use the full sampler if any mass would be lost at that edge.
package struct SpeculativeTopK {
    package let ids: MLXArray
    package let probabilities: MLXArray
    package let overflow: MLXArray

    package struct Decision {
        package let acceptance: [Float]
        /// One residual draw per proposal, then one target draw for the bonus token.
        package let replacements: [Int]
    }

    package init?(logits: MLXArray, config: GenerationConfig) {
        let k = config.topK
        let vocabulary = logits.dim(-1)
        guard config.temperature > 0, (1...128).contains(k), k < vocabulary,
              !config.hasActivePenalties, config.bannedTokens.isEmpty else { return nil }
        let scores = logits.reshaped(-1, vocabulary)
        let width = min(vocabulary, max(k + 16, k * 2))
        let start = vocabulary - width
        let sorted = argSort(scores, axis: -1)
        ids = sorted[0..., start...].asType(.int32)
        let top = takeAlong(scores, ids, axis: -1).asType(.float32)
        let threshold = top[0..., (width - k)..<(width - k + 1)]
        if start > 0 {
            let previous = takeAlong(scores, sorted[0..., (start - 1)..<start], axis: -1)
            overflow = (previous .>= threshold).any()
        } else {
            overflow = MLXArray(false)
        }
        let masked = MLX.where(top .>= threshold, top, MLXArray(-Float.infinity))
        var mass = softmax(masked / config.temperature, axis: -1)
        if config.topP > 0 && config.topP < 1 {
            mass = MLX.where(cumsum(mass, axis: -1) .> (1 - config.topP), mass, MLXArray(Float(0)))
        }
        mass = applyingMinP(probabilities: mass, minP: config.minP)
        probabilities = mass / mass.sum(axis: -1, keepDims: true)
    }

    /// The proposal ids in each row are unique. Subtract the drafter's mass
    /// only on the target support, since max(p - q, 0) is zero everywhere else.
    package func verify(tokens: MLXArray, candidates: MLXArray, draft: MLXArray) -> Decision? {
        let count = tokens.size
        let targetIDs = ids[0..<count, 0...]
        let targetMass = probabilities[0..<count, 0...]
        let draftIDs = candidates.reshaped(count, -1)
        let draftMass = draft.reshaped(count, -1)
        let selected = tokens.reshaped(count, 1)
        let p = (targetMass * (targetIDs .== selected)).sum(axis: -1)
        let q = (draftMass * (draftIDs .== selected)).sum(axis: -1)
        let acceptance = minimum(p / maximum(q, Float.leastNonzeroMagnitude), Float(1))
        let matches = targetIDs.expandedDimensions(axis: -1) .== draftIDs.expandedDimensions(axis: 1)
        let deduction = (matches * draftMass.expandedDimensions(axis: 1)).sum(axis: -1)
        let residual = maximum(targetMass - deduction, Float(0))
        // A zero residual implies certain acceptance. Keep unused rows sampleable.
        let valid = MLX.where(residual.sum(axis: -1, keepDims: true) .> 0, residual, targetMass)
        let draws = categorical(categoricalLogits(probabilities: concatenated(
            [valid, probabilities[count..., 0...]], axis: 0
        )))
        let picked = takeAlong(ids, draws.expandedDimensions(axis: -1), axis: -1)
        MLX.eval(overflow, acceptance, picked)
        guard !overflow.item(Bool.self) else { return nil }
        return Decision(acceptance: acceptance.asArray(Float.self),
                        replacements: picked.asArray(Int32.self).map(Int.init))
    }
}
