import MLX

protocol LFM3Verifier {
    func step(anchor: Int, offset: Int, budget: Int, history: ArraySlice<Int>, committed: [Int])
        throws -> (LFM3Tree, LFM3Sampler.Choices)
}

/// Portable MLX implementation. A pass is tentative until the host returns
/// the accepted path. The last pass of a request needs no cache update.
final class LFM3MLXVerifier: LFM3Verifier {
    let target: LFM3Target
    let draft: LFM3Draft?
    let cache, context: [LFM3History]
    let sampler: LFM3Sampler
    private var features: MLXArray?

    init(target: LFM3Target, draft: LFM3Draft?, history: [LFM3History], draftHistory: [LFM3History],
         sampler: LFM3Sampler) {
        self.target = target
        self.draft = draft
        self.cache = history
        self.context = draftHistory
        self.sampler = sampler
    }

    func step(anchor: Int, offset: Int, budget: Int, history: ArraySlice<Int>, committed: [Int])
        throws -> (LFM3Tree, LFM3Sampler.Choices) {
        if !committed.isEmpty {
            let rows = draft == nil ? nil : MLXArray(committed)
            for layer in cache { layer.commit(rows) }
            if let draft, let features, let rows {
                draft.append(features[rows], offset: offset - committed.count, history: context)
            }
        }
        let tree = draft?.propose(anchor: anchor, offset: offset, history: context,
                                  embedding: target.embedding, nodes: budget) ?? LFM3Tree(anchor: anchor)
        let layout = LFM3Layout(offset: offset, count: tree.tokens.count, tree: tree)
        let pass = target.forward(target.embedding[MLXArray(tree.tokens)], layout: layout, history: cache, capture: draft != nil)
        features = pass.features
        return (tree, sampler.choices(logits: target.logits(pass.hidden), history: history, tree: tree))
    }
}
