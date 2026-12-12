import MereRunCore

/// LTX 2.5 Distilled and DFR use separate ancestral noise streams, independent
/// of the initial latent noise shared by the two stages.
struct LTX25AncestralSeeds: Equatable {
    let coarse: Int
    let detail: Int

    init?(
        seed: Int,
        isLTX25: Bool,
        isFullTwoStage: Bool,
        usesHDRICLoRA: Bool,
        usesRetake: Bool,
        usesDubIt: Bool,
        hasReferenceVideos: Bool
    ) {
        guard isLTX25, !isFullTwoStage, !usesHDRICLoRA, !usesRetake,
              !usesDubIt, !hasReferenceVideos else { return nil }
        coarse = seed &+ 10_000
        detail = seed &+ 20_000
    }
}

extension LTXUnifiedAVGenerationOptions {
    // The compiled runner rebinds tensors into a plain block. Reversible LoRAs
    // live in Linear subclasses whose forward calls must execute on the real block.
    func resolvedExecution(reusableFull: Bool) -> LTXTransformerExecution {
        if !loras.isEmpty || dfr != nil { return .eager }
        if reusableFull, distilledLoRAStrengthStage1 != 0 || distilledLoRAStrengthStage2 != 0 {
            return .eager
        }
        return transformerExecution
    }
}
