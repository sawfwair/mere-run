import Foundation

/// Ordered managed-model discovery and lookup. Family definitions stay in Core.
public enum ManagedModelCatalog {
    /// Preserve this order: repository aliases resolve to the first matching spec.
    public static let allSpecs: [ManagedModelSpec] =
        imageSpecs
            + chatSpecs
            + medGemma2Specs
            + speechSpecs
            + textUtilitySpecs
            + visionSpecs
            + musicSpecs
            + audioSpecs
            + soundEffectSpecs
            + videoSpecs
            + geoExpansionSpecs

    public static func apiProfile(for modelID: String) -> ManagedModelAPIProfile? {
        if let spec = spec(for: modelID), spec.apiAvailability == .cliOnly {
            return nil
        }
        return spec(for: modelID)?.apiProfile
            ?? ManagedModelAPIProfile.companion(modelID: modelID, category: nil)
    }

    public static var allModelIDs: [String] {
        allSpecs.map(\.id)
    }

    public static func spec(for id: String) -> ManagedModelSpec? {
        let normalized = id.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if let exact = specsByExactID[ManagedModelID.canonicalID(normalized)] {
            return exact
        }
        return allKnownSpecs.first {
            $0.upstreamRepoId?.lowercased() == normalized
        }
    }

    public static func spec(forExactID id: String) -> ManagedModelSpec? {
        let normalized = id.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return specsByExactID[ManagedModelID.canonicalID(normalized)]
    }

    public static func missingHubSourceMessage(for modelId: String) -> String {
        "Model \(modelId) does not have a Hugging Face Hub source in this public build. Install it from a local path or choose a model listed by `mere.run model capabilities --recommended`."
    }

    public static let allKnownSpecs: [ManagedModelSpec] = allSpecs + companionSpecs

    private static let specsByExactID: [String: ManagedModelSpec] = {
        Dictionary(uniqueKeysWithValues: allKnownSpecs.map { ($0.id, $0) })
    }()
}
