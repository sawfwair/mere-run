import Foundation
import MereRunContract

/// Answers the contract's family resolver for models the contract does not list. An alias or
/// upstream repository id normalizes to its managed id; a local model goes to its capability's
/// probe, which wraps the detector the command itself uses and maps its answer to a contract
/// family id. The probes own "what is this folder"; the contract owns "what may this family take".
public enum ModelFamilyIdentifier {
    /// Inspects `model` for one capability: a family of that capability, the managed model the
    /// folder holds (an excluded one resolves to its reason), or `nil`.
    public typealias Probe = @Sendable (
        _ model: String, _ invocation: MereRunCommandInvocation
    ) -> MereRunModelIdentification?

    /// Picks the default model this machine runs among candidates that span families, the way
    /// the command itself picks it.
    public typealias DefaultChooser = @Sendable (_ candidates: [String]) -> String?

    /// Per-capability probes, keyed by capability id. Each domain declares its table in
    /// `ModelFamilyIdentification+<Domain>.swift` and lists it here; capability ids are disjoint.
    static let probes: [String: Probe] = domainProbes.reduce(into: [:]) { table, domain in
        table.merge(domain) { _, _ in preconditionFailure("Two model-family probes claim one capability.") }
    }

    private static let domainProbes: [[String: Probe]] = [
        geoProbes,
        imageProbes,
        musicProbes,
        soundEffectProbes,
        speechProbes,
        textProbes,
        videoProbes,
        [
            "vision.watch": { model, _ in
                let root = URL(fileURLWithPath: model, isDirectory: true)
                guard (try? MirageSession.loadConfiguration(from: root)) != nil else { return nil }
                return .family(MereRunCapabilityCatalog.MirageFamily.qwen35.rawValue)
            }
        ],
    ]

    public static func identify(
        capabilityID: String,
        model: String,
        invocation: MereRunCommandInvocation
    ) -> MereRunModelIdentification? {
        if let spec = ManagedModelCatalog.spec(for: model), spec.id != model,
           exactSpellingModels[capabilityID]?.contains(spec.id) != true {
            // Some commands also run checkpoints outside their declared model list.
            // Give an old ID the same runtime probe as its canonical spelling.
            if ManagedModelID.legacyAliases[model.lowercased()] != nil,
               let routing = MereRunCapabilityCatalog.command(id: capabilityID)?.routing,
               !routing.families.contains(where: { $0.models.contains(spec.id) }),
               !routing.identifiedModels.contains(spec.id), routing.excludedModel(id: spec.id) == nil {
                return probes[capabilityID]?(spec.id, invocation)
            }
            return .managedModel(spec.id)
        }
        return probes[capabilityID]?(model, invocation)
    }

    /// Per-capability machine defaults, keyed by capability id.
    static let defaultChoosers: [String: DefaultChooser] = [geoDefaultChoosers, textDefaultChoosers]
        .reduce(into: [:]) { table, domain in
            table.merge(domain) { _, _ in preconditionFailure("Two default choosers claim one capability.") }
        }

    /// The candidate a capability's machine-chosen default runs on this machine, or `nil` when
    /// the capability registers no chooser.
    public static func machineDefault(capabilityID: String, candidates: [String]) -> String? {
        defaultChoosers[capabilityID]?(candidates)
    }
}
