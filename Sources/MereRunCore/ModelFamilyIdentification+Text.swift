import Foundation
import MereRunContract

extension ModelFamilyIdentifier {
    /// `text chat`'s family for a model id the contract does not list: an upstream repository, a
    /// local folder name, or an id that only a runtime's substring match claims. Checked in the
    /// order the command always used. Where the id can't say whether the checkpoint ships a vision
    /// tower, the answer is the vision-capable family, which takes every option its text-only
    /// sibling does. Anything no runtime claims falls through to the Qwen family, as it always has.
    public static func textChatFamily(matching model: String) -> MereRunCapabilityCatalog.TextChatFamily {
        if let lfm3 = LFM3Resources.matching(model) { return lfm3.family }
        if let local = lfm2Family(folder: model) { return local }
        let model = ManagedModelID.canonicalID(model)
        if model == Psi3ChatResources.defaultModelId {
            return .psi
        }
        if model == DiffusionGemmaResources.modelID {
            return .diffusionGemma
        }
        if SOVOmniResources.handles(modelSpec: model) || SOVOmniResources.localModelRoot(for: model) != nil {
            return .sovOmni
        }
        if Gemma4Resources.isMedGemma2(model), let id = ManagedModelCatalog.spec(for: model)?.id,
           let family = MereRunCapabilityCatalog.TextChatFamily(managedModel: id) {
            return family
        }
        if Gemma4Resources.handles(modelSpec: model) {
            return .gemma4Unified
        }
        if let inkling = Inkling2Resources.family(for: model) { return inkling }
        if NemoChonkResources.handles(modelSpec: model) { return .nemoChonk }
        if FlintResources.handles(modelSpec: model) { return .flint }
        if KolibriResources.handles(modelSpec: model) { return .kolibri }
        if LagunaResources.handles(modelSpec: model) {
            return .laguna
        }
        if ManagedModelCatalog.spec(for: model)?.validationKind == .codegenGGUF {
            return .gguf
        }
        if InklingResources.handles(modelSpec: model) {
            return .inkling
        }
        if MuseGlimmerResources.handles(modelSpec: model) {
            return .museGlimmer
        }
        if NemotronBoltResources.handles(modelSpec: model) { return .nemotronBolt }
        if NemotronOmniResources.handles(modelSpec: model) {
            return .nemotronOmni
        }
        if NemotronHResources.handles(modelSpec: model) {
            return .nemotronH
        }
        if ManagedModelCatalog.spec(for: model)?.id == LFM2Resources.a2b24BBF16ModelId {
            return .lfm2A2B
        }
        if LFM2Resources.handles(modelSpec: model) {
            return lfm2Family(folder: model) ?? .lfm2VL
        }
        if model == Q35Resources.bonsai25ModelId { return .bonsai25 }
        if model == Q35Resources.qwen4ThirtyFiveB4BitModelId { return .qwen4 }
        return Q35Resources.isQ38ModelId(model) ? .q38 : .q35VL
    }

    static let textProbes: [String: Probe] = [
        "text.chat": textChatProbe,
        "text.train-lora": textTrainLoRAProbe,
    ]

    static let textDefaultChoosers: [String: DefaultChooser] = [
        "text.chat": { candidates in
            let chosen = TextChatDefaultModel.currentID(forAudio: candidates.contains(SOVOmniResources.mixedModelID))
            return candidates.contains(chosen) ? chosen : candidates.first
        }
    ]

    /// The identifier's `text chat` probe. The Qwen fallthrough runs only a model with a Qwen
    /// profile, so any other id is unidentified and the command reports it.
    static func textChatProbe(model: String, invocation: MereRunCommandInvocation) -> MereRunModelIdentification? {
        let model = model.trimmingCharacters(in: .whitespacesAndNewlines)
        if let inkling = Inkling2Resources.family(for: model) { return .family(inkling.rawValue) }
        if NemoChonkResources.localModelRoot(for: model) != nil { return .family("nemochonk") }
        if FlintResources.localModelRoot(for: model) != nil { return .family("flint") }
        if KolibriResources.localModelRoot(for: model) != nil { return .family("kolibri") }
        if SOVOmniResources.localModelRoot(for: model) != nil { return .family("sov-omni") }
        if let lfm3 = LFM3Resources.matching(model) { return .family(lfm3.family.rawValue) }
        if let local = lfm2Family(folder: model) { return .family(local.rawValue) }
        let normalizedID = model.lowercased()
        let family = textChatFamily(matching: normalizedID)
        switch family {
        case .q35, .q35VL, .q38, .qwen4, .bonsai25:
            return Q35Resources.profile(for: normalizedID) == nil ? nil : .family(family.rawValue)
        case .lfm2, .lfm2A1B, .lfm2VL:
            return lfm2Family(folder: model).map { .family($0.rawValue) }
        default:
            return .family(family.rawValue)
        }
    }

    /// The LFM2.5 family of a local checkpoint, read from its config the way the runtime reads it:
    /// a vision tower, the 8-bit A1B mixture of experts (the one text LoRA adapters load on), or
    /// the rest. An id that is not a folder can't say, so the command decides when it runs.
    public static func lfm2Family(folder model: String) -> MereRunCapabilityCatalog.TextChatFamily? {
        guard model.hasPrefix("/") || model.hasPrefix(".") || model.hasPrefix("~") else { return nil }
        let path = (model as NSString).expandingTildeInPath
        let root = LFM2Resources.normalizedRootURL(URL(fileURLWithPath: path).standardizedFileURL)
        guard let data = try? Data(contentsOf: root.appendingPathComponent("config.json")),
              let modelType = try? JSONDecoder().decode(LFM2ModelTypeEnvelope.self, from: data).modelType else {
            return nil
        }
        if modelType == "lfm2_vl" { return .lfm2VL }
        guard modelType == "lfm2" || modelType == "lfm2_moe" else { return nil }
        guard let config = try? JSONDecoder().decode(LFM2Config.self, from: data) else { return nil }
        if config.isA2B24B { return .lfm2A2B }
        return config.modelType == "lfm2_moe" && config.quantization?.bits == 8 ? .lfm2A1B : .lfm2
    }

    /// The identifier's `text train-lora` probe: the trainer the command itself selects.
    static func textTrainLoRAProbe(model: String, invocation: MereRunCommandInvocation) -> MereRunModelIdentification? {
        let options = TextLoRATrainingOptions(data: "", output: "", model: model)
        return (try? options.resolvedTrainingFamily()).map { .family($0.contractFamily.rawValue) }
    }
}
