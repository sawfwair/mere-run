import AppKit
import MereRunContract
import UniformTypeIdentifiers

// The composer's declarative surface: which attachment slots and which parameter chips each
// prompt mode shows, and how each maps onto `StudioDraft`. The views in `StudioComposer.swift`
// render from these declarations, so a mode's essentials live in one place and are testable
// without SwiftUI.

// MARK: - Attachment slots

/// A draft an attachment well can write into: the prompt tasks' `StudioDraft` (a typed field per
/// slot) and the specialist tasks' `StudioTaskDraft` (a contract flag or positional per slot).
/// The well, the canvas drop target, and the paste handler are written once over this.
package protocol StudioAttachmentDraft {
    /// What the slot's storage holds: one path, or newline-separated paths for a list slot.
    func attachmentText(for storage: StudioAttachmentSlot.Storage) -> String
    mutating func setAttachmentText(_ text: String, for storage: StudioAttachmentSlot.Storage)
    /// Settings that follow an attachment so the slot is never silently ignored (a cloned voice
    /// needs clone mode). Most drafts have none.
    mutating func didAttach(to slot: StudioAttachmentSlot)
    /// The files a batching slot (`StudioAttachmentSlot.batches`) runs one at a time: two or
    /// more, the first of them also held in the slot itself; empty while the slot holds one file
    /// or none.
    var batchInputPaths: [String] { get set }
}

/// One slot in the composer's attachment well, bound to a draft field, a contract flag, or a
/// positional argument.
package struct StudioAttachmentSlot: Identifiable, Equatable {
    package enum Storage: Equatable {
        /// One path in one draft field; attaching replaces it.
        case path(WritableKeyPath<StudioDraft, String>)
        /// Newline-separated paths in one draft field; attaching appends, the slot previews the first.
        case pathList(WritableKeyPath<StudioDraft, String>)
        /// One path in a contract option of a `StudioTaskDraft` (`--cameras`, `--second`).
        case flag(String)
        /// A repeatable file option, one path per line (`--view`).
        case flagList(String)
        /// One positional argument, by the index the contract declares it at.
        case argument(Int)
        /// A repeatable positional: every argument from `index` on, in order (`images`).
        case argumentList(Int)
    }

    package let id: String
    /// The empty slot's caption ("Reference"); a filled slot shows its file name instead.
    package let label: String
    package let acceptedTypes: [UTType]
    package let storage: Storage
    /// The task cannot run without this slot filled.
    package var isRequired = false
    /// A per-turn attachment (Chat's image): the well stays collapsed to the paperclip until
    /// something is attached, so an empty slot never sits above every message.
    package var isTransient = false
    /// The slot takes one file per run, and several files dropped, pasted, or picked into it
    /// become a batch that runs once per file (`batchesRuns(for:)` decides).
    package var batches = false

    package init(
        id: String,
        label: String,
        acceptedTypes: [UTType],
        storage: Storage,
        isRequired: Bool = false,
        isTransient: Bool = false,
        batches: Bool = false
    ) {
        self.id = id
        self.label = label
        self.acceptedTypes = acceptedTypes
        self.storage = storage
        self.isRequired = isRequired
        self.isTransient = isTransient
        self.batches = batches
    }

    package var allowsMultiple: Bool {
        switch storage {
        case .pathList, .flagList, .argumentList: return true
        case .path, .flag, .argument: return false
        }
    }

    /// The paths this slot currently holds, in order.
    package func paths<Draft: StudioAttachmentDraft>(in draft: Draft) -> [String] {
        let text = draft.attachmentText(for: storage)
        guard allowsMultiple else {
            let value = text.trimmingCharacters(in: .whitespacesAndNewlines)
            return value.isEmpty ? [] : [value]
        }
        return Self.separatedPaths(text)
    }

    package func isFilled<Draft: StudioAttachmentDraft>(in draft: Draft) -> Bool {
        !paths(in: draft).isEmpty
    }

    /// The caption shown beside the slot: the file name when filled, "12 files" for a batch, the
    /// slot label otherwise.
    package func caption<Draft: StudioAttachmentDraft>(in draft: Draft) -> String {
        if isBatched(in: draft) { return "\(draft.batchInputPaths.count) files" }
        let paths = paths(in: draft)
        guard let first = paths.first else { return label }
        let name = URL(fileURLWithPath: first).lastPathComponent
        return paths.count > 1 ? "\(name) +\(paths.count - 1)" : name
    }

    /// Whether a dropped or pasted file belongs in this slot. A folder slot takes any directory;
    /// a file slot with no declared types takes any file.
    package func accepts(_ url: URL) -> Bool {
        Self.accepts(url, acceptedTypes: acceptedTypes)
    }

    /// The rule behind `accepts`, for an entry point that declares types without a slot (a
    /// contract path row).
    package static func accepts(_ url: URL, acceptedTypes: [UTType]) -> Bool {
        guard url.isFileURL else { return false }
        if acceptedTypes.contains(.folder) {
            return (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
        }
        guard let type = UTType(filenameExtension: url.pathExtension) else { return false }
        return acceptedTypes.contains { type.conforms(to: $0) }
    }

    /// Stores `urls` in the slot: a single-path slot keeps the first, a list slot appends them all.
    /// A batching slot given several files makes them its batch, and adds to a batch it holds.
    package func attach<Draft: StudioAttachmentDraft>(_ urls: [URL], to draft: inout Draft) {
        let incoming = urls.filter(accepts).map(\.path)
        guard !incoming.isEmpty else { return }
        if batches, incoming.count > 1 || isBatched(in: draft) {
            setBatch((isBatched(in: draft) ? draft.batchInputPaths : []) + incoming, in: &draft)
        } else if allowsMultiple {
            let existing = Self.separatedPaths(draft.attachmentText(for: storage))
            draft.setAttachmentText(
                (existing + incoming.filter { !existing.contains($0) }).joined(separator: "\n"),
                for: storage
            )
        } else {
            draft.setAttachmentText(incoming[0], for: storage)
        }
        draft.didAttach(to: self)
    }

    package func clear<Draft: StudioAttachmentDraft>(in draft: inout Draft) {
        draft.setAttachmentText("", for: storage)
        if batches { draft.batchInputPaths = [] }
    }

    package static func separatedPaths(_ raw: String) -> [String] {
        raw.components(separatedBy: .newlines)
            .flatMap { $0.split(separator: ",", omittingEmptySubsequences: true) }
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
    }
}

extension Array where Element == StudioAttachmentSlot {
    /// The slot a file dropped on the canvas or pasted with ⌘V lands in: the first empty slot
    /// that accepts it, else the first slot that accepts it.
    package func slot<Draft: StudioAttachmentDraft>(for url: URL, in draft: Draft) -> StudioAttachmentSlot? {
        let accepting = filter { $0.accepts(url) }
        return accepting.first { !$0.isFilled(in: draft) } ?? accepting.first
    }
}

extension StudioAttachmentDraft {
    /// Routes each dropped file to the slot it belongs in. Returns whether anything was attached.
    /// Files that land in a batching slot after it is filled — the second audio file on
    /// Transcribe, not the second picture that fills Compare's candidate — join it as a batch.
    @discardableResult
    package mutating func attach(dropped urls: [URL], slots: [StudioAttachmentSlot]) -> Bool {
        var attached = false
        let batchSlot = slots.first(where: \.batches)
        var batched: [URL] = []
        for url in urls {
            guard let slot = slots.slot(for: url, in: self) else { continue }
            attached = true
            if slot.id == batchSlot?.id {
                // The first fills the slot, so the files after it route past a filled slot the
                // way they always have.
                if batched.isEmpty { slot.attach([url], to: &self) }
                batched.append(url)
            } else {
                slot.attach([url], to: &self)
            }
        }
        if let batchSlot, batched.count > 1 { batchSlot.attach(batched, to: &self) }
        return attached
    }
}

extension StudioDraft: StudioAttachmentDraft {
    package var batchInputPaths: [String] {
        get { batchInputs ?? [] }
        set { batchInputs = newValue.isEmpty ? nil : newValue }
    }

    package func attachmentText(for storage: StudioAttachmentSlot.Storage) -> String {
        switch storage {
        case .path(let keyPath), .pathList(let keyPath):
            return self[keyPath: keyPath]
        case .flag, .flagList, .argument, .argumentList:
            // The prompt tasks bind typed fields, never contract flags.
            return ""
        }
    }

    package mutating func setAttachmentText(_ text: String, for storage: StudioAttachmentSlot.Storage) {
        switch storage {
        case .path(let keyPath) where keyPath == \StudioDraft.inputPath:
            // The input change clears the prompts drawn on the previous picture.
            replaceInput(text)
        case .path(let keyPath), .pathList(let keyPath):
            self[keyPath: keyPath] = text
        case .flag, .flagList, .argument, .argumentList:
            break
        }
    }
}

extension StudioMode {
    /// The attachment slots this mode's composer declares, in well order, the first marked when
    /// it batches (`StudioAttachmentSlot.batchesRuns(for:)`).
    package var attachmentSlots: [StudioAttachmentSlot] {
        declaredAttachmentSlots.markingBatchInput(for: task)
    }

    private var declaredAttachmentSlots: [StudioAttachmentSlot] {
        switch self {
        case .createImage:
            return [
                StudioAttachmentSlot(id: "input", label: "Input", acceptedTypes: [.image], storage: .path(\.inputPath)),
                StudioAttachmentSlot(
                    id: "references", label: "Reference", acceptedTypes: [.image],
                    storage: .pathList(\.referenceImagePaths)
                ),
            ]
        case .video:
            return [
                StudioAttachmentSlot(id: "startFrame", label: "Start frame", acceptedTypes: [.image], storage: .path(\.inputPath)),
                StudioAttachmentSlot(id: "endFrame", label: "End frame", acceptedTypes: [.image], storage: .path(\.endImagePath)),
                StudioAttachmentSlot(id: "audio", label: "Audio", acceptedTypes: [.audio], storage: .path(\.audioPath)),
            ]
        case .music:
            return [
                StudioAttachmentSlot(id: "source", label: "Source", acceptedTypes: [.audio], storage: .path(\.musicSourceAudio)),
                StudioAttachmentSlot(
                    id: "timbre", label: "Timbre reference", acceptedTypes: [.audio],
                    storage: .pathList(\.musicReferenceAudioPaths)
                ),
            ]
        case .speak:
            return [
                StudioAttachmentSlot(id: "referenceAudio", label: "Reference audio", acceptedTypes: [.audio], storage: .path(\.refAudioPath)),
            ]
        case .chat:
            // One turn's attachments. The model's family decides which of them it reads
            // (`attachmentSlots(for:source:)`), so a text-only model offers none.
            return [
                StudioAttachmentSlot(
                    id: "image", label: "Image", acceptedTypes: [.image], storage: .path(\.inputPath),
                    isTransient: true
                ),
                StudioAttachmentSlot(
                    id: "chatAudio", label: "Audio", acceptedTypes: [.audio], storage: .path(\.chatAudioPathText),
                    isTransient: true
                ),
                StudioAttachmentSlot(
                    id: "chatVideo", label: "Video", acceptedTypes: [.movie, .video],
                    storage: .path(\.chatVideoPathText), isTransient: true
                ),
            ]
        case .readImage, .findObjects, .segment:
            return [
                StudioAttachmentSlot(id: "input", label: "Image", acceptedTypes: [.image], storage: .path(\.inputPath), isRequired: true),
            ]
        case .track:
            return [
                StudioAttachmentSlot(
                    id: "input", label: "Video", acceptedTypes: [.movie, .video],
                    storage: .path(\.inputPath), isRequired: true
                ),
            ]
        case .listen:
            return [
                StudioAttachmentSlot(id: "input", label: "Audio", acceptedTypes: [.audio], storage: .path(\.inputPath), isRequired: true),
            ]
        case .code, .sfx:
            return []
        }
    }

    /// The contract flag an attachment slot fills: the option whose binding stores the slot's
    /// draft field. nil for a slot that fills the command's positional input instead.
    package func attachmentFlag(for slot: StudioAttachmentSlot) -> String? {
        let field: PartialKeyPath<StudioDraft>
        switch slot.storage {
        case .path(let keyPath), .pathList(let keyPath): field = keyPath
        case .flag, .flagList, .argument, .argumentList: return nil
        }
        return StudioContractBindings.bindings(for: self).first { $0.value.storage == field }?.key
    }

    /// The wells the model the draft runs takes. A file in a well the model does not take stays in
    /// the draft, so switching back shows it again, but the run leaves it out.
    package func attachmentSlots(for draft: StudioDraft, source: StudioScopeSource) -> [StudioAttachmentSlot] {
        guard let scope = source.scope(mode: self, draft: draft) else { return attachmentSlots }
        let slots = attachmentSlots.filter { slot in attachmentFlag(for: slot).map(scope.allows) ?? true }
        if self == .video, scope.supportsVideoDirection, draft.videoDirection != nil,
           draft.videoWorkflow != .text {
            return draft.videoInputs(from: slots)
        }
        return slots
    }

    /// Whether the composer shows the well: any non-transient slot, or a transient one that is filled.
    package func showsAttachmentWell(for draft: StudioDraft, source: StudioScopeSource) -> Bool {
        !wellSlots(for: draft, source: source).isEmpty
    }

    /// The slots the well draws: every slot the model takes that is not transient or is filled,
    /// then each filled transient slot the model does not take (`unreadAttachmentSlots`), so a
    /// file the run would refuse stays in view and can be removed.
    package func wellSlots(for draft: StudioDraft, source: StudioScopeSource) -> [StudioAttachmentSlot] {
        attachmentSlots(for: draft, source: source).filter { !$0.isTransient || $0.isFilled(in: draft) }
            + unreadAttachmentSlots(for: draft, source: source)
    }

    /// The filled per-turn slots (Chat's image, audio, and video) whose flag the model the draft
    /// runs does not take. A run refuses them (`StudioCommandError.unreadAttachment`) rather than
    /// leave the file out without saying so.
    package func unreadAttachmentSlots(for draft: StudioDraft, source: StudioScopeSource) -> [StudioAttachmentSlot] {
        guard let scope = source.scope(mode: self, draft: draft) else { return [] }
        return unreadAttachmentSlots(for: draft, scope: scope)
    }

    package func unreadAttachmentSlots(for draft: StudioDraft, scope: StudioOptionScope) -> [StudioAttachmentSlot] {
        attachmentSlots.filter { slot in
            slot.isTransient && slot.isFilled(in: draft) && attachmentFlag(for: slot).map(scope.allows) == false
        }
    }

    /// The per-turn slots the composer's paperclip offers: Chat's slots the model reads that are
    /// still empty. One open panel takes a file for each, routed by type as a drop is.
    package func paperclipSlots(for draft: StudioDraft, source: StudioScopeSource) -> [StudioAttachmentSlot] {
        attachmentSlots(for: draft, source: source).filter { $0.isTransient && !$0.isFilled(in: draft) }
    }

    /// The slot a file dropped on the canvas or pasted with ⌘V lands in: the first empty slot
    /// that accepts it, else the first slot that accepts it.
    package func attachmentSlot(
        for url: URL,
        in draft: StudioDraft,
        source: StudioScopeSource
    ) -> StudioAttachmentSlot? {
        attachmentSlots(for: draft, source: source).slot(for: url, in: draft)
    }
}

extension StudioDraft {
    /// Chat's audio and video as the attachment slots and contract bindings read and write them:
    /// a path, or "" for none, stored as nil so a draft without them encodes as before.
    package var chatAudioPathText: String {
        get { chatAudioPath ?? "" }
        set { chatAudioPath = newValue.isBlank ? nil : newValue }
    }

    package var chatVideoPathText: String {
        get { chatVideoPath ?? "" }
        set { chatVideoPath = newValue.isBlank ? nil : newValue }
    }

    /// Routes each dropped file to the slot it belongs in. Returns whether anything was attached.
    @discardableResult
    package mutating func attach(dropped urls: [URL], for mode: StudioMode, source: StudioScopeSource) -> Bool {
        attach(dropped: urls, slots: mode.attachmentSlots(for: self, source: source))
    }

    /// Settings that follow an attachment so the slot is never silently ignored: LTX audio
    /// needs the audio+video output, and a cloned voice needs clone mode.
    package mutating func didAttach(to slot: StudioAttachmentSlot) {
        switch slot.id {
        case "startFrame" where videoDirection?.workflow == .text:
            direction.workflow = .image
        case "endFrame" where videoDirection?.workflow == .image || videoDirection?.workflow == .text:
            direction.workflow = .endpoints
        case "audio" where slot.storage == .path(\.audioPath):
            if videoDirection != nil { direction.workflow = .audio }
            videoQuality = .final
            videoOutputMode = .audioVideo
        case "referenceAudio":
            voiceMode = "clone"
        default:
            break
        }
    }
}

// MARK: - Chips

/// One essential parameter shown as an editable chip under the prompt.
package enum StudioComposerChipKind: String, CaseIterable, Identifiable {
    case dimensions
    case duration
    case steps
    case seed
    case threshold
    case readImageAction
    case voiceMode
    case thinking
    case model

    package var id: String { rawValue }

    /// What VoiceOver calls the chip, as the menu chips name themselves.
    package var accessibilityTitle: String {
        switch self {
        case .dimensions: return "Size"
        case .duration: return "Length"
        case .steps: return "Steps"
        case .seed: return "Seed"
        case .threshold: return "Threshold"
        case .readImageAction: return "Operation"
        case .voiceMode: return "Voice"
        case .thinking: return "Thinking"
        case .model: return "Model"
        }
    }

    /// The flags the chip edits for `mode`: the composite editor of the same name where the mode
    /// declares one (seconds-or-frames writes `--duration` and `--num-frames`), else the chip's
    /// own option. Read Image's task chip picks the command rather than one of its flags.
    package func flags(for mode: StudioMode) -> [String] {
        if let override = StudioContractOverrideID(rawValue: rawValue),
           let declared = StudioContractOverrides.overrides(for: mode).first(where: { $0.id == override }) {
            return declared.flags
        }
        switch self {
        case .dimensions: return ["--width", "--height"]
        case .duration: return ["--duration"]
        case .steps: return ["--steps"]
        case .seed: return ["--seed"]
        case .threshold: return ["--threshold"]
        case .readImageAction: return []
        case .voiceMode: return ["--mode"]
        case .thinking: return ["--thinking", "--no-thinking"]
        case .model: return ["--model"]
        }
    }
}

/// One chip in the composer's strip, as the model the draft runs sees it.
package struct StudioComposerChip: Identifiable, Equatable {
    package let kind: StudioComposerChipKind
    /// The value the model's family always runs the chip's option with; the chip shows it and
    /// cannot change it.
    package let fixedValue: String?
    /// The family that fixes it, for the chip's help.
    package let fixedBy: String?

    package var id: String { kind.id }
}

extension StudioMode {
    /// The chips the model the draft runs takes, in strip order: a chip whose flags the model
    /// uses none of is left out (a model without steps or a seed shows neither chip), and one
    /// whose value the model fixes is shown read-only.
    package func composerChips(for draft: StudioDraft, source: StudioScopeSource) -> [StudioComposerChip] {
        let scope = source.scope(mode: self, draft: draft)
        return composerChips.compactMap { kind in
            guard let scope else { return StudioComposerChip(kind: kind, fixedValue: nil, fixedBy: nil) }
            let declared = kind.flags(for: self).filter { flag in scope.capability.options.contains { $0.flag == flag } }
            guard declared.isEmpty || declared.contains(where: scope.allows) else { return nil }
            let fixed = declared.count == 1 ? scope.fixedValue(declared[0]) : nil
            return StudioComposerChip(kind: kind, fixedValue: fixed, fixedBy: fixed.flatMap { _ in scope.family?.title })
        }
    }

    /// The two to four essentials this mode shows as chips, in strip order. Everything else stays
    /// in the options popover until the inspector replaces it.
    package var composerChips: [StudioComposerChipKind] {
        switch self {
        case .createImage: return [.dimensions, .steps, .seed, .model]
        case .video, .music, .sfx: return [.duration, .steps, .seed, .model]
        case .speak: return [.voiceMode, .model]
        case .chat: return [.model, .thinking]
        case .code, .listen: return [.model]
        case .readImage: return [.readImageAction, .model]
        case .findObjects: return [.model]
        case .segment, .track: return [.threshold, .model]
        }
    }

    /// The `model list` categories whose rows the model chip offers for this mode.
    package var modelCategories: Set<String> {
        switch self {
        case .createImage: return ["image"]
        case .chat: return ["text-chat", "vision-chat", "omni-chat"]
        case .code: return ["text-code", "text-chat"]
        case .speak: return ["speech-tts"]
        case .listen: return ["speech-asr"]
        case .readImage: return ["vision-chat", "omni-chat", "vision-ocr"]
        case .findObjects: return ["vision-ground"]
        case .segment, .track: return ["vision-segment"]
        case .music: return ["music"]
        case .video: return ["video"]
        case .sfx: return ["sfx"]
        }
    }

    /// Inventory rows the model chip lists: this mode's categories, installed first.
    package func modelChoices(
        from inventory: [StudioModelInventoryRow],
        readImageAction: StudioReadImageAction = .inspect,
        source: StudioScopeSource
    ) -> [StudioModelInventoryRow] {
        StudioModelScope(mode: self, readImageAction: readImageAction, source: source).choices(from: inventory)
    }
}

/// What a model picker needs to know about the surface it picks for: which `model list`
/// categories to offer, what "Auto" resolves to, and the noun for "No image models listed yet".
/// A prompt mode and a specialist template each make one, so the composer chip, the inspector
/// row, and the readiness card share a single picker whichever draft is behind them.
/// How a draft's model got there. nil is a default, or a draft saved before this was recorded.
package enum StudioModelSource: Codable, Equatable, Sendable {
    /// Studio filled in this installed stand-in, and picks again when the scope or inventory
    /// changes. Naming it means an edit that bypassed `afterEdit` is not mistaken for a stand-in.
    case automatic(String)
    /// The user picked it, so it stays even when it is the default awaiting download.
    case chosen

    package func isStandIn(for model: String) -> Bool { self == .automatic(model) }

    /// The source after an edit. Replacing a draft whole brings its own source; clearing the
    /// model hands it back to Auto.
    package static func afterEdit(
        model: String, previousModel: String, source: Self?, previousSource: Self?
    ) -> Self? {
        guard source == previousSource, model != previousModel else { return source }
        return model.isBlank ? nil : .chosen
    }
}

package struct StudioModelScope: Equatable {
    package let noun: String
    package var defaultModelID: String
    /// Empty means every row: a template whose models the inventory does not categorize.
    package let categories: Set<String>
    /// The managed models that run the command, for a command the contract routes
    /// (`MereRunCapabilityRouting.runnableModels`). nil offers every row of `categories`.
    package var runnableModels: Set<String>?
    package let usesLocalCheckpoints: Bool

    package init(
        noun: String, defaultModelID: String, categories: Set<String>,
        runnableModels: Set<String>? = nil, usesLocalCheckpoints: Bool = false
    ) {
        self.noun = noun
        self.defaultModelID = defaultModelID
        self.categories = categories
        self.runnableModels = runnableModels
        self.usesLocalCheckpoints = usesLocalCheckpoints
    }

    /// A prompt mode's picker. Its default is the template's model, which the composer sends
    /// when the draft names none.
    package init(mode: StudioMode, readImageAction: StudioReadImageAction = .inspect, source: StudioScopeSource) {
        let templateID = mode == .readImage ? readImageAction.templateID : mode.defaultTemplateID
        self.init(
            noun: mode == .readImage ? readImageAction.title.lowercased() : mode.title.lowercased(),
            defaultModelID: mode == .readImage ? (CommandCatalog.template(id: templateID)?.defaultModel ?? "")
                : StudioModelNaming.defaultModelID(for: mode),
            categories: mode.modelCategories,
            runnableModels: source.capability(for: templateID)?.routing?.runnableModels,
            usesLocalCheckpoints: source.capability(for: templateID)?.routing?.runnableModels.isEmpty == true
        )
    }

    /// A task template's picker. Its default is what the command runs with no `--model`: the
    /// contract's default model where the command is routed, else the template's.
    package init(templateID: CommandTemplateID, source: StudioScopeSource) {
        let template = CommandCatalog.template(id: templateID)
        let capability = source.capability(for: templateID)
        let contractDefault = capability.flatMap { capability in
            capability.routing == nil ? nil : source.scope(capability: capability, commandLine: capability.command).managedModel
        }
        self.init(
            noun: template?.title.lowercased() ?? templateID.rawValue,
            defaultModelID: contractDefault ?? template?.defaultModel ?? "",
            categories: Self.categories(for: templateID),
            runnableModels: capability?.routing?.runnableModels,
            usesLocalCheckpoints: capability?.routing?.runnableModels.isEmpty == true
        )
    }

    /// Model choices follow the operation flags in the prompt draft, using the same contract
    /// resolver as execution. This keeps a forced ASR backend or voice mode from offering a
    /// model that would be ignored or refused by that operation.
    package init(mode: StudioMode, draft: StudioDraft, source: StudioScopeSource) {
        self.init(mode: mode, readImageAction: draft.readImageAction, source: source)
        guard let scope = source.scope(mode: mode, draft: draft), let routing = scope.capability.routing,
              routing.modelFlags.contains("--model"), routing.families.contains(where: { !$0.selectors.isEmpty }) else { return }
        runnableModels = Set((runnableModels ?? []).filter { model in
            var values = scope.invocation.values
            for flag in routing.modelFlags { values[flag] = nil }
            values["--model"] = [model]
            if case .family(_, let resolved, _) = scope.capability.resolveFamily(MereRunCommandInvocation(values: values)) {
                return resolved == model
            }
            return false
        })
        var automatic = draft
        automatic.model = ""
        if let resolved = source.scope(mode: mode, draft: automatic)?.managedModel {
            defaultModelID = resolved
        } else if runnableModels?.contains(defaultModelID) == false {
            defaultModelID = ""
        }
    }

    /// Inventory rows the picker lists: the scope's categories (and, for a routed command, only
    /// the models that run it), installed first.
    package func choices(from inventory: [StudioModelInventoryRow]) -> [StudioModelInventoryRow] {
        inventory
            .filter { categories.isEmpty || categories.contains($0.category) }
            .filter { runnableModels?.contains($0.id) ?? true }
            // Keep legacy commands replayable, but never offer 2.3 as an installed fallback for 2.5.
            .filter { row in
                !defaultModelID.hasPrefix("video-ltx25-") || (row.id != "video-ltx2-distilled-bf16" && !row.id.hasPrefix("video-ltx23-"))
            }
            .sorted { lhs, rhs in
                if lhs.isInstalled != rhs.isInstalled { return lhs.isInstalled }
                return lhs.id < rhs.id
            }
    }

    /// Keep the default when it is installed; otherwise use a compatible installed model.
    /// Explicit choices stay selected, including local paths and models awaiting download.
    package func selectingInstalledDefault(model: String, from inventory: [StudioModelInventoryRow]) -> String {
        let current = model.trimmingCharacters(in: .whitespacesAndNewlines)
        if let saved = inventory.first(where: { $0.aliases.contains(current) }) { return saved.id }
        guard current.isEmpty || current == defaultModelID else { return model }
        let installed = choices(from: inventory).filter { $0.isInstalled && $0.supported != false }
        return installed.first(where: { $0.id == defaultModelID })?.id ?? installed.first?.id ?? model
    }

    /// Whether `selected`, the result of `selectingInstalledDefault`, stands in for the default.
    package func isInstalledFallback(_ selected: String) -> Bool {
        !selected.isBlank && selected != defaultModelID
    }

    /// The model id a draft actually runs with: its explicit model, else the default.
    package func resolvedModelID(model: String) -> String {
        let current = model.trimmingCharacters(in: .whitespacesAndNewlines)
        return current.isEmpty ? defaultModelID : current
    }

    /// What the picker shows: the resolved model's name, or "Auto" when there is no default.
    package func displayLabel(model: String, titles: StudioModelTitles) -> String {
        let resolved = resolvedModelID(model: model)
        return resolved.isEmpty ? "Auto" : StudioModelNaming.displayName(resolved, titles: titles)
    }

    /// The `model list` categories a specialist template's model chip offers
    /// (`ManagedModelCategory` raw values). A template whose models the inventory does not
    /// categorize on its own offers every row.
    package static func categories(for templateID: CommandTemplateID) -> Set<String> {
        switch templateID {
        case .visionDepth, .visionDepthVideo: return ["vision-depth"]
        case .visionFaceDetect, .visionFaceEmbed, .visionFaceCompare, .visionFaceBatch: return ["vision-face"]
        case .visionGeometry, .visionGeometryMultiview: return ["vision-geometry"]
        case .visionTrackLive: return ["vision-segment"]
        case .speechDiarize, .speechDiarizeLive: return ["speech-diarization"]
        case .speechListen: return ["speech-asr"]
        case .audioEnhance, .audioEdit, .speechConverse, .speechRealtime: return ["audio"]
        case .videoRetake, .videoDubIt: return ["video"]
        // Cosmos3 Super's text-to-image checkpoints are filed as image models.
        case .videoCosmos3: return ["video", "image"]
        case .musicAccompany, .musicAnalyze, .musicTranscribe, .musicSeparate: return ["music"]
        case .sfxVideo, .sfxConditionText, .sfxAEEncode, .sfxAEDecode, .sfxClapScore: return ["sfx"]
        case .textEmbed: return ["text-embed"]
        case .textAnonymize: return ["text-anonymize"]
        case .textDecide: return ["text-decide"]
        case .textClassify: return ["text-classify"]
        case .textExtract: return ["text-classify"]
        case .geoFlood: return ["vision-flood"]
        case .geoFire: return ["vision-fire"]
        case .geoTessera, .geoOlmoEarth: return ["vision-embed"]
        case .imageReconstruct3D, .imageReconstruct3DTrellis2, .imageReconstruct3DMultiview: return ["image-3d"]
        case .speechSynthesize, .speechProfileCreate: return ["speech-tts"]
        case .imageTrainLoRA: return ["image"]
        case .textTrainLoRA: return ["text-chat"]
        case .musicTrainAdapter: return ["music"]
        default:
            if let mode = StudioMode.allCases.first(where: { $0.defaultTemplateID == templateID }) {
                return mode.modelCategories
            }
            return []
        }
    }
}

extension MereRunCapabilityRouting {
    /// The managed models a picker offers for the command: every family's; the ones whose family
    /// depends on the checkpoint installed (`identified_models`: `video-ltx2-distilled-bf16` runs whichever
    /// LTX 2.3 folder is there, so no family lists it); and the ones it runs by default; less the
    /// excluded.
    package var runnableModels: Set<String> {
        Set(families.flatMap(\.models) + identifiedModels + defaultModels.flatMap(\.models))
            .subtracting(excludedModels.map(\.id))
    }
}

/// A named aspect ratio with the pixel size it means for one mode.
package struct StudioAspectPreset: Identifiable, Equatable {
    package let label: String
    package let width: Int
    package let height: Int

    package var id: String { label }

    package func matches(_ draft: StudioDraft) -> Bool {
        draft.width == width && draft.height == height
    }

    package func apply(to draft: inout StudioDraft) {
        draft.width = width
        draft.height = height
    }

    /// Image sizes are the 1024² family; LTX two-stage video needs both dimensions divisible by 64.
    package static func presets(for mode: StudioMode) -> [StudioAspectPreset] {
        switch mode {
        case .video:
            return [
                StudioAspectPreset(label: "3:2", width: 1536, height: 1024),
                StudioAspectPreset(label: "3:2 small", width: 768, height: 512),
                StudioAspectPreset(label: "16:9", width: 1024, height: 576),
                StudioAspectPreset(label: "1:1", width: 512, height: 512),
                StudioAspectPreset(label: "9:16", width: 576, height: 1024),
                StudioAspectPreset(label: "2:3", width: 512, height: 768),
            ]
        default:
            return [
                StudioAspectPreset(label: "1:1", width: 1024, height: 1024),
                StudioAspectPreset(label: "3:2", width: 1216, height: 832),
                StudioAspectPreset(label: "2:3", width: 832, height: 1216),
                StudioAspectPreset(label: "16:9", width: 1344, height: 768),
                StudioAspectPreset(label: "9:16", width: 768, height: 1344),
                StudioAspectPreset(label: "4:3", width: 1152, height: 896),
                StudioAspectPreset(label: "3:4", width: 896, height: 1152),
            ]
        }
    }
}

/// How the seed chip reads the draft's free-text seed.
package enum StudioSeedMode: Equatable {
    case random
    case fixed(Int)

    package init(draft: StudioDraft) {
        let trimmed = draft.seed.trimmingCharacters(in: .whitespacesAndNewlines)
        if let value = Int(trimmed) {
            self = .fixed(value)
        } else {
            self = .random
        }
    }

    package func apply(to draft: inout StudioDraft) {
        switch self {
        case .random: draft.seed = ""
        case .fixed(let value): draft.seed = String(value)
        }
    }

    package var chipTitle: String {
        switch self {
        case .random: return "Seed random"
        case .fixed(let value): return "Seed \(value)"
        }
    }
}

/// Preset values and titles for the chips whose menus list numbers.
package enum StudioComposerPresets {
    package static func steps(for mode: StudioMode) -> [Int] {
        switch mode {
        case .video: return [20, 30, 40, 50]
        case .music: return [8, 27, 60]
        case .sfx: return [4, 8, 16, 32, 50]
        default: return [1, 2, 4, 8, 12, 20, 28, 40, 50]
        }
    }

    /// Seconds for the duration chip.
    package static func durations(for mode: StudioMode) -> [Double] {
        switch mode {
        case .music: return [30, 60, 120, 180, 240]
        case .video: return [2, 3, 5, 8]
        default: return [2, 5, 10, 15, 30]
        }
    }

    /// Frame counts for Video's duration chip when it counts frames rather than seconds.
    package static let videoFrameCounts = [33, 65, 97, 129, 161]

    package static let thresholds = [0.05, 0.1, 0.2, 0.3, 0.5]

    package static func dimensionsTitle(_ draft: StudioDraft) -> String {
        "\(draft.width) × \(draft.height)"
    }

    /// A chip's title for the value the model's family fixes.
    package static func fixedTitle(_ kind: StudioComposerChipKind, value: String) -> String {
        switch kind {
        case .steps: return value == "1" ? "1 step" : "\(value) steps"
        case .seed: return "Seed \(value)"
        case .duration: return "\(value) s"
        case .threshold: return "Threshold \(value)"
        case .dimensions, .readImageAction, .voiceMode, .thinking, .model: return value
        }
    }

    package static func stepsTitle(_ draft: StudioDraft, mode: StudioMode) -> String {
        if mode == .music, !draft.musicOverrideSteps { return "Preset steps" }
        if mode != .music, StudioContractBindings.bindings(for: mode)["--steps"]?.read(draft) == .unset { return "Model steps" }
        return draft.steps == 1 ? "1 step" : "\(draft.steps) steps"
    }

    package static func durationTitle(_ draft: StudioDraft, mode: StudioMode) -> String {
        switch mode {
        case .video where !draft.useDuration:
            return "\(draft.numFrames) frames"
        case .music where !draft.useDuration:
            return "Preset length"
        default:
            return "\(secondsText(draft.durationSeconds)) s"
        }
    }

    package static func thresholdTitle(_ draft: StudioDraft) -> String {
        "Threshold \(decimalText(draft.visionThreshold))"
    }

    package static func thinkingTitle(_ mode: TextThinkingMode) -> String {
        switch mode {
        case .automatic: return "Thinking auto"
        case .show: return "Thinking on"
        case .hide: return "Thinking off"
        }
    }

    package static func voiceModeTitle(_ draft: StudioDraft) -> String {
        draft.voiceMode == "clone" ? "Cloned voice" : "Preset voice"
    }

    package static func secondsText(_ seconds: Double) -> String {
        seconds.rounded() == seconds ? String(Int(seconds)) : decimalText(seconds)
    }

    /// A number as the argv carries it: the POSIX locale, no grouping, every fraction digit the
    /// value has (up to fifteen), and a whole number without a fraction. `decimalText` is for
    /// chips and labels only; a learning rate of 0.0001 must reach the CLI as typed, not as "0".
    package static func argumentText(_ value: Double) -> String {
        if value.rounded() == value, abs(value) < 1e15 { return String(Int(value)) }
        let formatter = NumberFormatter()
        formatter.numberStyle = .decimal
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.usesGroupingSeparator = false
        formatter.minimumFractionDigits = 0
        formatter.maximumFractionDigits = 15
        return formatter.string(from: NSNumber(value: value)) ?? String(value)
    }

    package static func decimalText(_ value: Double) -> String {
        let formatter = NumberFormatter()
        formatter.minimumFractionDigits = 0
        formatter.maximumFractionDigits = 2
        formatter.locale = Locale(identifier: "en_US_POSIX")
        return formatter.string(from: NSNumber(value: value)) ?? String(value)
    }
}

extension StudioCommandError {
    /// The refusal for a filled per-turn slot the model's family (`family`, its title) does not
    /// read: "Gemma 4 can't read audio. Choose an omni model or remove the attachment."
    package static func unread(_ slot: StudioAttachmentSlot, family: String?) -> StudioCommandError {
        let model = family ?? "This model"
        if slot.acceptedTypes.contains(.image) {
            return .unreadAttachment(model: model, kind: "images", alternative: "a vision model")
        }
        let kind = slot.acceptedTypes.contains(.audio) ? "audio" : "video"
        return .unreadAttachment(model: model, kind: kind, alternative: "an omni model")
    }
}
