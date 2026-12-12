import AppKit
import StudioKit
import SwiftUI
import UniformTypeIdentifiers

/// What a feed card can ask the workspace to do.
struct StudioFeedActions {
    /// Re-run with a fresh seed.
    let vary: (StudioLibraryItem) -> Void
    /// Re-run with the same command.
    let rerun: (StudioLibraryItem) -> Void
    /// Copy an output to a place the user picks.
    let saveTo: (URL) -> Void
    let cancel: (Job) -> Void
    /// Take a queued run out of the queue (or drop a stale queued row).
    let remove: (StudioFeedCard) -> Void
    let retry: (StudioLibraryItem) -> Void
    let delete: (StudioLibraryItem) -> Void
    /// Put the run's recorded prompt, model, and options back in the composer to tweak.
    let useSettings: (StudioLibraryItem) -> Void
    /// Get the managed model a failed run needed, through the same path as the readiness card.
    let pullModel: (String) -> Void
    let useExample: (String) -> Void
    /// The slot the empty state's primary control fills; nil when the task needs no file first.
    let attach: StudioAttachTarget?
    var focus: (StudioLibraryItem, URL) -> Void = { _, _ in }
    /// "Run variations": the row's command 2, 4, or 8 times with a new seed each. nil where the
    /// surface does not offer it.
    var runVariations: ((StudioLibraryItem, StudioVariationCount) -> Void)?
    /// Opens Compare on these rows. nil where the surface does not offer it.
    var compare: (([StudioLibraryItem]) -> Void)?
    var retake: ((URL) -> Void)?
    var reference: ((URL) -> Void)?
}

/// What the readiness card needs to offer the next step itself. The model picker is the
/// composer's own (same mode, same draft field, same inventory), so "Choose another model" is
/// the chip's menu rather than a second one; the shell owns getting a model (with the terms
/// sheet when the publisher asks for one), opening Models, and checking again.
struct StudioReadinessActions {
    /// Which models the picker offers and what "Auto" means: the mode's, or a task template's.
    let scope: StudioModelScope
    let model: Binding<String>
    let modelInventory: [StudioModelInventoryRow]
    let pullModel: () -> Void
    let openModels: () -> Void
    let recheck: () -> Void
    /// The same operation selectors as the composer, including backend choices.
    var operations: [StudioOperationSelection] = []
    var showsModelPicker = true
}

/// The feed of generations for a prompt mode: oldest at the top, the newest just above the
/// composer, each run its own card with its own progress, Cancel, or Remove. The readiness
/// state is a card at the bottom rather than an overlay, so it never hides earlier work.
struct StudioFeedCanvas: View {
    /// The task's glyph and empty-state words: the mode's, or a shared-workspace task's own.
    let presentation: StudioTaskPresentation
    let cards: [StudioFeedCard]
    let readiness: ModelReadinessState
    /// The `model pull` the readiness card reports, while one runs for this mode's model.
    let pullJob: Job?
    /// A card to scroll to and briefly outline: the Library row the user just picked.
    let highlightedID: UUID?
    /// A run that finished while its card was off-screen; cleared once the card is seen.
    @Binding var newResultID: UUID?
    let actions: StudioFeedActions
    let readinessActions: StudioReadinessActions
    /// The Library row the page has selected, whose card Space previews.
    var selectedID: UUID?

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var visibleCardIDs: Set<UUID> = []
    @State private var scrollTarget: UUID?
    /// The finished cards picked with "Select to compare", in the order they were picked.
    @State private var compareSelection: [UUID] = []

    private enum Metrics {
        static let cardSpacing: CGFloat = 14
        static let insets = EdgeInsets(top: 22, leading: 24, bottom: 6, trailing: 24)
    }

    private var showsReadinessCard: Bool {
        readiness.blocksRun || pullJob != nil
    }

    private var pendingNewResultIsOffscreen: Bool {
        guard let newResultID else { return false }
        return !visibleCardIDs.contains(newResultID)
    }

    var body: some View {
        Group {
            if cards.isEmpty && !showsReadinessCard {
                StudioEmptyState(presentation: presentation, onUseExample: actions.useExample, attach: actions.attach)
                    .padding(MereRunTheme.Spacing.xxxl)
            } else {
                feed
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .onChange(of: highlightedID) { _, id in
            guard let id else { return }
            scrollTarget = id
        }
        .onChange(of: visibleCardIDs) { _, visible in
            if let newResultID, visible.contains(newResultID) {
                self.newResultID = nil
            }
        }
        .onChange(of: newResultID) { _, id in
            // A result that finished in view needs no pill.
            if let id, visibleCardIDs.contains(id) {
                newResultID = nil
            }
        }
    }

    private var feed: some View {
        ScrollViewReader { proxy in
            GeometryReader { container in
                ScrollView {
                    LazyVStack(spacing: Metrics.cardSpacing) {
                        if cards.isEmpty {
                            StudioEmptyState(presentation: presentation, onUseExample: actions.useExample, attach: actions.attach)
                                .padding(.vertical, MereRunTheme.Spacing.xl)
                        }
                        let variations = StudioVariations.positions(in: cards.map(\.item))
                        ForEach(cards) { card in
                            cardView(card, variation: variations[card.id])
                                .id(card.id)
                                .background {
                                    GeometryReader { geometry in
                                        Color.clear.preference(
                                            key: StudioFeedCardFramesKey.self,
                                            value: [card.id: geometry.frame(in: .named("feed"))]
                                        )
                                    }
                                }
                        }
                        if showsReadinessCard {
                            StudioReadinessCard(
                                readiness: readiness,
                                pullJob: pullJob,
                                actions: readinessActions,
                                onCancelPull: { job in actions.cancel(job) }
                            )
                            .id(StudioReadinessCard.feedID)
                        }
                    }
                    .padding(Metrics.insets)
                    .frame(maxWidth: StudioLayoutPolicy.feedMaxWidth)
                    .frame(maxWidth: .infinity)
                    // The composer sits just below; the newest card should end up beside it.
                    .frame(minHeight: container.size.height, alignment: .bottom)
                }
                .coordinateSpace(name: "feed")
                .defaultScrollAnchor(.bottom)
                // Space previews a result the way it does in the Library, once the feed has focus.
                .focusable()
                .focusEffectDisabled()
                .onKeyPress(.space, action: quickLookSelection)
                .onPreferenceChange(StudioFeedCardFramesKey.self) { frames in
                    let bounds = CGRect(origin: .zero, size: container.size)
                    let visible = Set(frames.filter { $0.value.intersects(bounds) }.map(\.key))
                    if visible != visibleCardIDs { visibleCardIDs = visible }
                }
            }
            .overlay(alignment: .bottom) {
                if !comparedItems.isEmpty, let compare = actions.compare {
                    StudioCompareSelectionBar(items: comparedItems, onCompare: compare) { compareSelection = [] }
                        .padding(.bottom, 10)
                        .transition(.move(edge: .bottom).combined(with: .opacity))
                } else if pendingNewResultIsOffscreen, let newResultID {
                    StudioNewResultPill {
                        scrollTarget = newResultID
                    }
                    .padding(.bottom, 10)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                }
            }
            .onChange(of: scrollTarget) { _, target in
                guard let target else { return }
                if reduceMotion {
                    proxy.scrollTo(target, anchor: .center)
                } else {
                    withAnimation(MereRunTheme.Motion.standard) { proxy.scrollTo(target, anchor: .center) }
                }
                scrollTarget = nil
            }
            .animation(reduceMotion ? nil : MereRunTheme.Motion.standard, value: pendingNewResultIsOffscreen)
        }
    }

    /// Space on the focused feed: Quick Look the selected run's result, else the newest one.
    /// Ignored when no finished card has a file, so the key is never swallowed for nothing.
    private func quickLookSelection() -> KeyPress.Result {
        let results = cards.filter { $0.kind == .generation && $0.item.outputURL != nil }
        guard let card = results.first(where: { $0.item.id == selectedID }) ?? results.last,
              let url = card.item.outputURL else { return .ignored }
        QuickLookCoordinator.shared.preview(url)
        return .handled
    }

    /// The picked cards still in the feed, in the order they were picked.
    private var comparedItems: [StudioLibraryItem] {
        compareSelection.compactMap { id in cards.first { $0.id == id && $0.kind == .generation }?.item }
    }

    private func toggleCompare(_ item: StudioLibraryItem) {
        if let index = compareSelection.firstIndex(of: item.id) {
            compareSelection.remove(at: index)
        } else {
            compareSelection.append(item.id)
        }
    }

    @ViewBuilder
    private func cardView(_ card: StudioFeedCard, variation: StudioVariationPosition?) -> some View {
        let highlighted = highlightedID == card.id
        switch card.kind {
        case .generation:
            StudioGenerationCard(
                item: card.item,
                isHighlighted: highlighted,
                actions: actions,
                variation: variation,
                variationGroup: card.item.variationGroup.map { StudioCompare.groupItems($0, in: cards.map(\.item)) } ?? [],
                isPickedForCompare: compareSelection.contains(card.id),
                onPickForCompare: actions.compare != nil && StudioCompare.media(of: card.item) != nil
                    ? { toggleCompare(card.item) } : nil
            )
        case .running:
            if let job = card.job {
                StudioRunningCard(item: card.item, job: job, isHighlighted: highlighted) {
                    actions.cancel(job)
                }
            } else {
                // The store no longer has the job (a row from an earlier launch): it cannot be
                // running any more, so offer the same recovery as a failure.
                StudioFailureCard(item: card.item, job: nil, isHighlighted: highlighted, actions: actions,
                                  modelInventory: readinessActions.modelInventory)
            }
        case .queued:
            StudioQueuedRow(
                item: card.item,
                position: StudioFeedCardBuilder.queuePosition(of: card, in: cards) ?? 0,
                isHighlighted: highlighted
            ) {
                actions.remove(card)
            }
        case .failed:
            StudioFailureCard(item: card.item, job: card.job, isHighlighted: highlighted, actions: actions,
                              modelInventory: readinessActions.modelInventory)
        }
    }
}

private struct StudioFeedCardFramesKey: PreferenceKey {
    static let defaultValue: [UUID: CGRect] = [:]

    static func reduce(value: inout [UUID: CGRect], nextValue: () -> [UUID: CGRect]) {
        value.merge(nextValue(), uniquingKeysWith: { _, new in new })
    }
}

// MARK: - Card chrome

/// The board's `panel`: `surface` on a 1pt `border` at 80%, radius 10. Running cards tint the
/// border accent; a just-picked Library row outlines its card for a moment.
private struct StudioFeedPanel: ViewModifier {
    var borderColor: Color = MereRunTheme.border.opacity(0.8)
    var isHighlighted = false

    func body(content: Content) -> some View {
        content
            .background {
                RoundedRectangle(cornerRadius: MereRunTheme.Radius.lg)
                    .fill(MereRunTheme.surface)
                    .overlay {
                        RoundedRectangle(cornerRadius: MereRunTheme.Radius.lg)
                            .strokeBorder(
                                isHighlighted ? MereRunTheme.accent.opacity(0.7) : borderColor,
                                lineWidth: isHighlighted ? 1.5 : 1
                            )
                    }
            }
            .animation(MereRunTheme.Motion.standard, value: isHighlighted)
    }
}

private extension View {
    func feedPanel(borderColor: Color = MereRunTheme.border.opacity(0.8), isHighlighted: Bool = false) -> some View {
        modifier(StudioFeedPanel(borderColor: borderColor, isHighlighted: isHighlighted))
    }
}

/// Prompt (13.5 medium) with the time on the right (11.5 muted), then the run's parameter chips.
private struct StudioCardHeader: View {
    @Environment(\.studioScopeSource) private var scopeSource
    let item: StudioLibraryItem
    let when: String
    @Environment(\.studioModelTitles) private var titles

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .top, spacing: 8) {
                // A task run without a prompt is headed by its command ("TripoSR 3D"), not the
                // mode that files it; a title the user gave it wins either way.
                Text(item.customTitle.flatMap { $0.isBlank ? nil : $0 }
                    ?? (item.prompt.isBlank && item.templateID?.studioTask.usesTaskDraft == true ? item.displayKindTitle : item.displayTitle))
                    .font(.system(size: 13.5, weight: .medium))
                    .foregroundStyle(MereRunTheme.textPrimary)
                    .lineLimit(3)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
                Text(when)
                    .font(.caption.weight(.medium))
                    .foregroundStyle(MereRunTheme.textMuted)
                    .lineLimit(1)
                    .fixedSize()
            }
            let chips = StudioFeedChips.chips(for: item, titles: titles, source: scopeSource)
            if !chips.isEmpty {
                HStack(spacing: 6) {
                    ForEach(chips, id: \.self) { chip in
                        Text(chip)
                            .font(.caption.weight(.medium))
                            .foregroundStyle(MereRunTheme.textPrimary)
                            .lineLimit(1)
                            .padding(.horizontal, 7)
                            .frame(height: 20)
                            .background {
                                RoundedRectangle(cornerRadius: MereRunTheme.Radius.sm)
                                    .fill(MereRunTheme.surfaceRaised)
                            }
                    }
                }
                .accessibilityElement(children: .combine)
                .accessibilityLabel("Settings: \(chips.joined(separator: ", "))")
            }
            StudioLineageBreadcrumb(item: item)
        }
    }
}

/// "12:43 PM" today, "Jul 11" on another day, "now" for a run in flight.
enum StudioFeedTime {
    private static let timeFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.dateStyle = .none
        formatter.timeStyle = .short
        return formatter
    }()

    private static let dayFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.setLocalizedDateFormatFromTemplate("MMM d")
        return formatter
    }()

    static func label(for date: Date, now: Date = Date(), calendar: Calendar = .current) -> String {
        calendar.isDate(date, inSameDayAs: now) ? timeFormatter.string(from: date) : dayFormatter.string(from: date)
    }
}

/// The parameter chips a card shows under its prompt, read from the run's own command draft so
/// a card always says what actually ran.
enum StudioFeedChips {
    static func chips(for item: StudioLibraryItem, titles: StudioModelTitles, source: StudioScopeSource) -> [String] {
        guard let draft = item.commandDraft else { return [] }
        var chips: [String] = []
        // A task on the shared workspace records its exact argv; its chips are the composer's
        // (the template's essentials) valued from that, not the fields of the mode that files it.
        if item.templateID?.studioTask.usesTaskDraft == true {
            return StudioTaskChips.chips(for: item, titles: titles, source: source)
        }
        switch item.mode {
        case .createImage, .video:
            chips.append("\(draft.width)×\(draft.height)")
            if item.mode == .video {
                chips.append(draft.useDuration
                    ? "\(StudioComposerPresets.secondsText(draft.durationSeconds)) s"
                    : "\(draft.numFrames) frames")
            }
            chips.append(stepsChip(draft.steps))
            chips.append(seedChip(draft.seed))
        case .music:
            if draft.useDuration { chips.append("\(StudioComposerPresets.secondsText(draft.durationSeconds)) s") }
            if draft.musicOverrideSteps { chips.append(stepsChip(draft.steps)) }
            chips.append(seedChip(draft.seed))
        case .sfx:
            chips.append("\(StudioComposerPresets.secondsText(draft.durationSeconds)) s")
            chips.append(stepsChip(draft.steps))
            chips.append(seedChip(draft.seed))
        case .segment, .track:
            // `vision ground` has no threshold flag, so Find never claims one.
            chips.append("threshold \(StudioComposerPresets.decimalText(draft.visionThreshold))")
        case .findObjects:
            break
        case .speak:
            chips.append(draft.voiceMode == "clone" ? "cloned voice" : "preset voice")
        case .listen:
            if !draft.language.isBlank, draft.language != "auto" { chips.append(draft.language) }
        case .chat, .code, .readImage:
            break
        }
        if !draft.model.isBlank {
            chips.append(StudioModelNaming.displayName(draft.model, titles: titles))
        }
        return chips
    }

    private static func stepsChip(_ steps: Int) -> String {
        steps == 1 ? "1 step" : "\(steps) steps"
    }

    private static func seedChip(_ seed: String) -> String {
        let trimmed = seed.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? "seed random" : "seed \(trimmed)"
    }
}

// MARK: - Generation card

/// A finished run: prompt, chips, every output in a grid, and the actions that continue from it.
struct StudioGenerationCard: View {
    @Environment(\.studioReferenceDate) private var referenceDate

    let item: StudioLibraryItem
    let isHighlighted: Bool
    let actions: StudioFeedActions
    /// Where the run sits in its "Run variations" group, if it was one.
    var variation: StudioVariationPosition?
    /// The group's finished runs Compare opens with; empty until two have finished.
    var variationGroup: [StudioLibraryItem] = []
    var isPickedForCompare = false
    /// "Select to compare"; nil where the card cannot be compared.
    var onPickForCompare: (() -> Void)?
    @Environment(\.studioModelTitles) private var titles
    @Environment(\.studioScopeSource) private var scopeSource

    @State private var copied = false

    /// Where the command takes a seed, Vary and the menu offer a group of variations too.
    private var variationsRun: ((StudioVariationCount) -> Void)? {
        guard let run = actions.runVariations, StudioVariations.applies(to: item, source: scopeSource) else { return nil }
        return { run(item, $0) }
    }

    private var canRestoreSettings: Bool {
        StudioLibraryDraftRestoration.canRestore(item)
    }

    static let tileSide: CGFloat = 236

    private var files: [URL] {
        item.allArtifactURLs.filter {
            (try? $0.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
        }
    }

    private var mediaFiles: [URL] {
        files.filter { [.image, .video, .audio, .model3D].contains(StudioOutputFileKind.classify($0)) }
    }

    /// Prose the card previews inline. A file the run reported a role for is never prose: its
    /// structured-prompt or timings JSON belongs in the sidecar row under its own name.
    private var textFiles: [URL] {
        files.filter { StudioOutputFileKind.classify($0) == .text && item.artifactRole(for: $0) == nil }
    }

    /// The run's non-media companions: everything the CLI's receipt named with a role, plus
    /// whatever the extension leaves unclassified for a run that reported none, minus what a
    /// card rendering already shows.
    private func sidecars(besides rendering: StudioResultRendering?) -> [URL] {
        let rendered = rendering.map { StudioResultRenderers.renderedFiles(of: $0, item: item) } ?? []
        return files.filter { url in
            let kind = StudioOutputFileKind.classify(url)
            guard ![.image, .video, .audio, .model3D].contains(kind), !rendered.contains(url) else { return false }
            return item.artifactRole(for: url) != nil || kind == .other
        }
    }

    private var primaryURL: URL? {
        if let outputURL = item.outputURL, files.contains(outputURL) { return outputURL }
        return mediaFiles.first ?? textFiles.first ?? files.first
    }

    private var outputText: String? {
        guard let text = item.outputText?.trimmingCharacters(in: .whitespacesAndNewlines), !text.isEmpty else {
            return nil
        }
        return text
    }

    /// What Share… hands the picker: every picture, clip, sound, or mesh the run made, else its
    /// primary file.
    private var shareURLs: [URL] {
        mediaFiles.isEmpty ? primaryURL.map { [$0] } ?? [] : mediaFiles
    }

    var body: some View {
        // What the card draws for the run's outputs when they have a bespoke rendering (Video
        // Foley's sync review or a tensor's header in place of the grid, a mesh's counts under
        // it): found once per body, since finding it stats the artifacts and reads a file's front.
        let card = StudioResultRenderers.cardRendering(for: item, files: files)
        VStack(alignment: .leading, spacing: 12) {
            StudioCardHeader(item: item, when: [variation.map { "\($0.index) of \($0.count)" },
                                                StudioFeedTime.label(for: item.createdAt, now: referenceDate ?? Date())]
                .compactMap { $0 }.joined(separator: " · "))
            outputs(card: card)
            actionRow
        }
        .padding(.vertical, 14)
        .padding(.horizontal, 16)
        .feedPanel(isHighlighted: isHighlighted)
        .studioShareAnchor()
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Generation: \(item.displayTitle)")
    }

    @ViewBuilder
    private func outputs(card: StudioCardRendering?) -> some View {
        let rendering = card?.rendering
        let sidecars = sidecars(besides: rendering)
        if let card, card.placement == .replacesOutputs {
            StudioCardRenderingView(rendering: card.rendering, item: item)
        } else if !mediaFiles.isEmpty {
            StudioOutputGrid(urls: mediaFiles, tileSide: Self.tileSide, onOpen: { actions.focus(item, $0) })
            if let url = mediaFiles.first(where: { StudioOutputFileKind.classify($0) == .video }),
               let retake = actions.retake, let reference = actions.reference {
                HStack {
                    Button { retake(url) } label: { Label("Retake", systemImage: "timeline.selection") }
                    Button { reference(url) } label: { Label("Use as reference", systemImage: "film") }
                }
                .controlSize(.small)
            }
        }
        if let card, card.placement == .belowOutputs {
            StudioResultRendererView(rendering: card.rendering, item: item)
        }
        ForEach(textFiles, id: \.self) { url in
            StudioTextFilePreview(url: url)
                .frame(maxHeight: 240)
                .background(MereRunTheme.surfaceRaised.opacity(0.6))
                .clipShape(RoundedRectangle(cornerRadius: MereRunTheme.Radius.base))
        }
        if rendering == nil, mediaFiles.isEmpty, textFiles.isEmpty, let outputText {
            StudioMarkdownText(content: outputText, bodyFont: .callout)
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(MereRunTheme.surfaceRaised.opacity(0.6))
                .clipShape(RoundedRectangle(cornerRadius: MereRunTheme.Radius.base))
        }
        if !sidecars.isEmpty {
            HStack(spacing: 6) {
                ForEach(sidecars, id: \.self) { url in
                    Button {
                        QuickLookCoordinator.shared.preview(url)
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "doc")
                                .font(.system(size: 9, weight: .semibold))
                            // The receipt says what the file is ("Structured prompt"); only a
                            // run that reported no role falls back to its name.
                            Text(item.artifactRoleLabel(for: url) ?? url.lastPathComponent)
                                .font(.caption.weight(.medium))
                                .lineLimit(1)
                        }
                        .foregroundStyle(MereRunTheme.textSecondary)
                        .padding(.horizontal, 7)
                        .frame(height: 20)
                        .background {
                            RoundedRectangle(cornerRadius: MereRunTheme.Radius.sm)
                                .fill(MereRunTheme.surfaceRaised)
                        }
                    }
                    .buttonStyle(.plain)
                    .help(url.path)
                    .studioFileDrag(url)
                }
            }
        }
    }

    private var actionRow: some View {
        HStack(spacing: 8) {
            if let primaryURL, StudioOutputFileKind.classify(primaryURL) == .image {
                Button { actions.focus(item, primaryURL) } label: {
                    Label("Focus", systemImage: "arrow.up.left.and.arrow.down.right")
                }
                .buttonStyle(.mereSecondary)
            }
            if let variationsRun {
                StudioVaryMenuButton(vary: { actions.vary(item) }, run: variationsRun)
            } else if item.commandDraft != nil, item.templateID != nil {
                cardIcon("shuffle", help: "Vary with a new seed") { actions.vary(item) }
            }
            if variationGroup.count >= StudioCompare.selectionRange.lowerBound, let compare = actions.compare {
                Button { compare(variationGroup) } label: {
                    Label("Compare \(variationGroup.count)", systemImage: StudioVariationSymbols.compare)
                }
                .buttonStyle(.mereSecondary)
                .help("Compare this run's variations side by side")
            }
            if canRestoreSettings {
                cardIcon("slider.horizontal.3", help: "Use these settings") { actions.useSettings(item) }
            }
            if !shareURLs.isEmpty {
                StudioShareButton(urls: shareURLs)
            }
            Menu {
                if item.commandDraft != nil, item.templateID != nil {
                    Button("Rerun with the same settings") { actions.rerun(item) }
                }
                if let variationsRun {
                    StudioVariationsMenuItems(run: variationsRun)
                }
                if let onPickForCompare {
                    Button(isPickedForCompare ? "Deselect for compare" : "Select to compare", action: onPickForCompare)
                }
                if canRestoreSettings {
                    Button("Use these settings") { actions.useSettings(item) }
                }
                if let primaryURL {
                    StudioSendToMenuItems(url: primaryURL)
                    StudioShareMenuItem(urls: shareURLs)
                    Divider()
                    Button("Quick Look") { QuickLookCoordinator.shared.preview(primaryURL) }
                    Button("Open") { NSWorkspace.shared.open(primaryURL) }
                    Button("Reveal in Finder") { NSWorkspace.shared.activateFileViewerSelecting([primaryURL]) }
                }
                Button(copied ? "Copied" : "Copy") { copyOutput() }
                    .disabled(primaryURL == nil && outputText == nil)
                Divider()
                Button("Delete from Library", role: .destructive) { actions.delete(item) }
            } label: { Image(systemName: "ellipsis") }
            .menuStyle(.borderlessButton)
            .fixedSize()
            .accessibilityLabel("More result actions")
            Spacer(minLength: 8)
            if let onPickForCompare {
                Button(action: onPickForCompare) {
                    Image(systemName: isPickedForCompare ? "checkmark.circle.fill" : "circle")
                        .font(.callout.weight(.medium))
                        .frame(width: 28, height: 28)
                }
                .buttonStyle(.mereIcon(tint: isPickedForCompare ? MereRunTheme.accent : MereRunTheme.textMuted))
                .help(isPickedForCompare ? "Deselect for compare" : "Select to compare")
                .accessibilityLabel("Select to compare")
                .accessibilityAddTraits(isPickedForCompare ? [.isButton, .isSelected] : .isButton)
            }
            if let primaryURL {
                StudioSendToButton(url: primaryURL)
                Button("Save to…") { actions.saveTo(primaryURL) }
                    .buttonStyle(.mereSecondary)
                    .help("Save a copy of the output")
            }
        }
    }

    private func cardIcon(_ systemImage: String, help: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: systemImage)
                .font(.callout.weight(.medium))
                .frame(width: 28, height: 28)
        }
        .buttonStyle(.mereIcon)
        .help(help)
        .accessibilityLabel(help)
    }

    private func copyOutput() {
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        if let primaryURL {
            pasteboard.writeObjects([primaryURL as NSURL])
        } else if let outputText {
            pasteboard.setString(outputText, forType: .string)
        }
        copied = true
        Task {
            try? await Task.sleep(nanoseconds: 1_400_000_000)
            copied = false
        }
    }
}

/// 236pt tiles (radius 8) for images, video, and 3D; audio takes a full-width waveform player.
private struct StudioOutputGrid: View {
    let urls: [URL]
    let tileSide: CGFloat
    var onOpen: ((URL) -> Void)?

    private var tiled: [URL] {
        urls.filter { StudioOutputFileKind.classify($0) != .audio }
    }

    private var audio: [URL] {
        urls.filter { StudioOutputFileKind.classify($0) == .audio }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if !tiled.isEmpty {
                LazyVGrid(
                    columns: [GridItem(.adaptive(minimum: tileSide, maximum: tileSide), spacing: 10, alignment: .leading)],
                    alignment: .leading,
                    spacing: 10
                ) {
                    ForEach(tiled, id: \.self) { url in
                        tile(url)
                    }
                }
            }
            ForEach(audio, id: \.self) { url in
                StudioAudioPlayerView(url: url)
                    .padding(.vertical, 12)
                    .frame(maxWidth: .infinity)
                    .background(MereRunTheme.surfaceRaised.opacity(0.6))
                    .clipShape(RoundedRectangle(cornerRadius: MereRunTheme.Radius.base))
                    .studioFileDrag(url)
                    .studioOutputContextMenu(url)
            }
        }
    }

    @ViewBuilder
    private func tile(_ url: URL) -> some View {
        Group {
            switch StudioOutputFileKind.classify(url) {
            case .image:
                StudioAsyncImagePreview(url: url, maxPixelSize: 720, contentMode: .fill, fallbackSystemImage: "photo")
            case .video:
                StudioVideoPlayerView(url: url)
            case .model3D:
                StudioEmbeddedQuickLookPreview(url: url)
            default:
                Image(systemName: "doc")
                    .font(.system(size: 28, weight: .medium))
                    .foregroundStyle(MereRunTheme.textMuted)
            }
        }
        .frame(width: tileSide, height: tileSide)
        .background(MereRunTheme.surfaceRaised)
        .clipShape(RoundedRectangle(cornerRadius: MereRunTheme.Radius.base))
        .contentShape(RoundedRectangle(cornerRadius: MereRunTheme.Radius.base))
        .onTapGesture {
            if StudioOutputFileKind.classify(url) == .image, let onOpen { onOpen(url) }
            else { QuickLookCoordinator.shared.preview(url) }
        }
        .studioFileDrag(url)
        .studioOutputContextMenu(url)
        .help(url.lastPathComponent)
        .accessibilityLabel("Output \(url.lastPathComponent)")
        .accessibilityHint("Click to inspect the output. Drag it onto an input or out to Finder. Right-click to send or share it.")
    }
}

// MARK: - Running card

/// A run in flight. Observes its `Job` directly: progress, status, and the log tail update here
/// without the workspace re-rendering.
struct StudioRunningCard: View {
    @Environment(\.studioReferenceDate) private var referenceDate

    let item: StudioLibraryItem
    @ObservedObject var job: Job
    let isHighlighted: Bool
    let onCancel: () -> Void

    @State private var showActivity = false

    private var fraction: Double? { job.progress?.fractionCompleted }

    private var statusText: String {
        StudioRunningStatus.text(progress: job.progress, fallback: job.status)
    }

    private var logTail: [LogLine] {
        Array(job.log.lines.suffix(6))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            StudioCardHeader(item: item, when: "now")

            HStack(spacing: 12) {
                StudioProgressBar(fraction: fraction)
                    .frame(maxWidth: .infinity)
                HStack(spacing: 0) {
                    Text(statusText)
                    elapsed
                }
                .font(.system(size: 12, weight: .medium, design: .monospaced))
                .foregroundStyle(MereRunTheme.textSecondary)
                .lineLimit(1)
                .fixedSize()
                Button("Cancel", action: onCancel)
                    .buttonStyle(.mereSecondary)
                    .help("Stop this run (⌘.)")
            }

            VStack(alignment: .leading, spacing: 6) {
                Button {
                    withAnimation(MereRunTheme.Motion.quick) { showActivity.toggle() }
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: showActivity ? "chevron.down" : "chevron.right")
                            .font(.system(size: 9, weight: .semibold))
                        Text("Activity")
                            .font(.caption.weight(.medium))
                    }
                    .foregroundStyle(MereRunTheme.textMuted)
                }
                .buttonStyle(.plain)
                .accessibilityLabel(showActivity ? "Hide activity" : "Show activity")
                if showActivity {
                    VStack(alignment: .leading, spacing: 3) {
                        if logTail.isEmpty {
                            Text("Waiting for the first line of output…")
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundStyle(MereRunTheme.textMuted)
                        }
                        ForEach(logTail) { line in
                            Text(line.text)
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundStyle(MereRunTheme.textMuted)
                                .lineLimit(2)
                                .textSelection(.enabled)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
        .padding(.vertical, 14)
        .padding(.horizontal, 16)
        .feedPanel(borderColor: MereRunTheme.accent.opacity(0.4), isHighlighted: isHighlighted)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Running: \(item.displayTitle), \(statusText)")
    }

    @ViewBuilder
    private var elapsed: some View {
        if let startedAt = job.startedAt {
            TimelineView(.periodic(from: startedAt, by: 1)) { context in
                Text(" · \(StudioTimeFormat.string((referenceDate ?? context.date).timeIntervalSince(startedAt)))")
                    .monospacedDigit()
            }
        }
    }
}

/// A 4pt track on `surfaceRaised` with an accent fill; indeterminate progress shows a soft
/// pulse instead of a false percentage.
struct StudioProgressBar: View {
    let fraction: Double?
    var tint: Color = MereRunTheme.accent

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        GeometryReader { geometry in
            ZStack(alignment: .leading) {
                Capsule().fill(MereRunTheme.surfaceRaised)
                if let fraction {
                    Capsule()
                        .fill(tint)
                        .frame(width: max(4, geometry.size.width * min(max(fraction, 0), 1)))
                        .animation(reduceMotion ? nil : MereRunTheme.Motion.standard, value: fraction)
                } else {
                    Capsule()
                        .fill(tint.opacity(0.55))
                        .frame(width: max(4, geometry.size.width * 0.3))
                }
            }
        }
        .frame(height: 4)
        .accessibilityElement()
        .accessibilityLabel("Progress")
        .accessibilityValue(fraction.map { "\(Int(($0 * 100).rounded())) percent" } ?? "In progress")
    }
}

// MARK: - Queued row

struct StudioQueuedRow: View {
    let item: StudioLibraryItem
    /// 0 is next in line.
    let position: Int
    let isHighlighted: Bool
    let onRemove: () -> Void

    private var positionText: String {
        position == 0 ? "Queued · next" : "Queued · \(position + 1) ahead"
    }

    var body: some View {
        HStack(spacing: 12) {
            Circle()
                .fill(MereRunTheme.yellow)
                .frame(width: 8, height: 8)
            Text(positionText)
                .font(.callout.weight(.medium))
                .foregroundStyle(MereRunTheme.textSecondary)
                .fixedSize()
            Text(item.displayTitle)
                .font(.callout.weight(.medium))
                .foregroundStyle(MereRunTheme.textPrimary)
                .lineLimit(1)
                .truncationMode(.tail)
                .frame(maxWidth: .infinity, alignment: .leading)
            Button("Remove", action: onRemove)
                .buttonStyle(.mereSecondary)
                .help("Take this run out of the queue")
        }
        .padding(.vertical, 12)
        .padding(.horizontal, 16)
        .feedPanel(isHighlighted: isHighlighted)
        .opacity(0.85)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("\(positionText): \(item.displayTitle)")
    }
}

// MARK: - Failure card

/// A run that did not finish: one line that says why, the log behind a disclosure, and Retry.
struct StudioFailureCard: View {
    @Environment(\.studioReferenceDate) private var referenceDate

    let item: StudioLibraryItem
    let job: Job?
    let isHighlighted: Bool
    let actions: StudioFeedActions
    /// Every row of `model list`, to tell a run that failed for want of its model.
    let modelInventory: [StudioModelInventoryRow]

    @State private var showLog = false

    private var logLines: [String] {
        if let job, !job.log.isEmpty { return job.log.lines.map(\.text) }
        return (item.outputText ?? "").components(separatedBy: .newlines).filter { !$0.isBlank }
    }

    /// The CLI's own account of the failure, the last meaningful line of what the run wrote.
    private var failureLine: String {
        StudioFailureSummary.summary(
            outputText: item.outputText,
            logLines: job?.log.lines.map(\.text) ?? [],
            exitCode: job?.exitCode ?? item.exitCode
        )
    }

    /// A managed model the run failed for want of. The CLI's error line says so in its own
    /// words; the card says it plainly and offers the pull, like the readiness card.
    private var missingModel: StudioModelInventoryRow? {
        guard !wasCancelled else { return nil }
        return StudioFailureSummary.missingModel(for: item, in: modelInventory, failureLine: failureLine)
    }

    private var summary: String {
        if item.status == .interrupted { return "Interrupted when Studio closed. Retry to start a new run." }
        if item.status == .cancelled { return "Canceled. Your previous results are kept." }
        if let missingModel { return "\(StudioModelNaming.displayName(missingModel)) isn't on this Mac yet." }
        return failureLine
    }

    private var wasCancelled: Bool {
        if let job, case .cancelled = job.state { return true }
        return item.status == .cancelled || item.exitCode == JobResult.cancelledBeforeStartExitCode
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            StudioCardHeader(item: item, when: StudioFeedTime.label(for: item.createdAt, now: referenceDate ?? Date()))

            HStack(alignment: .top, spacing: 8) {
                Image(systemName: wasCancelled ? "stop.circle" : "exclamationmark.triangle.fill")
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(wasCancelled ? MereRunTheme.textMuted : MereRunTheme.red)
                    .padding(.top, 1)
                Text(summary)
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(MereRunTheme.textPrimary)
                    .lineLimit(3)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }

            HStack(alignment: .top, spacing: 8) {
                VStack(alignment: .leading, spacing: 6) {
                    if !logLines.isEmpty {
                        Button {
                            withAnimation(MereRunTheme.Motion.quick) { showLog.toggle() }
                        } label: {
                            HStack(spacing: 4) {
                                Image(systemName: showLog ? "chevron.down" : "chevron.right")
                                    .font(.system(size: 9, weight: .semibold))
                                Text(showLog ? "Hide log" : "Show log")
                                    .font(.caption.weight(.medium))
                            }
                            .foregroundStyle(MereRunTheme.textMuted)
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(showLog ? "Hide log" : "Show log")
                    }
                    if showLog {
                        ScrollView {
                            VStack(alignment: .leading, spacing: 3) {
                                ForEach(Array(logLines.suffix(80).enumerated()), id: \.offset) { _, line in
                                    Text(line)
                                        .font(.system(size: 11, design: .monospaced))
                                        .foregroundStyle(MereRunTheme.textMuted)
                                        .textSelection(.enabled)
                                }
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .frame(maxHeight: 200)
                    }
                }
                Spacer(minLength: 8)
                if let missingModel {
                    Button {
                        actions.pullModel(missingModel.id)
                    } label: {
                        Label("Download the model", systemImage: "arrow.down.circle.fill")
                    }
                    .buttonStyle(.merePrimary)
                    .help("Download \(StudioModelNaming.displayName(missingModel)) to this Mac")
                }
                if StudioLibraryDraftRestoration.canRestore(item) {
                    // A failed run is the one people most want to adjust, so the composer is a
                    // click away beside the plain retry.
                    Button("Use these settings") { actions.useSettings(item) }
                        .buttonStyle(.mereSecondary)
                        .help("Put this run's prompt, model, and options back in the composer")
                }
                if item.commandDraft != nil, item.templateID != nil {
                    Button("Retry") { actions.retry(item) }
                        .buttonStyle(.mereSecondary)
                        .help("Run the same command again")
                }
            }
        }
        .padding(.vertical, 14)
        .padding(.horizontal, 16)
        .feedPanel(
            borderColor: wasCancelled ? MereRunTheme.border.opacity(0.8) : MereRunTheme.red.opacity(0.4),
            isHighlighted: isHighlighted
        )
        .contextMenu {
            Button("Delete", role: .destructive) { actions.delete(item) }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("\(wasCancelled ? "Canceled" : "Failed"): \(item.displayTitle). \(summary)")
    }
}

// MARK: - Readiness card

/// The bottom card while the mode cannot run: the model to get (with the pull's own progress
/// once it is downloading), or what went wrong checking, each with its next step — get the
/// model, open it in Models when its publisher asks for terms first, choose another model, or
/// check again. Never covers earlier cards.
struct StudioReadinessCard: View {
    let readiness: ModelReadinessState
    let pullJob: Job?
    let actions: StudioReadinessActions
    let onCancelPull: (Job) -> Void
    @Environment(\.studioModelTitles) private var titles

    static let feedID = UUID()

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            // Beside the text in the feed; under it in a narrow column such as the Analyze
            // panel, where the buttons would otherwise crush the message to a word per line.
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .top, spacing: 12) {
                    statusIcon
                    summary
                        .frame(minWidth: 220, idealWidth: 280, maxWidth: .infinity, alignment: .leading)
                    if pullJob == nil {
                        HStack(spacing: 8) { nextSteps }
                            .fixedSize()
                    }
                }
                VStack(alignment: .leading, spacing: 10) {
                    HStack(alignment: .top, spacing: 12) {
                        statusIcon
                        summary
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    if pullJob == nil {
                        HStack(spacing: 8) { nextSteps }
                            .fixedSize()
                            .padding(.leading, 44)
                    }
                }
            }
            if let pullJob {
                StudioPullProgressRow(job: pullJob) { onCancelPull(pullJob) }
            }
        }
        .padding(.vertical, 14)
        .padding(.horizontal, 16)
        .feedPanel(borderColor: statusColor.opacity(0.4))
        .accessibilityElement(children: .contain)
        .accessibilityLabel("\(readiness.title): \(readiness.message(titles: titles))")
    }

    private var statusIcon: some View {
        Image(systemName: statusImage)
            .font(.system(size: 15, weight: .semibold))
            .foregroundStyle(statusColor)
            .frame(width: 32, height: 32)
            .background { Circle().fill(statusColor.opacity(0.12)) }
    }

    private var summary: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(pullJob == nil ? readiness.title : "Getting the model")
                .font(.system(size: 13.5, weight: .semibold))
                .foregroundStyle(MereRunTheme.textPrimary)
            Text(readiness.message(titles: titles))
                .font(.callout)
                .foregroundStyle(MereRunTheme.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
            if !actions.operations.isEmpty {
                Text("Model choices follow the selected operation. Change the operation to see other models.")
                    .font(.callout)
                    .foregroundStyle(MereRunTheme.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let detail = readiness.detail {
                // The CLI's own last line, kept small: it is what makes a wrong model
                // location or a missing binary diagnosable.
                Text(detail)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(MereRunTheme.textMuted)
                    .lineLimit(2)
                    .textSelection(.enabled)
                    .padding(.top, 2)
            }
        }
    }

    /// The buttons for the state, most likely step first. A missing model is fetched here (the
    /// shell shows the publisher's terms first when there are any); an unsupported one is
    /// swapped; a failed check is retried or the model swapped; an unchecked one is checked.
    @ViewBuilder private var nextSteps: some View {
        switch readiness {
        case .notChecked:
            Button("Check the model", action: actions.recheck)
                .buttonStyle(.merePrimary)
                .help("Look for the model on this Mac")
        case .missingModel:
            Button {
                actions.pullModel()
            } label: {
                Label("Download the model", systemImage: "arrow.down.circle.fill")
            }
            .buttonStyle(.merePrimary)
            chooseModelMenu
        case .unsupported:
            chooseModelMenu
            Button("Open in Models", action: actions.openModels)
                .buttonStyle(.mereSecondary)
                .help("See this model in Models")
        case .unknown:
            Button("Check again", action: actions.recheck)
                .buttonStyle(.merePrimary)
                .help("Look for the model again")
            chooseModelMenu
        case .checking, .ready:
            EmptyView()
        }
    }

    /// Operation choices and compatible models stay reachable together when a run is blocked.
    @ViewBuilder private var chooseModelMenu: some View {
        if !actions.operations.isEmpty {
            Menu {
                ForEach(actions.operations) { selection in
                    Section(selection.label) { StudioOperationMenuItems(selection: selection) }
                }
                if actions.showsModelPicker {
                    Divider()
                    modelPicker.items
                }
            } label: {
                MereSecondaryMenuLabel("Change operation or model", systemImage: "chevron.up.chevron.down")
            }
            .menuStyle(.button)
            .buttonStyle(.plain)
            .menuIndicator(.hidden)
            .fixedSize()
            .help("Choose an operation, then one of its compatible models")
            .accessibilityLabel("Change operation or model")
        } else if actions.showsModelPicker {
            modelPicker
            .fixedSize()
            .help("Choose a different model for this task")
            .accessibilityLabel("Choose another model")
        } else {
            Button("Browse Models…", action: actions.openModels)
                .buttonStyle(.mereSecondary)
        }
    }

    private var modelPicker: StudioModelPicker<MereSecondaryMenuLabel> {
        StudioModelPicker(scope: actions.scope, model: actions.model, modelInventory: actions.modelInventory,
                          onShowModels: actions.openModels) {
            MereSecondaryMenuLabel("Choose another model", systemImage: "chevron.up.chevron.down")
        }
    }

    private var statusImage: String {
        if pullJob != nil { return "arrow.down.circle" }
        if readiness.isChecking { return "hourglass" }
        if readiness == .notChecked { return "questionmark.circle" }
        return readiness.canPull ? "arrow.down.circle" : "exclamationmark.triangle"
    }

    private var statusColor: Color {
        if pullJob != nil || readiness.isChecking || readiness == .notChecked { return MereRunTheme.accent }
        return readiness.canPull ? MereRunTheme.yellow : MereRunTheme.red
    }
}

/// The pull's bar, bytes, and Cancel, observing the `model pull` job itself.
private struct StudioPullProgressRow: View {
    @ObservedObject var job: Job
    let onCancel: () -> Void

    var body: some View {
        HStack(spacing: 12) {
            StudioProgressBar(fraction: job.progress?.fractionCompleted)
                .frame(maxWidth: .infinity)
            Text(job.progress?.detail ?? job.status)
                .font(.system(size: 12, weight: .medium, design: .monospaced))
                .foregroundStyle(MereRunTheme.textSecondary)
                .lineLimit(1)
                .fixedSize()
            Button("Cancel", action: onCancel)
                .buttonStyle(.mereSecondary)
        }
    }
}

// MARK: - New result pill

private struct StudioNewResultPill: View {
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Text("New result ↓")
                .font(.caption.weight(.semibold))
                .foregroundStyle(MereRunTheme.onAccent)
                .padding(.horizontal, 12)
                .frame(height: 26)
                .background { Capsule().fill(MereRunTheme.accent) }
                .mereShadow(radius: 8, y: 3)
        }
        .buttonStyle(.plain)
        .help("Scroll to the result that just finished")
        .accessibilityLabel("New result. Scroll to it")
    }
}
