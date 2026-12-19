import AppKit
import StudioKit
import SwiftUI

/// Run history as a column beside the current task: filtered to the current domain (or All) and
/// to a kind or favorites, searchable, shown as rows or as a grid of thumbnails, grouped by day,
/// keyboard-navigable (arrows move, Space previews), with Quick Look surfacing on hover. Picking a
/// row of another domain switches the destination; ⌘ and ⇧ build a batch to reveal, save, or
/// delete in one go, and any row can be dragged onto another task's well or out to Finder or another app,
/// or sent to another task's input or shared from its context menu.
struct StudioLibraryPanel: View {
    let items: [StudioLibraryItem]
    let domain: StudioDomain
    @Binding var scope: StudioLibraryScope
    @Binding var viewMode: StudioLibraryViewMode
    @Binding var kind: StudioLibraryKind
    @Binding var favoritesOnly: Bool
    let progressByID: [UUID: StudioRunProgress]
    @Binding var selectedID: UUID?
    /// A row the user picked (click or arrow keys), as opposed to a programmatic selection.
    let onSelect: (StudioLibraryItem) -> Void
    /// Rows to forget, and whether their files go to the Trash with them.
    let onDelete: (Set<UUID>, Bool) -> Void
    let onRename: (UUID, String) -> Void
    let onToggleFavorite: (UUID) -> Void
    let onQuickLook: (URL) -> Void
    let onReveal: ([URL]) -> Void
    /// "Save to…": copy these rows' artifacts somewhere the user chooses.
    let onExport: ([StudioLibraryItem]) -> Void
    let onRetry: (StudioLibraryItem) -> Void
    let onEdit: (StudioLibraryItem) -> Void
    /// "Use these settings": put the run's recorded prompt, model, and options in its task's composer.
    let onUseSettings: (StudioLibraryItem) -> Void
    /// "Compare": two to four finished results of one kind, or a variation group, side by side.
    let onCompare: ([StudioLibraryItem]) -> Void
    /// "Run variations": the row's command 2, 4, or 8 times with a new seed each.
    let onRunVariations: (StudioLibraryItem, StudioVariationCount) -> Void
    /// Extra leading space for the header while the window's traffic lights sit over it.
    var leadingInset: CGFloat = 0

    @State private var searchText = ""
    @State private var renamingID: UUID?
    @State private var renameText = ""
    /// The batch ⌘/⇧ click builds. Always contains the open row when there is one.
    @State private var batch: Set<UUID> = []
    @State private var anchorID: UUID?
    @State private var pendingDelete: StudioLibraryDeleteRequest?
    @State private var showsFilters = false
    @State private var collectionPrompt: StudioCollectionNamePrompt?
    /// The collection, model, and task filters, per window beside the kind and favorites ones.
    /// Empty means no filter.
    @SceneStorage("studio.libraryCollection") private var storedCollectionID = ""
    @SceneStorage("studio.libraryModel") private var storedModelID = ""
    @SceneStorage("studio.libraryTask") private var storedTask = ""
    @FocusState private var renameFocused: Bool
    @EnvironmentObject private var library: StudioLibraryStore
    @FocusState private var searchFocused: Bool
    @Environment(\.studioLibrarySeed) private var seed
    @Environment(\.studioReferenceDate) private var referenceDate
    @Environment(\.studioModelTitles) private var titles
    @Environment(\.studioScopeSource) private var scopeSource

    /// The layout the column draws in — the user's, unless a render is staging the other one.
    private var effectiveViewMode: StudioLibraryViewMode {
        seed?.viewMode ?? viewMode
    }

    private var effectiveScope: StudioLibraryScope {
        seed?.scope ?? scope
    }

    private var currentFilter: StudioLibraryFilter {
        StudioLibraryFilter(
            scope: effectiveScope,
            domain: domain,
            kind: kind,
            favoritesOnly: favoritesOnly,
            query: searchText,
            collection: selectedCollection,
            modelID: modelFilter.wrappedValue,
            task: taskFilter.wrappedValue
        )
    }

    private var selectedCollection: StudioLibraryCollection? {
        let id = seed?.collectionID ?? UUID(uuidString: storedCollectionID)
        return library.collections.first { $0.id == id }
    }

    private var collectionFilter: Binding<UUID?> {
        Binding(
            get: { selectedCollection?.id },
            set: { storedCollectionID = $0?.uuidString ?? "" }
        )
    }

    private var modelFilter: Binding<String?> {
        Binding(
            get: { seed?.modelID ?? (storedModelID.isEmpty ? nil : storedModelID) },
            set: { storedModelID = $0 ?? "" }
        )
    }

    private var taskFilter: Binding<StudioTask?> {
        Binding(
            get: { seed?.task ?? StudioTask(rawValue: storedTask) },
            set: { storedTask = $0?.rawValue ?? "" }
        )
    }

    /// The tasks and models the filter offers: what the rows in scope hold, plus the current
    /// choice when no row in scope holds it any more, so it can still be seen and cleared.
    private var taskOptions: [StudioLibraryFilterOption<StudioTask>] {
        var options = StudioLibraryPresenter.taskOptions(in: scopedItems, scope: effectiveScope)
        if let task = taskFilter.wrappedValue, !options.contains(where: { $0.value == task }) {
            options.append(StudioLibraryFilterOption(value: task, title: task.title))
        }
        return options
    }

    private var modelOptions: [StudioLibraryFilterOption<String>] {
        var options = StudioLibraryPresenter.modelOptions(in: scopedItems, titles: titles)
        if let modelID = modelFilter.wrappedValue, !options.contains(where: { $0.value == modelID }) {
            options.append(StudioLibraryFilterOption(value: modelID, title: StudioModelNaming.displayName(modelID, titles: titles)))
        }
        return options
    }

    /// Every grouped row's "2 of 4", read across the whole Library so a filter never renumbers it.
    private var variationPositions: [UUID: StudioVariationPosition] {
        StudioVariations.positions(in: items)
    }

    private var scopedItems: [StudioLibraryItem] {
        StudioLibraryPresenter.scoped(items, scope: effectiveScope, domain: domain)
    }

    private var filteredItems: [StudioLibraryItem] {
        StudioLibraryPresenter.filter(items, with: currentFilter, titles: titles)
    }

    private var daySections: [(day: Date, title: String, items: [StudioLibraryItem])] {
        let calendar = Calendar.current
        var order: [Date] = []
        var grouped: [Date: [StudioLibraryItem]] = [:]
        for item in filteredItems {
            let day = calendar.startOfDay(for: item.createdAt)
            if grouped[day] == nil { order.append(day) }
            grouped[day, default: []].append(item)
        }
        return order.map { day in
            (day: day, title: sectionTitle(for: day), items: grouped[day] ?? [])
        }
    }

    private func sectionTitle(for day: Date) -> String {
        let now = referenceDate ?? Date()
        let calendar = Calendar.current
        if calendar.isDate(day, inSameDayAs: now) { return "Today" }
        if let yesterday = calendar.date(byAdding: .day, value: -1, to: now), calendar.isDate(day, inSameDayAs: yesterday) {
            return "Yesterday"
        }
        return Self.sectionFormatter.string(from: day)
    }

    private static let sectionFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.dateStyle = .medium
        formatter.timeStyle = .none
        formatter.doesRelativeDateFormatting = false
        return formatter
    }()

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            header
            searchRow
            if !library.collections.isEmpty {
                StudioLibraryCollectionChips(
                    collections: library.collections,
                    memberCount: library.memberCount,
                    selectedID: collectionFilter,
                    onNew: { collectionPrompt = .create(itemIDs: []) },
                    onRename: { collectionPrompt = .rename($0) },
                    onDelete: { library.deleteCollection(id: $0.id) },
                    onDrop: addDroppedFiles
                )
            }

            if filteredItems.isEmpty {
                emptyState
            } else {
                content
            }

            if batch.count > 1 {
                batchBar
            }
        }
        .background(MereRunTheme.background)
        .confirmationDialog(
            pendingDelete.map(\.title) ?? "",
            isPresented: deleteBinding,
            titleVisibility: .visible
        ) {
            Button("Delete and Move Files to Trash", role: .destructive) {
                if let pendingDelete { onDelete(pendingDelete.ids, true) }
                clearBatch()
            }
            Button("Delete, Keep Files", role: .destructive) {
                if let pendingDelete { onDelete(pendingDelete.ids, false) }
                clearBatch()
            }
            Button("Cancel", role: .cancel) { pendingDelete = nil }
        } message: {
            Text("Deleting removes the run from the Library. Its files stay on disk unless you move them to the Trash.")
        }
        .studioCollectionNamePrompt($collectionPrompt, library: library)
        .onAppear(perform: applyBatchSeed)
        .onChange(of: selectedID) { _, newValue in
            // A programmatic selection (a run finishing, a deep link) replaces the batch, so the
            // batch bar never claims rows the user can no longer see selected. A seeded batch is
            // the harness staging a render, and holds.
            guard seed?.batchCount == nil, let newValue, !batch.contains(newValue) else { return }
            batch = [newValue]
            anchorID = newValue
        }
    }

    private var deleteBinding: Binding<Bool> {
        Binding(get: { pendingDelete != nil }, set: { if !$0 { pendingDelete = nil } })
    }

    // MARK: - Header

    private var header: some View {
        HStack(spacing: 8) {
            Text("Library")
                .font(.callout.weight(.semibold))
                .foregroundStyle(MereRunTheme.textPrimary)
            Text("\(scopedItems.count)")
                .font(.caption.weight(.medium))
                .foregroundStyle(MereRunTheme.textMuted)
                .accessibilityLabel("\(scopedItems.count) runs")
            Spacer(minLength: 0)
            if leadingInset > 0 {
                Menu {
                    Picker("Library scope", selection: Binding(get: { effectiveScope }, set: { scope = $0 })) {
                        Text(domain.title).tag(StudioLibraryScope.domain)
                        Text("All tasks").tag(StudioLibraryScope.all)
                    }
                } label: {
                    Image(systemName: "line.3.horizontal.decrease")
                }
                .menuStyle(.borderlessButton).fixedSize()
                .accessibilityLabel("Library scope: " + (effectiveScope == .domain ? domain.title : "All tasks"))
            } else {
                MereSegmentedControl(
                    StudioLibraryScope.allCases,
                    selection: Binding(get: { effectiveScope }, set: { scope = $0 }),
                    accessibilityLabel: "Library scope"
                ) { scope in
                    scope == .domain ? domain.title : "All"
                }
            }
        }
        .padding(.top, 14)
        .padding(.leading, 14 + leadingInset)
        .padding(.trailing, 14)
        .padding(.bottom, 8)
    }

    /// The search field with the kind/favorites filter and the list-or-grid toggle beside it, so
    /// the column keeps the header row the design calls for.
    private var searchRow: some View {
        HStack(spacing: 4) {
            searchField
            filterMenu
            viewModeButton
        }
        .frame(height: 28)
        .padding(.horizontal, 12)
        .padding(.bottom, 8)
    }

    private var searchField: some View {
        HStack(spacing: 6) {
            Image(systemName: "magnifyingglass")
                .font(.callout.weight(.medium))
                .foregroundStyle(MereRunTheme.textMuted)
            TextField("Search", text: $searchText)
                .textFieldStyle(.plain)
                .font(.callout)
                .foregroundStyle(MereRunTheme.textPrimary)
                .focused($searchFocused)
                .studioSearchFocus(.library, focused: $searchFocused)
                .accessibilityLabel("Search Library")
            if !searchText.isEmpty {
                Button {
                    searchText = ""
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.caption)
                }
                .buttonStyle(.mereIcon(tint: MereRunTheme.textMuted))
                .accessibilityLabel("Clear search")
            }
        }
        .padding(.horizontal, 10)
        .frame(maxWidth: .infinity)
        .frame(height: 28)
        .background {
            Capsule()
                .fill(MereRunTheme.surface)
                .overlay {
                    Capsule().strokeBorder(MereRunTheme.border.opacity(0.8), lineWidth: 1)
                }
        }
    }

    private var isFiltering: Bool {
        kind != .all || favoritesOnly || modelFilter.wrappedValue != nil || taskFilter.wrappedValue != nil
    }

    private var filterMenu: some View {
        Button {
            showsFilters.toggle()
        } label: {
            Image(systemName: isFiltering ? "line.3.horizontal.decrease.circle.fill" : "line.3.horizontal.decrease.circle")
                .font(.callout.weight(.medium))
                .frame(width: 22, height: 24)
        }
        .buttonStyle(.mereIcon(tint: isFiltering ? MereRunTheme.accent : MereRunTheme.textMuted))
        .popover(isPresented: $showsFilters, arrowEdge: .bottom) {
            StudioLibraryFilterPanel(
                kind: $kind,
                favoritesOnly: $favoritesOnly,
                task: taskFilter,
                modelID: modelFilter,
                taskOptions: taskOptions,
                modelOptions: modelOptions
            )
        }
        .help("Filter the Library by kind, task, model, or favorites")
        .accessibilityLabel("Filter")
        .accessibilityValue(filterSummary)
    }

    /// What the filter is set to, for VoiceOver: "Images, Generate, Z-Image Turbo 4-bit, favorites only".
    private var filterSummary: String {
        var parts = [kind.title]
        if let task = taskFilter.wrappedValue { parts.append(task.title) }
        if let modelID = modelFilter.wrappedValue { parts.append(StudioModelNaming.displayName(modelID, titles: titles)) }
        if favoritesOnly { parts.append("favorites only") }
        return parts.joined(separator: ", ")
    }

    private var viewModeButton: some View {
        Button {
            viewMode = viewMode == .list ? .grid : .list
        } label: {
            Image(systemName: effectiveViewMode == .list ? StudioLibraryViewMode.grid.systemImage : StudioLibraryViewMode.list.systemImage)
                .font(.callout.weight(.medium))
                .frame(width: 22, height: 24)
        }
        .buttonStyle(.mereIcon(tint: MereRunTheme.textMuted))
        .help(effectiveViewMode == .list ? "Show as a grid" : "Show as a list")
        .accessibilityLabel(effectiveViewMode == .list ? "Show as a grid" : "Show as a list")
    }

    private var emptyState: some View {
        VStack(spacing: MereRunTheme.Spacing.sm) {
            Image(systemName: "rectangle.stack")
                .font(.system(size: 28, weight: .semibold))
                .foregroundStyle(MereRunTheme.textMuted)
            Text(emptyMessage)
                .font(MereRunTheme.captionFont)
                .foregroundStyle(MereRunTheme.textMuted)
                .multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(MereRunTheme.Spacing.xl)
    }

    private var emptyMessage: String {
        if items.isEmpty { return "Runs you create appear here." }
        if scopedItems.isEmpty { return "No \(domain.title) runs yet. Choose All to see every run." }
        if let selectedCollection, !scopedItems.contains(where: { selectedCollection.contains($0.id) }) {
            return "Nothing in \(selectedCollection.name) here yet. Drag a run onto it, or use Add to collection."
        }
        if favoritesOnly { return "No favorites here yet. Star a run to keep it close." }
        if modelFilter.wrappedValue != nil || taskFilter.wrappedValue != nil {
            return "No runs match these filters. Clear them to see every run."
        }
        if kind != .all { return "No \(kind.title.lowercased()) here. Choose All kinds to see every run." }
        return "No matching runs."
    }

    // MARK: - Rows and tiles

    private var content: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 2, pinnedViews: []) {
                ForEach(daySections, id: \.day) { section in
                    MereEyebrow(section.title)
                        .padding(.horizontal, 8)
                        .padding(.top, 6)
                        .padding(.bottom, 2)

                    if effectiveViewMode == .list {
                        let positions = variationPositions
                        ForEach(section.items) { item in
                            row(for: item, variation: positions[item.id])
                        }
                    } else {
                        grid(for: section.items)
                    }
                }
            }
            .padding(.horizontal, 6)
            .padding(.bottom, MereRunTheme.Spacing.sm)
        }
        .focusable()
        // Finder-style keys: arrows move the selection, Space previews the selected output
        // (ignored when it has none, so it never swallows the key destructively).
        .onKeyPress(.space) {
            guard let id = selectedID,
                  let url = items.first(where: { $0.id == id })?.outputURL else { return .ignored }
            onQuickLook(url)
            return .handled
        }
        .onKeyPress(.upArrow) { moveSelection(by: -1) }
        .onKeyPress(.downArrow) { moveSelection(by: 1) }
        // File ▸ Delete from Library… (⌘⌫) reads this only while the list has focus.
        .focusedValue(\.studioLibraryDeletion, deletion)
    }

    /// What ⌘⌫ deletes: the batch, else the open row, through the same confirmation as the
    /// context menu's Delete….
    private var deletion: StudioLibraryDeletion? {
        let ids = batch.isEmpty ? Set(selectedID.map { [$0] } ?? []) : batch
        let visible = Set(filteredItems.map(\.id))
        guard !ids.isEmpty, ids.isSubset(of: visible) else { return nil }
        return StudioLibraryDeletion(count: ids.count) {
            pendingDelete = StudioLibraryDeleteRequest(ids: ids, count: ids.count)
        }
    }

    private func row(for item: StudioLibraryItem, variation: StudioVariationPosition?) -> some View {
        StudioLibraryRow(
            item: item,
            variation: variation,
            progress: progressByID[item.id],
            isSelected: isSelected(item.id),
            isRenaming: renamingID == item.id,
            renameText: $renameText,
            renameFocused: $renameFocused,
            onQuickLook: item.outputURL.map { url in { onQuickLook(url) } },
            onToggleFavorite: { onToggleFavorite(item.id) },
            onCommitRename: { commitRename(for: item) },
            onCancelRename: { renamingID = nil },
            action: { click(item) }
        )
        .studioFileDrag(item.outputURL)
        .contextMenu { menu(for: item) }
        .studioShareAnchor()
    }

    private func grid(for sectionItems: [StudioLibraryItem]) -> some View {
        LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 6), count: 3), spacing: 6) {
            ForEach(sectionItems) { item in
                StudioLibraryTile(
                    item: item,
                    progress: progressByID[item.id],
                    isSelected: isSelected(item.id),
                    onToggleFavorite: { onToggleFavorite(item.id) },
                    action: { click(item) }
                )
                .studioFileDrag(item.outputURL)
                .contextMenu { menu(for: item) }
                .studioShareAnchor()
            }
        }
        .padding(.horizontal, 2)
        .padding(.bottom, 4)
    }

    @ViewBuilder
    private func menu(for item: StudioLibraryItem) -> some View {
        if batch.count > 1, batch.contains(item.id) {
            if let comparable = comparableBatch {
                Button("Compare \(comparable.count)") { onCompare(comparable) }
                Divider()
            }
            Button("Reveal \(batch.count) in Finder") { onReveal(urls(in: batch)) }
            Button("Save \(batch.count) to…") { onExport(items(in: batch)) }
            StudioShareMenuItem(urls: urls(in: batch))
            Divider()
            collectionItems(for: batchIDs)
            Divider()
            Button("Delete \(batch.count)…", role: .destructive) {
                pendingDelete = StudioLibraryDeleteRequest(ids: batch, count: batch.count)
            }
        } else {
            if let url = item.outputURL {
                StudioSendToMenuItems(url: url)
                StudioShareMenuItem(urls: [url])
                Divider()
                Button("Quick Look") { onQuickLook(url) }
                Button("Reveal in Finder") { onReveal([url]) }
                Button("Save to…") { onExport([item]) }
            }
            Button(item.isStarred ? "Remove from favorites" : "Add to favorites") {
                onToggleFavorite(item.id)
            }
            collectionItems(for: [item.id])
            if let group = item.variationGroup {
                let members = StudioCompare.groupItems(group, in: items)
                if members.count >= StudioCompare.selectionRange.lowerBound {
                    Button("Compare \(members.count) variations") { onCompare(members) }
                }
            }
            if item.commandDraft != nil, item.templateID != nil {
                Divider()
                if StudioLibraryDraftRestoration.canRestore(item) {
                    Button("Use these settings") { onUseSettings(item) }
                }
                Button("Run again") { onRetry(item) }
                if StudioVariations.applies(to: item, source: scopeSource) {
                    StudioVariationsMenuItems { onRunVariations(item, $0) }
                }
                Button("Edit command…") { onEdit(item) }
            }
            Divider()
            Button("Rename") { beginRename(item) }
            Button("Delete…", role: .destructive) {
                pendingDelete = StudioLibraryDeleteRequest(ids: [item.id], count: 1)
            }
        }
    }

    private var batchBar: some View {
        HStack(spacing: 6) {
            Text("\(batch.count) selected")
                .font(.caption.weight(.medium))
                .foregroundStyle(MereRunTheme.textSecondary)
            Spacer(minLength: 0)
            // Icons, not labels: three words do not fit a 248pt column beside the count.
            if let comparable = comparableBatch {
                batchAction(systemImage: StudioVariationSymbols.compare, label: "Compare", tint: MereRunTheme.textSecondary) {
                    onCompare(comparable)
                }
            }
            batchAction(systemImage: "folder", label: "Reveal in Finder", tint: MereRunTheme.textSecondary) {
                onReveal(urls(in: batch))
            }
            .disabled(urls(in: batch).isEmpty)
            batchAction(systemImage: "square.and.arrow.down", label: "Save to…", tint: MereRunTheme.textSecondary) {
                onExport(items(in: batch))
            }
            .disabled(urls(in: batch).isEmpty)
            Menu {
                StudioCollectionMenuItems(
                    itemIDs: batchIDs,
                    collections: library.collections,
                    onToggle: { library.toggleMembership(collectionID: $0.id, itemIDs: batchIDs) },
                    onNew: { collectionPrompt = .create(itemIDs: batchIDs) }
                )
            } label: {
                Image(systemName: "rectangle.stack.badge.plus")
                    .font(.callout.weight(.medium))
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .frame(width: 26, height: 24)
            .foregroundStyle(MereRunTheme.textSecondary)
            .help("Add to collection")
            .accessibilityLabel("Add \(batch.count) runs to a collection")
            batchAction(systemImage: "trash", label: "Delete \(batch.count) runs", tint: MereRunTheme.red) {
                pendingDelete = StudioLibraryDeleteRequest(ids: batch, count: batch.count)
            }
        }
        .padding(.horizontal, 12)
        .frame(height: 36)
        .background(MereRunTheme.surface)
        .overlay(alignment: .top) {
            Rectangle().fill(MereRunTheme.border.opacity(0.55)).frame(height: 1)
        }
    }

    private func batchAction(
        systemImage: String,
        label: String,
        tint: Color,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Image(systemName: systemImage)
                .font(.callout.weight(.medium))
                .frame(width: 26, height: 24)
        }
        .buttonStyle(.mereIcon(tint: tint))
        .help(label)
        .accessibilityLabel(label)
    }

    // MARK: - Collections

    /// A row's or a batch's collection items: Add to collection, and Remove from the collection
    /// the column is showing.
    @ViewBuilder
    private func collectionItems(for ids: [UUID]) -> some View {
        StudioAddToCollectionMenu(
            itemIDs: ids,
            collections: library.collections,
            onToggle: { library.toggleMembership(collectionID: $0.id, itemIDs: ids) },
            onNew: { collectionPrompt = .create(itemIDs: ids) }
        )
        if let selectedCollection, ids.contains(where: selectedCollection.contains) {
            Button("Remove from \(selectedCollection.name)") {
                library.removeFromCollection(id: selectedCollection.id, itemIDs: ids)
            }
        }
    }

    /// The batch in the column's order, so a collection lists its runs the way they were seen.
    private var batchIDs: [UUID] {
        filteredItems.map(\.id).filter(batch.contains)
    }

    private func addDroppedFiles(_ collection: StudioLibraryCollection, _ urls: [URL]) -> Bool {
        let ids = library.itemIDs(producing: urls)
        guard !ids.isEmpty else { return false }
        library.addToCollection(id: collection.id, itemIDs: ids)
        return true
    }

    // MARK: - Selection

    private func applyBatchSeed() {
        guard let batchCount = seed?.batchCount, batchCount > 1 else { return }
        let visible = filteredItems.prefix(batchCount).map(\.id)
        batch = Set(visible)
        anchorID = visible.first
    }

    private func isSelected(_ id: UUID) -> Bool {
        selectedID == id || batch.contains(id)
    }

    private func click(_ item: StudioLibraryItem) {
        let result = StudioLibrarySelection.click(
            on: item.id,
            visible: filteredItems.map(\.id),
            selection: batch,
            anchor: anchorID,
            modifiers: StudioLibrarySelection.Modifiers(event: NSEvent.modifierFlags)
        )
        batch = result.selection
        anchorID = result.anchor
        if result.opened != nil { onSelect(item) }
    }

    private func clearBatch() {
        pendingDelete = nil
        batch = selectedID.map { [$0] } ?? []
    }

    private func moveSelection(by offset: Int) -> KeyPress.Result {
        let visible = filteredItems
        guard !visible.isEmpty else { return .ignored }
        guard let selectedID, let index = visible.firstIndex(where: { $0.id == selectedID }) else {
            if let edge = offset > 0 ? visible.first : visible.last { select(edge) }
            return .handled
        }
        let next = min(max(index + offset, 0), visible.count - 1)
        select(visible[next])
        return .handled
    }

    private func select(_ item: StudioLibraryItem) {
        batch = [item.id]
        anchorID = item.id
        onSelect(item)
    }

    private func items(in ids: Set<UUID>) -> [StudioLibraryItem] {
        filteredItems.filter { ids.contains($0.id) }
    }

    private func urls(in ids: Set<UUID>) -> [URL] {
        items(in: ids).compactMap(\.outputURL)
    }

    /// The rows a batch can compare: two to four, all finished and of one kind (pictures,
    /// sounds, or videos). The oldest run is the "A" side (the column lists newest first, so
    /// this is the reverse of its order): a comparison reads as what changed since.
    private var comparableBatch: [StudioLibraryItem]? {
        let selected = items(in: batch)
        guard selected.count == batch.count, StudioCompare.comparableMedia(selected) != nil else { return nil }
        return selected.sorted { $0.createdAt < $1.createdAt }
    }

    // MARK: - Rename

    private func beginRename(_ item: StudioLibraryItem) {
        renameText = item.displayTitle
        renamingID = item.id
        renameFocused = true
    }

    private func commitRename(for item: StudioLibraryItem) {
        guard renamingID == item.id else { return }
        onRename(item.id, renameText)
        renamingID = nil
    }
}

/// The state a render wants the column in. Only the snapshot harness sets this — the column's own
/// view mode lives in `@SceneStorage`, which no scene backs offscreen, and a batch is built by
/// ⌘-clicking, which a render cannot do. The app leaves it nil.
struct StudioLibrarySeed: Equatable {
    var viewMode: StudioLibraryViewMode?
    var scope: StudioLibraryScope?
    /// How many of the visible rows start out selected together.
    var batchCount: Int?
    /// The collection, model, and task the column starts filtered to.
    var collectionID: UUID?
    var modelID: String?
    var task: StudioTask?
}

private struct StudioLibrarySeedKey: EnvironmentKey {
    static let defaultValue: StudioLibrarySeed? = nil
}

extension EnvironmentValues {
    var studioLibrarySeed: StudioLibrarySeed? {
        get { self[StudioLibrarySeedKey.self] }
        set { self[StudioLibrarySeedKey.self] = newValue }
    }
}

/// One pending Delete, so the dialog knows how many rows it is about.
private struct StudioLibraryDeleteRequest: Identifiable {
    let ids: Set<UUID>
    let count: Int

    var id: Int { ids.hashValue }

    var title: String {
        count == 1 ? "Delete this run?" : "Delete \(count) runs?"
    }
}

/// One Library row: a 40pt thumbnail (or a glyph tile), the title on one line, and a meta line
/// that carries a status dot while the run is queued, running, or failed. Hovering reveals the
/// favorite star and Quick Look; renaming happens in place, never in a dialog.
private struct StudioLibraryRow: View {
    let item: StudioLibraryItem
    /// "2 of 4" for a run of a "Run variations" group.
    let variation: StudioVariationPosition?
    let progress: StudioRunProgress?
    let isSelected: Bool
    let isRenaming: Bool
    @Binding var renameText: String
    var renameFocused: FocusState<Bool>.Binding
    let onQuickLook: (() -> Void)?
    let onToggleFavorite: () -> Void
    let onCommitRename: () -> Void
    let onCancelRename: () -> Void
    let action: () -> Void

    @State private var hovering = false

    private static let timeFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.dateStyle = .none
        formatter.timeStyle = .short
        return formatter
    }()

    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) {
                StudioLibraryThumbnail(item: item, side: 40)
                    .frame(width: 40, height: 40)
                    .background(MereRunTheme.surfaceRaised)
                    .clipShape(RoundedRectangle(cornerRadius: MereRunTheme.Radius.sm))

                VStack(alignment: .leading, spacing: 1) {
                    if isRenaming {
                        TextField("Name", text: $renameText)
                            .textFieldStyle(.plain)
                            .font(.system(size: 12.5, weight: .medium))
                            .foregroundStyle(MereRunTheme.textPrimary)
                            .focused(renameFocused)
                            .onSubmit(onCommitRename)
                            .onExitCommand(perform: onCancelRename)
                            .onChange(of: renameFocused.wrappedValue) { _, focused in
                                if !focused { onCommitRename() }
                            }
                    } else {
                        Text(item.displayTitle)
                            .font(.system(size: 12.5, weight: .medium))
                            .foregroundStyle(MereRunTheme.textPrimary)
                            .lineLimit(1)
                            .truncationMode(.tail)
                    }
                    HStack(spacing: 4) {
                        if let statusColor {
                            Circle()
                                .fill(statusColor)
                                .frame(width: 8, height: 8)
                        }
                        if let variation {
                            Image(systemName: StudioVariationSymbols.variations)
                                .font(.system(size: 9, weight: .semibold))
                                .foregroundStyle(MereRunTheme.accent)
                                .help(variation.title)
                        }
                        Text(meta)
                            .font(.caption.weight(.medium))
                            .foregroundStyle(MereRunTheme.textMuted)
                            .lineLimit(1)
                    }
                }

                Spacer(minLength: 0)

                if hovering || item.isStarred {
                    Button(action: onToggleFavorite) {
                        Image(systemName: item.isStarred ? "star.fill" : "star")
                            .font(.caption.weight(.semibold))
                            .frame(width: 20, height: 24)
                    }
                    .buttonStyle(.mereIcon(tint: item.isStarred ? MereRunTheme.yellow : MereRunTheme.textMuted))
                    .help(item.isStarred ? "Remove from favorites" : "Add to favorites")
                    .accessibilityLabel(item.isStarred ? "Remove from favorites" : "Add to favorites")
                    .transition(.opacity)
                }

                if hovering, let onQuickLook {
                    Button {
                        onQuickLook()
                    } label: {
                        Image(systemName: "eye")
                            .font(.caption.weight(.semibold))
                            .frame(width: 24, height: 24)
                    }
                    .buttonStyle(.mereIcon)
                    .help("Quick Look (Space)")
                    .accessibilityLabel("Quick Look")
                    .transition(.opacity)
                }
            }
            .padding(.vertical, 6)
            .padding(.horizontal, 8)
            .background {
                RoundedRectangle(cornerRadius: MereRunTheme.Radius.md)
                    .fill(rowFill)
            }
            .contentShape(RoundedRectangle(cornerRadius: MereRunTheme.Radius.md))
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .animation(MereRunTheme.Motion.quick, value: hovering)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(item.displayKindTitle), \(item.status.rawValue), \(item.displayTitle)")
        .accessibilityValue(item.isStarred ? "\(meta), favorite" : meta)
        .accessibilityAddTraits(isSelected ? [.isButton, .isSelected] : .isButton)
    }

    private var rowFill: Color {
        if isSelected { return MereRunTheme.accentSoft }
        if hovering { return MereRunTheme.hoverFill }
        return .clear
    }

    private var kindTitle: String {
        StudioLibraryRowMeta.kindTitle(for: item)
    }

    /// "Generate · 12:43 PM" once done; "Running · 62%" / "Queued" / "Failed · 12:43 PM" otherwise,
    /// led by "2 of 4" for a run of a variation group.
    private var meta: String {
        let text = StudioLibraryRowMeta.text(
            item: item,
            kindTitle: kindTitle,
            progress: progress,
            formatter: Self.timeFormatter
        )
        return variation.map { "\($0.index) of \($0.count) · " + text } ?? text
    }

    private var statusColor: Color? {
        StudioLibraryRowMeta.statusColor(for: item.status)
    }
}

/// One grid tile: the thumbnail alone until the pointer arrives, then the title over it.
private struct StudioLibraryTile: View {
    let item: StudioLibraryItem
    let progress: StudioRunProgress?
    let isSelected: Bool
    let onToggleFavorite: () -> Void
    let action: () -> Void

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            // The square comes from an empty spacer, not from the thumbnail: a `scaledToFill`
            // picture has no size of its own to fit, and would otherwise stretch the tile.
            Color.clear
                .frame(maxWidth: .infinity)
                .aspectRatio(1, contentMode: .fit)
                .background(MereRunTheme.surfaceRaised)
                .overlay { StudioLibraryThumbnail(item: item, side: 72) }
                .clipShape(RoundedRectangle(cornerRadius: MereRunTheme.Radius.sm))
                .overlay(alignment: .bottom) {
                    if hovering {
                        Text(item.displayTitle)
                            .font(.system(size: 9.5, weight: .medium))
                            .foregroundStyle(.white)
                            .lineLimit(2)
                            .multilineTextAlignment(.leading)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.horizontal, 4)
                            .padding(.vertical, 3)
                            .background(Color.black.opacity(0.55))
                            .transition(.opacity)
                    }
                }
                .overlay(alignment: .topLeading) {
                    if let statusColor = StudioLibraryRowMeta.statusColor(for: item.status) {
                        Circle()
                            .fill(statusColor)
                            .frame(width: 7, height: 7)
                            .padding(4)
                    }
                }
                .overlay(alignment: .topTrailing) {
                    if hovering || item.isStarred {
                        Button(action: onToggleFavorite) {
                            Image(systemName: item.isStarred ? "star.fill" : "star")
                                .font(.system(size: 9, weight: .bold))
                                .foregroundStyle(item.isStarred ? MereRunTheme.yellow : .white)
                                .padding(3)
                                .background(Circle().fill(Color.black.opacity(0.4)))
                        }
                        .buttonStyle(.plain)
                        .padding(3)
                        .help(item.isStarred ? "Remove from favorites" : "Add to favorites")
                        .accessibilityLabel(item.isStarred ? "Remove from favorites" : "Add to favorites")
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: MereRunTheme.Radius.sm))
                .overlay {
                    RoundedRectangle(cornerRadius: MereRunTheme.Radius.sm)
                        .strokeBorder(
                            isSelected ? MereRunTheme.accent : MereRunTheme.border.opacity(hovering ? 0.9 : 0.5),
                            lineWidth: isSelected ? 2 : 1
                        )
                }
                .contentShape(RoundedRectangle(cornerRadius: MereRunTheme.Radius.sm))
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .animation(MereRunTheme.Motion.quick, value: hovering)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(item.displayKindTitle), \(item.status.rawValue), \(item.displayTitle)")
        .accessibilityAddTraits(isSelected ? [.isButton, .isSelected] : .isButton)
    }
}

/// The row meta line and status dot, shared by the list rows and the grid tiles.
enum StudioLibraryRowMeta {
    /// The task that made the row ("Generate", "Find"), or the command's own title when a
    /// specialist command other than the mode's prompt template produced it.
    static func kindTitle(for item: StudioLibraryItem) -> String {
        if let templateID = item.templateID, templateID != item.mode.defaultTemplateID {
            return item.displayKindTitle
        }
        return item.mode.destination.task.title
    }

    static func text(
        item: StudioLibraryItem,
        kindTitle: String,
        progress: StudioRunProgress?,
        formatter: DateFormatter
    ) -> String {
        switch item.status {
        case .completed:
            let origin = item.source.map { "\($0.title) · " } ?? ""
            return "\(origin)\(kindTitle) · \(formatter.string(from: item.createdAt))"
        case .running:
            if let fraction = progress?.fractionCompleted {
                return "Running · \(Int((fraction * 100).rounded()))%"
            }
            if let detail = progress?.detail { return "Running · \(detail)" }
            return "Running"
        case .queued:
            return "Queued"
        case .cancelled: return "Canceled"
        case .interrupted: return "Interrupted"
        case .failed:
            return "Failed · \(formatter.string(from: item.createdAt))"
        }
    }

    static func statusColor(for status: StudioLibraryStatus) -> Color? {
        switch status {
        case .queued: return MereRunTheme.yellow
        case .running: return MereRunTheme.accent
        case .completed: return nil
        case .failed: return MereRunTheme.red
        case .cancelled, .interrupted: return MereRunTheme.textSecondary
        }
    }
}
