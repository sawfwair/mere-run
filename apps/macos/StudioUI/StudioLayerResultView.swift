import AppKit
import AVFoundation
import StudioKit
import SwiftUI
import UniformTypeIdentifiers

enum StudioLayerExportFormat: String {
    case png, psd

    var contentType: UTType {
        switch self {
        case .png: return .png
        case .psd: return UTType(importedAs: "com.adobe.photoshop-image", conformingTo: .image)
        }
    }

    func data(for composition: StudioLayerComposition) throws -> Data {
        switch self {
        case .png: return try composition.pngData()
        case .psd: return try composition.psdData()
        }
    }
}

struct StudioLayerResultView: View {
    let item: StudioLibraryItem
    let selectedURL: URL
    let onClose: () -> Void
    let onSave: (URL) -> Void
    var onMove: (URL, StudioLayerOffset) -> Void = { _, _ in }
    let onExport: (StudioLayerComposition, StudioLayerExportFormat) -> Void

    private enum Preview: String, CaseIterable {
        case source = "Source"
        case composite = "Composite"
        case stack = "Layer stack"
    }

    @State private var mode: Preview = .stack
    @State private var hidden: Set<URL> = []
    @State private var solo: URL?
    @State private var selection: URL?
    @State private var rasters: [URL: StudioLayerRaster] = [:]
    @State private var images: [URL: NSImage] = [:]

    private var layers: [URL] {
        item.allArtifactURLs.filter { item.artifactRole(for: $0) == "layer" }
    }

    private var canvasSize: CGSize? {
        layers.lazy.compactMap { self.rasters[$0]?.bitmap }.first.map {
            CGSize(width: $0.pixelsWide, height: $0.pixelsHigh)
        }
    }

    private var positionedStack: [StudioLayerComposition.Layer] {
        layers.enumerated().reversed().compactMap { index, url in
            guard let raster = rasters[url] else { return nil }
            return .init(id: url, name: layerName(index), raster: raster,
                         offset: item.layerOffset(for: url), isVisible: !hidden.contains(url))
        }
    }

    private func exportComposition(includingHidden: Bool) -> StudioLayerComposition? {
        guard let canvasSize else { return nil }
        let required = includingHidden ? layers : layers.filter { !hidden.contains($0) }
        let positioned = positionedStack.filter { includingHidden || $0.isVisible }
        guard positioned.count == required.count else { return nil }
        return StudioLayerComposition(pixels: canvasSize, layers: positioned)
    }

    private var previewURLs: [URL] {
        switch mode {
        case .source: return [item.inputURL].compactMap { $0 }
        case .composite: return [item.outputURL].compactMap { $0 }
        case .stack: return []
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            ViewThatFits(in: .horizontal) {
                HStack { back; picker; Spacer(); folder; export }
                VStack(alignment: .leading, spacing: 8) {
                    HStack { back; Spacer(); folder; export }
                    picker
                }
            }
            .padding(12)
            Divider()
            GeometryReader { geometry in
                if geometry.size.width >= 620 {
                    HStack(spacing: 0) {
                        preview
                        Divider()
                        layerList.frame(width: 235)
                    }
                } else {
                    VStack(spacing: 0) {
                        preview
                        Divider()
                        layerList.frame(height: min(200, geometry.size.height * 0.36))
                    }
                }
            }
        }
        .background(MereRunTheme.background)
        .onExitCommand(perform: onClose)
        .task(id: selectedURL) {
            let urls = [item.inputURL, item.outputURL].compactMap { $0 }
            images = urls.reduce(into: [:]) { $0[$1] = NSImage(contentsOf: $1) }
            rasters = layers.reduce(into: [:]) { $0[$1] = StudioLayerRaster($1) }
            selection = layers.contains(selectedURL) ? selectedURL : nil
            solo = selection
        }
        .accessibilityLabel("Layer decomposition result")
    }

    private var back: some View {
        Button(action: onClose) { Label("Results", systemImage: "chevron.left") }
            .buttonStyle(.mereSecondary)
            .keyboardShortcut(.cancelAction)
    }

    private var picker: some View {
        Picker("Preview", selection: $mode) {
            ForEach(Preview.allCases, id: \.self) { value in
                Text(value.rawValue).tag(value)
            }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
        .accessibilityLabel("Preview mode")
    }

    private var folder: some View {
        Button {
            if let output = item.outputURL { NSWorkspace.shared.activateFileViewerSelecting([output]) }
        } label: {
            Label("Show files", systemImage: "folder")
        }
        .buttonStyle(.mereSecondary)
    }

    private var export: some View {
        let png = exportComposition(includingHidden: false)
        let psd = exportComposition(includingHidden: true)
        return Menu {
            Button("PNG") { if let png { onExport(png, .png) } }
                .disabled(png == nil)
            Button("Photoshop (PSD)") { if let psd { onExport(psd, .psd) } }
                .disabled(psd == nil)
        } label: {
            MerePrimaryMenuLabel("Export", systemImage: "square.and.arrow.up")
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .disabled(png == nil && psd == nil)
    }

    @ViewBuilder
    private var preview: some View {
        if mode == .stack, let canvasSize {
            let stack = positionedStack
            StudioLayerCanvas(
                pixels: canvasSize,
                layers: stack.filter { layer in solo.map { $0 == layer.id } ?? layer.isVisible },
                selection: $selection,
                onMove: onMove
            )
        } else {
            staticPreview
        }
    }

    private var staticPreview: some View {
        GeometryReader { geometry in
            let layoutImage = previewURLs.compactMap { images[$0] }.first
                ?? item.outputURL.flatMap { images[$0] }
            let size = layoutImage?.size ?? CGSize(width: 1, height: 1)
            let rect = AVMakeRect(aspectRatio: size, insideRect: CGRect(origin: .zero, size: geometry.size).insetBy(dx: 16, dy: 16))
            ZStack {
                StudioTransparencyGrid()
                ForEach(previewURLs, id: \.self) { url in
                    if let image = images[url] {
                        Image(nsImage: image)
                            .resizable()
                            .aspectRatio(contentMode: .fit)
                            .accessibilityHidden(true)
                    }
                }
            }
            .frame(width: max(0, rect.width), height: max(0, rect.height))
            .position(x: geometry.size.width / 2, y: geometry.size.height / 2)
        }
        .accessibilityLabel(mode.rawValue)
    }

    private var layerList: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text("\(layers.count) layers").font(.headline)
                Spacer()
                if solo != nil {
                    Button("Show stack") { solo = nil; mode = .stack }
                        .buttonStyle(.link)
                }
            }
            .padding(12)
            Divider()
            if let selection { positionControls(for: selection) }
            ScrollView {
                LazyVStack(spacing: 1) {
                    ForEach(Array(layers.enumerated()), id: \.element) { index, url in
                        row(url, title: layerName(index))
                    }
                }
                .padding(6)
            }
        }
        .background(MereRunTheme.surface)
    }

    private func layerName(_ index: Int) -> String { "Layer \(index + 1)" }

    private func row(_ url: URL, title: String) -> some View {
        HStack(spacing: 8) {
            Button {
                if hidden.remove(url) == nil { hidden.insert(url) }
                solo = nil
                mode = .stack
            } label: {
                Image(systemName: hidden.contains(url) ? "eye.slash" : "eye")
                    .frame(width: 20)
            }
            .buttonStyle(.borderless)
            .accessibilityLabel(hidden.contains(url) ? "Show \(title)" : "Hide \(title)")

            ZStack {
                StudioTransparencyGrid()
                if let image = rasters[url]?.image { Image(nsImage: image).resizable().scaledToFit() }
            }
            .frame(width: 34, height: 34)
            .clipShape(.rect(cornerRadius: 4))
            .studioFileDrag(rasters[url] == nil ? nil : url)
            .help("Drag \(title) as a PNG")
            .accessibilityLabel("\(title) PNG")

            Button {
                selection = url
                if solo != url { solo = nil }
                mode = .stack
            } label: {
                Text(title)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityAddTraits(selection == url ? .isSelected : [])

            Button {
                solo = solo == url ? nil : url
                selection = url
                mode = .stack
            } label: {
                Image(systemName: solo == url ? "scope" : "dot.scope")
            }
            .buttonStyle(.borderless)
            .accessibilityLabel(solo == url ? "Show all layers" : "Solo \(title)")
            Button { onSave(url) } label: { Image(systemName: "square.and.arrow.down") }
                .buttonStyle(.borderless)
                .accessibilityLabel("Save \(title) as PNG")
        }
        .padding(5)
        .background(selection == url ? MereRunTheme.accent.opacity(0.13) : .clear, in: .rect(cornerRadius: 6))
    }

    private func positionControls(for url: URL) -> some View {
        let offset = item.layerOffset(for: url)
        return HStack(spacing: 8) {
            Text("X").font(.caption).accessibilityHidden(true)
            TextField("", value: positionField(for: url, axis: \.x), format: .number.grouping(.never))
                .accessibilityLabel("Horizontal offset in pixels")
            Text("Y").font(.caption).accessibilityHidden(true)
            TextField("", value: positionField(for: url, axis: \.y), format: .number.grouping(.never))
                .accessibilityLabel("Vertical offset in pixels")
            Button { onMove(url, .zero) } label: { Image(systemName: "arrow.counterclockwise") }
                .buttonStyle(.borderless)
                .disabled(offset == .zero)
                .accessibilityLabel("Reset layer position")
        }
        .textFieldStyle(.roundedBorder)
        .padding(8)
    }

    private func positionField(for url: URL, axis: KeyPath<StudioLayerOffset, Int>) -> Binding<Int> {
        Binding {
            item.layerOffset(for: url)[keyPath: axis]
        } set: { value in
            let offset = item.layerOffset(for: url)
            let clamped = min(100_000, max(-100_000, value))
            onMove(url, .init(
                x: axis == \.x ? clamped : offset.x,
                y: axis == \.y ? clamped : offset.y
            ))
        }
    }

}

struct StudioTransparencyGrid: View {
    var body: some View {
        Canvas { context, size in
            let tile: CGFloat = 12
            context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(Color(white: 0.25)))
            for row in 0..<Int(ceil(size.height / tile)) {
                for column in stride(from: row % 2, to: Int(ceil(size.width / tile)), by: 2) {
                    let rect = CGRect(x: CGFloat(column) * tile, y: CGFloat(row) * tile, width: tile, height: tile)
                    context.fill(Path(rect), with: .color(Color(white: 0.34)))
                }
            }
        }
        .accessibilityHidden(true)
    }
}
