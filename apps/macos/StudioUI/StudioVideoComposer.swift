import AppKit
import MereRunContract
import StudioKit
import SwiftUI
import UniformTypeIdentifiers

struct StudioVideoComposer: View {
    @Binding var draft: StudioDraft
    let scope: StudioOptionScope
    let onRetake: (() -> Void)?
    let inputs: Binding<Bool>?
    private var workflow: StudioVideoWorkflow { draft.videoWorkflow }
    private var full: Bool { scope.uses(CommandFlags.VideoGenerate.ltxPipeline, "keyframe-interpolation") }
    private var slots: [StudioAttachmentSlot] { draft.videoInputs(from: StudioMode.video.attachmentSlots) }

    var body: some View {
        VStack(alignment: .leading, spacing: 11) {
            workflowBar
            HStack(spacing: 10) {
                recipeMenu
                formatMenu
                Spacer(minLength: 0)
                if let inputs, workflow != .text {
                    Button { inputs.wrappedValue.toggle() } label: {
                        Label(inputs.wrappedValue ? "Results" : "Inputs", systemImage: inputs.wrappedValue ? "square.stack" : "eye")
                    }
                    .buttonStyle(.plain).foregroundStyle(MereRunTheme.accent).fixedSize()
                }
                if workflow == .audio {
                    Label("Source audio", systemImage: "waveform")
                        .foregroundStyle(MereRunTheme.accent)
                } else {
                    Toggle("Sound", isOn: Binding(
                        get: { draft.videoOutputMode == .audioVideo },
                        set: { draft.videoOutputMode = $0 ? .audioVideo : .videoOnly }
                    ))
                    .toggleStyle(.switch).controlSize(.mini)
                    .help("Generate synchronized audio with the video")
                }
            }
            .font(.system(size: 11, weight: .medium))
            switch workflow {
            case .text: EmptyView()
            case .keyframes: StudioKeyframeTimeline(draft: $draft)
            case .reference: reference
            case .audio: audio
            case .image, .endpoints: anchors
            }
            if let issue = draft.videoWorkflowIssue(scope: scope) {
                HStack {
                    Label(issue, systemImage: "info.circle").font(.caption).foregroundStyle(MereRunTheme.textSecondary)
                    if draft.direction.modelIssue(scope: scope) != nil {
                        Button("Use Full") { useFull() }.controlSize(.small)
                    }
                }
            }
        }
        .foregroundStyle(MereRunTheme.textPrimary)
    }

    private var formatMenu: some View {
        Menu {
            Section("Canvas") {
                ForEach(StudioAspectPreset.presets(for: .video)) { preset in
                    let title = "\(preset.label)   ·   \(preset.width) × \(preset.height)"
                    Button(title) { preset.apply(to: &draft) }
                }
                Button("1920 × 1088") { draft.width = 1920; draft.height = 1088 }
                Button("Swap width and height") { (draft.width, draft.height) = (draft.height, draft.width) }
            }
            Picker("Frame rate", selection: $draft.fps) {
                ForEach(Array(Set([24, 25, 30, 48, 50, 60, draft.fps])).sorted(), id: \.self) { rate in
                    Text("\(rate) fps").tag(rate)
                }
            }
        } label: {
            Text(verbatim: "\(draft.width) × \(draft.height)  ·  \(draft.videoLastFrame + 1)f  ·  \(draft.fps) fps")
                .monospacedDigit().lineLimit(1).minimumScaleFactor(0.8)
        }
        .menuStyle(.borderlessButton).fixedSize()
        .help("Canvas size and frame rate")
    }

    private var workflowBar: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 3) {
                ForEach(StudioVideoWorkflow.allCases, id: \.self) { item in
                    Button { select(item) } label: {
                        Label(item.title, systemImage: item.symbol)
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(item == workflow ? MereRunTheme.accent : MereRunTheme.textSecondary)
                            .padding(.horizontal, 8).padding(.vertical, 6)
                            .background(item == workflow ? MereRunTheme.accentSoft : .clear, in: RoundedRectangle(cornerRadius: 7))
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .fixedSize()
                    .accessibilityAddTraits(item == workflow ? .isSelected : [])
                    .help(item.promptHint)
                }
                Spacer(minLength: 8)
                retakeButton
            }
            HStack {
                Menu {
                    ForEach(StudioVideoWorkflow.allCases, id: \.self) { item in
                        Button { select(item) } label: { Label(item.title, systemImage: item.symbol) }
                    }
                } label: {
                    Label(workflow.title, systemImage: workflow.symbol)
                }
                .fixedSize().accessibilityLabel("Video workflow, \(workflow.title)")
                Spacer()
                retakeButton
            }
        }
    }

    @ViewBuilder private var retakeButton: some View {
        if let onRetake {
            Button(action: onRetake) { Label("Retake", systemImage: "timeline.selection") }
                .buttonStyle(.plain).font(.callout.weight(.medium)).fixedSize()
                .help("Edit part of an existing clip in Video › Edit")
        }
    }

    private func select(_ item: StudioVideoWorkflow) {
        draft.selectVideo(item, fullAvailable: full)
    }

    private func useFull() {
        if !full { draft.model = StudioDraft.fullVideoModel }
        draft.videoQuality = .final
    }

    private var recipeTitle: String {
        if !full { return "Distilled" }
        if workflow.supportsRecipes && draft.direction.recipe != .standard { return draft.direction.recipe.rawValue }
        return "Full"
    }

    private var recipeMenu: some View {
        Menu {
            if !workflow.needsFull {
                Button("Distilled · quick draft") {
                    draft.model = StudioDraft.distilledVideoModel
                    draft.videoQuality = .draft
                    draft.direction.recipe = .standard
                }
            }
            Button("Full · guided") {
                useFull()
                draft.direction.recipe = .standard
            }
            if workflow.supportsRecipes {
                Divider()
                Button("HQ · guided refinement") {
                    useFull()
                    draft.direction.recipe = .hq
                }
                Button("DFR · spatial detailer required") {
                    useFull()
                    draft.direction.recipe = .dfr
                }
            }
        } label: {
            Label(recipeTitle, systemImage: "wand.and.stars")
        }
        .controlSize(.small).fixedSize()
        .accessibilityLabel("Video recipe, \(recipeTitle)")
    }

    private func tile(_ slot: StudioAttachmentSlot) -> some View {
        StudioAttachmentSlotView(slot: slot, draft: $draft, onPick: {
            StudioAttachmentPicker.pick(for: slot, into: &draft)
        })
    }

    private var anchors: some View {
        HStack(spacing: 12) {
            ForEach(slots.filter { $0.id != "audio" }) { slot in
                let isEnd = slot.id == "endFrame"
                if isEnd {
                    Button {
                        (draft.inputPath, draft.endImagePath) = (draft.endImagePath, draft.inputPath)
                        (draft.strength, draft.endImageStrength) = (draft.endImageStrength, draft.strength)
                    } label: { Image(systemName: "arrow.left.arrow.right") }
                    .buttonStyle(.plain).disabled(draft.inputPath.isBlank || draft.endImagePath.isBlank)
                    .help("Swap images and strengths").accessibilityLabel("Swap images and strengths")
                }
                HStack(spacing: 9) {
                    tile(slot)
                    VStack(alignment: .leading, spacing: 3) {
                        Text(isEnd ? "Last frame" : "First frame").font(.caption.weight(.semibold))
                        if slot.isFilled(in: draft) {
                            StudioStrengthSlider(value: isEnd ? $draft.endImageStrength : $draft.strength,
                                                 label: slot.label, range: 0...1)
                        } else {
                            Text(workflow == .audio ? "Optional" : "Drop or choose").font(.caption)
                                .foregroundStyle(MereRunTheme.textMuted).lineLimit(1)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
    }

    private var audio: some View {
        VStack(alignment: .leading, spacing: 9) {
            if let sound = slots.first(where: { $0.id == "audio" }) {
                HStack(spacing: 10) {
                    tile(sound)
                    if !draft.audioPath.isBlank {
                        StudioVideoAudioRange(path: draft.audioPath, start: $draft.audioStartTime, length: draft.videoSeconds)
                    } else {
                        Text("Soundtrack").font(.callout.weight(.medium))
                    }
                }
            }
            anchors
        }
    }

    private var reference: some View {
        HStack(spacing: 12) {
            tile(StudioDraft.videoReferenceSlot)
            VStack(alignment: .leading, spacing: 4) {
                Text(draft.videoReferencePath.isBlank ? "Source video" : URL(fileURLWithPath: draft.videoReferencePath).lastPathComponent)
                    .lineLimit(1).truncationMode(.middle).font(.caption.weight(.medium))
                StudioStrengthSlider(value: $draft.direction.referenceStrength, label: "Reference", range: 0...1)
            }
            Divider().frame(height: 45)
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Button { chooseAdapter() } label: {
                        Label(draft.direction.adapter.isBlank ? "Choose IC-LoRA…" : URL(fileURLWithPath: draft.direction.adapter).lastPathComponent,
                              systemImage: "puzzlepiece.extension")
                            .lineLimit(1).truncationMode(.middle)
                    }
                    .buttonStyle(.plain).foregroundStyle(MereRunTheme.accent).font(.caption.weight(.medium))
                    .help(draft.direction.adapter.isBlank ? "Choose a compatible .safetensors file" : draft.direction.adapter)
                    if !draft.direction.adapter.isBlank {
                        Button { draft.direction.adapter = "" } label: { Image(systemName: "xmark.circle.fill") }
                            .buttonStyle(.plain).accessibilityLabel("Remove adapter")
                    }
                }
                StudioStrengthSlider(value: $draft.direction.adapterStrength, label: "IC-LoRA", range: 0.05...2)
            }
            .dropDestination(for: URL.self) { urls, _ in
                guard let url = urls.first, url.isFileURL, url.pathExtension.lowercased() == "safetensors" else { return false }
                draft.direction.adapter = url.path
                return true
            }
        }
    }

    private func chooseAdapter() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "safetensors") ?? .data]
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url { draft.direction.adapter = url.path }
    }
}

struct StudioStrengthSlider: View {
    @Binding var value: Double
    let label: String
    let range: ClosedRange<Double>

    var body: some View {
        HStack(spacing: 6) {
            Slider(value: $value, in: range, step: 0.01)
                .controlSize(.small).accessibilityLabel("\(label) strength")
            Text(value, format: .percent.precision(.fractionLength(0)))
                .font(.caption.monospacedDigit()).foregroundStyle(MereRunTheme.textSecondary)
                .frame(width: 34, alignment: .trailing)
        }
        .help("\(label) strength")
    }
}
