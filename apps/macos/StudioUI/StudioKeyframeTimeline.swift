import StudioKit
import SwiftUI

/// Images have stable identities so reordering them in time keeps the same edit target.
struct StudioKeyframeTimeline: View {
    @Binding var draft: StudioDraft
    @State private var selected: UUID?
    @State private var targeted = false
    @State private var dragOrigin: Int?
    private var last: Int { draft.videoLastFrame }
    private var guides: [StudioVideoGuide] { draft.direction.sortedGuides }
    private var current: StudioVideoGuide? { guides.first { $0.id == selected } ?? guides.first }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                StudioAttachmentSlotView(slot: StudioDraft.videoGuideSlot, draft: $draft) {
                    StudioAttachmentPicker.pick(for: StudioDraft.videoGuideSlot, into: &draft)
                }
                if guides.isEmpty {
                    Text("Drop a sequence of images here")
                        .font(.callout).foregroundStyle(MereRunTheme.textSecondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                } else {
                    timeline
                }
                VStack(alignment: .trailing, spacing: 6) {
                    Button("Add images…") { StudioAttachmentPicker.pick(for: StudioDraft.videoGuideSlot, into: &draft) }
                    if !guides.isEmpty {
                        Button("Space evenly") { draft.direction.distribute(lastFrame: last) }
                            .disabled(guides.count < 2)
                    }
                }
                .controlSize(.small)
            }
            if let current {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 12) {
                        frameEditor(current)
                        strength(current).frame(minWidth: 140, maxWidth: 300)
                        Spacer(minLength: 0)
                        remove(current)
                    }
                    VStack(spacing: 6) {
                        HStack { frameEditor(current); Spacer(); remove(current) }
                        strength(current)
                    }
                }
            }
        }
        .padding(9)
        .background(targeted ? MereRunTheme.accentSoft : MereRunTheme.surfaceRaised.opacity(0.64),
                    in: RoundedRectangle(cornerRadius: 10))
        .dropDestination(for: URL.self) { urls, _ in
            let paths = urls.filter(StudioDraft.videoGuideSlot.accepts).map(\.path)
            guard !paths.isEmpty else { return false }
            draft.direction.append(paths, lastFrame: last)
            selected = draft.direction.guides.last?.id
            return true
        } isTargeted: { targeted = $0 }
    }

    private var timeline: some View {
        GeometryReader { proxy in
            let width = max(1, proxy.size.width - 36)
            ZStack(alignment: .topLeading) {
                Rectangle().fill(MereRunTheme.border).frame(width: width, height: 2).offset(x: 18, y: 20)
                ForEach(0...8, id: \.self) { index in
                    Rectangle().fill(MereRunTheme.textMuted.opacity(0.45)).frame(width: 1, height: 8)
                        .offset(x: 18 + width * CGFloat(index) / 8, y: 17)
                }
                ForEach(guides) { guide in
                    marker(guide, width: width)
                        .offset(x: width * CGFloat(min(last, max(guide.frame, 0))) / CGFloat(last))
                        .zIndex(current?.id == guide.id ? 1 : 0)
                }
            }
        }
        .frame(height: 57)
    }

    private func marker(_ guide: StudioVideoGuide, width: CGFloat) -> some View {
        let active = guide.id == current?.id
        return VStack(spacing: 2) {
            StudioFileThumbnail(url: URL(fileURLWithPath: guide.path), side: 36, fallbackSystemImage: "photo")
                .frame(width: 36, height: 36).clipShape(RoundedRectangle(cornerRadius: 6))
                .overlay(RoundedRectangle(cornerRadius: 6).strokeBorder(active ? MereRunTheme.accent : MereRunTheme.border, lineWidth: active ? 2 : 1))
            Text("\(guide.frame)").font(.system(size: 10, weight: .medium).monospacedDigit())
                .foregroundStyle(active ? MereRunTheme.accent : MereRunTheme.textSecondary)
        }
        .frame(width: 36).contentShape(Rectangle())
        .onTapGesture { selected = guide.id }
        .gesture(DragGesture(minimumDistance: 2).onChanged { event in
            selected = guide.id
            if dragOrigin == nil { dragOrigin = guide.frame }
            let delta = Int((event.translation.width / width * CGFloat(last)).rounded())
            update(guide.id, \.frame, min(last, max(0, (dragOrigin ?? guide.frame) + delta)))
        }.onEnded { _ in dragOrigin = nil })
        .help("\(URL(fileURLWithPath: guide.path).lastPathComponent) · Drag to change frame")
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Keyframe \(guide.frame), \(URL(fileURLWithPath: guide.path).lastPathComponent)")
        .accessibilityAddTraits(.isButton)
        .accessibilityAction { selected = guide.id }
    }

    private func frameEditor(_ guide: StudioVideoGuide) -> some View {
        let frame = Binding(get: { guide.frame }, set: { update(guide.id, \.frame, min(last, max(0, $0))) })
        return HStack(spacing: 6) {
            Menu {
                ForEach(guides) { entry in
                    Button("\(entry.frame) · \(URL(fileURLWithPath: entry.path).lastPathComponent)") { selected = entry.id }
                }
            } label: { Text("Frame") }
            .fixedSize().menuStyle(.borderlessButton).accessibilityLabel("Select keyframe")
            TextField("Frame", value: frame, format: .number.grouping(.never))
                .frame(width: 48).monospacedDigit().accessibilityLabel("Frame index")
            Stepper("Frame", value: frame, in: 0...last).labelsHidden()
            Text(String(format: "%.2f s", Double(guide.frame) / Double(max(1, draft.fps))))
                .foregroundStyle(MereRunTheme.textMuted).monospacedDigit().fixedSize()
        }
        .font(.caption).controlSize(.small)
    }

    private func strength(_ guide: StudioVideoGuide) -> some View {
        HStack(spacing: 6) {
            Text("Strength").font(.caption)
            StudioStrengthSlider(value: Binding(
                get: { guide.strength }, set: { update(guide.id, \.strength, $0) }
            ), label: "Keyframe", range: 0...1)
        }
    }

    private func remove(_ guide: StudioVideoGuide) -> some View {
        Button {
            draft.direction.guides.removeAll { $0.id == guide.id }
            selected = nil
        } label: { Image(systemName: "trash") }
        .buttonStyle(.plain).help("Remove selected image").accessibilityLabel("Remove selected image")
    }

    private func update<T>(_ id: UUID, _ key: WritableKeyPath<StudioVideoGuide, T>, _ value: T) {
        guard let index = draft.direction.guides.firstIndex(where: { $0.id == id }) else { return }
        draft.direction.guides[index][keyPath: key] = value
    }
}
