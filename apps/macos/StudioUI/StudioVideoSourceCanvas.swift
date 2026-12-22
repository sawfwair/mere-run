import AVFoundation
import StudioKit
import SwiftUI

/// Preview the active inputs at editing size, independently of the result history.
struct StudioVideoSourceCanvas: View {
    @Binding var draft: StudioDraft

    private var slots: [StudioAttachmentSlot] { draft.videoInputs(from: StudioMode.video.attachmentSlots) }

    var body: some View {
        Group {
            switch draft.videoWorkflow {
            case .text: EmptyView()
            case .reference:
                if draft.videoReferencePath.isBlank { choose(StudioDraft.videoReferenceSlot) }
                else { StudioSourceMovie(url: URL(fileURLWithPath: draft.videoReferencePath)) }
            case .keyframes:
                if draft.direction.guides.isEmpty { choose(StudioDraft.videoGuideSlot) }
                else { storyboard }
            case .audio where draft.audioPath.isBlank:
                if let audio = slots.first(where: { $0.id == "audio" }) { choose(audio) }
            case .audio where draft.inputPath.isBlank:
                StudioAudioPlayerView(url: URL(fileURLWithPath: draft.audioPath))
                    .frame(maxWidth: 540)
            case .audio, .image, .endpoints:
                HStack(spacing: 18) {
                    ForEach(slots.filter { $0.id != "audio" }) { slot in
                        let last = slot.id == "endFrame"
                        if slot.isFilled(in: draft) {
                            frame(path: last ? draft.endImagePath : draft.inputPath, index: last ? draft.videoLastFrame : 0)
                        } else if draft.videoWorkflow != .audio {
                            choose(slot)
                        }
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(26)
    }

    private var storyboard: some View {
        GeometryReader { proxy in
            let guides = draft.direction.sortedGuides
            let width = (proxy.size.width + 16) / CGFloat(max(1, guides.count)) - 16
            ScrollView(.horizontal) {
                HStack(spacing: 16) {
                    ForEach(guides) { guide in
                        frame(path: guide.path, index: guide.frame)
                            .frame(width: max(180, width), height: max(1, proxy.size.height - 12))
                    }
                }
            }
        }
    }

    private func frame(path: String, index: Int) -> some View {
        VStack(spacing: 10) {
            StudioAsyncImagePreview(url: URL(fileURLWithPath: path), maxPixelSize: 1200, contentMode: .fit, fallbackSystemImage: "photo")
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .clipShape(RoundedRectangle(cornerRadius: 9))
                .transaction { $0.disablesAnimations = true }
            HStack {
                Text("Frame \(index)").foregroundStyle(MereRunTheme.textPrimary)
                Text(String(format: "%.2f s", Double(index) / Double(max(1, draft.fps))))
                    .foregroundStyle(MereRunTheme.textSecondary)
            }
            .font(.callout.monospacedDigit())
        }
        .help(path)
    }

    private func choose(_ slot: StudioAttachmentSlot) -> some View {
        Button {
            StudioAttachmentPicker.pick(for: slot, into: &draft)
        } label: {
            VStack(spacing: 12) {
                Image(systemName: draft.videoWorkflow.symbol).font(.largeTitle).foregroundStyle(MereRunTheme.accent)
                Text(slot.label).font(.headline)
                Text("Drop here or click to choose").font(.callout).foregroundStyle(MereRunTheme.textSecondary)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(MereRunTheme.surface.opacity(0.55), in: RoundedRectangle(cornerRadius: 14))
            .overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(MereRunTheme.textMuted, style: StrokeStyle(dash: [6, 5])))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .dropDestination(for: URL.self) { urls, _ in
            let accepted = urls.filter(slot.accepts)
            guard !accepted.isEmpty else { return false }
            slot.attach(accepted, to: &draft)
            return true
        }
        .frame(maxWidth: 580, maxHeight: 340)
    }
}

/// Decode a still first so a paused player never obscures the source when choosing a clip.
struct StudioSourceMovie: View {
    let url: URL
    @State private var poster: CGImage?
    @State private var playing = false

    var body: some View {
        Group {
            if playing {
                StudioVideoPlayerView(url: url, autoplay: poster != nil)
            } else if let poster {
                Button { playing = true } label: {
                    Image(decorative: poster, scale: 1).resizable().scaledToFit()
                        .overlay {
                            Image(systemName: "play.fill").font(.title)
                                .foregroundStyle(.white).padding(20).background(.black.opacity(0.65), in: Circle())
                        }
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Play source video")
            } else {
                ProgressView()
            }
        }
        .task(id: url) {
            playing = false
            poster = nil
            let generator = AVAssetImageGenerator(asset: AVURLAsset(url: url))
            generator.appliesPreferredTrackTransform = true
            generator.maximumSize = CGSize(width: 1400, height: 900)
            let image = try? await generator.image(at: .zero)
            guard !Task.isCancelled else { return }
            poster = image?.image
            if poster == nil { playing = true }
        }
    }
}
