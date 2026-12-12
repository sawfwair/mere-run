import AVFoundation
import AVKit
import Combine
import StudioKit
import SwiftUI

struct StudioVideoAudioRange: View {
    let path: String
    @Binding var start: Double
    let length: Double
    @StateObject private var player = StudioAudioPlayer()
    @State private var peaks: [Float] = []
    private let tick = Timer.publish(every: 0.06, on: .main, in: .common).autoconnect()

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Button {
                    if player.isPlaying { player.pause() }
                    else { player.seek(to: start); player.play() }
                } label: { Image(systemName: player.isPlaying ? "pause.fill" : "play.fill") }
                .buttonStyle(.plain).disabled(!player.isReady)
                .accessibilityLabel(player.isPlaying ? "Pause soundtrack" : "Audition selected audio")
                Text(URL(fileURLWithPath: path).lastPathComponent).lineLimit(1).truncationMode(.middle)
                Spacer(minLength: 4)
                timeField("In", value: $start)
                Text(String(format: "→ %.2f s", start + length)).monospacedDigit().fixedSize()
            }
            if player.isReady {
                GeometryReader { proxy in
                    let duration = player.duration
                    let width = proxy.size.width
                    ZStack(alignment: .leading) {
                        StudioWaveformView(peaks: peaks, progress: 0)
                        RoundedRectangle(cornerRadius: 4)
                            .fill(MereRunTheme.accent.opacity(0.2))
                            .overlay(RoundedRectangle(cornerRadius: 4).stroke(MereRunTheme.accent))
                            .frame(width: max(1, width * min(1, length / duration)))
                            .offset(x: width * start / duration)
                        if player.isPlaying {
                            Rectangle().fill(MereRunTheme.accent).frame(width: 2)
                                .offset(x: width * player.currentTime / duration)
                        }
                    }
                    .clipped().contentShape(Rectangle())
                    .gesture(DragGesture(minimumDistance: 0).onChanged { value in
                        player.pause()
                        start = max(0, min(duration - length, duration * value.location.x / max(width, 1)))
                    })
                }
                .frame(height: 27)
                .help("Click or drag to set the soundtrack start")
                if start < 0 || start + length > player.duration + 0.001 {
                    Text(String(format: "Selection exceeds the %.2f s soundtrack. Shorten the shot or move its start.", player.duration))
                        .foregroundStyle(MereRunTheme.red)
                }
            }
        }
        .font(.caption)
        .task(id: path) {
            let url = URL(fileURLWithPath: path)
            player.load(url: url)
            peaks = []
            let samples = await Task.detached(priority: .userInitiated) {
                StudioWaveformLoader.peaks(url: url, barCount: 190)
            }.value
            if !Task.isCancelled { peaks = samples ?? [] }
        }
        .onReceive(tick) { _ in
            if player.isPlaying {
                player.refresh()
                if player.currentTime >= start + length { player.pause() }
            }
        }
        .onChange(of: start) { _, _ in player.pause() }
        .onDisappear { player.stop() }
    }
}

private func timeField(_ name: String, value: Binding<Double>) -> some View {
    HStack(spacing: 4) {
        Text(name)
        TextField(name, value: value, format: .number.precision(.fractionLength(0...3)).grouping(.never))
            .frame(width: 57).monospacedDigit().controlSize(.small)
            .accessibilityLabel("\(name) in seconds")
    }
}

/// Uses the task's existing console form, including edits from the inspector and Command view.
struct StudioRetakeEditor: View {
    @Binding var form: StudioConsoleDraft
    @Binding var mediaIssue: String?
    @State private var duration = 0.0
    @State private var hasAudio: Bool?
    @State private var frames: [CGImage] = []
    @State private var previewing = false
    private var path: String { form.text("--source") }
    private var start: Double { form["--start-time"].numericValue ?? 0 }
    private var end: Double { form["--end-time"].numericValue ?? 0 }

    private var selectionIssue: String? {
        if duration > 0 && end > duration {
            return "The selection extends beyond the clip. Adjust Out or choose Whole clip."
        }
        if hasAudio == false && form.retakeTracks == .video {
            return "This clip has no audio to preserve. Choose Both."
        }
        return nil
    }

    private func binding(_ flag: String) -> Binding<Double> {
        Binding(get: { form[flag].numericValue ?? 0 }, set: { form[flag] = .number($0) })
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ViewThatFits(in: .horizontal) {
                HStack { times; Spacer(); tracks }
                VStack(alignment: .leading, spacing: 6) { times; tracks }
            }
            if duration > 0 {
                range
                HStack {
                    Button { previewing = true } label: { Label("Preview selection", systemImage: "play.fill") }
                        .disabled(form.retakeIssue != nil || end > duration)
                        .popover(isPresented: $previewing) {
                            StudioClipSelection(url: URL(fileURLWithPath: path), start: start, end: end)
                        }
                    Spacer()
                    Text(String(format: "%.2f s selected  /  %.2f s", max(0, end - start), duration))
                        .monospacedDigit().foregroundStyle(MereRunTheme.textSecondary)
                    Button("Whole clip") {
                        form["--start-time"] = .number(0)
                        form["--end-time"] = .number(duration)
                    }
                }
            }
            if let issue = form.retakeIssue ?? selectionIssue {
                Text(issue).foregroundStyle(MereRunTheme.red)
            }
        }
        .font(.caption).controlSize(.small)
        .onChange(of: selectionIssue, initial: true) { _, value in mediaIssue = value }
        .task(id: path) { await inspect(path) }
    }

    private var times: some View {
        HStack(spacing: 10) {
            timeField("In", value: binding("--start-time"))
            timeField("Out", value: binding("--end-time"))
            Text("s").foregroundStyle(MereRunTheme.textMuted)
        }.fixedSize()
    }

    private var tracks: some View {
        Picker("Regenerate", selection: $form.retakeTracks) {
            ForEach(StudioRetakeTracks.allCases, id: \.self) { track in
                Text(track.rawValue).tag(track).disabled(track == .video && hasAudio == false)
            }
        }
        .pickerStyle(.segmented).fixedSize()
        .help("Replace the selected tracks and keep the others unchanged")
    }

    private var range: some View {
        GeometryReader { proxy in
            let width = max(1, proxy.size.width - 14)
            let left = width * min(1, max(0, start / duration))
            let right = width * min(1, max(0, end / duration))
            ZStack(alignment: .leading) {
                HStack(spacing: 1) {
                    ForEach(frames.indices, id: \.self) { index in
                        Image(decorative: frames[index], scale: 1).resizable().scaledToFill()
                            .frame(width: max(1, (width + 1) / CGFloat(frames.count) - 1), height: 44).clipped()
                    }
                }
                .frame(width: width, height: 44)
                .background(MereRunTheme.surfaceRaised)
                .clipShape(RoundedRectangle(cornerRadius: 5))
                .overlay(alignment: .leading) {
                    Rectangle().fill(.black.opacity(0.56)).frame(width: left)
                }
                .overlay(alignment: .trailing) {
                    Rectangle().fill(.black.opacity(0.56)).frame(width: width - right)
                }
                .offset(x: 7)
                RoundedRectangle(cornerRadius: 4).strokeBorder(MereRunTheme.accent, lineWidth: 2)
                    .frame(width: max(1, right - left), height: 44).offset(x: left + 7)
                handle(true, width: width).offset(x: left)
                handle(false, width: width).offset(x: right)
            }
            .coordinateSpace(name: "retakeRange")
        }
        .frame(height: 44)
    }

    private func handle(_ leading: Bool, width: CGFloat) -> some View {
        RoundedRectangle(cornerRadius: 4)
            .fill(MereRunTheme.accent)
            .frame(width: 14, height: 44)
            .overlay(Capsule().fill(MereRunTheme.surface).frame(width: 2, height: 15))
            .gesture(DragGesture(minimumDistance: 0, coordinateSpace: .named("retakeRange")).onChanged { event in
                let position = max(0, min(duration, duration * (event.location.x - 7) / width))
                if leading { form["--start-time"] = .number(max(0, min(end - 0.01, position))) }
                else { form["--end-time"] = .number(min(duration, max(start + 0.01, position))) }
            })
            .help(leading ? "Drag to set In" : "Drag to set Out")
    }

    private func inspect(_ path: String) async {
        frames = []
        duration = 0
        hasAudio = nil
        guard !path.isBlank else { return }
        let asset = AVURLAsset(url: URL(fileURLWithPath: path))
        guard let seconds = try? await asset.load(.duration).seconds,
              seconds.isFinite, seconds > 0, !Task.isCancelled else { return }
        duration = seconds
        let audio = try? await asset.loadTracks(withMediaType: .audio)
        guard !Task.isCancelled else { return }
        hasAudio = audio.map { !$0.isEmpty }
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: 192, height: 100)
        var strip: [CGImage] = []
        for index in 0..<12 {
            let time = CMTime(seconds: seconds * (Double(index) + 0.5) / 12, preferredTimescale: 600)
            let frame = try? await generator.image(at: time)
            guard !Task.isCancelled else { return }
            if let frame { strip.append(frame.image) }
        }
        frames = strip
    }
}

private struct StudioClipSelection: View {
    let url: URL
    let start: Double
    let end: Double
    @State private var player = AVPlayer()

    var body: some View {
        VideoPlayer(player: player)
            .frame(width: 460, height: 274)
            .onAppear {
                let item = AVPlayerItem(url: url)
                item.forwardPlaybackEndTime = CMTime(seconds: end, preferredTimescale: 600)
                player.replaceCurrentItem(with: item)
                player.seek(to: CMTime(seconds: start, preferredTimescale: 600), toleranceBefore: .zero, toleranceAfter: .zero)
                player.play()
            }
            .onDisappear { player.pause() }
    }
}
