import AppKit
import Combine
import StudioKit
import SwiftUI
import UniformTypeIdentifiers

/// Chat ▸ Voice Router. First-class macOS Studio workspace for local-first routed voice
/// conversations (`Parakeet ASR` → `Gemma 4 26B-A4B NVFP4` + on-device `SoundAnalysis`/prosody,
/// escalating to `SOV Mixed` only when needed via `mere.run speech route`).
struct StudioVoiceRouterView: View {
    @ObservedObject var models: StudioModelStore
    @ObservedObject var localServer: StudioLocalServer
    @EnvironmentObject private var controller: MereRunController
    @StateObject private var recorder = StudioAudioRecorder()
    @StateObject private var session: StudioVoiceRouterSession
    @State private var showsSetup = false
    @State private var serverError: String?
    @State private var recorderTimer = Timer.publish(every: 0.1, on: .main, in: .common).autoconnect()

    init(models: StudioModelStore, localServer: StudioLocalServer, controller: MereRunController) {
        self.models = models
        self.localServer = localServer
        _session = StateObject(wrappedValue: StudioVoiceRouterSession(controller: controller))
    }

    var body: some View {
        VStack(spacing: 0) {
            statusHeader
            Divider()
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        if let banner = session.errorMessage ?? serverError ?? recorder.errorMessage {
                            MereBanner(severity: .error, text: banner, onDismiss: {
                                session.clearError()
                                serverError = nil
                            })
                        }
                        if session.document.turns.isEmpty {
                            emptyStatePanel
                        } else {
                            ForEach(session.document.turns) { turn in
                                turnCard(turn)
                                    .id(turn.id)
                            }
                        }
                        if session.isRouting {
                            routingProgressCard
                                .id("routing-indicator")
                        }
                        setupPanel
                    }
                    .frame(maxWidth: 780)
                    .padding(24)
                    .frame(maxWidth: .infinity)
                }
                .onChange(of: session.document.turns.count) { _, _ in
                    if let last = session.document.turns.last {
                        withAnimation { proxy.scrollTo(last.id, anchor: .bottom) }
                    }
                }
                .onChange(of: session.isRouting) { _, routing in
                    if routing {
                        withAnimation { proxy.scrollTo("routing-indicator", anchor: .bottom) }
                    }
                }
            }
            Divider()
            transportBar
        }
        .background(MereRunTheme.background)
        .foregroundStyle(MereRunTheme.textPrimary)
        .onReceive(recorderTimer) { _ in
            if recorder.isRecording { recorder.refresh() }
        }
        .onDisappear {
            recorder.cancelPendingStart()
            session.stopSpeaking()
        }
    }

    // MARK: - Header

    private var statusHeader: some View {
        HStack(spacing: 12) {
            serverBadge
            acousticBadge
            Spacer()
            if !session.savedSessions.isEmpty {
                Menu {
                    ForEach(session.savedSessions) { item in
                        Button {
                            session.selectSession(item)
                        } label: {
                            HStack {
                                Text(item.title)
                                if item.id == session.document.id {
                                    Image(systemName: "checkmark")
                                }
                            }
                        }
                    }
                    if session.savedSessions.contains(where: { $0.id == session.document.id }) {
                        Divider()
                        Button("Delete current session", role: .destructive) {
                            session.deleteSession(session.document)
                        }
                    }
                } label: {
                    Label(session.document.title, systemImage: "clock.arrow.circlepath")
                        .lineLimit(1)
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
            }
            Button("New", systemImage: "plus") {
                session.newSession()
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(session.isRouting || recorder.isRecording)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 10)
    }

    private var serverBadge: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(localServer.phase.isServing ? Color.green : (localServer.phase == .starting ? Color.orange : Color.secondary))
                .frame(width: 8, height: 8)
            Text(localServer.phase.isServing ? "Local Server Ready" : localServer.phase.title)
                .font(MereRunTheme.captionFont)
                .foregroundStyle(MereRunTheme.textSecondary)
            if !localServer.phase.isServing && localServer.phase != .starting {
                Button("Start Server") {
                    serverError = session.startLocalServerIfNeeded()
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(MereRunTheme.surface, in: Capsule())
    }

    private var acousticBadge: some View {
        HStack(spacing: 6) {
            Image(systemName: session.settings.attachAudio ? "waveform.badge.magnifyingglass" : "text.bubble")
                .font(.caption)
                .foregroundStyle(session.settings.attachAudio ? MereRunTheme.accent : MereRunTheme.textMuted)
            Text(session.settings.attachAudio ? "SoundAnalysis + Prosody (0 MB)" : "Transcript Only")
                .font(MereRunTheme.captionFont)
                .foregroundStyle(MereRunTheme.textSecondary)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(MereRunTheme.surface, in: Capsule())
    }

    // MARK: - Empty State & Turn Cards

    private var emptyStatePanel: some View {
        VStack(spacing: 14) {
            Image(systemName: "arrow.triangle.branch")
                .font(.system(size: 32, weight: .medium))
                .foregroundStyle(MereRunTheme.accent)
                .frame(width: 74, height: 74)
                .background(MereRunTheme.accentSoft, in: Circle())
                .accessibilityHidden(true)
            VStack(spacing: 6) {
                Text("Compact-First Voice Router")
                    .font(MereRunTheme.displayFont)
                    .accessibilityAddTraits(.isHeader)
                Text("Parakeet ASR → Gemma 4 26B-A4B + on-device SoundAnalysis, escalating to SOV Mixed only when needed.")
                    .font(.callout)
                    .foregroundStyle(MereRunTheme.textSecondary)
                    .multilineTextAlignment(.center)
            }
            HStack(spacing: 10) {
                Button("Record turn", systemImage: "mic.fill") {
                    Task { await startRecording() }
                }
                .buttonStyle(.merePrimary)
                .disabled(session.isRouting || recorder.isRecording || recorder.isStarting)
                Button("Attach audio…", systemImage: "waveform.badge.plus") {
                    attachAndSubmitAudio()
                }
                .buttonStyle(.bordered)
                .disabled(session.isRouting || recorder.isRecording)
            }
        }
        .padding(.horizontal, 24)
        .padding(.vertical, 30)
        .frame(maxWidth: .infinity)
        .merePanel()
    }

    private func turnCard(_ turn: StudioVoiceTurn) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            // User utterance
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Label("You", systemImage: "person.wave.2.fill")
                        .font(MereRunTheme.captionFont.weight(.semibold))
                        .foregroundStyle(MereRunTheme.textSecondary)
                    Text(URL(fileURLWithPath: turn.audioPath).lastPathComponent)
                        .font(MereRunTheme.captionFont)
                        .foregroundStyle(MereRunTheme.textMuted)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer()
                    if let note = turn.acousticNote, !note.isEmpty {
                        Label(formatAcousticBadge(note), systemImage: "ear.badge.waveform")
                            .font(MereRunTheme.captionFont)
                            .foregroundStyle(MereRunTheme.accent)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(MereRunTheme.accentSoft, in: Capsule())
                    }
                }
                Text(turn.transcript)
                    .font(.body)
                    .textSelection(.enabled)
            }

            Divider()

            // Routed assistant reply
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    routePill(turn.route)
                    Text(String(format: "%.2fs total · %.0fms ASR", turn.totalSeconds, turn.transcriptionSeconds * 1000))
                        .font(MereRunTheme.captionFont)
                        .foregroundStyle(MereRunTheme.textMuted)
                    if !turn.reason.isEmpty {
                        Text(turn.reason.replacingOccurrences(of: "_", with: " "))
                            .font(MereRunTheme.captionFont)
                            .foregroundStyle(MereRunTheme.textMuted)
                    }
                    Spacer()
                    Button {
                        if session.isSpeaking {
                            session.stopSpeaking()
                        } else {
                            session.speak(turn.reply)
                        }
                    } label: {
                        Image(systemName: session.isSpeaking ? "stop.circle.fill" : "speaker.wave.2")
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(MereRunTheme.textSecondary)
                    .help(session.isSpeaking ? "Stop speaking" : "Read reply aloud")
                }
                Text(turn.reply)
                    .font(.body)
                    .textSelection(.enabled)
            }
        }
        .padding(16)
        .merePanel()
    }

    private func routePill(_ route: StudioVoiceRouteKind) -> some View {
        let tint: Color = route == .compact ? .green : .orange
        return HStack(spacing: 5) {
            Circle().fill(tint).frame(width: 7, height: 7)
            Text(route.badgeTitle)
                .font(MereRunTheme.captionFont.weight(.medium))
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(tint.opacity(0.14), in: Capsule())
    }

    private var routingProgressCard: some View {
        HStack(spacing: 10) {
            ProgressView()
                .controlSize(.small)
            Text("Transcribing with Parakeet and routing turn…")
                .font(.callout)
                .foregroundStyle(MereRunTheme.textSecondary)
            Spacer()
        }
        .padding(14)
        .merePanel()
    }

    // MARK: - Transport Bar

    private var transportBar: some View {
        HStack(spacing: 12) {
            if recorder.isRecording {
                Button {
                    stopAndSendRecording()
                } label: {
                    Label(String(format: "Stop & Send (%.1fs)", recorder.duration), systemImage: "stop.circle.fill")
                }
                .buttonStyle(.merePrimary)
                Button("Discard", role: .destructive) {
                    recorder.discard()
                }
                .buttonStyle(.bordered)
            } else {
                Button {
                    Task { await startRecording() }
                } label: {
                    Label(recorder.isStarting ? "Opening Mic…" : "Record Turn", systemImage: "mic.fill")
                }
                .buttonStyle(.merePrimary)
                .disabled(session.isRouting || recorder.isStarting)

                Button("Attach Audio…", systemImage: "paperclip") {
                    attachAndSubmitAudio()
                }
                .buttonStyle(.bordered)
                .disabled(session.isRouting)
            }

            Spacer()

            if session.isSpeaking {
                Button("Stop Speech", systemImage: "speaker.slash.fill") {
                    session.stopSpeaking()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }

            Toggle("Speak replies", isOn: $session.settings.speakReplies)
                .toggleStyle(.checkbox)
                .font(.callout)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 12)
        .background(MereRunTheme.surface)
    }

    // MARK: - Setup Disclosure

    private var setupPanel: some View {
        DisclosureGroup(isExpanded: $showsSetup) {
            VStack(alignment: .leading, spacing: 12) {
                LabeledContent("Compact model") {
                    Picker("Compact model", selection: $session.settings.compactModel) {
                        ForEach(StudioVoiceRouterSettings.recommendedCompactModels, id: \.id) { option in
                            Text(option.title).tag(option.id)
                        }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 320)
                }

                LabeledContent("Compact endpoint") {
                    HStack(spacing: 8) {
                        TextField("http://127.0.0.1:8080", text: $session.settings.compactEndpoint)
                            .textFieldStyle(.roundedBorder)
                            .frame(maxWidth: 260)
                        Button("Use Local Server") {
                            session.useLocalServerEndpoint()
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                }

                LabeledContent("SOV Mixed fallback") {
                    TextField("http://127.0.0.1:18971", text: $session.settings.fallbackEndpoint)
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 260)
                }

                LabeledContent("Max tokens") {
                    Stepper(value: $session.settings.maxTokens, in: 64...4096, step: 64) {
                        Text("\(session.settings.maxTokens)")
                            .monospacedDigit()
                    }
                }

                Toggle("Attach acoustic cues (on-device SoundAnalysis + prosody)", isOn: $session.settings.attachAudio)
                    .toggleStyle(.checkbox)
                Toggle("Verify bystander speech before routing", isOn: $session.settings.verifyBystanders)
                    .toggleStyle(.checkbox)
                Toggle("Release Parakeet ASR between turns", isOn: $session.settings.releaseTranscription)
                    .toggleStyle(.checkbox)

                Text(
                    "On macOS, acoustic cues run at 0 MB via Apple SoundAnalysis and speaker-relative prosody. "
                    + "The trained Gemma-4-26B-A4B Acoustic Prefix Projector v2 remains available via Server ▸ --acoustic-projector."
                )
                .font(MereRunTheme.captionFont)
                .foregroundStyle(MereRunTheme.textMuted)
            }
            .padding(.top, 12)
        } label: {
            Label("Routing & acoustic setup", systemImage: "slider.horizontal.3")
                .font(MereRunTheme.sectionFont)
        }
        .padding(16)
        .merePanel()
        .disabled(session.isRouting || recorder.isRecording)
    }

    // MARK: - Actions

    private func startRecording() async {
        session.stopSpeaking()
        session.clearError()
        await recorder.start(domain: .chat)
    }

    private func stopAndSendRecording() {
        guard let url = recorder.stop() else { return }
        Task { await session.submitAudioFile(url) }
    }

    private func attachAndSubmitAudio() {
        guard let url = StudioFilePanels.chooseFile(
            title: "Choose Spoken Audio Turn (WAV or MP3)",
            allowedContentTypes: [.wav, .mp3]
        ).first else {
            return
        }
        Task { await session.submitAudioFile(url) }
    }

    private func formatAcousticBadge(_ note: String) -> String {
        note.replacingOccurrences(of: "[Acoustic note: ", with: "")
            .replacingOccurrences(of: "]", with: "")
    }
}
