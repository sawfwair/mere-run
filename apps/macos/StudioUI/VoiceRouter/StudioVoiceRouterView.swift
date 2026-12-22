import AppKit
import Combine
import StudioKit
import SwiftUI
import UniformTypeIdentifiers

/// Chat ▸ Voice Router. Interactive hands-free macOS Studio workspace for local-first routed voice
/// chat (`AVAudioEngine` live VAD → `Parakeet ASR` → `Gemma 4 26B-A4B NVFP4` + on-device
/// `SoundAnalysis`/prosody + linked function tools with `VoiceToolSession` confirmation,
/// escalating to `SOV Mixed` only when needed via `mere.run speech route`).
struct StudioVoiceRouterView: View {
    @ObservedObject var models: StudioModelStore
    @ObservedObject var localServer: StudioLocalServer
    @EnvironmentObject private var controller: MereRunController
    @StateObject private var manualRecorder = StudioAudioRecorder()
    @StateObject private var session: StudioVoiceRouterSession
    @State private var showsSetup = false
    @State private var showsToolsSheet = false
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
                        if let banner = session.errorMessage ?? serverError ?? manualRecorder.errorMessage {
                            MereBanner(severity: .error, text: banner, onDismiss: {
                                session.clearError()
                                serverError = nil
                            })
                        }
                        if let ignored = session.lastIgnoredNote {
                            MereBanner(severity: .info, text: ignored, onDismiss: {
                                session.lastIgnoredNote = nil
                            })
                        }
                        if session.document.turns.isEmpty {
                            emptyStatePanel
                        } else {
                            ForEach(Array(session.document.turns.enumerated()), id: \.element.id) { index, turn in
                                turnCard(turn, isLatestTurn: index == session.document.turns.count - 1)
                                    .id(turn.id)
                            }
                        }
                        if session.isStartingServer || session.isRouting {
                            routingProgressCard
                                .id("routing-indicator")
                        }
                        setupPanel
                    }
                    .frame(maxWidth: 800)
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
        .sheet(isPresented: $showsToolsSheet) {
            StudioVoiceToolsSheet(session: session)
        }
        .onReceive(recorderTimer) { _ in
            if manualRecorder.isRecording { manualRecorder.refresh() }
        }
        .onDisappear {
            manualRecorder.cancelPendingStart()
            session.stopLiveConversation()
        }
    }

    // MARK: - Header

    private var statusHeader: some View {
        HStack(spacing: 10) {
            serverBadge
            toolsBadgeButton
            aneDecisionBadge
            acousticBadge
            ForEach(session.activeTimers) { timer in
                timerBadge(timer)
            }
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
            .disabled(session.isRouting || manualRecorder.isRecording)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 10)
    }

    private var serverBadge: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(localServer.phase.isServing ? MereRunTheme.green : (localServer.phase == .starting ? MereRunTheme.yellow : MereRunTheme.textMuted))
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

    private var toolsBadgeButton: some View {
        let count = session.settings.activeTools.count
        let label = count > 0
            ? "Tools · \(count) (\(session.settings.toolMode.shortLabel))"
            : "Tools · Off"
        return Button {
            showsToolsSheet = true
        } label: {
            HStack(spacing: 6) {
                Image(systemName: "wrench.and.screwdriver")
                    .font(.caption)
                    .foregroundStyle(count > 0 ? MereRunTheme.accent : MereRunTheme.textMuted)
                Text(label)
                    .font(MereRunTheme.captionFont)
                    .foregroundStyle(MereRunTheme.textSecondary)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(MereRunTheme.surface, in: Capsule())
        }
        .buttonStyle(.plain)
        .help("Configure built-in and custom linked voice tools")
    }

    private var aneDecisionBadge: some View {
        let (dotColor, label): (Color, String) = {
            if !session.settings.useNeuralTurnDetection {
                return (.secondary, "ANE Turn-Taker · Off")
            }
            switch session.decisionPhase {
            case .ready:
                if let ms = session.decisionEngine.lastLatencyMs {
                    return (MereRunTheme.green, String(format: "ANE · %.0fms", ms))
                }
                return (MereRunTheme.green, "ANE · Dialog-DCN Ready")
            case .loading:
                return (MereRunTheme.yellow, "ANE · Loading…")
            case .failed:
                return (MereRunTheme.red, "ANE · Unavailable")
            case .off:
                return (.secondary, "ANE · Dialog-DCN")
            }
        }()
        return Button {
            showsSetup = true
        } label: {
            HStack(spacing: 6) {
                Circle().fill(dotColor).frame(width: 7, height: 7)
                Text(label)
                    .font(MereRunTheme.captionFont)
                    .foregroundStyle(MereRunTheme.textSecondary)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(MereRunTheme.surface, in: Capsule())
        }
        .buttonStyle(.plain)
        .help("Dialog-DCN-1 1.7B Core ML on Apple Neural Engine (turn completion, bystander & tone gating)")
    }

    private var acousticBadge: some View {
        let usesToolSession = session.settings.toolMode == .safeConfirm && !session.settings.activeTools.isEmpty
        let icon: String
        let label: String
        let active: Bool
        if usesToolSession {
            icon = "checkmark.shield"
            label = "Pending-Action Guard"
            active = true
        } else if session.settings.attachAudio {
            icon = "waveform.badge.magnifyingglass"
            label = "SoundAnalysis (0 MB)"
            active = true
        } else {
            icon = "text.bubble"
            label = "Transcript Only"
            active = false
        }
        return HStack(spacing: 6) {
            Image(systemName: icon)
                .font(.caption)
                .foregroundStyle(active ? MereRunTheme.accent : MereRunTheme.textMuted)
            Text(label)
                .font(MereRunTheme.captionFont)
                .foregroundStyle(MereRunTheme.textSecondary)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(MereRunTheme.surface, in: Capsule())
    }

    private func timerBadge(_ timer: StudioVoiceActiveTimer) -> some View {
        let remaining = timer.remainingSeconds(at: session.timerTick)
        return HStack(spacing: 6) {
            Image(systemName: "timer")
                .font(.caption)
                .foregroundStyle(MereRunTheme.yellow)
            Text("\(timer.label) · \(StudioVoiceToolExecutor.formatDuration(remaining))")
                .font(MereRunTheme.captionFont.monospacedDigit())
            Button {
                session.cancelTimer(id: timer.id)
            } label: {
                Image(systemName: "xmark")
                    .font(.caption2)
            }
            .buttonStyle(.plain)
            .foregroundStyle(MereRunTheme.textMuted)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(MereRunTheme.yellow.opacity(0.14), in: Capsule())
    }

    // MARK: - Empty State & Turn Cards

    private var emptyStatePanel: some View {
        VStack(spacing: 16) {
            ZStack {
                Circle()
                    .fill(session.isLiveConversationActive ? MereRunTheme.green.opacity(0.16) : MereRunTheme.accentSoft)
                    .frame(width: 78, height: 78)
                Image(systemName: session.isLiveConversationActive ? "waveform.circle.fill" : "waveform")
                    .font(.system(size: 34, weight: .medium))
                    .foregroundStyle(session.isLiveConversationActive ? MereRunTheme.green : MereRunTheme.accent)
            }
            .accessibilityHidden(true)

            VStack(spacing: 6) {
                Text("Interactive Voice Router")
                    .font(MereRunTheme.displayFont)
                    .accessibilityAddTraits(.isHeader)
                Text("Hands-free local voice chat with Parakeet ASR, Gemma 4 26B-A4B, on-device SoundAnalysis, and linked function tools — escalating to SOV Mixed only when needed.")
                    .font(.callout)
                    .foregroundStyle(MereRunTheme.textSecondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 560)
            }

            HStack(spacing: 10) {
                if session.isLiveConversationActive {
                    Button("End Voice Chat", systemImage: "stop.circle.fill") {
                        session.stopLiveConversation()
                    }
                    .buttonStyle(.merePrimary(tint: MereRunTheme.red))
                } else {
                    Button(session.isStartingServer ? "Starting Local Server…" : "Start Voice Chat", systemImage: "mic.fill") {
                        session.startLiveConversation()
                    }
                    .buttonStyle(.merePrimary)
                    .disabled(session.isStartingServer || session.isRouting || manualRecorder.isRecording)
                }

                Button("Link Tools (\(session.settings.activeTools.count))", systemImage: "wrench.and.screwdriver") {
                    showsToolsSheet = true
                }
                .buttonStyle(.bordered)
            }

            if !session.settings.activeTools.isEmpty {
                VStack(spacing: 6) {
                    Text("Try saying out loud:")
                        .font(MereRunTheme.captionFont)
                        .foregroundStyle(MereRunTheme.textMuted)
                    HStack(spacing: 8) {
                        exampleChip("“Set a 3-minute timer for pasta”")
                        exampleChip("“What models are loaded?”")
                        exampleChip("“Save a note about the release”")
                    }
                }
                .padding(.top, 4)
            }
        }
        .padding(.horizontal, 24)
        .padding(.vertical, 30)
        .frame(maxWidth: .infinity)
        .merePanel()
    }

    private func exampleChip(_ text: String) -> some View {
        Text(text)
            .font(MereRunTheme.captionFont)
            .foregroundStyle(MereRunTheme.textSecondary)
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(MereRunTheme.surface, in: Capsule())
    }

    private func turnCard(_ turn: StudioVoiceTurn, isLatestTurn: Bool) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            // User utterance
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Label("You", systemImage: "person.wave.2.fill")
                        .font(MereRunTheme.captionFont.weight(.semibold))
                        .foregroundStyle(MereRunTheme.textSecondary)
                    Spacer()
                    if let decision = turn.aneDecision {
                        Label(decision.shortBadgeSummary, systemImage: "cpu")
                            .font(MereRunTheme.captionFont)
                            .foregroundStyle(MereRunTheme.green)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(MereRunTheme.green.opacity(0.12), in: Capsule())
                    }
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
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    routePill(turn.route)
                    Text(String(format: "%.2fs total · %.0fms ASR", turn.totalSeconds, turn.transcriptionSeconds * 1000))
                        .font(MereRunTheme.captionFont)
                        .foregroundStyle(MereRunTheme.textMuted)
                    if let requests = turn.modelRequests {
                        Text(requests == 0 ? "0 LLM reqs (bound confirm)" : "\(requests) LLM req")
                            .font(MereRunTheme.captionFont)
                            .foregroundStyle(requests == 0 ? MereRunTheme.green : MereRunTheme.textMuted)
                    } else if !turn.reason.isEmpty {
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

                if !turn.reply.isEmpty {
                    Text(turn.reply)
                        .font(.body)
                        .textSelection(.enabled)
                }

                if !turn.proposedToolCalls.isEmpty {
                    pendingActionCard(
                        calls: turn.proposedToolCalls,
                        isActionable: isLatestTurn && session.pendingAction != nil
                    )
                }

                if !turn.toolExecutions.isEmpty {
                    ForEach(turn.toolExecutions) { record in
                        toolExecutionCard(record)
                    }
                }
            }
        }
        .padding(16)
        .merePanel()
    }

    private func pendingActionCard(calls: [StudioVoiceToolCall], isActionable: Bool) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Image(systemName: "hand.raised.fill")
                    .foregroundStyle(MereRunTheme.yellow)
                Text(isActionable ? "Pending Action · Awaiting Confirmation" : "Staged Tool Draft")
                    .font(MereRunTheme.captionFont.weight(.semibold))
                    .foregroundStyle(MereRunTheme.yellow)
                Spacer()
                if isActionable {
                    Text("Say “yes”, revise aloud, or click Confirm")
                        .font(MereRunTheme.captionFont)
                        .foregroundStyle(MereRunTheme.textMuted)
                }
            }

            ForEach(calls) { call in
                VStack(alignment: .leading, spacing: 3) {
                    Text(call.function.name)
                        .font(.system(.callout, design: .monospaced).weight(.semibold))
                    Text(call.function.arguments)
                        .font(.system(.caption, design: .monospaced))
                        .foregroundStyle(MereRunTheme.textSecondary)
                        .textSelection(.enabled)
                }
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(MereRunTheme.background.opacity(0.6), in: RoundedRectangle(cornerRadius: 6))
            }

            if isActionable {
                HStack(spacing: 10) {
                    Button("Confirm & Run", systemImage: "checkmark.circle.fill") {
                        Task { await session.confirmPendingAction() }
                    }
                    .buttonStyle(.merePrimary)
                    .controlSize(.small)

                    Button("Cancel", role: .destructive) {
                        session.cancelPendingAction()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
            }
        }
        .padding(12)
        .background(MereRunTheme.yellow.opacity(0.08), in: RoundedRectangle(cornerRadius: 10))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(MereRunTheme.yellow.opacity(0.35), lineWidth: 1)
        )
    }

    private func toolExecutionCard(_ record: StudioVoiceToolExecutionRecord) -> some View {
        let tint: Color = record.succeeded ? MereRunTheme.green : MereRunTheme.red
        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Image(systemName: record.succeeded ? "checkmark.seal.fill" : "exclamationmark.triangle.fill")
                    .foregroundStyle(tint)
                Text(record.toolName)
                    .font(.system(.callout, design: .monospaced).weight(.semibold))
                Text(record.argumentsJSON)
                    .font(.system(.caption, design: .monospaced))
                    .foregroundStyle(MereRunTheme.textMuted)
                    .lineLimit(1)
                    .truncationMode(.tail)
                Spacer()
                if let path = record.artifactPath {
                    Button("Reveal", systemImage: "folder") {
                        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                }
            }
            Text(record.output)
                .font(.callout)
                .foregroundStyle(MereRunTheme.textPrimary)
                .textSelection(.enabled)
        }
        .padding(12)
        .background(tint.opacity(0.08), in: RoundedRectangle(cornerRadius: 10))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(tint.opacity(0.32), lineWidth: 1)
        )
    }

    private func routePill(_ route: StudioVoiceRouteKind) -> some View {
        let tint: Color = route == .compact ? MereRunTheme.green : MereRunTheme.yellow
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
            Text(session.isStartingServer
                 ? "Starting local server for Parakeet ASR and \(session.settings.compactModel)…"
                 : "Transcribing with Parakeet and routing turn…")
                .font(.callout)
                .foregroundStyle(MereRunTheme.textSecondary)
            Spacer()
        }
        .padding(14)
        .merePanel()
    }

    // MARK: - Live Transport Bar

    private var transportBar: some View {
        HStack(spacing: 12) {
            if session.isLiveConversationActive {
                Button {
                    session.stopLiveConversation()
                } label: {
                    Label("End Voice Chat", systemImage: "stop.circle.fill")
                }
                .buttonStyle(.merePrimary(tint: MereRunTheme.red))

                liveLevelMeter

                Text(session.liveStatusText)
                    .font(.callout.weight(.medium))
                    .foregroundStyle(session.isHearingSpeech ? MereRunTheme.green : MereRunTheme.textSecondary)

                if session.isHearingSpeech {
                    Button("Send now") {
                        session.sendCurrentLiveSpeechNow()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
            } else if manualRecorder.isRecording {
                Button {
                    stopAndSendManualRecording()
                } label: {
                    Label(String(format: "Send Clip (%.1fs)", manualRecorder.duration), systemImage: "stop.circle.fill")
                }
                .buttonStyle(.merePrimary)
                Button("Discard", role: .destructive) {
                    manualRecorder.discard()
                }
                .buttonStyle(.bordered)
            } else {
                Button {
                    session.startLiveConversation()
                } label: {
                    Label(
                        session.isStartingServer ? "Starting Server…" : "Start Voice Chat",
                        systemImage: "mic.fill"
                    )
                }
                .buttonStyle(.merePrimary)
                .disabled(session.isStartingServer || session.isRouting)

                Menu {
                    Button("Record Single Clip…", systemImage: "record.circle") {
                        Task { await startManualRecording() }
                    }
                    Button("Attach WAV / MP3…", systemImage: "paperclip") {
                        attachAndSubmitAudio()
                    }
                } label: {
                    Image(systemName: "ellipsis.circle")
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
                .disabled(session.isRouting || session.isStartingServer)
                .help("Single clip or audio file input")
            }

            Spacer()

            if session.isSpeaking {
                Button("Interrupt", systemImage: "speaker.slash.fill") {
                    session.stopSpeaking()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }

            Picker("Speech", selection: $session.settings.speechMode) {
                Text("Neural TTS").tag(StudioVoiceSpeechMode.autoNeuralThenSystem)
                Text("System Voice").tag(StudioVoiceSpeechMode.systemInstant)
                Text("Muted").tag(StudioVoiceSpeechMode.muted)
            }
            .pickerStyle(.menu)
            .labelsHidden()
            .frame(width: 130)
            .help("Choose local /v1/audio/speech neural TTS, instant macOS System Voice, or Muted")
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 12)
        .background(MereRunTheme.surface)
    }

    private var liveLevelMeter: some View {
        let level = CGFloat(session.inputLevel)
        let weights: [CGFloat] = [0.45, 0.75, 1.0, 0.85, 0.55]
        return HStack(spacing: 3) {
            ForEach(0..<weights.count, id: \.self) { index in
                let barHeight = max(4, min(20, 4 + level * 18 * weights[index]))
                Capsule()
                    .fill(session.isHearingSpeech ? MereRunTheme.green : MereRunTheme.accent.opacity(0.7))
                    .frame(width: 3, height: barHeight)
                    .animation(.easeOut(duration: 0.08), value: level)
            }
        }
        .frame(height: 22)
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

                LabeledContent("Neural TTS model") {
                    TextField("Auto (server default /v1/audio/speech)", text: $session.settings.ttsModel)
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 260)
                }

                LabeledContent("End-of-turn pause") {
                    Stepper(value: $session.settings.silenceTimeoutMs, in: 450...2000, step: 100) {
                        Text("\(session.settings.silenceTimeoutMs) ms")
                            .monospacedDigit()
                    }
                }

                LabeledContent("Max tokens") {
                    Stepper(value: $session.settings.maxTokens, in: 64...4096, step: 64) {
                        Text("\(session.settings.maxTokens)")
                            .monospacedDigit()
                    }
                }

                Toggle("Apple Neural Engine turn & bystander guard (Dialog-DCN-1 Core ML)", isOn: $session.settings.useNeuralTurnDetection)
                    .toggleStyle(.checkbox)

                if session.settings.useNeuralTurnDetection {
                    LabeledContent("ANE decision model") {
                        Picker("ANE decision model", selection: $session.settings.decisionModel) {
                            ForEach(StudioVoiceRouterSettings.recommendedDecisionModels, id: \.id) { option in
                                Text(option.title).tag(option.id)
                            }
                        }
                        .labelsHidden()
                        .frame(maxWidth: 320)
                    }
                }

                Toggle("Hands-free barge-in while speaking (recommended with headphones)", isOn: $session.settings.allowHandsFreeBargeIn)
                    .toggleStyle(.checkbox)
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
            Label("Routing, audio & TTS setup", systemImage: "slider.horizontal.3")
                .font(MereRunTheme.sectionFont)
        }
        .padding(16)
        .merePanel()
        .disabled(session.isRouting || manualRecorder.isRecording)
    }

    // MARK: - Manual Clip / File Actions

    private func startManualRecording() async {
        session.stopLiveConversation()
        session.clearError()
        await manualRecorder.start(domain: .chat)
    }

    private func stopAndSendManualRecording() {
        guard let url = manualRecorder.stop() else { return }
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
