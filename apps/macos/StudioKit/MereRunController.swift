import AppKit
import AVFoundation
import Combine
import Foundation
import MereRunContract
import Observation
import UserNotifications

package enum MereRunLaunch: Equatable {
    case executable(URL)
    case swiftRun(packagePath: URL)

    package var executableURL: URL {
        switch self {
        case .executable(let url):
            return url
        case .swiftRun:
            return URL(fileURLWithPath: "/usr/bin/swift")
        }
    }

    package var sourceDescription: String {
        switch self {
        case .executable(let url):
            if CLIResolver.isBundledExecutable(url) {
                return "Bundled CLI"
            }
            return url.path
        case .swiftRun(let packagePath):
            return "swift run --package-path \(packagePath.path)"
        }
    }

    package func processArguments(for cliArguments: [String]) -> [String] {
        switch self {
        case .executable:
            return cliArguments
        case .swiftRun(let packagePath):
            return ["run", "--package-path", packagePath.path, "mere.run"] + cliArguments
        }
    }

    package func displayCommand(for cliArguments: [String]) -> String {
        switch self {
        case .executable(let url):
            if url.path == "/usr/bin/env" {
                return (["/usr/bin/env", "mere.run"] + cliArguments).shellQuoted()
            }
            return ([url.path] + cliArguments).shellQuoted()
        case .swiftRun(let packagePath):
            return (["swift", "run", "--package-path", packagePath.path, "mere.run"] + cliArguments).shellQuoted()
        }
    }
}

package enum CLIResolver {
    package static func resolve(customPath: String) -> MereRunLaunch {
        let fm = FileManager.default
        let expandedCustomPath = NSString(string: customPath).expandingTildeInPath
        if !expandedCustomPath.isBlank, fm.isExecutableFile(atPath: expandedCustomPath) {
            return .executable(URL(fileURLWithPath: expandedCustomPath))
        }

        let roots = packageRootCandidates(fileManager: fm)
        let candidates = bundledCandidates()
            + siblingCandidates()
            + buildProductCandidates(packageRoots: roots)
            + installedCandidates(fileManager: fm)

        for candidate in candidates {
            if fm.isExecutableFile(atPath: candidate.path) {
                return .executable(candidate)
            }
        }

        if let packageRoot = roots.first {
            return .swiftRun(packagePath: packageRoot)
        }

        return .executable(URL(fileURLWithPath: "/usr/bin/env"))
    }

    package static func existingInstalledCLI(fileManager fm: FileManager = .default) -> URL? {
        installedCandidates(fileManager: fm).first { candidate in
            fm.isExecutableFile(atPath: candidate.path)
        }
    }

    private static func bundledCandidates() -> [URL] {
        let resourceURL = Bundle.main.resourceURL
        let helpersURL = Bundle.main.bundleURL
            .appendingPathComponent("Contents/Helpers", isDirectory: true)
        return [
            helpersURL.appendingPathComponent("mere.run"),
            resourceURL?.appendingPathComponent("mere.run/mere.run"),
            resourceURL?.appendingPathComponent("mere.run"),
        ].compactMap { $0 }
    }

    /// True when `url` points inside the app bundle's helper or resource payload, used to
    /// label the resolved CLI as "Bundled CLI" regardless of the (Helpers vs Resources) layout.
    package static func isBundledExecutable(_ url: URL) -> Bool {
        let roots = [
            Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers", isDirectory: true).path,
            Bundle.main.resourceURL?.path,
        ].compactMap { $0 }
        return roots.contains { url.path.hasPrefix($0) }
    }

    private static func siblingCandidates() -> [URL] {
        guard let executableURL = Bundle.main.executableURL else {
            return []
        }
        return [
            executableURL.deletingLastPathComponent().appendingPathComponent("mere.run")
        ]
    }

    package static func installedCandidates(fileManager fm: FileManager) -> [URL] {
        [
            "/usr/local/bin/mere.run",
            "/opt/homebrew/bin/mere.run",
            fm.homeDirectoryForCurrentUser
                .appendingPathComponent(".local", isDirectory: true)
                .appendingPathComponent("bin", isDirectory: true)
                .appendingPathComponent("mere.run", isDirectory: false)
                .path,
        ].map(URL.init(fileURLWithPath:))
    }

    private static func buildProductCandidates(packageRoots: [URL]) -> [URL] {
        packageRoots.flatMap { root in
            [
                ".build/arm64-apple-macosx/debug/mere.run",
                ".build/arm64-apple-macosx/release/mere.run",
                ".build/debug/mere.run",
                ".build/release/mere.run",
            ].map { root.appendingPathComponent($0) }
        }
    }

    private static func packageRootCandidates(fileManager fm: FileManager) -> [URL] {
        let anchors: [URL] = [
            URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true),
            Bundle.main.executableURL?.deletingLastPathComponent(),
            Bundle.main.resourceURL,
        ].compactMap { $0 }

        var roots: [URL] = []
        var seen: Set<String> = []
        for anchor in anchors {
            guard let root = nearestPackageRoot(from: anchor, fileManager: fm) else {
                continue
            }
            let path = root.standardizedFileURL.path
            if seen.insert(path).inserted {
                roots.append(root)
            }
        }
        return roots
    }

    package static func nearestPackageRoot(from anchor: URL, fileManager fm: FileManager) -> URL? {
        var cursor = startingDirectoryPath(from: anchor, fileManager: fm)
        var seen: Set<String> = []
        while true {
            guard seen.insert(cursor).inserted else {
                return nil
            }
            let packagePath = (cursor as NSString).appendingPathComponent("Package.swift")
            if fm.fileExists(atPath: packagePath) {
                return URL(fileURLWithPath: cursor, isDirectory: true)
            }

            let parent = (cursor as NSString).deletingLastPathComponent
            if parent == cursor || parent.isEmpty {
                return nil
            }
            cursor = parent
        }
    }

    private static func startingDirectoryPath(from anchor: URL, fileManager fm: FileManager) -> String {
        var path = (anchor.standardizedFileURL.path as NSString).standardizingPath
        var isDirectory: ObjCBool = false
        if fm.fileExists(atPath: path, isDirectory: &isDirectory), !isDirectory.boolValue {
            path = (path as NSString).deletingLastPathComponent
        }
        return path.isEmpty ? "/" : path
    }
}

/// The outcome of a utility-lane job, as the Studio surfaces that hand-build CLI arguments read
/// it: complete stdout and stderr, kept separate so `--json` output parses without diagnostics.
package struct MereRunUtilityCommandResult: Equatable {
    package let commandPreview: String
    package let exitCode: Int32
    package let stdout: String
    package let stderr: String

    package init(commandPreview: String, exitCode: Int32, stdout: String, stderr: String) {
        self.commandPreview = commandPreview
        self.exitCode = exitCode
        self.stdout = stdout
        self.stderr = stderr
    }

    /// The view of a raw-argument job's result (`JobRequest.utility` / `.probe`).
    package init(_ result: JobResult) {
        self.init(
            commandPreview: result.commandPreview,
            exitCode: result.exitCode,
            stdout: result.standardOutput ?? "",
            stderr: result.standardError ?? ""
        )
    }

    package var outputText: String {
        let trimmedStdout = stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedStderr = stderr.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmedStdout.isEmpty { return trimmedStderr }
        if trimmedStderr.isEmpty { return trimmedStdout }
        return "\(trimmedStdout)\n\nSTDERR\n\(trimmedStderr)"
    }
}

/// Only the transcript observes the current turn. A token must not redraw every window.
@MainActor @Observable
package final class StudioConversationStream {
    package fileprivate(set) var reply: ConversationTranscript.Reply?

    package init(reply: ConversationTranscript.Reply? = nil) {
        self.reply = reply
    }
}

@MainActor
package final class MereRunController: ObservableObject {
    /// The instrument groups `music transcribe --list-instruments` printed, read once per launch
    /// for Music ▸ Transcribe rather than every time its page is built. Not published: the picker
    /// reads it when it appears.
    package var cachedInstrumentNames: [String]?

    package let servingMonitor = StudioServingMonitor()
    /// This Mac's CPU, memory, and thermal load for the menu bar. `StudioAppSession` starts it.
    package let machineMonitor: StudioMachineMonitor
    package let taskSessions: StudioTaskSessions
    @Published package internal(set) var privateSession: StudioPrivateSession?
    @Published package internal(set) var privateWorkspaceID = UUID()
    package var retiredPrivateSessions: [StudioPrivateSession] = []
    @Published package var selectedTemplate: CommandTemplate
    @Published package var draft: CommandDraft
    /// The exact `mere.run` arguments the Command Console should open on, when a Library row
    /// recorded one. `select(_:)` clears it: choosing a template means starting from that
    /// template's own default command rather than from a past run's.
    @Published package var consoleSeedArguments: [String]?
    @Published package var logs: [LogLine] = []
    @Published package var isRunning = false
    @Published package var status = "Idle"
    @Published package var lastExitCode: Int32?
    @Published package var resolvedCLI = ""
    @Published package var lastOutputURL: URL?
    @Published package var lastRunResult: MereRunRunResult?
    /// Lossless completion stream. `lastRunResult` coalesces — two runs finishing in the same
    /// runloop turn would deliver only the latest via onChange — so must-deliver side effects
    /// (appending a chat reply, completing a library row) subscribe here and get every result.
    package let runCompletions = PassthroughSubject<MereRunRunResult, Never>()
    @Published package private(set) var activeRunRequestID: UUID?
    /// Conversation ids with a turn currently in flight. Tracked across ALL sessions (not just
    /// the foreground one) so the UI can disable a thread's composer and stream into the right
    /// thread even when a different conversation is in the foreground.
    package var runningConversationIDs: Set<UUID> { Set(conversationRequests.keys) }
    /// The per-turn request owns the thread through completion delivery. Mutate this before
    /// notifying observers so synchronous subscribers also see an already-reserved thread.
    private var conversationRequests: [UUID: UUID] = [:]
    /// The live reply per in-flight conversation — the answer so far, split from any reasoning —
    /// so a streaming bubble can render even for a background conversation (the foreground-only
    /// liveOutputText cannot).
    package private(set) var conversationStreams: [UUID: StudioConversationStream] = [:]
    /// Latest parsed `status --json` snapshot for the Studio status pill (nil until first probe).
    @Published package private(set) var serverStatus: StudioServerStatus?
    @Published package private(set) var queuedRunCount = 0
    @Published package var readinessByMode: [StudioMode: ModelReadinessState] = [:]
    /// Readiness for the mode-less tasks on the shared task workspace, keyed by task; prompt
    /// tasks stay in `readinessByMode`. `readiness(for:)` reads whichever applies.
    @Published package var readinessByTask: [StudioTask: ModelReadinessState] = [:]
    @Published package private(set) var modelCapabilitiesByID: [String: StudioModelCapability] = [:] {
        didSet { updateModelBlocks() }
    }
    /// Keep the raw report for downloads and leave automatic model selection conservative.
    package private(set) var blockedModelsByID: [String: StudioModelCapability] = [:]
    @Published package var allowInsufficientMemory: Bool {
        didSet {
            guard oldValue != allowInsufficientMemory else { return }
            UserDefaults.standard.set(allowInsufficientMemory, forKey: Keys.allowInsufficientMemory)
            updateModelBlocks()
            refreshRequestedReadiness()
        }
    }

    private func updateModelBlocks() {
        blockedModelsByID = modelCapabilitiesByID.filter { _, model in
            !model.isSupported && !(allowInsufficientMemory && model.blockedOnlyByMemory)
        }
    }

    @Published package private(set) var recommendedChatModelID: String? = nil {
        didSet {
            guard oldValue != recommendedChatModelID else { return }
            applyRecommendedChatDefaultsToCurrentDraft(replacing: oldValue)
        }
    }
    @Published package private(set) var recommendedCodeModelID: String? = nil {
        didSet {
            guard oldValue != recommendedCodeModelID else { return }
            applyRecommendedCodeDefaultsToCurrentDraft(replacing: oldValue)
        }
    }
    @Published package var cliPath: String {
        didSet {
            UserDefaults.standard.set(cliPath, forKey: Keys.cliPath)
            if cliPath != oldValue {
                modelCapabilitiesByID = [:]
                modelIdentities.forget()
            }
        }
    }
    @Published package var modelsRoot: String {
        didSet {
            UserDefaults.standard.set(modelsRoot, forKey: Keys.modelsRoot)
            if modelsRoot != oldValue { modelIdentities.forget() }
        }
    }
    @Published package var hubCache: String {
        didSet {
            UserDefaults.standard.set(hubCache, forKey: Keys.hubCache)
            if hubCache != oldValue { modelIdentities.forget() }
        }
    }
    @Published package var workingDirectory: String {
        didSet { UserDefaults.standard.set(workingDirectory, forKey: Keys.workingDirectory) }
    }
    // The runtime server the Studio talks to for model load/unload. Owned here — and persisted —
    // rather than derived from a transient command draft, so requests target the actual runtime.
    @Published package var runtimeHost: String {
        didSet { UserDefaults.standard.set(runtimeHost, forKey: Keys.runtimeHost) }
    }
    @Published package var runtimePort: Int {
        didSet { UserDefaults.standard.set(runtimePort, forKey: Keys.runtimePort) }
    }
    /// The bearer token for the runtime server. Lives in the login Keychain through
    /// `secretStore`, never in `UserDefaults`; a write the Keychain refuses keeps the value for
    /// this session and reports through `runtimeAPIKeyStorageNotice`.
    @Published package var runtimeAPIKey: String {
        didSet { persistRuntimeAPIKey() }
    }
    /// Why the runtime API key is not in the Keychain, or nil once it is. Set when the launch
    /// migration or a later save fails; the key still applies for the running session.
    @Published package private(set) var runtimeAPIKeyStorageNotice: String?
    /// Why the latest run had to move to App Outputs, for the shell's banner; the specialist
    /// pages and the Command view report here since neither owns a banner of its own.
    @Published package private(set) var outputFallbackReason: String?
    @Published package private(set) var liveOutputText = ""
    @Published package private(set) var currentProgress: StudioRunProgress?
    /// Live progress keyed by durable Studio request id. Unlike `currentProgress`, this covers
    /// background runs too, so Library rows keep reporting useful work while another run owns
    /// the foreground canvas.
    @Published package private(set) var progressByRequestID: [UUID: StudioRunProgress] = [:]
    @Published package private(set) var cliVersion: String?
    @Published package private(set) var cliInstallationStatus = CLIInstallationStatus.checking

    /// The app's own version, read from the bundle for the version handshake display.
    package var appVersion: String {
        let short = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String
        return short ?? "dev"
    }

    private enum Keys {
        static let cliPath = "mererun.app.cliPath"
        static let allowInsufficientMemory = "mererun.app.allowInsufficientMemory"
        static let modelsRoot = "mererun.app.modelsRoot"
        static let hubCache = "mererun.app.hubCache"
        static let workingDirectory = "mererun.app.workingDirectory"
        static let runtimeHost = "mererun.app.runtimeHost"
        static let runtimePort = "mererun.app.runtimePort"
        /// Where versions before the Keychain kept the key; read once to migrate, then removed.
        static let legacyRuntimeAPIKey = "mererun.app.runtimeAPIKey"
    }

    /// The Keychain account name of the runtime API key.
    package static let runtimeAPIKeySecretName = "runtimeAPIKey"

    private let secretStore: StudioSecretStore

    private let fileSystem: MereRunFileProbing
    private let cliResolve: (String) -> MereRunLaunch
    private var didSynchronizeCLIInstallationAfterLaunch = false
    /// The model and settings each mode's readiness was last asked about. A probe's result is
    /// evaluated against the request current when it completes, so a model change while the
    /// (model-independent) probe runs reuses it instead of relaunching an identical process.
    private var readinessRequests: [StudioTask: ReadinessRequest] = [:]
    /// The readiness probe in flight per task. A completion whose job id no longer matches was
    /// superseded (settings changed) or cleared (task no longer needs a model) and is ignored.
    private var readinessProbes: [StudioTask: JobID] = [:]
    /// Owns every child process the app launches: Studio runs in the inference lane, hand-built
    /// CLI reads and writes in the utility lane, readiness and status probes in the probe lane.
    /// The controller mirrors the foreground inference job into its published console fields and
    /// re-broadcasts completions; views may also observe a `Job` directly.
    package lazy var modelStore = StudioModelStore(controller: self)
    /// The local API server's one owner. `StudioAppSession` creates it at launch so it adopts a
    /// server from the first job event on, whichever window or menu is open.
    package lazy var localServer = StudioLocalServer(controller: self)
    /// The resident `vision serve`, `music serve`, and `world serve` processes Studio starts from
    /// the Server domain.
    package lazy var visionServer = StudioServiceProcess(templateID: .visionServe, controller: self)
    package lazy var musicServer = StudioServiceProcess(templateID: .musicServe, controller: self)
    package lazy var worldServer = StudioServiceProcess(templateID: .worldServe, controller: self)

    /// The resident servers besides the API server, in the order the menu bar lists them.
    package var residentServers: [StudioServiceProcess] { [visionServer, musicServer, worldServer] }
    /// Audio ▸ Live's session, owned here so its transcript outlives the page.
    package lazy var liveListen = StudioLiveListenModel(controller: self)
    package let jobs: JobStore
    /// The job whose live state mirrors into the published console fields (the run the
    /// single-pane console/canvas currently shows). Background jobs still complete into the
    /// library by request id. Persists past completion so the last run's result stays visible.
    private var foregroundJob: Job?
    private var jobEventSubscription: AnyCancellable?
    private var identitySubscription: AnyCancellable?
    /// What the CLI says about models the contract does not list (`catalog resolve`), for every
    /// surface's `StudioOptionScope`. The controller asks through its utility lane and
    /// republishes each answer, so a surface showing every option while a folder is identified
    /// re-renders scoped when the answer lands. Each controller owns its own: answers from one CLI
    /// and model location never reach another controller's surfaces.
    package let modelIdentities = StudioModelIdentityStore()

    /// Where this controller's surfaces, validation, and argv builders read their scopes: the
    /// shipped contract and this controller's `catalog resolve` answers. The app injects it into
    /// the view environment (`studioScopeSource`); nothing reads a process-wide one.
    package var scopeSource: StudioScopeSource {
        StudioScopeSource(identities: modelIdentities)
    }

    /// Conservative cap on simultaneous inference runs. ML inference is memory-heavy, so this
    /// stays small; `JobLane.inference.capacity` is the single knob.
    package static let maxConcurrentRuns = JobLane.inference.capacity

    /// Dedupe key of the `status --json` probe: one poll in flight at a time, and a poll with the
    /// previous host/port is superseded when Settings change.
    package static let serverStatusProbeKey = "server-status"

    private struct ReadinessRequest: Equatable {
        let modelID: String
        let cliPath: String
        let modelsRoot: String
        let hubCache: String
    }

    package var commandArguments: [String] {
        commandArguments(template: selectedTemplate, draft: draft)
    }

    package var commandPreview: String {
        commandPreview(template: selectedTemplate, draft: draft, masksSecrets: true)
    }


    package var canSubmitVideoSessionRequest: Bool {
        guard let job = foregroundJob else { return false }
        return job.request.templateID == .videoSession && job.state.isRunning
    }

    package func canSteerRealtimeMusic(requestID: UUID) -> Bool {
        jobs.running.contains {
            $0.request.requestID == requestID && $0.request.templateID == .musicRealtime
        }
    }

    package func isRequestRunning(_ requestID: UUID) -> Bool {
        jobs.running.contains { $0.request.requestID == requestID }
    }

    package func runningRequestID(for templateID: CommandTemplateID) -> UUID? {
        jobs.running.first {
            $0.request.templateID == templateID && $0.request.requestID != nil
        }?.request.requestID
    }

    package func logs(for requestID: UUID) -> [LogLine] {
        jobs.job(requestID: requestID)?.log.lines ?? []
    }

    package init(
        secretStore: StudioSecretStore = KeychainSecretStore(),
        processRunner: MereRunProcessRunning = FoundationMereRunProcessRunner(),
        fileSystem: MereRunFileProbing = FileManager.default,
        cliResolver: @escaping (String) -> MereRunLaunch = { CLIResolver.resolve(customPath: $0) },
        resolvesCLIOnInit: Bool = true,
        taskSessions: StudioTaskSessions? = nil,
        machineMonitor: StudioMachineMonitor? = nil,
        initialRuntimeHost: String? = nil,
        initialRuntimePort: Int? = nil
    ) {
        self.taskSessions = taskSessions ?? StudioTaskSessions()
        self.machineMonitor = machineMonitor ?? StudioMachineMonitor()
        self.secretStore = secretStore
        self.fileSystem = fileSystem
        self.cliResolve = cliResolver
        jobs = JobStore(processRunner: processRunner, fileSystem: fileSystem)
        let initial = CommandCatalog.templates.first!
        selectedTemplate = initial
        draft = initial.defaultDraft()
        allowInsufficientMemory = UserDefaults.standard.bool(forKey: Keys.allowInsufficientMemory)
        cliPath = UserDefaults.standard.string(forKey: Keys.cliPath) ?? ""
        modelsRoot = UserDefaults.standard.string(forKey: Keys.modelsRoot) ?? ""
        hubCache = UserDefaults.standard.string(forKey: Keys.hubCache) ?? ""
        workingDirectory = UserDefaults.standard.string(forKey: Keys.workingDirectory)
            ?? FileManager.default.homeDirectoryForCurrentUser.path
        runtimeHost = initialRuntimeHost ?? UserDefaults.standard.string(forKey: Keys.runtimeHost) ?? "127.0.0.1"
        runtimePort = initialRuntimePort ?? (UserDefaults.standard.object(forKey: Keys.runtimePort) as? Int) ?? 8080
        let storedKey = Self.loadRuntimeAPIKey(from: secretStore, defaults: UserDefaults.standard)
        runtimeAPIKey = storedKey.value
        runtimeAPIKeyStorageNotice = storedKey.notice
        jobEventSubscription = jobs.events.sink { [weak self] event in
            self?.handle(event)
        }
        modelIdentities.use { [weak self] commandLine in
            await self?.resolveFamily(commandLine: commandLine)
        }
        identitySubscription = modelIdentities.objectWillChange.sink { [weak self] _ in
            self?.objectWillChange.send()
        }
        if resolvesCLIOnInit {
            refreshResolvedCLI()
        }
    }

    private struct StoredRuntimeAPIKey {
        let value: String
        let notice: String?
    }

    /// The Keychain value wins. A value an earlier version left in `UserDefaults` is moved into
    /// the Keychain, and the defaults key is removed only after that write succeeds; a refused
    /// write keeps the legacy value in memory and in defaults so the next launch tries again.
    private static func loadRuntimeAPIKey(
        from secretStore: StudioSecretStore,
        defaults: UserDefaults
    ) -> StoredRuntimeAPIKey {
        let legacy = defaults.string(forKey: Keys.legacyRuntimeAPIKey)
        do {
            if let stored = try secretStore.secret(named: runtimeAPIKeySecretName) {
                return StoredRuntimeAPIKey(value: stored, notice: nil)
            }
        } catch {
            return StoredRuntimeAPIKey(
                value: legacy ?? "",
                notice: runtimeAPIKeyStorageNotice(for: error, action: "read the runtime API key from", recovery: retryAtNextLaunch)
            )
        }
        guard let legacy else { return StoredRuntimeAPIKey(value: "", notice: nil) }
        guard !legacy.isEmpty else {
            defaults.removeObject(forKey: Keys.legacyRuntimeAPIKey)
            return StoredRuntimeAPIKey(value: "", notice: nil)
        }
        do {
            try secretStore.setSecret(legacy, named: runtimeAPIKeySecretName)
        } catch {
            return StoredRuntimeAPIKey(
                value: legacy,
                notice: runtimeAPIKeyStorageNotice(for: error, action: "move the runtime API key to", recovery: retryAtNextLaunch)
            )
        }
        defaults.removeObject(forKey: Keys.legacyRuntimeAPIKey)
        return StoredRuntimeAPIKey(value: legacy, notice: nil)
    }

    private static let retryAtNextLaunch = "The app tries again at the next launch"

    private static func runtimeAPIKeyStorageNotice(for error: Error, action: String, recovery: String) -> String {
        "Couldn't \(action) the Keychain. \(error.localizedDescription) "
            + "The key works for this session. \(recovery)."
    }

    /// Writes the key to the Keychain, or removes the item when the field is cleared. On failure
    /// the in-memory value stands for the session and nothing is written to `UserDefaults`.
    private func persistRuntimeAPIKey() {
        do {
            if runtimeAPIKey.isEmpty {
                try secretStore.removeSecret(named: Self.runtimeAPIKeySecretName)
            } else {
                try secretStore.setSecret(runtimeAPIKey, named: Self.runtimeAPIKeySecretName)
            }
        } catch {
            runtimeAPIKeyStorageNotice = Self.runtimeAPIKeyStorageNotice(
                for: error, action: "save the runtime API key to", recovery: "Enter it again after the Keychain is available"
            )
            return
        }
        UserDefaults.standard.removeObject(forKey: Keys.legacyRuntimeAPIKey)
        runtimeAPIKeyStorageNotice = nil
    }

    package func select(_ template: CommandTemplate) {
        selectedTemplate = template
        draft = defaultDraft(for: template)
        consoleSeedArguments = nil
        lastOutputURL = nil
        lastExitCode = nil
        status = "Idle"
    }

    package func defaultDraft(for template: CommandTemplate) -> CommandDraft {
        var nextDraft = template.defaultDraft()
        applyRecommendedChatDefaults(to: &nextDraft, templateID: template.id, replacing: nil)
        applyRecommendedCodeDefaults(to: &nextDraft, templateID: template.id, replacing: nil)
        if template.id.studioTask.usesTaskDraft || StudioMode.allCases.contains(where: { $0.defaultTemplateID == template.id }) {
            var scope = StudioModelScope(templateID: template.id, source: scopeSource)
            if !nextDraft.model.isBlank { scope.defaultModelID = nextDraft.model }
            nextDraft.model = scope.selectingInstalledDefault(model: nextDraft.model, from: modelStore.rows)
        }
        return nextDraft
    }

    package func recommendedChatModelForStudioDefault() -> String {
        recommendedChatModelID ?? StudioChatDefaults.fallbackModelID
    }

    package func recommendedCodeModelForStudioDefault() -> String {
        recommendedCodeModelID ?? StudioCodeDefaults.fallbackModelID
    }

    /// Resolves the model a fresh draft starts with, weakest first: the template default, then
    /// the CLI's recommendation for Chat and Code, then the model the user made this mode's
    /// default on the Models page — unless the inventory no longer lists that model, in which
    /// case the choice is ignored rather than left pointing at something that cannot run.
    package func applyRecommendedDefaults(to studioDraft: inout StudioDraft, for mode: StudioMode) {
        switch mode {
        case .chat:
            let recommended = recommendedChatModelForStudioDefault()
            if StudioChatDefaults.shouldReplaceModelDefault(studioDraft.model) {
                studioDraft.model = recommended
            }
        case .code:
            let recommended = recommendedCodeModelForStudioDefault()
            if StudioCodeDefaults.shouldReplaceModelDefault(studioDraft.model) {
                studioDraft.model = recommended
            }
        default:
            break
        }
        if let preferred = taskSessions.preferredModel(for: mode),
           !modelStore.hasInventory || modelStore.rows.contains(where: { $0.id == preferred }) {
            studioDraft.model = preferred
        }
        applyInstalledModelDefault(to: &studioDraft, for: mode, inventory: modelStore.rows)
    }

    package func applyInstalledModelDefault(
        to studioDraft: inout StudioDraft, for mode: StudioMode, inventory: [StudioModelInventoryRow]
    ) {
        guard studioDraft.modelSource != .chosen else { return }
        if mode == .chat, studioDraft.localChatCheckpointPath != nil { return }
        var scope = StudioModelScope(mode: mode, draft: studioDraft, source: scopeSource)
        var defaults = Set([scope.defaultModelID])
        if mode == .chat { defaults.insert(recommendedChatModelForStudioDefault()) }
        if mode == .code { defaults.insert(recommendedCodeModelForStudioDefault()) }
        if let preferred = taskSessions.preferredModel(for: mode) { defaults.insert(preferred) }
        let current = studioDraft.model.trimmingCharacters(in: .whitespacesAndNewlines)
        let automatic = studioDraft.modelSource?.isStandIn(for: current) == true
        guard automatic || current.isEmpty || defaults.contains(current) else { return }
        // A stand-in goes back to the default it replaced, so the choice follows the current scope.
        if automatic {
            let preferred = taskSessions.preferredModel(for: mode) ?? recommendedModel(for: mode) ?? scope.defaultModelID
            if scope.runnableModels?.contains(preferred) != false { scope.defaultModelID = preferred }
        } else if !current.isEmpty {
            scope.defaultModelID = current
        }
        let selected = scope.selectingInstalledDefault(model: automatic ? scope.defaultModelID : studioDraft.model, from: inventory)
        studioDraft.model = selected
        studioDraft.modelSource = scope.isInstalledFallback(selected) ? .automatic(selected) : nil
    }

    private func recommendedModel(for mode: StudioMode) -> String? {
        switch mode {
        case .chat: return recommendedChatModelForStudioDefault()
        case .code: return recommendedCodeModelForStudioDefault()
        default: return nil
        }
    }

    /// Selects the active Studio mode's canonical command and carries the quick composer's typed
    /// values into Advanced. Keeping this transition in the controller makes opening Advanced and
    /// switching modes while it is already open follow the same tested path.
    package func syncAdvanced(to mode: StudioMode, from studioDraft: StudioDraft) {
        guard let template = CommandCatalog.template(id: mode.defaultTemplateID) else { return }
        select(template)
        draft.prompt = studioDraft.prompt
        if !studioDraft.model.isBlank { draft.model = studioDraft.model }
        if !studioDraft.inputPath.isBlank { draft.inputPath = studioDraft.inputPath }
        draft.temperature = studioDraft.temperature
        draft.topP = studioDraft.topP
        draft.minP = studioDraft.minP
        draft.maxTokens = studioDraft.maxTokens
        draft.contextSize = studioDraft.contextSize
        draft.topK = studioDraft.topK
        draft.kvBits = studioDraft.kvBits
        draft.kvQuantScheme = studioDraft.kvQuantScheme
        draft.kvGroupSize = studioDraft.kvGroupSize
        draft.quantizedKVStart = studioDraft.quantizedKVStart
        draft.responseFormat = studioDraft.responseFormat
        draft.thinkingMode = studioDraft.thinkingMode
        draft.loraPath = studioDraft.loraPath
        draft.loraScale = studioDraft.loraScale
        draft.force = studioDraft.stats
        draft.tools = studioDraft.tools
        draft.toolLoop = studioDraft.toolLoop
        draft.allowShellExec = studioDraft.allowShellExec
        draft.allowAbsoluteToolPaths = studioDraft.allowAbsoluteToolPaths
        draft.autoApproveTools = studioDraft.autoApproveTools
        draft.sandboxDir = studioDraft.sandboxDir
        draft.requireInstalled = studioDraft.requireInstalled
        draft.json = studioDraft.preflightJSON
        draft.cfgScale = studioDraft.cfgScale
        draft.strength = studioDraft.strength
        draft.sigmaShift = studioDraft.sigmaShift
        draft.referenceImagePaths = studioDraft.referenceImagePaths
        draft.keepOriginalAspect = studioDraft.keepOriginalAspect
        draft.structuredPrompt = studioDraft.structuredPrompt
        draft.structuredPromptModel = studioDraft.structuredPromptModel
        draft.structuredPromptMaxTokens = studioDraft.structuredPromptMaxTokens
        draft.maxSequenceLength = studioDraft.imageMaxSequenceLength
        draft.kreaConditioningMultiplier = studioDraft.kreaConditioningMultiplier
        draft.kreaConditioningLayerWeights = studioDraft.kreaConditioningLayerWeights
        draft.kreaBaseQuantizationBits = studioDraft.kreaBaseQuantizationBits
        draft.progressJSON = studioDraft.progressJSON
        draft.language = studioDraft.language
        draft.backend = studioDraft.backend
        draft.timestamps = studioDraft.timestamps
        draft.fps = studioDraft.fps
        draft.numFrames = studioDraft.numFrames
        draft.useDuration = studioDraft.useDuration
        draft.durationSeconds = studioDraft.durationSeconds
        draft.videoQuality = studioDraft.videoQuality
        draft.videoOutputMode = studioDraft.videoOutputMode
        draft.audioPath = studioDraft.audioPath
        draft.audioStartTime = studioDraft.audioStartTime
        draft.audioMaxDuration = studioDraft.audioMaxDuration
        draft.endImagePath = studioDraft.endImagePath
        draft.endImageStrength = studioDraft.endImageStrength
        draft.scheduleShift = studioDraft.scheduleShift
        draft.a2vGuidanceScale = studioDraft.a2vGuidanceScale
        draft.videoCFGGuidanceScale = studioDraft.videoCFGGuidanceScale
        draft.audioCFGGuidanceScale = studioDraft.audioCFGGuidanceScale
        draft.v2aGuidanceScale = studioDraft.v2aGuidanceScale
        draft.a2vSteps = studioDraft.a2vSteps
        draft.preflight = studioDraft.preflight
        draft.timings = studioDraft.timings
        draft.timingsOutputPath = studioDraft.timingsOutputPath
    }

    private func applyRecommendedChatDefaultsToCurrentDraft(replacing oldRecommendation: String?) {
        applyRecommendedChatDefaults(
            to: &draft,
            templateID: selectedTemplate.id,
            replacing: oldRecommendation
        )
    }

    private func applyRecommendedCodeDefaultsToCurrentDraft(replacing oldRecommendation: String?) {
        applyRecommendedCodeDefaults(
            to: &draft,
            templateID: selectedTemplate.id,
            replacing: oldRecommendation
        )
    }

    private func applyRecommendedChatDefaults(
        to draft: inout CommandDraft,
        templateID: CommandTemplateID,
        replacing oldRecommendation: String?
    ) {
        let recommended = recommendedChatModelForStudioDefault()
        switch templateID {
        case .textChat, .openWebui:
            if StudioChatDefaults.shouldReplaceModelDefault(draft.model, oldRecommendation: oldRecommendation) {
                draft.model = recommended
            }
        case .apiServe:
            if StudioChatDefaults.shouldReplaceModelDefault(draft.model, oldRecommendation: oldRecommendation) {
                draft.model = recommended
            }
            if StudioChatDefaults.shouldReplaceServingEngineDefault(
                draft.engine,
                oldRecommendation: oldRecommendation
            ) {
                draft.engine = StudioChatDefaults.servingEngine(for: recommended)
            }
        default:
            break
        }
    }

    private func applyRecommendedCodeDefaults(
        to draft: inout CommandDraft,
        templateID: CommandTemplateID,
        replacing oldRecommendation: String?
    ) {
        let recommended = recommendedCodeModelForStudioDefault()
        switch templateID {
        case .textCode, .agentOnboard:
            if StudioCodeDefaults.shouldReplaceModelDefault(draft.model, oldRecommendation: oldRecommendation) {
                draft.model = recommended
            }
        default:
            break
        }
    }

    /// URL on the runtime server (model load/unload) for `path`, built from the owned
    /// host/port rather than a transient command draft.
    package func runtimeURL(path: String) -> URL {
        let host = runtimeHost.trimmingCharacters(in: .whitespacesAndNewlines)
        let safeHost = host.isEmpty ? "127.0.0.1" : host
        var components = URLComponents()
        components.scheme = "http"
        components.host = safeHost
        components.port = runtimePort
        components.path = path
        return components.url ?? URL(string: "http://127.0.0.1:8080\(path)")!
    }

    /// The `Authorization` header value for runtime-server requests, or nil when no key is set.
    package var runtimeAuthorizationHeader: String? {
        let key = runtimeAPIKey.trimmingCharacters(in: .whitespacesAndNewlines)
        return key.isEmpty ? nil : "Bearer \(key)"
    }

    package func refreshResolvedCLI() {
        let launch = cliResolve(cliPath)
        resolvedCLI = displayDescription(for: launch)
    }

    package func installTerminalCLI() {
        guard cliInstallationStatus.phase != .synchronizing else { return }
        let context = CLIInstallationContext.current(customCLIPath: cliPath)
        cliInstallationStatus = synchronizingCLIStatus(from: cliInstallationStatus)
        Task { @MainActor in
            let nextStatus = await Task.detached(priority: .utility) {
                CLIInstallationSynchronizer.performManualAction(context: context)
            }.value
            publishCLIInstallationStatus(nextStatus, automatic: false)
        }
    }

    package func synchronizeCLIInstallationAfterLaunch() async {
        guard !didSynchronizeCLIInstallationAfterLaunch else { return }
        didSynchronizeCLIInstallationAfterLaunch = true
        let context = CLIInstallationContext.current(customCLIPath: cliPath)
        cliInstallationStatus = synchronizingCLIStatus(from: cliInstallationStatus)
        let nextStatus = await Task.detached(priority: .utility) {
            CLIInstallationSynchronizer.synchronizeAfterLaunch(context: context)
        }.value
        publishCLIInstallationStatus(nextStatus, automatic: true)
    }

    package func installCodexSkills() {
        let outcome = CodexSkillInstaller.installBundledSkillsIfAvailable()
        handleSkillInstall(outcome)
    }

    /// Stores (or clears) the Hugging Face token via the CLI's `config` store so gated/private
    /// model pulls can authenticate. Returns whether the command succeeded.
    @discardableResult
    package func saveHuggingFaceToken(_ token: String) async -> Bool {
        let trimmed = token.trimmingCharacters(in: .whitespacesAndNewlines)
        let args = trimmed.isEmpty
            ? ["config", "unset", "hf-token"]
            : ["config", "set", "hf-token", "--from-env", "MERERUN_CONFIG_VALUE"]
        let result = await utilityCommandResult(
            args: args,
            environmentOverrides: trimmed.isEmpty ? [:] : ["MERERUN_CONFIG_VALUE": trimmed]
        )
        return result.exitCode == 0
    }

    /// Probes the configured local API server and publishes the parsed snapshot for the status
    /// pill. Concurrent refreshes share one probe; a refresh superseded by a host/port change keeps
    /// the last snapshot until the replacement reports.
    package func refreshServerStatus() async {
        let args = ["status", "--json", "--host", runtimeHost, "--port", String(runtimePort)]
        // The key reaches `status` through MERERUN_API_KEY; argv is visible to every local process.
        let key = runtimeAPIKey.trimmingCharacters(in: .whitespacesAndNewlines)
        let id = jobs.submit(rawRequest(
            args: args,
            environmentOverrides: key.isEmpty ? [:] : [CommandLaunchEnvironment.apiKeyEnvironmentKey: key],
            probeKey: Self.serverStatusProbeKey
        ))
        guard let result = await jobs.result(for: id) else { return }
        if case .cancelled = jobs.job(id)?.state { return }
        serverStatus = StudioServerStatus.parse(jsonStdout: result.standardOutput ?? "")
    }

    /// The persisted Hugging Face endpoint (config key hf-endpoint), or "" if unset.
    package func loadHuggingFaceEndpoint() async -> String {
        let result = await utilityCommandResult(args: ["config", "get", "hf-endpoint", "--reveal"], masksSecrets: false)
        guard result.exitCode == 0 else { return "" }
        let value = result.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        // `config get` prints "(unset)" style text when missing; treat any non-URL as empty.
        return value.hasPrefix("http") ? value : ""
    }

    package func saveHuggingFaceEndpoint(_ endpoint: String) async -> Bool {
        let trimmed = endpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        let args = trimmed.isEmpty
            ? ["config", "unset", "hf-endpoint"]
            : ["config", "set", "hf-endpoint", trimmed]
        let result = await utilityCommandResult(args: args)
        return result.exitCode == 0
    }

    /// Builds the Export Diagnostics report from live app state without copying console
    /// text or command arguments, both of which can contain private user content.
    package func diagnosticsReport(libraryItems: [StudioLibraryItem]) -> String {
        let recentLog = logs.suffix(400).reduce(into: StudioDiagnostics.LogSummary()) { summary, line in
            switch line.stream {
            case .system: summary.systemCount += 1
            case .stdout: summary.stdoutCount += 1
            case .stderr: summary.stderrCount += 1
            }
        }
        return StudioDiagnostics.report(
            appVersion: appVersion,
            cliVersion: cliVersion,
            resolvedCLI: resolvedCLI,
            serverStatus: serverStatus,
            libraryItems: libraryItems,
            recentLog: recentLog
        )
    }

    /// Reads every persisted configuration value with secrets masked, for the Settings summary.
    package func loadConfigurationSummary() async -> String {
        let result = await utilityCommandResult(args: ["config", "list"], masksSecrets: false)
        guard result.exitCode == 0 else { return "" }
        return result.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Resolves the on-disk configuration file path so Settings can reveal it in Finder.
    package func loadConfigurationPath() async -> String {
        let result = await utilityCommandResult(args: ["config", "path"], masksSecrets: false)
        guard result.exitCode == 0 else { return "" }
        return result.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Lists saved voice-clone profiles via `speech profile list` (tab-separated id/name/updated).
    package func loadVoiceProfiles() async -> [StudioVoiceProfile] {
        let result = await utilityCommandResult(args: ["speech", "profile", "list"])
        guard result.exitCode == 0 else { return [] }
        return StudioVoiceProfile.parse(listOutput: result.stdout)
    }

    package func loadMIDIInputs() async -> [String] {
        let result = await utilityCommandResult(args: ["music", "realtime", "--list-midi-inputs"])
        guard result.exitCode == 0 else { return [] }
        return result.stdout
            .components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty && $0 != "No MIDI input sources found." }
    }

    /// Offline guide topics for the in-app help panel (`guide --list --json`).
    package func loadGuideTopics() async -> [StudioGuideTopic] {
        let result = await utilityCommandResult(args: ["guide", "--list", "--json"])
        guard result.exitCode == 0 else { return [] }
        return StudioGuideTopic.parse(listJSON: result.stdout)
    }

    package func loadModelGuideTopics() async -> [StudioGuideTopic] {
        let result = await utilityCommandResult(args: ["guide", "--list-models", "--json"])
        guard result.exitCode == 0 else { return [] }
        return StudioGuideTopic.parseModels(listJSON: result.stdout)
    }

    /// Markdown content for one guide topic (`guide <command-path> --json`).
    package func loadGuideContent(commandPath: [String], model: String? = nil) async -> String {
        let modelArguments = model.map { ["--model", $0] } ?? []
        let result = await utilityCommandResult(args: ["guide"] + commandPath + modelArguments + ["--json"])
        guard result.exitCode == 0 else {
            return result.stderr.isBlank ? "No guide is available for this topic." : result.stderr
        }
        return StudioGuideTopic.parseContent(payloadJSON: result.stdout) ?? result.stdout
    }

    package func commandArguments(template: CommandTemplate, draft: CommandDraft) -> [String] {
        cliArguments(template.arguments(from: draft, source: scopeSource))
    }

    /// The complete `mere.run` arguments for a command: the configured models root, then `args`.
    private func cliArguments(_ args: [String]) -> [String] {
        guard !modelsRoot.isBlank else { return args }
        return ["--models-root", NSString(string: modelsRoot).expandingTildeInPath] + args
    }

    package func commandPreview(template: CommandTemplate, draft: CommandDraft, masksSecrets: Bool) -> String {
        commandPreview(arguments: commandArguments(template: template, draft: draft), masksSecrets: masksSecrets)
    }

    /// The shell-quoted command line for argv the caller built itself — the Command Console
    /// builds its own from the contract — resolved against the same CLI a run would launch.
    package func commandPreview(arguments: [String], masksSecrets: Bool) -> String {
        let launch = cliResolve(cliPath)
        let args = cliArguments(arguments)
        return launch.displayCommand(for: masksSecrets ? args.maskingSecrets() : args)
    }

    /// `mere.run catalog resolve --json -- <commandLine>`: which runtime family the CLI would run
    /// the command line with, answered by the same resolver and model identifier as its gate.
    /// Nothing is loaded or admitted. nil when the command fails or prints something else.
    package func resolveFamily(commandLine: [String]) async -> MereRunFamilyResolutionReport? {
        let result = await utilityCommandResult(args: ["catalog", "resolve", "--json", "--"] + commandLine)
        guard result.exitCode == 0 else { return nil }
        do {
            return try JSONDecoder().decode(MereRunFamilyResolutionReport.self, from: Data(result.stdout.utf8))
        } catch {
            return nil
        }
    }

    package func utilityCommandResult(
        args: [String],
        commandID: UUID = UUID(),
        masksSecrets: Bool = true,
        environmentOverrides: [String: String] = [:],
        onOutput: (@MainActor @Sendable (String) -> Void)? = nil
    ) async -> MereRunUtilityCommandResult {
        await utilityCommandResult(
            args: args,
            commandID: commandID,
            masksSecrets: masksSecrets,
            environmentOverrides: environmentOverrides,
            callbacks: .init(onOutput: onOutput)
        )
    }

    package func utilityCommandResult(
        args: [String],
        commandID: UUID = UUID(),
        masksSecrets: Bool = true,
        environmentOverrides: [String: String] = [:],
        onStandardOutput: @escaping @MainActor @Sendable (String) -> Void
    ) async -> MereRunUtilityCommandResult {
        await utilityCommandResult(
            args: args,
            commandID: commandID,
            masksSecrets: masksSecrets,
            environmentOverrides: environmentOverrides,
            callbacks: .init(onStandardOutput: onStandardOutput)
        )
    }

    private struct UtilityOutputCallbacks {
        /// Receives every stdout and stderr chunk (progress feeds, device-login prompts).
        let onOutput: (@MainActor @Sendable (String) -> Void)?
        /// Receives stdout chunks only (JSONL protocols that must not see diagnostics).
        let onStandardOutput: (@MainActor @Sendable (String) -> Void)?

        init(
            onOutput: (@MainActor @Sendable (String) -> Void)? = nil,
            onStandardOutput: (@MainActor @Sendable (String) -> Void)? = nil
        ) {
            self.onOutput = onOutput
            self.onStandardOutput = onStandardOutput
        }

        var isEmpty: Bool { onOutput == nil && onStandardOutput == nil }

        @MainActor
        func deliver(_ text: String, from stream: LogStream) {
            switch stream {
            case .stdout:
                onOutput?(text)
                onStandardOutput?(text)
            case .stderr:
                onOutput?(text)
            case .system:
                break
            }
        }
    }

    /// Runs hand-built CLI arguments as a utility-lane job and returns its complete output. The
    /// job is named by `commandID`, so `cancelUtilityCommand`/`interruptUtilityCommand` reach it
    /// whether it is running or still waiting for a utility slot.
    private func utilityCommandResult(
        args: [String],
        commandID: UUID,
        masksSecrets: Bool,
        environmentOverrides: [String: String],
        callbacks: UtilityOutputCallbacks
    ) async -> MereRunUtilityCommandResult {
        let request = rawRequest(args: args, masksSecrets: masksSecrets, environmentOverrides: environmentOverrides)
        let id = JobID(raw: commandID)
        // Subscribe before submitting: the store delivers output synchronously, and a job that
        // launches straight away may print before `submit` returns.
        let streaming = callbacks.isEmpty ? nil : jobs.events.sink { event in
            guard case .output(let job, let stream, let text) = event, job.id == id else { return }
            callbacks.deliver(text, from: stream)
        }
        defer { streaming?.cancel() }
        jobs.submit(request, id: id)
        guard let result = await jobs.result(for: id) else {
            return MereRunUtilityCommandResult(
                commandPreview: request.displayCommand,
                exitCode: -1,
                stdout: "",
                stderr: "The command's job is no longer available."
            )
        }
        return MereRunUtilityCommandResult(result)
    }

    /// Terminates (SIGTERM) or dequeues the utility command submitted with `commandID`. Returns
    /// false when it is unknown or already finished; the awaiting caller receives the result.
    @discardableResult
    package func cancelUtilityCommand(_ commandID: UUID) -> Bool {
        jobs.cancel(JobID(raw: commandID))
    }

    /// Sends SIGINT to the running utility command submitted with `commandID` so a CLI that traps
    /// it (live listening) finishes cleanly. Returns false unless it is running.
    @discardableResult
    package func interruptUtilityCommand(_ commandID: UUID) -> Bool {
        jobs.interrupt(JobID(raw: commandID))
    }

    /// Snapshots the launch for raw CLI arguments: the resolved CLI, the models root, the base
    /// environment plus `environmentOverrides` (secrets travel here, never in argv). With a
    /// `probeKey` the request is a probe deduplicated under that key; otherwise a utility command.
    private func rawRequest(
        args: [String],
        masksSecrets: Bool = true,
        environmentOverrides: [String: String] = [:],
        probeKey: String? = nil
    ) -> JobRequest {
        let launch = cliResolve(cliPath)
        let cliArgs = cliArguments(args)
        let configuration = processConfiguration(
            launch: launch,
            args: cliArgs,
            environment: processEnvironment(overrides: environmentOverrides),
            keepsStandardInputOpen: false
        )
        let displayCommand = launch.displayCommand(for: masksSecrets ? cliArgs.maskingSecrets() : cliArgs)
        if let probeKey {
            return .probe(
                arguments: cliArgs,
                configuration: configuration,
                displayCommand: displayCommand,
                dedupeKey: probeKey
            )
        }
        return .utility(arguments: cliArgs, configuration: configuration, displayCommand: displayCommand)
    }

    @discardableResult
    package func noteOutputFallback(_ reason: String) {
        outputFallbackReason = reason
    }

    /// Launches a Studio request. `stillWanted` is asked before a launch that had to wait for
    /// the camera prompt goes ahead once access is granted, so a run stopped while the system was
    /// asking never starts the capture after all.
    package func run(studio request: StudioRunRequest, stillWanted: @escaping @MainActor () -> Bool = { true }) -> Bool {
        if let conversationID = request.conversationID {
            guard conversationRequests[conversationID] == nil else { return false }
            conversationRequests[conversationID] = request.id
            conversationStreams[conversationID] = StudioConversationStream()
            objectWillChange.send()
        }
        var handedOff = false
        defer {
            if !handedOff { releaseConversation(requestID: request.id, conversationID: request.conversationID) }
        }
        let privateOrigin = privateSession?.directory
        let request = taskSessions.privatizing(request, source: scopeSource)
        do { try privateSession?.prepareDirectories(for: request) }
        catch {
            status = "Couldn't prepare private outputs. \(error.localizedDescription)"
            return false
        }
        if let shortCircuit = ensureCameraAccess(
            for: request.template.id,
            retry: { controller in
                guard stillWanted(), controller.privateSession?.directory == privateOrigin else { return }
                _ = controller.run(studio: request, stillWanted: stillWanted)
            }
        ) {
            return shortCircuit
        }
        var launchDraft = request.draft
        if request.templateID == .modelPull, !launchDraft.all, request.execution == nil,
           allowInsufficientMemory, modelStore.blockedOnlyByMemory(launchDraft.model) {
            // The pull template maps this field to --allow-unsupported. Only the CLI
            // can certify that memory is the sole reason for rejecting this model.
            launchDraft.stream = true
        }
        handedOff = submitInferenceJob(
            template: request.template,
            draft: launchDraft,
            requestID: request.id,
            conversationID: request.conversationID,
            queueNotice: "Queued \(request.mode.title.lowercased()) job.",
            arguments: request.execution?.arguments
        )
        return handedOff
    }

    /// Resolves whether `mode` can run with `studioDraft`'s model: a `model capabilities` probe
    /// (skipped once capabilities are known) followed by a `model list` probe, both in the probe
    /// lane under the mode's dedupe key, so at most one readiness process runs per mode and a
    /// probe launched with stale Settings is superseded rather than raced.
    package func checkReadiness(for mode: StudioMode, draft studioDraft: StudioDraft) {
        checkReadiness(
            task: mode.task,
            requirement: StudioCommandAdapter.capabilityRequirement(for: mode, draft: studioDraft, source: scopeSource)
        )
    }

    /// The same check for a task on the shared task workspace, whose draft names its model
    /// directly (`StudioTaskSchema.modelID(for:)`). A blank model means the template runs no
    /// managed model and is ready as it is. The answer lands in `readinessByTask`.
    package func checkReadiness(for task: StudioTask, modelID: String) {
        let trimmed = modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        checkReadiness(task: task, requirement: trimmed.isEmpty ? nil : .managedModel(trimmed))
    }

    /// The same check for a task draft's requirement (`StudioTaskSchema.requirement(for:)`),
    /// which also blocks a model the command excludes with the CLI gate's reason.
    package func checkReadiness(for task: StudioTask, requirement: StudioCapabilityRequirement?) {
        checkReadiness(task: task, requirement: requirement)
    }

    /// Readiness for any task: the mode's entry for a prompt task, the task's own otherwise.
    package func readiness(for task: StudioTask) -> ModelReadinessState {
        if let mode = task.mode { return readinessByMode[mode] ?? .notChecked }
        return readinessByTask[task] ?? .notChecked
    }

    private func setReadiness(_ state: ModelReadinessState, for task: StudioTask) {
        if let mode = task.mode {
            readinessByMode[mode] = state
        } else {
            readinessByTask[task] = state
        }
    }

    private func checkReadiness(task: StudioTask, requirement: StudioCapabilityRequirement?) {
        guard let requirement else {
            cancelReadinessProbe(for: task)
            readinessRequests[task] = nil
            setReadiness(.ready, for: task)
            return
        }

        let modelID: String
        switch requirement {
        case .managedModel(let id):
            modelID = id
        case .unavailable(let message):
            cancelReadinessProbe(for: task)
            readinessRequests[task] = nil
            setReadiness(.unsupported(message), for: task)
            return
        }

        let request = ReadinessRequest(
            modelID: modelID,
            cliPath: cliPath,
            modelsRoot: modelsRoot,
            hubCache: hubCache
        )
        if readinessRequests[task] == request, let id = readinessProbes[task], jobs.job(id)?.state.isActive == true {
            return
        }

        readinessRequests[task] = request
        setReadiness(.checking, for: task)

        if let message = blockedModelsByID[modelID]?.unavailableMessage(titles: modelStore.titles) {
            cancelReadinessProbe(for: task)
            setReadiness(.unsupported(message), for: task)
            return
        }

        if modelCapabilitiesByID[modelID] != nil {
            probeModelList(for: task)
        } else {
            probeCapabilities(for: task)
        }
    }

    /// Recheck current model requests after installation changes; never restore a captured draft.
    package func refreshRequestedReadiness() {
        for (task, request) in readinessRequests {
            cancelReadinessProbe(for: task)
            checkReadiness(task: task, requirement: .managedModel(request.modelID))
        }
    }

    private func probeCapabilities(for task: StudioTask) {
        guard let template = CommandCatalog.template(id: .modelCapabilities) else { return }
        var draft = template.defaultDraft()
        draft.all = true
        draft.json = true
        submitReadinessProbe(for: task, args: template.arguments(from: draft, source: scopeSource)) { [weak self] result in
            self?.finishCapabilitiesProbe(for: task, result: result)
        }
    }

    private func finishCapabilitiesProbe(for task: StudioTask, result: JobResult) {
        let report = ModelCapabilitiesParser.report(from: result.standardOutput ?? "")
        if !report.capabilitiesByID.isEmpty {
            modelCapabilitiesByID = report.capabilitiesByID
        }
        if let recommendedChatModelID = report.recommendedChatModelID, !recommendedChatModelID.isBlank {
            self.recommendedChatModelID = recommendedChatModelID
        }
        if let recommendedCodeModelID = report.recommendedCodeModelID, !recommendedCodeModelID.isBlank {
            self.recommendedCodeModelID = recommendedCodeModelID
        }

        guard let modelID = readinessRequests[task]?.modelID else { return }
        if let message = blockedModelsByID[modelID]?.unavailableMessage(titles: modelStore.titles) {
            readinessProbes[task] = nil
            setReadiness(.unsupported(message), for: task)
            return
        }
        if result.exitCode != 0, report.capabilitiesByID.isEmpty {
            readinessProbes[task] = nil
            setReadiness(.unknown(Self.capabilitiesUnavailableMessage, detail: Self.probeDetail(result)), for: task)
            return
        }
        probeModelList(for: task)
    }

    /// The CLI's last meaningful stderr line, for the readiness card's muted second line.
    private static func probeDetail(_ result: JobResult) -> String? {
        StudioFailureSummary.lastMeaningfulLine(in: result.standardError ?? "")
    }

    private func probeModelList(for task: StudioTask) {
        guard let template = CommandCatalog.template(id: .modelList) else { return }
        let args = template.arguments(from: template.defaultDraft(), source: scopeSource)
        submitReadinessProbe(for: task, args: args) { [weak self] result in
            guard let self else { return }
            readinessProbes[task] = nil
            guard let modelID = readinessRequests[task]?.modelID else { return }
            if let message = blockedModelsByID[modelID]?.unavailableMessage(titles: modelStore.titles) {
                setReadiness(.unsupported(message), for: task)
                return
            }
            guard result.exitCode == 0 else {
                setReadiness(.unknown(Self.modelListUnavailableMessage, detail: Self.probeDetail(result)), for: task)
                return
            }
            setReadiness(ModelReadinessParser.state(
                for: modelCapabilitiesByID[modelID]?.modelID ?? modelID,
                modelListOutput: result.standardOutput ?? "",
                titles: modelStore.titles
            ), for: task)
        }
    }

    /// What the readiness card says when a probe fails: the next step in plain words, with the
    /// CLI's own last line kept as the card's muted detail rather than as the message.
    nonisolated package static let capabilitiesUnavailableMessage =
        "Couldn't check which models this Mac can run. Check again, or choose another model."
    nonisolated package static let modelListUnavailableMessage =
        "Couldn't read the model list. Check the mere.run install in Settings, then check again."

    /// Submits one readiness probe for `task` and runs `completion` with its result unless a later
    /// probe replaced it. A submission the store deduplicated onto the probe already tracked for
    /// the task returns without a second continuation: that probe's completion will evaluate the
    /// updated request. A prompt task keeps its mode's name as the dedupe key.
    private func submitReadinessProbe(
        for task: StudioTask,
        args: [String],
        completion: @escaping @MainActor (JobResult) -> Void
    ) {
        let id = jobs.submit(rawRequest(args: args, probeKey: task.mode?.rawValue ?? task.rawValue))
        guard readinessProbes[task] != id else { return }
        readinessProbes[task] = id
        Task { @MainActor [weak self] in
            guard let self, let result = await self.jobs.result(for: id) else { return }
            guard self.readinessProbes[task] == id else { return }
            completion(result)
        }
    }

    /// Stops the probe in flight for `task`, if any; its result is then ignored.
    private func cancelReadinessProbe(for task: StudioTask) {
        if let id = readinessProbes[task] {
            jobs.cancel(id)
        }
        readinessProbes[task] = nil
    }

    @discardableResult
    package func run() -> Bool {
        guard jobs.hasCapacity(in: .inference) else { return false }
        // Snapshot the editor now: a camera-permission retry must run what was submitted, not
        // whatever the draft says once the user answers the prompt.
        let template = selectedTemplate
        let draft = draft
        if let shortCircuit = ensureCameraAccess(for: template.id, retry: { controller in
            guard controller.jobs.hasCapacity(in: .inference) else { return }
            _ = controller.submitInferenceJob(
                template: template,
                draft: draft,
                requestID: nil,
                conversationID: nil,
                queueNotice: nil
            )
        }) {
            return shortCircuit
        }
        return submitInferenceJob(
            template: template,
            draft: draft,
            requestID: nil,
            conversationID: nil,
            queueNotice: nil
        )
    }

    /// Runs argv the Command Console built from the contract, as `template`'s job: it queues in
    /// the inference lane, reports progress, and adopts the file `draft.outputPath` names, the
    /// same as a run started from the draft itself. Returns false only when the job failed
    /// preflight or could not launch.
    @discardableResult
    package func runConsole(template: CommandTemplate, draft: CommandDraft, arguments: [String], requestID: UUID?) -> Bool {
        submitInferenceJob(
            template: template,
            draft: draft,
            requestID: requestID,
            conversationID: nil,
            queueNotice: nil,
            arguments: arguments
        )
    }

    /// Launches a long-lived catalog server (`api serve`) in the service lane: it starts at once,
    /// holds no inference slot, and reports only to whoever keeps the returned id — not to the
    /// console, the Library, or a completion notification. `arguments`, when the task's Command
    /// view edited them, replace the ones the draft would build. A draft that fails preflight
    /// still returns an id; the job's state carries the reason.
    @discardableResult
    package func startService(
        template: CommandTemplate,
        draft: CommandDraft,
        arguments: [String]? = nil,
        requestID: UUID? = nil
    ) -> JobID {
        refreshResolvedCLI()
        var execution = arguments.map { StudioExecution(templateID: template.id, arguments: $0) }
        var draft = execution?.project(onto: draft) ?? draft
        var arguments = arguments
        var requestID = requestID
        if let session = privateSession {
            let base = StudioRunRequest(id: requestID ?? UUID(), mode: template.libraryMode, templateID: template.id,
                template: template, draft: draft, execution: execution)
            let request = taskSessions.privatizing(base, source: scopeSource)
            // A service reports through its id, so a failure here surfaces as the job's own.
            do { try session.prepareDirectories(for: request) }
            catch { status = "Couldn't prepare private outputs. \(error.localizedDescription)" }
            execution = request.execution
            draft = request.draft
            arguments = execution?.arguments
            requestID = request.id
        }
        let launch = cliResolve(cliPath)
        let args = arguments.map(cliArguments) ?? commandArguments(template: template, draft: draft)
        return jobs.submit(JobRequest(
            lane: .service,
            template: template,
            draft: draft,
            requestID: requestID,
            configuration: processConfiguration(launch: launch, args: args, template: template, draft: draft),
            displayCommand: launch.displayCommand(for: args),
            execution: execution,
            scopeSource: scopeSource
        ))
    }

    /// Snapshots the launch (resolved CLI, argv, environment, working directory) into a
    /// `JobRequest` and hands it to the inference lane. Returns false only when the job failed
    /// preflight or could not launch; a queued job returns true.
    private func submitInferenceJob(
        template: CommandTemplate,
        draft: CommandDraft,
        requestID: UUID?,
        conversationID: UUID?,
        queueNotice: String?,
        arguments: [String]? = nil
    ) -> Bool {
        if privateSession != nil, template.id == .speechProfileCreate {
            status = "Voice profiles are permanent. Turn off private mode to save a voice profile."
            return false
        }
        if privateSession != nil, template.id.capability == nil {
            status = "This command's outputs can't be kept private. Turn off private mode to run it."
            return false
        }
        var draft = draft
        var arguments = arguments
        var requestID = requestID
        if let session = privateSession {
            let base = StudioRunRequest(id: requestID ?? UUID(), mode: template.libraryMode, templateID: template.id,
                template: template, draft: draft, conversationID: conversationID,
                execution: arguments.map { StudioExecution(templateID: template.id, arguments: $0) })
            let request = taskSessions.privatizing(base, source: scopeSource)
            do { try session.prepareDirectories(for: request) }
            catch { status = "Couldn't prepare private outputs. \(error.localizedDescription)"; return false }
            draft = request.draft
            arguments = request.execution?.arguments
            requestID = request.id
        }
        refreshResolvedCLI()
        let execution = arguments.map { StudioExecution(templateID: template.id, arguments: $0) }
        draft = execution?.project(onto: draft) ?? draft
        let launch = cliResolve(cliPath)
        let args = arguments.map(cliArguments) ?? commandArguments(template: template, draft: draft)
        let request = JobRequest(
            lane: .inference,
            template: template,
            draft: draft,
            requestID: requestID,
            conversationID: conversationID,
            configuration: processConfiguration(
                launch: launch,
                args: args,
                template: template,
                draft: draft
            ),
            displayCommand: launch.displayCommand(for: args),
            execution: execution,
            scopeSource: scopeSource
        )
        let id = jobs.submit(request)
        refreshQueuedRunCount()
        guard let job = jobs.job(id) else { return false }
        if job.state.isQueued, let queueNotice {
            append(queueNotice, stream: .system)
        }
        return !job.state.isTerminal
    }

    package func cancelConversation(_ conversationID: UUID) {
        for job in jobs.all where job.request.conversationID == conversationID && job.state.isActive {
            jobs.cancel(job.id)
        }
    }

    package func cancel() {
        guard let job = foregroundJob, job.state.isRunning else { return }
        jobs.cancel(job.id)
    }

    @discardableResult
    package func cancel(requestID: UUID) -> Bool {
        guard let job = jobs.job(requestID: requestID), job.state.isRunning else { return false }
        return jobs.cancel(job.id)
    }

    @discardableResult
    package func submitRealtimeMusicCommand(_ line: String, requestID: UUID) -> Bool {
        guard let job = jobs.job(requestID: requestID),
              job.request.templateID == .musicRealtime,
              job.state.isRunning else {
            return false
        }
        return jobs.sendLiveControl(line, to: job.id)
    }

    @discardableResult
    package func submitVideoSessionRequest() -> Bool {
        guard let job = foregroundJob,
              job.request.templateID == .videoSession,
              job.state.isRunning else {
            status = "Start the resident session first"
            append("Start the resident LTX session before submitting a render.", stream: .stderr)
            return false
        }

        let prompt = draft.prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else {
            status = "Prompt required"
            jobs.annotate(job.id, "Enter a prompt for the resident render.", stream: .stderr)
            return false
        }
        guard !draft.outputPath.isBlank else {
            status = "Output required"
            jobs.annotate(job.id, "Choose an output MP4 path for the resident render.", stream: .stderr)
            return false
        }

        var output = NSString(string: draft.outputPath).expandingTildeInPath
        if let session = privateSession {
            let directory = session.directory.appendingPathComponent(UUID().uuidString, isDirectory: true)
            do { try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true) }
            catch { status = "Couldn't prepare private video. \(error.localizedDescription)"; return false }
            output = directory.appendingPathComponent("render.mp4").path
        }
        let request = StudioVideoSessionRequest(
            id: UUID().uuidString,
            prompt: prompt,
            output: output,
            width: draft.width,
            height: draft.height,
            numFrames: draft.numFrames,
            fps: draft.fps,
            seed: Int(draft.seed),
            image: expandedOptionalPath(draft.imagePath),
            imageStrength: draft.imagePath.isBlank ? nil : draft.strength,
            endImage: expandedOptionalPath(draft.endImagePath),
            endImageStrength: draft.endImagePath.isBlank ? nil : draft.endImageStrength
        )
        return jobs.sendVideoSessionRequest(request, to: job.id)
    }

    // MARK: Foreground mirror

    private func handle(_ event: JobStore.Event) {
        // Only inference jobs are runs: they own the console, the library rows and the
        // completion notifications. Utility and probe jobs are awaited by their submitters.
        switch event {
        case .started(let job):
            guard job.lane == .inference else { return }
            setForeground(job)
        case .output, .queued, .reordered:
            // Raw chunks are for submitters streaming a utility command; the console mirrors the
            // folded state on `.changed`. Queue moves change no run's state.
            return
        case .changed(let job):
            guard job.lane == .inference, !isRetiredPrivateJob(job) else { return }
            mirrorForeground(job)
            mirrorCrossRunState(job)
        case .finished(let job, let result):
            // An installed or removed model changes what `catalog resolve` answers.
            if [.modelPull, .modelRemove].contains(job.request.templateID) { modelIdentities.forget() }
            guard job.lane == .inference else { return }
            finish(job, result: result)
        }
        refreshQueuedRunCount()
    }

    /// Resets the published console fields to reflect `job` as the run the single-pane
    /// console/canvas shows. Background jobs keep their own state and complete into the library.
    private func setForeground(_ job: Job) {
        foregroundJob = job
        logs = job.log.lines
        liveOutputText = job.liveText
        currentProgress = job.progress
        status = job.status
        activeRunRequestID = job.request.requestID
        lastOutputURL = job.primaryArtifactURL
        lastExitCode = job.exitCode
        isRunning = job.state.isRunning
    }

    /// Mirrors `job`'s live state into the published console fields while it is the foreground.
    private func mirrorForeground(_ job: Job) {
        guard job === foregroundJob else { return }
        // The console observes the Job directly. Conversation output belongs to its
        // transcript until finish copies the final buffers into the controller.
        if job.request.conversationID == nil {
            logs = job.log.lines
            liveOutputText = job.liveText
        }
        if currentProgress != job.progress { currentProgress = job.progress }
        if status != job.status { status = job.status }
        if let url = job.primaryArtifactURL, url != lastOutputURL { lastOutputURL = url }
    }

    /// Publishes the per-request and per-conversation state every run reports, foreground or not.
    private func mirrorCrossRunState(_ job: Job) {
        if let requestID = job.request.requestID, progressByRequestID[requestID] != job.progress {
            progressByRequestID[requestID] = job.progress
        }
        if let conversationID = job.request.conversationID, let requestID = job.request.requestID,
           conversationRequests[conversationID] == requestID,
           let stream = conversationStreams[conversationID], stream.reply != job.conversationLiveReply {
            stream.reply = job.conversationLiveReply
        }
    }

    private func releaseConversation(requestID: UUID?, conversationID: UUID?) {
        guard let requestID, let conversationID, conversationRequests[conversationID] == requestID else { return }
        conversationStreams[conversationID] = nil
        conversationRequests[conversationID] = nil
        objectWillChange.send()
    }

    private func finish(_ job: Job, result: JobResult) {
        // A subscriber can synchronously attempt another send. Keep the thread reserved until
        // every completion subscriber, including the Library, has received the previous reply.
        defer { releaseConversation(requestID: job.request.requestID, conversationID: job.request.conversationID) }
        if isRetiredPrivateJob(job) {
            if let requestID = job.request.requestID { progressByRequestID[requestID] = nil }
            return
        }
        if case .preflightFailed(let failure) = job.state {
            // Preflight failures never became the foreground: report them on the console the
            // user is looking at, as the run would have.
            switch failure {
            case .invalidRequest(let message):
                append(message, stream: .system)
                status = message
            case .outputLocationUnavailable(let message):
                append(message, stream: .stderr)
                status = "Output path unavailable"
            }
            lastExitCode = result.exitCode
        } else if job === foregroundJob {
            logs = job.log.lines
            liveOutputText = job.liveText
            currentProgress = nil
            status = job.status
            lastExitCode = result.exitCode
            if let outputURL = result.outputURL { lastOutputURL = outputURL }
            isRunning = false
            activeRunRequestID = nil
        }

        if let requestID = job.request.requestID {
            progressByRequestID[requestID] = nil
        }
        if job.startedAt != nil, job.request.requestID.map({ privateSession?.requestIDs.contains($0) != true }) ?? true {
            notifyCompletionIfNeeded(
                success: result.exitCode == 0,
                summary: result.exitCode == 0
                    ? (result.outputURL?.lastPathComponent ?? "Completed")
                    : "Exited with code \(result.exitCode)"
            )
        }

        // Every run — foreground or background — publishes its result so the library (keyed by
        // request id) records it.
        lastRunResult = result
        runCompletions.send(result)
    }

    /// A public run stays on the console, where it can still be watched and stopped.
    package func clearPrivatePresentation() {
        if let job = foregroundJob, job.state.isActive, !isPrivate(job) {
            lastRunResult = nil
        } else {
            foregroundJob = nil
            isRunning = false
            activeRunRequestID = nil
            status = "Idle"
            logs = []
            liveOutputText = ""
            lastRunResult = nil
            lastOutputURL = nil
            lastExitCode = nil
            currentProgress = nil
        }
        consoleSeedArguments = nil
        draft = defaultDraft(for: selectedTemplate)
        privateWorkspaceID = UUID()
    }

    private func isPrivate(_ job: Job) -> Bool {
        guard let requestID = job.request.requestID else { return false }
        return ([privateSession].compactMap { $0 } + retiredPrivateSessions).contains { $0.requestIDs.contains(requestID) }
    }

    private func isRetiredPrivateJob(_ job: Job) -> Bool {
        guard let requestID = job.request.requestID else { return false }
        return retiredPrivateSessions.contains { $0.requestIDs.contains(requestID) }
    }

    private func refreshQueuedRunCount() {
        let count = jobs.queued(in: .inference).count
        if queuedRunCount != count {
            queuedRunCount = count
        }
    }

    /// Terminates every child process the app launched (runs, utility commands and probes,
    /// including a long-lived `api serve`) and drops every queued job. Called on app termination
    /// so child CLIs are never orphaned.
    package func terminateAllProcesses() {
        let sessions = [privateSession].compactMap { $0 } + retiredPrivateSessions
        privateSession = nil
        taskSessions.endPrivateSession()
        for session in sessions { session.retire(controller: self) }
        if !sessions.isEmpty { clearPrivatePresentation() }
        jobs.terminateAll()
        let privateIDs = sessions.reduce(into: Set<UUID>()) { $0.formUnion($1.requestIDs) }
        let stopped = jobs.stopPrivateProcesses(requestIDs: privateIDs)
        for session in sessions {
            session.confirmStoppedJobs(stopped, controller: self)
            session.retryRemoval(controller: self)
        }
    }

    private func requiresCameraAccess(_ templateID: CommandTemplateID) -> Bool {
        templateID == .visionTrackLive
    }

    /// Returns `nil` when the run may proceed (no camera needed, or already authorized).
    /// Returns a `Bool` to short-circuit submission when access is pending (`retry` runs once
    /// the user grants it) or denied. The CLI captures the camera as a child of this app bundle,
    /// so TCC attributes access here and the usage string lives in the app's Info.plist.
    private func ensureCameraAccess(
        for templateID: CommandTemplateID,
        retry: @escaping @MainActor (MereRunController) -> Void
    ) -> Bool? {
        guard requiresCameraAccess(templateID) else { return nil }
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            return nil
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                Task { @MainActor in
                    guard let self else { return }
                    if granted {
                        retry(self)
                    } else {
                        self.reportCameraDenied()
                    }
                }
            }
            return false
        default:
            reportCameraDenied()
            return false
        }
    }

    private func reportCameraDenied() {
        status = "Camera access denied"
        append(
            "Live tracking needs camera access. Turn it on in "
                + "System Settings ▸ Privacy & Security ▸ Camera.",
            stream: .stderr
        )
    }

    /// Posts a local notification when a run finishes while the app is backgrounded, so
    /// users can leave a multi-minute pull or render running. No-op for non-bundle (dev) launches.
    private func notifyCompletionIfNeeded(success: Bool, summary: String) {
        notifyIfInBackground(title: success ? "Run complete" : "Run failed", body: summary)
    }

    /// Tells the user a server Studio started exited on its own — most often while no Studio
    /// window is in front, which is exactly when nothing else would show it.
    package func notifyServerStopped(_ server: String, reason: String) {
        notifyIfInBackground(title: "\(server) stopped", body: reason)
    }

    private func notifyIfInBackground(title: String, body: String) {
        // NSApp is nil outside a running NSApplication (e.g. unit tests); guard before use.
        guard Bundle.main.bundleURL.pathExtension == "app", Bundle.main.bundleIdentifier != nil, NSApp != nil, !NSApp.isActive else { return }
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { granted, _ in
            guard granted else { return }
            let content = UNMutableNotificationContent()
            content.title = title
            content.body = body
            content.sound = .default
            UNUserNotificationCenter.current().add(
                UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: nil)
            )
        }
    }

    /// Reads the bundled/resolved CLI version for the app↔CLI version handshake display.
    package func refreshCLIVersion() {
        Task { @MainActor in
            let result = await utilityCommandResult(args: ["--version"])
            guard result.exitCode == 0 else { return }
            let version = result.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
            cliVersion = version.isEmpty ? nil : version
        }
    }

    package func openLastOutput() {
        guard let lastOutputURL else { return }
        NSWorkspace.shared.open(lastOutputURL)
    }

    package func revealLastOutput() {
        guard let lastOutputURL else { return }
        NSWorkspace.shared.activateFileViewerSelecting([lastOutputURL])
    }

    private func synchronizingCLIStatus(from current: CLIInstallationStatus) -> CLIInstallationStatus {
        CLIInstallationStatus(
            phase: .synchronizing,
            kind: current.kind,
            resolvedPath: current.resolvedPath,
            installedVersion: current.installedVersion,
            bundledVersion: current.bundledVersion,
            detail: "Validating and staging the complete CLI payload…",
            lastSynchronizationError: nil,
            allowsManualAction: false
        )
    }

    private func publishCLIInstallationStatus(_ nextStatus: CLIInstallationStatus, automatic: Bool) {
        cliInstallationStatus = nextStatus
        refreshResolvedCLI()
        refreshCLIVersion()

        if let message = nextStatus.lastSynchronizationError {
            if !automatic {
                status = "CLI synchronization needs attention"
            }
            append("Terminal CLI synchronization: \(message)", stream: .stderr)
        } else if !automatic, nextStatus.phase == .upToDate {
            status = "CLI installed"
            if let path = nextStatus.resolvedPath {
                append("Installed Terminal CLI at \(URL(fileURLWithPath: path).abbreviatedForDisplay).", stream: .system)
            }
        }
    }

    private func handleSkillInstall(_ outcome: CodexSkillInstallOutcome) {
        switch outcome {
        case .installed(let names, let destination):
            status = "Skills installed"
            let noun = names.count == 1 ? "skill" : "skills"
            append(
                "Installed Codex \(noun) \(names.joined(separator: ", ")) at \(destination.abbreviatedForDisplay).",
                stream: .system
            )
        case .skippedNoBundledSkills:
            status = "No bundled skills"
            append("Codex skill install skipped: bundled skills were not found.", stream: .stderr)
        case .failed(let message):
            status = "Skill install failed"
            append("Codex skill install failed: \(message)", stream: .stderr)
        }
    }

    private func displayDescription(for launch: MereRunLaunch) -> String {
        let description = launch.sourceDescription
        guard case .executable(let url) = launch,
              CLIResolver.isBundledExecutable(url),
              let installedURL = CLIResolver.existingInstalledCLI() else {
            return description
        }

        return "\(description) + \(installedURL.abbreviatedForDisplay)"
    }

    private func expandedOptionalPath(_ path: String) -> String? {
        guard !path.isBlank else { return nil }
        return NSString(string: path).expandingTildeInPath
    }

    /// Appends a controller-level message (install, camera, queue notices) directly to the
    /// foreground console; these are not tied to any one run's session.
    private func append(_ text: String, stream: LogStream) {
        for line in text.replacingOccurrences(of: "\r", with: "\n").components(separatedBy: .newlines) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            logs.append(LogLine(stream: stream, text: trimmed))
        }
        if logs.count > LogRing.defaultCapacity {
            logs.removeFirst(logs.count - LogRing.defaultCapacity)
        }
    }

    /// Output detection for one run; see `ArtifactResolver`. Kept on the controller so callers
    /// and tests have a single entry point that shares the injected file probe.
    package func detectOutputURL(expected: URL?, stdout: String) -> URL? {
        ArtifactResolver(fileSystem: fileSystem).primaryOutput(expected: expected, stdout: stdout)
    }

    /// The child environment: the app's own, a PATH that finds Homebrew and system tools, the
    /// configured model locations, then `overrides` (per-command secrets, which never go in argv).
    private func processEnvironment(overrides: [String: String]) -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = [
            "/opt/homebrew/bin",
            "/usr/local/bin",
            "/usr/bin",
            "/bin",
            "/usr/sbin",
            "/sbin",
            env["PATH"] ?? "",
        ].joined(separator: ":")
        if !modelsRoot.isBlank {
            env["MERERUN_MODELS_DIR"] = NSString(string: modelsRoot).expandingTildeInPath
        }
        if !hubCache.isBlank {
            env["MERERUN_HUB_CACHE"] = NSString(string: hubCache).expandingTildeInPath
        }
        for (key, value) in overrides {
            env[key] = value
        }
        return env
    }

    /// Match a retained job against today's CLI, model location, cache, and environment.
    package func usesCurrentConfiguration(_ job: Job) -> Bool {
        guard let template = job.request.template, let draft = job.request.draft else { return false }
        let args = job.request.execution.map { cliArguments($0.arguments) }
            ?? commandArguments(template: template, draft: draft)
        return job.request.configuration == processConfiguration(
            launch: cliResolve(cliPath), args: args, template: template, draft: draft)
    }

    /// The launch for a catalog command: the template's environment (serve API keys) and stdin
    /// policy (open for the resident session templates) apply.
    private func processConfiguration(
        launch: MereRunLaunch,
        args: [String],
        template: CommandTemplate,
        draft: CommandDraft
    ) -> MereRunProcessConfiguration {
        // Machine output flags belong to the process transport, never its displayed command.
        let launchArgs = args + StudioMachineOutputFlags.arguments(template: template, draft: draft, appendingTo: args)
        return processConfiguration(
            launch: launch,
            args: launchArgs,
            environment: processEnvironment(
                overrides: CommandLaunchEnvironment.overrides(templateID: template.id, draft: draft)
            ),
            keepsStandardInputOpen: template.id == .videoSession || template.id == .musicRealtime
        )
    }

    private func processConfiguration(
        launch: MereRunLaunch,
        args: [String],
        environment: [String: String],
        keepsStandardInputOpen: Bool
    ) -> MereRunProcessConfiguration {
        let processArgs: [String]
        if case .executable(let url) = launch, url.path == "/usr/bin/env" {
            processArgs = ["mere.run"] + args
        } else {
            processArgs = launch.processArguments(for: args)
        }
        return MereRunProcessConfiguration(
            executableURL: launch.executableURL,
            arguments: processArgs,
            currentDirectoryURL: workingDirectoryURL(),
            environment: environment,
            keepsStandardInputOpen: keepsStandardInputOpen
        )
    }

    private func workingDirectoryURL() -> URL {
        let expanded = NSString(string: workingDirectory).expandingTildeInPath
        var isDirectory: ObjCBool = false
        if FileManager.default.fileExists(atPath: expanded, isDirectory: &isDirectory), isDirectory.boolValue {
            return URL(fileURLWithPath: expanded, isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
    }
}

private extension URL {
    var abbreviatedForDisplay: String {
        let homePath = FileManager.default.homeDirectoryForCurrentUser.path
        if path == homePath {
            return "~"
        }
        if path.hasPrefix(homePath + "/") {
            return "~" + path.dropFirst(homePath.count)
        }
        return path
    }
}

extension Array where Element == String {
    /// The options whose value is a credential, wherever they appear on a command line.
    package static let secretFlags: Set<String> = ["--api-key", "--infinity-api-key", "--admin-password", "--hf-token", "hf-token"]

    package func maskingSecrets() -> [String] {
        let secretFlags = Self.secretFlags
        var masked = self
        var index = 0
        while index < masked.count {
            let token = masked[index]
            let flag = token.split(separator: "=", maxSplits: 1).first.map(String.init) ?? token
            if secretFlags.contains(flag) {
                if token.contains("=") { masked[index] = flag + "=••••••••" }
                else if index + 1 < masked.count {
                    index += 1
                    masked[index] = "••••••••"
                }
            }
            index += 1
        }
        return masked
    }

    /// The command line without its credentials, flag and value both (`--api-key sk` and
    /// `--api-key=sk`): what a helper process that only reads the rest of the line is given, so a
    /// key never shows in the process list.
    package func removingSecrets() -> [String] {
        var kept: [String] = []
        var index = 0
        while index < count {
            let token = self[index]
            let flag = token.split(separator: "=", maxSplits: 1).first.map(String.init) ?? token
            if Self.secretFlags.contains(flag) {
                index += token.contains("=") ? 1 : 2
                continue
            }
            kept.append(token)
            index += 1
        }
        return kept
    }

    package func shellQuoted() -> String {
        map { arg in
            if arg.isEmpty { return "''" }
            let safe = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_+-=.,/:@%")
            if arg.unicodeScalars.allSatisfy({ safe.contains($0) }) {
                return arg
            }
            return "'" + arg.replacingOccurrences(of: "'", with: "'\\''") + "'"
        }
        .joined(separator: " ")
    }
}
