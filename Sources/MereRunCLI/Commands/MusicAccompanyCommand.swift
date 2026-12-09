import ArgumentParser
import Foundation
import MereRunCore
import MereRunMusic

extension MagentaRT3.Role: ExpressibleByArgument {}

struct MusicAccompany: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "accompany",
        abstract: "Generate Magenta RealTime 3 accompaniment from a file or live audio.",
        discussion: """
        File input renders to a stereo 48 kHz WAV. Live mode uses the default macOS input device,
        plays accompaniment through the default output, and can capture the generated track.
        """
    )

    @Option(help: "Audio file to accompany.")
    var inputAudio: String?

    @Flag(help: "Accompany the default macOS microphone or audio interface.")
    var live = false

    @Option(name: [.customShort("m"), .long], help: "Managed MRT3 model id or local export root.")
    var model = MagentaRT3Resources.modelID

    @Option(help: "Text describing the accompaniment style.")
    var prompt: String?

    @Option(help: "Audio file to use as a style reference.")
    var styleAudio: String?

    @Option(help: "Instrument role to generate. Use auto to let the model choose.")
    var role: MagentaRT3.Role = .auto

    @Option(help: "Limit in seconds. Live mode defaults to 30 seconds.")
    var duration: Double?

    @Option(help: "Sampling temperature.")
    var temperature: Float = 1

    @Option(help: "Sampling top-k.")
    var topK = 30

    @Option(help: "MusicCoCa style guidance (-1 to 4).")
    var cfgMusiccoca: Float = 1.4

    @Option(help: "Input audio guidance (0 to 2).")
    var cfgAudio: Float = 0.6

    @Option(help: "Instrument role guidance (-1 to 4).")
    var cfgRole: Float = 3.6

    @Option(help: "Number of MusicCoCa style tokens to use (0 to 12).")
    var styleLevels = 6

    @Option(name: [.customShort("o"), .long], help: "Path for the generated accompaniment WAV.")
    var output: String?

    @Flag(inversion: .prefixedNo, help: "Play the accompaniment on the default audio output.")
    var play: Bool?

    @Flag(help: "Read role and sampling updates from stdin during live accompaniment.")
    var interactive = false

    @Flag(help: "Measure live audio timing with a short loopback tone before playback.")
    var calibrate = false

    @Flag(name: [.short, .long], help: "Suppress progress diagnostics.")
    var quiet = false

    func validate() throws {
        guard live != (inputAudio != nil) else { throw ValidationError("Specify exactly one of --input-audio and --live.") }
        guard prompt == nil || styleAudio == nil else { throw ValidationError("Use either --prompt or --style-audio.") }
        if let prompt, prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw ValidationError("--prompt must contain text.")
        }
        if let duration, !duration.isFinite || duration <= 0 {
            throw ValidationError("--duration must be finite and positive.")
        }
        guard !interactive || live else { throw ValidationError("--interactive requires --live.") }
        guard !calibrate || (live && play != false) else { throw ValidationError("--calibrate requires live playback.") }
        guard output != nil || (play ?? live) else { throw ValidationError("Specify --output or enable playback.") }
        do { try controls.validate() } catch { throw ValidationError(error.localizedDescription) }
    }

    func run() async throws {
        guard MagentaRT3.isAvailable else { throw MagentaRT3.Failure.unavailable }
        let resolution = try await ManagedModelResolver.resolveForRuntime(
            requestedModel: model, defaultModelID: MagentaRT3Resources.modelID, allowAutoDownload: false
        )
        guard resolution.spec.id == MagentaRT3Resources.modelID else {
            throw ValidationError("music accompany requires the Magenta RT3 model or a local MRT3 export root.")
        }
        let style = prompt.map(MagentaRT3.Style.text) ?? styleAudio.map { .audio(fileURL($0)) }
        let input: MagentaRT3.Input = inputAudio.map { .file(fileURL($0)) } ?? .live
        if !quiet {
            CLIStderr.write("Loading Magenta RT3.\n")
            if calibrate { CLIStderr.write("Timing calibration plays a short tone. Route the output to the selected input.\n") }
        }
        let steering = live ? MusicAccompanySteering(controls: controls) : nil
        let inputTask = interactive ? steering.map(startControlInput) : nil
        defer { inputTask?.cancel() }

        #if os(macOS)
        let signalTask = steering.map { state in
            let interrupt = InterruptSignal()
            return Task { if await interrupt.wait() { state.finish() } }
        }
        defer { signalTask?.cancel() }
        #endif

        let onStart: @Sendable () -> Void = { [quiet, interactive] in
            guard !quiet else { return }
            CLIStderr.write("Live accompaniment started. Press Ctrl-C to finish.\n")
            if interactive { CLIStderr.write(MusicAccompanySteering.help + "\n") }
        }
        let result = try await MagentaRT3.accompany(
            input, resources: MagentaRT3Resources(rootURL: resolution.url), style: style, controls: controls,
            duration: duration ?? (live ? 30 : nil), output: output.map(fileURL), play: play ?? live, calibrate: calibrate,
            liveSteering: steering.map { state in
                MagentaRT3.LiveSteering(controls: state.snapshot, shouldFinish: state.shouldFinish, onStart: onStart)
            }
        )
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        print(String(decoding: try encoder.encode(result), as: UTF8.self))
    }

    private func startControlInput(_ steering: MusicAccompanySteering) -> Task<Void, Never> {
        Task.detached {
            while !Task.isCancelled, !steering.shouldFinish(), let line = readLine() {
                do {
                    try steering.apply(line)
                } catch {
                    CLIStderr.write(error.localizedDescription + "\n")
                }
            }
        }
    }

    private var controls: MagentaRT3.Controls {
        MagentaRT3.Controls(
            role: role, temperature: temperature, topK: topK, styleGuidance: cfgMusiccoca,
            audioGuidance: cfgAudio, roleGuidance: cfgRole, styleLevels: styleLevels
        )
    }

    private func fileURL(_ path: String) -> URL {
        URL(fileURLWithPath: path).standardizedFileURL
    }
}
