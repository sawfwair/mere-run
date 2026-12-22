import ArgumentParser
import AudioFishRealtimeModel
import Foundation
import MediaIO
import MereRunCore

struct SpeechRealtime: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "realtime",
        abstract: "Detect speech turns or answer spoken questions with Fish Realtime1-Mini."
    )

    @Option(name: [.customShort("m"), .long], help: "Installed ATD or Thinker model ID or local directory.")
    var model = ManagedModelID.fishRealtimeATD.rawValue

    @Option(help: "Recording to decode as 16 kHz mono audio.")
    var input: String?

    @Flag(help: "Stream macOS microphone turns, or answer them with Thinker and --atd-model.")
    var live = false

    @Flag(help: "Load once and read independent JSON recording requests from stdin until EOF.")
    var resident = false

    @Flag(help: "Replay recordings in real time with concurrent ATD and Thinker.")
    var paced = false

    @Option(help: "Directory to create or reuse a verified Q4 expert cache (about 18 GB).")
    var expertCache: String?

    @Flag(help: "Tell ATD that assistant playback is active throughout the input.")
    var playing = false

    @Option(help: "Split a recording at committed turns before running Thinker. Supply an ATD ID or path.")
    var atdModel: String?

    @Option(help: "System instruction for Thinker.")
    var system: String?

    @Option(help: "Maximum generated tokens per reply, including reasoning. Defaults to 1024.")
    var maxTokens: Int?

    @Option(help: "Thinker sampling temperature. Defaults to 0.6. Use zero for greedy decoding.")
    var temperature: Float?

    func validate() throws {
        guard [live, resident, input != nil].filter({ $0 }).count == 1 else {
            throw ValidationError("Choose exactly one of --input, --live and --resident.")
        }
        if paced && (live || atdModel == nil) { throw ValidationError("--paced requires a recording and --atd-model.") }
        if let name = atdModel, let spec = ManagedModelCatalog.spec(for: name), spec.validationKind != .fishRealtimeATD {
            throw ValidationError("--atd-model requires ATD.")
        }
        if let expertCache, expertCache.isEmpty { throw ValidationError("Specify an expert cache directory.") }
        if let maxTokens, !(1..<262144).contains(maxTokens) { throw ValidationError("Invalid --max-tokens.") }
        if let temperature, !temperature.isFinite || temperature < 0 {
            throw ValidationError("--temperature must be finite and nonnegative.")
        }
        #if !os(macOS)
        if live { throw ValidationError("--live requires macOS.") }
        #endif
        if let spec = ManagedModelCatalog.spec(for: model) {
            switch spec.validationKind {
            case .fishRealtimeATD: try validateOptions(.atd)
            case .fishRealtimeThinker: try validateOptions(.thinker)
            default: throw ValidationError("Select a Fish Realtime1-Mini ATD or Thinker model.")
            }
        }
    }

    private func validateOptions(_ component: FishComponent) throws {
        if component == .atd, system != nil || atdModel != nil || maxTokens != nil || temperature != nil || expertCache != nil {
            throw ValidationError("--system, --atd-model, --max-tokens, --expert-cache and --temperature require Thinker.")
        }
        if component == .thinker, playing || (live && atdModel == nil) {
            throw ValidationError("Thinker live input requires --atd-model. Only ATD accepts --playing.")
        }
    }

    func url(_ path: String) -> URL {
        URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
    }

    func directory(_ name: String) throws -> URL {
        guard let spec = ManagedModelCatalog.spec(for: name) else { return url(name) }
        switch spec.validationKind {
        case .fishRealtimeATD: return try ModelResolver().resolve(.fishRealtimeATD).rootURL
        case .fishRealtimeThinker: return try ModelResolver().resolve(.fishRealtimeThinker).rootURL
        default: throw ValidationError("Expected a Fish Realtime1-Mini checkpoint.")
        }
    }

    func run() async throws {
        let root = try directory(model)
        let component = try FishComponent.identify(root)
        try validateOptions(component)
        let pcm = try input.map { try MediaAudioIO.decode(url($0), targetSampleRate: 16000, channels: 1).samples }
        if let pcm, pcm.isEmpty { throw ValidationError("Empty recording.") }
        try MLXBundleSupport.ensureAvailable(quiet: false)
        if resident || paced || (live && component == .thinker) {
            try await runSession(root: root, component: component, pcm: pcm)
        } else if let pcm {
            if component == .atd {
                try detect(pcm, detector: FishTurnDetector(root: root)) { try emit($0) }
            } else {
                let ranges = try turnRanges(pcm)
                let thinker = try await FishThinker(root: root, expertCache: expertCache.map(url))
                for range in ranges {
                    try Task.checkCancellation()
                    try emit(thinker.reply(to: Array(pcm[range]), system: system,
                                           maxTokens: maxTokens ?? 1024, temperature: temperature ?? 0.6))
                }
            }
        } else {
            #if os(macOS)
            try await listen(root: root)
            #endif
        }
    }

    func emit(_ result: some Encodable) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        var line = try encoder.encode(result)
        line.append(10)
        try FileHandle.standardOutput.write(contentsOf: line)
    }

    func detect(_ pcm: [Float], detector: FishTurnDetector, receive: (FishTurn) throws -> Void) throws {
        let window = FishTurnDetector.window
        guard pcm.count >= window else { throw ValidationError("ATD needs at least 335 ms of input.") }
        for i in stride(from: 0, through: pcm.count - window, by: FishTurnDetector.stride) {
            try Task.checkCancellation()
            try receive(detector.step(Array(pcm[i..<(i + window)]), playing: playing))
        }
    }

    private func turnRanges(_ pcm: [Float]) throws -> [Range<Int>] {
        guard let atdModel else { return [pcm.indices] }
        var ranges = [Range<Int>]()
        var start = 0
        try detect(pcm, detector: FishTurnDetector(root: directory(atdModel))) { turn in
            if turn.committed {
                let end = (turn.chunk + 1) * FishTurnDetector.stride
                ranges.append(start..<end)
                start = end
            }
        }
        guard !ranges.isEmpty else { throw ValidationError("ATD detected no committed turns.") }
        return ranges
    }

    #if os(macOS)
    private func listen(root: URL) async throws {
        guard await MicrophoneCapture.requestPermission() else {
            throw ValidationError("Enable microphone access in System Settings > Privacy & Security > Microphone.")
        }
        let detector = try FishTurnDetector(root: root)
        let capture = try MicrophoneCapture(deviceUID: nil, bufferingPolicy: .bufferingOldest(128))
        let stop = InterruptSignal()
        try capture.start()
        let interrupt = Task {
            let interrupted = await stop.wait()
            if interrupted { capture.stop() }
            return interrupted
        }
        defer { capture.stop(); interrupt.cancel() }
        CLIStderr.write("Listening for turns. Press Ctrl-C to stop.\n")
        var pending = [Float]()
        for await samples in capture.samples {
            try Task.checkCancellation()
            pending += samples
            while !capture.isStopped, pending.count >= FishTurnDetector.window {
                try emit(detector.step(Array(pending.prefix(FishTurnDetector.window)), playing: playing))
                pending.removeFirst(FishTurnDetector.stride)
            }
        }
        interrupt.cancel()
        guard await interrupt.value else { throw ValidationError("Microphone stopped or inference fell behind.") }
    }
    #endif
}
