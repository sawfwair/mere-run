import Foundation
import MLX

/// A request directory contains a durable language-model cursor and independently reusable acoustic windows.
public final class ACEMusicSession {
    struct TextCursor: Codable {
        enum Stage: String, Codable { case plan, score }
        let stage: Stage
        let attempt: Int
        var tokens: [Int] = []
        var randomKey: [UInt32]?

        var isValid: Bool {
            (0..<5).contains(attempt) && tokens.count <= (stage == .plan ? 1024 : 8192)
                && tokens.allSatisfy({ (0..<280845).contains($0) })
                && (randomKey == nil || randomKey?.count == 2)
        }
    }

    struct State: Codable {
        let version: Int
        let request: ACEMusicRequest
        var plan: String?
        var score: String?
        var codes: [Int] = []
        var randomKey: [UInt32]?
        var complete = false
        var retakeFrame: Int?
        var checkpointPath: String?
        var textCursor: TextCursor?
        var scoreAttempted: Bool?
    }

    public let directory: URL
    var state: State
    public var request: ACEMusicRequest { state.request }
    public var score: String? { state.score }
    public var musicFrames: Int { state.codes.count }
    public var hasCompleteMusic: Bool { state.complete }

    private init(directory: URL, state: State) {
        self.directory = directory
        self.state = state
    }

    public static func create(directory: URL, request: ACEMusicRequest) throws -> ACEMusicSession {
        try FileManager.default.createDirectory(at: directory.deletingLastPathComponent(), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        let session = ACEMusicSession(directory: directory, state: State(version: 1, request: request))
        try session.commit()
        return session
    }

    public static func open(directory: URL) throws -> ACEMusicSession {
        let state = try JSONDecoder().decode(State.self, from: Data(contentsOf: directory.appendingPathComponent("session.json")))
        guard state.version == 1, state.codes.count <= 15000, state.codes.allSatisfy({ (0..<32768).contains($0) }),
              state.randomKey?.count == 2 || state.randomKey == nil,
              state.textCursor?.isValid ?? true,
              state.plan != nil || state.codes.isEmpty, !state.complete || !state.codes.isEmpty,
              state.retakeFrame.map({ (0...state.codes.count).contains($0) }) ?? true else {
            throw ACEMusicError.invalidRequest("Invalid ACE Music session manifest.")
        }
        return ACEMusicSession(directory: directory, state: state)
    }

    func commit() throws {
        let document = try JSONEncoder().encode(state)
        try document.write(to: directory.appendingPathComponent("session.json"), options: .atomic)
    }

    func readWindow(_ frames: Range<Int>) throws -> (MLXArray, [Float])? {
        let url = windowPath(frames)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let payload = try loadArrays(url: url)
        guard let latent = payload["latent"], let pcm = payload["pcm"],
              latent.shape == [frames.count, 128], latent.dtype == .float32,
              pcm.shape == [frames.count * ACEMusicDecoder.samplesPerFrame * 2], pcm.dtype == .float32,
              all(isFinite(latent)).item(Bool.self), all(isFinite(pcm)).item(Bool.self) else {
            throw ACEMusicError.invalidRequest("Invalid saved ACE Music render window.")
        }
        return (latent, pcm.asArray(Float.self))
    }

    func saveWindow(_ frames: Range<Int>, latent: MLXArray, pcm: [Float]) throws {
        try Self.writeArrays(["latent": latent, "pcm": MLXArray(pcm)], to: windowPath(frames))
    }

    private static func writeArrays(_ arrays: [String: MLXArray], to url: URL) throws {
        let pending = url.deletingLastPathComponent().appendingPathComponent(".\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: pending) }
        try save(arrays: arrays, url: pending)
        try FileManager.default.moveItem(at: pending, to: url)
    }

    public static func retake(
        from original: ACEMusicSession, to directory: URL, at seconds: Double, seed: UInt64
    ) throws -> ACEMusicSession {
        guard original.state.complete, seconds.isFinite, seconds >= 0,
              seconds < Double(original.state.codes.count) / 25 else {
            throw ACEMusicError.invalidRequest("Retake must start inside a completed ACE Music session.")
        }
        let cut = Int(seconds * 25)
        let request = try ACEMusicRequest(
            caption: original.request.caption, lyrics: original.request.lyrics, duration: original.request.duration,
            seed: seed, options: original.request.options
        )
        let overlap = ACEMusicGeneration.overlapFrames
        let source = try original.readAudioFile(name: "render.safetensors", frames: original.musicFrames)

        let session = try create(directory: directory, request: request)
        session.state.checkpointPath = original.state.checkpointPath
        session.state.plan = original.state.plan
        session.state.score = original.score
        session.state.scoreAttempted = original.state.scoreAttempted
        session.state.codes = Array(original.state.codes.prefix(cut))
        session.state.retakeFrame = cut
        try writeArrays([
            "pcm": source.pcm[0..<min(source.pcm.size, (cut + overlap) * ACEMusicTimeline.samplesPerFrame)],
            "latent": source.latents[0..<cut, 0...],
        ], to: directory.appendingPathComponent("retake.safetensors"))
        try session.commit()
        return session
    }

    func retakeAudio() throws -> (latents: MLXArray, pcm: [Float])? {
        guard let cut = state.retakeFrame else { return nil }
        let payload = try readAudioFile(name: "retake.safetensors", frames: cut)
        return (payload.latents, payload.pcm.asArray(Float.self))
    }

    func finishAudio(_ timeline: ACEMusicTimeline) throws {
        let url = directory.appendingPathComponent("render.safetensors")
        if !FileManager.default.fileExists(atPath: url.path) {
            try Self.writeArrays(["latent": timeline.latents, "pcm": MLXArray(timeline.samples)], to: url)
        }
    }

    private func readAudioFile(name: String, frames: Int) throws -> (latents: MLXArray, pcm: MLXArray) {
        let payload = try loadArrays(url: directory.appendingPathComponent(name))
        guard let latent = payload["latent"], let pcm = payload["pcm"],
              latent.shape == [frames, 128], latent.dtype == .float32, pcm.ndim == 1,
              pcm.dtype == .float32, pcm.size.isMultiple(of: 2), pcm.size >= frames * ACEMusicTimeline.samplesPerFrame,
              all(isFinite(latent)).item(Bool.self), all(isFinite(pcm)).item(Bool.self) else {
            throw ACEMusicError.invalidRequest("Invalid saved ACE Music acoustic state.")
        }
        return (latent, pcm)
    }

    private func windowPath(_ frames: Range<Int>) -> URL {
        directory.appendingPathComponent("window-\(frames.lowerBound)-\(frames.upperBound).safetensors")
    }
}

/// A caller can pause a live operation without terminating its model process.
public final class ACEMusicControl: @unchecked Sendable {
    private let lock = NSLock()
    private var paused = false

    private let pauseFile: URL?

    public init(pauseFile: URL? = nil) { self.pauseFile = pauseFile }

    public func pause() { lock.withLock { paused = true } }
    public func resume() { lock.withLock { paused = false } }

    func check() throws {
        try Task.checkCancellation()
        if lock.withLock({ paused }) || pauseFile.map({ FileManager.default.fileExists(atPath: $0.path) }) == true { throw ACEMusicError.paused }
    }
}
