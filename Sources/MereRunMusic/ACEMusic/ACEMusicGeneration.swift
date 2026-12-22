import AudioCore
import Foundation
import MereRunExecution
import MLX
@preconcurrency import Tokenizers

/// Native ACE Music V1 Flash generation from a local checkpoint snapshot.
public struct ACEMusicGeneration: Sendable {
    public enum Progress: Sendable {
        case languageModel
        case draft(accepted: Int, proposed: Int)
        case render(window: Int, total: Int)
    }

    public let directory: URL

    public init(directory: URL) { self.directory = directory }

    public func generate(
        _ request: ACEMusicRequest, progress: @escaping @Sendable (Progress) -> Void = { _ in }
    ) async throws -> AudioWaveform {
        try await generate(request, sessionDirectory: nil, resume: false, control: ACEMusicControl(),
                           live: false, progress: progress) { _ in }
    }

    public func score(
        for request: ACEMusicRequest, control: ACEMusicControl = ACEMusicControl(),
        progress: @escaping @Sendable (Progress) -> Void = { _ in }
    ) async throws -> String {
        progress(.languageModel)
        let lm = try await languageModel()
        let prepared = try lm.prepare(request, control: control) { progress(.draft(accepted: $0, proposed: $1)) }
        guard let score = prepared.score else { throw ACEMusicError.generationFailed("The planner emitted no complete ABC measures.") }
        return score
    }

    /// Emits only PCM that a later acoustic window cannot change.
    public func generate(
        _ request: ACEMusicRequest, sessionDirectory: URL?, resume: Bool, control: ACEMusicControl,
        live: Bool, progress: @escaping @Sendable (Progress) -> Void = { _ in },
        onAudio: @escaping @Sendable ([Float]) throws -> Void
    ) async throws -> AudioWaveform {
        try validateFiles()
        if let sessionDirectory, !resume { _ = try ACEMusicSession.create(directory: sessionDirectory, request: request) }
        let lease = try sessionDirectory.map { directory in
            guard let lease = try RunDirectoryLease.acquire(in: directory, filename: ".ace-run.lock") else {
                throw ACEMusicError.invalidRequest("The ACE Music session already has a writer.")
            }
            return lease
        }
        defer { lease?.release() }
        let session = try sessionDirectory.map(ACEMusicSession.open(directory:))
        let checkpointPath = directory.resolvingSymlinksInPath().path
        if let session {
            guard session.state.checkpointPath == nil || session.state.checkpointPath == checkpointPath else {
                throw ACEMusicError.invalidRequest("Resume or retake requires the checkpoint used for the saved session.")
            }
            session.state.checkpointPath = checkpointPath
            try session.commit()
        }
        guard session?.request == request || session == nil else {
            throw ACEMusicError.invalidRequest("Resume uses the request saved with the session.")
        }
        let ditDirectory = directory.appendingPathComponent("dit")
        let tokenizer = try await AutoTokenizer.from(modelFolder: ditDirectory.appendingPathComponent("tokenizer"))
        var codes = session?.state.codes ?? []
        let render = try RenderRun(
            root: directory, tokenizer: tokenizer, request: request, session: session, control: control,
            progress: progress, onAudio: onAudio
        )
        do {
            if session?.hasCompleteMusic == true, let session, let text = session.state.plan,
               let prepared = ACEMusicPlan(generated: text, request: request) {
                try render.advance(plan: prepared, codes: codes, closed: true)
            } else {
                progress(.languageModel)
                let finalPlan: ACEMusicPlan
                do {
                    let lm = try await languageModel()
                    let prepared = try lm.prepare(request, session: session, control: control) {
                        progress(.draft(accepted: $0, proposed: $1))
                    }
                    if live { try render.advance(plan: prepared.plan, codes: codes, closed: false) }
                    try lm.writeMusic(
                        prepared, codes: codes, randomKey: session?.state.randomKey, control: control,
                        onDraft: { progress(.draft(accepted: $0, proposed: $1)) }
                    ) { token, key in
                        codes.append(token)
                        if let session {
                            session.state.codes.append(token)
                            session.state.randomKey = key
                            if codes.count.isMultiple(of: 32) { try session.commit() }
                        }
                        if live { try render.advance(plan: prepared.plan, codes: codes, closed: false) }
                    }
                    session?.state.complete = true
                    try session?.commit()
                    finalPlan = prepared.plan
                }
                if !live { Memory.clearCache() }
                try render.advance(plan: finalPlan, codes: codes, closed: true)
            }
            return try render.finish()
        } catch {
            try session?.commit()
            throw error
        }
    }

    private func languageModel() async throws -> ACEMusicLanguageModel {
        let lm = directory.appendingPathComponent("lm")
        let tokenizer = try await AutoTokenizer.from(modelFolder: lm)
        return try ACEMusicLanguageModel(directory: lm, tokenizer: tokenizer)
    }

    static let overlapFrames = 256
    static let windowSize = 768

    static func windows(frames: Int) -> [Range<Int>] {
        var result: [Range<Int>] = []
        var start = 0
        while start < frames {
            let end = min(start + windowSize, frames)
            result.append(start..<end)
            if end == frames { break }
            start = end - overlapFrames
        }
        return result
    }

    static func merge(_ pcm: [Float], into samples: inout [Float], start: Int) {
        let shared = samples.count - start
        let sharedFrames = shared / 2
        for frame in 0..<sharedFrames {
            let blend = sharedFrames > 1 ? Float(frame) / Float(sharedFrames - 1) : 0
            for channel in 0..<2 {
                let index = frame * 2 + channel
                samples[start + index] = (1 - blend) * samples[start + index] + blend * pcm[index]
            }
        }
        samples.append(contentsOf: pcm.dropFirst(shared))
    }

    public func validateFiles() throws {
        let paths = [
            "lm/config.json", "lm/model.safetensors", "lm/tokenizer.json", "lm/tokenizer_config.json",
            "lm/loop/config.json", "lm/loop/weights.safetensors",
            "dit/config.json", "dit/weights.safetensors", "dit/tokenizer/tokenizer.json", "dit/tokenizer/tokenizer_config.json",
            "decoder/config.json", "decoder/weights.safetensors",
        ]
        let missing = paths.filter { !FileManager.default.isReadableFile(atPath: directory.appendingPathComponent($0).path) }
        guard missing.isEmpty else {
            throw ACEMusicError.invalidCheckpoint("Missing checkpoint files in \(directory.path): \(missing.joined(separator: ", ")).")
        }
    }
}

private final class RenderRun {
    private struct Acoustic {
        let renderer: ACEMusicDiT
        let condition: ACEMusicDiT.Condition
        let decoder: ACEMusicDecoder
    }

    private let root: URL
    private let tokenizer: any Tokenizer
    private let request: ACEMusicRequest
    private let session: ACEMusicSession?
    private let control: ACEMusicControl
    private let progress: @Sendable (ACEMusicGeneration.Progress) -> Void
    private let onAudio: @Sendable ([Float]) throws -> Void
    private let retake: (cut: Int, pcm: [Float])?
    private var acoustic: Acoustic?
    private var timeline = ACEMusicTimeline()
    private var rendered = 0
    private var windows = 0

    init(
        root: URL, tokenizer: any Tokenizer, request: ACEMusicRequest, session: ACEMusicSession?, control: ACEMusicControl,
        progress: @escaping @Sendable (ACEMusicGeneration.Progress) -> Void, onAudio: @escaping @Sendable ([Float]) throws -> Void
    ) throws {
        self.root = root
        self.tokenizer = tokenizer
        self.request = request
        self.session = session
        self.control = control
        self.progress = progress
        self.onAudio = onAudio
        if let session, let cut = session.state.retakeFrame, let source = try session.retakeAudio() {
            retake = (cut, source.pcm)
            timeline.seed(latent: source.latents, pcm: source.pcm, frames: cut)
            rendered = cut
        } else { retake = nil }
    }

    func advance(plan: ACEMusicPlan, codes: [Int], closed: Bool) throws {
        let overlap = ACEMusicGeneration.overlapFrames
        let size = ACEMusicGeneration.windowSize
        while rendered < codes.count {
            let start = max(0, rendered - overlap)
            guard closed || codes.count >= start + size else { return }
            try control.check()
            let end = min(start + size, codes.count)
            let frames = start..<end
            windows += 1
            let total = closed ? windows + (max(0, codes.count - end) + (size - overlap) - 1) / (size - overlap) : 0
            progress(.render(window: windows, total: total))
            let firstRetake = retake != nil && windows == 1
            let result: (MLXArray, [Float])
            if let saved = try session?.readWindow(frames) {
                result = saved
            } else {
                let model = try models(for: plan)
                let reference = timeline.latents[start..<rendered, 0...]
                let latents = try model.renderer.render(
                    codes[frames], condition: model.condition, reference: reference, seed: request.seed,
                    options: request.options, lockedReference: firstRetake
                )
                eval(latents)
                let pcm = try model.decoder.pcm(latents)
                try session?.commit()
                try session?.saveWindow(frames, latent: latents, pcm: pcm)
                result = (latents, pcm)
            }
            timeline.accept(frames: frames, latent: result.0, pcm: result.1)
            if firstRetake, let retake { timeline.retainRetakeAudio(retake.pcm, cut: retake.cut) }
            rendered = end
            if Memory.cacheMemory > 512 * 1024 * 1024 { Memory.clearCache() }
            try timeline.emit(through: max(retake?.cut ?? 0, end - overlap), onAudio: onAudio)
        }
    }

    func finish() throws -> AudioWaveform {
        try control.check()
        try timeline.emit(through: rendered, onAudio: onAudio)
        try session?.finishAudio(timeline)
        return try AudioWaveform(interleaved: timeline.samples, channels: 2, sampleRate: ACEMusicDecoder.sampleRate)
    }

    private func models(for plan: ACEMusicPlan) throws -> Acoustic {
        if let acoustic { return acoustic }
        let renderer = try ACEMusicDiT(directory: root.appendingPathComponent("dit"))
        let condition = try renderer.condition(plan, tokenizer: tokenizer)
        let decoder = try ACEMusicDecoder(directory: root.appendingPathComponent("decoder"))
        let loaded = Acoustic(renderer: renderer, condition: condition, decoder: decoder)
        acoustic = loaded
        return loaded
    }
}
