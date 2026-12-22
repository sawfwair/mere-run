import Foundation
import MereRunCore

#if canImport(Darwin)
import Darwin
#endif

public struct MagentaRT2RenderRequest: Hashable, Sendable {
    public let prompt: String
    public let resources: MagentaRT2Resources
    public let durationSeconds: Float
    public let controls: MagentaRT2Controls

    public init(
        prompt: String,
        resources: MagentaRT2Resources,
        durationSeconds: Float,
        controls: MagentaRT2Controls = MagentaRT2Controls()
    ) {
        self.prompt = prompt
        self.resources = resources
        self.durationSeconds = durationSeconds
        self.controls = controls
    }
}

public enum MagentaRT2LiveNoteEvent: Hashable, Sendable {
    case on(Int32)
    case off(Int32)
}

public struct MagentaRT2LiveControlSnapshot: Sendable {
    public let prompt: String?
    public let controls: MagentaRT2Controls?
    public let noteEvents: [MagentaRT2LiveNoteEvent]
    public let noteOn: [Int32]
    public let noteOff: [Int32]
    public let onsetMode: Int32?
    public let resetState: Bool
    public let shouldStop: Bool

    public init(
        prompt: String? = nil,
        controls: MagentaRT2Controls? = nil,
        noteEvents: [MagentaRT2LiveNoteEvent]? = nil,
        noteOn: [Int32] = [],
        noteOff: [Int32] = [],
        onsetMode: Int32? = nil,
        resetState: Bool = false,
        shouldStop: Bool = false
    ) {
        self.prompt = prompt
        self.controls = controls
        self.noteEvents = noteEvents ?? noteOff.map(MagentaRT2LiveNoteEvent.off) + noteOn.map(MagentaRT2LiveNoteEvent.on)
        self.noteOn = noteOn
        self.noteOff = noteOff
        self.onsetMode = onsetMode
        self.resetState = resetState
        self.shouldStop = shouldStop
    }
}

public enum MagentaRT2Renderer {
    public static func render(
        _ request: MagentaRT2RenderRequest,
        progress: (@Sendable (Int, Int) -> Void)? = nil
    ) async throws -> [Float] {
        guard request.durationSeconds > 0 else {
            throw MagentaRT2Error.invalidDuration(request.durationSeconds)
        }
        let missing = request.resources.validate()
        guard missing.isEmpty else {
            throw MagentaRT2Error.missingAssets(missing)
        }

        let frameCount = max(1, Int((request.durationSeconds * Float(MagentaRT2Resources.frameRate)).rounded(.up)))
        return try await renderFrames(request: request, frameCount: frameCount) { frameIndex, frame in
            progress?(frameIndex, frameCount)
            return frame.interleavedStereo
        }
    }

    public static func renderFrameStream(
        _ request: MagentaRT2RenderRequest,
        frameCount: Int,
        liveControls: (@Sendable (Int) throws -> MagentaRT2LiveControlSnapshot?)? = nil,
        onFrame: @escaping @Sendable (Int, MagentaRT2Frame) throws -> Void
    ) async throws {
        guard request.durationSeconds > 0 else {
            throw MagentaRT2Error.invalidDuration(request.durationSeconds)
        }
        let missing = request.resources.validate()
        guard missing.isEmpty else {
            throw MagentaRT2Error.missingAssets(missing)
        }
        _ = try await renderFrames(
            request: request,
            frameCount: max(1, frameCount),
            liveControls: liveControls
        ) { frameIndex, frame in
            try onFrame(frameIndex, frame)
            return []
        }
    }

    private static func renderFrames(
        request: MagentaRT2RenderRequest,
        frameCount: Int,
        liveControls: (@Sendable (Int) throws -> MagentaRT2LiveControlSnapshot?)? = nil,
        consumeFrame: @escaping @Sendable (Int, MagentaRT2Frame) throws -> [Float]
    ) async throws -> [Float] {
        #if os(macOS) && arch(arm64)
        return try await Task.detached(priority: .userInitiated) {
            let native = try MagentaRT2Native(modelID: request.resources.modelID)
            return try withSuppressedNativeStdout {
                guard let engine = native.create() else {
                    throw MagentaRT2Error.engineInitializationFailed(request.resources.resourcesURL.path)
                }
                defer { native.destroy(engine) }

                guard native.initAssets(engine, request.resources.resourcesURL.path, "musiccoca") else {
                    throw MagentaRT2Error.engineInitializationFailed(request.resources.resourcesURL.path)
                }
                guard native.loadModel(engine, request.resources.modelURL.path) else {
                    throw MagentaRT2Error.modelLoadFailed(request.resources.modelURL.path)
                }

                applyControls(request.controls, to: engine, native: native)
                if request.controls.prefillSilence {
                    let frames = max(1, Int32(request.controls.prefillDurationSeconds * Float(MagentaRT2Resources.frameRate)))
                    guard native.prefillSilence(engine, frames) else {
                        throw MagentaRT2Error.engineInitializationFailed("silent prefill")
                    }
                }
                native.resetState(engine)
                native.setTextPrompt(engine, request.prompt)
                try waitForPrompt(engine, native: native)

                var rendered: [Float] = []
                rendered.reserveCapacity(frameCount * MagentaRT2Resources.frameSamples * MagentaRT2Resources.channels)
                var left = [Float](repeating: 0, count: MagentaRT2Resources.frameSamples)
                var right = [Float](repeating: 0, count: MagentaRT2Resources.frameSamples)
                for frameIndex in 0..<frameCount {
                    try Task.checkCancellation()
                    if let snapshot = try liveControls?(frameIndex) {
                        if snapshot.shouldStop {
                            throw CancellationError()
                        }
                        if let controls = snapshot.controls {
                            applyControls(controls, to: engine, native: native)
                        }
                        if let onsetMode = snapshot.onsetMode {
                            native.setOnsetMode(engine, onsetMode)
                        }
                        for event in snapshot.noteEvents {
                            switch event {
                            case .on(let note):
                                native.setNoteOn(engine, note)
                            case .off(let note):
                                native.setNoteOff(engine, note)
                            }
                        }
                        if snapshot.resetState {
                            native.resetState(engine)
                        }
                        if let prompt = snapshot.prompt {
                            // The wait is mandatory: overlapping
                            // mrt2_engine_generate_frame with the engine's
                            // asynchronous prompt encode segfaults (verified
                            // via MagentaRT2PromptSwapTests against the live
                            // engine), so a mid-session swap stalls the
                            // render loop for the encode. The engine's
                            // mrt2_runner_* API with its buffered audio ring
                            // is the path to stall-free swaps.
                            native.setTextPrompt(engine, prompt)
                            try waitForPrompt(engine, native: native)
                        }
                    }
                    let didGenerate = left.withUnsafeMutableBufferPointer { leftBuffer in
                        right.withUnsafeMutableBufferPointer { rightBuffer in
                            native.generateFrame(
                                engine,
                                leftBuffer.baseAddress,
                                rightBuffer.baseAddress,
                                Int32(MagentaRT2Resources.frameSamples)
                            )
                        }
                    }
                    guard didGenerate else {
                        throw MagentaRT2Error.generationFailed(frame: frameIndex)
                    }
                    let frame = MagentaRT2Frame(left: left, right: right)
                    rendered.append(contentsOf: try consumeFrame(frameIndex, frame))
                }
                return rendered
            }
        }.value
        #else
        _ = request
        _ = frameCount
        _ = consumeFrame
        throw MagentaRT2Error.unsupportedRuntime
        #endif
    }

    #if os(macOS) && arch(arm64)
    private static let nativeStdoutLock = NSLock()

    private static func applyControls(_ controls: MagentaRT2Controls, to engine: OpaquePointer, native: MagentaRT2Native) {
        native.setMusicCoCaTokenCount(engine, controls.styleConditioning.musicCoCaTokenCount)
        native.setTemperature(engine, controls.temperature)
        native.setTopK(engine, controls.topK)
        native.setCFGMusicCoCa(engine, controls.cfgMusicCoCa)
        native.setCFGNotes(engine, controls.cfgNotes)
        native.setCFGDrums(engine, controls.cfgDrums)
        native.setDrumless(engine, controls.drumless)
        native.setUnmaskWidth(engine, controls.unmaskWidth)
        native.setSeedRotation(engine, controls.seedRotation)
    }

    private static func waitForPrompt(_ engine: OpaquePointer, native: MagentaRT2Native) throws {
        let deadline = Date().addingTimeInterval(30)
        while native.textEncoderStatus(engine) == 1 || native.quantizerStatus(engine) == 1 {
            if Date() > deadline {
                throw MagentaRT2Error.promptEncodingFailed
            }
            Thread.sleep(forTimeInterval: 0.001)
        }
        guard native.textEncoderStatus(engine) != 3,
              native.quantizerStatus(engine) != 3 else {
            throw MagentaRT2Error.promptEncodingFailed
        }
    }

    private static func withSuppressedNativeStdout<T>(_ body: () throws -> T) rethrows -> T {
        #if canImport(Darwin)
        nativeStdoutLock.lock()
        defer { nativeStdoutLock.unlock() }

        fflush(stdout)
        let savedStdout = dup(STDOUT_FILENO)
        guard savedStdout >= 0 else {
            return try body()
        }

        let devNull = open("/dev/null", O_WRONLY)
        guard devNull >= 0 else {
            close(savedStdout)
            return try body()
        }

        dup2(devNull, STDOUT_FILENO)
        close(devNull)
        defer {
            fflush(stdout)
            dup2(savedStdout, STDOUT_FILENO)
            close(savedStdout)
        }

        return try body()
        #else
        return try body()
        #endif
    }
    #endif
}
