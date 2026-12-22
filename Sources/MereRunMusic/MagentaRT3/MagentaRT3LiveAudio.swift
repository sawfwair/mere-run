#if os(macOS) && arch(arm64)
import AVFoundation
import Darwin
import Foundation

final class MagentaRT3LiveAudio: @unchecked Sendable {
    struct InputFrame {
        let samples: [Float]
        let capturedThrough: Double
        let deviceCapturedThrough: Double?
        let deliveredAt: Double
    }

    private let engine = AVAudioEngine()
    private let player: AVAudioPlayerNode?
    private let format: AVAudioFormat
    private let capture: Bool
    private let condition = NSCondition()
    private var inputQueue: MagentaRT3InputQueue?
    private var converter: AVAudioConverter?
    private var observer: NSObjectProtocol?
    private var tapInstalled = false
    private var available: [Float] = []
    private var arrivals: [(end: Int, time: Double, deviceTime: Double?)] = []
    private var receivedFrames = 0
    private var acceptingInput = true
    private var queuedFrames = 0
    private var scheduledFrames: AVAudioFramePosition = 0
    private var startTime: Double?
    private var started = false
    private var playoutCompletionMilliseconds: [Double] = []
    private(set) var playoutMisses = 0
    private(set) var roundTrip: Double?
    private var failure: MagentaRT3.Failure?
    private let maximumInputSamples = MagentaRT3.frameSamples * MagentaRT3.channels * 8

    init(capture: Bool, play: Bool) throws {
        guard let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: Double(MagentaRT3.sampleRate),
            channels: UInt32(MagentaRT3.channels), interleaved: false
        ) else { throw MagentaRT3.Failure.invalid("Cannot create a stereo audio format.") }
        self.format = format
        self.capture = capture
        player = play ? AVAudioPlayerNode() : nil
        if let player {
            engine.attach(player)
            engine.connect(player, to: engine.mainMixerNode, format: format)
        }
        if capture {
            let input = engine.inputNode
            let source = input.outputFormat(forBus: 0)
            guard source.sampleRate > 0, source.channelCount > 0 else {
                throw MagentaRT3.Failure.invalid("Cannot open the default audio input.")
            }
            let canCopyInput = source.sampleRate == format.sampleRate && source.commonFormat == .pcmFormatFloat32
                && !source.isInterleaved && source.channelCount <= format.channelCount
            if !canCopyInput {
                guard let converter = AVAudioConverter(from: source, to: format) else {
                    throw MagentaRT3.Failure.invalid("Cannot open the default audio input.")
                }
                if source.channelCount == 1 { converter.channelMap = [0, 0] }
                self.converter = converter
            }
            if canCopyInput {
                installSink(for: input, format: source)
            } else {
                available.reserveCapacity(maximumInputSamples)
                input.installTap(onBus: 0, bufferSize: 512, format: source) { [weak self] buffer, time in
                    self?.receive(buffer, time: time)
                }
                tapInstalled = true
            }
        }
        observer = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil
        ) { [weak self] _ in
            self?.fail("The system audio device changed during accompaniment.")
        }
        do {
            engine.prepare()
            try engine.start()
            if capture, play {
                roundTrip = engine.inputNode.presentationLatency + engine.outputNode.presentationLatency
            } else {
                player?.play()
            }
        } catch {
            stop()
            throw error
        }
    }

    func stop() {
        if let observer { NotificationCenter.default.removeObserver(observer) }
        if tapInstalled { engine.inputNode.removeTap(onBus: 0) }
        player?.stop()
        engine.stop()
    }

    func next(frames: Int, cancellation: MagentaRT3Cancellation) throws -> InputFrame {
        condition.lock()
        defer { condition.unlock() }
        if let inputQueue {
            try wait(cancellation: cancellation, pollInterval: 0.001) {
                inputQueue.availableFrames >= frames || inputQueue.overflowed
            }
            guard !inputQueue.overflowed else { throw Self.inputOverrun }
            let input = inputQueue.read(frames: frames)
            return InputFrame(
                samples: input.samples, capturedThrough: AVAudioTime.seconds(forHostTime: input.capturedThrough),
                deviceCapturedThrough: input.deviceCapturedThrough.map(AVAudioTime.seconds(forHostTime:)),
                deliveredAt: AVAudioTime.seconds(forHostTime: input.deliveredAt)
            )
        }
        let count = frames * MagentaRT3.channels
        try wait(cancellation: cancellation) { available.count >= count }
        let end = receivedFrames - (available.count - count) / MagentaRT3.channels
        while arrivals[0].end < end { arrivals.removeFirst() }
        let arrival = arrivals[0]
        if arrival.end == end { arrivals.removeFirst() }
        let samples = Array(available.prefix(count))
        available.removeFirst(count)
        let remaining = Double(arrival.end - end) / format.sampleRate
        return InputFrame(
            samples: samples, capturedThrough: arrival.time - remaining,
            deviceCapturedThrough: arrival.deviceTime.map { $0 - remaining }, deliveredAt: arrival.time
        )
    }

    func enqueue(
        _ samples: [Float], capturedThrough: Double?, deviceCapturedThrough: Double?, cancellation: MagentaRT3Cancellation
    ) throws {
        guard let player, !samples.isEmpty else { return }
        let buffer = try makePlaybackBuffer(samples)
        let frames = Int(buffer.frameLength)
        let capacity = capture ? MagentaRT3PlaybackTiming.primeFrames : 3 * MagentaRT3.frameSamples
        condition.lock()
        do { try wait(cancellation: cancellation) { queuedFrames < capacity } } catch {
            condition.unlock()
            throw error
        }
        queuedFrames += frames
        condition.unlock()

        if capture, let time = player.lastRenderTime.flatMap(player.playerTime(forNodeTime:)), started,
           time.sampleTime > scheduledFrames {
            playoutMisses += 1
            scheduledFrames = time.sampleTime
        }
        scheduledFrames += AVAudioFramePosition(frames)
        player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            guard let self else { return }
            let completed = Self.now
            self.condition.lock()
            if let deviceCapturedThrough {
                self.playoutCompletionMilliseconds.append((completed - deviceCapturedThrough) * 1_000)
            }
            self.queuedFrames -= frames
            self.condition.broadcast()
            self.condition.unlock()
        }
        if let capturedThrough, let roundTrip, startTime == nil {
            startTime = MagentaRT3PlaybackTiming(roundTrip: roundTrip).startTime(capturedThrough: capturedThrough)
        }
        startPlaybackIfReady(finishing: false)
    }

    func calibrate(cancellation: MagentaRT3Cancellation) throws {
        guard let player else { return }
        let pulse = MagentaRT3CalibrationSignal.pulse
        let buffer = try makePlaybackBuffer(pulse.flatMap { [$0, $0] })
        resetInput(accepting: true)
        let playAt = Self.now + 0.10
        player.scheduleBuffer(buffer)
        player.play(at: AVAudioTime(hostTime: AVAudioTime.hostTime(forSeconds: playAt)))
        defer {
            player.stop()
            resetInput(accepting: true)
        }

        let block = 480
        let blocks = 48
        var samples: [Float] = []
        samples.reserveCapacity(block * blocks)
        var times: [Double] = []
        for _ in 0..<blocks {
            let input = try next(frames: block, cancellation: cancellation)
            times.append(input.capturedThrough)
            for index in stride(from: 0, to: input.samples.count, by: MagentaRT3.channels) {
                samples.append((input.samples[index] + input.samples[index + 1]) * 0.5)
            }
        }
        resetInput(accepting: false)
        guard let offset = MagentaRT3CalibrationSignal.detect(in: samples) else {
            throw MagentaRT3.Failure.invalid("Could not hear the timing probe. Route the output to the selected input and retry.")
        }
        let arrival = times[offset / block] - Double(block - offset % block) / format.sampleRate
        let measured = arrival - playAt
        guard (0...0.35).contains(measured) else {
            throw MagentaRT3.Failure.invalid("The timing probe arrived outside its measurement window. Retry calibration.")
        }
        roundTrip = measured
    }

    func drain(cancellation: MagentaRT3Cancellation) throws {
        startPlaybackIfReady(finishing: true)
        condition.lock()
        defer { condition.unlock() }
        try wait(cancellation: cancellation) { queuedFrames == 0 }
    }

    static var now: Double { AVAudioTime.seconds(forHostTime: mach_absolute_time()) }

    func playoutCompletionP95() -> Double? {
        condition.lock()
        defer { condition.unlock() }
        return MagentaRT3PlaybackTiming.p95(playoutCompletionMilliseconds)
    }

    private func resetInput(accepting: Bool) {
        condition.lock()
        inputQueue?.reset(accepting: accepting)
        acceptingInput = accepting
        available.removeAll(keepingCapacity: true)
        arrivals.removeAll(keepingCapacity: true)
        condition.unlock()
    }

    private func startPlaybackIfReady(finishing: Bool) {
        guard capture, !started, let player, let startTime else { return }
        condition.lock()
        let ready = MagentaRT3PlaybackTiming.canStart(queuedFrames: queuedFrames, finishing: finishing)
        condition.unlock()
        guard ready else { return }
        started = true
        let time = startTime > Self.now ? AVAudioTime(hostTime: AVAudioTime.hostTime(forSeconds: startTime)) : nil
        player.play(at: time)
    }

    private func makePlaybackBuffer(_ samples: [Float]) throws -> AVAudioPCMBuffer {
        let frames = samples.count / MagentaRT3.channels
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: UInt32(frames)),
              let channels = buffer.floatChannelData else {
            throw MagentaRT3.Failure.invalid("Cannot allocate an audio playback buffer.")
        }
        buffer.frameLength = UInt32(frames)
        for frame in 0..<frames {
            channels[0][frame] = samples[frame * 2]
            channels[1][frame] = samples[frame * 2 + 1]
        }

        return buffer
    }

    private func wait(cancellation: MagentaRT3Cancellation, pollInterval: Double = 0.05, until ready: () -> Bool) throws {
        let deadline = Date().addingTimeInterval(5)
        while !ready(), failure == nil {
            try cancellation.check()
            guard Date() < deadline else { throw MagentaRT3.Failure.invalid("The audio device stopped supplying buffers.") }
            _ = condition.wait(until: Date().addingTimeInterval(pollInterval))
        }
        try cancellation.check()
        if let failure { throw failure }
    }

    private func installSink(for input: AVAudioInputNode, format: AVAudioFormat) {
        let queue = MagentaRT3InputQueue(
            capacity: maximumInputSamples / MagentaRT3.channels,
            ticksPerSample: Double(AVAudioTime.hostTime(forSeconds: 1)) / format.sampleRate
        )
        let sink = AVAudioSinkNode { time, frames, data in
            let now = mach_absolute_time()
            let buffers = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: data))
            guard frames > 0, let first = buffers.first?.mData, let last = buffers.last?.mData else { return noErr }
            let left = first.assumingMemoryBound(to: Float.self)
            let right = last.assumingMemoryBound(to: Float.self)
            let hostTime = time.pointee.mFlags.contains(.hostTimeValid) ? time.pointee.mHostTime : nil
            queue.write(left: left, right: right, frames: Int(frames), firstDeviceSample: hostTime, deliveredAt: now)
            return noErr
        }
        inputQueue = queue
        engine.attach(sink)
        engine.connect(input, to: sink, format: format)
    }

    private func receive(_ buffer: AVAudioPCMBuffer, time: AVAudioTime) {
        let arrival = Self.now
        let deviceTime = time.isHostTimeValid
            ? AVAudioTime.seconds(forHostTime: time.hostTime) + Double(buffer.frameLength) / buffer.format.sampleRate : nil
        guard let converter else {
            appendInput(buffer, arrival: arrival, deviceTime: deviceTime)
            return
        }
        let ratio = format.sampleRate / buffer.format.sampleRate
        let capacity = UInt32((Double(buffer.frameLength) * ratio).rounded(.up)) + 1
        guard let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else {
            fail("Cannot allocate a microphone conversion buffer.")
            return
        }
        let source = MagentaRT3ConversionBuffer(buffer)
        var error: NSError?
        let status = converter.convert(to: output, error: &error) { _, flags in source.take(flags) }
        guard status != .error else {
            fail(error?.localizedDescription ?? "Cannot convert microphone samples.")
            return
        }
        appendInput(output, arrival: arrival, deviceTime: deviceTime)
    }

    private func appendInput(_ buffer: AVAudioPCMBuffer, arrival: Double, deviceTime: Double?) {
        guard let channels = buffer.floatChannelData else {
            fail("Cannot read microphone samples.")
            return
        }
        let left = channels[0]
        let right = channels[buffer.format.channelCount == 1 ? 0 : 1]
        let frames = Int(buffer.frameLength)
        guard frames > 0 else { return }
        condition.lock()
        defer {
            condition.broadcast()
            condition.unlock()
        }
        guard acceptingInput, failure == nil else { return }
        guard available.count + frames * 2 <= maximumInputSamples else {
            failure = Self.inputOverrun
            return
        }
        for index in 0..<frames {
            available.append(left[index])
            available.append(right[index])
        }
        receivedFrames += frames
        arrivals.append((receivedFrames, arrival, deviceTime))
    }

    private static let inputOverrun = MagentaRT3.Failure.invalid(
        "Magenta RT3 could not keep up with live input. Try file mode or a faster Apple Silicon Mac."
    )

    private func fail(_ message: String) {
        condition.lock()
        failure = .invalid(message)
        condition.broadcast()
        condition.unlock()
    }
}

private final class MagentaRT3ConversionBuffer: @unchecked Sendable {
    private var buffer: AVAudioPCMBuffer?

    init(_ buffer: AVAudioPCMBuffer) {
        self.buffer = buffer
    }

    // AVAudioConverter invokes its input block synchronously and serially.
    func take(_ status: UnsafeMutablePointer<AVAudioConverterInputStatus>) -> AVAudioBuffer? {
        guard let buffer else {
            status.pointee = .noDataNow
            return nil
        }
        self.buffer = nil
        status.pointee = .haveData
        return buffer
    }
}
#endif
