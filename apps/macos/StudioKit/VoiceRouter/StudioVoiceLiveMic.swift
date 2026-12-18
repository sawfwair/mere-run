import AVFoundation
import Combine
import Foundation

/// Pure-Swift adaptive Voice Activity Detector (VAD) + pre-roll ring buffer for hands-free
/// interactive voice turns at 16 kHz mono Float32 PCM.
package struct StudioVoiceTurnDetector: Sendable {
    package enum Event: Equatable, Sendable {
        case speechStarted(bargeIn: Bool)
        case utteranceReady([Float])
    }

    package let sampleRate: Int
    package var silenceTimeoutMs: Int
    package var isAssistantSpeaking: Bool = false
    package var allowHandsFreeBargeIn: Bool = false
    package var isPausedForRouting: Bool = false

    private let preRollCapacity: Int
    private var preRoll: [Float] = []
    private var activeSamples: [Float] = []
    private var isCapturingSpeech = false
    private var consecutiveSpeechSamples = 0
    private var consecutiveSilenceSamples = 0
    private var echoCooldownSamples = 0
    private var noiseFloor: Float = 0.004

    /// Minimum utterance duration (0.25s) to avoid sending stray clicks.
    private let minUtteranceSamples: Int
    /// Maximum single turn length (30s) before auto-flushing.
    private let maxUtteranceSamples: Int

    package init(sampleRate: Int = 16_000, silenceTimeoutMs: Int = 850) {
        self.sampleRate = sampleRate
        self.silenceTimeoutMs = max(350, min(3_000, silenceTimeoutMs))
        self.preRollCapacity = (sampleRate * 350) / 1_000
        self.minUtteranceSamples = (sampleRate * 250) / 1_000
        self.maxUtteranceSamples = sampleRate * 30
    }

    package var isHearingSpeech: Bool { isCapturingSpeech }

    package mutating func reset() {
        preRoll.removeAll(keepingCapacity: true)
        activeSamples.removeAll(keepingCapacity: true)
        isCapturingSpeech = false
        consecutiveSpeechSamples = 0
        consecutiveSilenceSamples = 0
    }

    /// Processes a chunk of 16 kHz mono Float32 samples and returns normalized level + any turn events.
    package mutating func process(_ samples: [Float]) -> (level: Float, events: [Event]) {
        guard !samples.isEmpty else { return (0, []) }
        let rms = Self.computeRMS(samples)
        let normalizedLevel = min(1.0, max(0.0, rms * 9.0))

        if isPausedForRouting {
            appendPreRoll(samples)
            return (normalizedLevel, [])
        }

        if isAssistantSpeaking && !allowHandsFreeBargeIn {
            echoCooldownSamples = (sampleRate * 300) / 1_000
            if isCapturingSpeech { reset() }
            return (normalizedLevel, [])
        }

        if !allowHandsFreeBargeIn, echoCooldownSamples > 0 {
            echoCooldownSamples = max(0, echoCooldownSamples - samples.count)
            appendPreRoll(samples)
            return (normalizedLevel, [])
        }

        let onsetThreshold: Float = isAssistantSpeaking
            ? max(0.065, noiseFloor * 6.0)
            : max(0.015, noiseFloor * 3.0)
        let holdThreshold: Float = max(0.010, noiseFloor * 2.1)
        let requiredOnsetSamples = (sampleRate * (isAssistantSpeaking ? 240 : 140)) / 1_000
        let silenceLimitSamples = (sampleRate * silenceTimeoutMs) / 1_000

        var events: [Event] = []

        if !isCapturingSpeech {
            appendPreRoll(samples)
            if rms >= onsetThreshold {
                consecutiveSpeechSamples += samples.count
                if consecutiveSpeechSamples >= requiredOnsetSamples {
                    isCapturingSpeech = true
                    consecutiveSilenceSamples = 0
                    activeSamples = preRoll
                    preRoll.removeAll(keepingCapacity: true)
                    let triggeredBargeIn = isAssistantSpeaking
                    isAssistantSpeaking = false
                    events.append(.speechStarted(bargeIn: triggeredBargeIn))
                }
            } else {
                consecutiveSpeechSamples = 0
                noiseFloor = min(0.03, max(0.002, noiseFloor * 0.94 + rms * 0.06))
            }
        } else {
            activeSamples.append(contentsOf: samples)
            if rms >= holdThreshold {
                consecutiveSilenceSamples = 0
            } else {
                consecutiveSilenceSamples += samples.count
            }
            if consecutiveSilenceSamples >= silenceLimitSamples || activeSamples.count >= maxUtteranceSamples {
                if let ready = flushCurrentUtterance() {
                    events.append(.utteranceReady(ready))
                }
            }
        }

        return (normalizedLevel, events)
    }

    /// Forces the currently captured utterance to flush immediately (e.g. user clicked "Send now").
    package mutating func flushCurrentUtterance() -> [Float]? {
        defer {
            activeSamples.removeAll(keepingCapacity: true)
            isCapturingSpeech = false
            consecutiveSpeechSamples = 0
            consecutiveSilenceSamples = 0
        }
        guard activeSamples.count >= minUtteranceSamples else { return nil }
        return activeSamples
    }

    private mutating func appendPreRoll(_ samples: [Float]) {
        preRoll.append(contentsOf: samples)
        if preRoll.count > preRollCapacity {
            preRoll.removeFirst(preRoll.count - preRollCapacity)
        }
    }

    package static func computeRMS(_ samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 0 }
        var sum: Float = 0
        for sample in samples {
            sum += sample * sample
        }
        return sqrt(sum / Float(samples.count))
    }
}

/// Writes 16-bit PCM mono WAV files compatible with Parakeet ASR and Apple SoundAnalysis.
package enum StudioVoiceWAVWriter {
    package static func writePCM16(samples: [Float], sampleRate: Int = 16_000, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let numChannels: UInt16 = 1
        let bitsPerSample: UInt16 = 16
        let byteRate = UInt32(sampleRate) * UInt32(numChannels) * UInt32(bitsPerSample / 8)
        let blockAlign = numChannels * (bitsPerSample / 8)
        let dataSize = UInt32(samples.count * 2)
        let chunkSize = 36 + dataSize

        var data = Data(capacity: 44 + Int(dataSize))
        data.append(contentsOf: "RIFF".utf8)
        appendLE(&data, chunkSize)
        data.append(contentsOf: "WAVE".utf8)
        data.append(contentsOf: "fmt ".utf8)
        appendLE(&data, UInt32(16))
        appendLE(&data, UInt16(1))
        appendLE(&data, numChannels)
        appendLE(&data, UInt32(sampleRate))
        appendLE(&data, byteRate)
        appendLE(&data, blockAlign)
        appendLE(&data, bitsPerSample)
        data.append(contentsOf: "data".utf8)
        appendLE(&data, dataSize)

        for sample in samples {
            let clamped = max(-1.0, min(1.0, sample))
            let pcm = Int16(clamped * Float(Int16.max))
            appendLE(&data, pcm)
        }

        try data.write(to: url, options: .atomic)
    }

    private static func appendLE<T: FixedWidthInteger>(_ data: inout Data, _ value: T) {
        var little = value.littleEndian
        withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
    }
}

/// Live hands-free microphone engine that continuously captures 16 kHz mono audio,
/// runs adaptive VAD, publishes live input levels, detects barge-in, and emits finished WAV turns.
@MainActor
package final class StudioVoiceLiveMic: ObservableObject {
    @Published package private(set) var isListening: Bool = false
    @Published package private(set) var isHearingSpeech: Bool = false
    @Published package private(set) var inputLevel: Float = 0
    @Published package private(set) var errorMessage: String?

    private var engine: AVAudioEngine?
    private let processingQueue = DispatchQueue(label: "run.mere.studio.voice-router.mic", qos: .userInitiated)
    private let detectorBox = DetectorBox()
    private var recordingsDirectory: URL
    private var onBargeIn: (@MainActor () -> Void)?
    private var onUtteranceReady: (@MainActor (URL) -> Void)?

    private final class DetectorBox: @unchecked Sendable {
        let lock = NSLock()
        var detector = StudioVoiceTurnDetector()
    }

    package init(recordingsDirectory: URL) {
        self.recordingsDirectory = recordingsDirectory
    }

    package func updateSilenceTimeoutMs(_ ms: Int) {
        detectorBox.lock.withLock {
            detectorBox.detector.silenceTimeoutMs = max(350, min(3_000, ms))
        }
    }

    package func updateAllowHandsFreeBargeIn(_ allow: Bool) {
        detectorBox.lock.withLock {
            detectorBox.detector.allowHandsFreeBargeIn = allow
        }
    }

    package func setAssistantSpeaking(_ speaking: Bool) {
        detectorBox.lock.withLock {
            detectorBox.detector.isAssistantSpeaking = speaking
        }
    }

    package func setPausedForRouting(_ paused: Bool) {
        detectorBox.lock.withLock {
            detectorBox.detector.isPausedForRouting = paused
            if paused {
                detectorBox.detector.reset()
            }
        }
        if paused {
            isHearingSpeech = false
        }
    }

    package func start(
        silenceTimeoutMs: Int,
        allowHandsFreeBargeIn: Bool,
        onBargeIn: @escaping @MainActor () -> Void,
        onUtteranceReady: @escaping @MainActor (URL) -> Void
    ) async -> Bool {
        errorMessage = nil
        if isListening { return true }

        let granted = await AVCaptureDevice.requestAccess(for: .audio)
        guard granted else {
            errorMessage = "Microphone access was denied. Enable it in System Settings ▸ Privacy & Security ▸ Microphone."
            return false
        }

        self.onBargeIn = onBargeIn
        self.onUtteranceReady = onUtteranceReady

        detectorBox.lock.withLock {
            var detector = StudioVoiceTurnDetector(sampleRate: 16_000, silenceTimeoutMs: silenceTimeoutMs)
            detector.allowHandsFreeBargeIn = allowHandsFreeBargeIn
            detectorBox.detector = detector
        }

        let audioEngine = AVAudioEngine()
        let inputNode = audioEngine.inputNode
        let inputFormat = inputNode.outputFormat(forBus: 0)
        guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
            errorMessage = "No active microphone input device was found."
            return false
        }

        let box = detectorBox
        let queue = processingQueue
        let outputDir = recordingsDirectory

        inputNode.installTap(onBus: 0, bufferSize: 1_024, format: inputFormat) { [weak self] buffer, _ in
            guard let samples = Self.resampleTo16kMono(buffer: buffer) else {
                return
            }
            queue.async { [weak self] in
                let (result, hearing) = box.lock.withLock {
                    let result = box.detector.process(samples)
                    return (result, box.detector.isHearingSpeech)
                }

                var wavURL: URL?
                var didBargeIn = false
                for event in result.events {
                    switch event {
                    case .speechStarted(let bargeIn):
                        if bargeIn { didBargeIn = true }
                    case .utteranceReady(let utteranceSamples):
                        let fileURL = outputDir.appendingPathComponent("turn-\(UUID().uuidString).wav")
                        if (try? StudioVoiceWAVWriter.writePCM16(samples: utteranceSamples, sampleRate: 16_000, to: fileURL)) != nil {
                            wavURL = fileURL
                        }
                    }
                }

                let finalURL = wavURL
                let finalBargeIn = didBargeIn
                let level = result.level
                Task { @MainActor [weak self] in
                    guard let self, self.isListening else { return }
                    self.inputLevel = level
                    self.isHearingSpeech = hearing
                    if finalBargeIn {
                        self.onBargeIn?()
                    }
                    if let finalURL {
                        self.onUtteranceReady?(finalURL)
                    }
                }
            }
        }

        do {
            audioEngine.prepare()
            try audioEngine.start()
            self.engine = audioEngine
            self.isListening = true
            self.isHearingSpeech = false
            return true
        } catch {
            inputNode.removeTap(onBus: 0)
            errorMessage = "Could not start live microphone: \(error.localizedDescription)"
            return false
        }
    }

    package func forceSendCurrentUtterance() {
        guard isListening else { return }
        detectorBox.lock.lock()
        let samples = detectorBox.detector.flushCurrentUtterance()
        detectorBox.lock.unlock()
        isHearingSpeech = false
        guard let samples else { return }
        let fileURL = recordingsDirectory.appendingPathComponent("turn-\(UUID().uuidString).wav")
        if (try? StudioVoiceWAVWriter.writePCM16(samples: samples, sampleRate: 16_000, to: fileURL)) != nil {
            onUtteranceReady?(fileURL)
        }
    }

    package func stop() {
        if let engine {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
        }
        engine = nil
        isListening = false
        isHearingSpeech = false
        inputLevel = 0
        detectorBox.lock.lock()
        detectorBox.detector.reset()
        detectorBox.lock.unlock()
    }

    /// Downmixes any channel count and linearly resamples hardware float PCM to 16 kHz mono.
    private nonisolated static func resampleTo16kMono(buffer: AVAudioPCMBuffer) -> [Float]? {
        let frameCount = Int(buffer.frameLength)
        let channels = Int(buffer.format.channelCount)
        let sourceRate = buffer.format.sampleRate
        guard frameCount > 0, channels > 0, sourceRate > 0, let channelData = buffer.floatChannelData else {
            return nil
        }

        var mono = [Float](repeating: 0, count: frameCount)
        if channels == 1 {
            let ptr = channelData[0]
            for i in 0..<frameCount { mono[i] = ptr[i] }
        } else {
            let scale = 1.0 / Float(channels)
            for ch in 0..<channels {
                let ptr = channelData[ch]
                for i in 0..<frameCount { mono[i] += ptr[i] * scale }
            }
        }

        let targetRate = 16_000.0
        if abs(sourceRate - targetRate) < 1.0 {
            return mono
        }

        let outputCount = max(1, Int((Double(frameCount) * targetRate / sourceRate).rounded()))
        let step = sourceRate / targetRate
        var output = [Float](repeating: 0, count: outputCount)
        for i in 0..<outputCount {
            let pos = Double(i) * step
            let idx = min(frameCount - 1, Int(pos))
            let nextIdx = min(frameCount - 1, idx + 1)
            let frac = Float(pos - Double(idx))
            output[i] = mono[idx] * (1.0 - frac) + mono[nextIdx] * frac
        }
        return output
    }
}
