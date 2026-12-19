import Combine
import Foundation

/// Typed result emitted by `mere.run speech decide --resident` (`voice_turn: true`)
/// running Dialog-DCN-1 1.7B Core ML on the Apple Neural Engine.
package struct StudioVoiceDecisionResult: Codable, Equatable, Sendable {
    package let endOfTurnStatus: String
    package let endOfTurnProbability: Double
    package let shouldRespond: Bool
    package let stillSpeakingProbability: Double
    package let addressee: String
    package let talkingToSomeoneElseProbability: Double
    package let tone: String
    package let toneProbability: Double
    package let latencyMs: Double

    private enum CodingKeys: String, CodingKey {
        case endOfTurnStatus = "end_of_turn_status"
        case endOfTurnProbability = "end_of_turn_probability"
        case shouldRespond = "should_respond"
        case stillSpeakingProbability = "still_speaking_probability"
        case addressee
        case talkingToSomeoneElseProbability = "talking_to_someone_else_probability"
        case tone
        case toneProbability = "tone_probability"
        case latencyMs = "latency_ms"
    }

    package init(
        endOfTurnStatus: String,
        endOfTurnProbability: Double,
        shouldRespond: Bool,
        stillSpeakingProbability: Double,
        addressee: String,
        talkingToSomeoneElseProbability: Double,
        tone: String,
        toneProbability: Double,
        latencyMs: Double
    ) {
        self.endOfTurnStatus = endOfTurnStatus
        self.endOfTurnProbability = endOfTurnProbability
        self.shouldRespond = shouldRespond
        self.stillSpeakingProbability = stillSpeakingProbability
        self.addressee = addressee
        self.talkingToSomeoneElseProbability = talkingToSomeoneElseProbability
        self.tone = tone
        self.toneProbability = toneProbability
        self.latencyMs = latencyMs
    }

    package var isBystanderSpeech: Bool {
        addressee == "bystander" && talkingToSomeoneElseProbability >= 0.72
    }

    package var isNoResponseNeeded: Bool {
        endOfTurnStatus == "no_response_needed" && endOfTurnProbability >= 0.65
    }

    package var shortBadgeSummary: String {
        let shortTone = tone.split(separator: ",").first.map(String.init) ?? tone
        let cleanTone = shortTone.trimmingCharacters(in: CharacterSet(charactersIn: ". "))
        return String(format: "ANE %.0fms · %@ · %@", latencyMs, addressee, cleanTone)
    }
}

/// Manages a resident `mere.run speech decide --resident` child process so Dialog-DCN-1 stays
/// warm on the Apple Neural Engine (~50 ms per turn, zero Metal GPU contention).
@MainActor
package final class StudioVoiceDecisionEngine: ObservableObject {
    package enum Phase: Equatable {
        case off
        case loading
        case ready
        case failed(String)

        package var isReady: Bool { self == .ready }
    }

    @Published package private(set) var phase: Phase = .off
    @Published package private(set) var lastLatencyMs: Double?

    private var worker: ResidentWorker?
    private var loadedModelID: String?

    package init() {}

    package func start(cliPath: String, modelID: String) async {
        if phase == .ready, loadedModelID == modelID, worker != nil { return }
        stop()
        phase = .loading
        let launch = CLIResolver.resolve(customPath: cliPath)
        do {
            let newWorker = try await ResidentWorker.launch(launch: launch, modelID: modelID)
            self.worker = newWorker
            self.loadedModelID = modelID
            self.phase = .ready
        } catch {
            self.phase = .failed(error.localizedDescription)
        }
    }

    package func stop() {
        worker?.terminate()
        worker = nil
        loadedModelID = nil
        if phase != .off {
            phase = .off
        }
    }

    package func analyzeTurn(
        audioPath: String,
        priorTurns: [(transcript: String, reply: String)]
    ) async -> StudioVoiceDecisionResult? {
        guard let worker, phase == .ready else { return nil }
        do {
            let result = try await worker.evaluateVoiceTurn(audioPath: audioPath, priorTurns: priorTurns)
            lastLatencyMs = result.latencyMs
            return result
        } catch {
            return nil
        }
    }

    // MARK: - Resident NDJSON Process Worker

    private final class ResidentWorker: @unchecked Sendable {
        private struct RequestLine: Encodable {
            struct Message: Encodable {
                let role: String
                let text: String?
                let audio: String?
            }
            let messages: [Message]
            let voiceTurn: Bool

            private enum CodingKeys: String, CodingKey {
                case messages
                case voiceTurn = "voice_turn"
            }
        }

        private struct ReadyLine: Decodable {
            let event: String
        }

        private let process: Process
        private let stdinHandle: FileHandle
        private let stdoutHandle: FileHandle
        private let queue = DispatchQueue(label: "run.mere.studio.voice-router.dialog-dcn", qos: .userInitiated)
        private var readBuffer = Data()

        private init(process: Process, stdinHandle: FileHandle, stdoutHandle: FileHandle) {
            self.process = process
            self.stdinHandle = stdinHandle
            self.stdoutHandle = stdoutHandle
        }

        static func launch(launch: MereRunLaunch, modelID: String) async throws -> ResidentWorker {
            try await withCheckedThrowingContinuation { continuation in
                DispatchQueue.global(qos: .userInitiated).async {
                    let process = Process()
                    process.executableURL = launch.executableURL
                    let cliArgs = ["speech", "decide", "--resident", "--model", modelID]
                    var args = launch.processArguments(for: cliArgs)
                    if case .executable(let url) = launch, url.path == "/usr/bin/env" {
                        args = ["mere.run"] + args
                    }
                    process.arguments = args

                    let stdinPipe = Pipe()
                    let stdoutPipe = Pipe()
                    let stderrPipe = Pipe()
                    process.standardInput = stdinPipe
                    process.standardOutput = stdoutPipe
                    process.standardError = stderrPipe

                    do {
                        try process.run()
                        let worker = ResidentWorker(
                            process: process,
                            stdinHandle: stdinPipe.fileHandleForWriting,
                            stdoutHandle: stdoutPipe.fileHandleForReading
                        )
                        guard let line = worker.readNextLineSync() else {
                            let errData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
                            let errText = String(decoding: errData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
                            process.terminate()
                            continuation.resume(throwing: NSError(
                                domain: "StudioVoiceDecisionEngine",
                                code: 1,
                                userInfo: [NSLocalizedDescriptionKey: errText.isEmpty ? "Dialog-DCN resident process exited before ready." : errText]
                            ))
                            return
                        }
                        let ready = try JSONDecoder().decode(ReadyLine.self, from: Data(line.utf8))
                        guard ready.event == "ready" else {
                            process.terminate()
                            continuation.resume(throwing: NSError(
                                domain: "StudioVoiceDecisionEngine",
                                code: 2,
                                userInfo: [NSLocalizedDescriptionKey: "Unexpected Dialog-DCN handshake: \(line)"]
                            ))
                            return
                        }
                        continuation.resume(returning: worker)
                    } catch {
                        continuation.resume(throwing: error)
                    }
                }
            }
        }

        func evaluateVoiceTurn(
            audioPath: String,
            priorTurns: [(transcript: String, reply: String)]
        ) async throws -> StudioVoiceDecisionResult {
            var messages: [RequestLine.Message] = []
            for turn in priorTurns.suffix(4) {
                if !turn.transcript.isEmpty {
                    messages.append(.init(role: "user", text: turn.transcript, audio: nil))
                }
                if !turn.reply.isEmpty {
                    messages.append(.init(role: "assistant", text: turn.reply, audio: nil))
                }
            }
            messages.append(.init(role: "user", text: nil, audio: audioPath))
            let payload = try JSONEncoder().encode(RequestLine(messages: messages, voiceTurn: true)) + Data([10])

            return try await withCheckedThrowingContinuation { continuation in
                queue.async {
                    do {
                        try self.stdinHandle.write(contentsOf: payload)
                        guard let line = self.readNextLineSync() else {
                            throw NSError(
                                domain: "StudioVoiceDecisionEngine",
                                code: 3,
                                userInfo: [NSLocalizedDescriptionKey: "Dialog-DCN resident process closed unexpectedly."]
                            )
                        }
                        let decoded = try JSONDecoder().decode(StudioVoiceDecisionResult.self, from: Data(line.utf8))
                        continuation.resume(returning: decoded)
                    } catch {
                        continuation.resume(throwing: error)
                    }
                }
            }
        }

        func terminate() {
            try? stdinHandle.close()
            if process.isRunning {
                process.terminate()
            }
        }

        private func readNextLineSync() -> String? {
            while true {
                if let nl = readBuffer.firstIndex(of: 0x0A) {
                    let lineData = readBuffer.subdata(in: readBuffer.startIndex..<nl)
                    readBuffer.removeSubrange(readBuffer.startIndex...nl)
                    return String(decoding: lineData, as: UTF8.self)
                }
                let chunk = stdoutHandle.availableData
                if chunk.isEmpty {
                    return nil
                }
                readBuffer.append(chunk)
            }
        }
    }
}
