import ArgumentParser
import AudioDialogDCNModel
import Foundation
import MediaIO
import MereRunCore

struct SpeechDecide: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "decide",
        abstract: "Evaluate real-time audio multiple-choice decisions with Dialog-DCN-1 on the Apple Neural Engine.",
        discussion: "Evaluates turn completion, bystander/addressee detection, barge-in vs backchannel, tone, or custom "
            + "multiple-choice questions directly from audio in ~50–100 ms on the Apple Neural Engine (zero GPU contention). "
            + "Use --resident to keep the model loaded and serve NDJSON requests over stdin/stdout."
    )

    @Argument(help: "Audio file (WAV, MP3, M4A, etc.) for single-shot evaluation.")
    var audio: String?

    @Option(name: [.customShort("m"), .long], help: "Managed Dialog-DCN model ID or local checkpoint directory.")
    var model: String = DialogDCNResources.faithfulModelID

    @Option(help: "Core ML variant folder inside the checkpoint (faithful or imperceptible).")
    var variant: String?

    @Option(name: [.customShort("i"), .long], help: "JSON request file (or '-' for stdin) with messages and questions.")
    var input: String?

    @Option(help: "Optional system instruction prepended to single-shot evaluation.")
    var system: String?

    @Option(help: "Question text for single-shot CLI evaluation.")
    var question: String?

    @Option(parsing: .singleValue, help: "Answer option for --question (repeat 2 to 26 times).")
    var option: [String] = []

    @Flag(help: "Run the standard 3-question Voice Router turn analysis (end-of-turn, addressee, tone).")
    var voiceTurn = false

    @Flag(help: "Keep the model loaded on ANE and answer one JSON request per stdin line.")
    var resident = false

    @Flag(help: "Validate inputs and report token/bucket budget without loading Core ML weights.")
    var preflight = false

    @Option(name: [.customShort("o"), .long], help: "Also write the JSON output to this file.")
    var output: String?

    @Flag(help: "Pretty-print JSON output.")
    var pretty = false

    struct JSONRequest: Decodable {
        struct MessageInput: Decodable {
            let role: String
            let text: String?
            let audio: String?
        }

        struct QuestionInput: Decodable {
            let id: String?
            let text: String
            let options: [String]
        }

        let messages: [MessageInput]?
        let audio: String?
        let system: String?
        let questions: [QuestionInput]?
        let voiceTurn: Bool?

        private enum CodingKeys: String, CodingKey {
            case messages, audio, system, questions
            case voiceTurn = "voice_turn"
        }
    }

    private struct ResidentReadyEvent: Encodable {
        let event = "ready"
        let model: String
        let variant: String
        let buckets: [Int]
    }

    private struct ResidentErrorEvent: Encodable {
        let event = "error"
        let error: String
    }

    func validate() throws {
        if let variant, DialogDCNVariant(rawValue: variant) == nil {
            throw ValidationError("Invalid --variant '\(variant)'. Expected 'faithful' or 'imperceptible'.")
        }
        if resident {
            if audio != nil || input != nil || preflight {
                throw ValidationError("--resident reads JSON lines from stdin and cannot be combined with positional audio, --input, or --preflight.")
            }
            return
        }
        if input == nil && audio == nil {
            throw ValidationError("Provide an audio file path, --input request.json, or --resident.")
        }
        if audio != nil && input == nil && !voiceTurn {
            guard let question, !question.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("Provide --question and at least two --option flags, or pass --voice-turn.")
            }
            guard (2...DialogDCNQuestion.maxOptions).contains(option.count) else {
                throw ValidationError("Provide 2 to \(DialogDCNQuestion.maxOptions) --option values.")
            }
        }
    }

    func run() async throws {
        let resolved = try await resolveCheckpoint()
        let selectedVariant = try resolveVariant(at: resolved.root, modelID: resolved.modelID)

        if resident {
            try runResident(root: resolved.root, variant: selectedVariant, modelID: resolved.modelID)
            return
        }

        let (messages, questions, isVoiceTurn) = try loadSingleRequest()
        if preflight {
            let plan = try DialogDCNModel.preflight(
                root: resolved.root,
                variant: selectedVariant,
                modelID: resolved.modelID,
                messages: messages,
                questions: questions
            )
            try emitJSON(plan, pretty: pretty, outputPath: output)
            return
        }

        let runner = try DialogDCNModel(
            root: resolved.root,
            variant: selectedVariant,
            preloadLengths: []
        )
        if isVoiceTurn {
            let analysis = try runner.analyzeVoiceTurn(messages: messages, modelID: resolved.modelID)
            try emitJSON(analysis, pretty: pretty, outputPath: output)
        } else {
            let response = try runner.ask(messages: messages, questions: questions, modelID: resolved.modelID)
            try emitJSON(response, pretty: pretty, outputPath: output)
        }
    }

    private func resolveCheckpoint() async throws -> (root: URL, modelID: String) {
        let localURL = URL(fileURLWithPath: (model as NSString).expandingTildeInPath)
        if DialogDCNResources.isLocalCheckpoint(localURL) {
            return (localURL, localURL.lastPathComponent)
        }
        let managed = ManagedModelCatalog.spec(for: model)
        if let managed,
           managed.validationKind != .dialogDCN17B && managed.validationKind != .dialogDCN17BSmall {
            throw ValidationError("speech decide requires a Dialog-DCN Core ML model (such as \(DialogDCNResources.faithfulModelID)).")
        }
        let resolved = try await ManagedModelResolver.resolveForRuntime(
            requestedModel: model,
            defaultModelID: DialogDCNResources.faithfulModelID,
            progress: nil
        )
        return (resolved.url, managed?.id ?? resolved.url.lastPathComponent)
    }

    private func resolveVariant(at root: URL, modelID: String) throws -> DialogDCNVariant {
        let preferred = variant ?? (modelID == DialogDCNResources.imperceptibleModelID ? "imperceptible" : nil)
        let detected = DialogDCNResources.detectedVariant(in: root, preferred: preferred)
        guard let parsed = DialogDCNVariant(rawValue: detected) else {
            throw ValidationError("Unsupported Dialog-DCN variant: \(detected)")
        }
        return parsed
    }

    private func loadSingleRequest() throws -> ([DialogDCNMessage], [DialogDCNQuestion], Bool) {
        if let input {
            let data: Data
            let baseDir: URL
            if input == "-" {
                data = FileHandle.standardInput.readDataToEndOfFile()
                baseDir = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
            } else {
                let url = URL(fileURLWithPath: (input as NSString).expandingTildeInPath)
                data = try Data(contentsOf: url)
                baseDir = url.deletingLastPathComponent()
            }
            let decoded = try JSONDecoder().decode(JSONRequest.self, from: data)
            return try buildMessagesAndQuestions(from: decoded, baseDirectory: baseDir)
        }

        guard let audio else {
            throw ValidationError("Provide an audio path or --input request.json.")
        }
        let audioURL = URL(fileURLWithPath: (audio as NSString).expandingTildeInPath)
        let samples = try decodeAudio16kMono(at: audioURL)
        var messages: [DialogDCNMessage] = []
        if let system, !system.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            messages.append(try DialogDCNMessage(role: .system, text: system))
        }
        messages.append(try DialogDCNMessage(role: .user, audio: samples))

        if voiceTurn {
            return (messages, try DialogDCNVoiceTurnAnalysis.standardQuestions(), true)
        }
        let q = try DialogDCNQuestion(text: question ?? "", options: option)
        return (messages, [q], false)
    }

    private func buildMessagesAndQuestions(
        from request: JSONRequest,
        baseDirectory: URL
    ) throws -> ([DialogDCNMessage], [DialogDCNQuestion], Bool) {
        var messages: [DialogDCNMessage] = []
        if let rawMessages = request.messages, !rawMessages.isEmpty {
            for item in rawMessages {
                guard let role = DialogDCNMessage.Role(rawValue: item.role.lowercased()) else {
                    throw ValidationError("Invalid message role '\(item.role)'. Expected system, user, assistant, or tool.")
                }
                let samples: [Float]?
                if let audioPath = item.audio, !audioPath.isEmpty {
                    let expanded = (audioPath as NSString).expandingTildeInPath
                    let url = URL(fileURLWithPath: expanded, relativeTo: baseDirectory).standardizedFileURL
                    samples = try decodeAudio16kMono(at: url)
                } else {
                    samples = nil
                }
                messages.append(try DialogDCNMessage(role: role, text: item.text ?? "", audio: samples))
            }
        } else if let audioPath = request.audio, !audioPath.isEmpty {
            if let sys = request.system, !sys.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                messages.append(try DialogDCNMessage(role: .system, text: sys))
            }
            let expanded = (audioPath as NSString).expandingTildeInPath
            let url = URL(fileURLWithPath: expanded, relativeTo: baseDirectory).standardizedFileURL
            messages.append(try DialogDCNMessage(role: .user, audio: try decodeAudio16kMono(at: url)))
        } else {
            throw ValidationError("JSON request must provide 'messages' or 'audio'.")
        }

        let isVoiceTurn = request.voiceTurn ?? false
        if isVoiceTurn {
            return (messages, try DialogDCNVoiceTurnAnalysis.standardQuestions(), true)
        }
        guard let rawQuestions = request.questions, !rawQuestions.isEmpty else {
            throw ValidationError("JSON request must provide 'questions' or set 'voice_turn': true.")
        }
        let questions = try rawQuestions.map { try DialogDCNQuestion(id: $0.id, text: $0.text, options: $0.options) }
        return (messages, questions, false)
    }

    private func runResident(root: URL, variant: DialogDCNVariant, modelID: String) throws {
        let runner = try DialogDCNModel(
            root: root,
            variant: variant,
            preloadLengths: [256]
        )
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        try writeJSONLine(ResidentReadyEvent(
            model: modelID,
            variant: variant.rawValue,
            buckets: runner.metadata.lengths
        ))

        while let line = readLine() {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            do {
                let decoded = try JSONDecoder().decode(JSONRequest.self, from: Data(trimmed.utf8))
                let (messages, questions, isVoiceTurn) = try buildMessagesAndQuestions(from: decoded, baseDirectory: cwd)
                if isVoiceTurn {
                    let analysis = try runner.analyzeVoiceTurn(messages: messages, modelID: modelID)
                    try writeJSONLine(analysis)
                } else {
                    let response = try runner.ask(messages: messages, questions: questions, modelID: modelID)
                    try writeJSONLine(response)
                }
            } catch {
                try writeJSONLine(ResidentErrorEvent(error: error.localizedDescription))
            }
        }
    }

    private func decodeAudio16kMono(at url: URL) throws -> [Float] {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw ValidationError("Audio file does not exist: \(url.path)")
        }
        let decoded = try MediaAudioIO.decode(url, targetSampleRate: DialogDCNMelSpectrogram.sampleRate, channels: 1)
        guard !decoded.samples.isEmpty else {
            throw ValidationError("Audio file contains no samples: \(url.path)")
        }
        return decoded.samples
    }

    private func emitJSON<T: Encodable>(_ value: T, pretty: Bool, outputPath: String?) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = pretty ? [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes] : [.sortedKeys, .withoutEscapingSlashes]
        let data = try encoder.encode(value)
        if let outputPath {
            let dest = URL(fileURLWithPath: (outputPath as NSString).expandingTildeInPath)
            try FileManager.default.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: dest, options: .atomic)
        }
        FileHandle.standardOutput.write(data)
        FileHandle.standardOutput.write(Data([10]))
    }

    private func writeJSONLine<T: Encodable>(_ value: T) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let data = try encoder.encode(value)
        FileHandle.standardOutput.write(data)
        FileHandle.standardOutput.write(Data([10]))
    }
}
