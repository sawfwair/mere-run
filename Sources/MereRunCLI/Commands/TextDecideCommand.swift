import ArgumentParser
import MereRunTextUtilities
import Foundation
import MereRunCore

struct TextDecide: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "decide", abstract: "Evaluate typed questions with native decision models.",
        discussion: "Read a JSON request containing state and questions (an array for Laya, an object for Clef, D1 and Nemotron Decision). Output is always JSON. "
            + "Use --preflight to inspect token budgets before inference. Pull a managed model with model pull first."
    )

    @Option(name: [.customShort("i"), .long], help: "JSON request file; use - or omit to read stdin.")
    var input: String?

    @Option(name: [.customShort("m"), .long], help: "Managed decision model id, or local checkpoint directory.")
    var model: String = LayaCatalog.modelID

    @Option(name: [.customShort("o"), .long], help: "Also save the JSON result to this file.")
    var output: String?

    @Flag(help: "Pretty-print JSON.")
    var pretty = false

    @Flag(help: "Validate inputs and report token budgets without loading model weights.")
    var preflight = false

    func run() async throws {
        let data: Data
        if let input, input != "-" {
            data = try Data(contentsOf: URL(fileURLWithPath: input))
        } else {
            guard !CLIStdin.isInteractive() else { throw ValidationError("Pass --input request.json or pipe a JSON request to stdin.") }
            data = FileHandle.standardInput.readDataToEndOfFile()
        }
        let managed = ManagedModelCatalog.spec(for: model)
        if let managed, managed.category != .textDecide {
            throw ValidationError("text decide requires a decision model.")
        }
        let root = URL(fileURLWithPath: model)
        let family: ManagedModelValidationKind
        if let managed { family = managed.validationKind }
        else if NemotronDecisionCatalog.isLocalCheckpoint(root) { family = .nemotronDecision }
        else if D1Catalog.isLocalCheckpoint(root) { family = .d1 }
        else if FileManager.default.fileExists(atPath: root.appending(path: "joint_head_config.json").path) { family = .clef }
        else { family = .laya }

        // Decode before model resolution so invalid inputs never trigger checkpoint work.
        let request: Request
        switch family {
        case .nemotronDecision: request = .nemotron(try NemotronDecisionRequest.decode(data))
        case .d1: request = .d1(try D1DecisionRequest.decode(data))
        case .clef:
            let omni = try managed.map { $0.id == ClefOmniCatalog.modelID } ?? ClefCatalog.isOmni(root: root)
            request = .clef(try ClefDecisionRequest.decode(data, omni: omni))
        case .laya: request = .laya(try Self.decodeRequest(data))
        default: throw ValidationError("text decide requires a decision model.")
        }
        let resolved = try await ManagedModelResolver.resolveForRuntime(
            requestedModel: model, defaultModelID: request.defaultModelID, progress: nil)
        let encoder = JSONEncoder()
        encoder.outputFormatting = pretty ? [.prettyPrinted, .sortedKeys] : [.sortedKeys]
        // The file keeps the result alone; stdout adds the gate's warnings.
        func encoded(_ value: some Encodable) throws -> (file: Data, stdout: Data) {
            (try encoder.encode(value), try encoder.encode(GateWarned(value)))
        }
        let result: (file: Data, stdout: Data)
        switch request {
        case .nemotron(let request):
            let operation = try NemotronDecisionOperation(root: resolved.url, modelID: managed?.id ?? resolved.url.lastPathComponent)
            if preflight { result = try encoded(operation.prepare(request)) }
            else {
                try MLXBundleSupport.ensureAvailable(quiet: true)
                result = try encoded(operation.predict(request))
            }
        case .d1(let request):
            let operation = try D1DecisionOperation(root: resolved.url, modelID: managed?.id ?? resolved.url.lastPathComponent)
            defer { operation.unload() }
            if preflight { result = try encoded(operation.prepare(request)) }
            else {
                try MLXBundleSupport.ensureAvailable(quiet: true)
                result = try encoded(operation.predict(request))
            }
        case .clef(let request):
            let operation = try ClefDecisionOperation(root: resolved.url, modelID: managed?.id ?? resolved.url.lastPathComponent)
            defer { operation.unload() }
            if preflight { result = try encoded(operation.prepare(request)) }
            else {
                try MLXBundleSupport.ensureAvailable(quiet: true)
                result = try encoded(operation.predict(request))
            }
        case .laya(let request):
            let root = managed.map { LayaCatalog.checkpointRoot(resolved.url, modelID: $0.id) } ?? resolved.url
            let operation = try LayaDecisionOperation(root: root, modelID: managed?.id ?? root.lastPathComponent)
            if preflight { result = try encoded(operation.prepare(request).plan) }
            else {
                try MLXBundleSupport.ensureAvailable(quiet: true)
                result = try encoded(operation.predict(request))
            }
        }
        if let output {
            let destination = URL(fileURLWithPath: output)
            try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
            try result.file.write(to: destination, options: .atomic)
        }
        FileHandle.standardOutput.write(result.stdout)
        FileHandle.standardOutput.write(Data([10]))
    }

    private enum Request {
        case nemotron(NemotronDecisionRequest)
        case d1(D1DecisionRequest)
        case clef(ClefDecisionRequest)
        case laya(LayaDecisionRequest)

        var defaultModelID: String {
            switch self {
            case .nemotron: NemotronDecisionCatalog.modelID
            case .d1: D1Catalog.modelID
            case .clef: ClefCatalog.modelID
            case .laya: LayaCatalog.modelID
            }
        }
    }

    static func decodeRequest(_ data: Data) throws -> LayaDecisionRequest {
        guard data.count <= 2 * 1_024 * 1_024 else { throw ValidationError("The decision request must not exceed 2 MiB.") }
        let request = try JSONDecoder().decode(LayaDecisionRequest.self, from: data)
        try request.validate()
        return request
    }
}
