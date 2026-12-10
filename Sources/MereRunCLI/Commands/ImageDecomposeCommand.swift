import ArgumentParser
import Foundation
import MereRunContract
import MereRunCore
#if os(macOS)
import MereRunMingModel
#endif

struct ImageDecompose: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "decompose",
        abstract: "Extract editable RGBA layers from an image with native Ming Image 0.2."
    )

    @Argument(help: "Source image path.")
    var image: String

    @Option(name: [.short, .long], help: "Front-to-back layer plan or path to a UTF-8 .txt plan.")
    var prompt: String?

    @Option(help: "A foreground box in normalized 0–999 coordinates: x1,y1,x2,y2[,label]. Repeat front to back. Adds a final background layer.")
    var box: [String] = []

    @Option(help: "Number of layers when the plan leaves it unspecified.")
    var numLayers: Int?

    @Option(help: "Working-resolution bucket (512 or 1024).")
    var resolution = 512

    @Option(help: "Random seed.")
    var seed: UInt64 = 42

    @Option(help: "Number of sampling steps.")
    var steps = 12

    @Option(help: "Classifier-free guidance scale.")
    var cfg: Float = 2

    @Option(name: [.short, .long], help: "Managed model ID or a local Ming Design Layer snapshot directory.")
    var model: String?

    @Option(name: [.customShort("o"), .long], help: "New folder for the composite, ordered layers, and manifest.")
    var outputDir: String

    @Flag(help: "Write progress as JSON lines to stderr.")
    var progressJSON = false

    @Flag(name: [.customLong(RunReceipt.flagName)], help: RunReceipt.flagHelp)
    var receipt = false

    func validate() throws {
        guard [512, 1024].contains(resolution) else { throw ValidationError("--resolution must be 512 or 1024.") }
        guard (1...100).contains(steps) else { throw ValidationError("--steps must be between 1 and 100.") }
        guard (1...20).contains(cfg) else { throw ValidationError("--cfg must be between 1 and 20.") }
        _ = try layerPlan()
    }

    private func layerPlan() throws -> ImageLayerPlan {
        var specification = prompt
        if let prompt, !prompt.contains("\n"), prompt.hasSuffix(".txt"),
           FileManager.default.fileExists(atPath: prompt) {
            specification = try String(contentsOfFile: prompt, encoding: .utf8)
        }
        do {
            return try ImageLayerPlan(specification: specification, count: numLayers, boxes: box)
        } catch let error as ImageLayerPlan.Issue {
            throw ValidationError(error.message)
        }
    }

    func run() async throws {
        #if os(macOS)
        let plan = try layerPlan()
        let input = URL(fileURLWithPath: image).standardizedFileURL
        let destination = URL(fileURLWithPath: outputDir, isDirectory: true).standardizedFileURL
        let manager = FileManager.default
        guard manager.fileExists(atPath: input.path) else { throw ValidationError("Image does not exist at \(input.path).") }
        guard !manager.fileExists(atPath: destination.path) else {
            throw ValidationError("Choose a new output directory. \(destination.path) already exists.")
        }
        let resolved = try await ManagedModelResolver.resolveForRuntime(
            requestedModel: model, defaultModelID: MingDesignLayerResources.modelID, allowAutoDownload: false
        )
        let missing = MingDesignLayerResources.missingFiles(in: resolved.url)
        guard missing.isEmpty else { throw ValidationError("Incomplete Ming layer checkpoint. Missing \(missing[0].path).") }

        guard MingDesignLayerResources.isLayerCheckpoint(resolved.url) else {
            throw ValidationError("Choose a Ming Design Layer checkpoint with multi-frame output.")
        }

        let progress = progressJSON ? JSONProgressStream() : nil
        let result = try await MingLayerDecomposition.run(
            input: input, root: resolved.url, prompt: plan.prompt, layerCount: plan.count, resolution: resolution, seed: seed, steps: steps, guidance: cfg
        ) { stage, step, total in
            progress?.report(stage: stage, step: step, totalSteps: total)
            if progress == nil, step == 0 { CLIStderr.write("\(stage.replacingOccurrences(of: "_", with: " ").capitalized)…\n") }
        }
        progress?.finish()

        let outputs = try publish(result, plan: plan, to: destination)
        if receipt {
            try RunReceipt.emit(outputs, enabled: true)
        } else {
            print(destination.path)
        }
        #else
        throw ValidationError("Native Ming layer decomposition requires macOS.")
        #endif
    }

    #if os(macOS)
    private func publish(
        _ result: MingLayerDecomposition.Result, plan: ImageLayerPlan, to destination: URL
    ) throws -> [RunReceipt.Output] {
        let manager = FileManager.default
        let staging = destination.deletingLastPathComponent().appendingPathComponent(".ming-\(UUID())", isDirectory: true)
        try manager.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? manager.removeItem(at: staging) }

        let layers = (1...plan.count).map { String(format: "layer-%02d.png", $0) }
        let imageNames = ["composite.png"] + layers
        for (name, png) in zip(imageNames, result.pngs) {
            try Task.checkCancellation()
            try png.write(to: staging.appendingPathComponent(name))
        }
        let manifest = ImageLayerManifest(
            width: result.width, height: result.height, seed: seed, prompt: plan.prompt, layers: layers
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(manifest).write(to: staging.appendingPathComponent("layers.json"))
        try Task.checkCancellation()
        try manager.moveItem(at: staging, to: destination)
        return imageNames.enumerated().map { index, name in
            .init(url: destination.appendingPathComponent(name), kind: .image, role: index == 0 ? nil : "layer")
        } + [.init(url: destination.appendingPathComponent("layers.json"), kind: .json, role: "manifest")]
    }
    #endif
}

private struct ImageLayerManifest: Encodable {
    let schemaVersion = 1
    let order = "front-to-back"
    let composite = "composite.png"
    let width: Int
    let height: Int
    let seed: UInt64
    let prompt: String
    let layers: [String]
}
