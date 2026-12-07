import ArgumentParser
import Foundation
import MereRunCore
import MereRunVision

struct VisionVectorize: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "vectorize",
        abstract: "Convert a raster image to editable SVG with native Unlimited-SVG.",
        discussion: """
        Install the managed checkpoint with 'mere.run model pull vision-vectorize-unlimited-svg',
        or pass an original Unlimited-SVG checkpoint directory to --model.
        """
    )

    @Argument(help: "Input raster image path.")
    var image: String

    @Option(name: [.customShort("m"), .long], help: "Managed model ID or original checkpoint directory.")
    var model: String?

    @Option(name: [.customShort("o"), .long], help: "Write SVG to this file and print its path. Defaults to SVG on stdout.")
    var output: String?

    @Option(name: .long, help: "Maximum new tokens, from 1 to 30000.")
    var maxTokens = UnlimitedSVGResources.maximumOutputTokens

    @Option(name: .long, help: "Sampling temperature, from 0 to 2. Use 0 for greedy decoding.")
    var temperature: Float = 0

    @Flag(name: .long, help: "Suppress progress on stderr.")
    var quiet = false

    func validate() throws {
        guard (1...UnlimitedSVGResources.maximumOutputTokens).contains(maxTokens) else {
            throw ValidationError("--max-tokens must be between 1 and \(UnlimitedSVGResources.maximumOutputTokens).")
        }
        guard temperature.isFinite, (0...2).contains(temperature) else {
            throw ValidationError("--temperature must be between 0 and 2.")
        }
        if let model, let spec = ManagedModelCatalog.spec(for: model), spec.validationKind != .unlimitedSVG {
            throw ValidationError("\(model) is incompatible with vision vectorize. Use \(UnlimitedSVGResources.modelID) or a local Unlimited-SVG checkpoint.")
        }
    }

    func run() async throws {
        let input = URL(fileURLWithPath: image).standardizedFileURL
        guard FileManager.default.isReadableFile(atPath: input.path) else {
            throw ValidationError("Cannot read image: \(input.path)")
        }
        let destination = output.map { URL(fileURLWithPath: $0).standardizedFileURL }
        if let destination, destination.resolvingSymlinksInPath() == input.resolvingSymlinksInPath() {
            throw ValidationError("--output must differ from the input image path.")
        }
        let resolved = try await ManagedModelResolver.resolveForRuntime(
            requestedModel: model, defaultModelID: UnlimitedSVGResources.modelID, allowAutoDownload: false
        )
        try MLXBundleSupport.ensureAvailable(quiet: true)
        let svg = try await UnlimitedSVGGenerator().vectorize(
            imageURL: input, modelRoot: resolved.url, maxTokens: maxTokens, temperature: temperature,
            progress: { message in
                if !quiet { CLIStderr.write("\(message)\n") }
            }
        )
        if let destination {
            try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
            try (svg + "\n").write(to: destination, atomically: true, encoding: .utf8)
            print(destination.path)
        } else {
            print(svg)
        }
    }
}
