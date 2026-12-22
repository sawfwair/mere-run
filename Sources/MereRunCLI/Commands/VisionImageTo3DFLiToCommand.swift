import ArgumentParser
import Foundation
import MereRun3D
import MereRunCore

extension FLiToSplatFormat: ExpressibleByArgument {}

struct VisionImageTo3DFLiTo: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "image-to-3d-flito",
        abstract: "Generate 3D Gaussian splats from one object image with native Swift/MLX FLiTo.",
        discussion: """
        Install the research-licensed weights first with 'mere.run model pull image-3d-flito-1step --accept-model-license'.
        The selected checkpoint fixes the sampling recipe. Inference uses only local files.
        """
    )

    @Argument(help: "Object image. Uses its alpha channel or Apple Vision for opaque photos.")
    var input: String

    @Option(name: [.customShort("o"), .long], help: "New directory for the splats, input.png and manifest.json.")
    var output: String

    @Option(help: "Splat format. PLY stores full precision and SPZ v3 compresses the splats.")
    var format: FLiToSplatFormat = .ply

    @Flag(help: "Also extract a vertex-colored object.glb from LiTo's mesh head using marching tetrahedra.")
    var mesh = false

    @Option(help: "Managed FLiTo model ID, verified local root or generator .ckpt file.")
    var model: String = FLiToResources.defaultModelID

    @Option(help: "Seed for the native MLX noise stream.")
    var seed: UInt64 = 42

    @Flag(help: "Keep the supplied framing and skip foreground selection. Pad to square with transparency.")
    var alreadyFramed = false

    @Flag(help: "Verify the image header and local checkpoints, then print a JSON plan without inference.")
    var dryRun = false

    @Flag(help: "Print the completed run manifest as JSON.")
    var json = false

    mutating func run() async throws {
        let source = URL(fileURLWithPath: input).standardizedFileURL
        let destination = URL(fileURLWithPath: output).standardizedFileURL
        try FLiToGenerator.checkDestination(destination)
        try VFXImageInputValidator.inspectAndValidate([source])
        let checkpoint = try await FLiToResources.resolve(requestedModel: model)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        if dryRun {
            let variant = checkpoint.variant
            let plan = FLiToPlan(
                input: source.path, output: destination.path, modelID: variant.modelID,
                variant: variant, steps: variant.steps, seed: seed, alreadyFramed: alreadyFramed,
                format: format, mesh: mesh, checkpoints: variant.artifacts
            )
            print(String(decoding: try encoder.encode(plan), as: UTF8.self))
            return
        }

        try MLXBundleSupport.ensureAvailable(quiet: true)
        let result = try FLiToGenerator.generate(
            imageURL: source, outputDirectory: destination, checkpoint: checkpoint,
            alreadyFramed: alreadyFramed, seed: seed, format: format, mesh: mesh
        ) { message in
            CLIStderr.write("[image-to-3d-flito] \(message)\n")
        }
        if json {
            print(String(decoding: try encoder.encode(result), as: UTF8.self))
        } else {
            print(destination.appending(path: "manifest.json").path)
        }
    }
}

private struct FLiToPlan: Encodable {
    let status = "planned"
    let backend = "mere.run-native-mlx"
    let input: String
    let output: String
    let modelID: String
    let variant: FLiToVariant
    let steps: Int
    let seed: UInt64
    let alreadyFramed: Bool
    let format: FLiToSplatFormat
    let mesh: Bool
    let checkpoints: [ModelArtifactPin]
}
