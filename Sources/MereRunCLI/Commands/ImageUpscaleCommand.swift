import ArgumentParser
import Foundation
import MediaIO
import MereRunCore

struct ImageUpscale: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "upscale",
        abstract: "Enhance or upscale an image with native Kandinsky ImageSR 2.0."
    )

    @Argument(help: "Input image file.")
    var image: String

    @Option(name: [.customShort("m"), .long], help: "Managed image upscaling model ID.")
    var model: String = ManagedModelID.kandinskyImageSR.rawValue

    @Option(help: "Use a local Kandinsky ImageSR 2.0 checkpoint directory.")
    var modelPath: String?

    @Option(name: [.customShort("o"), .long], help: "Output PNG path. Defaults to <input>-upscaled.png.")
    var output: String?

    @Option(help: "Output scale: 1 for enhancement at the original size, 2 or 4 for upscaling.")
    var scale: Int = 4

    @Option(help: "Creativity level from 0 through 8.")
    var creativity: Int = 4

    @Flag(name: [.short, .long], help: "Suppress tile progress on stderr.")
    var quiet: Bool = false

    func validate() throws {
        guard ManagedModelCatalog.spec(for: model)?.id == ManagedModelID.kandinskyImageSR.rawValue else {
            throw ValidationError("Unsupported image upscaling model: \(model)")
        }
        guard [1, 2, 4].contains(scale) else { throw ValidationError("--scale must be 1, 2, or 4.") }
        guard (0...8).contains(creativity) else { throw ValidationError("--creativity must be 0 through 8.") }
    }

    func run() throws {
        let inputURL = Self.fileURL(image)
        let outputURL = output.map(Self.fileURL) ?? inputURL
            .deletingLastPathComponent()
            .appendingPathComponent(inputURL.deletingPathExtension().lastPathComponent + "-upscaled.png")
        guard inputURL.resolvingSymlinksInPath() != outputURL.resolvingSymlinksInPath() else {
            throw ValidationError("Choose an output path different from the input image.")
        }
        guard outputURL.pathExtension.lowercased() == "png" else {
            throw ValidationError("--output must have a .png extension.")
        }
        let source = try MediaImageIO.decodeOrientedSRGB(inputURL)
        let root = try modelPath.map(Self.fileURL) ?? ModelResolver().resolve(.kandinskyImageSR).rootURL
        try MLXBundleSupport.ensureAvailable(quiet: quiet)
        let result = try KandinskyImageSRResources.run(
            image: source, root: root, scale: scale, creativity: creativity
        ) { completed, total in
            if !quiet { CLIStderr.write("Kandinsky ImageSR tiles: \(completed)/\(total)\n") }
        }
        try FileManager.default.createDirectory(at: outputURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try MediaImageIO.pngData(from: result).write(to: outputURL, options: .atomic)
        let receipt = Output(path: outputURL.path, width: result.width, height: result.height, scale: scale, creativity: creativity)
        let encoded = try JSONEncoder().encode(GateWarned(receipt))
        print(String(decoding: encoded, as: UTF8.self))
    }

    private struct Output: Encodable {
        let path: String
        let width: Int
        let height: Int
        let scale: Int
        let creativity: Int
    }

    private static func fileURL(_ path: String) -> URL {
        URL(fileURLWithPath: NSString(string: path).expandingTildeInPath).standardizedFileURL
    }
}
