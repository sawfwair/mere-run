import Foundation
import MereRunCore

#if os(macOS) && arch(arm64)
import CMereRunMagenta
#endif

public enum MagentaRT3 {
    public static let sampleRate = 48_000
    public static let channels = 2
    public static let frameSamples = 1_920

    public static var isAvailable: Bool {
        #if os(macOS) && arch(arm64)
        true
        #else
        false
        #endif
    }

    public enum Role: String, CaseIterable, Sendable {
        case auto, bass, drums, other
        case bassDrums = "bass+drums"
        case bassOther = "bass+other"
        case drumsOther = "drums+other"
        case all = "bass+drums+other"

        // The order is baked into the exported transformer's role vocabulary.
        var token: Int32 {
            Int32(Self.allCases.firstIndex(of: self)! - 1)
        }
    }

    public enum Style: Sendable {
        case text(String)
        case audio(URL)
    }

    public struct Controls: Sendable {
        public var role: Role
        public var temperature: Float
        public var topK: Int
        public var styleGuidance: Float
        public var audioGuidance: Float
        public var roleGuidance: Float
        public var styleLevels: Int

        public init(
            role: Role = .auto, temperature: Float = 1, topK: Int = 30,
            styleGuidance: Float = 1.4, audioGuidance: Float = 0.6, roleGuidance: Float = 3.6,
            styleLevels: Int = 6
        ) {
            self.role = role
            self.temperature = temperature
            self.topK = topK
            self.styleGuidance = styleGuidance
            self.audioGuidance = audioGuidance
            self.roleGuidance = roleGuidance
            self.styleLevels = styleLevels
        }

        public func validate() throws {
            guard temperature.isFinite, temperature > 0 else { throw Failure.invalid("Temperature must be positive.") }
            guard (1...1024).contains(topK) else { throw Failure.invalid("Top-k must be between 1 and 1024.") }
            guard (-1...4).contains(styleGuidance), (0...2).contains(audioGuidance), (-1...4).contains(roleGuidance) else {
                throw Failure.invalid("Style and role guidance must be in -1...4 and audio guidance in 0...2.")
            }
            guard (0...12).contains(styleLevels) else { throw Failure.invalid("Style levels must be in 0...12.") }
        }
    }

    public enum Failure: LocalizedError {
        case unavailable
        case missingAssets([URL])
        case invalid(String)
        case native(String)

        public var errorDescription: String? {
            switch self {
            case .unavailable:
                "Magenta RT3 is available in Apple Silicon macOS builds of mere.run."
            case .missingAssets(let urls):
                "Missing Magenta RT3 assets\n" + urls.map(\.path).joined(separator: "\n")
            case .invalid(let message), .native(let message):
                message
            }
        }
    }
}

#if os(macOS) && arch(arm64)
/// Used exclusively by the synchronous inference worker.
final class MagentaRT3Engine {
    private let native: MagentaRT3Native
    private let engine: OpaquePointer
    private var diagnostics = [CChar](repeating: 0, count: 2048)
    private var generated = [Float](repeating: 0, count: MagentaRT3.frameSamples * MagentaRT3.channels)

    init(resources: MagentaRT3Resources) throws {
        let missing = resources.validate()
        guard missing.isEmpty else { throw MagentaRT3.Failure.missingAssets(missing) }
        let native = try MagentaRT3Native()
        guard let engine = native.create(resources.rootURL.path, &diagnostics, diagnostics.count) else {
            throw MagentaRT3.Failure.native(Self.message(diagnostics, fallback: "Unable to load Magenta RT3."))
        }
        self.native = native
        self.engine = engine
    }

    deinit {
        native.destroy(engine)
    }

    func setStyle(_ style: MagentaRT3.Style) throws {
        let status: Int32
        switch style {
        case .text(let prompt):
            status = native.setText(engine, prompt, &diagnostics, diagnostics.count)
        case .audio(let url):
            let source = try MagentaRT3AudioFile(url: url, rate: 16_000, channels: 1)
            let samples = try source.read(maxFrames: 160_000)
            guard !samples.isEmpty else { throw MagentaRT3.Failure.invalid("The style file contains no audio.") }
            status = native.setStyleAudio(engine, samples, samples.count, &diagnostics, diagnostics.count)
        }
        guard status == 0 else {
            throw MagentaRT3.Failure.native(Self.message(diagnostics, fallback: "Unable to set the Magenta RT3 style."))
        }
    }

    func process(_ frame: [Float], controls: MagentaRT3.Controls) throws -> [Float]? {
        let options = mrt3_controls_t(
            temperature: controls.temperature, top_k: Int32(controls.topK),
            style_guidance: controls.styleGuidance, audio_guidance: controls.audioGuidance,
            role_guidance: controls.roleGuidance, role: controls.role.token,
            style_levels: Int32(controls.styleLevels)
        )
        let result = native.process(engine, frame, &generated, options, &diagnostics, diagnostics.count)
        guard result >= 0 else {
            throw MagentaRT3.Failure.native(Self.message(diagnostics, fallback: "Magenta RT3 inference failed."))
        }
        return result == 0 ? nil : generated
    }

    private static func message(_ buffer: [CChar], fallback: String) -> String {
        let message = String(decoding: buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
        return message.isEmpty ? fallback : message
    }
}
#endif
