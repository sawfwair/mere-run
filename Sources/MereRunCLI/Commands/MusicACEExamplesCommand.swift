import ArgumentParser
import Foundation

struct MusicACEExamples: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "ace-examples", abstract: "List the built-in ACE Music V1 Flash examples.",
        discussion: "ACE Music · acemusic.ai"
    )
    @Option(name: .long, help: "Filter by language code.") var language: String?
    @Option(name: .long, help: "Filter by genre family.") var family: String?
    @Flag(name: .long, help: "Print complete example requests as JSON.") var json = false

    struct Example: Codable {
        let id: String
        let language: String
        let family: String
        let style: String
        let caption: String
        let lyrics: String
    }

    static func list() throws -> [Example] {
        guard let file = Bundle.module.url(forResource: "ACEMusicExamples", withExtension: "json") else {
            throw ValidationError("The built-in ACE Music examples are missing.")
        }
        return try JSONDecoder().decode([Example].self, from: Data(contentsOf: file))
    }

    static func find(_ id: String) throws -> Example {
        guard let example = try list().first(where: { $0.id == id }) else {
            throw ValidationError("Unknown ACE Music example \(id).")
        }
        return example
    }

    func run() throws {
        let examples = try Self.list().filter { example in
            (language.map { example.language.caseInsensitiveCompare($0) == .orderedSame } ?? true)
                && (family.map { example.family.caseInsensitiveCompare($0) == .orderedSame } ?? true)
        }
        if json {
            print(String(decoding: try JSONEncoder().encode(examples), as: UTF8.self))
        } else {
            for example in examples { print("\(example.id)\t\(example.language)\t\(example.family)\t\(example.style)") }
        }
    }
}
