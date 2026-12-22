// Local qualification adapter. Feed the same token IDs to both runtimes,
// bypassing CLI rendering and timing only the model's own decode phase.
import Foundation
import MediaIO
import MereRunDecode
import MereRunLFM3Model
import MLX

struct Picture: Decodable {
    let path: String
    let w, h, hb, wb: Int

    func encode(using model: LFM3Model) throws -> MLXArray {
        let grid = try LFM3ImageGrid(width: w, height: h)
        precondition(grid.width == wb && grid.height == hb, "Upstream and Swift image grids differ")
        let pixels = [UInt8](try Data(contentsOf: URL(fileURLWithPath: path)))
        precondition(pixels.count == w * h * 3)
        var rgba = [UInt8](repeating: 255, count: w * h * 4)
        for i in 0..<(w * h) {
            rgba[4 * i] = pixels[3 * i]
            rgba[4 * i + 1] = pixels[3 * i + 1]
            rgba[4 * i + 2] = pixels[3 * i + 2]
        }
        let original = try MediaImage(width: w, height: h, rgba8: rgba)
        let image = try MediaImageIO.bicubicResizedRGB(original, width: grid.width, height: grid.height)
        return try model.encodeImage(grid: grid, rgba: image.rgba8)
    }
}

struct Request: Decodable {
    let ids: [Int]
    let n, nodes, topK: Int
    let temperature, penalty: Float
    let seed: UInt64
    let image: Picture?

    func decode(using model: LFM3Model) throws -> Reply {
        let features = try image.map { [try $0.encode(using: model)] } ?? []
        let config = GenerationConfig(
            maxTokens: n, temperature: temperature, topK: topK, topP: 1, minP: 0,
            repetitionPenalty: penalty, repetitionContextSize: 64, penaltyPromptTokenCount: ids.count, topPPrefilter: 0
        )
        let result = try model.generate(prompt: ids, imageFeatures: features, config: config, seed: seed, nodes: nodes)
        let stats = result.stats
        // The upstream protocol includes EOS in the stream and charges the
        // first token to prefill. A one-token answer has zero decode steps.
        let tokens = result.tokens + (result.ended ? [LFM3Variant.eos] : [])
        precondition(tokens.count <= n && (result.ended || tokens.count == n))
        precondition(tokens.count == 1 || (stats.backend == .metal && stats.nodes == nodes))
        return Reply(
            tokens: tokens, n: tokens.count - 1, cycles: nodes == 0 ? 0 : stats.rounds,
            seconds: stats.decodeSeconds, prefill: stats.prefillSeconds + stats.firstTokenSeconds,
            backend: stats.backend.rawValue, vocab: stats.draftVocabulary, ranking: stats.draftRanking?.rawValue,
            accepted: stats.accepted,
            treeRounds: stats.treeRounds
        )
    }
}

struct Reply: Encodable {
    let tokens: [Int]
    let n, cycles: Int
    let seconds, prefill: Double
    let backend: String
    let vocab: Int
    let ranking: String?
    let accepted, treeRounds: Int
}

let root = URL(fileURLWithPath: CommandLine.arguments[1])
let variant = try LFM3Variant.read(from: root.appending(path: "config.json"))
// Hundreds of differently sized prompts and images otherwise leave unused
// buffers in the benchmark process. Live model and KV storage are separate.
Memory.cacheLimit = min(Memory.cacheLimit, 2 * 1_024 * 1_024 * 1_024)
let table = CommandLine.arguments.dropFirst(2).first.map { URL(fileURLWithPath: $0) }
let model = try LFM3Model(root: root, variant: variant, enableDraft: true, frequencyTable: table)
let decoder = JSONDecoder()
let encoder = JSONEncoder()
FileHandle.standardOutput.write(Data("READY\n".utf8))
while let line = readLine() {
    try autoreleasepool {
        let request = try decoder.decode(Request.self, from: Data(line.utf8))
        var data = try encoder.encode(request.decode(using: model))
        data.append(10)
        FileHandle.standardOutput.write(data)
    }
}
