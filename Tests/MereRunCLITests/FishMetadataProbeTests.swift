import Foundation
import MereRunMLXTestSupport
import Tokenizers
import XCTest
@testable import AudioFishRealtimeModel

final class FishMetadataProbeTests: MLXTestCase {
    // Opt-in comparison against upstream metadata only. No model weights are required.
    private func root(_ component: String) throws -> URL {
        guard let base = ProcessInfo.processInfo.environment["FISH_REALTIME_REFERENCE_ROOT"] else {
            throw XCTSkip("Set FISH_REALTIME_REFERENCE_ROOT to the parent of the atd and thinker metadata directories.")
        }
        return URL(fileURLWithPath: base).appending(path: component)
    }

    func testReferenceEvents() throws {
        struct Row: Decodable { let raw, aggregated, decoded: String; let probs: [String: Double] }
        let path = try root("atd").appending(path: "examples/reference_chunks_preroll4.jsonl").path
        let rows = try String(contentsOfFile: path, encoding: .utf8).split(separator: "\n")
        var d = TurnDecoder()
        for row in rows {
            let data = try JSONDecoder().decode(Row.self, from: Data(row.utf8))
            let agg = d.aggregate(try XCTUnwrap(TurnToken(rawValue: data.raw)),
                probabilities: try TurnToken.allCases.map { try XCTUnwrap(data.probs[$0.rawValue]) })
            XCTAssertEqual(agg.rawValue, data.aggregated)
            XCTAssertEqual(d.decode(agg).rawValue, data.decoded)
        }
        XCTAssertEqual(rows.count, 26)
    }

    func testActualTokenizer() async throws {
        let t = try await AutoTokenizer.from(modelFolder: root("thinker"))
        let sample = "<|im_start|>user\n<|audio_start|><|audio_end|><|im_end|>\n<|im_start|>assistant\n<think>\n</think>\nHello."
        let ids = t.encode(text: sample, addSpecialTokens: false)
        XCTAssertTrue(ids.contains(248070))
        XCTAssertEqual(t.decode(tokens: ids, skipSpecialTokens: false), sample)
    }

    func testParameterNames() throws {
        struct Index: Decodable { let weight_map: [String: String] }
        for name in ["atd", "thinker"] {
            let root = try root(name)
            let config = try FishConfiguration.load(root)
            let model = try FishModel(config: config)
            let file = root.appending(path: "model.safetensors.index.json")
            let index = try JSONDecoder().decode(Index.self, from: Data(contentsOf: file))
            let names = Array(index.weight_map.keys)
            let plan = try model.weightPlan(names, component: config.component)
            XCTAssertEqual(plan.filter(\.expert).count, name == "atd" ? 0 : 80)
            let incomplete = names.filter { $0 != "audio_encoder.proj2.weight" }
            XCTAssertThrowsError(try model.weightPlan(incomplete, component: config.component))
        }
    }
}
