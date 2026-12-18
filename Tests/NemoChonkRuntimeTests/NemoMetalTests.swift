#if os(macOS) && arch(arm64)
import Foundation
import Metal
import MLX
import MereRunMLXTestSupport
import XCTest
@testable import MereRunNemoChonkModel

final class NemoMetalTests: MLXTestCase {
    func testHeadLayout() throws {
        let all = NemoChonkCheckpoint.expectedTensors(draft: true)
        let head = all.filter { $0.name.hasPrefix("mtp_") }
        XCTAssertEqual(head.first { $0.name == "mtp_linear.weight" }?.shape, [3072, 6144])
        XCTAssertEqual(head.first { $0.name == "mtp_layers.0.experts.w1.weight" }?.keys.count, 512)
        XCTAssertFalse(head.contains { $0.name.contains("connection") || $0.name.contains("reader") })
        if let path = ProcessInfo.processInfo.environment["MERERUN_NEMOCHONK_CHECKPOINT_ROOT"] {
            try NemoChonkCheckpoint.visit(root: URL(fileURLWithPath: path), metadataOnly: true, draft: true) { _, _ in
                XCTFail("Metadata validation must not load weights.")
            }
        }
    }

    func testMetalPipelinesCompile() throws {
        guard NemoMetalDecoder.supported, let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Apple9 GPU") }
        let source = [NemoMetalSource.algebra, NemoMetalSource.attention, NemoMetalSource.draft].joined(separator: "\n")
        let library = try device.makeLibrary(source: source, options: nil)
        for name in library.functionNames {
            let function = try XCTUnwrap(library.makeFunction(name: name))
            let pipeline = try device.makeComputePipelineState(function: function)
            XCTAssertEqual(pipeline.threadExecutionWidth, 32)
        }
    }

    func testNativeUpProjectionUsesOriginalE2M1AndGroupScales() throws {
        guard NemoMetalDecoder.supported, let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Apple9 GPU") }
        let library = try device.makeLibrary(source: NemoMetalSource.algebra, options: nil)
        let kernel = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "expert")))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let command = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        // Ten selected rows, each testing a different signed nibble, with
        // independent block scales. First and last entries straddle the row.
        var x = [Float](repeating: 0, count: 768)
        x[0] = 1
        x[767] = 2
        var packed = [UInt8](repeating: 0, count: 10*384)
        var scales = [UInt8](repeating: 127, count: 10*24)
        for i in 0..<10 {
            packed[i*384] = UInt8(i)
            packed[i*384+383] = 0x20
            scales[i*24+23] = 128
        }
        func buffer<T>(_ values: [T]) throws -> MTLBuffer {
            try values.withUnsafeBytes { raw in
                try XCTUnwrap(device.makeBuffer(bytes: raw.baseAddress!, length: raw.count))
            }
        }
        let results = try buffer([Float](repeating: 0, count: 10))
        let op = try NemoMetalOperation(pipelines: [kernel], buffers: [
            buffer(x), buffer(packed), buffer(scales), buffer((0..<10).reversed().map(UInt32.init)), results,
        ], threads: 320, input: 768, output: 1, mode: .rows)
        op.encode(encoder, position: 0, rows: 1)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed)
        let e2m1: [Float] = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5]
        for i in 0..<10 {
            let expected = 16 * tanh((e2m1[9-i] + 4) / 16)
            let actual = results.contents().load(fromByteOffset: 4*i, as: Float.self)
            XCTAssertEqual(actual, expected * expected, accuracy: expected * expected * 0.005)
        }
    }

    // Tekken v15, low effort. Keep the target and verifier inputs identical.
    private let prefix = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3]
    private let prompts = [
        [19089, 1263, 60816, 2663, 1721, 92194, 1351, 5574, 1398, 35787, 1413, 26787, 1327, 22106, 1046, 4],
        [212988, 4087, 1263, 18263, 8299, 1320, 9031, 10949, 1046, 4],
    ]

    func testInstalledMetalVerification() throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["MERERUN_NEMOCHONK_CHECKPOINT_ROOT"], env["MERERUN_TEST_NEMOCHONK_METAL"] == "1" else {
            throw XCTSkip("Set MERERUN_TEST_NEMOCHONK_METAL=1 and the checkpoint root for the resident-model comparison.")
        }
        let decoder = try NemoMetalDecoder(root: URL(fileURLWithPath: path), draft: true)
        let length = 64
        func run(_ prompt: [Int], _ draft: Bool) throws -> ([Int], Double) {
            let logits = try decoder.prefill(prompt, limit: prompt.count + length, speculate: draft)
            var ids = [argMax(logits).item(Int.self)]
            let start = Date()
            while ids.count < length && ids.last != 2 {
                let output = try decoder.step(ids.last!)
                ids.append(argMax(output).item(Int.self))
            }
            return (ids, Double(ids.count - 1) / Date().timeIntervalSince(start))
        }
        let warm = try run(prefix + [39643, 1724, 15473, 21618, 1046, 4], true)
        XCTAssertEqual(warm.0.last, 2)
        XCTAssertTrue(warm.0.contains(9372)) // "OK"
        var hits = 0, guesses = 0
        var references = [[Int]: [Int]]()
        for mode in [false, true, false] {
            for index in 0..<6 {
                let prompt = prefix + prompts[index % prompts.count]
                let (ids, speed) = try run(prompt, mode)
                XCTAssertGreaterThan(Set(ids).count, 6)
                if let expected = references[prompt] { XCTAssertEqual(ids, expected) }
                else { references[prompt] = ids }
                hits += decoder.accepted
                guesses += decoder.drafted
                if index < 2 { NSLog("nemo_output %d %@", index, ids.description) }
                NSLog("nemo_trial %d %d %.3f %d %d %d", mode ? 1 : 0, index, speed,
                      decoder.drafted, decoder.accepted, ids.count)
            }
        }
        XCTAssertGreaterThan(hits, 0)
        XCTAssertLessThan(hits, guesses)
    }

    func testInstalledMLXControl() throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["MERERUN_NEMOCHONK_CHECKPOINT_ROOT"], env["MERERUN_TEST_NEMOCHONK_MLX"] == "1" else {
            throw XCTSkip("Set MERERUN_TEST_NEMOCHONK_MLX=1 and the checkpoint root to measure the reference.")
        }
        let model = try NemoChonkModel(root: URL(fileURLWithPath: path))
        for index in -1..<6 {
            let prompt = index < 0 ? prefix + [39643, 1724, 15473, 21618, 1046, 4] : prefix + prompts[index % prompts.count]
            let cache = NemoChonkCache()
            let x = model.embed(MLXArray(prompt.map(Int32.init)))
            let logits = try model.forward(x, cache: cache)
            var ids = [argMax(logits).item(Int.self)]
            let start = Date()
            while ids.count < 64 && ids.last != 2 {
                let input = model.embed(MLXArray([Int32(ids.last!)]))
                let output = try model.forward(input, cache: cache)
                ids.append(argMax(output).item(Int.self))
            }
            let rate = Double(ids.count - 1) / Date().timeIntervalSince(start)
            if index >= 0 {
                XCTAssertGreaterThan(Set(ids).count, 6)
                if index < 2 { NSLog("nemo_output %d %@", index, ids.description) }
                NSLog("nemo_mlx %d %.3f %d", index, rate, ids.count)
            }
        }
    }
}
#endif
