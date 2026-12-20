#if os(macOS) && arch(arm64)
import Metal
import MLX
import MereRunMLXTestSupport
import XCTest
@testable import MereRunNemoChonkModel

final class NemoMetalVisionTests: MLXTestCase {
    private func run(_ gpu: NemoMetalTestGPU, _ body: (NemoVisionKernels, MTLComputeCommandEncoder) -> Void) throws {
        let kernels = try NemoVisionKernels(device: gpu.device)
        let command = try XCTUnwrap(gpu.queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        body(kernels, encoder)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed)
    }

    private func floats(_ buffer: MTLBuffer) -> [Float] {
        let values = buffer.contents().assumingMemoryBound(to: UInt16.self)
        return (0..<buffer.length/2).map { Float(bitPattern: UInt32(values[$0]) << 16) }
    }

    private func image() -> NemoChonkImage {
        let bytes = (0..<(83*51*4)).map { UInt8(truncatingIfNeeded: $0*73 + $0/17) }
        return NemoChonkImage(rgba: bytes, width: 83, height: 51)
    }

    func testInstalledVisionFeaturesMatchMLX() throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["MERERUN_NEMOCHONK_CHECKPOINT_ROOT"], env["MERERUN_TEST_NEMOCHONK_METAL"] == "1" else {
            throw XCTSkip("Enable the installed NemoChonk Metal tests for the full vision tower.")
        }
        let root = URL(fileURLWithPath: path)
        let gpu = try NemoMetalTestGPU()
        let input = image()
        var storage = [String: MLXArray]()
        try NemoChonkCheckpoint.visit(root: root, metadataOnly: false, draft: false, include: { $0.isVision }) { spec, data in
            storage[spec.name] = MLXArray(data, spec.shape, dtype: spec.dtype)
        }
        let reference = NemoChonkModel(weights: Weights(storage: storage))
        let expected = try reference.imageFeatures(input).asType(.float32).asArray(Float.self)
        let tower = try NemoMetalVision(root: root, queue: gpu.queue)
        let ids = try gpu.buffer([UInt32](repeating: 0, count: 8))
        let table = try gpu.buffer([UInt16](repeating: 0, count: 3072))
        let result = try tower.prompt(ids: ids, table: table, count: 8, images: [(0, input)])
        let copy = try gpu.buffer([UInt16](repeating: 0, count: 8*3072))
        let command = try XCTUnwrap(gpu.queue.makeCommandBuffer())
        let blit = try XCTUnwrap(command.makeBlitCommandEncoder())
        blit.copy(from: result.embeddings, sourceOffset: 0, to: copy, destinationOffset: 0, size: copy.length)
        blit.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed)
        let actual = floats(copy)
        for i in 0..<6 {
            let offset = (i+i/3)*3072
            var dot: Double = 0, aa: Double = 0, bb: Double = 0
            for j in 0..<3072 {
                let a = Double(actual[offset+j]), b = Double(expected[i*3072+j])
                dot += a*b
                aa += a*a
                bb += b*b
            }
            XCTAssertGreaterThan(dot/sqrt(aa*bb), 0.98, "image cell \(i)")
        }
    }

    func testAlphaResizeAndPatchOrderMatchMLX() throws {
        let gpu = try NemoMetalTestGPU()
        let input = image()
        let reference = input.pixels.reshaped(4, 14, 6, 14, 3).transposed(0, 2, 4, 1, 3)
            .asType(.float32).asArray(Float.self)
        let rgba = try gpu.buffer(input.rgba)
        let output = try gpu.buffer([UInt16](repeating: .max, count: reference.count))
        try run(gpu) { kernels, encoder in
            kernels.run(encoder, "visionPixels", [rgba, output], 84*56, 83, 51, 84, 56)
        }
        let errors = zip(floats(output), reference).map { abs($0 - $1) }
        XCTAssertTrue(errors.allSatisfy { $0 <= 0.016 })
    }

    func testBFloatProjectionTilesAndTransposedWeights() throws {
        let gpu = try NemoMetalTestGPU()
        let size = 64
        let values = (0..<(size*size)).map { UInt16(0x3e00 + $0%257) }
        var weights = [UInt16](repeating: 0, count: values.count)
        for i in 0..<size { weights[i*size + size-1-i] = 0x3f80 }
        let input = try gpu.buffer(values)
        let w = try gpu.buffer(weights)
        let y = try gpu.buffer([UInt16](repeating: .max, count: values.count))
        try run(gpu) { kernels, encoder in
            kernels.linear(encoder, input, w, y, size, size, size)
        }
        let out = y.contents().assumingMemoryBound(to: UInt16.self)
        for i in values.indices {
            XCTAssertEqual(out[i], values[i/size*size + size-1-i%size])
        }
    }

    func testAttentionIncludesFuturePatchesAndMasksLastTile() throws {
        let gpu = try NemoMetalTestGPU()
        let n = 36, width = 2048
        let q = try gpu.buffer([UInt16](repeating: 0x3f80, count: 64*width))
        var k = [UInt16](repeating: 0, count: 64*width)
        var v = k
        for row in n-1..<64 {
            for j in 0..<width {
                k[row*width+j] = row == n-1 ? 0x3e00 : 0x4000
                v[row*width+j] = row == n-1 ? 0x3f80 : 0x4100
            }
        }
        let keys = try gpu.buffer(k), values = try gpu.buffer(v)
        let out = try gpu.buffer([UInt16](repeating: .max, count: 64*width))
        try run(gpu) { kernels, encoder in
            kernels.run(encoder, "visionAttention", [q, keys, values, out], 64/8*16*32, n)
        }
        let weight = exp(Float(16)/sqrt(Float(128)))
        let expected = weight / (35 + weight)
        XCTAssertTrue(floats(out).prefix(n*width).allSatisfy { abs($0-expected) < 0.001 })
    }

    func testMergeAndInsertionPreserveBreaksAndAdjacentText() throws {
        let gpu = try NemoMetalTestGPU()
        var source = [UInt16](repeating: 0, count: 24*2048)
        for i in source.indices { source[i] = UInt16(i) }
        let x = try gpu.buffer(source)
        let merged = try gpu.buffer([UInt16](repeating: .max, count: source.count))
        let table = try gpu.buffer([UInt16](repeating: 42, count: 3072))
        let ids = try gpu.buffer([UInt32](repeating: 0, count: 18))
        let positions = try gpu.buffer([UInt32](repeating: .max, count: 18))
        let prompt = try gpu.buffer([UInt16](repeating: .max, count: 18*3072))
        try run(gpu) { kernels, encoder in
            kernels.run(encoder, "visionPrompt", [ids, table, positions, prompt], 18*3072, 18)
            kernels.run(encoder, "visionMerge", [x, merged], source.count, 6, 0, 3)
            kernels.run(encoder, "visionInsert", [merged, prompt], 6*3072, 6, 2, 3)
            kernels.run(encoder, "visionInsert", [merged, prompt], 4*3072, 4, 11, 2)
        }
        let m = merged.contents().assumingMemoryBound(to: UInt16.self)
        for cell in 0..<6 {
            let origin = cell/3*12 + cell%3*2
            for (i, offset) in [0, 1, 6, 7].enumerated() {
                XCTAssertEqual(m[cell*8192+4*521+i], UInt16((origin+offset)*2048+521))
            }
        }
        let p = prompt.contents().assumingMemoryBound(to: UInt16.self)
        for i in 0..<18 { XCTAssertEqual(positions.contents().assumingMemoryBound(to: UInt32.self)[i], UInt32(i)) }
        for i in [0, 1, 5, 9, 10, 13, 16, 17] { XCTAssertEqual(p[i*3072], 42) }
        for (cell, i) in [2, 3, 4, 6, 7, 8].enumerated() { XCTAssertEqual(p[i*3072], m[cell*3072]) }
        for (cell, i) in [11, 12, 14, 15].enumerated() { XCTAssertEqual(p[i*3072], m[cell*3072]) }
    }
}
#endif
