#if os(macOS) && arch(arm64)
import Metal
import XCTest
@testable import MereRunNemoChonkModel

final class NemoMetalPrefillTests: XCTestCase {
    func testProjectionTilesMatchFourRows() throws {
        let gpu = try NemoMetalTestGPU()
        let width = 768
        let values = (0..<4*width).map { Float(($0*19)%97-48) / 101 }
        let input = try gpu.buffer(Array(repeating: values, count: NemoMetalDecoder.prefillRows/4).flatMap { $0 })
        for (name, height, rows) in [("linear", 4, 8), ("linear", 24, 12), ("linear", 72, 20),
                                     ("square", 384, 28), ("router", 512, NemoMetalDecoder.prefillRows)] {
            let weights = try gpu.buffer((0..<width*height).map { UInt16(0x3b00 + $0 % 291) })
            let output = try gpu.buffer([Float](repeating: .nan, count: height*rows))
            let pipelines = try ["1", "2", "4", "Tile"].map { try gpu.pipeline(name + $0) }
            let op = NemoMetalOperation(pipelines: pipelines, buffers: [input, weights, output],
                                        threads: height*32, input: width, output: height, mode: .matrix)
            try gpu.encode([op], rows: 4)
            let expected = Data(bytes: output.contents(), count: 4*height*4)
            try gpu.encode([op], rows: rows)
            for offset in stride(from: 0, to: rows*height*4, by: expected.count) {
                XCTAssertEqual(Data(bytes: output.contents().advanced(by: offset), count: expected.count), expected)
            }
        }
    }

    func testConvolutionKeepsHistoryAcrossWideBatchesAndRejection() throws {
        let gpu = try NemoMetalTestGPU()
        let width = 256
        let rows = NemoMetalDecoder.prefillRows
        let input = try gpu.buffer([Float](repeating: 0, count: rows*width))
        let history = try gpu.buffer([Float](repeating: .nan, count: NemoMetalPlan.historyRows*width))
        let output = try gpu.buffer([Float](repeating: 0, count: rows*width))
        let filter = try gpu.buffer([UInt16](repeating: 0x3f80, count: width*4))
        let op = try NemoMetalOperation(pipelines: [gpu.pipeline("conv")], buffers: [input, filter, history, output],
                                        threads: width, input: width, output: 0, mode: .rows)
        var values = [Float]()
        for n in [rows, rows, 12, 2, 1, 1] {
            let position = values.count
            for r in 0..<n {
                let x = n == 2 && r == 1 ? Float(100) : Float((position+r)%7)
                values.append(x)
                input.contents().assumingMemoryBound(to: Float.self)[r*width] = x
            }
            try gpu.encode([op], position: position, rows: n)
            for r in 0..<n {
                let sum = values[...(position+r)].suffix(4).reduce(0, +)
                let y = output.contents().assumingMemoryBound(to: Float.self)[r*width]
                XCTAssertEqual(y, sum/(1+exp(-sum)), accuracy: 0.0001)
            }
            if n == 2 { values.removeLast() }
        }
    }

    func testGroupedExpertsPreserveSlotsAndProjections() throws {
        let gpu = try NemoMetalTestGPU()
        let rows = NemoMetalDecoder.prefillRows
        let count = rows*10
        // Four rare experts get one, two, three and four slots respectively.
        var ids = (0..<count).map { UInt32($0%10) }
        for i in 0..<4 {
            for r in 0...i { ids[r*10+i] = UInt32(10+i) }
        }
        let slots = try gpu.buffer(ids)
        let jobs = try gpu.buffer([UInt32](repeating: 0, count: count*6))
        let dispatch = try gpu.buffer([UInt32](repeating: 0, count: 6))
        let route = try NemoMetalOperation(pipelines: [gpu.pipeline("groupRoutes")],
                                           buffers: [slots, jobs, dispatch], threads: 256, input: 0, output: 0, mode: .routes)
        let pattern = (0..<4096).map { UInt8(truncatingIfNeeded: $0*131 + $0/23) }
        let packed = try gpu.buffer(Array(repeating: pattern, count: 14*768/2).flatMap { $0 })
        let scaleBytes = (0..<14).flatMap { expert in
            [UInt8](repeating: UInt8(110+expert), count: 768*4096/32)
        }
        let scales = try gpu.buffer(scaleBytes)
        for (width, height) in [(768, 4096), (4096, 768)] {
            let n = (width == 768 ? rows : count)*width
            let input = try gpu.buffer((0..<n).map { Float($0%71-31) / 101 })
            let output = try gpu.buffer([Float](repeating: 0, count: height*count))
            var op = try NemoMetalOperation(pipelines: [gpu.pipeline("expert")], buffers: [input, packed, scales, slots, output],
                                             threads: height*10*32, input: width, output: height, mode: .rows)
            try gpu.encode([op], rows: rows)
            let expected = Data(bytes: output.contents(), count: height*count*4)
            memset(output.contents(), 0xff, expected.count)
            op.prefillExpert = (try gpu.pipeline("groupedExpert"), jobs, dispatch)
            try gpu.encode([route, op], rows: rows)
            XCTAssertEqual(Data(bytes: output.contents(), count: expected.count), expected)
        }
    }
}
#endif
