#if os(macOS) && arch(arm64)
import Metal
import XCTest
@testable import MereRunNemoChonkModel

struct NemoMetalTestGPU {
    let device: MTLDevice
    let library: MTLLibrary
    let queue: MTLCommandQueue

    init() throws {
        guard NemoMetalDecoder.supported, let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Requires Apple9 GPU")
        }
        self.device = device
        library = try device.makeLibrary(source: NemoMetalSource.library, options: nil)
        queue = try XCTUnwrap(device.makeCommandQueue())
    }

    func buffer<T>(_ values: [T]) throws -> MTLBuffer {
        try values.withUnsafeBytes { bytes in
            try XCTUnwrap(device.makeBuffer(bytes: bytes.baseAddress!, length: bytes.count))
        }
    }

    func run(_ name: String, _ inputs: [MTLBuffer], _ threads: Int, _ mode: NemoMetalOperation.Mode,
             _ position: Int, _ rows: Int) throws {
        let op = NemoMetalOperation(pipelines: [try pipeline(name)], buffers: inputs, threads: threads,
                                    input: 0, output: 0, mode: mode)
        try encode([op], position: position, rows: rows)
    }

    func pipeline(_ name: String, in source: MTLLibrary? = nil) throws -> MTLComputePipelineState {
        let fn = try XCTUnwrap((source ?? library).makeFunction(name: name))
        return try device.makeComputePipelineState(function: fn)
    }

    func encode(_ ops: [NemoMetalOperation], position: Int = 0, rows: Int) throws {
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        for op in ops { op.encode(encoder, position: position, rows: rows) }
        encoder.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertEqual(cmd.status, .completed)
    }
}
#endif
