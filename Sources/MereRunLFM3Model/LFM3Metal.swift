#if os(macOS)
import Foundation
import MereRunTensor
import Metal
import MLX

/// Shared immutable weights alias MLX storage. Scratch and history belong to
/// a single request and use tracked resources on a serial compute encoder.
struct LFM3Buffer {
    let storage: any MTLBuffer
    let offset: Int

    init(_ device: any MTLDevice, bytes: Int) throws {
        guard let storage = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw LFM3Error("cannot allocate \(bytes) bytes of Metal storage")
        }
        self.storage = storage
        offset = 0
    }

    init(_ device: any MTLDevice, _ array: MLXArray) throws {
        let view = try M5NativeArrayBuffer(contiguous(array), device: device)
        storage = view.buffer
        offset = view.offset
    }

    private init(storage: any MTLBuffer, offset: Int) {
        self.storage = storage
        self.offset = offset
    }

    func skipping(bytes: Int) -> Self {
        precondition(bytes >= 0 && offset + bytes < storage.length)
        return Self(storage: storage, offset: offset + bytes)
    }

    func write<T>(_ values: [T]) {
        values.withUnsafeBytes { bytes in
            precondition(offset + bytes.count <= storage.length)
            if let start = bytes.baseAddress {
                storage.contents().advanced(by: offset).copyMemory(from: start, byteCount: bytes.count)
            }
        }
    }

    func read<T>(_ type: T.Type, count: Int) -> [T] {
        precondition(offset + count * MemoryLayout<T>.stride <= storage.length)
        let pointer = storage.contents().advanced(by: offset).assumingMemoryBound(to: type)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }
}

final class LFM3Metal {
    let device: any MTLDevice
    let queue: any MTLCommandQueue
    private let pipelines: [String: any MTLComputePipelineState]

    init(device: any MTLDevice) throws {
        self.device = device
        guard let queue = device.makeCommandQueue() else { throw LFM3Error("cannot create Metal queue") }
        self.queue = queue
        let source = [LFM3MetalQ4.nativeSource, Self.sampling, Self.operators, Self.attention, Self.draft, Self.embedding].joined(separator: "\n")
        let options = MTLCompileOptions()
        if #available(macOS 26, *) { options.languageVersion = .version4_0 }
        options.mathMode = .safe
        let library = try device.makeLibrary(source: source, options: options)
        var pipelines = [String: any MTLComputePipelineState]()
        for name in library.functionNames {
            guard let function = library.makeFunction(name: name) else {
                throw LFM3Error("missing Metal kernel \(name)")
            }
            pipelines[name] = try device.makeComputePipelineState(function: function)
        }
        self.pipelines = pipelines
    }

    struct Pass {
        let encoder: any MTLComputeCommandEncoder
        let kernels: LFM3Metal

        func call(_ name: String, _ buffers: [LFM3Buffer], _ parameters: [UInt32] = [],
                  groups: Int, rows: Int = 1, threads: Int = 32) {
            encoder.setComputePipelineState(kernels.pipelines[name]!)
            for (index, buffer) in buffers.enumerated() {
                encoder.setBuffer(buffer.storage, offset: buffer.offset, index: index)
            }
            if !parameters.isEmpty {
                parameters.withUnsafeBytes { bytes in
                    encoder.setBytes(bytes.baseAddress!, length: bytes.count, index: buffers.count)
                }
            }
            encoder.dispatchThreadgroups(MTLSize(width: groups, height: rows, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        }
    }

    func submit(_ encode: (Pass) -> Void) throws {
        try autoreleasepool {
            guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else {
                throw LFM3Error("cannot create Metal command buffer")
            }
            encode(Pass(encoder: encoder, kernels: self))
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
        }
    }
}
#endif
