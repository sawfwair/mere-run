#if os(macOS) && arch(arm64)
import Foundation
import Metal

/// Prefill-only lookup table. Both embed and the MTP pairing kernel take
/// (indices, table) first. The original token IDs remain the sampler history.
struct NemoMetalPrompt {
    let positions: MTLBuffer
    let embeddings: MTLBuffer

    func binding(_ operations: [NemoMetalOperation]) -> [NemoMetalOperation] {
        var result = operations
        result[0].buffers[0] = positions
        result[0].buffers[1] = embeddings
        return result
    }
}

struct NemoVisionKernels {
    let states: [String: MTLComputePipelineState]

    init(device: MTLDevice) throws {
        let library = try device.makeLibrary(source: NemoMetalSource.vision, options: nil)
        var pipelines = [String: MTLComputePipelineState]()
        for name in library.functionNames {
            pipelines[name] = try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
        }
        states = pipelines
    }

    func run(_ encoder: MTLComputeCommandEncoder, _ name: String, _ buffers: [MTLBuffer],
             _ count: Int, _ x: Int, _ y: Int = 0, _ z: Int = 0, _ w: Int = 0) {
        let state = states[name]!
        encoder.setComputePipelineState(state)
        for (i, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: i) }
        var shape = SIMD4<UInt32>(UInt32(x), UInt32(y), UInt32(z), UInt32(w))
        encoder.setBytes(&shape, length: 16, index: 29)
        let threads = name == "visionNorm" ? 256 : 128
        encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }

    func linear(_ encoder: MTLComputeCommandEncoder, _ x: MTLBuffer, _ weight: MTLBuffer,
                _ y: MTLBuffer, _ rows: Int, _ input: Int, _ output: Int) {
        run(encoder, "visionLinear", [x, weight, y], rows/32*output, rows, 0, input, output)
    }
}

/// The tower is loaded once, on the first image in a Metal session. Scratch
/// storage is bounded by one image, even for interleaved multi-image prompts.
final class NemoMetalVision {
    private let queue: MTLCommandQueue
    private let kernels: NemoVisionKernels
    private let weights: [String: MTLBuffer]

    init(root: URL, queue: MTLCommandQueue) throws {
        self.queue = queue
        kernels = try NemoVisionKernels(device: queue.device)
        weights = try NemoMetalPlan.loadWeights(device: queue.device, root: root, draft: false, vision: true)
    }

    private func buffer(_ elements: Int) throws -> MTLBuffer {
        guard let buffer = queue.device.makeBuffer(length: elements*2, options: .storageModePrivate) else {
            throw NemoChonkError("Metal vision allocation failed.")
        }
        return buffer
    }

    func prompt(ids: MTLBuffer, table: MTLBuffer, count: Int, images: [NemoChonkImagePlacement]) throws -> NemoMetalPrompt {
        let result = try NemoMetalPrompt(positions: buffer(count*2), embeddings: buffer(count*3072))
        try queue.nemoSubmit { encoder in
            kernels.run(encoder, "visionPrompt", [ids, table, result.positions, result.embeddings], count*3072, count)
        }
        for (start, image) in images {
            guard start >= 0, start <= count - image.rows*(image.columns+1) else {
                throw NemoChonkError("Image grid exceeds the Metal prompt.")
            }
            try autoreleasepool {
                try encode(image, into: result.embeddings, start: start)
            }
        }
        return result
    }

    private func encode(_ image: NemoChonkImage, into prompt: MTLBuffer, start: Int) throws {
        let cells = image.rows * image.columns
        let patches = cells * 4
        // The last tile is zero-padded. Only real patches participate as keys.
        let rows = (patches+31)/32*32
        let mergedRows = (cells+31)/32*32
        let hidden = try buffer(rows*2048)
        let x = try buffer(rows*2048)
        let q = try buffer(rows*2048)
        let k = try buffer(rows*2048)
        let v = try buffer(rows*2048)
        let gate = try buffer(rows*6144)
        let up = try buffer(rows*6144)
        try patch(image, count: patches, rows: rows, pixels: x, projected: q, hidden: hidden)
        for index in 0..<30 {
            let prefix = "vision_encoder.transformer.layers.\(index)."
            func w(_ name: String) -> MTLBuffer { weights[prefix + name + ".weight"]! }
            try queue.nemoSubmit { encoder in
                kernels.run(encoder, "visionNorm", [hidden, w("attention_norm"), x], rows*256, rows)
                kernels.linear(encoder, x, w("attention.wq"), q, rows, 2048, 2048)
                kernels.linear(encoder, x, w("attention.wk"), k, rows, 2048, 2048)
                kernels.linear(encoder, x, w("attention.wv"), v, rows, 2048, 2048)
                kernels.run(encoder, "visionRotate", [q, k], patches*1024, patches, 0, image.columns*2)
                kernels.run(encoder, "visionAttention", [q, k, v, x], rows/8*16*32, patches)
                kernels.linear(encoder, x, w("attention.wo"), q, rows, 2048, 2048)
                kernels.run(encoder, "visionAdd", [hidden, q], rows*2048, rows)
                kernels.run(encoder, "visionNorm", [hidden, w("ffn_norm"), x], rows*256, rows)
                kernels.linear(encoder, x, w("feed_forward.w1"), gate, rows, 2048, 6144)
                kernels.linear(encoder, x, w("feed_forward.w3"), up, rows, 2048, 6144)
                kernels.run(encoder, "visionSwiGLU", [gate, up], rows*6144, rows)
                kernels.linear(encoder, gate, w("feed_forward.w2"), x, rows, 6144, 2048)
                kernels.run(encoder, "visionAdd", [hidden, x], rows*2048, rows)
            }
        }
        // Small images may have fewer than 32 merged rows. Reserve a full
        // merger tile and keep the two adapter projections in separate buffers.
        let merged = try buffer(mergedRows*8192)
        try queue.nemoSubmit { encoder in
            kernels.run(encoder, "visionNorm", [hidden, weights["pre_mm_projector_norm.weight"]!, x], patches*256, patches)
            kernels.run(encoder, "visionMerge", [x, merged], cells*8192, cells, 0, image.columns)
            kernels.linear(encoder, merged, weights["patch_merger.merging_layer.weight"]!, q, mergedRows, 8192, 2048)
            kernels.linear(encoder, q, weights["vision_language_adapter.w_in.weight"]!, gate, mergedRows, 2048, 3072)
            kernels.run(encoder, "visionGELU", [gate], cells*3072, cells)
            kernels.linear(encoder, gate, weights["vision_language_adapter.w_out.weight"]!, up, mergedRows, 3072, 3072)
            kernels.run(encoder, "visionInsert", [up, prompt], cells*3072, cells, start, image.columns)
        }
    }

    private func patch(_ image: NemoChonkImage, count: Int, rows: Int, pixels: MTLBuffer,
                       projected: MTLBuffer, hidden: MTLBuffer) throws {
        guard let rgba = image.rgba.withUnsafeBytes({ bytes in
            queue.device.makeBuffer(bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared)
        }) else { throw NemoChonkError("Metal image upload failed.") }
        try queue.nemoSubmit { encoder in
            kernels.run(encoder, "visionPixels", [rgba, pixels], count*196,
                        image.width, image.height, image.columns*28, image.rows*28)
            kernels.run(encoder, "visionPatch", [pixels, weights["vision_encoder.patch_conv.weight"]!, projected],
                        rows*2048*32, count)
            kernels.run(encoder, "visionNorm", [projected, weights["vision_encoder.ln_pre.weight"]!, hidden], rows*256, rows)
        }
    }
}
#endif
