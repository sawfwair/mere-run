#if os(macOS) && arch(arm64)
import Metal

/// Tile query rows, never the visible history. Each selection sees all
/// causal keys and writes its own contiguous slice of the attention IDs.
struct NemoMetalIndex {
    static let rankCount = 16 * 1024 * 1024
    static let stripe = 4096
    static let histogramCount = (rankCount / stripe + NemoMetalPrefill.rows) * 256

    let select: MTLComputePipelineState
    let histogram: MTLComputePipelineState
    let threshold: MTLComputePipelineState
    let count: MTLComputePipelineState
    let offsets: MTLComputePipelineState
    let scatter: MTLComputePipelineState
    let matrix: MTLComputePipelineState?
    let pack: MTLComputePipelineState?

    init(_ kernels: [String: MTLComputePipelineState]) {
        select = kernels["selectKeys"]!
        histogram = kernels["keyHistogram"]!
        threshold = kernels["keyThreshold"]!
        count = kernels["keyCounts"]!
        offsets = kernels["keyOffsets"]!
        scatter = kernels["keyScatter"]!
        matrix = kernels["indexPrompt"]
        pack = kernels["packRows"]
    }

    static func tileRows(span: Int) -> Int {
        // Keep full groups of 16 queries for the prompt matrix kernel.
        min(NemoMetalPrefill.rows, rankCount / span / 16 * 16)
    }

    func encode(_ encoder: MTLComputeCommandEncoder, op: NemoMetalOperation, position: Int, rows: Int) {
        let span = position + rows
        let tile = Self.tileRows(span: span)
        let stripes = (span + Self.stripe - 1) / Self.stripe
        let group = MTLSize(width: 256, height: 1, depth: 1)
        let wide = span > 32_768 && rows.isMultiple(of: 16)
        if wide, let pack {
            encoder.setComputePipelineState(pack)
            encoder.setBuffer(op.buffers[0], offset: 0, index: 0)
            encoder.setBuffer(op.buffers[7], offset: 0, index: 1)
            encoder.dispatchThreads(MTLSize(width: rows*512/4, height: 1, depth: 1), threadsPerThreadgroup: group)
        }
        for start in stride(from: 0, to: rows, by: tile) {
            let n = min(tile, rows - start)
            var shape = SIMD4<UInt32>(UInt32(n), UInt32(position + start), UInt32(span), 0)
            encoder.setBytes(&shape, length: 16, index: 29)
            encoder.setBuffer(op.buffers[1], offset: 0, index: 1)
            encoder.setBuffer(op.buffers[2], offset: start*4*4, index: 2)
            encoder.setBuffer(op.buffers[3], offset: 0, index: 3)
            if wide, let matrix {
                encoder.setBuffer(op.buffers[7], offset: start*512*2, index: 0)
                encoder.setComputePipelineState(matrix)
                encoder.dispatchThreadgroups(MTLSize(width: (span+63)/64, height: n/16, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else {
                encoder.setBuffer(op.buffers[0], offset: start*512*4, index: 0)
                encoder.setComputePipelineState(op.pipelines[0])
                encoder.dispatchThreads(MTLSize(width: 32*n*span, height: 1, depth: 1), threadsPerThreadgroup: group)
            }
            encoder.setBuffer(op.buffers[3], offset: 0, index: 0)
            encoder.setBuffer(op.buffers[4], offset: start*2048*4, index: 1)
            func launch(_ pipeline: MTLComputePipelineState, _ groups: Int) {
                encoder.setComputePipelineState(pipeline)
                encoder.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: group)
            }
            if span <= 32_768 {
                launch(select, n)
                continue
            }
            encoder.setBuffer(op.buffers[5], offset: 0, index: 2)
            encoder.setBuffer(op.buffers[6], offset: 0, index: 3)
            for shift: UInt32 in [24, 16, 8, 0] {
                shape.w = shift
                encoder.setBytes(&shape, length: 16, index: 29)
                launch(histogram, n*stripes)
                launch(threshold, n)
            }
            launch(count, n*stripes)
            launch(offsets, n)
            launch(scatter, n*stripes)
        }
    }
}
#endif
