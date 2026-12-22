#if os(macOS) && arch(arm64)
import Foundation
import Metal

/// Bind weights and scratch once. Only the absolute position, row count
/// and attention span change between submissions.
struct NemoMetalOperation {
    let pipelines: [MTLComputePipelineState]
    var buffers: [MTLBuffer]
    let threads: Int
    let input: Int
    let output: Int
    let mode: Mode
    var sparseOnly = false
    var indexer: NemoMetalIndex?
    var prefillExpert: (pipeline: MTLComputePipelineState, jobs: MTLBuffer, dispatch: MTLBuffer)?
    var promptGather: (state: MTLComputePipelineState, packed: MTLBuffer)?
    var promptPipeline: (state: MTLComputePipelineState, threads: Int)?
    var promptMatrix: (pack: MTLComputePipelineState, project: MTLComputePipelineState, packed: MTLBuffer, square: Bool)?
    enum Mode { case routes, rows, matrix, once, scores, ranks, selection, hidden, head }

    func encode(_ encoder: MTLComputeCommandEncoder, position: Int, rows: Int) {
        let span = position + rows
        if sparseOnly && span <= 2048 { return }
        if let indexer {
            indexer.encode(encoder, op: self, position: position, rows: rows)
            return
        }
        let wide = rows >= 128 && rows.isMultiple(of: 64)
        if wide, let matrix = promptMatrix {
            encoder.setComputePipelineState(matrix.pack)
            encoder.setBuffer(buffers[0], offset: 0, index: 0)
            encoder.setBuffer(matrix.packed, offset: 0, index: 1)
            encoder.dispatchThreads(MTLSize(width: rows*input/4, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encoder.setComputePipelineState(matrix.project)
            encoder.setBuffer(matrix.packed, offset: 0, index: 0)
            encoder.setBuffer(buffers[1], offset: 0, index: 1)
            encoder.setBuffer(buffers[2], offset: 0, index: 2)
            var shape = SIMD4<UInt32>(UInt32(rows), matrix.square ? 1 : 0, UInt32(input), UInt32(output))
            encoder.setBytes(&shape, length: 16, index: 29)
            encoder.dispatchThreadgroups(MTLSize(width: output/128, height: rows/64, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            return
        }
        let batch = mode == .matrix || mode == .head
        if mode == .routes && rows <= 4 { return }
        let expert = rows > 4 ? prefillExpert : nil
        let tiled = mode == .matrix && rows > 4
        // One through four rows have direct kernels. Larger batches use the tile.
        let index = tiled ? 4 : (batch ? rows - 1 : 0)
        let prompt = wide ? promptPipeline : nil
        let gather = wide ? promptGather : nil
        if let gather, let expert {
            encoder.setComputePipelineState(gather.state)
            encoder.setBuffer(buffers[0], offset: 0, index: 0)
            encoder.setBuffer(expert.jobs, offset: 0, index: 1)
            encoder.setBuffer(gather.packed, offset: 0, index: 2)
            encoder.dispatchThreadgroups(indirectBuffer: expert.dispatch, indirectBufferOffset: 12,
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        encoder.setComputePipelineState(prompt?.state ?? expert?.pipeline ?? pipelines[index])
        for (i, buffer) in buffers.enumerated() {
            let offset = mode == .head && i == 0 ? (position % NemoMetalDecoder.hiddenRows) * 3072 * 4 : 0
            let input = i == 0 ? (gather?.packed ?? buffer) : buffer
            let binding = i == 3 ? (expert?.jobs ?? buffer) : input
            encoder.setBuffer(binding, offset: offset, index: i)
        }
        let width: Int
        switch mode {
        case .scores: width = min(2048, span)
        case .ranks, .selection: width = span
        case .hidden: width = position % NemoMetalDecoder.hiddenRows
        default: width = input
        }
        var shape = SIMD4<UInt32>(UInt32(rows), UInt32(position), UInt32(width), UInt32(output))
        encoder.setBytes(&shape, length: 16, index: 29)
        if let expert {
            // groupRoutes emits two consecutive uint3 dispatch records, w1 then w2.
            encoder.dispatchThreadgroups(indirectBuffer: expert.dispatch, indirectBufferOffset: input == 768 ? 0 : 12,
                                         threadsPerThreadgroup: MTLSize(width: prompt?.threads ?? 256, height: 1, depth: 1))
            return
        }
        // One SIMD group computes a 4 x 4 tile in the prefill projections.
        let threads = prompt?.threads ?? self.threads
        let n: Int
        switch mode {
        case .matrix: n = tiled ? (threads / 4) * (rows / 4) : threads
        case .head, .once, .routes: n = threads
        case .scores:
            let tile = prompt == nil ? 1 : NemoMetalPrefill.keysPerTile
            n = threads * rows * ((width + tile - 1)/tile)
        case .ranks: n = threads * rows * width
        default: n = threads * rows
        }
        encoder.dispatchThreads(MTLSize(width: n, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
}

final class NemoMetalPlan {
    let device: MTLDevice
    let batchRows: Int
    let pipelines: [String: MTLComputePipelineState]
    var buffers = [String: MTLBuffer]()
    var ops = [NemoMetalOperation]()
    var layer = ""
    var contextRows = 0
    var history = [NemoMetalRing]()
    private var attentionBuffers = [String: MTLBuffer]()
    private var preservedRows = 0

    static func loadWeights(device: MTLDevice, root: URL, draft: Bool, vision: Bool) throws -> [String: MTLBuffer] {
        var weights = [String: MTLBuffer]()
        try NemoChonkCheckpoint.visit(root: root, metadataOnly: false, draft: draft, include: { $0.isVision == vision }) { tensor, data in
            weights[tensor.name] = try data.withUnsafeBytes { ptr in
                guard let buffer = device.makeBuffer(bytes: ptr.baseAddress!, length: ptr.count, options: .storageModeShared)
                else { throw NemoChonkError("Metal allocation failed for \(tensor.name).") }
                return buffer
            }
        }
        return weights
    }

    // Sizes in 32-bit words. A job has two header words and up to 32
    // routes. Each expert can contribute one incomplete matrix job.
    static func expertWorkspace(rows: Int) -> (jobs: Int, up: Int, down: Int) {
        let slots = rows * 10
        let direct = min(rows, NemoMetalDecoder.prefillRows) * 10
        let groups = rows > NemoMetalDecoder.prefillRows ? 512 + (slots + 31) / 32 : 0
        let packed = groups * 32 / 2
        // Gather and W1 use padded BF16 rows. W2 scatters back to a
        // distinct FP32 row for every route, including in wide batches.
        return (max(direct * 6, groups * 34), max(direct, packed) * 4096, max(slots, packed) * 768)
    }

    init(device: MTLDevice, root: URL, draft: Bool) throws {
        self.device = device
        let source = NemoMetalSource.library
        let lib = try device.makeLibrary(source: source, options: nil)
        var kernels = [String: MTLComputePipelineState]()
        for library in [lib, try NemoMetalPrefill.library(device: device)].compactMap({ $0 }) {
            for name in library.functionNames {
                kernels[name] = try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
            }
        }
        pipelines = kernels
        batchRows = kernels["packRows"] == nil ? NemoMetalDecoder.prefillRows : NemoMetalPrefill.rows
        buffers = try Self.loadWeights(device: device, root: root, draft: draft, vision: false)
        let capacity = NemoMetalDecoder.capacity
        let rows = batchRows
        if pipelines["packRows"] != nil { try allocate("packedRows", rows*12288/2) }
        let expert = Self.expertWorkspace(rows: rows)
        let ranks = pipelines["indexPrompt"] == nil ? NemoMetalIndex.fallbackCount : NemoMetalIndex.rankCount
        // Wide batches never cross a hidden ring boundary. Only short
        // batches and the verifier need contiguous space beyond the ring.
        let hidden = NemoMetalDecoder.hiddenRows + NemoMetalDecoder.prefillRows
        for (name, count) in [
            "ids": capacity + 1, "hidden": hidden*3072, "logits": 3*262144,
            "indexK": rows*128, "indexQ": rows*512, "indexWeights": rows*4, "threshold": rows*2,
            "dt": rows*24, "beta": rows*72, "factors": rows*96,
            "norm": rows*3072, "shortcut": rows*3072, "jobs": expert.jobs, "dispatch": 6,
            "slots": rows*10, "scales": rows*10, "latent": rows*768, "routed": rows*3072, "draft": 3072
        ] { try allocate(name, count) }

        // Each group has disjoint lifetimes in the serial plan. Recurrent
        // layers convolve Q, K and V in order. Sparse layers append K and V
        // before ranking, then compute Q and attention. The feed-forward
        // pass follows both mixers. Draft and target steps run in sequence.
        try share("up", expert.up, [
            "pair": rows*6144, "k": rows*9216, "cv": rows*4608, "gate": rows*1536,
            "indexNorm": rows*3072, "ranks": ranks, "scores": rows*16*2048, "dense": rows*12288
        ])
        try share("down", expert.down, [
            "v": rows*4608, "q": rows*4096, "attended": rows*4096, "histogram": NemoMetalIndex.histogramCount(for: ranks)
        ])
        try share("shared", rows*3072, ["cq": rows*3072, "gated": rows*1536])
        try share("ck", rows*9216, ["selected": rows*2048, "update": rows*3072, "router": rows*512])
        try share("streams", rows*9216, ["residual": rows*3072])
    }

    private func share(_ key: String, _ count: Int, _ uses: [String: Int]) throws {
        try allocate(key, uses.values.reduce(count, max))
        for name in uses.keys { buffers[name] = buffers[key] }
    }

    func allocate(_ key: String, _ count: Int) throws {
        guard let buffer = device.makeBuffer(length: count * 4, options: .storageModeShared) else {
            throw NemoChonkError("Metal allocation failed for \(key).")
        }
        buffers[key] = buffer
    }

    func op(_ kernel: String, _ args: [String], _ threads: Int, _ input: Int = 0,
            _ output: Int = 0, mode: NemoMetalOperation.Mode = .rows) {
        var names = mode == .matrix || mode == .head ? [1, 2, 3, 4].map { kernel + String($0) } : [kernel]
        if mode == .matrix { names.append(kernel + "Tile") }
        ops.append(.init(pipelines: names.map { pipelines[$0]! }, buffers: args.map { buffers[$0]! },
                         threads: threads, input: input, output: output, mode: mode))
    }

    private func prompt(_ name: String, threads: Int) {
        if let state = pipelines[name] { ops[ops.count-1].promptPipeline = (state, threads) }
    }

    func matrix(_ x: String, _ weight: String, _ y: String, _ width: Int, _ height: Int, _ kind: String = "linear") {
        op(kind, [x, layer + weight + ".weight", y], height*32, width, height, mode: .matrix)
        if height.isMultiple(of: 128), kind != "router", let pack = pipelines["packRows"] {
            ops[ops.count-1].promptMatrix = (pack, pipelines["densePrompt"]!, buffers["packedRows"]!, kind == "square")
        }
    }

    func read(_ name: String, _ target: String = "norm") {
        let reader = name == "shortcut_moe" ? "shortcut_moe_reader" : name + "_connection.reader"
        let norm = name == "shortcut_moe" ? "shortcut_moe_pre_norm" : name + "_norm"
        op("readWide", ["streams", layer + reader + ".read_logit", layer + norm + ".weight", target], 256)
    }

    func write(_ name: String, _ update: String, experts: Bool = false) {
        let prefix = layer + name + "_connection.writer."
        op("writeWide", ["streams", prefix + "discount.retention_logit", prefix + "write_logit",
                         update, "routed"], 3072, experts ? 1 : 0)
    }

    func moe() {
        matrix("shortcut", "gate", "router", 3072, 512, "router")
        op("route", ["router", layer + "router_biases", "slots", "scales"], 32)
        op("groupRoutes", ["slots", "jobs", "dispatch"], 256, mode: .routes)
        prompt("groupPrompt", threads: 256)
        matrix("shortcut", "routed_expert_down_proj", "latent", 3072, 768)
        for (name, input, output, cols, rows) in [("w1", "latent", "up", 768, 4096), ("w2", "up", "down", 4096, 768)] {
            let prefix = layer + "experts.\(name).weight"
            op("expert", [input, prefix, prefix + "_scale", "slots", output], rows*10*32, cols, rows)
            prompt("expertPrompt", threads: 128)
            if cols == 768, let gather = pipelines["gatherPrompt"] {
                // The down output is free until the second projection.
                ops[ops.count-1].promptGather = (gather, buffers["down"]!)
            }
            ops[ops.count-1].prefillExpert = (pipelines["groupedExpert"]!, buffers["jobs"]!, buffers["dispatch"]!)
        }
        op("combine", ["down", "scales", layer + "routed_expert_norm.weight", "latent"], 256)
        matrix("latent", "routed_expert_up_proj", "routed", 768, 3072)
        matrix("norm", "shared_experts.w1", "dense", 3072, 4096, "square")
        matrix("dense", "shared_experts.w2", "shared", 4096, 3072)
    }

    static let historyRows = NemoMetalDecoder.prefillRows + 4

    func resize(to rows: Int, preserving prefix: Int) {
        contextRows = rows
        preservedRows = prefix
        history = []
        if prefix == 0 { attentionBuffers = [:] }
    }

    // Resize one BF16 table at a time to avoid duplicating a long context.
    private func attentionBuffer(_ key: String, width: Int) throws {
        try allocate(key, contextRows*width/2)
        let next = buffers[key]!
        if preservedRows > 0 {
            let old = attentionBuffers[key]!
            memcpy(next.contents(), old.contents(), preservedRows*width*2)
        }
        attentionBuffers[key] = next
    }

    private func ring(_ key: String, width: Int, rows: Int, live: Int) throws {
        try allocate(key, width*rows)
        history.append(.init(buffer: buffers[key]!, width: width, rows: rows, live: live))
    }

    func recurrent() throws {
        let a = layer + "attention."
        for (key, width) in [("q", 3072), ("k", 9216), ("v", 4608)] {
            matrix("norm", "attention.w" + key, key, 3072, width)
            try ring(a + key, width: width, rows: Self.historyRows, live: 3)
            op("conv", [key, a + key + "_conv1d.weight", a + key, "c" + key], width, width)
            if key != "v" { op("unit128", ["c" + key], width/4) }
        }
        matrix("norm", "attention.w_decay", "dt", 3072, 24)
        matrix("norm", "attention.w_beta", "beta", 3072, 72)
        op("gates", ["dt", "beta", a + "decay.dt_bias", a + "decay.A_log", "factors"], 24)
        try ring(a + "state", width: 24*128*64, rows: 3, live: 1)
        op("delta", ["cq", "ck", "cv", "factors", a + "state", "attended"], 24*64*32, mode: .once)
        matrix("norm", "attention.wo_gate", "gate", 3072, 1536)
        op("gateNorm", ["attended", "gate", a + "o_norm.weight", "gated"], 768)
        matrix("gated", "attention.wo", "update", 1536, 3072)
    }

    func appendKV() throws {
        for key in ["k", "v"] {
            matrix("norm", "attention.w" + key, key, 3072, 256)
            try attentionBuffer(layer + key, width: 256)
        }
        op("appendKV", ["k", "v", layer + "k", layer + "v"], 256)
        let index = layer + "attention.indexer."
        try attentionBuffer(layer + "indexKeys", width: 128)
        matrix("norm", "attention.indexer.wk", "indexK", 3072, 128)
        op("indexKey", ["indexK", index + "k_norm.weight", index + "k_norm.bias", layer + "indexKeys"], 32)
    }

    func attention() {
        let start = ops.count
        let norm = layer + "attention.indexer.q_input_norm."
        op("indexNorm", ["norm", norm + "weight", norm + "bias", "indexNorm"], 256)
        matrix("indexNorm", "attention.indexer.wq_b", "indexQ", 3072, 512)
        matrix("norm", "attention.indexer.weights_proj", "indexWeights", 3072, 4)
        op("indexScores", ["indexQ", layer + "indexKeys", "indexWeights", "ranks",
                           "selected", "histogram", "threshold"], 32, mode: .ranks)
        if let packed = buffers["packedRows"] { ops[ops.count-1].buffers.append(packed) }
        ops[ops.count-1].indexer = NemoMetalIndex(pipelines)
        for i in start..<ops.count { ops[i].sparseOnly = true }
        matrix("norm", "attention.wq", "q", 3072, 4096)
        op("score", ["q", layer + "k", "scores", "selected"], 16*32, mode: .scores)
        prompt("scorePrompt", threads: NemoMetalPrefill.scoreThreads)
        op("attend", ["scores", layer + "v", "attended", "selected"], 16*256)
        prompt("attendPrompt", threads: 4*256)
        matrix("attended", "attention.wo", "update", 4096, 3072)
    }
}
#endif
