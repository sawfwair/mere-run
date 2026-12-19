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
        encoder.setComputePipelineState(prompt?.state ?? expert?.pipeline ?? pipelines[index])
        for (i, buffer) in buffers.enumerated() {
            let offset = mode == .head && i == 0 ? (position % NemoMetalDecoder.hiddenRows) * 3072 * 4 : 0
            let binding = i == 3 ? (expert?.jobs ?? buffer) : buffer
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
        case .scores, .ranks: n = threads * rows * width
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
        // A route job needs two header words plus its slots. Each of the
        // 512 experts can add at most one partial job to a full batch.
        let jobs = max(NemoMetalDecoder.prefillRows*10*6, (512 + rows*10/32)*34)
        for (name, count) in [
            "ids": capacity + 1, "hidden": (NemoMetalDecoder.hiddenRows+rows)*3072, "streams": rows*9216, "logits": 3*262144,
            "indexK": rows*128, "indexQ": rows*512, "indexNorm": rows*3072, "indexWeights": rows*4,
            "ranks": NemoMetalIndex.rankCount, "selected": rows*2048,
            "histogram": NemoMetalIndex.histogramCount, "threshold": rows*2,
            "q": rows*4096, "k": rows*9216, "v": rows*4608, "cq": rows*3072, "ck": rows*9216, "cv": rows*4608,
            "dt": rows*24, "beta": rows*72, "gate": rows*1536, "factors": rows*96, "scores": rows*16*2048,
            "attended": rows*4096, "gated": rows*1536, "update": rows*3072, "norm": rows*3072,
            "shortcut": rows*3072, "dense": rows*12288, "shared": rows*3072, "router": rows*512,
            "jobs": jobs, "dispatch": 6,
            "slots": rows*10, "scales": rows*10, "latent": rows*768, "up": rows*10*4096, "down": rows*10*768,
            "routed": rows*3072, "pair": rows*6144, "residual": rows*3072, "draft": 3072
        ] { try allocate(name, count) }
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
            ops[ops.count-1].prefillExpert = (pipelines["groupedExpert"]!, buffers["jobs"]!, buffers["dispatch"]!)
        }
        op("combine", ["down", "scales", layer + "routed_expert_norm.weight", "latent"], 256)
        matrix("latent", "routed_expert_up_proj", "routed", 768, 3072)
        matrix("norm", "shared_experts.w1", "dense", 3072, 4096, "square")
        matrix("dense", "shared_experts.w2", "shared", 4096, 3072)
    }

    // Keep three preceding rows live throughout the largest parallel convolution.
    static let historyRows = NemoMetalDecoder.prefillRows + 4

    func recurrent() throws {
        let a = layer + "attention."
        for (key, width) in [("q", 3072), ("k", 9216), ("v", 4608)] {
            matrix("norm", "attention.w" + key, key, 3072, width)
            try allocate(a + key, Self.historyRows*width)
            op("conv", [key, a + key + "_conv1d.weight", a + key, "c" + key], width, width)
            if key != "v" { op("unit128", ["c" + key], width/4) }
        }
        matrix("norm", "attention.w_decay", "dt", 3072, 24)
        matrix("norm", "attention.w_beta", "beta", 3072, 72)
        op("gates", ["dt", "beta", a + "decay.dt_bias", a + "decay.A_log", "factors"], 24)
        try allocate(a + "state", 3*24*128*64)
        op("delta", ["cq", "ck", "cv", "factors", a + "state", "attended"], 24*64*32, mode: .once)
        matrix("norm", "attention.wo_gate", "gate", 3072, 1536)
        op("gateNorm", ["attended", "gate", a + "o_norm.weight", "gated"], 768)
        matrix("gated", "attention.wo", "update", 1536, 3072)
    }

    func appendKV() throws {
        for key in ["k", "v"] {
            matrix("norm", "attention.w" + key, key, 3072, 256)
            try allocate(layer + key, contextRows*256/2)
        }
        op("appendKV", ["k", "v", layer + "k", layer + "v"], 256)
        let index = layer + "attention.indexer."
        try allocate(layer + "indexKeys", contextRows*128/2)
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
        prompt("scorePrompt", threads: 2*32)
        op("attend", ["scores", layer + "v", "attended", "selected"], 16*256)
        prompt("attendPrompt", threads: 4*256)
        matrix("attended", "attention.wo", "update", 4096, 3072)
    }
}
#endif
