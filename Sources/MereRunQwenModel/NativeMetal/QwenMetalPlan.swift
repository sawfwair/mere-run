#if os(macOS) && arch(arm64)
import Foundation
import Metal

/// Immutable bindings for a sequence of GPU operations. All mutable state belongs to one session.
struct QwenMetalDispatch {
    var pipeline: MTLComputePipelineState
    var arguments: [MTLBuffer]
    let argIndices: [Int]
    let highArguments: [MTLBuffer]
    let threads: Int
    let group: Int
    var shape: SIMD4<UInt32>

    enum QSAPhase { case none, project, compress, select }

    var serial = false
    var barrierAfter = true
    var qsaPhase: QSAPhase = .none
    var multi: [MTLComputePipelineState] = []
    var multiThreads: [Int] = []
    var multiDims: [SIMD4<UInt32>] = []
    var prefill: MTLComputePipelineState?
    var prefillRowTile = 0
    var indirect: MTLBuffer?
    var indirectOffset = 0

    func shouldSkip(useQSA: Bool, position: Int, count: Int) -> Bool {
        switch qsaPhase {
        case .none: return false
        case .project: return !useQSA
        case .compress: return !useQSA || ((position + count) >> 2) <= (position >> 2)
        case .select: return !useQSA || (position + count) <= QwenMetalDecoder.capacity
        }
    }

    func encode(_ encoder: MTLComputeCommandEncoder, rows: Int = 1,
                currentPipeline: inout MTLComputePipelineState?, arg3Offset: Int = 0) {
        let usePrefill = rows > 8 && prefill != nil
        let batched = !usePrefill && !multi.isEmpty && rows <= multi.count
        let targetPipeline = usePrefill ? prefill! : (batched ? multi[rows - 1] : pipeline)
        if currentPipeline !== targetPipeline {
            encoder.setComputePipelineState(targetPipeline)
            currentPipeline = targetPipeline
        }
        if !highArguments.isEmpty {
            for i in 0..<arguments.count {
                encoder.setBuffer(arguments[i], offset: i == 3 ? arg3Offset : 0, index: i)
            }
            for i in 0..<highArguments.count { encoder.setBuffer(highArguments[i], offset: 0, index: 13 + i) }
        } else if argIndices.isEmpty {
            for i in 0..<arguments.count {
                encoder.setBuffer(arguments[i], offset: i == 3 ? arg3Offset : 0, index: i)
            }
        } else {
            for (idx, buffer) in zip(argIndices, arguments) {
                encoder.setBuffer(buffer, offset: idx == 3 ? arg3Offset : 0, index: idx)
            }
        }
        let activeShape = (!usePrefill && !multiDims.isEmpty) ? multiDims[rows - 1] : shape
        if activeShape != .zero {
            var dims = activeShape
            encoder.setBytes(&dims, length: 16, index: 11)
        }
        if let indirect {
            encoder.dispatchThreadgroups(indirectBuffer: indirect, indirectBufferOffset: indirectOffset,
                                         threadsPerThreadgroup: MTLSize(width: group, height: 1, depth: 1))
        } else {
            let activeThreads = (!usePrefill && !multiThreads.isEmpty) ? multiThreads[rows - 1] : threads
            let height: Int
            if usePrefill {
                height = prefillRowTile > 0 ? (rows + prefillRowTile - 1) / prefillRowTile : 1
            } else {
                height = (serial || batched) ? 1 : rows
            }
            encoder.dispatchThreads(MTLSize(width: activeThreads, height: height, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: group, height: 1, depth: 1))
        }
    }

    func encode(_ encoder: MTLComputeCommandEncoder, rows: Int = 1) {
        var ignored: MTLComputePipelineState?
        encode(encoder, rows: rows, currentPipeline: &ignored)
    }
}

struct QwenMetalKernels {
    let programs: [String: MTLComputePipelineState]
    let hasMPP: Bool

    init(device: MTLDevice, enableDraft: Bool = false) throws {
        let source = [
            QwenMetalSource.algebra, QwenMetalSource.specializations, QwenMetalSource.attention,
            QwenMetalSource.quantizedKV,
            enableDraft ? QwenMetalSource.proposal : "",
        ].joined(separator: "\n")
        let library = try device.makeLibrary(source: source, options: nil)
        var programs = [String: MTLComputePipelineState]()
        for name in library.functionNames {
            guard let function = library.makeFunction(name: name) else { throw NativeMetalFailure(name) }
            let pipeline = try device.makeComputePipelineState(function: function)
            guard pipeline.threadExecutionWidth == 32, pipeline.maxTotalThreadsPerThreadgroup >= 256 else {
                throw NativeMetalFailure("Unsupported SIMD geometry for \(name).")
            }
            programs[name] = pipeline
        }
        if let mppLibrary = try QwenMetalMPP.compileLibrary(device: device) {
            for name in mppLibrary.functionNames {
                guard let function = mppLibrary.makeFunction(name: name) else { throw NativeMetalFailure(name) }
                let pipeline = try device.makeComputePipelineState(function: function)
                guard pipeline.threadExecutionWidth == 32 else {
                    throw NativeMetalFailure("Unsupported MPP SIMD geometry for \(name).")
                }
                programs[name] = pipeline
            }
            hasMPP = true
        } else {
            hasMPP = false
        }
        self.programs = programs
    }

    func operation(_ name: String, _ threads: Int, _ buffers: [MTLBuffer],
                   _ shape: SIMD4<UInt32> = .zero, indices: [Int] = [], highBuffers: [MTLBuffer] = [],
                   groupOverride: Int? = nil) throws -> QwenMetalDispatch {
        guard let pipeline = programs[name], threads > 0, threads.isMultiple(of: 32) else {
            throw NativeMetalFailure("Invalid dispatch for \(name).")
        }
        let split = name == "affine" && shape.w == 0 && shape.y <= 512 && shape.x >= 2048
        let group = groupOverride ?? (split ? 256 : min(threads, 256))
        var op = QwenMetalDispatch(pipeline: pipeline, arguments: buffers,
                                    argIndices: indices,
                                    highArguments: highBuffers,
                                    threads: split ? threads*8 : threads,
                                    group: group, shape: shape)
        // These kernels handle the complete sequence dimension internally.
        op.serial = [
            "selectAndGroup", "linkRoutes", "pathDraft", "pathDraftBuckets", "acceptAndPrepareDraft",
            "draftMatrix", "draftLinearQ4BF", "draftLinearQ4F", "draftLinearQ8BF", "draftLinearQ8F",
            "draftQKVQ4", "draftQKVQ8", "draftGateUpQ4", "draftGateUpQ8",
            "draftSelectorBF", "draftLmHeadShortlist", "rankDraftBuckets", "rankDraftBuckets12K",
            "filterHistory", "deltaStep",
            "qsaIndexProj", "qsaCompressBlocks",
            "mppLinInQ4", "mppAttnInQ4", "mppLmHeadArgmaxQ4", "mppLmHeadLogitsQ4", "lmHeadLogits",
            "mppDraftLinearQ4_S4_BF", "mppDraftLinearQ4_S8_BF",
            "mppDraftGateUpQ4", "mppDraftLmHeadShortlistQ4",
        ].contains(name)
        if name == "affine", shape.w == 0 {
            op.multi = try (1...8).map {
                guard let variant = programs[(split ? "split" : "multi") + String($0)] else { throw NativeMetalFailure("Missing projection pipeline.") }
                return variant
            }
            op.prefill = programs[split ? "splitP" : "multiP"]
        }
        return op
    }
}

final class QwenMetalPlan {
    struct AttentionCacheBinding {
        let rotaryIdx: Int
        let attendIdx: Int
        let rotateQIdx: Int
        let compressIdx: Int
        let selectIdx: Int
    }

    struct LoRASite {
        let afterStepIndex: Int
        let input: MTLBuffer
        let inputIsBF16: Bool
        let output: MTLBuffer
        let outputStride: Int
        let inDim: Int
        let outDim: Int
    }

    let weights: QwenMetalWeights
    let kernels: QwenMetalKernels
    let maxBatch: Int
    var maxPrefillWidth: Int
    var kvCapacity: Int = QwenMetalDecoder.capacity
    var kvPrecision: NativeKVCachePrecision = .bf16
    let hidden: MTLBuffer
    let mixed: MTLBuffer
    let normal: MTLBuffer
    let hcNormal: MTLBuffer
    let low: MTLBuffer
    let high: MTLBuffer
    let ple: MTLBuffer
    let block: MTLBuffer
    let routes: MTLBuffer
    let scores: MTLBuffer
    let workspace: [MTLBuffer]
    let links: MTLBuffer
    let indirectArgs: MTLBuffer
    let prediction: MTLBuffer
    let logits: MTLBuffer
    let qsaIndexQK: MTLBuffer
    let qsaIndexQ: MTLBuffer
    let qsaSelectedBlocks: MTLBuffer
    var qsaBlockKeys: MTLBuffer
    let mropePos: MTLBuffer
    var allPositions: MTLBuffer
    let visionEmbeds: MTLBuffer
    let visionMask: MTLBuffer
    let loraScratch: MTLBuffer
    private let packQueue: MTLCommandQueue?
    var steps = [QwenMetalDispatch]()
    var attentionBindings = [AttentionCacheBinding]()
    var kvCaches = [MTLBuffer]()
    var qsaRawKCaches = [MTLBuffer]()
    var qsaCompKCaches = [MTLBuffer]()
    var deltaStates = [MTLBuffer]()
    var linearConvHistories = [MTLBuffer]()
    var pleConvHistory: MTLBuffer?
    var loraSites = [String: LoRASite]()
    var embedMultimodalOp: QwenMetalDispatch?
    var logitsHead: QwenMetalDispatch?
    var bodyCount = 0
    var headIndex = 0
    var earlyCommitCount = 0
    let observations: MTLBuffer?
    var lmHeadWeights: [MTLBuffer] = []

    func observe(_ index: Int, _ x: MTLBuffer) throws {
        guard let observations, let slot = [19, 23, 27, 31, 35].firstIndex(of: index) else { return }
        try op("observeTarget", 2048, [x, observations], SIMD4(UInt32(slot), 1, 0, 0), barrierAfter: false)
    }

    static func allocate(_ device: MTLDevice, _ count: Int) throws -> MTLBuffer {
        guard let buffer = device.makeBuffer(length: count * 4, options: .storageModeShared) else {
            throw NativeMetalFailure("Insufficient storage for \(count) elements.")
        }
        return buffer
    }

    static func allocateBytes(_ device: MTLDevice, _ byteCount: Int) throws -> MTLBuffer {
        guard let buffer = device.makeBuffer(length: max(16, byteCount), options: .storageModeShared) else {
            throw NativeMetalFailure("Insufficient storage for \(byteCount) bytes.")
        }
        return buffer
    }

    init(_ weights: QwenMetalWeights, enableDraft: Bool) throws {
        self.weights = weights
        let device = weights.device
        kernels = try QwenMetalKernels(device: device, enableDraft: enableDraft)
        let batch = kernels.hasMPP ? 32 : 8
        maxBatch = batch
        maxPrefillWidth = batch
        observations = enableDraft ? try Self.allocate(device, 10240 * batch) : nil
        hidden = try Self.allocate(device, 8192 * batch)
        mixed = try Self.allocate(device, 2048 * batch)
        normal = try Self.allocate(device, 8192 * batch)
        hcNormal = try Self.allocate(device, 4096 * batch)
        low = try Self.allocate(device, 260 * batch)
        high = try Self.allocate(device, 8192 * batch)
        ple = try Self.allocate(device, 2048 * batch)
        block = try Self.allocate(device, 2048 * batch)
        routes = try Self.allocate(device, 8 * batch)
        scores = try Self.allocate(device, 8 * batch)
        links = try Self.allocate(device, 2560)
        indirectArgs = try Self.allocate(device, 8)
        prediction = try Self.allocate(device, 8)
        logits = try Self.allocate(device, 248320)
        qsaIndexQK = try Self.allocate(device, 640 * batch)
        qsaIndexQ = try Self.allocate(device, 512 * batch)
        qsaSelectedBlocks = try Self.allocate(device, 512 * batch)
        qsaBlockKeys = try Self.allocate(device, (QwenMetalDecoder.capacity / 4) * batch)
        mropePos = try Self.allocateBytes(device, batch * 16)
        allPositions = try Self.allocateBytes(device, QwenMetalDecoder.capacity * 16)
        visionEmbeds = try Self.allocateBytes(device, batch * 2048 * 2)
        visionMask = try Self.allocateBytes(device, batch)
        loraScratch = try Self.allocate(device, batch * 256)
        packQueue = kernels.hasMPP ? device.makeCommandQueue() : nil
        workspace = try [8192, 8192, 16384, 8192, 8192, 8192, 8192].map { try Self.allocate(device, $0 * batch) }
    }

    func ensureCapacity(
        _ needed: Int, precision: NativeKVCachePrecision = .bf16, program: inout [QwenMetalDispatch]
    ) throws {
        guard needed <= QwenMetalDecoder.maxCapacity else {
            throw NativeMetalFailure("Requested context \(needed) exceeds native limit \(QwenMetalDecoder.maxCapacity).")
        }
        let needsGrow = needed > kvCapacity
        let needsPrecision = precision != kvPrecision
        guard needsGrow || needsPrecision else { return }
        var target = kvCapacity
        while target < needed { target *= 2 }
        target = min(target, QwenMetalDecoder.maxCapacity)
        let device = weights.device
        let maxBlocks = target / 4
        guard let rotaryPSO = kernels.programs[precision.rotaryKernelName],
              let attendPSO = kernels.programs[precision.attendKernelName] else {
            throw NativeMetalFailure("Missing KV precision pipelines for \(precision).")
        }
        if needsGrow {
            qsaBlockKeys = try Self.allocate(device, maxBlocks * maxBatch)
            allPositions = try Self.allocateBytes(device, target * 16)
        }
        for (idx, binding) in attentionBindings.enumerated() {
            let newCache = try Self.allocateBytes(device, target * precision.bytesPerToken)
            kvCaches[idx] = newCache
            program[binding.rotaryIdx].pipeline = rotaryPSO
            program[binding.rotaryIdx].arguments[6] = newCache
            program[binding.attendIdx].pipeline = attendPSO
            program[binding.attendIdx].arguments[1] = newCache
            if needsGrow {
                let newRawK = try Self.allocate(device, target * 64)
                let newCompK = try Self.allocate(device, maxBlocks * 64)
                qsaRawKCaches[idx] = newRawK
                qsaCompKCaches[idx] = newCompK
                program[binding.rotateQIdx].arguments[3] = newRawK
                program[binding.compressIdx].arguments[0] = newRawK
                program[binding.compressIdx].arguments[2] = newCompK
                program[binding.compressIdx].arguments[3] = allPositions
                program[binding.selectIdx].arguments[1] = newCompK
                program[binding.selectIdx].arguments[2] = qsaBlockKeys
                program[binding.selectIdx].shape = SIMD4(UInt32(maxBlocks), 0, 0, 0)
            }
        }
        kvCapacity = target
        kvPrecision = precision
    }

    func setRotaryMode(useMRoPE: Bool, ropeDelta: Int, useAllPositions: Bool, program: inout [QwenMetalDispatch]) {
        let rotDims = SIMD4<UInt32>(useMRoPE ? 1 : 0, UInt32(bitPattern: Int32(ropeDelta)), 0, 0)
        let compDims = SIMD4<UInt32>(useAllPositions ? 1 : 0, 0, 0, 0)
        for binding in attentionBindings {
            program[binding.rotaryIdx].shape = rotDims
            program[binding.rotateQIdx].shape = rotDims
            program[binding.compressIdx].shape = compDims
        }
    }

    func packGroupAffineQ4(_ buffers: [MTLBuffer], rows: Int, cols: Int) throws -> [MTLBuffer] {
        guard kernels.hasMPP, let packQueue, let packPSO = kernels.programs["mppPackGroupAffineQ4"],
              rows.isMultiple(of: 32), cols.isMultiple(of: 64) else {
            throw NativeMetalFailure("Cannot pack group-affine Q4 (\(rows)x\(cols)).")
        }
        let blocks = rows / 32, kg = cols / 64
        guard let wOut = weights.device.makeBuffer(length: blocks * kg * 64 * 16, options: .storageModeShared),
              let sOut = weights.device.makeBuffer(length: blocks * kg * 32 * 2, options: .storageModeShared),
              let bOut = weights.device.makeBuffer(length: blocks * kg * 32 * 2, options: .storageModeShared),
              let cmd = packQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw NativeMetalFailure("Allocation failed for packed Q4 (\(rows)x\(cols)).")
        }
        wOut.label = buffers[0].label
        enc.setComputePipelineState(packPSO)
        enc.setBuffer(buffers[0], offset: 0, index: 0)
        enc.setBuffer(buffers[1], offset: 0, index: 1)
        enc.setBuffer(buffers[2], offset: 0, index: 2)
        enc.setBuffer(wOut, offset: 0, index: 3)
        enc.setBuffer(sOut, offset: 0, index: 4)
        enc.setBuffer(bOut, offset: 0, index: 5)
        var dims = SIMD4<UInt32>(UInt32(cols), UInt32(rows), 0, 0)
        enc.setBytes(&dims, length: 16, index: 11)
        enc.dispatchThreadgroups(MTLSize(width: blocks, height: kg, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else {
            throw NativeMetalFailure(cmd.error?.localizedDescription ?? "Failed packing group-affine Q4.")
        }
        return [wOut, sOut, bOut]
    }

    func op(_ name: String, _ threads: Int, _ buffers: [MTLBuffer],
            _ dims: SIMD4<UInt32> = .zero, indirect: MTLBuffer? = nil, indirectOffset: Int = 0,
            barrierAfter: Bool = true, groupOverride: Int? = nil) throws {
        var dispatch = try kernels.operation(name, threads, buffers, dims, groupOverride: groupOverride)
        dispatch.indirect = indirect
        dispatch.indirectOffset = indirectOffset
        dispatch.barrierAfter = barrierAfter
        steps.append(dispatch)
    }

    enum Routing: UInt32 { case dense, expand, contract }

    func project(_ key: String, _ width: Int, _ rows: Int, _ x: MTLBuffer, _ y: MTLBuffer,
                 _ routing: Routing = .dense) throws {
        let copies = routing == .dense ? 1 : 8
        guard x.length >= 4*width*(routing == .contract ? copies : 1), y.length >= 4*rows*copies else {
            throw NativeMetalFailure("Projection exceeds working storage for \(key).")
        }
        let (buffers, bits) = try weights.affine(key, rows: rows, width: width, experts: routing != .dense)
        let dims = SIMD4(UInt32(width), UInt32(rows), UInt32(bits), routing.rawValue)
        if routing != .dense && bits == 4 {
            try op(routing == .expand ? "routeUp" : "routeDown", rows*copies*32, buffers + [x, y, routes, links], dims)
        } else {
            try op("affine", rows*copies*32, buffers + [x, y, routes], dims)
        }
    }

    func build() throws {
        let (embedding, bits) = try weights.affine("model.embed_tokens", rows: 248320, width: 2048, experts: false)
        guard bits == 4 else { throw NativeMetalFailure("Expected Q4 embeddings.") }
        try op("embedding", 8192, embedding + [hidden])
        embedMultimodalOp = try kernels.operation("embedMultimodal", 2048, embedding + [hidden, visionEmbeds, visionMask])
        for index in 0..<40 {
            try Task.checkCancellation()
            if index == 6 { earlyCommitCount = steps.count }
            let layer = "model.layers.\(index)."
            if index == 1 { try enrich(layer + "ple.") }
            if index > 1 {
                try mix(layer + "attn_hyper_connection.", fuseMergeResidual: true)
            } else {
                try mix(layer + "attn_hyper_connection.")
            }
            // Layer IDs refer to the completed block. Its four residual streams
            // become a single 2048-channel attention input in the next block.
            try observe(index - 1, mixed)
            if index % 4 == 3 {
                try attend(layer + "self_attn.")
            } else {
                try recur(layer + "linear_attn.")
            }
            try mix(layer + "mlp_hyper_connection.", fuseResidual: true)
            try experts(layer + "mlp.", fuseMergeOut: index > 0)
            if index == 0 {
                try op("residualBF", 8192, [hidden, low, block])
            }
        }
        bodyCount = steps.count
        try mix("model.hyper_connection_mixer.", final: true, fuseMergeResidual: true)
        let (headBufs, headBits) = try weights.affine("lm_head", rows: 248320, width: 2048, experts: false)
        if headBits == 4 && kernels.hasMPP {
            let packedHead = try packGroupAffineQ4(headBufs, rows: 248320, cols: 2048)
            lmHeadWeights = packedHead
            let numBlocks = 248320 / 32
            let partialVals = try Self.allocate(weights.device, numBlocks * 8)
            let partialIdxs = try Self.allocate(weights.device, numBlocks * 8)
            headIndex = steps.count
            try op("mppLmHeadArgmaxQ4", numBlocks * 64,
                   packedHead + [mixed, partialVals, partialIdxs],
                   SIMD4(2048, 248320, 0, 0), groupOverride: 64)
            try op("bestTokenReduce", 256, [partialVals, partialIdxs, prediction], SIMD4(UInt32(numBlocks), 0, 0, 0))
            logitsHead = try kernels.operation("mppLmHeadLogitsQ4", numBlocks * 64,
                                               packedHead + [mixed, logits],
                                               SIMD4(2048, 248320, 0, 0), groupOverride: 64)
        } else if headBits == 4 {
            maxPrefillWidth = 8
            lmHeadWeights = headBufs
            let numBlocks = 248320 / 16
            let partialVals = try Self.allocate(weights.device, numBlocks * 8)
            let partialIdxs = try Self.allocate(weights.device, numBlocks * 8)
            headIndex = steps.count
            var headOp = try kernels.operation("lmHeadArgmax1", numBlocks * 256,
                                               headBufs + [mixed, partialVals, partialIdxs],
                                               SIMD4(2048, 248320, 4, 0))
            headOp.multi = try (1...8).map {
                guard let v = kernels.programs["lmHeadArgmax\($0)"] else { throw NativeMetalFailure("Missing lmHeadArgmax.") }
                return v
            }
            steps.append(headOp)
            try op("bestTokenReduce", 256, [partialVals, partialIdxs, prediction], SIMD4(UInt32(numBlocks), 0, 0, 0))
            logitsHead = try kernels.operation("lmHeadLogits", (248320 / 2) * 32,
                                               headBufs + [mixed, logits], groupOverride: 128)
        } else {
            maxPrefillWidth = 8
            lmHeadWeights = headBufs
            let logitsBuf = try Self.allocate(weights.device, 248320 * 8)
            headIndex = steps.count
            try project("lm_head", 2048, 248320, mixed, logitsBuf)
            try op("bestToken", 256, [logitsBuf, prediction], SIMD4(248320, 0, 0, 0))
            logitsHead = steps[headIndex]
        }
    }

    func mix(_ path: String, final: Bool = false, fuseResidual: Bool = false, fuseMergeResidual: Bool = false) throws {
        let normW = try weights.tensor(path+"hc_norm.weight", [8192])
        if fuseMergeResidual {
            try op("mergeResidualNormalize", 1024,
                   [hidden, low, workspace[2], scores, workspace[3], workspace[4], normW, hcNormal])
        } else if fuseResidual {
            try op("residualNormalize", 1024, [hidden, low, block, normW, hcNormal])
        } else {
            try op("hcNormalize", 1024, [hidden, normW, hcNormal])
        }
        let downRows = final ? 256 : 260
        let (downBufs, downBits) = try weights.affine(path+"input_mix_weight_down", rows: downRows, width: 8192, experts: false)
        var downOp = try kernels.operation("hcDownCompress1", downRows * 256,
                                           downBufs + [hcNormal, low],
                                           SIMD4(8192, UInt32(downRows), UInt32(downBits), 0))
        downOp.multi = try (1...8).map {
            guard let v = kernels.programs["hcDownCompress\($0)"] else { throw NativeMetalFailure("Missing hcDownCompress.") }
            return v
        }
        downOp.prefill = kernels.programs["hcDownCompressP"]
        steps.append(downOp)
        if let (upBufs, upBits) = try weights.affineInterleavedStreams(path+"input_mix_weight_up") {
            var upOp = try kernels.operation("hcUpMix1", 2048 * 16, upBufs + [low, hcNormal, mixed],
                                             SIMD4(256, 8192, UInt32(upBits), 0), groupOverride: 128)
            upOp.multi = try (1...8).map {
                guard let v = kernels.programs["hcUpMix\($0)"] else { throw NativeMetalFailure("Missing hcUpMix.") }
                return v
            }
            upOp.prefill = kernels.programs["hcUpMixP"]
            steps.append(upOp)
        } else {
            maxPrefillWidth = 8
            try project(path+"input_mix_weight_up", 256, 8192, low, high)
            try op("mixStreams", 2048, [normal, high, mixed])
        }
    }

    func filter(_ path: String, _ input: MTLBuffer, _ output: MTLBuffer, dilation: Int) throws {
        let history = try Self.allocate(weights.device, 32*8192)
        if dilation == 3 { pleConvHistory = history } else { linearConvHistories.append(history) }
        let taps = try weights.tensor(path+"conv1d.weight", [8192, 4, 1])
        try op("filterHistory", 8192, [input, taps, history, output], SIMD4(UInt32(dilation), 0, 0, 0))
    }

    func enrich(_ path: String) throws {
        let key = workspace[0], value = workspace[1], query = workspace[2]
        let gated = workspace[3], filtered = workspace[4]
        try project(path+"key_proj", 2048, 8192, ple, key)
        try project(path+"value_proj", 2048, 2048, ple, value)
        try op("normalize", 1024, [key, weights.tensor(path+"norm_key.weight", [8192]), normal])
        try op("normalize", 1024, [hidden, weights.tensor(path+"norm_query.weight", [8192]), query])
        try op("pleGate", 1024, [normal, query, value, gated])
        try op("normalize", 1024, [gated, weights.tensor(path+"norm_conv.weight", [8192]), normal])
        try filter(path, normal, filtered, dilation: 3)
        try op("pleAdd", 8192, [hidden, gated, filtered])
    }

    func multiOp(_ prefix: String, _ threads: Int, _ buffers: [MTLBuffer],
                 _ shape: SIMD4<UInt32> = .zero, indices: [Int] = [], highBuffers: [MTLBuffer] = [],
                 barrierAfter: Bool = true, groupOverride: Int? = nil,
                 prefillName: String? = nil, prefillRowTile: Int = 0) throws {
        var dispatch = try kernels.operation(prefix + "1", threads, buffers, shape,
                                             indices: indices, highBuffers: highBuffers,
                                             groupOverride: groupOverride)
        dispatch.barrierAfter = barrierAfter
        dispatch.multi = try (1...8).map {
            guard let v = kernels.programs[prefix + String($0)] else {
                throw NativeMetalFailure("Missing \(prefix)\($0).")
            }
            return v
        }
        if let prefillName {
            dispatch.prefill = kernels.programs[prefillName]
            dispatch.prefillRowTile = prefillRowTile
        }
        steps.append(dispatch)
    }

    func recur(_ path: String) throws {
        let qkv = workspace[0], z = workspace[1], a = workspace[2], b = workspace[3]
        let filtered = workspace[4], rates = workspace[5], y = workspace[6]
        if let (merged, bits) = try weights.affineMerged([
            (path+"in_proj_qkv", 8192), (path+"in_proj_z", 4096),
            (path+"in_proj_a", 32), (path+"in_proj_b", 32),
        ], width: 2048), bits == 4 {
            if kernels.hasMPP {
                let packed = try packGroupAffineQ4(merged, rows: 12352, cols: 2048)
                try op("mppLinInQ4", (12352 / 32) * 64, packed + [mixed, qkv, z, a, b], groupOverride: 64)
                steps[steps.count - 1].prefill = kernels.programs["mppLinInQ4_P16"]
                steps[steps.count - 1].prefillRowTile = 16
            } else {
                maxPrefillWidth = 8
                try multiOp("multiRowLinIn", (12352 / 2) * 32, merged + [mixed, qkv, z, a, b], groupOverride: 128)
            }
        } else {
            maxPrefillWidth = 8
            try project(path+"in_proj_qkv", 2048, 8192, mixed, qkv)
            try project(path+"in_proj_z", 2048, 4096, mixed, z)
            try project(path+"in_proj_a", 2048, 32, mixed, a)
            try project(path+"in_proj_b", 2048, 32, mixed, b)
        }
        let linInStep = steps.count - 1
        loraSites[path + "in_proj_qkv"] = LoRASite(afterStepIndex: linInStep, input: mixed, inputIsBF16: true, output: qkv, outputStride: 8192, inDim: 2048, outDim: 8192)
        loraSites[path + "in_proj_z"] = LoRASite(afterStepIndex: linInStep, input: mixed, inputIsBF16: true, output: z, outputStride: 4096, inDim: 2048, outDim: 4096)
        loraSites[path + "in_proj_a"] = LoRASite(afterStepIndex: linInStep, input: mixed, inputIsBF16: true, output: a, outputStride: 32, inDim: 2048, outDim: 32)
        loraSites[path + "in_proj_b"] = LoRASite(afterStepIndex: linInStep, input: mixed, inputIsBF16: true, output: b, outputStride: 32, inDim: 2048, outDim: 32)
        try filter(path, qkv, filtered, dilation: 1)
        try op("deltaKeys", 1024, [filtered, a, b, weights.tensor(path+"A_log", [32]),
                                   weights.tensor(path+"dt_bias", [32]), rates])
        let state = try Self.allocate(weights.device, 4096*128*9)
        deltaStates.append(state)
        try op("deltaStep", 4096*32, [filtered, rates, state, y])
        let (outBufs, outBits) = try weights.affine(path+"out_proj", rows: 2048, width: 4096, experts: false)
        if outBits == 4 {
            try op("deltaGateBF", 1024, [y, z, weights.tensor(path+"norm.weight", [128]), qkv])
            try multiOp("multiRowOutBF", (2048 / 2) * 32, outBufs + [qkv, block], groupOverride: 128,
                        prefillName: "multiRowOutBF_P16", prefillRowTile: 16)
            loraSites[path + "out_proj"] = LoRASite(afterStepIndex: steps.count - 1, input: qkv, inputIsBF16: true, output: block, outputStride: 2048, inDim: 4096, outDim: 2048)
        } else {
            maxPrefillWidth = 8
            try op("deltaGate", 1024, [y, z, weights.tensor(path+"norm.weight", [128])])
            try project(path+"out_proj", 4096, 2048, y, block)
            loraSites[path + "out_proj"] = LoRASite(afterStepIndex: steps.count - 1, input: y, inputIsBF16: false, output: block, outputStride: 2048, inDim: 4096, outDim: 2048)
        }
    }

    func attend(_ path: String) throws {
        let q = workspace[0], k = workspace[1], v = workspace[2], rotated = workspace[3], y = workspace[4]
        if let (merged, bits) = try weights.affineMerged([
            (path+"q_proj", 8192), (path+"k_proj", 512), (path+"v_proj", 512),
        ], width: 2048), bits == 4 {
            if kernels.hasMPP {
                let packed = try packGroupAffineQ4(merged, rows: 9216, cols: 2048)
                try op("mppAttnInQ4", (9216 / 32) * 64, packed + [mixed, q, k, v], groupOverride: 64)
                steps[steps.count - 1].prefill = kernels.programs["mppAttnInQ4_P16"]
                steps[steps.count - 1].prefillRowTile = 16
            } else {
                maxPrefillWidth = 8
                try multiOp("multiRowAttnIn", (9216 / 2) * 32, merged + [mixed, q, k, v], groupOverride: 128)
            }
        } else {
            maxPrefillWidth = 8
            try project(path+"q_proj", 2048, 8192, mixed, q)
            try project(path+"k_proj", 2048, 512, mixed, k)
            try project(path+"v_proj", 2048, 512, mixed, v)
        }
        let attnInStep = steps.count - 1
        loraSites[path + "q_proj"] = LoRASite(afterStepIndex: attnInStep, input: mixed, inputIsBF16: true, output: q, outputStride: 8192, inDim: 2048, outDim: 8192)
        loraSites[path + "k_proj"] = LoRASite(afterStepIndex: attnInStep, input: mixed, inputIsBF16: true, output: k, outputStride: 512, inDim: 2048, outDim: 512)
        loraSites[path + "v_proj"] = LoRASite(afterStepIndex: attnInStep, input: mixed, inputIsBF16: true, output: v, outputStride: 512, inDim: 2048, outDim: 512)
        let cache = try Self.allocateBytes(weights.device, kvCapacity * kvPrecision.bytesPerToken)
        kvCaches.append(cache)
        let rotaryIdx = steps.count
        try op("rotary", 18*256, [q, k, v, weights.tensor(path+"q_norm.weight", [256]),
                                  weights.tensor(path+"k_norm.weight", [256]), rotated, cache, mropePos])
        let idxPrefix = path + "indexer."
        let (idxBufs, idxBits) = try weights.affine(idxPrefix + "index_qk_proj", rows: 640, width: 2048, experts: false)
        guard idxBits == 4 else { throw NativeMetalFailure("Expected Q4 QSA indexer weights for \(path).") }
        let indexRawK = try Self.allocate(weights.device, kvCapacity * 64)
        let maxBlocks = kvCapacity / 4
        let indexCompK = try Self.allocate(weights.device, maxBlocks * 64)
        qsaRawKCaches.append(indexRawK)
        qsaCompKCaches.append(indexCompK)
        try op("qsaIndexProj", (640 / 2) * 32, idxBufs + [mixed, qsaIndexQK], groupOverride: 128)
        steps[steps.count - 1].serial = true
        steps[steps.count - 1].qsaPhase = .project
        let rotateQIdx = steps.count
        try op("qsaRotateQAndStoreK", 5 * 128,
               [qsaIndexQK, weights.tensor(idxPrefix + "q_layernorm.weight", [128]), qsaIndexQ, indexRawK, mropePos],
               groupOverride: 128)
        steps[steps.count - 1].qsaPhase = .project
        let compressIdx = steps.count
        try op("qsaCompressBlocks", 128,
               [indexRawK, weights.tensor(idxPrefix + "k_layernorm.weight", [128]), indexCompK, allPositions],
               groupOverride: 128)
        steps[steps.count - 1].serial = true
        steps[steps.count - 1].qsaPhase = .compress
        let selectIdx = steps.count
        try op("qsaSelectBlocks", 256, [qsaIndexQ, indexCompK, qsaBlockKeys, qsaSelectedBlocks],
               SIMD4(UInt32(maxBlocks), 0, 0, 0), groupOverride: 256)
        steps[steps.count - 1].qsaPhase = .select
        let (outBufs, outBits) = try weights.affine(path+"o_proj", rows: 2048, width: 4096, experts: false)
        if outBits == 4 {
            let attendIdx = steps.count
            try op("attendBF", 16*256, [rotated, cache, q, y, qsaSelectedBlocks])
            attentionBindings.append(AttentionCacheBinding(
                rotaryIdx: rotaryIdx, attendIdx: attendIdx,
                rotateQIdx: rotateQIdx, compressIdx: compressIdx, selectIdx: selectIdx
            ))
            try multiOp("multiRowOutBF", (2048 / 2) * 32, outBufs + [y, block], groupOverride: 128,
                        prefillName: "multiRowOutBF_P16", prefillRowTile: 16)
            loraSites[path + "o_proj"] = LoRASite(afterStepIndex: steps.count - 1, input: y, inputIsBF16: true, output: block, outputStride: 2048, inDim: 4096, outDim: 2048)
        } else {
            maxPrefillWidth = 8
            try op("attend", 16*256, [rotated, cache, q, y])
            try project(path+"o_proj", 4096, 2048, y, block)
            loraSites[path + "o_proj"] = LoRASite(afterStepIndex: steps.count - 1, input: y, inputIsBF16: false, output: block, outputStride: 2048, inDim: 4096, outDim: 2048)
        }
    }

    func experts(_ path: String, fuseMergeOut: Bool = false) throws {
        let gate = workspace[0], up = workspace[1], routed = workspace[2]
        let shared = workspace[3], sharedGate = workspace[4], routerLogits = workspace[5]
        let sh = path + "shared_expert."
        let (shGBufs, shGBits) = try weights.affine(sh+"gate_proj", rows: 512, width: 2048, experts: false)
        let (shUBufs, shUBits) = try weights.affine(sh+"up_proj", rows: 512, width: 2048, experts: false)
        let (sgBufs, sgBits) = try weights.affine(path+"shared_expert_gate", rows: 1, width: 2048, experts: false)
        let (shDBufs, shDBits) = try weights.affine(sh+"down_proj", rows: 2048, width: 512, experts: false)
        let fastShared = shGBits == 4 && shUBits == 4 && sgBits == 4 && shDBits == 4
        let routerW = try weights.tensor(path+"gate.weight", [256, 2048])
        if fastShared {
            try multiOp("routerAndSharedGateUp", 385 * 256,
                        shGBufs + shUBufs + sgBufs + [mixed],
                        highBuffers: [gate, sharedGate, routerW, routerLogits],
                        prefillName: "routerAndSharedGateUpP")
            try multiOp("selectAndSharedDown", 129 * 256,
                        [routerLogits, routes, scores, links, indirectArgs] + shDBufs + [gate, shared],
                        prefillName: "selectAndSharedDownP")
        } else {
            maxPrefillWidth = 8
            try multiOp("routerMulti", 128 * 256, [mixed, routerW, routerLogits])
            try op("selectAndGroup", 256, [routerLogits, routes, scores, links, indirectArgs])
        }
        let sw = path + "switch_mlp."
        let (gBufs, gBits) = try weights.affine(sw+"gate_proj", rows: 512, width: 2048, experts: true)
        let (uBufs, uBits) = try weights.affine(sw+"up_proj", rows: 512, width: 2048, experts: true)
        let (dBufs, dBits) = try weights.affine(sw+"down_proj", rows: 2048, width: 512, experts: true)
        if gBits == 4 && uBits == 4 {
            try op("routeGateUp", 256, gBufs + uBufs + [mixed, gate, links],
                   SIMD4(2048, 512, 4, 1), indirect: indirectArgs, indirectOffset: 0)
        } else {
            try project(sw+"gate_proj", 2048, 512, mixed, gate, .expand)
            try project(sw+"up_proj", 2048, 512, mixed, up, .expand)
            try op("glu", 4096, [gate, up])
        }
        if dBits == 4 {
            try op("routeDown16", 256, dBufs + [gate, routed, links],
                   SIMD4(512, 2048, 4, 2), indirect: indirectArgs, indirectOffset: 16)
        } else {
            try project(sw+"down_proj", 512, 2048, gate, routed, .contract)
        }
        if !fastShared {
            try project(sh+"gate_proj", 2048, 512, mixed, gate, .dense)
            try project(sh+"up_proj", 2048, 512, mixed, up, .dense)
            try op("glu", 512, [gate, up])
            try project(sh+"down_proj", 512, 2048, gate, shared, .dense)
            try project(path+"shared_expert_gate", 2048, 1, mixed, sharedGate)
        }
        if !fuseMergeOut {
            try op("mergeExperts", 2048, [routed, scores, shared, sharedGate, block])
        }
    }
}
#endif
