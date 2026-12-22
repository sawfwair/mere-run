#if os(macOS)
import Metal
import MLX

/// Resolve immutable MLX storage once, outside the token loop. All projections
/// except the tied embedding and selector keep the original GGUF Q4 scales.
struct LFM3MetalWeights {
    struct Projection {
        let packed, scales: LFM3Buffer
        let width, input, splits: Int
        let kernel: String

        init(_ device: any MTLDevice, _ value: LFM3Linear, logits: Bool = false) throws {
            guard case .metal(let q4) = value else { throw LFM3Error("expected tensor-core Q4 storage") }
            packed = try .init(device, q4.packed)
            scales = try .init(device, q4.scales)
            width = q4.packed.dim(0) * 32
            input = q4.packed.dim(1) * 32
            // Narrow down projections have few output tiles. Partitioning
            // their longer reductions keeps more SIMD groups active.
            if logits {
                splits = 1
            } else if width >= 3072 {
                splits = 4
            } else {
                splits = input >= 6144 ? 16 : 8
            }
            kernel = logits ? "q4_logits" : "q4_\(splits)"
        }

        func encode(_ pass: LFM3Metal.Pass, _ x: LFM3Buffer, _ y: LFM3Buffer, rows: Int) {
            pass.call(kernel, [x, packed, scales, y],
                      [UInt32(rows), UInt32(input), UInt32(width / 32)],
                      groups: width / 32, threads: 32 * splits)
        }
    }

    struct MLP {
        let gateUp, down: Projection
        let width: Int

        init(_ device: any MTLDevice, _ value: LFM3MLP) throws {
            gateUp = try .init(device, value.gateUp)
            down = try .init(device, value.down)
            width = value.width
        }
    }

    struct Attention {
        let input, output: Projection
        let qNorm, kNorm, frequencies: LFM3Buffer
        let kind: LFM3Attention.Kind

        init(_ device: any MTLDevice, _ value: LFM3Attention) throws {
            input = try .init(device, value.input)
            output = try .init(device, value.output)
            qNorm = try .init(device, value.qNorm)
            kNorm = try .init(device, value.kNorm)
            frequencies = try .init(device, value.frequencies)
            kind = value.kind
        }
    }

    struct Layer {
        enum Mixing {
            case attention(Attention)
            case convolution(Projection, LFM3Buffer, Projection)
        }
        let mixing: Mixing
        let mlp: MLP
        let opNorm, afterOp, ffnNorm, afterFFN: LFM3Buffer

        init(_ device: any MTLDevice, _ value: LFM3Layer) throws {
            opNorm = try .init(device, value.opNorm)
            afterOp = try .init(device, value.afterOp)
            ffnNorm = try .init(device, value.ffnNorm)
            afterFFN = try .init(device, value.afterFFN)
            mlp = try .init(device, value.mlp)
            switch value.mixing {
            case .attention(let attention): mixing = try .attention(.init(device, attention))
            case .convolution(let conv):
                mixing = try .convolution(.init(device, conv.input), .init(device, conv.kernel), .init(device, conv.output))
            }
        }
    }

    struct Dynamic {
        let projection: Projection
        let base: LFM3Buffer

        init(_ device: any MTLDevice, _ value: LFM3DraftConvolution) throws {
            projection = try .init(device, value.projection)
            base = try .init(device, value.base)
        }
    }

    struct DraftLayer {
        let attention: Attention
        let mlp: MLP
        let inputNorm, mlpNorm: LFM3Buffer
        let attentionConv, mlpConv: Dynamic

        init(_ device: any MTLDevice, _ value: LFM3DraftLayer) throws {
            attention = try .init(device, value.attention)
            mlp = try .init(device, value.mlp)
            inputNorm = try .init(device, value.inputNorm)
            mlpNorm = try .init(device, value.mlpNorm)
            attentionConv = try .init(device, value.attentionConv)
            mlpConv = try .init(device, value.mlpConv)
        }
    }

    let gpu: LFM3Metal
    let embedding, norm: LFM3Buffer
    let head: LFM3MetalEmbedding
    let layers: [Layer]
    let draft: Draft?

    init(gpu: LFM3Metal, target: LFM3Target, draft: LFM3Draft?, source: LFM3GGUF) throws {
        self.gpu = gpu
        let device = gpu.device
        layers = try target.layers.map { try Layer(device, $0) }
        embedding = try .init(device, target.embedding)
        head = try .init(gpu, source: source)
        norm = try .init(device, target.norm)
        self.draft = try draft.map { try Draft(device, $0) }
    }

    struct Draft {
        let layers: [DraftLayer]
        let fc, contextKV, head: Projection
        let contextNorm, norm, vocabulary, projection, predecessors, successors: LFM3Buffer
        let size: Int

        init(_ device: any MTLDevice, _ draft: LFM3Draft) throws {
            layers = try draft.layers.map { try DraftLayer(device, $0) }
            fc = try .init(device, draft.fc)
            contextKV = try .init(device, draft.contextKV)
            contextNorm = try .init(device, draft.contextNorm)
            norm = try .init(device, draft.norm)
            size = draft.vocabulary.size
            head = try .init(device, draft.head, logits: true)
            vocabulary = try .init(device, draft.vocabulary.asType(.uint32))
            let scores = draft.selector.scoringWeights
            projection = try .init(device, scores.projection.weight)
            predecessors = try .init(device, scores.predecessors)
            successors = try .init(device, scores.successors)
        }
    }
}
#endif
