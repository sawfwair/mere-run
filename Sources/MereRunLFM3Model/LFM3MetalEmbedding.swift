#if os(macOS)
import Metal
import MLX

/// Expand Q6_K into signed bytes and a product of the two scales per
/// sixteen weights. FP32 can represent the product exactly. Convert to
/// half only after multiplying by the code, as in the tied input embedding.
struct LFM3MetalEmbedding {
    let codes, scales: LFM3Buffer

    init(_ gpu: LFM3Metal, source: LFM3GGUF) throws {
        let raw = try source.array("token_embd.weight", .q6K, [LFM3Variant.vocabulary, 2048])
        let input = try LFM3Buffer(gpu.device, raw)
        codes = try LFM3Buffer(gpu.device, bytes: LFM3Variant.vocabulary * 2048)
        scales = try LFM3Buffer(gpu.device, bytes: LFM3Variant.vocabulary * 128 * 4)
        try gpu.submit { pass in
            pass.call("pack_embedding", [input, codes, scales], groups: LFM3Variant.vocabulary / 32, rows: 64)
        }
    }

    func encode(_ pass: LFM3Metal.Pass, _ input: LFM3Buffer, _ logits: LFM3Buffer) {
        pass.call("embedding_head", [input, codes, scales, logits], groups: LFM3Variant.vocabulary / 32)
    }
}

extension LFM3Metal {
    static let embedding = """
    using EmbeddingProduct = matmul2d<matmul2d_descriptor(16, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<1>>;

    kernel void pack_embedding(const device uchar *gguf, device char *codes, device float *scales,
                               uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
        EmbeddingProduct op;
        auto weights = op.template get_right_input_cooperative_tensor<half, half, float>();
        uint step = g.x * 64 + g.y;
        for (ushort i = 0; i < weights.get_capacity(); ++i) {
            auto pos = weights.get_multidimensional_index(i);
            uint row = g.x * 32 + pos[1], col = g.y * 32 + pos[0];
            const device uchar *block = gguf + (row * 8 + col / 256) * 210;
            uint j = col % 128, halfBlock = (col / 128) % 2;
            uint low = (block[halfBlock * 64 + j % 64] >> ((j / 64) * 4)) & 15;
            uint high = (block[128 + halfBlock * 32 + j % 32] >> ((j / 32) * 2)) & 3;
            codes[(step * 32 + lane) * 32 + i] = char(int(low + high * 16) - 32);
        }
        const device uchar *block = gguf + ((g.x * 32 + lane) * 8 + g.y / 8) * 210;
        float d = float(*reinterpret_cast<const device half *>(block + 208));
        for (uint part = 0; part < 2; ++part) {
            float sub = float(as_type<char>(block[192 + (g.y % 8) * 2 + part]));
            scales[step * 64 + lane * 2 + part] = d * sub;
        }
    }

    kernel void embedding_head(device half *x, const device uint4 *codes, const device float *scales,
                               device float *scores, uint tile [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
        EmbeddingProduct op;
        tensor<device half, dextents<int, 2>, tensor_inline> a(x, dextents<int, 2>(2048, 16));
        auto part = a.slice(0, 0);
        auto rhs = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto result = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(part)>, metal::remove_addrspace_t<decltype(rhs)>, float>();
        for (ushort i = 0; i < result.get_capacity(); ++i) result[i] = 0.0f;
        thread half4 *four = reinterpret_cast<thread half4 *>(&rhs[0]);
        codes += tile * 64 * 64 + lane * 2;
        scales += tile * 64 * 64;
        for (ushort step = 0; step < 64; ++step) {
            uint4 first = codes[step * 64], last = codes[step * 64 + 1];
            #pragma unroll
            for (ushort j = 0; j < 8; ++j) {
                auto p = rhs.get_multidimensional_index(j * 4);
                float d = scales[step * 64 + p[1] * 2 + p[0] / 16];
                char4 c = as_type<char4>(j < 4 ? first[j] : last[j - 4]);
                four[j] = half4(float4(c) * d);
            }
            auto left = a.slice(step * 32, 0);
            op.run(left, rhs, result);
        }
        for (ushort i = 0; i < result.get_capacity(); ++i) {
            auto p = result.get_multidimensional_index(i);
            scores[p[1] * 128000 + tile * 32 + p[0]] = float(half(result[i]));
        }
    }
    """
}
#endif
