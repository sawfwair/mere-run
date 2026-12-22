#if os(macOS) && arch(arm64)
import Foundation
import Metal

/// Metal 4 (Apple10 / M5 Neural Accelerator) register-operand group-affine Q4 kernels.
/// Compiled only on macOS 26.2+ with Apple10 GPU support; older GPUs fall back to Metal 3 vecM2.
enum QwenMetalMPP {
    static func isSupported(by device: MTLDevice) -> Bool {
        if #available(macOS 26.2, *) {
            return device.supportsFamily(.apple10)
        }
        return false
    }

    static func compileLibrary(device: MTLDevice) throws -> MTLLibrary? {
        guard isSupported(by: device) else { return nil }
        if #available(macOS 26.2, *) {
            let options = MTLCompileOptions()
            options.languageVersion = .version4_0
            return try device.makeLibrary(source: source, options: options)
        }
        return nil
    }

    static let source = """
    #include <metal_stdlib>
    #include <metal_tensor>
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    using namespace metal;
    using namespace mpp::tensor_ops;

    inline float mppRoundBF(float x) {
        uint u = as_type<uint>(x);
        return as_type<float>((u + 32767u + ((u >> 16) & 1u)) & 0xffff0000u);
    }
    inline float mppSilu(float x) { return x / (1.f + exp(-x)); }

    // One-time load-time GPU packer: MLX row-major Q4 [N, K/8] + BF16 scales/biases [N, K/64]
    // -> M5 cooperative-tensor register layout [N/32, K/64, 64, 4] + tile-major scales/biases [N/32, K/64, 32].
    kernel void mppPackGroupAffineQ4(device const uint *w [[buffer(0)]],
                                     device const ushort *sIn [[buffer(1)]],
                                     device const ushort *bIn [[buffer(2)]],
                                     device uint4 *packed [[buffer(3)]],
                                     device ushort *sOut [[buffer(4)]],
                                     device ushort *bOut [[buffer(5)]],
                                     constant uint4 &dims [[buffer(11)]],
                                     uint3 tg [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
        const int k = int(dims.x), wordsPerRow = k / 8, kg = k / 64;
        const int block = int(tg.x), group = int(tg.y);
        constexpr auto descriptor = matmul2d_descriptor(
            8, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<descriptor, execution_simdgroups<1>> operation;
        auto operand = operation.template get_right_input_cooperative_tensor<bfloat, half, float>();
        uint words[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int i = 0; i < int(operand.get_capacity()); ++i) {
            const auto coordinate = operand.get_multidimensional_index(i);
            const int kk = coordinate[0], n = block * 32 + coordinate[1];
            const uint source = w[ulong(n) * wordsPerRow + group * 8 + kk / 8];
            const uint code = (source >> (4 * (kk % 8))) & 15u;
            const int pair = i / 2, within = pair % 16;
            const int word = 2 * ((within % 8) / 2) + pair / 16;
            const int nibble = 4 * (i % 2) + (within & 1) + (within >= 8 ? 2 : 0);
            words[word] |= code << (4 * nibble);
        }
        const ulong index = (ulong(block) * kg + group) * 64 + lane;
        packed[index] = uint4(words[0], words[1], words[2], words[3]);
        packed[index + 32] = uint4(words[4], words[5], words[6], words[7]);
        const int nRow = block * 32 + int(lane);
        sOut[(ulong(block) * kg + group) * 32 + lane] = sIn[ulong(nRow) * kg + group];
        bOut[(ulong(block) * kg + group) * 32 + lane] = bIn[ulong(nRow) * kg + group];
    }

    // Compute group-64 row sum for row mb directly in-register across the 4 lanes owning mb (zero extra dispatch).
    inline float mppInlineGroupSum(device const bfloat4 *x4, int k4, int mb, int activeRows, int group, uint lane) {
        float s = 0.0f;
        if (mb < activeRows) {
            uint qIdx = (lane & 1u) | ((lane >> 2) & 2u);
            uint base = uint(mb) * uint(k4) + uint(group) * 16u + qIdx * 4u;
            float4 v0 = float4(x4[base]), v1 = float4(x4[base + 1u]);
            float4 v2 = float4(x4[base + 2u]), v3 = float4(x4[base + 3u]);
            float4 t = (v0 + v1) + (v2 + v3);
            s = (t.x + t.y) + (t.z + t.w);
        }
        s += simd_shuffle_xor(s, 1);
        s += simd_shuffle_xor(s, 8);
        return s;
    }

    // Shared M8-tile (8x32x64) group-affine Q4 accumulator helper (inlines group sums, zero extra kernel).
    template<int Splits>
    inline void mppAccumulateM8(device const uint4 *wPacked,
                                device const ushort4 *sPacked,
                                device const ushort4 *bPacked,
                                device const bfloat *x,
                                int k, int activeRows, int block,
                                uint lane, uint split,
                                thread float (&values)[8],
                                threadgroup float *partial) {
        const int kg = k / 64, k4 = k >> 2;
        const int nb = 4 * (int(lane) & 1) + 8 * ((int(lane) >> 3) & 1);
        const int mb = ((int(lane) >> 1) & 3) + 4 * ((int(lane) >> 4) & 1);
        const int first = int(split) * kg / Splits, last = (int(split) + 1) * kg / Splits;
        const device uint4 *words = wPacked + ulong(block) * kg * 64 + lane;
        const device ushort4 *scales = sPacked + ulong(block) * kg * 8;
        const device ushort4 *biases = bPacked + ulong(block) * kg * 8;
        device const bfloat4 *x4 = reinterpret_cast<device const bfloat4 *>(x);
        constexpr auto descriptor = matmul2d_descriptor(
            8, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<descriptor, execution_simdgroups<1>> operation;
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a(
            const_cast<device bfloat *>(x), dextents<int32_t, 2>(k, activeRows));
        auto ax = a.slice(0, 0);
        auto codes = operation.template get_right_input_cooperative_tensor<bfloat, half, float>();
        auto product = operation.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ax)>, metal::remove_addrspace_t<decltype(codes)>, float>();
        thread half2 *pairs = reinterpret_cast<thread half2 *>(&codes[0]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) values[i] = 0.0f;
        for (int group = first; group < last; ++group) {
            const uint4 w0 = words[ulong(group) * 64], w1 = words[ulong(group) * 64 + 32];
            const int meta = group * 8 + nb / 4;
            const ushort4 s0 = scales[meta], b0 = biases[meta], s1 = scales[meta + 4], b1 = biases[meta + 4];
            const float x0 = mppInlineGroupSum(x4, k4, mb, activeRows, group, lane);
            #pragma unroll
            for (int word = 0; word < 8; ++word) {
                const uint packed = word < 4 ? w0[word] : w1[word - 4];
                const uint low = packed & 0x0F0F0F0Fu, high = (packed >> 4) & 0x0F0F0F0Fu;
                const int at = 16 * (word & 1) + 2 * (word >> 1);
                pairs[at]     = as_type<half2>((low & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h);
                pairs[at + 1] = as_type<half2>((high & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h);
                pairs[at + 8] = as_type<half2>(((low >> 8) & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h);
                pairs[at + 9] = as_type<half2>(((high >> 8) & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h);
            }
            auto input = a.slice(group * 64, 0);
            operation.run(input, codes, product);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc0 = as_type<float>(uint(s0[j]) << 16), bi0 = as_type<float>(uint(b0[j]) << 16);
                const float sc1 = as_type<float>(uint(s1[j]) << 16), bi1 = as_type<float>(uint(b1[j]) << 16);
                values[j]     = fma(sc0, product[j],     fma(bi0, x0, values[j]));
                values[4 + j] = fma(sc1, product[8 + j], fma(bi1, x0, values[4 + j]));
            }
        }
        if constexpr (Splits > 1) {
            if (split > 0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) partial[((split - 1) * 8 + i) * 32 + lane] = values[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (split == 0) {
                for (int other = 1; other < Splits; ++other) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) values[i] += partial[((other - 1) * 8 + i) * 32 + lane];
                }
            }
        }
    }

    // Shared M16-tile (16x32x64) group-affine Q4 accumulator for batched prefill (rows 9..32, tg.y = 16-row tile).
    template<int Splits>
    inline void mppAccumulateM16(device const uint4 *wPacked,
                                 device const ushort4 *sPacked,
                                 device const ushort4 *bPacked,
                                 device const bfloat *xTile,
                                 int k, int tileRows, int block,
                                 uint lane, uint split,
                                 thread float (&values)[16],
                                 threadgroup float *partial) {
        const int kg = k / 64, k4 = k >> 2;
        const int nb = 4 * (int(lane) & 1) + 8 * ((int(lane) >> 3) & 1);
        const int mb = ((int(lane) >> 1) & 3) + 4 * ((int(lane) >> 4) & 1);
        const int first = int(split) * kg / Splits, last = (int(split) + 1) * kg / Splits;
        const device uint4 *words = wPacked + ulong(block) * kg * 64 + lane;
        const device ushort4 *scales = sPacked + ulong(block) * kg * 8;
        const device ushort4 *biases = bPacked + ulong(block) * kg * 8;
        device const bfloat4 *x4 = reinterpret_cast<device const bfloat4 *>(xTile);
        constexpr auto descriptor = matmul2d_descriptor(
            16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<descriptor, execution_simdgroups<1>> operation;
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a(
            const_cast<device bfloat *>(xTile), dextents<int32_t, 2>(k, tileRows));
        auto ax = a.slice(0, 0);
        auto codes = operation.template get_right_input_cooperative_tensor<bfloat, half, float>();
        auto product = operation.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ax)>, metal::remove_addrspace_t<decltype(codes)>, float>();
        thread half2 *pairs = reinterpret_cast<thread half2 *>(&codes[0]);
        #pragma unroll
        for (int i = 0; i < 16; ++i) values[i] = 0.0f;
        for (int group = first; group < last; ++group) {
            const uint4 w0 = words[ulong(group) * 64], w1 = words[ulong(group) * 64 + 32];
            const int meta = group * 8 + nb / 4;
            const ushort4 s0 = scales[meta], b0 = biases[meta], s1 = scales[meta + 4], b1 = biases[meta + 4];
            const float x0 = mppInlineGroupSum(x4, k4, mb, tileRows, group, lane);
            const float x1 = mppInlineGroupSum(x4, k4, mb + 8, tileRows, group, lane);
            #pragma unroll
            for (int word = 0; word < 8; ++word) {
                const uint packed = word < 4 ? w0[word] : w1[word - 4];
                const uint low = packed & 0x0F0F0F0Fu, high = (packed >> 4) & 0x0F0F0F0Fu;
                const int at = 16 * (word & 1) + 2 * (word >> 1);
                pairs[at]     = as_type<half2>((low & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h);
                pairs[at + 1] = as_type<half2>((high & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h);
                pairs[at + 8] = as_type<half2>(((low >> 8) & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h);
                pairs[at + 9] = as_type<half2>(((high >> 8) & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h);
            }
            auto input = a.slice(group * 64, 0);
            operation.run(input, codes, product);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc0 = as_type<float>(uint(s0[j]) << 16), bi0 = as_type<float>(uint(b0[j]) << 16);
                const float sc1 = as_type<float>(uint(s1[j]) << 16), bi1 = as_type<float>(uint(b1[j]) << 16);
                values[j]      = fma(sc0, product[j],      fma(bi0, x0, values[j]));
                values[4 + j]  = fma(sc0, product[4 + j],  fma(bi0, x1, values[4 + j]));
                values[8 + j]  = fma(sc1, product[8 + j],  fma(bi1, x0, values[8 + j]));
                values[12 + j] = fma(sc1, product[12 + j], fma(bi1, x1, values[12 + j]));
            }
        }
        if constexpr (Splits > 1) {
            if (split > 0) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) partial[((split - 1) * 16 + i) * 32 + lane] = values[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (split == 0) {
                for (int other = 1; other < Splits; ++other) {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) values[i] += partial[((other - 1) * 16 + i) * 32 + lane];
                }
            }
        }
    }

    // Batched prefill merged linear_attn input projection [12352, 2048] Q4 (M16-tile, Splits=2, tg.y = 16-row tile).
    kernel void mppLinInQ4_P16(device const uint4 *wPacked [[buffer(0)]],
                               device const ushort4 *sPacked [[buffer(1)]],
                               device const ushort4 *bPacked [[buffer(2)]],
                               device const bfloat *x [[buffer(3)]],
                               device float *qkv [[buffer(4)]],
                               device float *z [[buffer(5)]],
                               device float *aOut [[buffer(6)]],
                               device float *bOut [[buffer(7)]],
                               constant uint2 &step [[buffer(12)]],
                               uint3 tg [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint split [[simdgroup_index_in_threadgroup]]) {
        const int block = int(tg.x), rowBase = int(tg.y) * 16;
        const int tileRows = min(16, int(step.y) - rowBase);
        if (tileRows <= 0) return;
        threadgroup float partial[16 * 32];
        float values[16];
        mppAccumulateM16<2>(wPacked, sPacked, bPacked, x + ulong(rowBase) * 2048ul, 2048, tileRows, block, lane, split, values, partial);
        if (split == 0) {
            const int nb = 4 * (int(lane) & 1) + 8 * ((int(lane) >> 3) & 1);
            const int mb = ((int(lane) >> 1) & 3) + 4 * ((int(lane) >> 4) & 1);
            for (int halfRow = 0; halfRow < 2; ++halfRow) {
                int localR = mb + halfRow * 8;
                if (localR >= tileRows) continue;
                uint outRow = uint(rowBase + localR);
                int vOff = halfRow * 4;
                if (block < 256) {
                    uint colBase = uint(block * 32 + nb);
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) {
                        qkv[outRow * 8192u + colBase + j] = mppRoundBF(values[vOff + int(j)]);
                        qkv[outRow * 8192u + colBase + 16u + j] = mppRoundBF(values[vOff + 8 + int(j)]);
                    }
                } else if (block < 384) {
                    uint colBase = uint((block - 256) * 32 + nb);
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) {
                        z[outRow * 4096u + colBase + j] = mppRoundBF(values[vOff + int(j)]);
                        z[outRow * 4096u + colBase + 16u + j] = mppRoundBF(values[vOff + 8 + int(j)]);
                    }
                } else if (block == 384) {
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) {
                        aOut[outRow * 32u + uint(nb) + j] = mppRoundBF(values[vOff + int(j)]);
                        aOut[outRow * 32u + uint(nb) + 16u + j] = mppRoundBF(values[vOff + 8 + int(j)]);
                    }
                } else {
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) {
                        bOut[outRow * 32u + uint(nb) + j] = mppRoundBF(values[vOff + int(j)]);
                        bOut[outRow * 32u + uint(nb) + 16u + j] = mppRoundBF(values[vOff + 8 + int(j)]);
                    }
                }
            }
        }
    }

    // Batched prefill merged self_attn input projection [9216, 2048] Q4 (M16-tile, Splits=2, tg.y = 16-row tile).
    kernel void mppAttnInQ4_P16(device const uint4 *wPacked [[buffer(0)]],
                                device const ushort4 *sPacked [[buffer(1)]],
                                device const ushort4 *bPacked [[buffer(2)]],
                                device const bfloat *x [[buffer(3)]],
                                device float *q [[buffer(4)]],
                                device float *kOut [[buffer(5)]],
                                device float *vOut [[buffer(6)]],
                                constant uint2 &step [[buffer(12)]],
                                uint3 tg [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint split [[simdgroup_index_in_threadgroup]]) {
        const int block = int(tg.x), rowBase = int(tg.y) * 16;
        const int tileRows = min(16, int(step.y) - rowBase);
        if (tileRows <= 0) return;
        threadgroup float partial[16 * 32];
        float values[16];
        mppAccumulateM16<2>(wPacked, sPacked, bPacked, x + ulong(rowBase) * 2048ul, 2048, tileRows, block, lane, split, values, partial);
        if (split == 0) {
            const int nb = 4 * (int(lane) & 1) + 8 * ((int(lane) >> 3) & 1);
            const int mb = ((int(lane) >> 1) & 3) + 4 * ((int(lane) >> 4) & 1);
            for (int halfRow = 0; halfRow < 2; ++halfRow) {
                int localR = mb + halfRow * 8;
                if (localR >= tileRows) continue;
                uint outRow = uint(rowBase + localR);
                int vOff = halfRow * 4;
                if (block < 256) {
                    uint colBase = uint(block * 32 + nb);
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) {
                        q[outRow * 8192u + colBase + j] = mppRoundBF(values[vOff + int(j)]);
                        q[outRow * 8192u + colBase + 16u + j] = mppRoundBF(values[vOff + 8 + int(j)]);
                    }
                } else if (block < 272) {
                    uint colBase = uint((block - 256) * 32 + nb);
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) {
                        kOut[outRow * 512u + colBase + j] = mppRoundBF(values[vOff + int(j)]);
                        kOut[outRow * 512u + colBase + 16u + j] = mppRoundBF(values[vOff + 8 + int(j)]);
                    }
                } else {
                    uint colBase = uint((block - 272) * 32 + nb);
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) {
                        vOut[outRow * 512u + colBase + j] = mppRoundBF(values[vOff + int(j)]);
                        vOut[outRow * 512u + colBase + 16u + j] = mppRoundBF(values[vOff + 8 + int(j)]);
                    }
                }
            }
        }
    }

    // Target merged linear_attn input projection [12352, 2048] Q4 (Splits=2, M=1..8).
    kernel void mppLinInQ4(device const uint4 *wPacked [[buffer(0)]],
                           device const ushort4 *sPacked [[buffer(1)]],
                           device const ushort4 *bPacked [[buffer(2)]],
                           device const bfloat *x [[buffer(3)]],
                           device float *qkv [[buffer(4)]],
                           device float *z [[buffer(5)]],
                           device float *aOut [[buffer(6)]],
                           device float *bOut [[buffer(7)]],
                           constant uint2 &step [[buffer(12)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint split [[simdgroup_index_in_threadgroup]]) {
        const int block = int(tg.x);
        const int activeRows = int(step.y);
        threadgroup float partial[8 * 32];
        float values[8];
        mppAccumulateM8<2>(wPacked, sPacked, bPacked, x, 2048, activeRows, block, lane, split, values, partial);
        if (split == 0) {
            const int nb = 4 * (int(lane) & 1) + 8 * ((int(lane) >> 3) & 1);
            const int mb = ((int(lane) >> 1) & 3) + 4 * ((int(lane) >> 4) & 1);
            if (mb < activeRows) {
                if (block < 256) {
                    uint colBase = uint(block * 32 + nb);
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) {
                        qkv[uint(mb) * 8192u + colBase + j] = mppRoundBF(values[j]);
                        qkv[uint(mb) * 8192u + colBase + 16u + j] = mppRoundBF(values[4u + j]);
                    }
                } else if (block < 384) {
                    uint colBase = uint((block - 256) * 32 + nb);
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) {
                        z[uint(mb) * 4096u + colBase + j] = mppRoundBF(values[j]);
                        z[uint(mb) * 4096u + colBase + 16u + j] = mppRoundBF(values[4u + j]);
                    }
                } else if (block == 384) {
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) {
                        aOut[uint(mb) * 32u + uint(nb) + j] = mppRoundBF(values[j]);
                        aOut[uint(mb) * 32u + uint(nb) + 16u + j] = mppRoundBF(values[4u + j]);
                    }
                } else {
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) {
                        bOut[uint(mb) * 32u + uint(nb) + j] = mppRoundBF(values[j]);
                        bOut[uint(mb) * 32u + uint(nb) + 16u + j] = mppRoundBF(values[4u + j]);
                    }
                }
            }
        }
    }

    // Target merged self_attn input projection [9216, 2048] Q4 (Splits=2, M=1..8).
    kernel void mppAttnInQ4(device const uint4 *wPacked [[buffer(0)]],
                            device const ushort4 *sPacked [[buffer(1)]],
                            device const ushort4 *bPacked [[buffer(2)]],
                            device const bfloat *x [[buffer(3)]],
                            device float *q [[buffer(4)]],
                            device float *kOut [[buffer(5)]],
                            device float *vOut [[buffer(6)]],
                            constant uint2 &step [[buffer(12)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint split [[simdgroup_index_in_threadgroup]]) {
        const int block = int(tg.x);
        const int activeRows = int(step.y);
        threadgroup float partial[8 * 32];
        float values[8];
        mppAccumulateM8<2>(wPacked, sPacked, bPacked, x, 2048, activeRows, block, lane, split, values, partial);
        if (split == 0) {
            const int nb = 4 * (int(lane) & 1) + 8 * ((int(lane) >> 3) & 1);
            const int mb = ((int(lane) >> 1) & 3) + 4 * ((int(lane) >> 4) & 1);
            if (mb < activeRows) {
                if (block < 256) {
                    uint colBase = uint(block * 32 + nb);
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) {
                        q[uint(mb) * 8192u + colBase + j] = mppRoundBF(values[j]);
                        q[uint(mb) * 8192u + colBase + 16u + j] = mppRoundBF(values[4u + j]);
                    }
                } else if (block < 272) {
                    uint colBase = uint((block - 256) * 32 + nb);
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) {
                        kOut[uint(mb) * 512u + colBase + j] = mppRoundBF(values[j]);
                        kOut[uint(mb) * 512u + colBase + 16u + j] = mppRoundBF(values[4u + j]);
                    }
                } else {
                    uint colBase = uint((block - 272) * 32 + nb);
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) {
                        vOut[uint(mb) * 512u + colBase + j] = mppRoundBF(values[j]);
                        vOut[uint(mb) * 512u + colBase + 16u + j] = mppRoundBF(values[4u + j]);
                    }
                }
            }
        }
    }

    // Target fused Q4 lm_head [248320, 2048] + per-block (32-row) argmax via warp shuffle (7,760 blocks, Splits=2).
    kernel void mppLmHeadArgmaxQ4(device const uint4 *wPacked [[buffer(0)]],
                                  device const ushort4 *sPacked [[buffer(1)]],
                                  device const ushort4 *bPacked [[buffer(2)]],
                                  device const bfloat *x [[buffer(3)]],
                                  device float *partialVals [[buffer(4)]],
                                  device uint *partialIdxs [[buffer(5)]],
                                  constant uint4 &dims [[buffer(11)]],
                                  constant uint2 &step [[buffer(12)]],
                                  uint3 tg [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint split [[simdgroup_index_in_threadgroup]]) {
        const int block = int(tg.x);
        const int activeRows = int(step.y);
        threadgroup float partial[8 * 32];
        float values[8];
        mppAccumulateM8<2>(wPacked, sPacked, bPacked, x, 2048, activeRows, block, lane, split, values, partial);
        if (split == 0) {
            const int nb = 4 * (int(lane) & 1) + 8 * ((int(lane) >> 3) & 1);
            const int mb = ((int(lane) >> 1) & 3) + 4 * ((int(lane) >> 4) & 1);
            float bestV = -INFINITY;
            uint bestC = UINT_MAX;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v0 = values[j];
                float v1 = values[4 + j];
                uint c0 = uint(block * 32 + nb + j);
                uint c1 = uint(block * 32 + nb + 16 + j);
                if (v0 > bestV || (v0 == bestV && c0 < bestC)) { bestV = v0; bestC = c0; }
                if (v1 > bestV || (v1 == bestV && c1 < bestC)) { bestV = v1; bestC = c1; }
            }
            float ov = simd_shuffle_xor(bestV, 1); uint oc = simd_shuffle_xor(bestC, 1);
            if (ov > bestV || (ov == bestV && oc < bestC)) { bestV = ov; bestC = oc; }
            ov = simd_shuffle_xor(bestV, 8); oc = simd_shuffle_xor(bestC, 8);
            if (ov > bestV || (ov == bestV && oc < bestC)) { bestV = ov; bestC = oc; }
            if ((lane & 9u) == 0u && mb < activeRows) {
                uint numBlocks = dims.y / 32u;
                partialVals[uint(mb) * numBlocks + uint(block)] = bestV;
                partialIdxs[uint(mb) * numBlocks + uint(block)] = bestC;
            }
        }
    }

    // Target Q4 lm_head [248320, 2048] full FP32 logits readout for single-row sampling/constraints/logprobs (Splits=2).
    kernel void mppLmHeadLogitsQ4(device const uint4 *wPacked [[buffer(0)]],
                                  device const ushort4 *sPacked [[buffer(1)]],
                                  device const ushort4 *bPacked [[buffer(2)]],
                                  device const bfloat *x [[buffer(3)]],
                                  device float *logits [[buffer(4)]],
                                  constant uint4 &dims [[buffer(11)]],
                                  uint3 tg [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint split [[simdgroup_index_in_threadgroup]]) {
        const int block = int(tg.x);
        threadgroup float partial[8 * 32];
        float values[8];
        mppAccumulateM8<2>(wPacked, sPacked, bPacked, x, 2048, 1, block, lane, split, values, partial);
        if (split == 0) {
            const int nb = 4 * (int(lane) & 1) + 8 * ((int(lane) >> 3) & 1);
            const int mb = ((int(lane) >> 1) & 3) + 4 * ((int(lane) >> 4) & 1);
            if (mb == 0) {
                uint colBase = uint(block * 32 + nb);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    logits[colBase + j] = values[j];
                    logits[colBase + 16u + j] = values[4u + j];
                }
            }
        }
    }

    // Proposal-only DFlash2 draft linear Q4 (M8-tile, templated Splits and BF16/FP32 output).
    template<int Splits, bool outBF>
    kernel void mppDraftLinearQ4(device const uint4 *wPacked [[buffer(0)]],
                                 device const ushort4 *sPacked [[buffer(1)]],
                                 device const ushort4 *bPacked [[buffer(2)]],
                                 device const bfloat *x [[buffer(3)]],
                                 device void *yRaw [[buffer(4)]],
                                 constant uint4 &dims [[buffer(11)]],
                                 constant uint2 &step [[buffer(12)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint split [[simdgroup_index_in_threadgroup]]) {
        const int k = int(dims.x), n = int(dims.y), activeRows = int(step.y);
        const int block = int(tg.x);
        threadgroup float partial[(Splits > 1 ? Splits - 1 : 1) * 8 * 32];
        float values[8];
        mppAccumulateM8<Splits>(wPacked, sPacked, bPacked, x, k, activeRows, block, lane, split, values, partial);
        if (split == 0) {
            const int nb = 4 * (int(lane) & 1) + 8 * ((int(lane) >> 3) & 1);
            const int mb = ((int(lane) >> 1) & 3) + 4 * ((int(lane) >> 4) & 1);
            if (mb < activeRows) {
                uint colBase = uint(block * 32 + nb);
                if constexpr (outBF) {
                    device bfloat *y = static_cast<device bfloat *>(yRaw);
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) {
                        y[uint(mb) * uint(n) + colBase + j] = bfloat(mppRoundBF(values[j]));
                        y[uint(mb) * uint(n) + colBase + 16u + j] = bfloat(mppRoundBF(values[4u + j]));
                    }
                } else {
                    device float *y = static_cast<device float *>(yRaw);
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) {
                        y[uint(mb) * uint(n) + colBase + j] = mppRoundBF(values[j]);
                        y[uint(mb) * uint(n) + colBase + 16u + j] = mppRoundBF(values[4u + j]);
                    }
                }
            }
        }
    }

    // Proposal-only DFlash2 fused gate_proj + up_proj + SiLU*up [6144, 2048] Q4 (Splits=2, M8-tile).
    // Splits K=2048 across 2 SGs (384 SGs total) for full GPU occupancy and writes bfloat gate directly.
    kernel void mppDraftGateUpQ4(device const uint4 *gPacked [[buffer(0)]],
                                 device const ushort4 *gScales [[buffer(1)]],
                                 device const ushort4 *gBiases [[buffer(2)]],
                                 device const uint4 *uPacked [[buffer(3)]],
                                 device const ushort4 *uScales [[buffer(4)]],
                                 device const ushort4 *uBiases [[buffer(5)]],
                                 device const bfloat *x [[buffer(6)]],
                                 device bfloat *out [[buffer(7)]],
                                 constant uint2 &step [[buffer(12)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint split [[simdgroup_index_in_threadgroup]]) {
        const int block = int(tg.x);
        const int activeRows = int(step.y);
        const int kg = 32, first = int(split) * 16, last = first + 16;
        const int nb = 4 * (int(lane) & 1) + 8 * ((int(lane) >> 3) & 1);
        const int mb = ((int(lane) >> 1) & 3) + 4 * ((int(lane) >> 4) & 1);
        const device uint4 *gWords = gPacked + ulong(block) * kg * 64 + lane;
        const device ushort4 *gS = gScales + ulong(block) * kg * 8;
        const device ushort4 *gB = gBiases + ulong(block) * kg * 8;
        const device uint4 *uWords = uPacked + ulong(block) * kg * 64 + lane;
        const device ushort4 *uS = uScales + ulong(block) * kg * 8;
        const device ushort4 *uB = uBiases + ulong(block) * kg * 8;
        device const bfloat4 *x4 = reinterpret_cast<device const bfloat4 *>(x);
        constexpr auto descriptor = matmul2d_descriptor(
            8, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<descriptor, execution_simdgroups<1>> operation;
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a(
            const_cast<device bfloat *>(x), dextents<int32_t, 2>(2048, activeRows));
        auto ax = a.slice(0, 0);
        auto codes = operation.template get_right_input_cooperative_tensor<bfloat, half, float>();
        auto product = operation.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ax)>, metal::remove_addrspace_t<decltype(codes)>, float>();
        thread half2 *pairs = reinterpret_cast<thread half2 *>(&codes[0]);
        float gVal[8] = {}, uVal[8] = {};
        for (int group = first; group < last; ++group) {
            const float x0 = mppInlineGroupSum(x4, 512, mb, activeRows, group, lane);
            const int meta = group * 8 + nb / 4;
            auto input = a.slice(group * 64, 0);
            {
                const uint4 w0 = gWords[ulong(group) * 64], w1 = gWords[ulong(group) * 64 + 32];
                const ushort4 s0 = gS[meta], b0 = gB[meta], s1 = gS[meta + 4], b1 = gB[meta + 4];
                #pragma unroll
                for (int word = 0; word < 8; ++word) {
                    const uint packed = word < 4 ? w0[word] : w1[word - 4];
                    const uint low = packed & 0x0F0F0F0Fu, high = (packed >> 4) & 0x0F0F0F0Fu;
                    const int at = 16 * (word & 1) + 2 * (word >> 1);
                    pairs[at]     = as_type<half2>((low & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h);
                    pairs[at + 1] = as_type<half2>((high & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h);
                    pairs[at + 8] = as_type<half2>(((low >> 8) & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h);
                    pairs[at + 9] = as_type<half2>(((high >> 8) & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h);
                }
                operation.run(input, codes, product);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sc0 = as_type<float>(uint(s0[j]) << 16), bi0 = as_type<float>(uint(b0[j]) << 16);
                    const float sc1 = as_type<float>(uint(s1[j]) << 16), bi1 = as_type<float>(uint(b1[j]) << 16);
                    gVal[j]     = fma(sc0, product[j],     fma(bi0, x0, gVal[j]));
                    gVal[4 + j] = fma(sc1, product[8 + j], fma(bi1, x0, gVal[4 + j]));
                }
            }
            {
                const uint4 w0 = uWords[ulong(group) * 64], w1 = uWords[ulong(group) * 64 + 32];
                const ushort4 s0 = uS[meta], b0 = uB[meta], s1 = uS[meta + 4], b1 = uB[meta + 4];
                #pragma unroll
                for (int word = 0; word < 8; ++word) {
                    const uint packed = word < 4 ? w0[word] : w1[word - 4];
                    const uint low = packed & 0x0F0F0F0Fu, high = (packed >> 4) & 0x0F0F0F0Fu;
                    const int at = 16 * (word & 1) + 2 * (word >> 1);
                    pairs[at]     = as_type<half2>((low & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h);
                    pairs[at + 1] = as_type<half2>((high & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h);
                    pairs[at + 8] = as_type<half2>(((low >> 8) & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h);
                    pairs[at + 9] = as_type<half2>(((high >> 8) & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h);
                }
                operation.run(input, codes, product);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sc0 = as_type<float>(uint(s0[j]) << 16), bi0 = as_type<float>(uint(b0[j]) << 16);
                    const float sc1 = as_type<float>(uint(s1[j]) << 16), bi1 = as_type<float>(uint(b1[j]) << 16);
                    uVal[j]     = fma(sc0, product[j],     fma(bi0, x0, uVal[j]));
                    uVal[4 + j] = fma(sc1, product[8 + j], fma(bi1, x0, uVal[4 + j]));
                }
            }
        }
        threadgroup float partialG[8 * 32], partialU[8 * 32];
        if (split > 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                partialG[i * 32 + lane] = gVal[i];
                partialU[i * 32 + lane] = uVal[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (split == 0 && mb < activeRows) {
            uint colBase = uint(block * 32 + nb);
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                float gv0 = mppRoundBF(gVal[j] + partialG[j * 32u + lane]);
                float uv0 = mppRoundBF(uVal[j] + partialU[j * 32u + lane]);
                float gv1 = mppRoundBF(gVal[4u + j] + partialG[(4u + j) * 32u + lane]);
                float uv1 = mppRoundBF(uVal[4u + j] + partialU[(4u + j) * 32u + lane]);
                out[uint(mb) * 6144u + colBase + j] = bfloat(mppRoundBF(mppRoundBF(mppSilu(gv0)) * uv0));
                out[uint(mb) * 6144u + colBase + 16u + j] = bfloat(mppRoundBF(mppRoundBF(mppSilu(gv1)) * uv1));
            }
        }
    }

    // Proposal-only DFlash2 lm_head [98304, 2048] Q4 shortlist (12,288 buckets, r=1..7).
    // Blocks 0..<1024 (first 32,768 common BPE tokens): top-2 per 8-token lane (8 buckets/block = 8,192).
    // Blocks 1024..<3072 (32,768..98,303): top-1 per 16-token half-block (2 buckets/block = 4,096).
    kernel void mppDraftLmHeadShortlistQ4(device const uint4 *wPacked [[buffer(0)]],
                                          device const ushort4 *sPacked [[buffer(1)]],
                                          device const ushort4 *bPacked [[buffer(2)]],
                                          device const bfloat *x [[buffer(3)]],
                                          device float *bucketVals [[buffer(4)]],
                                          device uint *bucketIds [[buffer(5)]],
                                          constant uint2 &step [[buffer(12)]],
                                          uint3 tg [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint split [[simdgroup_index_in_threadgroup]]) {
        const int block = int(tg.x);
        const int activeRows = int(step.y);
        threadgroup float partial[8 * 32];
        float values[8];
        mppAccumulateM8<2>(wPacked, sPacked, bPacked, x, 2048, activeRows, block, lane, split, values, partial);
        if (split == 0) {
            const int nb = 4 * (int(lane) & 1) + 8 * ((int(lane) >> 3) & 1);
            const int mb = ((int(lane) >> 1) & 3) + 4 * ((int(lane) >> 4) & 1);
            float bestV = -INFINITY, secV = -INFINITY;
            uint bestC = uint(block * 32 + nb), secC = uint(block * 32 + nb + 1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v0 = mppRoundBF(values[j]);
                float v1 = mppRoundBF(values[4 + j]);
                if (!isfinite(v0)) v0 = -INFINITY;
                if (!isfinite(v1)) v1 = -INFINITY;
                uint c0 = uint(block * 32 + nb + j);
                uint c1 = uint(block * 32 + nb + 16 + j);
                if (v0 > bestV || (v0 == bestV && c0 < bestC)) {
                    secV = bestV; secC = bestC; bestV = v0; bestC = c0;
                } else if (v0 > secV || (v0 == secV && c0 < secC)) {
                    secV = v0; secC = c0;
                }
                if (v1 > bestV || (v1 == bestV && c1 < bestC)) {
                    secV = bestV; secC = bestC; bestV = v1; bestC = c1;
                } else if (v1 > secV || (v1 == secV && c1 < secC)) {
                    secV = v1; secC = c1;
                }
            }
            if (block < 1024) {
                if (mb > 0 && mb < activeRows) {
                    uint qIdx = (lane & 1u) | ((lane >> 2) & 2u);
                    uint bucketIdx = uint(block) * 8u + qIdx * 2u;
                    bucketVals[uint(mb - 1) * 12288u + bucketIdx] = bestV;
                    bucketIds[uint(mb - 1) * 12288u + bucketIdx] = bestC;
                    bucketVals[uint(mb - 1) * 12288u + bucketIdx + 1u] = secV;
                    bucketIds[uint(mb - 1) * 12288u + bucketIdx + 1u] = secC;
                }
            } else {
                float ov = simd_shuffle_xor(bestV, 1); uint oc = simd_shuffle_xor(bestC, 1);
                if (ov > bestV || (ov == bestV && oc < bestC)) { bestV = ov; bestC = oc; }
                if ((lane & 1u) == 0u && mb > 0 && mb < activeRows) {
                    uint halfBucket = (lane >> 3) & 1u;
                    uint bucketIdx = 8192u + uint(block - 1024) * 2u + halfBucket;
                    bucketVals[uint(mb - 1) * 12288u + bucketIdx] = bestV;
                    bucketIds[uint(mb - 1) * 12288u + bucketIdx] = bestC < 98304u ? bestC : uint(block * 32);
                }
            }
        }
    }

    template [[host_name("mppDraftLinearQ4_S4_BF")]] kernel void mppDraftLinearQ4<4, true>(
        device const uint4 *, device const ushort4 *, device const ushort4 *,
        device const bfloat *, device void *, constant uint4 &, constant uint2 &, uint3, uint, uint);
    template [[host_name("mppDraftLinearQ4_S8_BF")]] kernel void mppDraftLinearQ4<8, true>(
        device const uint4 *, device const ushort4 *, device const ushort4 *,
        device const bfloat *, device void *, constant uint4 &, constant uint2 &, uint3, uint, uint);
    """
}
#endif
