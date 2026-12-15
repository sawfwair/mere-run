#if os(macOS) && arch(arm64)
enum QwenMetalSource {
    static let algebra = """
    #include <metal_stdlib>
    using namespace metal;
    inline float bf(ushort x) { return as_type<float>(uint(x) << 16); }
    inline float4 bf4(ushort4 x) { return as_type<float4>(uint4(x) << 16); }
    inline float roundBF(float x) {
        uint u = as_type<uint>(x);
        return as_type<float>((u + 32767u + ((u >> 16) & 1u)) & 0xffff0000u);
    }
    inline ushort toBF(float x) {
        uint u = as_type<uint>(x);
        return ushort((u + 32767u + ((u >> 16) & 1u)) >> 16);
    }
    inline float logistic(float x) { return 1.f / (1.f + exp(-x)); }
    inline float silu(float x) { return x * logistic(x); }
    struct RouteGroup {
        uint expert;
        uint count;
        uchar slots[32];
    };
    struct DispatchArgs {
        uint x, y, z, pad;
    };
    // Deterministic top-8 selection per token, followed by compact sorted unique
    // expert grouping and indirect dispatch sizing for routeGateUp / routeDown16.
    kernel void selectAndGroup(device const float *logits [[buffer(0)]], device uint *ids [[buffer(1)]],
                               device float *prob [[buffer(2)]], device RouteGroup *groups [[buffer(3)]],
                               device DispatchArgs *args [[buffer(4)]], constant uint2 &step [[buffer(12)]],
                               uint tid [[thread_index_in_threadgroup]]) {
        uint sg = tid >> 5, lane = tid & 31;
        threadgroup uint tIds[256];
        for (uint r = sg; r < step.y; r += 8u) {
            device const float *rowLogits = logits + r * 256u;
            device uint *rowIds = ids + r * 8u;
            device float *rowProb = prob + r * 8u;
            float candidates[8];
            for (uint i = 0; i < 8; i++) candidates[i] = rowLogits[i * 32 + lane];
            float selected[8], denom = 0.f;
            for (uint k = 0; k < 8; k++) {
                uint j = 0;
                for (uint i = 1; i < 8; i++) if (candidates[i] > candidates[j]) j = i;
                float best = simd_max(candidates[j]);
                uint winner = simd_min(candidates[j] == best ? j * 32 + lane : 256u);
                if (lane == 0) {
                    rowIds[k] = winner;
                    tIds[r * 8u + k] = winner;
                }
                if (winner == j * 32 + lane) candidates[j] = -INFINITY;
                selected[k] = best;
                denom += exp(best - selected[0]);
            }
            if (lane < 8) rowProb[lane] = exp(selected[lane] - selected[0]) / denom;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Parallel unique-expert grouping: each of the 256 threads owns one expert ID (0..255).
        uint total = 8 * step.y;
        uchar mySlots[32];
        uint c = 0;
        for (uint i = 0; i < total; i++) {
            if (tIds[i] == tid) mySlots[c++] = uchar(i);
        }
        uint has = c > 0 ? 1u : 0u;
        uint localRank = simd_prefix_exclusive_sum(has);
        uint sgCount = simd_sum(has);
        threadgroup uint sgTotals[8];
        if (lane == 0) sgTotals[sg] = sgCount;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sgBase = 0;
        for (uint s = 0; s < sg; s++) sgBase += sgTotals[s];
        if (c > 0) {
            RouteGroup rg;
            rg.expert = tid;
            rg.count = c;
            for (uint k = 0; k < c; k++) rg.slots[k] = mySlots[k];
            groups[sgBase + localRank] = rg;
        }
        if (tid == 0) {
            uint n = 0;
            for (uint s = 0; s < 8; s++) n += sgTotals[s];
            args[0] = DispatchArgs{64, n, 1, 0};
            args[1] = DispatchArgs{128, n, 1, 0};
        }
    }
    // One work item per routed occurrence. Kept for direct unit-test compatibility.
    kernel void linkRoutes(device const uint *ids [[buffer(0)]], device uint2 *links [[buffer(1)]],
                           constant uint2 &step [[buffer(12)]], uint t [[thread_position_in_grid]]) {
        uint count=8*step.y;
        if(t>=count)return;
        uint next=count,prev=0,expert=ids[t];
        for(uint i=0;i<count;i++) {
            if(ids[i]==expert) {
                if(i<t)prev++;
                if(i>t)next=min(next,i);
            }
        }
        links[t]=uint2(prev%2,next);
    }
    // Fused routed gate_proj + up_proj + SiLU*up over compact unique experts.
    // Reads native bfloat4 mixed and writes bfloat gate; identical accumulation order across all widths.
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    kernel void routeGateUp(device const uint2 *gCodes [[buffer(0)]], device const bfloat *gScale [[buffer(1)]],
                            device const bfloat *gBias [[buffer(2)]], device const uint2 *uCodes [[buffer(3)]],
                            device const bfloat *uScale [[buffer(4)]], device const bfloat *uBias [[buffer(5)]],
                            device const bfloat4 *x [[buffer(6)]], device bfloat *out [[buffer(7)]],
                            device const RouteGroup *groups [[buffer(8)]], uint3 g [[thread_position_in_grid]]) {
        device const RouteGroup &rg = groups[g.y];
        uint row = g.x >> 5, lane = g.x & 31;
        uint offset = rg.expert * 512 + row;
        uint count = rg.count;
        if (count == 1) {
            uint tb = (uint(rg.slots[0]) >> 3) * 512;
            float ga = 0, ua = 0;
            for (uint i = lane; i < 128; i += 32) {
                uint2 gw = gCodes[offset * 128 + i];
                uint2 uw = uCodes[offset * 128 + i];
                uint grp = offset * 32 + (i >> 2);
                float gs = float(gScale[grp]), gz = float(gBias[grp]);
                float us = float(uScale[grp]), uz = float(uBias[grp]);
                float4 x0 = float4(x[tb + i * 4]), x1 = float4(x[tb + i * 4 + 1]);
                float4 x2 = float4(x[tb + i * 4 + 2]), x3 = float4(x[tb + i * 4 + 3]);
                float4 xs = (x0 + x1) + (x2 + x3);
                float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                float4 pg = fma(x0, float4((uint4(gw.x)>>uint4(0,4,8,12))&15u),
                            fma(x1, float4((uint4(gw.x)>>uint4(16,20,24,28))&15u),
                            fma(x2, float4((uint4(gw.y)>>uint4(0,4,8,12))&15u),
                                x3 * float4((uint4(gw.y)>>uint4(16,20,24,28))&15u))));
                float4 pu = fma(x0, float4((uint4(uw.x)>>uint4(0,4,8,12))&15u),
                            fma(x1, float4((uint4(uw.x)>>uint4(16,20,24,28))&15u),
                            fma(x2, float4((uint4(uw.y)>>uint4(0,4,8,12))&15u),
                                x3 * float4((uint4(uw.y)>>uint4(16,20,24,28))&15u))));
                ga = fma((pg.x + pg.y) + (pg.z + pg.w), gs, fma(xsum, gz, ga));
                ua = fma((pu.x + pu.y) + (pu.z + pu.w), us, fma(xsum, uz, ua));
            }
            float gv = simd_sum(ga), uv = simd_sum(ua);
            if (lane == 0) out[uint(rg.slots[0]) * 512 + row] = bfloat(roundBF(roundBF(silu(roundBF(gv))) * roundBF(uv)));
        } else if (count == 2) {
            uint tb0 = (uint(rg.slots[0]) >> 3) * 512, tb1 = (uint(rg.slots[1]) >> 3) * 512;
            float ga0 = 0, ua0 = 0, ga1 = 0, ua1 = 0;
            for (uint i = lane; i < 128; i += 32) {
                uint2 gw = gCodes[offset * 128 + i];
                uint2 uw = uCodes[offset * 128 + i];
                uint grp = offset * 32 + (i >> 2);
                float gs = float(gScale[grp]), gz = float(gBias[grp]);
                float us = float(uScale[grp]), uz = float(uBias[grp]);
                float4 g0 = float4((uint4(gw.x)>>uint4(0,4,8,12))&15u), g1 = float4((uint4(gw.x)>>uint4(16,20,24,28))&15u);
                float4 g2 = float4((uint4(gw.y)>>uint4(0,4,8,12))&15u), g3 = float4((uint4(gw.y)>>uint4(16,20,24,28))&15u);
                float4 u0 = float4((uint4(uw.x)>>uint4(0,4,8,12))&15u), u1 = float4((uint4(uw.x)>>uint4(16,20,24,28))&15u);
                float4 u2 = float4((uint4(uw.y)>>uint4(0,4,8,12))&15u), u3 = float4((uint4(uw.y)>>uint4(16,20,24,28))&15u);
                {
                    float4 x0 = float4(x[tb0 + i*4]), x1 = float4(x[tb0 + i*4 + 1]);
                    float4 x2 = float4(x[tb0 + i*4 + 2]), x3 = float4(x[tb0 + i*4 + 3]);
                    float4 xs = (x0 + x1) + (x2 + x3);
                    float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                    float4 pg = fma(x0, g0, fma(x1, g1, fma(x2, g2, x3 * g3)));
                    float4 pu = fma(x0, u0, fma(x1, u1, fma(x2, u2, x3 * u3)));
                    ga0 = fma((pg.x + pg.y) + (pg.z + pg.w), gs, fma(xsum, gz, ga0));
                    ua0 = fma((pu.x + pu.y) + (pu.z + pu.w), us, fma(xsum, uz, ua0));
                }
                {
                    float4 x0 = float4(x[tb1 + i*4]), x1 = float4(x[tb1 + i*4 + 1]);
                    float4 x2 = float4(x[tb1 + i*4 + 2]), x3 = float4(x[tb1 + i*4 + 3]);
                    float4 xs = (x0 + x1) + (x2 + x3);
                    float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                    float4 pg = fma(x0, g0, fma(x1, g1, fma(x2, g2, x3 * g3)));
                    float4 pu = fma(x0, u0, fma(x1, u1, fma(x2, u2, x3 * u3)));
                    ga1 = fma((pg.x + pg.y) + (pg.z + pg.w), gs, fma(xsum, gz, ga1));
                    ua1 = fma((pu.x + pu.y) + (pu.z + pu.w), us, fma(xsum, uz, ua1));
                }
            }
            float gv0 = simd_sum(ga0), uv0 = simd_sum(ua0);
            float gv1 = simd_sum(ga1), uv1 = simd_sum(ua1);
            if (lane == 0) {
                out[uint(rg.slots[0]) * 512 + row] = bfloat(roundBF(roundBF(silu(roundBF(gv0))) * roundBF(uv0)));
                out[uint(rg.slots[1]) * 512 + row] = bfloat(roundBF(roundBF(silu(roundBF(gv1))) * roundBF(uv1)));
            }
        } else {
            for (uint baseK = 0; baseK < count; baseK += 8u) {
                uint chunk = min(8u, count - baseK);
                float ga[8] = {}, ua[8] = {};
                uint tb[8];
                for (uint k = 0; k < chunk; k++) tb[k] = (uint(rg.slots[baseK + k]) >> 3) * 512;
                for (uint i = lane; i < 128; i += 32) {
                    uint2 gw = gCodes[offset * 128 + i];
                    uint2 uw = uCodes[offset * 128 + i];
                    uint grp = offset * 32 + (i >> 2);
                    float gs = float(gScale[grp]), gz = float(gBias[grp]);
                    float us = float(uScale[grp]), uz = float(uBias[grp]);
                    float4 g0 = float4((uint4(gw.x)>>uint4(0,4,8,12))&15u), g1 = float4((uint4(gw.x)>>uint4(16,20,24,28))&15u);
                    float4 g2 = float4((uint4(gw.y)>>uint4(0,4,8,12))&15u), g3 = float4((uint4(gw.y)>>uint4(16,20,24,28))&15u);
                    float4 u0 = float4((uint4(uw.x)>>uint4(0,4,8,12))&15u), u1 = float4((uint4(uw.x)>>uint4(16,20,24,28))&15u);
                    float4 u2 = float4((uint4(uw.y)>>uint4(0,4,8,12))&15u), u3 = float4((uint4(uw.y)>>uint4(16,20,24,28))&15u);
                    for (uint k = 0; k < chunk; k++) {
                        uint base = tb[k] + i * 4;
                        float4 x0 = float4(x[base]), x1 = float4(x[base + 1]);
                        float4 x2 = float4(x[base + 2]), x3 = float4(x[base + 3]);
                        float4 xs = (x0 + x1) + (x2 + x3);
                        float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                        float4 pg = fma(x0, g0, fma(x1, g1, fma(x2, g2, x3 * g3)));
                        float4 pu = fma(x0, u0, fma(x1, u1, fma(x2, u2, x3 * u3)));
                        ga[k] = fma((pg.x + pg.y) + (pg.z + pg.w), gs, fma(xsum, gz, ga[k]));
                        ua[k] = fma((pu.x + pu.y) + (pu.z + pu.w), us, fma(xsum, uz, ua[k]));
                    }
                }
                for (uint k = 0; k < chunk; k++) {
                    float gv = simd_sum(ga[k]), uv = simd_sum(ua[k]);
                    if (lane == 0) out[uint(rg.slots[baseK + k]) * 512 + row] = bfloat(roundBF(roundBF(silu(roundBF(gv))) * roundBF(uv)));
                }
            }
        }
    }
    // 16 lanes per output row: 1 uint4 (32 weights = half a quantization group) per lane, native bfloat4 x.
    kernel void routeDown16(device const uint4 *codes [[buffer(0)]], device const bfloat *scale [[buffer(1)]],
                            device const bfloat *bias [[buffer(2)]], device const bfloat4 *x [[buffer(3)]],
                            device float *y [[buffer(4)]], device const RouteGroup *groups [[buffer(5)]],
                            uint3 g [[thread_position_in_grid]]) {
        device const RouteGroup &rg = groups[g.y];
        uint row = g.x >> 4, sub = g.x & 15;
        uint offset = rg.expert * 2048 + row;
        uint count = rg.count;
        uint4 w = codes[offset * 16 + sub];
        float s = float(scale[offset * 8 + (sub >> 1)]);
        float z = float(bias[offset * 8 + (sub >> 1)]);
        for (uint k = 0; k < count; k++) {
            uint base = uint(rg.slots[k]) * 128 + sub * 8;
            float4 x0 = float4(x[base+0]), x1 = float4(x[base+1]), x2 = float4(x[base+2]), x3 = float4(x[base+3]);
            float4 x4 = float4(x[base+4]), x5 = float4(x[base+5]), x6 = float4(x[base+6]), x7 = float4(x[base+7]);
            float4 p0 = fma(x0, float4((uint4(w.x)>>uint4(0,4,8,12))&15u),
                        fma(x1, float4((uint4(w.x)>>uint4(16,20,24,28))&15u),
                        fma(x2, float4((uint4(w.y)>>uint4(0,4,8,12))&15u),
                            x3 * float4((uint4(w.y)>>uint4(16,20,24,28))&15u))));
            float4 p1 = fma(x4, float4((uint4(w.z)>>uint4(0,4,8,12))&15u),
                        fma(x5, float4((uint4(w.z)>>uint4(16,20,24,28))&15u),
                        fma(x6, float4((uint4(w.w)>>uint4(0,4,8,12))&15u),
                            x7 * float4((uint4(w.w)>>uint4(16,20,24,28))&15u))));
            float4 pt = p0 + p1;
            float4 st = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            float v = fma((pt.x + pt.y) + (pt.z + pt.w), s, ((st.x + st.y) + (st.z + st.w)) * z);
            v += simd_shuffle_xor(v, 1);
            v += simd_shuffle_xor(v, 2);
            v += simd_shuffle_xor(v, 4);
            v += simd_shuffle_xor(v, 8);
            if (sub == 0) y[uint(rg.slots[k]) * 2048 + row] = roundBF(v);
        }
    }
    #pragma clang fp reassociate(on)
    #pragma clang fp contract(on)
    template<bool up>
    kernel void routePair(device const uint *codes [[buffer(0)]], device const ushort *scale [[buffer(1)]],
                          device const ushort *bias [[buffer(2)]], device const float4 *x [[buffer(3)]],
                          device float *y [[buffer(4)]], device const uint *ids [[buffer(5)]],
                          device const uint2 *links [[buffer(6)]], constant uint2 &step [[buffer(12)]],
                          uint3 g [[thread_position_in_grid]]) {
        constexpr uint cols=up?2048:512, rows=up?512:2048;
        uint row=g.x/32, slot=g.y*8+row/rows;
        uint2 info=links[slot];
        if(info.x!=0)return;
        uint offset=ids[slot]*rows+row%rows;
        bool paired=info.y<step.y*8;
        uint a=(up?g.y:slot)*(cols/4);
        uint b=(up?(info.y>>3):info.y)*(cols/4);
        float first=0,second=0;
        #pragma unroll
        for(uint i=g.x%32;i<cols/8;i+=32) {
            uint w=codes[offset*(cols/8)+i];
            uint j=offset*(cols/64)+i/8;
            float s=bf(scale[j]), z=bf(bias[j]);
            float4 lo=float4((uint4(w)>>uint4(0,4,8,12))&15u)*s+z;
            float4 hi=float4((uint4(w)>>uint4(16,20,24,28))&15u)*s+z;
            first+=dot(lo,x[a+i*2])+dot(hi,x[a+i*2+1]);
            if(paired)second+=dot(lo,x[b+i*2])+dot(hi,x[b+i*2+1]);
        }
        first=simd_sum(first);
        second=simd_sum(second);
        if(g.x%32==0){
            y[slot*rows+row%rows]=roundBF(first);
            if(paired)y[info.y*rows+row%rows]=roundBF(second);
        }
    }
    template [[host_name("routeUp")]] kernel void routePair<true>(
        device const uint *, device const ushort *, device const ushort *, device const float4 *, device float *,
        device const uint *, device const uint2 *, constant uint2 &, uint3);
    template [[host_name("routeDown")]] kernel void routePair<false>(
        device const uint *, device const ushort *, device const ushort *, device const float4 *, device float *,
        device const uint *, device const uint2 *, constant uint2 &, uint3);
    // Generic reference for routed Q8 matrices and unpacking tests.
    // One SIMD group computes one output row. Every lane owns two columns per group on average.
    kernel void affine(device const uint *packed [[buffer(0)]],
                       device const ushort *scales [[buffer(1)]], device const ushort *biases [[buffer(2)]],
                       device const float *x [[buffer(3)]], device float *out [[buffer(4)]],
                       device const uint *routes [[buffer(5)]], constant uint4 &dims [[buffer(11)]],
                       uint3 grid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
        uint tid = grid.x;
        routes += grid.y * 8;
        uint output = tid >> 5;
        uint cols = dims.x, rows = dims.y, bits = dims.z;
        x += grid.y * (cols == 256 ? 260u : cols) * (dims.w == 2 ? 8u : 1u);
        out += grid.y * (rows == 256 && cols == 8192 ? 260u : rows) * (dims.w == 0 ? 1u : 8u);
        uint expert = dims.w == 0 ? 0 : output / rows;
        uint row = dims.w == 0 ? output : routes[expert] * rows + output % rows;
        if (dims.w == 2) x += expert * cols;
        uint stride = 32 / bits;
        uint words = cols / stride;
        float acc = 0;
        for (uint i = lane; i < words; i += 32) {
            uint word = packed[row * words + i];
            uint g = (row * cols + i * stride) >> 6;
            float scale = bf(scales[g]), bias = bf(biases[g]);
            float4 a = *reinterpret_cast<device const float4 *>(x + i * stride);
            if (bits == 4) {
                float4 b = *reinterpret_cast<device const float4 *>(x + i * stride + 4);
                uint4 even = uint4(word) >> uint4(0,4,8,12);
                uint4 odd = uint4(word) >> uint4(16,20,24,28);
                acc += dot(a, float4(even & 15u) * scale + bias)
                     + dot(b, float4(odd & 15u) * scale + bias);
            } else {
                acc += dot(a, float4(as_type<uchar4>(word)) * scale + bias);
            }
        }
        float total = simd_sum(acc);
        if (lane == 0) out[output] = roundBF(total);
    }
    kernel void embedding(device const uint *packed [[buffer(0)]],
                          device const ushort *scales [[buffer(1)]], device const ushort *biases [[buffer(2)]],
                          device float *hidden [[buffer(3)]], constant uint *tokens [[buffer(10)]],
                          uint3 grid [[thread_position_in_grid]]) {
        uint i = grid.x;
        hidden += grid.y * 8192;
        uint j = tokens[grid.y] * 2048 + i % 2048;
        float v = float((packed[j/8] >> ((j%8)*4)) & 15);
        hidden[i] = roundBF(v * bf(scales[j/64]) + bf(biases[j/64]));
    }
    // Every lane participates in both barriers, including lanes that have no columns.
    inline float reduce256(float v, uint t, threadgroup float *sums) {
        float partial = simd_sum(v);
        if (t % 32 == 0) sums[t/32] = partial;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = simd_sum(t % 32 < 8 ? sums[t % 32] : 0.f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return total;
    }
    kernel void normalize(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                          device float *y [[buffer(2)]], uint3 grid [[threadgroup_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]]) {
        uint g = grid.x;
        x += grid.y * 8192; y += grid.y * 8192;
        threadgroup float sums[8];
        uint offset = g * 2048;
        float vals[8], sq = 0.f;
        for (uint k=0; k<8; k++) {
            float v = x[offset + k*256 + t];
            vals[k] = v;
            sq += v * v;
        }
        float scale = rsqrt(reduce256(sq,t,sums) / 2048.f + 1e-6f);
        for (uint k=0; k<8; k++) {
            uint i = offset + k*256 + t;
            y[i] = roundBF(roundBF(vals[k]*scale) * bf(w[i]));
        }
    }
    // Same as normalize, writing exact BF16 (bfloat) into hcNormal for half the cache footprint.
    kernel void hcNormalize(device const float *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],
                            device bfloat *y [[buffer(2)]], uint3 grid [[threadgroup_position_in_grid]],
                            uint t [[thread_index_in_threadgroup]]) {
        uint g = grid.x;
        x += grid.y * 8192; y += grid.y * 8192;
        threadgroup float sums[8];
        uint offset = g * 2048;
        float vals[8], sq = 0.f;
        for (uint k=0; k<8; k++) {
            float v = x[offset + k*256 + t];
            vals[k] = v;
            sq += v * v;
        }
        float scale = rsqrt(reduce256(sq,t,sums) / 2048.f + 1e-6f);
        for (uint k=0; k<8; k++) {
            uint i = offset + k*256 + t;
            y[i] = bfloat(roundBF(roundBF(vals[k]*scale) * float(w[i])));
        }
    }
    // Fused residual update + HC stream RMSNorm into BF16 hcNormal.
    kernel void residualNormalize(device float *hidden [[buffer(0)]], device const bfloat *low [[buffer(1)]],
                                  device const float *block [[buffer(2)]], device const bfloat *w [[buffer(3)]],
                                  device bfloat *y [[buffer(4)]], uint3 grid [[threadgroup_position_in_grid]],
                                  uint t [[thread_index_in_threadgroup]]) {
        uint g = grid.x;
        hidden += grid.y * 8192; low += grid.y * 260; block += grid.y * 2048; y += grid.y * 8192;
        threadgroup float sums[8];
        uint offset = g * 2048;
        float gain = 2.f * roundBF(logistic(float(low[256 + g]) * 0.25f));
        float vals[8], sq = 0.f;
        for (uint k=0; k<8; k++) {
            uint j = k * 256 + t;
            uint i = offset + j;
            float h = roundBF(hidden[i] + roundBF(gain * block[j]));
            hidden[i] = h;
            vals[k] = h;
            sq += h * h;
        }
        float scale = rsqrt(reduce256(sq,t,sums) / 2048.f + 1e-6f);
        for (uint k=0; k<8; k++) {
            uint i = offset + k*256 + t;
            y[i] = bfloat(roundBF(roundBF(vals[k]*scale) * float(w[i])));
        }
    }
    // Fused mergeExperts + residual + HC stream RMSNorm into BF16 hcNormal.
    kernel void mergeResidualNormalize(device float *hidden [[buffer(0)]], device const bfloat *low [[buffer(1)]],
                                       device const float *experts [[buffer(2)]], device const float *scores [[buffer(3)]],
                                       device const float *shared [[buffer(4)]], device const float *blend [[buffer(5)]],
                                       device const bfloat *w [[buffer(6)]], device bfloat *y [[buffer(7)]],
                                       uint3 grid [[threadgroup_position_in_grid]],
                                       uint t [[thread_index_in_threadgroup]]) {
        uint g = grid.x;
        hidden += grid.y * 8192; low += grid.y * 260;
        experts += grid.y * 16384; scores += grid.y * 8;
        shared += grid.y * 2048; blend += grid.y;
        y += grid.y * 8192;
        threadgroup float sums[8];
        uint offset = g * 2048;
        float gain = 2.f * roundBF(logistic(float(low[256 + g]) * 0.25f));
        float sb = roundBF(logistic(blend[0]));
        float sc[8];
        #pragma unroll
        for (uint e = 0; e < 8; e++) sc[e] = scores[e];
        float vals[8], sq = 0.f;
        for (uint k = 0; k < 8; k++) {
            uint j = k * 256 + t;
            float a = 0.f;
            #pragma unroll
            for (uint e = 0; e < 8; e++) a += sc[e] * experts[2048u * e + j];
            float blk = roundBF(roundBF(a) + roundBF(sb * shared[j]));
            uint i = offset + j;
            float h = roundBF(hidden[i] + roundBF(gain * blk));
            hidden[i] = h;
            vals[k] = h;
            sq += h * h;
        }
        float scale = rsqrt(reduce256(sq, t, sums) / 2048.f + 1e-6f);
        for (uint k = 0; k < 8; k++) {
            uint i = offset + k * 256 + t;
            y[i] = bfloat(roundBF(roundBF(vals[k] * scale) * float(w[i])));
        }
    }
    kernel void compress(device float *low [[buffer(0)]], uint3 grid [[thread_position_in_grid]]) {
        uint i = grid.x;
        low += grid.y * 260;
        low[i] = roundBF(silu(low[i]*0.25f));
    }
    kernel void mixStreams(device const float *streams [[buffer(0)]], device const float *gate [[buffer(1)]],
                           device float *mixed [[buffer(2)]], uint3 grid [[thread_position_in_grid]]) {
        uint i = grid.x;
        streams += grid.y * 8192; gate += grid.y * 8192; mixed += grid.y * 2048;
        float acc = 0;
        for (uint j=i; j<8192; j+=2048) acc += roundBF(streams[j]*roundBF(logistic(gate[j])));
        mixed[i] = roundBF(acc * 0.25f);
    }
    kernel void residualBF(device float *hidden [[buffer(0)]], device const bfloat *low [[buffer(1)]],
                           device const float *block [[buffer(2)]], uint3 grid [[thread_position_in_grid]]) {
        uint i = grid.x;
        hidden += grid.y * 8192; low += grid.y * 260; block += grid.y * 2048;
        float gain = 2.f * roundBF(logistic(float(low[256+i/2048])*0.25f));
        hidden[i] = roundBF(hidden[i] + roundBF(gain*block[i%2048]));
    }
    kernel void residual(device float *hidden [[buffer(0)]], device const float *low [[buffer(1)]],
                         device const float *block [[buffer(2)]], uint3 grid [[thread_position_in_grid]]) {
        uint i = grid.x;
        hidden += grid.y * 8192; low += grid.y * 260; block += grid.y * 2048;
        float gain = 2.f * roundBF(logistic(low[256+i/2048]*0.25f));
        hidden[i] = roundBF(hidden[i] + roundBF(gain*block[i%2048]));
    }
    kernel void router(device const float4 *x [[buffer(0)]], device const ushort4 *w [[buffer(1)]],
                       device float *logits [[buffer(2)]], uint3 grid [[thread_position_in_grid]]) {
        uint tid = grid.x;
        x += grid.y*512; logits += grid.y*256;
        uint row = tid/32;
        float4 v=0;
        #pragma unroll
        for (uint j=tid%32; j<512; j+=32)
            v=fma(x[j],as_type<float4>(uint4(w[row*512+j])<<16),v);
        float sum=simd_sum((v.x+v.y)+(v.z+v.w));
        if (tid%32==0) logits[row]=sum;
    }
    // Stable index order for exact ties. Normalize over only the winning experts.
    kernel void selectEight(device const float *logits [[buffer(0)]], device uint *ids [[buffer(1)]],
                            device float *prob [[buffer(2)]], uint lane [[thread_index_in_simdgroup]], uint3 grid [[threadgroup_position_in_grid]]) {
        logits += grid.y * 256; ids += grid.y * 8; prob += grid.y * 8;
        float candidates[8];
        for (uint i=0;i<8;i++) candidates[i]=logits[i*32+lane];
        float selected[8], denom=0.f;
        for (uint k=0;k<8;k++) {
            uint j=0;
            for (uint i=1;i<8;i++) if (candidates[i]>candidates[j]) j=i;
            float best = simd_max(candidates[j]);
            uint winner = simd_min(candidates[j]==best ? j*32+lane : 256u);
            if (lane==0) ids[k]=winner;
            if (winner==j*32+lane) candidates[j]=-INFINITY;
            selected[k]=best;
            denom+=exp(best-selected[0]);
        }
        if (lane<8) prob[lane]=exp(selected[lane]-selected[0])/denom;
    }
    kernel void glu(device float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
                    uint3 size [[threads_per_grid]], uint3 grid [[thread_position_in_grid]]) {
        uint i = grid.x + grid.y * size.x;
        gate[i] = roundBF(roundBF(silu(gate[i]))*up[i]);
    }
    kernel void mergeExperts(device const float *experts [[buffer(0)]], device const float *scores [[buffer(1)]],
                             device const float *shared [[buffer(2)]], device const float *blend [[buffer(3)]],
                             device float *out [[buffer(4)]], uint3 grid [[thread_position_in_grid]]) {
        uint i = grid.x;
        experts += grid.y * 16384; scores += grid.y * 8; shared += grid.y * 2048; blend += grid.y * 1; out += grid.y * 2048;
        float a=0;
        for (uint j=0;j<8;j++) a+=scores[j]*experts[2048*j+i];
        out[i]=roundBF(roundBF(a)+roundBF(roundBF(logistic(blend[0]))*shared[i]));
    }
    kernel void bestToken(device const float *logits [[buffer(0)]], device uint *result [[buffer(1)]],
                          constant uint4 &dims [[buffer(11)]], uint t [[thread_index_in_threadgroup]], uint3 grid [[threadgroup_position_in_grid]]) {
        result += grid.y; logits += grid.y * dims.x;
        threadgroup float scores[8];
        threadgroup uint ids[8];
        float best=-INFINITY;
        uint index=UINT_MAX;
        for (uint j=t;j<dims.x;j+=256) {
            if (logits[j]>best) { best=logits[j]; index=j; }
        }
        float m=simd_max(best);
        uint idx=simd_min(best==m?index:UINT_MAX);
        if (t%32==0) { scores[t/32]=m; ids[t/32]=idx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t<32) {
            float s=t<8?scores[t]:-INFINITY;
            float high=simd_max(s);
            uint winner=simd_min(t<8 && s==high?ids[t]:UINT_MAX);
            if (t==0) result[0]=winner;
        }
    }
    // Block-level argmax reduction over partial maxima written by lmHeadArgmax.
    kernel void bestTokenReduce(device const float *vals [[buffer(0)]], device const uint *idxs [[buffer(1)]],
                                device uint *result [[buffer(2)]], constant uint4 &dims [[buffer(11)]],
                                uint t [[thread_index_in_threadgroup]], uint3 grid [[threadgroup_position_in_grid]]) {
        uint count = dims.x;
        vals += grid.y * count;
        idxs += grid.y * count;
        result += grid.y;
        threadgroup float scores[8];
        threadgroup uint ids[8];
        float best = -INFINITY;
        uint index = UINT_MAX;
        for (uint j = t; j < count; j += 256) {
            float v = vals[j];
            uint id = idxs[j];
            if (v > best || (v == best && id < index)) { best = v; index = id; }
        }
        float m = simd_max(best);
        uint idx = simd_min(best == m ? index : UINT_MAX);
        if (t % 32 == 0) { scores[t / 32] = m; ids[t / 32] = idx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < 32) {
            float s = t < 8 ? scores[t] : -INFINITY;
            float high = simd_max(s);
            uint winner = simd_min(t < 8 && s == high ? ids[t] : UINT_MAX);
            if (t == 0) result[0] = winner;
        }
    }
    // Fused Q4 lm_head + threadgroup argmax reduction reading native bfloat4 mixed.
    // M=2 rows per SIMD group share bfloat4 x loads with scalar float accumulators (zero TG pre-barrier).
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(on)
    template<uint N, uint M>
    kernel void lmHeadArgmax(device const uint *packed [[buffer(0)]],
                             device const bfloat *scales [[buffer(1)]], device const bfloat *biases [[buffer(2)]],
                             device const bfloat4 *x [[buffer(3)]], device float *partialVals [[buffer(4)]],
                             device uint *partialIdxs [[buffer(5)]], constant uint4 &dims [[buffer(11)]],
                             uint tgId [[threadgroup_position_in_grid]],
                             uint tidInTG [[thread_index_in_threadgroup]]) {
        uint sg = tidInTG >> 5, lane = tidInTG & 31;
        uint baseRow = (tgId * 8u + sg) * 2u;
        float acc0[N] = {}, acc1[N] = {};
        for (uint j = lane; j < 256u; j += 32u) {
            uint gOff = j >> 3;
            uint w0 = packed[baseRow * 256u + j];
            uint w1 = packed[(baseRow + 1u) * 256u + j];
            float s0 = float(scales[baseRow * 32u + gOff]), b0 = float(biases[baseRow * 32u + gOff]);
            float s1 = float(scales[(baseRow + 1u) * 32u + gOff]), b1 = float(biases[(baseRow + 1u) * 32u + gOff]);
            float4 lo0 = fma(float4((uint4(w0) >> uint4(0, 4, 8, 12)) & 15u), s0, b0);
            float4 hi0 = fma(float4((uint4(w0) >> uint4(16, 20, 24, 28)) & 15u), s0, b0);
            float4 lo1 = fma(float4((uint4(w1) >> uint4(0, 4, 8, 12)) & 15u), s1, b1);
            float4 hi1 = fma(float4((uint4(w1) >> uint4(16, 20, 24, 28)) & 15u), s1, b1);
            #pragma unroll
            for (uint r = 0; r < N; r++) {
                uint col = r * 512u + 2u * j;
                float4 x0 = float4(x[col]), x1 = float4(x[col + 1]);
                acc0[r] += dot(x0, lo0) + dot(x1, hi0);
                acc1[r] += dot(x0, lo1) + dot(x1, hi1);
            }
        }
        threadgroup float sgVals[N][8];
        threadgroup uint sgIdxs[N][8];
        #pragma unroll
        for (uint r = 0; r < N; r++) {
            float v0 = simd_sum(acc0[r]);
            float v1 = simd_sum(acc1[r]);
            if (lane == 0) {
                if (v1 > v0) { sgVals[r][sg] = v1; sgIdxs[r][sg] = baseRow + 1u; }
                else { sgVals[r][sg] = v0; sgIdxs[r][sg] = baseRow; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tidInTG < 32) {
            uint numTGs = dims.y / 16u;
            #pragma unroll
            for (uint r = 0; r < N; r++) {
                float v = tidInTG < 8 ? sgVals[r][tidInTG] : -INFINITY;
                float hi = simd_max(v);
                uint win = simd_min(tidInTG < 8 && v == hi ? sgIdxs[r][tidInTG] : UINT_MAX);
                if (tidInTG == 0) {
                    partialVals[r * numTGs + tgId] = hi;
                    partialIdxs[r * numTGs + tgId] = win;
                }
            }
        }
    }
    // Metal 3 fallback Q4 lm_head [248320, 2048] full FP32 logits readout for single-row sampling/constraints/logprobs.
    kernel void lmHeadLogits(device const uint *packed [[buffer(0)]],
                             device const bfloat *scales [[buffer(1)]], device const bfloat *biases [[buffer(2)]],
                             device const bfloat4 *x [[buffer(3)]], device float *logits [[buffer(4)]],
                             uint tid [[thread_position_in_grid]]) {
        uint baseRow = (tid >> 5) * 2u, lane = tid & 31u;
        float acc0 = 0.f, acc1 = 0.f;
        for (uint j = lane; j < 256u; j += 32u) {
            uint gOff = j >> 3;
            uint w0 = packed[baseRow * 256u + j];
            uint w1 = packed[(baseRow + 1u) * 256u + j];
            float s0 = float(scales[baseRow * 32u + gOff]), b0 = float(biases[baseRow * 32u + gOff]);
            float s1 = float(scales[(baseRow + 1u) * 32u + gOff]), b1 = float(biases[(baseRow + 1u) * 32u + gOff]);
            float4 lo0 = fma(float4((uint4(w0) >> uint4(0, 4, 8, 12)) & 15u), s0, b0);
            float4 hi0 = fma(float4((uint4(w0) >> uint4(16, 20, 24, 28)) & 15u), s0, b0);
            float4 lo1 = fma(float4((uint4(w1) >> uint4(0, 4, 8, 12)) & 15u), s1, b1);
            float4 hi1 = fma(float4((uint4(w1) >> uint4(16, 20, 24, 28)) & 15u), s1, b1);
            float4 x0 = float4(x[2u * j]), x1 = float4(x[2u * j + 1u]);
            acc0 += dot(x0, lo0) + dot(x1, hi0);
            acc1 += dot(x0, lo1) + dot(x1, hi1);
        }
        float v0 = simd_sum(acc0), v1 = simd_sum(acc1);
        if (lane == 0u) {
            logits[baseRow] = v0;
            logits[baseRow + 1u] = v1;
        }
    }
    // Fused input_mix_weight_down (uint4 loads, group-hoisted FMA, native bfloat4 hcNormal) + compress -> bfloat low.
    template<uint N>
    kernel void hcDownCompress(device const uint4 *packed [[buffer(0)]],
                               device const bfloat *scales [[buffer(1)]], device const bfloat *biases [[buffer(2)]],
                               device const bfloat4 *x [[buffer(3)]], device bfloat *out [[buffer(4)]],
                               constant uint4 &dims [[buffer(11)]], uint tid [[thread_position_in_grid]]) {
        uint row = tid >> 8, lane = tid & 255;
        threadgroup float parts[N][8];
        float acc[N] = {};
        if (dims.z == 4u) {
            uint4 w = packed[row * 256u + lane];
            uint g = row * 128u + (lane >> 1);
            float s = float(scales[g]), b = float(biases[g]);
            {
                float4 w0 = float4((uint4(w.x) >> uint4(0, 4, 8, 12)) & 15u);
                float4 w1 = float4((uint4(w.x) >> uint4(16, 20, 24, 28)) & 15u);
                float4 w2 = float4((uint4(w.y) >> uint4(0, 4, 8, 12)) & 15u);
                float4 w3 = float4((uint4(w.y) >> uint4(16, 20, 24, 28)) & 15u);
                #pragma unroll
                for (uint r = 0; r < N; r++) {
                    uint col = r * 2048u + lane * 8u;
                    float4 x0 = float4(x[col]), x1 = float4(x[col + 1]);
                    float4 x2 = float4(x[col + 2]), x3 = float4(x[col + 3]);
                    float4 xs = (x0 + x1) + (x2 + x3);
                    float4 p = fma(x0, w0, fma(x1, w1, fma(x2, w2, x3 * w3)));
                    acc[r] = fma((p.x + p.y) + (p.z + p.w), s, fma((xs.x + xs.y) + (xs.z + xs.w), b, acc[r]));
                }
            }
            {
                float4 w4 = float4((uint4(w.z) >> uint4(0, 4, 8, 12)) & 15u);
                float4 w5 = float4((uint4(w.z) >> uint4(16, 20, 24, 28)) & 15u);
                float4 w6 = float4((uint4(w.w) >> uint4(0, 4, 8, 12)) & 15u);
                float4 w7 = float4((uint4(w.w) >> uint4(16, 20, 24, 28)) & 15u);
                #pragma unroll
                for (uint r = 0; r < N; r++) {
                    uint col = r * 2048u + lane * 8u + 4u;
                    float4 x0 = float4(x[col]), x1 = float4(x[col + 1]);
                    float4 x2 = float4(x[col + 2]), x3 = float4(x[col + 3]);
                    float4 xs = (x0 + x1) + (x2 + x3);
                    float4 p = fma(x0, w4, fma(x1, w5, fma(x2, w6, x3 * w7)));
                    acc[r] = fma((p.x + p.y) + (p.z + p.w), s, fma((xs.x + xs.y) + (xs.z + xs.w), b, acc[r]));
                }
            }
        } else {
            #pragma unroll
            for (uint j = lane; j < 512u; j += 256u) {
                uint4 w = packed[row * 512u + j];
                uint g = row * 128u + (j >> 2);
                float s = float(scales[g]), b = float(biases[g]);
                float4 w0 = float4(as_type<uchar4>(w.x));
                float4 w1 = float4(as_type<uchar4>(w.y));
                float4 w2 = float4(as_type<uchar4>(w.z));
                float4 w3 = float4(as_type<uchar4>(w.w));
                #pragma unroll
                for (uint r = 0; r < N; r++) {
                    uint col = r * 2048u + j * 4u;
                    float4 x0 = float4(x[col]), x1 = float4(x[col + 1]);
                    float4 x2 = float4(x[col + 2]), x3 = float4(x[col + 3]);
                    float4 xs = (x0 + x1) + (x2 + x3);
                    float4 p = fma(x0, w0, fma(x1, w1, fma(x2, w2, x3 * w3)));
                    acc[r] = fma((p.x + p.y) + (p.z + p.w), s, fma((xs.x + xs.y) + (xs.z + xs.w), b, acc[r]));
                }
            }
        }
        #pragma unroll
        for (uint r = 0; r < N; r++) {
            float v = simd_sum(acc[r]);
            if ((lane & 31) == 0) parts[r][lane >> 5] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 32) {
            #pragma unroll
            for (uint r = 0; r < N; r++) {
                float sum = simd_sum(lane < 8 ? parts[r][lane] : 0.f);
                if (lane == 0) {
                    float val = roundBF(sum);
                    if (row < 256) val = roundBF(silu(val * 0.25f));
                    out[r * 260u + row] = bfloat(val);
                }
            }
        }
    }
    // Fused input_mix_weight_up (16-lane single-load, M=4 streams/half-SG, Q8 or Q4 interleaved [2048, 4, 256]) + mixStreams -> bfloat mixed.
    // 2048 channels x 16 lanes = 32,768 threads, zero TG memory, zero barriers, 4x low-vector reuse.
    template<uint N>
    kernel void hcUpMix(device const uint2 *packed [[buffer(0)]],
                        device const bfloat *scales [[buffer(1)]], device const bfloat *biases [[buffer(2)]],
                        device const bfloat4 *low [[buffer(3)]], device const bfloat *hcNormal [[buffer(4)]],
                        device bfloat *mixed [[buffer(5)]], constant uint4 &dims [[buffer(11)]],
                        uint tid [[thread_position_in_grid]]) {
        uint i = tid >> 4;
        uint sub = tid & 15u;
        uint r0 = i * 4u, r1 = r0 + 1u, r2 = r0 + 2u, r3 = r0 + 3u;
        uint gOff = sub >> 2;
        float sc0 = float(scales[r0 * 4u + gOff]), bi0 = float(biases[r0 * 4u + gOff]);
        float sc1 = float(scales[r1 * 4u + gOff]), bi1 = float(biases[r1 * 4u + gOff]);
        float sc2 = float(scales[r2 * 4u + gOff]), bi2 = float(biases[r2 * 4u + gOff]);
        float sc3 = float(scales[r3 * 4u + gOff]), bi3 = float(biases[r3 * 4u + gOff]);
        float4 a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3;
        if (dims.z == 4u) {
            uint2 w0 = packed[r0 * 16u + sub], w1 = packed[r1 * 16u + sub];
            uint2 w2 = packed[r2 * 16u + sub], w3 = packed[r3 * 16u + sub];
            a0 = float4((uint4(w0.x) >> uint4(0, 4, 8, 12)) & 15u); a1 = float4((uint4(w0.x) >> uint4(16, 20, 24, 28)) & 15u);
            a2 = float4((uint4(w0.y) >> uint4(0, 4, 8, 12)) & 15u); a3 = float4((uint4(w0.y) >> uint4(16, 20, 24, 28)) & 15u);
            b0 = float4((uint4(w1.x) >> uint4(0, 4, 8, 12)) & 15u); b1 = float4((uint4(w1.x) >> uint4(16, 20, 24, 28)) & 15u);
            b2 = float4((uint4(w1.y) >> uint4(0, 4, 8, 12)) & 15u); b3 = float4((uint4(w1.y) >> uint4(16, 20, 24, 28)) & 15u);
            c0 = float4((uint4(w2.x) >> uint4(0, 4, 8, 12)) & 15u); c1 = float4((uint4(w2.x) >> uint4(16, 20, 24, 28)) & 15u);
            c2 = float4((uint4(w2.y) >> uint4(0, 4, 8, 12)) & 15u); c3 = float4((uint4(w2.y) >> uint4(16, 20, 24, 28)) & 15u);
            d0 = float4((uint4(w3.x) >> uint4(0, 4, 8, 12)) & 15u); d1 = float4((uint4(w3.x) >> uint4(16, 20, 24, 28)) & 15u);
            d2 = float4((uint4(w3.y) >> uint4(0, 4, 8, 12)) & 15u); d3 = float4((uint4(w3.y) >> uint4(16, 20, 24, 28)) & 15u);
        } else {
            device const uint4 *packed4 = reinterpret_cast<device const uint4 *>(packed);
            uint4 w0 = packed4[r0 * 16u + sub], w1 = packed4[r1 * 16u + sub];
            uint4 w2 = packed4[r2 * 16u + sub], w3 = packed4[r3 * 16u + sub];
            a0 = float4(as_type<uchar4>(w0.x)); a1 = float4(as_type<uchar4>(w0.y));
            a2 = float4(as_type<uchar4>(w0.z)); a3 = float4(as_type<uchar4>(w0.w));
            b0 = float4(as_type<uchar4>(w1.x)); b1 = float4(as_type<uchar4>(w1.y));
            b2 = float4(as_type<uchar4>(w1.z)); b3 = float4(as_type<uchar4>(w1.w));
            c0 = float4(as_type<uchar4>(w2.x)); c1 = float4(as_type<uchar4>(w2.y));
            c2 = float4(as_type<uchar4>(w2.z)); c3 = float4(as_type<uchar4>(w2.w));
            d0 = float4(as_type<uchar4>(w3.x)); d1 = float4(as_type<uchar4>(w3.y));
            d2 = float4(as_type<uchar4>(w3.z)); d3 = float4(as_type<uchar4>(w3.w));
        }
        #pragma unroll
        for (uint r = 0; r < N; r++) {
            uint base = r * 65u + sub * 4u;
            float4 x0 = float4(low[base]), x1 = float4(low[base + 1]);
            float4 x2 = float4(low[base + 2]), x3 = float4(low[base + 3]);
            float4 xs = (x0 + x1) + (x2 + x3);
            float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            float4 p0 = fma(x0, a0, fma(x1, a1, fma(x2, a2, x3 * a3)));
            float4 p1 = fma(x0, b0, fma(x1, b1, fma(x2, b2, x3 * b3)));
            float4 p2 = fma(x0, c0, fma(x1, c1, fma(x2, c2, x3 * c3)));
            float4 p3 = fma(x0, d0, fma(x1, d1, fma(x2, d2, x3 * d3)));
            float v0 = fma((p0.x + p0.y) + (p0.z + p0.w), sc0, xsum * bi0);
            float v1 = fma((p1.x + p1.y) + (p1.z + p1.w), sc1, xsum * bi1);
            float v2 = fma((p2.x + p2.y) + (p2.z + p2.w), sc2, xsum * bi2);
            float v3 = fma((p3.x + p3.y) + (p3.z + p3.w), sc3, xsum * bi3);
            v0 += simd_shuffle_xor(v0, 1); v0 += simd_shuffle_xor(v0, 2); v0 += simd_shuffle_xor(v0, 4); v0 += simd_shuffle_xor(v0, 8);
            v1 += simd_shuffle_xor(v1, 1); v1 += simd_shuffle_xor(v1, 2); v1 += simd_shuffle_xor(v1, 4); v1 += simd_shuffle_xor(v1, 8);
            v2 += simd_shuffle_xor(v2, 1); v2 += simd_shuffle_xor(v2, 2); v2 += simd_shuffle_xor(v2, 4); v2 += simd_shuffle_xor(v2, 8);
            v3 += simd_shuffle_xor(v3, 1); v3 += simd_shuffle_xor(v3, 2); v3 += simd_shuffle_xor(v3, 4); v3 += simd_shuffle_xor(v3, 8);
            if (sub == 0u) {
                uint hBase = r * 8192u + i;
                float m0 = roundBF(float(hcNormal[hBase]) * roundBF(logistic(roundBF(v0))));
                float m1 = roundBF(float(hcNormal[hBase + 2048u]) * roundBF(logistic(roundBF(v1))));
                float m2 = roundBF(float(hcNormal[hBase + 4096u]) * roundBF(logistic(roundBF(v2))));
                float m3 = roundBF(float(hcNormal[hBase + 6144u]) * roundBF(logistic(roundBF(v3))));
                float sum = ((m0 + m1) + m2) + m3;
                mixed[r * 2048u + i] = bfloat(roundBF(sum * 0.25f));
            }
        }
    }
    // Batched BF16 router [256, 2048]: native bfloat4 x and w, 128 threads/row.
    template<uint N>
    kernel void routerMulti(device const bfloat4 *x [[buffer(0)]], device const bfloat4 *w [[buffer(1)]],
                            device float *logits [[buffer(2)]],
                            uint tgId [[threadgroup_position_in_grid]],
                            uint tidInTG [[thread_index_in_threadgroup]]) {
        uint localRow = tidInTG >> 7;
        uint sub = tidInTG & 127;
        uint sg = sub >> 5, lane = sub & 31;
        uint row = tgId * 2u + localRow;
        float4 acc[N] = {};
        #pragma unroll
        for (uint iter = 0; iter < 4; iter++) {
            uint j = sub + iter * 128u;
            float4 wv = float4(w[row * 512u + j]);
            #pragma unroll
            for (uint r = 0; r < N; r++) acc[r] = fma(float4(x[r * 512u + j]), wv, acc[r]);
        }
        threadgroup float parts[2][N][4];
        #pragma unroll
        for (uint r = 0; r < N; r++) {
            float v = simd_sum((acc[r].x + acc[r].y) + (acc[r].z + acc[r].w));
            if (lane == 0) parts[localRow][r][sg] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sub == 0) {
            #pragma unroll
            for (uint r = 0; r < N; r++) {
                logits[r * 256u + row] = (parts[localRow][r][0] + parts[localRow][r][1])
                                       + (parts[localRow][r][2] + parts[localRow][r][3]);
            }
        }
    }
    // Fused routerMulti (tgId < 128) + sharedGateUp (tgId >= 128) in a single serial dispatch (385 TGs).
    template<uint N>
    kernel void routerAndSharedGateUp(device const uint2 *gCodes [[buffer(0)]], device const bfloat *gScale [[buffer(1)]],
                                      device const bfloat *gBias [[buffer(2)]], device const uint2 *uCodes [[buffer(3)]],
                                      device const bfloat *uScale [[buffer(4)]], device const bfloat *uBias [[buffer(5)]],
                                      device const uint2 *sgCodes [[buffer(6)]], device const bfloat *sgScale [[buffer(7)]],
                                      device const bfloat *sgBias [[buffer(8)]], device const bfloat4 *x [[buffer(9)]],
                                      device bfloat *outGate [[buffer(13)]], device float *outSG [[buffer(14)]],
                                      device const bfloat4 *routerW [[buffer(15)]], device float *routerLogits [[buffer(16)]],
                                      uint tgId [[threadgroup_position_in_grid]],
                                      uint tidInTG [[thread_index_in_threadgroup]]) {
        uint localRow = tidInTG >> 7;
        uint sub = tidInTG & 127;
        uint sgInRow = sub >> 5;
        uint lane = sub & 31;
        threadgroup float partsG[2][N][4];
        threadgroup float partsU[2][N][4];
        if (tgId < 128u) {
            uint row = tgId * 2u + localRow;
            float4 acc[N] = {};
            #pragma unroll
            for (uint iter = 0; iter < 4; iter++) {
                uint j = sub + iter * 128u;
                float4 wv = float4(routerW[row * 512u + j]);
                #pragma unroll
                for (uint r = 0; r < N; r++) acc[r] = fma(float4(x[r * 512u + j]), wv, acc[r]);
            }
            #pragma unroll
            for (uint r = 0; r < N; r++) {
                float v = simd_sum((acc[r].x + acc[r].y) + (acc[r].z + acc[r].w));
                if (lane == 0) partsG[localRow][r][sgInRow] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sub == 0) {
                #pragma unroll
                for (uint r = 0; r < N; r++) {
                    routerLogits[r * 256u + row] = (partsG[localRow][r][0] + partsG[localRow][r][1])
                                                 + (partsG[localRow][r][2] + partsG[localRow][r][3]);
                }
            }
        } else {
            uint row = (tgId - 128u) * 2u + localRow;
            if (row < 512u) {
                uint2 gw = gCodes[row * 128u + sub];
                uint2 uw = uCodes[row * 128u + sub];
                uint grp = row * 32u + (sub >> 2);
                float gs = float(gScale[grp]), gz = float(gBias[grp]);
                float us = float(uScale[grp]), uz = float(uBias[grp]);
                float4 g0 = float4((uint4(gw.x)>>uint4(0,4,8,12))&15u), g1 = float4((uint4(gw.x)>>uint4(16,20,24,28))&15u);
                float4 g2 = float4((uint4(gw.y)>>uint4(0,4,8,12))&15u), g3 = float4((uint4(gw.y)>>uint4(16,20,24,28))&15u);
                float4 u0 = float4((uint4(uw.x)>>uint4(0,4,8,12))&15u), u1 = float4((uint4(uw.x)>>uint4(16,20,24,28))&15u);
                float4 u2 = float4((uint4(uw.y)>>uint4(0,4,8,12))&15u), u3 = float4((uint4(uw.y)>>uint4(16,20,24,28))&15u);
                #pragma unroll
                for (uint r = 0; r < N; r++) {
                    uint base = r * 512u + sub * 4u;
                    float4 x0 = float4(x[base]), x1 = float4(x[base+1]);
                    float4 x2 = float4(x[base+2]), x3 = float4(x[base+3]);
                    float4 xs = (x0 + x1) + (x2 + x3);
                    float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                    float4 pg = fma(x0, g0, fma(x1, g1, fma(x2, g2, x3 * g3)));
                    float4 pu = fma(x0, u0, fma(x1, u1, fma(x2, u2, x3 * u3)));
                    float gv = simd_sum(fma((pg.x + pg.y) + (pg.z + pg.w), gs, xsum * gz));
                    float uv = simd_sum(fma((pu.x + pu.y) + (pu.z + pu.w), us, xsum * uz));
                    if (lane == 0) {
                        partsG[localRow][r][sgInRow] = gv;
                        partsU[localRow][r][sgInRow] = uv;
                    }
                }
            } else if (row == 512u) {
                uint2 sw = sgCodes[sub];
                uint grp = sub >> 2;
                float ss = float(sgScale[grp]), sz = float(sgBias[grp]);
                float4 s0 = float4((uint4(sw.x)>>uint4(0,4,8,12))&15u), s1 = float4((uint4(sw.x)>>uint4(16,20,24,28))&15u);
                float4 s2 = float4((uint4(sw.y)>>uint4(0,4,8,12))&15u), s3 = float4((uint4(sw.y)>>uint4(16,20,24,28))&15u);
                #pragma unroll
                for (uint r = 0; r < N; r++) {
                    uint base = r * 512u + sub * 4u;
                    float4 x0 = float4(x[base]), x1 = float4(x[base+1]);
                    float4 x2 = float4(x[base+2]), x3 = float4(x[base+3]);
                    float4 xs = (x0 + x1) + (x2 + x3);
                    float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                    float4 ps = fma(x0, s0, fma(x1, s1, fma(x2, s2, x3 * s3)));
                    float sv = simd_sum(fma((ps.x + ps.y) + (ps.z + ps.w), ss, xsum * sz));
                    if (lane == 0) partsG[localRow][r][sgInRow] = sv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sub == 0 && row < 513u) {
                #pragma unroll
                for (uint r = 0; r < N; r++) {
                    float gv = (partsG[localRow][r][0] + partsG[localRow][r][1]) + (partsG[localRow][r][2] + partsG[localRow][r][3]);
                    if (row < 512u) {
                        float uv = (partsU[localRow][r][0] + partsU[localRow][r][1]) + (partsU[localRow][r][2] + partsU[localRow][r][3]);
                        outGate[r * 512u + row] = bfloat(roundBF(roundBF(silu(roundBF(gv))) * roundBF(uv)));
                    } else {
                        outSG[r] = roundBF(gv);
                    }
                }
            }
        }
    }
    // Fused selectAndGroup (tgId == 0) + denseDown16 (tgId > 0) in a single serial dispatch (129 TGs).
    template<uint N>
    kernel void selectAndSharedDown(device const float *logits [[buffer(0)]], device uint *ids [[buffer(1)]],
                                    device float *prob [[buffer(2)]], device RouteGroup *groups [[buffer(3)]],
                                    device DispatchArgs *args [[buffer(4)]],
                                    device const uint4 *codes [[buffer(5)]], device const bfloat *scale [[buffer(6)]],
                                    device const bfloat *bias [[buffer(7)]], device const bfloat4 *x [[buffer(8)]],
                                    device float *y [[buffer(9)]], constant uint2 &step [[buffer(12)]],
                                    uint tgId [[threadgroup_position_in_grid]],
                                    uint tidInTG [[thread_index_in_threadgroup]]) {
        if (tgId == 0u) {
            uint sg = tidInTG >> 5, lane = tidInTG & 31;
            threadgroup uint tIds[256];
            for (uint r = sg; r < step.y; r += 8u) {
                device const float *rowLogits = logits + r * 256u;
                device uint *rowIds = ids + r * 8u;
                device float *rowProb = prob + r * 8u;
                float candidates[8];
                for (uint i = 0; i < 8; i++) candidates[i] = rowLogits[i * 32 + lane];
                float selected[8], denom = 0.f;
                for (uint k = 0; k < 8; k++) {
                    uint j = 0;
                    for (uint i = 1; i < 8; i++) if (candidates[i] > candidates[j]) j = i;
                    float best = simd_max(candidates[j]);
                    uint winner = simd_min(candidates[j] == best ? j * 32 + lane : 256u);
                    if (lane == 0) {
                        rowIds[k] = winner;
                        tIds[r * 8u + k] = winner;
                    }
                    if (winner == j * 32 + lane) candidates[j] = -INFINITY;
                    selected[k] = best;
                    denom += exp(best - selected[0]);
                }
                if (lane < 8) rowProb[lane] = exp(selected[lane] - selected[0]) / denom;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint total = 8u * step.y;
            uchar mySlots[32];
            uint c = 0;
            for (uint i = 0; i < total; i++) {
                if (tIds[i] == tidInTG) mySlots[c++] = uchar(i);
            }
            uint has = c > 0 ? 1u : 0u;
            uint localRank = simd_prefix_exclusive_sum(has);
            uint sgCount = simd_sum(has);
            threadgroup uint sgTotals[8];
            if (lane == 0) sgTotals[sg] = sgCount;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint sgBase = 0;
            for (uint s = 0; s < sg; s++) sgBase += sgTotals[s];
            if (c > 0) {
                RouteGroup rg;
                rg.expert = tidInTG;
                rg.count = c;
                for (uint k = 0; k < c; k++) rg.slots[k] = mySlots[k];
                groups[sgBase + localRank] = rg;
            }
            if (tidInTG == 0) {
                uint n = 0;
                for (uint s = 0; s < 8; s++) n += sgTotals[s];
                args[0] = DispatchArgs{64, n, 1, 0};
                args[1] = DispatchArgs{128, n, 1, 0};
            }
        } else {
            uint tid = (tgId - 1u) * 256u + tidInTG;
            uint row = tid >> 4, sub = tid & 15;
            uint4 w = codes[row * 16u + sub];
            float s = float(scale[row * 8u + (sub >> 1)]);
            float z = float(bias[row * 8u + (sub >> 1)]);
            #pragma unroll
            for (uint r = 0; r < N; r++) {
                uint base = r * 128u + sub * 8u;
                float4 x0 = float4(x[base+0]), x1 = float4(x[base+1]), x2 = float4(x[base+2]), x3 = float4(x[base+3]);
                float4 x4 = float4(x[base+4]), x5 = float4(x[base+5]), x6 = float4(x[base+6]), x7 = float4(x[base+7]);
                float4 p0 = fma(x0, float4((uint4(w.x)>>uint4(0,4,8,12))&15u),
                            fma(x1, float4((uint4(w.x)>>uint4(16,20,24,28))&15u),
                            fma(x2, float4((uint4(w.y)>>uint4(0,4,8,12))&15u),
                                x3 * float4((uint4(w.y)>>uint4(16,20,24,28))&15u))));
                float4 p1 = fma(x4, float4((uint4(w.z)>>uint4(0,4,8,12))&15u),
                            fma(x5, float4((uint4(w.z)>>uint4(16,20,24,28))&15u),
                            fma(x6, float4((uint4(w.w)>>uint4(0,4,8,12))&15u),
                                x7 * float4((uint4(w.w)>>uint4(16,20,24,28))&15u))));
                float4 pt = p0 + p1;
                float4 st = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
                float v = fma((pt.x + pt.y) + (pt.z + pt.w), s, ((st.x + st.y) + (st.z + st.w)) * z);
                v += simd_shuffle_xor(v, 1);
                v += simd_shuffle_xor(v, 2);
                v += simd_shuffle_xor(v, 4);
                v += simd_shuffle_xor(v, 8);
                if (sub == 0) y[r * 2048u + row] = roundBF(v);
            }
        }
    }
    // Merged Q4 input projection for linear_attn (M=2 rows/SG sharing x loads, scalar float acc, 12352 rows, cols=2048).
    template<uint N>
    kernel void multiRowLinIn(device const uint *packed [[buffer(0)]],
                              device const bfloat *scales [[buffer(1)]], device const bfloat *biases [[buffer(2)]],
                              device const bfloat4 *x [[buffer(3)]], device float *qkv [[buffer(4)]],
                              device float *z [[buffer(5)]], device float *a [[buffer(6)]],
                              device float *b [[buffer(7)]], uint tid [[thread_position_in_grid]]) {
        uint baseRow = (tid >> 5) * 2u, lane = tid & 31;
        float acc0[N] = {}, acc1[N] = {};
        for (uint j = lane; j < 256u; j += 32u) {
            uint gOff = j >> 3;
            uint w0 = packed[baseRow * 256u + j];
            uint w1 = packed[(baseRow + 1u) * 256u + j];
            float s0 = float(scales[baseRow * 32u + gOff]), b0 = float(biases[baseRow * 32u + gOff]);
            float s1 = float(scales[(baseRow + 1u) * 32u + gOff]), b1 = float(biases[(baseRow + 1u) * 32u + gOff]);
            float4 lo0 = fma(float4((uint4(w0) >> uint4(0, 4, 8, 12)) & 15u), s0, b0);
            float4 hi0 = fma(float4((uint4(w0) >> uint4(16, 20, 24, 28)) & 15u), s0, b0);
            float4 lo1 = fma(float4((uint4(w1) >> uint4(0, 4, 8, 12)) & 15u), s1, b1);
            float4 hi1 = fma(float4((uint4(w1) >> uint4(16, 20, 24, 28)) & 15u), s1, b1);
            #pragma unroll
            for (uint r = 0; r < N; r++) {
                uint col = r * 512u + 2u * j;
                float4 x0 = float4(x[col]), x1 = float4(x[col + 1]);
                acc0[r] += dot(x0, lo0) + dot(x1, hi0);
                acc1[r] += dot(x0, lo1) + dot(x1, hi1);
            }
        }
        #pragma unroll
        for (uint r = 0; r < N; r++) {
            float v0 = simd_sum(acc0[r]), v1 = simd_sum(acc1[r]);
            if (lane == 0) {
                float rv0 = roundBF(v0), rv1 = roundBF(v1);
                if (baseRow < 8192u) {
                    qkv[r * 8192u + baseRow] = rv0;
                    qkv[r * 8192u + baseRow + 1u] = rv1;
                } else if (baseRow < 12288u) {
                    z[r * 4096u + (baseRow - 8192u)] = rv0;
                    z[r * 4096u + (baseRow - 8191u)] = rv1;
                } else if (baseRow < 12320u) {
                    a[r * 32u + (baseRow - 12288u)] = rv0;
                    a[r * 32u + (baseRow - 12287u)] = rv1;
                } else {
                    b[r * 32u + (baseRow - 12320u)] = rv0;
                    b[r * 32u + (baseRow - 12319u)] = rv1;
                }
            }
        }
    }
    // Merged Q4 input projection for self_attn (M=2 rows/SG sharing x loads, scalar float acc, 9216 rows, cols=2048).
    template<uint N>
    kernel void multiRowAttnIn(device const uint *packed [[buffer(0)]],
                               device const bfloat *scales [[buffer(1)]], device const bfloat *biases [[buffer(2)]],
                               device const bfloat4 *x [[buffer(3)]], device float *q [[buffer(4)]],
                               device float *k [[buffer(5)]], device float *vOut [[buffer(6)]],
                               uint tid [[thread_position_in_grid]]) {
        uint baseRow = (tid >> 5) * 2u, lane = tid & 31;
        float acc0[N] = {}, acc1[N] = {};
        for (uint j = lane; j < 256u; j += 32u) {
            uint gOff = j >> 3;
            uint w0 = packed[baseRow * 256u + j];
            uint w1 = packed[(baseRow + 1u) * 256u + j];
            float s0 = float(scales[baseRow * 32u + gOff]), b0 = float(biases[baseRow * 32u + gOff]);
            float s1 = float(scales[(baseRow + 1u) * 32u + gOff]), b1 = float(biases[(baseRow + 1u) * 32u + gOff]);
            float4 lo0 = fma(float4((uint4(w0) >> uint4(0, 4, 8, 12)) & 15u), s0, b0);
            float4 hi0 = fma(float4((uint4(w0) >> uint4(16, 20, 24, 28)) & 15u), s0, b0);
            float4 lo1 = fma(float4((uint4(w1) >> uint4(0, 4, 8, 12)) & 15u), s1, b1);
            float4 hi1 = fma(float4((uint4(w1) >> uint4(16, 20, 24, 28)) & 15u), s1, b1);
            #pragma unroll
            for (uint r = 0; r < N; r++) {
                uint col = r * 512u + 2u * j;
                float4 x0 = float4(x[col]), x1 = float4(x[col + 1]);
                acc0[r] += dot(x0, lo0) + dot(x1, hi0);
                acc1[r] += dot(x0, lo1) + dot(x1, hi1);
            }
        }
        #pragma unroll
        for (uint r = 0; r < N; r++) {
            float v0 = simd_sum(acc0[r]), v1 = simd_sum(acc1[r]);
            if (lane == 0) {
                float rv0 = roundBF(v0), rv1 = roundBF(v1);
                if (baseRow < 8192u) {
                    q[r * 8192u + baseRow] = rv0;
                    q[r * 8192u + baseRow + 1u] = rv1;
                } else if (baseRow < 8704u) {
                    k[r * 512u + (baseRow - 8192u)] = rv0;
                    k[r * 512u + (baseRow - 8191u)] = rv1;
                } else {
                    vOut[r * 512u + (baseRow - 8704u)] = rv0;
                    vOut[r * 512u + (baseRow - 8703u)] = rv1;
                }
            }
        }
    }
    // Q4 output projection [2048, 4096] (M=2 rows/SG sharing x loads, scalar float acc) reading native bfloat4 x.
    template<uint N>
    kernel void multiRowOutBF(device const uint *packed [[buffer(0)]],
                              device const bfloat *scales [[buffer(1)]], device const bfloat *biases [[buffer(2)]],
                              device const bfloat4 *x [[buffer(3)]], device float *out [[buffer(4)]],
                              uint tid [[thread_position_in_grid]]) {
        uint baseRow = (tid >> 5) * 2u, lane = tid & 31;
        float acc0[N] = {}, acc1[N] = {};
        for (uint j = lane; j < 512u; j += 32u) {
            uint gOff = j >> 3;
            uint w0 = packed[baseRow * 512u + j];
            uint w1 = packed[(baseRow + 1u) * 512u + j];
            float s0 = float(scales[baseRow * 64u + gOff]), b0 = float(biases[baseRow * 64u + gOff]);
            float s1 = float(scales[(baseRow + 1u) * 64u + gOff]), b1 = float(biases[(baseRow + 1u) * 64u + gOff]);
            float4 lo0 = fma(float4((uint4(w0) >> uint4(0, 4, 8, 12)) & 15u), s0, b0);
            float4 hi0 = fma(float4((uint4(w0) >> uint4(16, 20, 24, 28)) & 15u), s0, b0);
            float4 lo1 = fma(float4((uint4(w1) >> uint4(0, 4, 8, 12)) & 15u), s1, b1);
            float4 hi1 = fma(float4((uint4(w1) >> uint4(16, 20, 24, 28)) & 15u), s1, b1);
            #pragma unroll
            for (uint r = 0; r < N; r++) {
                uint col = r * 1024u + 2u * j;
                float4 x0 = float4(x[col]), x1 = float4(x[col + 1]);
                acc0[r] += dot(x0, lo0) + dot(x1, hi0);
                acc1[r] += dot(x0, lo1) + dot(x1, hi1);
            }
        }
        #pragma unroll
        for (uint r = 0; r < N; r++) {
            float v0 = simd_sum(acc0[r]), v1 = simd_sum(acc1[r]);
            if (lane == 0) {
                out[r * 2048u + baseRow] = roundBF(v0);
                out[r * 2048u + baseRow + 1u] = roundBF(v1);
            }
        }
    }
    // Batched prefill (rows 9..32) variants reusing weights across all rows with identical FP reduction trees.
    kernel void hcDownCompressP(device const uint4 *packed [[buffer(0)]],
                                device const bfloat *scales [[buffer(1)]], device const bfloat *biases [[buffer(2)]],
                                device const bfloat4 *x [[buffer(3)]], device bfloat *out [[buffer(4)]],
                                constant uint4 &dims [[buffer(11)]], constant uint2 &step [[buffer(12)]],
                                uint tid [[thread_position_in_grid]]) {
        uint row = tid >> 8, lane = tid & 255;
        threadgroup float parts[8][8];
        if (dims.z == 4u) {
            uint4 w = packed[row * 256u + lane];
            uint g = row * 128u + (lane >> 1);
            float s = float(scales[g]), b = float(biases[g]);
            float4 w0 = float4((uint4(w.x) >> uint4(0, 4, 8, 12)) & 15u);
            float4 w1 = float4((uint4(w.x) >> uint4(16, 20, 24, 28)) & 15u);
            float4 w2 = float4((uint4(w.y) >> uint4(0, 4, 8, 12)) & 15u);
            float4 w3 = float4((uint4(w.y) >> uint4(16, 20, 24, 28)) & 15u);
            float4 w4 = float4((uint4(w.z) >> uint4(0, 4, 8, 12)) & 15u);
            float4 w5 = float4((uint4(w.z) >> uint4(16, 20, 24, 28)) & 15u);
            float4 w6 = float4((uint4(w.w) >> uint4(0, 4, 8, 12)) & 15u);
            float4 w7 = float4((uint4(w.w) >> uint4(16, 20, 24, 28)) & 15u);
            for (uint rBase = 0; rBase < step.y; rBase += 8u) {
                uint chunk = min(8u, step.y - rBase);
                float acc[8] = {};
                for (uint r = 0; r < chunk; r++) {
                    uint col = (rBase + r) * 2048u + lane * 8u;
                    float4 x0 = float4(x[col]), x1 = float4(x[col + 1]);
                    float4 x2 = float4(x[col + 2]), x3 = float4(x[col + 3]);
                    float4 xs = (x0 + x1) + (x2 + x3);
                    float4 p = fma(x0, w0, fma(x1, w1, fma(x2, w2, x3 * w3)));
                    acc[r] = fma((p.x + p.y) + (p.z + p.w), s, fma((xs.x + xs.y) + (xs.z + xs.w), b, acc[r]));
                }
                for (uint r = 0; r < chunk; r++) {
                    uint col = (rBase + r) * 2048u + lane * 8u + 4u;
                    float4 x0 = float4(x[col]), x1 = float4(x[col + 1]);
                    float4 x2 = float4(x[col + 2]), x3 = float4(x[col + 3]);
                    float4 xs = (x0 + x1) + (x2 + x3);
                    float4 p = fma(x0, w4, fma(x1, w5, fma(x2, w6, x3 * w7)));
                    acc[r] = fma((p.x + p.y) + (p.z + p.w), s, fma((xs.x + xs.y) + (xs.z + xs.w), b, acc[r]));
                }
                for (uint r = 0; r < chunk; r++) {
                    float v = simd_sum(acc[r]);
                    if ((lane & 31) == 0) parts[r][lane >> 5] = v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < 32) {
                    for (uint r = 0; r < chunk; r++) {
                        float sum = simd_sum(lane < 8 ? parts[r][lane] : 0.f);
                        if (lane == 0) {
                            float val = roundBF(sum);
                            if (row < 256) val = roundBF(silu(val * 0.25f));
                            out[(rBase + r) * 260u + row] = bfloat(val);
                        }
                    }
                }
                if (rBase + 8u < step.y) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (uint rBase = 0; rBase < step.y; rBase += 8u) {
                uint chunk = min(8u, step.y - rBase);
                float acc[8] = {};
                #pragma unroll
                for (uint j = lane; j < 512u; j += 256u) {
                    uint4 w = packed[row * 512u + j];
                    uint g = row * 128u + (j >> 2);
                    float s = float(scales[g]), b = float(biases[g]);
                    float4 w0 = float4(as_type<uchar4>(w.x));
                    float4 w1 = float4(as_type<uchar4>(w.y));
                    float4 w2 = float4(as_type<uchar4>(w.z));
                    float4 w3 = float4(as_type<uchar4>(w.w));
                    for (uint r = 0; r < chunk; r++) {
                        uint col = (rBase + r) * 2048u + j * 4u;
                        float4 x0 = float4(x[col]), x1 = float4(x[col + 1]);
                        float4 x2 = float4(x[col + 2]), x3 = float4(x[col + 3]);
                        float4 xs = (x0 + x1) + (x2 + x3);
                        float4 p = fma(x0, w0, fma(x1, w1, fma(x2, w2, x3 * w3)));
                        acc[r] = fma((p.x + p.y) + (p.z + p.w), s, fma((xs.x + xs.y) + (xs.z + xs.w), b, acc[r]));
                    }
                }
                for (uint r = 0; r < chunk; r++) {
                    float v = simd_sum(acc[r]);
                    if ((lane & 31) == 0) parts[r][lane >> 5] = v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < 32) {
                    for (uint r = 0; r < chunk; r++) {
                        float sum = simd_sum(lane < 8 ? parts[r][lane] : 0.f);
                        if (lane == 0) {
                            float val = roundBF(sum);
                            if (row < 256) val = roundBF(silu(val * 0.25f));
                            out[(rBase + r) * 260u + row] = bfloat(val);
                        }
                    }
                }
                if (rBase + 8u < step.y) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    kernel void hcUpMixP(device const uint2 *packed [[buffer(0)]],
                         device const bfloat *scales [[buffer(1)]], device const bfloat *biases [[buffer(2)]],
                         device const bfloat4 *low [[buffer(3)]], device const bfloat *hcNormal [[buffer(4)]],
                         device bfloat *mixed [[buffer(5)]], constant uint4 &dims [[buffer(11)]],
                         constant uint2 &step [[buffer(12)]], uint tid [[thread_position_in_grid]]) {
        uint i = tid >> 4;
        uint sub = tid & 15u;
        uint r0 = i * 4u, r1 = r0 + 1u, r2 = r0 + 2u, r3 = r0 + 3u;
        uint gOff = sub >> 2;
        float sc0 = float(scales[r0 * 4u + gOff]), bi0 = float(biases[r0 * 4u + gOff]);
        float sc1 = float(scales[r1 * 4u + gOff]), bi1 = float(biases[r1 * 4u + gOff]);
        float sc2 = float(scales[r2 * 4u + gOff]), bi2 = float(biases[r2 * 4u + gOff]);
        float sc3 = float(scales[r3 * 4u + gOff]), bi3 = float(biases[r3 * 4u + gOff]);
        float4 a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3;
        if (dims.z == 4u) {
            uint2 w0 = packed[r0 * 16u + sub], w1 = packed[r1 * 16u + sub];
            uint2 w2 = packed[r2 * 16u + sub], w3 = packed[r3 * 16u + sub];
            a0 = float4((uint4(w0.x) >> uint4(0, 4, 8, 12)) & 15u); a1 = float4((uint4(w0.x) >> uint4(16, 20, 24, 28)) & 15u);
            a2 = float4((uint4(w0.y) >> uint4(0, 4, 8, 12)) & 15u); a3 = float4((uint4(w0.y) >> uint4(16, 20, 24, 28)) & 15u);
            b0 = float4((uint4(w1.x) >> uint4(0, 4, 8, 12)) & 15u); b1 = float4((uint4(w1.x) >> uint4(16, 20, 24, 28)) & 15u);
            b2 = float4((uint4(w1.y) >> uint4(0, 4, 8, 12)) & 15u); b3 = float4((uint4(w1.y) >> uint4(16, 20, 24, 28)) & 15u);
            c0 = float4((uint4(w2.x) >> uint4(0, 4, 8, 12)) & 15u); c1 = float4((uint4(w2.x) >> uint4(16, 20, 24, 28)) & 15u);
            c2 = float4((uint4(w2.y) >> uint4(0, 4, 8, 12)) & 15u); c3 = float4((uint4(w2.y) >> uint4(16, 20, 24, 28)) & 15u);
            d0 = float4((uint4(w3.x) >> uint4(0, 4, 8, 12)) & 15u); d1 = float4((uint4(w3.x) >> uint4(16, 20, 24, 28)) & 15u);
            d2 = float4((uint4(w3.y) >> uint4(0, 4, 8, 12)) & 15u); d3 = float4((uint4(w3.y) >> uint4(16, 20, 24, 28)) & 15u);
        } else {
            device const uint4 *packed4 = reinterpret_cast<device const uint4 *>(packed);
            uint4 w0 = packed4[r0 * 16u + sub], w1 = packed4[r1 * 16u + sub];
            uint4 w2 = packed4[r2 * 16u + sub], w3 = packed4[r3 * 16u + sub];
            a0 = float4(as_type<uchar4>(w0.x)); a1 = float4(as_type<uchar4>(w0.y));
            a2 = float4(as_type<uchar4>(w0.z)); a3 = float4(as_type<uchar4>(w0.w));
            b0 = float4(as_type<uchar4>(w1.x)); b1 = float4(as_type<uchar4>(w1.y));
            b2 = float4(as_type<uchar4>(w1.z)); b3 = float4(as_type<uchar4>(w1.w));
            c0 = float4(as_type<uchar4>(w2.x)); c1 = float4(as_type<uchar4>(w2.y));
            c2 = float4(as_type<uchar4>(w2.z)); c3 = float4(as_type<uchar4>(w2.w));
            d0 = float4(as_type<uchar4>(w3.x)); d1 = float4(as_type<uchar4>(w3.y));
            d2 = float4(as_type<uchar4>(w3.z)); d3 = float4(as_type<uchar4>(w3.w));
        }
        for (uint r = 0; r < step.y; r++) {
            uint base = r * 65u + sub * 4u;
            float4 x0 = float4(low[base]), x1 = float4(low[base + 1]);
            float4 x2 = float4(low[base + 2]), x3 = float4(low[base + 3]);
            float4 xs = (x0 + x1) + (x2 + x3);
            float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            float4 p0 = fma(x0, a0, fma(x1, a1, fma(x2, a2, x3 * a3)));
            float4 p1 = fma(x0, b0, fma(x1, b1, fma(x2, b2, x3 * b3)));
            float4 p2 = fma(x0, c0, fma(x1, c1, fma(x2, c2, x3 * c3)));
            float4 p3 = fma(x0, d0, fma(x1, d1, fma(x2, d2, x3 * d3)));
            float v0 = fma((p0.x + p0.y) + (p0.z + p0.w), sc0, xsum * bi0);
            float v1 = fma((p1.x + p1.y) + (p1.z + p1.w), sc1, xsum * bi1);
            float v2 = fma((p2.x + p2.y) + (p2.z + p2.w), sc2, xsum * bi2);
            float v3 = fma((p3.x + p3.y) + (p3.z + p3.w), sc3, xsum * bi3);
            v0 += simd_shuffle_xor(v0, 1); v0 += simd_shuffle_xor(v0, 2); v0 += simd_shuffle_xor(v0, 4); v0 += simd_shuffle_xor(v0, 8);
            v1 += simd_shuffle_xor(v1, 1); v1 += simd_shuffle_xor(v1, 2); v1 += simd_shuffle_xor(v1, 4); v1 += simd_shuffle_xor(v1, 8);
            v2 += simd_shuffle_xor(v2, 1); v2 += simd_shuffle_xor(v2, 2); v2 += simd_shuffle_xor(v2, 4); v2 += simd_shuffle_xor(v2, 8);
            v3 += simd_shuffle_xor(v3, 1); v3 += simd_shuffle_xor(v3, 2); v3 += simd_shuffle_xor(v3, 4); v3 += simd_shuffle_xor(v3, 8);
            if (sub == 0u) {
                uint hBase = r * 8192u + i;
                float m0 = roundBF(float(hcNormal[hBase]) * roundBF(logistic(roundBF(v0))));
                float m1 = roundBF(float(hcNormal[hBase + 2048u]) * roundBF(logistic(roundBF(v1))));
                float m2 = roundBF(float(hcNormal[hBase + 4096u]) * roundBF(logistic(roundBF(v2))));
                float m3 = roundBF(float(hcNormal[hBase + 6144u]) * roundBF(logistic(roundBF(v3))));
                float sum = ((m0 + m1) + m2) + m3;
                mixed[r * 2048u + i] = bfloat(roundBF(sum * 0.25f));
            }
        }
    }
    kernel void routerAndSharedGateUpP(device const uint2 *gCodes [[buffer(0)]], device const bfloat *gScale [[buffer(1)]],
                                       device const bfloat *gBias [[buffer(2)]], device const uint2 *uCodes [[buffer(3)]],
                                       device const bfloat *uScale [[buffer(4)]], device const bfloat *uBias [[buffer(5)]],
                                       device const uint2 *sgCodes [[buffer(6)]], device const bfloat *sgScale [[buffer(7)]],
                                       device const bfloat *sgBias [[buffer(8)]], device const bfloat4 *x [[buffer(9)]],
                                       device bfloat *outGate [[buffer(13)]], device float *outSG [[buffer(14)]],
                                       device const bfloat4 *routerW [[buffer(15)]], device float *routerLogits [[buffer(16)]],
                                       constant uint2 &step [[buffer(12)]],
                                       uint tgId [[threadgroup_position_in_grid]],
                                       uint tidInTG [[thread_index_in_threadgroup]]) {
        uint localRow = tidInTG >> 7;
        uint sub = tidInTG & 127;
        uint sgInRow = sub >> 5;
        uint lane = sub & 31;
        threadgroup float partsG[2][8][4];
        threadgroup float partsU[2][8][4];
        if (tgId < 128u) {
            uint row = tgId * 2u + localRow;
            for (uint rBase = 0; rBase < step.y; rBase += 8u) {
                uint chunk = min(8u, step.y - rBase);
                float4 acc[8] = {};
                #pragma unroll
                for (uint iter = 0; iter < 4; iter++) {
                    uint j = sub + iter * 128u;
                    float4 wv = float4(routerW[row * 512u + j]);
                    for (uint r = 0; r < chunk; r++) acc[r] = fma(float4(x[(rBase + r) * 512u + j]), wv, acc[r]);
                }
                for (uint r = 0; r < chunk; r++) {
                    float v = simd_sum((acc[r].x + acc[r].y) + (acc[r].z + acc[r].w));
                    if (lane == 0) partsG[localRow][r][sgInRow] = v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sub == 0) {
                    for (uint r = 0; r < chunk; r++) {
                        routerLogits[(rBase + r) * 256u + row] = (partsG[localRow][r][0] + partsG[localRow][r][1])
                                                               + (partsG[localRow][r][2] + partsG[localRow][r][3]);
                    }
                }
                if (rBase + 8u < step.y) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            uint row = (tgId - 128u) * 2u + localRow;
            if (row < 512u) {
                uint2 gw = gCodes[row * 128u + sub];
                uint2 uw = uCodes[row * 128u + sub];
                uint grp = row * 32u + (sub >> 2);
                float gs = float(gScale[grp]), gz = float(gBias[grp]);
                float us = float(uScale[grp]), uz = float(uBias[grp]);
                float4 g0 = float4((uint4(gw.x)>>uint4(0,4,8,12))&15u), g1 = float4((uint4(gw.x)>>uint4(16,20,24,28))&15u);
                float4 g2 = float4((uint4(gw.y)>>uint4(0,4,8,12))&15u), g3 = float4((uint4(gw.y)>>uint4(16,20,24,28))&15u);
                float4 u0 = float4((uint4(uw.x)>>uint4(0,4,8,12))&15u), u1 = float4((uint4(uw.x)>>uint4(16,20,24,28))&15u);
                float4 u2 = float4((uint4(uw.y)>>uint4(0,4,8,12))&15u), u3 = float4((uint4(uw.y)>>uint4(16,20,24,28))&15u);
                for (uint rBase = 0; rBase < step.y; rBase += 8u) {
                    uint chunk = min(8u, step.y - rBase);
                    for (uint r = 0; r < chunk; r++) {
                        uint base = (rBase + r) * 512u + sub * 4u;
                        float4 x0 = float4(x[base]), x1 = float4(x[base+1]);
                        float4 x2 = float4(x[base+2]), x3 = float4(x[base+3]);
                        float4 xs = (x0 + x1) + (x2 + x3);
                        float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                        float4 pg = fma(x0, g0, fma(x1, g1, fma(x2, g2, x3 * g3)));
                        float4 pu = fma(x0, u0, fma(x1, u1, fma(x2, u2, x3 * u3)));
                        float gv = simd_sum(fma((pg.x + pg.y) + (pg.z + pg.w), gs, xsum * gz));
                        float uv = simd_sum(fma((pu.x + pu.y) + (pu.z + pu.w), us, xsum * uz));
                        if (lane == 0) {
                            partsG[localRow][r][sgInRow] = gv;
                            partsU[localRow][r][sgInRow] = uv;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sub == 0) {
                        for (uint r = 0; r < chunk; r++) {
                            float gv = (partsG[localRow][r][0] + partsG[localRow][r][1]) + (partsG[localRow][r][2] + partsG[localRow][r][3]);
                            float uv = (partsU[localRow][r][0] + partsU[localRow][r][1]) + (partsU[localRow][r][2] + partsU[localRow][r][3]);
                            outGate[(rBase + r) * 512u + row] = bfloat(roundBF(roundBF(silu(roundBF(gv))) * roundBF(uv)));
                        }
                    }
                    if (rBase + 8u < step.y) threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                uint2 sw = (row == 512u) ? sgCodes[sub] : uint2(0);
                uint grp = sub >> 2;
                float ss = (row == 512u) ? float(sgScale[grp]) : 0.f;
                float sz = (row == 512u) ? float(sgBias[grp]) : 0.f;
                float4 s0 = float4((uint4(sw.x)>>uint4(0,4,8,12))&15u), s1 = float4((uint4(sw.x)>>uint4(16,20,24,28))&15u);
                float4 s2 = float4((uint4(sw.y)>>uint4(0,4,8,12))&15u), s3 = float4((uint4(sw.y)>>uint4(16,20,24,28))&15u);
                for (uint rBase = 0; rBase < step.y; rBase += 8u) {
                    uint chunk = min(8u, step.y - rBase);
                    if (row == 512u) {
                        for (uint r = 0; r < chunk; r++) {
                            uint base = (rBase + r) * 512u + sub * 4u;
                            float4 x0 = float4(x[base]), x1 = float4(x[base+1]);
                            float4 x2 = float4(x[base+2]), x3 = float4(x[base+3]);
                            float4 xs = (x0 + x1) + (x2 + x3);
                            float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                            float4 ps = fma(x0, s0, fma(x1, s1, fma(x2, s2, x3 * s3)));
                            float sv = simd_sum(fma((ps.x + ps.y) + (ps.z + ps.w), ss, xsum * sz));
                            if (lane == 0) partsG[localRow][r][sgInRow] = sv;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sub == 0 && row == 512u) {
                        for (uint r = 0; r < chunk; r++) {
                            float gv = (partsG[localRow][r][0] + partsG[localRow][r][1]) + (partsG[localRow][r][2] + partsG[localRow][r][3]);
                            outSG[rBase + r] = roundBF(gv);
                        }
                    }
                    if (rBase + 8u < step.y) threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }
    kernel void selectAndSharedDownP(device const float *logits [[buffer(0)]], device uint *ids [[buffer(1)]],
                                     device float *prob [[buffer(2)]], device RouteGroup *groups [[buffer(3)]],
                                     device DispatchArgs *args [[buffer(4)]],
                                     device const uint4 *codes [[buffer(5)]], device const bfloat *scale [[buffer(6)]],
                                     device const bfloat *bias [[buffer(7)]], device const bfloat4 *x [[buffer(8)]],
                                     device float *y [[buffer(9)]], constant uint2 &step [[buffer(12)]],
                                     uint tgId [[threadgroup_position_in_grid]],
                                     uint tidInTG [[thread_index_in_threadgroup]]) {
        if (tgId == 0u) {
            uint sg = tidInTG >> 5, lane = tidInTG & 31;
            threadgroup uint tIds[256];
            for (uint r = sg; r < step.y; r += 8u) {
                device const float *rowLogits = logits + r * 256u;
                device uint *rowIds = ids + r * 8u;
                device float *rowProb = prob + r * 8u;
                float candidates[8];
                for (uint i = 0; i < 8; i++) candidates[i] = rowLogits[i * 32 + lane];
                float selected[8], denom = 0.f;
                for (uint k = 0; k < 8; k++) {
                    uint j = 0;
                    for (uint i = 1; i < 8; i++) if (candidates[i] > candidates[j]) j = i;
                    float best = simd_max(candidates[j]);
                    uint winner = simd_min(candidates[j] == best ? j * 32 + lane : 256u);
                    if (lane == 0) {
                        rowIds[k] = winner;
                        tIds[r * 8u + k] = winner;
                    }
                    if (winner == j * 32 + lane) candidates[j] = -INFINITY;
                    selected[k] = best;
                    denom += exp(best - selected[0]);
                }
                if (lane < 8) rowProb[lane] = exp(selected[lane] - selected[0]) / denom;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint total = 8u * step.y;
            uchar mySlots[32];
            uint c = 0;
            for (uint i = 0; i < total; i++) {
                if (tIds[i] == tidInTG) mySlots[c++] = uchar(i);
            }
            uint has = c > 0 ? 1u : 0u;
            uint localRank = simd_prefix_exclusive_sum(has);
            uint sgCount = simd_sum(has);
            threadgroup uint sgTotals[8];
            if (lane == 0) sgTotals[sg] = sgCount;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint sgBase = 0;
            for (uint s = 0; s < sg; s++) sgBase += sgTotals[s];
            if (c > 0) {
                RouteGroup rg;
                rg.expert = tidInTG;
                rg.count = c;
                for (uint k = 0; k < c; k++) rg.slots[k] = mySlots[k];
                groups[sgBase + localRank] = rg;
            }
            if (tidInTG == 0) {
                uint n = 0;
                for (uint s = 0; s < 8; s++) n += sgTotals[s];
                args[0] = DispatchArgs{64, n, 1, 0};
                args[1] = DispatchArgs{128, n, 1, 0};
            }
        } else {
            uint tid = (tgId - 1u) * 256u + tidInTG;
            uint row = tid >> 4, sub = tid & 15;
            uint4 w = codes[row * 16u + sub];
            float s = float(scale[row * 8u + (sub >> 1)]);
            float z = float(bias[row * 8u + (sub >> 1)]);
            for (uint r = 0; r < step.y; r++) {
                uint base = r * 128u + sub * 8u;
                float4 x0 = float4(x[base+0]), x1 = float4(x[base+1]), x2 = float4(x[base+2]), x3 = float4(x[base+3]);
                float4 x4 = float4(x[base+4]), x5 = float4(x[base+5]), x6 = float4(x[base+6]), x7 = float4(x[base+7]);
                float4 p0 = fma(x0, float4((uint4(w.x)>>uint4(0,4,8,12))&15u),
                            fma(x1, float4((uint4(w.x)>>uint4(16,20,24,28))&15u),
                            fma(x2, float4((uint4(w.y)>>uint4(0,4,8,12))&15u),
                                x3 * float4((uint4(w.y)>>uint4(16,20,24,28))&15u))));
                float4 p1 = fma(x4, float4((uint4(w.z)>>uint4(0,4,8,12))&15u),
                            fma(x5, float4((uint4(w.z)>>uint4(16,20,24,28))&15u),
                            fma(x6, float4((uint4(w.w)>>uint4(0,4,8,12))&15u),
                                x7 * float4((uint4(w.w)>>uint4(16,20,24,28))&15u))));
                float4 pt = p0 + p1;
                float4 st = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
                float v = fma((pt.x + pt.y) + (pt.z + pt.w), s, ((st.x + st.y) + (st.z + st.w)) * z);
                v += simd_shuffle_xor(v, 1);
                v += simd_shuffle_xor(v, 2);
                v += simd_shuffle_xor(v, 4);
                v += simd_shuffle_xor(v, 8);
                if (sub == 0) y[r * 2048u + row] = roundBF(v);
            }
        }
    }
    kernel void multiRowOutBF_P16(device const uint *packed [[buffer(0)]],
                                  device const bfloat *scales [[buffer(1)]], device const bfloat *biases [[buffer(2)]],
                                  device const bfloat4 *x [[buffer(3)]], device float *out [[buffer(4)]],
                                  constant uint2 &step [[buffer(12)]], uint3 g [[thread_position_in_grid]]) {
        uint baseRow = (g.x >> 5) * 2u, lane = g.x & 31;
        uint rBase = g.y * 16u;
        if (rBase >= step.y) return;
        uint tileRows = min(16u, step.y - rBase);
        float acc0[16] = {}, acc1[16] = {};
        for (uint j = lane; j < 512u; j += 32u) {
            uint gOff = j >> 3;
            uint w0 = packed[baseRow * 512u + j];
            uint w1 = packed[(baseRow + 1u) * 512u + j];
            float s0 = float(scales[baseRow * 64u + gOff]), b0 = float(biases[baseRow * 64u + gOff]);
            float s1 = float(scales[(baseRow + 1u) * 64u + gOff]), b1 = float(biases[(baseRow + 1u) * 64u + gOff]);
            float4 lo0 = fma(float4((uint4(w0) >> uint4(0, 4, 8, 12)) & 15u), s0, b0);
            float4 hi0 = fma(float4((uint4(w0) >> uint4(16, 20, 24, 28)) & 15u), s0, b0);
            float4 lo1 = fma(float4((uint4(w1) >> uint4(0, 4, 8, 12)) & 15u), s1, b1);
            float4 hi1 = fma(float4((uint4(w1) >> uint4(16, 20, 24, 28)) & 15u), s1, b1);
            for (uint r = 0; r < tileRows; r++) {
                uint col = (rBase + r) * 1024u + 2u * j;
                float4 x0 = float4(x[col]), x1 = float4(x[col + 1]);
                acc0[r] += dot(x0, lo0) + dot(x1, hi0);
                acc1[r] += dot(x0, lo1) + dot(x1, hi1);
            }
        }
        for (uint r = 0; r < tileRows; r++) {
            float v0 = simd_sum(acc0[r]), v1 = simd_sum(acc1[r]);
            if (lane == 0) {
                out[(rBase + r) * 2048u + baseRow] = roundBF(v0);
                out[(rBase + r) * 2048u + baseRow + 1u] = roundBF(v1);
            }
        }
    }
    // A SIMD group streams one affine row and reuses its coefficients across
    // positions. Preserve the serial accumulation order for every dot product.
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    template<uint N, bool split>
    kernel void multiRow(device const uint *packed [[buffer(0)]],
                         device const ushort *scales [[buffer(1)]], device const ushort *biases [[buffer(2)]],
                         device const float4 *x [[buffer(3)]], device float *out [[buffer(4)]],
                         constant uint4 &dims [[buffer(11)]], uint tid [[thread_position_in_grid]]) {
        constexpr uint group = split ? 256 : 32;
        uint row=tid/group, lane=tid%group, cols=dims.x;
        threadgroup float parts[N][8];
        // HC projections keep the low-rank vector and four injection
        // coefficients in one record, including padding for the head.
        uint pitch=cols==256 ? 65u : cols/4;
        uint outPitch=dims.y==256 && cols==8192 ? 260u : dims.y;
        uint words=cols*(dims.z>>2)/8;
        float4 acc[N]={};
        for(uint j=lane;j<words;j+=group) {
            uint w=packed[row*words+j];
            uint g=row*(cols/64)+(j>>(dims.z==4?3:4));
            float scale=bf(scales[g]),bias=bf(biases[g]);
            if(dims.z==4) {
                float4 low=float4((uint4(w)>>uint4(0,4,8,12))&15u)*scale+bias;
                float4 high=float4((uint4(w)>>uint4(16,20,24,28))&15u)*scale+bias;
                #pragma unroll
                for(uint r=0;r<N;r++) {
                    uint col=r*pitch+2*j;
                    float4 a=x[col], b=x[col+1];
                    acc[r]=fma(b,high,fma(a,low,acc[r]));
                }
            } else {
                float4 value=float4(as_type<uchar4>(w))*scale+bias;
                #pragma unroll
                for(uint r=0;r<N;r++) acc[r]=fma(x[r*pitch+j],value,acc[r]);
            }
        }
        #pragma unroll
        for(uint r=0;r<N;r++) {
            float v=simd_sum((acc[r].x+acc[r].y)+(acc[r].z+acc[r].w));
            if (split) {
                if (lane%32==0) parts[r][lane/32]=v;
            } else if(lane==0)out[r*outPitch+row]=roundBF(v);
        }
        if (split) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(lane<32) {
                #pragma unroll
                for(uint r=0;r<N;r++) {
                    float sum=simd_sum(lane<8?parts[r][lane]:0.f);
                    if(lane==0)out[r*outPitch+row]=roundBF(sum);
                }
            }
        }
    }
    template<bool split>
    kernel void multiRowP(device const uint *packed [[buffer(0)]],
                          device const ushort *scales [[buffer(1)]], device const ushort *biases [[buffer(2)]],
                          device const float4 *x [[buffer(3)]], device float *out [[buffer(4)]],
                          constant uint4 &dims [[buffer(11)]], constant uint2 &step [[buffer(12)]],
                          uint tid [[thread_position_in_grid]]) {
        constexpr uint group = split ? 256 : 32;
        uint row = tid / group, lane = tid % group, cols = dims.x;
        threadgroup float parts[8][8];
        uint pitch = cols == 256 ? 65u : cols / 4;
        uint outPitch = dims.y == 256 && cols == 8192 ? 260u : dims.y;
        uint words = cols * (dims.z >> 2) / 8;
        for (uint rBase = 0; rBase < step.y; rBase += 8u) {
            uint chunk = min(8u, step.y - rBase);
            float4 acc[8] = {};
            for (uint j = lane; j < words; j += group) {
                uint w = packed[row * words + j];
                uint g = row * (cols / 64) + (j >> (dims.z == 4 ? 3 : 4));
                float scale = bf(scales[g]), bias = bf(biases[g]);
                if (dims.z == 4) {
                    float4 low = float4((uint4(w) >> uint4(0, 4, 8, 12)) & 15u) * scale + bias;
                    float4 high = float4((uint4(w) >> uint4(16, 20, 24, 28)) & 15u) * scale + bias;
                    for (uint r = 0; r < chunk; r++) {
                        uint col = (rBase + r) * pitch + 2 * j;
                        float4 a = x[col], b = x[col + 1];
                        acc[r] = fma(b, high, fma(a, low, acc[r]));
                    }
                } else {
                    float4 value = float4(as_type<uchar4>(w)) * scale + bias;
                    for (uint r = 0; r < chunk; r++) acc[r] = fma(x[(rBase + r) * pitch + j], value, acc[r]);
                }
            }
            for (uint r = 0; r < chunk; r++) {
                float v = simd_sum((acc[r].x + acc[r].y) + (acc[r].z + acc[r].w));
                if (split) {
                    if (lane % 32 == 0) parts[r][lane / 32] = v;
                } else if (lane == 0) {
                    out[(rBase + r) * outPitch + row] = roundBF(v);
                }
            }
            if (split) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < 32) {
                    for (uint r = 0; r < chunk; r++) {
                        float sum = simd_sum(lane < 8 ? parts[r][lane] : 0.f);
                        if (lane == 0) out[(rBase + r) * outPitch + row] = roundBF(sum);
                    }
                }
                if (rBase + 8u < step.y) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    template [[host_name("multiP")]] kernel void multiRowP<false>(
        device const uint *, device const ushort *, device const ushort *,
        device const float4 *, device float *, constant uint4 &, constant uint2 &, uint);
    template [[host_name("splitP")]] kernel void multiRowP<true>(
        device const uint *, device const ushort *, device const ushort *,
        device const float4 *, device float *, constant uint4 &, constant uint2 &, uint);
    """
    static let specializations = (1...8).flatMap { n in
        return ["split", "multi"].map { path in
            """
            template [[host_name("\(path)\(n)")]] kernel void multiRow<\(n), \(path == "split")>(
                device const uint *, device const ushort *, device const ushort *,
                device const float4 *, device float *, constant uint4 &, uint);
            """
        } + [
            """
            template [[host_name("hcDownCompress\(n)")]] kernel void hcDownCompress<\(n)>(
                device const uint4 *, device const bfloat *, device const bfloat *,
                device const bfloat4 *, device bfloat *, constant uint4 &, uint);
            template [[host_name("hcUpMix\(n)")]] kernel void hcUpMix<\(n)>(
                device const uint2 *, device const bfloat *, device const bfloat *,
                device const bfloat4 *, device const bfloat *, device bfloat *, constant uint4 &, uint);
            template [[host_name("routerMulti\(n)")]] kernel void routerMulti<\(n)>(
                device const bfloat4 *, device const bfloat4 *, device float *, uint, uint);
            template [[host_name("routerAndSharedGateUp\(n)")]] kernel void routerAndSharedGateUp<\(n)>(
                device const uint2 *, device const bfloat *, device const bfloat *,
                device const uint2 *, device const bfloat *, device const bfloat *,
                device const uint2 *, device const bfloat *, device const bfloat *,
                device const bfloat4 *, device bfloat *, device float *,
                device const bfloat4 *, device float *, uint, uint);
            template [[host_name("selectAndSharedDown\(n)")]] kernel void selectAndSharedDown<\(n)>(
                device const float *, device uint *, device float *, device RouteGroup *, device DispatchArgs *,
                device const uint4 *, device const bfloat *, device const bfloat *,
                device const bfloat4 *, device float *, constant uint2 &, uint, uint);
            template [[host_name("multiRowLinIn\(n)")]] kernel void multiRowLinIn<\(n)>(
                device const uint *, device const bfloat *, device const bfloat *,
                device const bfloat4 *, device float *, device float *, device float *, device float *, uint);
            template [[host_name("multiRowAttnIn\(n)")]] kernel void multiRowAttnIn<\(n)>(
                device const uint *, device const bfloat *, device const bfloat *,
                device const bfloat4 *, device float *, device float *, device float *, uint);
            template [[host_name("multiRowOutBF\(n)")]] kernel void multiRowOutBF<\(n)>(
                device const uint *, device const bfloat *, device const bfloat *,
                device const bfloat4 *, device float *, uint);
            template [[host_name("lmHeadArgmax\(n)")]] kernel void lmHeadArgmax<\(n), 2>(
                device const uint *, device const bfloat *, device const bfloat *,
                device const bfloat4 *, device float *, device uint *, constant uint4 &, uint, uint);
            """
        ]
    }.joined(separator: "\n")
}
#endif
