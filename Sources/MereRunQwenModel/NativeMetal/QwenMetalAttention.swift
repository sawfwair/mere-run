#if os(macOS) && arch(arm64)
extension QwenMetalSource {
    static let attention = """
    // Both depthwise filters need the previous three samples at the specified dilation.
    // Each lane advances its channel in causal order, including within a tile.
    kernel void filterHistory(device const float *input [[buffer(0)]], device const ushort *weights [[buffer(1)]],
                              device float *history [[buffer(2)]], device float *result [[buffer(3)]],
                              constant uint4 &dims [[buffer(11)]], constant uint2 &step [[buffer(12)]],
                              uint i [[thread_position_in_grid]]) {
        uint dilation = dims.x;
        // 32 slots retain the nine delayed inputs across a speculative block.
        for (uint r = 0; r < step.y; ++r) {
            uint pos = step.x + r;
            float v = input[8192*r+i];
            float sum = v*bf(weights[4*i+3]);
            for (uint k=1; k<=3; ++k) {
                if (pos>=k*dilation)
                    sum += history[((pos-k*dilation)%32)*8192+i]*bf(weights[4*i+3-k]);
            }
            history[(pos%32)*8192+i] = v;
            result[8192*r+i] = roundBF(silu(roundBF(sum)));
        }
    }
    kernel void deltaKeys(device float *qkv [[buffer(0)]], device const float *a [[buffer(1)]],
                          device const float *b [[buffer(2)]], device const ushort *logA [[buffer(3)]],
                          device const ushort *dt [[buffer(4)]], device float2 *rates [[buffer(5)]],
                          uint3 grid [[thread_position_in_grid]]) {
        uint id = grid.x;
        qkv += grid.y * 8192; a += grid.y * 32; b += grid.y * 32; rates += grid.y * 32;
        uint h=id/32, offset=128*h+4*(id%32);
        device float4 *v=reinterpret_cast<device float4 *>(qkv+offset);
        float4 x=*v;
        float inv=rsqrt(simd_sum(dot(x,x))/128.f + 1e-6f/128.f);
        float scale=h<16 ? 1.f/128.f : roundBF(rsqrt(128.f));
        for(uint i=0;i<4;i++) x[i]=roundBF(roundBF(x[i]*inv)*scale);
        *v=x;
        if (id<32) {
            float d=roundBF(a[id]+bf(dt[id]));
            float soft=roundBF(max(d,0.f)+log(1.f+exp(-abs(d))));
            rates[id]=float2(exp(-exp(bf(logA[id]))*soft),roundBF(logistic(b[id])));
        }
    }
    // One SIMD group per output component owns a complete row of the FP32 delta state.
    kernel void deltaStep(device const float4 *qkv [[buffer(0)]], device const float2 *rates [[buffer(1)]],
                          device float4 *state [[buffer(2)]], device float *result [[buffer(3)]],
                          constant uint2 &step [[buffer(12)]], uint id [[thread_position_in_grid]]) {
        uint row=id/32, lane=id%32, head=row/128;
        uint offset=(head/2)*32+lane;
        // A rejected suffix only moves the read cursor. No rejected row can
        // overwrite state from before the block or any shorter accepted prefix.
        float4 current=step.x==0 ? float4(0) : state[((step.x-1)%9)*131072+id];
        for (uint r = 0; r < step.y; ++r) {
            float4 k=qkv[512+offset], q=qkv[offset];
            float4 prior=current*rates[head].x;
            float predicted=simd_sum(dot(k,prior));
            float residual=(qkv[1024+row/4][row%4]-predicted)*rates[head].y;
            current=prior+k*residual;
            if (step.y <= 8u || r + 1u == step.y) state[((step.x + r) % 9) * 131072 + id] = current;
            float value=simd_sum(dot(q,current));
            if (lane==0) result[4096*r+row]=roundBF(value);
            rates+=32;
            qkv+=2048;
        }
    }
    kernel void deltaGate(device float4 *value [[buffer(0)]], device const float4 *z [[buffer(1)]],
                          device const ushort *weight [[buffer(2)]], uint3 grid [[thread_position_in_grid]]) {
        uint id = grid.x;
        value += grid.y * 1024; z += grid.y * 1024;
        float4 v=value[id], gate=z[id];
        float factor=rsqrt(simd_sum(dot(v,v))/128.f+1e-6f);
        for(uint j=0;j<4;j++)
            v[j]=roundBF(roundBF(v[j]*factor*bf(weight[(id%32)*4+j]))*logistic(gate[j]));
        value[id]=v;
    }
    kernel void deltaGateBF(device const float4 *value [[buffer(0)]], device const float4 *z [[buffer(1)]],
                            device const bfloat *weight [[buffer(2)]], device bfloat4 *out [[buffer(3)]],
                            uint3 grid [[thread_position_in_grid]]) {
        uint id = grid.x;
        value += grid.y * 1024; z += grid.y * 1024; out += grid.y * 1024;
        float4 v = value[id], gate = z[id];
        float factor = rsqrt(simd_sum(dot(v, v)) / 128.f + 1e-6f);
        for (uint j = 0; j < 4; j++)
            v[j] = roundBF(roundBF(v[j] * factor * float(weight[(id % 32) * 4 + j])) * logistic(gate[j]));
        out[id] = bfloat4(v);
    }
    kernel void rotary(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                       device const float *v [[buffer(2)]], device const ushort *qNorm [[buffer(3)]],
                       device const ushort *kNorm [[buffer(4)]], device float *rotated [[buffer(5)]],
                       device ushort *cache [[buffer(6)]], constant uint2 &step [[buffer(12)]],
                       uint3 grid [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
        uint head = grid.x;
        q += grid.y * 8192; k += grid.y * 512; v += grid.y * 512; rotated += grid.y * 4096;
        uint position = step.x + grid.y;
        threadgroup float sums[8], src[256];
        bool query=head<16;
        uint j=(query?head:head-16)*256+i;
        float x=query?q[head*512+i]:k[j];
        float inv=rsqrt(reduce256(x*x,i,sums)/256.f+1e-6f);
        src[i]=roundBF(x*inv*bf(query?qNorm[i]:kNorm[i]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float y=src[i];
        if (i<64) {
            float theta=float(position)*pow(1.e7f,-float(i%32)/32.f);
            y=roundBF(y*cos(theta)+(i<32?-1.f:1.f)*src[i^32]*sin(theta));
        }
        if (query) rotated[j]=y;
        else {
            cache[position*1024+j]=ushort(as_type<uint>(y)>>16);
            cache[position*1024+512+j]=ushort(as_type<uint>(v[j])>>16);
        }
    }
    // Eight partitions per query head, with a stable softmax over all visible keys.
    kernel void attend(device const float *rotated [[buffer(0)]], device const ushort *cache [[buffer(1)]],
                       device const float *q [[buffer(2)]], device float *out [[buffer(3)]],
                       constant uint2 &step [[buffer(12)]], uint3 grid [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]]) {
        uint h = grid.x;
        rotated += grid.y * 4096; q += grid.y * 8192; out += grid.y * 4096;
        uint position = step.x + grid.y;
        threadgroup float weights[2048], sums[8];
        uint lane=t%32;
        float peak=-INFINITY;
        for(uint s=t/32;s<=position;s+=8) {
            float dotQK=0;
            for(uint j=lane;j<256;j+=32)
                dotQK+=rotated[h*256+j]*bf(cache[1024*s+(h/8)*256+j]);
            float score=simd_sum(dotQK)/16.f;
            if(lane==0) weights[s]=score;
            peak=max(peak,score);
        }
        if(lane==0) sums[t/32]=peak;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        peak=simd_max(lane<8?sums[lane]:-INFINITY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float denom=0;
        for(uint s=t;s<=position;s+=256) {
            weights[s]=exp(weights[s]-peak);
            denom+=weights[s];
        }
        float total=reduce256(denom,t,sums);
        float value=0;
        for(uint s=0;s<=position;s++) value+=weights[s]*bf(cache[1024*s+512+(h/8)*256+t]);
        out[h*256+t]=roundBF(roundBF(value/total)*roundBF(logistic(q[h*512+256+t])));
    }
    // Vectorized causal grouped attention writing exact bfloat output for attend -> o_proj.
    kernel void attendBF(device const float4 *rotated [[buffer(0)]], device const bfloat *cache [[buffer(1)]],
                         device const float *q [[buffer(2)]], device bfloat *out [[buffer(3)]],
                         constant uint2 &step [[buffer(12)]], uint3 grid [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]]) {
        uint h = grid.x;
        rotated += grid.y * 1024u; q += grid.y * 8192u; out += grid.y * 4096u;
        uint position = step.x + grid.y;
        threadgroup float weights[2048], sums[8];
        uint lane = t & 31u;
        uint kv = h >> 3;
        float4 q0 = rotated[h * 64u + lane];
        float4 q1 = rotated[h * 64u + 32u + lane];
        device const bfloat4 *cache4 = reinterpret_cast<device const bfloat4 *>(cache);
        float peak = -INFINITY;
        for (uint s = t >> 5; s <= position; s += 8u) {
            uint kBase = 256u * s + kv * 64u;
            float dotQK = dot(q0, float4(cache4[kBase + lane])) + dot(q1, float4(cache4[kBase + 32u + lane]));
            float score = simd_sum(dotQK) * 0.0625f;
            if (lane == 0) weights[s] = score;
            peak = max(peak, score);
        }
        if (lane == 0) sums[t >> 5] = peak;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        peak = simd_max(lane < 8 ? sums[lane] : -INFINITY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float denom = 0;
        for (uint s = t; s <= position; s += 256u) {
            weights[s] = exp(weights[s] - peak);
            denom += weights[s];
        }
        float total = reduce256(denom, t, sums);
        float value = 0;
        uint vCol = 512u + kv * 256u + t;
        for (uint s = 0; s <= position; s++) value += weights[s] * float(cache[1024u * s + vCol]);
        out[h * 256u + t] = bfloat(roundBF(roundBF(value / total) * roundBF(logistic(q[h * 512u + 256u + t]))));
    }
    kernel void pleGate(device const float *key [[buffer(0)]], device const float *query [[buffer(1)]],
                        device const float *value [[buffer(2)]], device float *gated [[buffer(3)]],
                        uint3 grid [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
        uint h = grid.x;
        key += grid.y * 8192; query += grid.y * 8192; value += grid.y * 2048; gated += grid.y * 8192;
        threadgroup float sums[8];
        float partial=0;
        for (uint j=h*2048+t;j<(h+1)*2048;j+=256) partial+=roundBF(key[j]*query[j]);
        float score=roundBF(roundBF(reduce256(partial,t,sums))/roundBF(sqrt(2048.f)));
        float gate=roundBF(logistic(sign(score)*sqrt(max(abs(score),1e-6f))));
        for(uint j=t;j<2048;j+=256) gated[2048*h+j]=roundBF(value[j]*gate);
    }
    kernel void pleAdd(device float *hidden [[buffer(0)]], device const float *gated [[buffer(1)]],
                       device const float *filtered [[buffer(2)]], uint3 grid [[thread_position_in_grid]]) {
        uint i = grid.x;
        hidden += grid.y * 8192; gated += grid.y * 8192; filtered += grid.y * 8192;
        hidden[i]=roundBF(hidden[i]+roundBF(gated[i]+filtered[i]));
    }
    """
}
#endif
