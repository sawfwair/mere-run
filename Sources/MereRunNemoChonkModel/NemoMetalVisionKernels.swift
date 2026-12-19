#if os(macOS) && arch(arm64)
extension NemoMetalSource {
    static let vision = common + "\n" + """
    #define OUT device bfloat *

    // Gather the original prompt once. Only image slots are replaced later.
    kernel void visionPrompt(device const uint *ids, B table, device uint *positions, OUT embeddings, ARGS) {
        uint row=gid/3072, i=gid%3072;
        if(i==0) positions[row]=row;
        embeddings[gid]=table[ids[row]*3072+i];
    }

    inline float4 cubicWeights(float f) {
        float g=1-f;
        return float4(-0.75f*f*g*g, 1+f*f*(1.25f*f-2.25f),
                      1+g*g*(1.25f*g-2.25f), -0.75f*g*f*f);
    }

    // Composite onto white before bicubic interpolation. Write the 14x14
    // patches in the checkpoint's channel-major convolution order.
    kernel void visionPixels(device const uchar4 *rgba, OUT patches, ARGS) {
        uint2 p=uint2(gid%d.z,gid/d.z);
        float2 at=(float2(p)+0.5f)*(float2(d.xy)/float2(d.zw))-0.5f;
        int2 base=int2(floor(at));
        float4 wx=cubicWeights(at.x-base.x), wy=cubicWeights(at.y-base.y);
        float3 rgb=0;
        for(int y=0;y<4;y++) {
            float3 row=0;
            int v=clamp(base.y+y-1,0,int(d.y)-1);
            for(int x=0;x<4;x++) {
                int u=clamp(base.x+x-1,0,int(d.x)-1);
                float4 c=float4(rgba[v*d.x+u])/255.f;
                row+=(1+(c.xyz-1)*c.w)*wx[x];
            }
            rgb+=row*wy[y];
        }
        rgb=(rgb-float3(0.48145466f,0.4578275f,0.40821073f))/float3(0.26862954f,0.26130258f,0.27577711f);
        uint offset=((p.y/14)*(d.z/14)+p.x/14)*588+(p.y%14)*14+p.x%14;
        for(uint c=0;c<3;c++) patches[offset+c*196]=bfloat(rgb[c]);
    }

    kernel void visionPatch(B patches, B weights, OUT hidden, ARGS) {
        uint i=gid/32, row=i/2048;
        float sum=0;
        if(row<d.x) {
            for(uint j=lane;j<588;j+=32) sum+=float(patches[row*588+j])*float(weights[(i%2048)*588+j]);
        }
        float total=simd_sum(sum);
        if(lane==0) hidden[i]=bfloat(total);
    }

    // One SIMD group computes 32x32 outputs with BF16 operands and FP32
    // accumulators. Buffers include whole tiles even on non-square grids.
    kernel void visionLinear(B x, B w, OUT y, ARGS) {
        uint tile=gid/32, row=(tile/(d.w/32))*32, col=(tile%(d.w/32))*32;
        simdgroup_float8x8 acc[4][4];
        for(uint a=0;a<4;a++) for(uint b=0;b<4;b++)
            acc[a][b]=make_filled_simdgroup_matrix<float,8,8>(0.f);
        for(uint k=0;k<d.z;k+=8) {
            simdgroup_bfloat8x8 right[4];
            for(uint b=0;b<4;b++) simdgroup_load(right[b],w+(col+8*b)*d.z+k,d.z,ulong2(0),true);
            for(uint a=0;a<4;a++) {
                simdgroup_bfloat8x8 left;
                simdgroup_load(left,x+(row+8*a)*d.z+k,d.z);
                for(uint b=0;b<4;b++) simdgroup_multiply_accumulate(acc[a][b],left,right[b],acc[a][b]);
            }
        }
        for(uint a=0;a<4;a++) for(uint b=0;b<4;b++) {
            simdgroup_bfloat8x8 result;
            for(uint i=0;i<2;i++) result.thread_elements()[i]=bfloat(acc[a][b].thread_elements()[i]);
            simdgroup_store(result,y+(row+a*8)*d.w+col+b*8,d.w);
        }
    }

    kernel void visionNorm(B x, B w, OUT y, ARGS) {
        uint start=gid/256*2048;
        float total=0, v[8];
        for(uint j=0;j<8;j++) {
            v[j]=float(x[start+tid+256*j]);
            total+=v[j]*v[j];
        }
        threadgroup float partial[8];
        float local=simd_sum(total);
        if(!lane) partial[tid/32]=local;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale=rsqrt(simd_sum(lane<8?partial[lane]:0.f)/2048.f+1e-5f);
        for(uint j=0;j<8;j++) {
            uint i=tid+256*j;
            y[start+i]=bfloat(v[j]*scale*float(w[i]));
        }
    }

    // Alternating inverse frequencies are split between height and width.
    kernel void visionRotate(device bfloat2 *q, device bfloat2 *k, ARGS) {
        uint patch=gid/1024, pair=gid%64;
        uint coord=pair<32?patch/d.z:patch%d.z;
        float theta=float(coord)*pow(10000.f,-float(2*(pair%32)+pair/32)/64.f);
        float c=cos(theta), s=sin(theta);
        float2 a=float2(q[gid]), b=float2(k[gid]);
        q[gid]=bfloat2(a*c+float2(-a.y,a.x)*s);
        k[gid]=bfloat2(b*c+float2(-b.y,b.x)*s);
    }

    kernel void visionAdd(OUT hidden, B update, ARGS) {
        hidden[gid]=bfloat(float(hidden[gid])+float(update[gid]));
    }

    kernel void visionSwiGLU(OUT gate, B up, ARGS) {
        float g=float(gate[gid]);
        gate[gid]=bfloat(bf(g*bf(sig(g)))*float(up[gid]));
    }

    // [row, 2, column, 2, channel] -> [row, column, channel, 2, 2].
    kernel void visionMerge(B x, OUT y, ARGS) {
        uint cell=gid/8192, j=gid%8192;
        uint row=2*(cell/d.z)+(j%4)/2, col=2*(cell%d.z)+j%2;
        y[gid]=x[(row*2*d.z+col)*2048+j/4];
    }

    kernel void visionGELU(OUT x, ARGS) {
        float v=float(x[gid]);
        x[gid]=bfloat(0.5f*v*(1+tanh(0.7978845608f*(v+0.044715f*v*v*v))));
    }

    kernel void visionInsert(B features, OUT prompt, ARGS) {
        uint cell=gid/3072;
        // One ordinary text embedding follows each row (break or image end).
        prompt[(d.y+cell+cell/d.z)*3072+gid%3072]=features[gid];
    }
    """ + "\n" + visionAttention
}
#endif
