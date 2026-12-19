#if os(macOS) && arch(arm64)
extension NemoMetalSource {
    static let attention = """
    // The convolution ring retains three committed samples even after a
    // rejected verification batch. All prefill rows can run in parallel.
    constant uint historyRows = \(NemoMetalPlan.historyRows);
    kernel void conv(F x,B w,F history,F out,ARGS) {
        uint r=gid/d.z, i=gid%d.z, p=d.y+r;
        float v=0;
        for(uint j=0;j<4;j++) {
            uint back=3-j;
            float a=back<=r?x[(r-back)*d.z+i]:(back<=p?history[((p-back)%historyRows)*d.z+i]:0.f);
            v+=a*float(w[i*4+j]);
        }
        // Only the final four samples survive. Wide batches of 64*m rows
        // end at -4*m in the 68-slot ring (1 <= m <= 8), so these writes
        // also stay clear of the three samples read at the start.
        if(r+4>=d.x) history[(p%historyRows)*d.z+i]=x[gid];
        v=bf(v);
        float y=v*sig(v);
        out[gid]=y;
    }
    // Q and K each use unit vectors of width 128.
    kernel void unit128(F x,ARGS) {
        float a=x[gid*4], b=x[gid*4+1], c=x[gid*4+2], e=x[gid*4+3];
        float inv=rsqrt(simd_sum(a*a+b*b+c*c+e*e)+1e-6f);
        *((device float4*)(x+4*gid))=float4(a,b,c,e)*inv;
    }
    kernel void gates(F dt,F beta,B bias,B logA,F factors,ARGS) {
        uint h=gid%24;
        float t=dt[gid]+float(bias[h]);
        factors[gid*4]=exp(-exp(float(logA[h]))*(max(t,0.f)+log(1.f+exp(-abs(t)))));
        for(uint j=0;j<3;j++) factors[gid*4+1+j]=sig(beta[gid*3+j]);
    }
    kernel void delta(F q,F k,F v,F factors,F state,F out,ARGS) {
        uint h=gid/2048, col=(gid/32)%64;
        uint stride=24*64*128, off=gid*4;
        float4 memory=d.y?*((device float4*)(state+((d.y-1)%3)*stride+off)):float4(0.f);
        for(uint r=0;r<d.x;r++) {
            uint head=r*24+h;
            memory*=factors[head*4];
            for(uint j=0;j<3;j++) {
                uint idx=head*3+j;
                float4 key=*((device float4*)(k+idx*128+lane*4));
                float error=v[idx*64+col]-simd_sum(dot(key,memory));
                memory+=key*(error*factors[head*4+1+j]);
            }
            float4 query=*((device float4*)(q+head*128+lane*4));
            float y=simd_sum(dot(query,memory))*rsqrt(128.f);
            if(!lane) out[head*64+col]=y;
            // A three-row verification can commit any nonempty prefix.
            if(r+3>=d.x) *((device float4*)(state+((d.y+r)%3)*stride+off))=memory;
        }
    }
    kernel void gateNorm(F x,F gate,B norm,F out,ARGS) {
        uint i=gid*2;
        float a=x[i]*gate[i]*sig(gate[i]), b=x[i+1]*gate[i+1]*sig(gate[i+1]);
        float inv=rsqrt(simd_sum(a*a+b*b)/64.f+1e-5f);
        out[i]=bf(a*inv*float(norm[i%1536]));
        out[i+1]=bf(b*inv*float(norm[(i+1)%1536]));
    }
    kernel void appendKV(F k,F v,device bfloat *keys,device bfloat *values,ARGS) {
        keys[d.y*256+gid]=bfloat(k[gid]);
        values[d.y*256+gid]=bfloat(v[gid]);
    }
    kernel void score(F q,B keys,F scores,device const uint *selected,ARGS) {
        uint i=gid/32, h=i/d.z, p=i%d.z;
        uint row=h/16, key=d.y+row<2048?p:selected[row*2048+p];
        float sum=0;
        for(uint j=lane;j<256;j+=32) sum+=q[h*256+j]*float(keys[key*256+j]);
        sum=simd_sum(sum);
        if(!lane) scores[h*2048+p]=p<=d.y+h/16?sum/16.f:-INFINITY;
    }
    kernel void attend(F scores,B values,F out,device const uint *selected,ARGS) {
        uint h=gid/256, row=h/16, span=d.y+row+1;
        uint end=min(2048u,span);
        threadgroup float buf[2048], high[8], sums[8];
        float m=-INFINITY;
        for(uint i=tid;i<end;i+=256) m=max(m,scores[h*2048+i]);
        m=simd_max(m);
        if(!lane) high[tid/32]=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m=simd_max(lane<8?high[lane]:-INFINITY);
        float den=0;
        for(uint i=tid;i<end;i+=256) {
            float a=exp(scores[h*2048+i]-m);
            buf[i]=a; den+=a;
        }
        float inv=1.f/sum256(den,tid,sums);
        float y=0;
        for(uint i=0;i<end;i++) {
            uint key=span<=2048?i:selected[row*2048+i];
            y+=bf(buf[i]*inv)*float(values[key*256+tid]);
        }
        out[h*256+tid]=bf(y);
    }
    """
}
#endif
