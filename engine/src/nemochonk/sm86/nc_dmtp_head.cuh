// Native Q6_K32 variant of ncx_mtp_kernels.cuh's energy-preserving
// two-bit screen. Only the draft head is compressed. Verification uses Q6.
#pragma once
#include <numeric>
#include <array>
#include <fstream>

namespace strata::nemochonk::draft {
constexpr int H=3072, V=262144, Base=16384, Prompt=384, Reply=128;
constexpr int Rows=Base+Prompt+Reply, Groups=H/32, Keep=64;
using B=__nv_bfloat16;
using Q6=sm86::Q6_B32;
struct Update { int row, token; };
struct Top {
    int ids[8];
    float values[8];
    float probability;
};

// Six clipping trials per group, with scale corrected for the norm of
// the winning codes. Store four consecutive lanes in each DP4A word.
static __global__ void pack(Q6 w, const Update* updates, uint2* codes, __half* scales) {
    int g=threadIdx.x;
    Update u=updates[blockIdx.x];
    int i=u.token*Groups+g;
    auto q=w.get<false>(i);
    const auto* raw=reinterpret_cast<const int8_t*>(&q);
    int peak=0, norm=0;
    for(int j=0;j<32;++j) {
        int x=raw[j];
        peak=max(peak,abs(x)); norm+=x*x;
    }
    float best=1.e30f, step=1.f;
    for(int t=0;t<6 && peak;++t) {
        float s=peak*(2.f/3.f)*(1.f-.1f*t), loss=0;
        for(int j=0;j<32;++j) {
            float c=raw[j]>=0 ? .5f : -.5f;
            if(abs(int(raw[j]))>=s) c*=3.f;
            float d=c*s-raw[j]; loss+=d*d;
        }
        if(loss<best) { best=loss; step=s; }
    }
    unsigned words[2]={};
    int energy=0;
    for(int j=0;j<32;++j) {
        int x=raw[j], c=(x>=0 ? 1 : -1)*(abs(x)>=step ? 3 : 1);
        words[j/16]|=unsigned((c+3)/2) << (8*(j%4)+2*((j/4)%4));
        energy+=c*c;
    }
    int off=u.row*Groups+g;
    codes[off]=make_uint2(words[0],words[1]);
    scales[off]=__float2half(float(w.d[i])*sqrtf(float(norm)/energy));
}

// One warp per row. The shortlist is scored again with all six weight bits.
template<bool exact>
static __global__ void score(Q6 w, const uint2* codes, const __half* scales,
                             sm86::dense::A8 x, const int* ids, float* result) {
    int row=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x&31;
    int token=row;
    if constexpr(exact) token=ids[blockIdx.y*Keep+row];
    float sum=0;
    for(int g=lane;g<Groups;g+=32) {
        auto a=x.q[blockIdx.y*Groups+g];
        int i=token*Groups+g;
        int dp=0;
        float scale;
        if constexpr(exact) {
            auto q=w.get<false>(i);
            dp=sm86::dense::dot4(q.b,a.b,sm86::dense::dot4(q.a,a.a,0));
            scale=float(w.d[i]);
        } else {
            auto q=codes[i];
            const int* p=reinterpret_cast<const int*>(&a);
#pragma unroll
            for(int j=0;j<8;++j) {
                unsigned c=((j<4?q.x:q.y)>>(2*(j%4))) & 0x03030303u;
                // 2*c-3 in four independent signed byte lanes.
                dp=__dp4a(int((c*2+0x7d7d7d7du)^0x80808080u),p[j],dp);
            }
            scale=float(scales[i]);
        }
        sum=fmaf(float(dp)*scale,x.d[blockIdx.y*Groups+g],sum);
    }
    for(int k=16;k;k/=2) sum+=__shfl_down_sync(0xffffffffu,sum,k);
    if(!lane) result[blockIdx.y*(exact?Keep:Rows)+row]=sum;
}

struct Head {
    Q6 w{};
    uint2* codes=nullptr;
    __half* scales=nullptr;
    Update* updates=nullptr;
    int8_t* act=nullptr;
    int* ids=nullptr;
    float* scores=nullptr;
    B *embed=nullptr,*projected=nullptr;
    std::vector<int> vocab, order;
    std::vector<unsigned char> present;
    std::vector<float> host;
    int prompt=0, reply=0;

    bool sync_rows(const std::vector<Update>& add, cudaStream_t stream, std::string& err) {
        if(add.empty()) return true;
        NC_CUDA_CHECK(cudaMemcpyAsync(updates,add.data(),add.size()*sizeof(Update),cudaMemcpyHostToDevice,stream));
        pack<<<int(add.size()),Groups,0,stream>>>(w,updates,codes,scales);
        NC_CUDA_CHECK(cudaGetLastError());
        return true;
    }

    template<class Device>
    bool init(Device& g,const std::string& path,std::string& err) {
        std::ifstream f(path,std::ios::binary);
        std::vector<int> input(32768);
        if(!f.read((char*)input.data(),input.size()*4) || f.peek()!=EOF ||
           g.output_w.bits!=6 || g.output_w.N!=V || g.output_w.K!=H) {
            err="draft head needs 32768 int32 token ids and Nano q6all"; return false;
        }
        present.assign(V,0);
        for(int id:input) {
            if(id<0 || id>=V || present[id]) { err="invalid or duplicate draft vocabulary id"; return false; }
            present[id]=1;
        }
        std::fill(present.begin(),present.end(),0);
        vocab.assign(Rows,-1);
        std::vector<Update> add;
        for(int pass=0;pass<2;pass++) for(int id:input) {
            if(int(add.size())==Base) break;
            if(!present[id] && (pass || id<5096)) {
                int row=int(add.size());
                vocab[row]=id; present[id]=1; add.push_back({row,id});
            }
        }
        w=Q6::from(g.output_w.q8,g.output_w.scale,size_t(H)*V);
        codes=g.template dev_alloc<uint2>(Rows*Groups,err);
        scales=g.template dev_alloc<__half>(Rows*Groups,err);
        updates=g.template dev_alloc<Update>(Base,err);
        act=g.template dev_alloc<int8_t>(4*H*9/8,err);
        ids=g.template dev_alloc<int>(4*Keep,err);
        scores=g.template dev_alloc<float>(4*Rows,err);
        embed=g.template dev_alloc<B>(33*H,err);
        projected=g.template dev_alloc<B>(37*256,err);
        if(!codes || !scales || !updates || !act || !ids || !scores || !embed || !projected) return false;
        order.resize(Rows); host.resize(4*Rows);
        NC_CUDA_CHECK(cudaMemsetAsync(codes,0,Rows*Groups*sizeof(uint2),g.stream));
        NC_CUDA_CHECK(cudaMemsetAsync(scales,0,Rows*Groups*sizeof(__half),g.stream));
        if(!sync_rows(add,g.stream,err)) return false;
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
        return true;
    }

    bool begin(const int* input,int count,cudaStream_t stream,std::string& err) {
        for(int i=Base;i<Rows;++i) if(vocab[i]>=0) { present[vocab[i]]=0; vocab[i]=-1; }
        prompt=reply=0;
        std::vector<Update> add;
        for(int i=count-1;i>=0 && prompt<Prompt;--i) {
            int id=input[i];
            if(id<0 || id>=V || present[id]) continue;
            int row=Base+prompt++;
            present[id]=1; vocab[row]=id; add.push_back({row,id});
        }
        return sync_rows(add,stream,err);
    }
    bool note(const std::vector<int>& tokens,cudaStream_t stream,std::string& err) {
        std::vector<Update> add;
        for(int id:tokens) if(id>=0 && id<V && !present[id]) {
            int row=Base+Prompt+(reply++%Reply);
            if(vocab[row]>=0) present[vocab[row]]=0;
            present[id]=1; vocab[row]=id; add.push_back({row,id});
        }
        return sync_rows(add,stream,err);
    }

    bool shortlist(const B* hidden,int n,Top* top,cudaStream_t stream,std::string& err) {
        sm86::nc_q8_1_pack_sm86(hidden,act,n,H,stream);
        auto x=sm86::dense::view(act,n*H);
        score<false><<<dim3(Rows/8,n),256,0,stream>>>(w,codes,scales,x,ids,scores);
        NC_CUDA_CHECK(cudaMemcpyAsync(host.data(),scores,n*Rows*sizeof(float),cudaMemcpyDeviceToHost,stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        int candidates[4*Keep], index[4*Keep];
        for(int s=0;s<n;++s) {
            float* y=host.data()+s*Rows;
            int count=0;
            for(int j=0;j<Rows;++j) if(vocab[j]>=0) order[count++]=j;
            std::partial_sort(order.begin(),order.begin()+Keep,order.begin()+count,[&](int a,int b){
                return y[a]>y[b] || (y[a]==y[b] && a<b);
            });
            for(int j=0;j<Keep;++j) {
                int i=s*Keep+j;
                index[i]=order[j]; candidates[i]=vocab[order[j]];
            }
        }
        float exact[4*Keep];
        NC_CUDA_CHECK(cudaMemcpyAsync(ids,candidates,n*Keep*sizeof(int),cudaMemcpyHostToDevice,stream));
        score<true><<<dim3(Keep/8,n),256,0,stream>>>(w,codes,scales,x,ids,scores);
        NC_CUDA_CHECK(cudaMemcpyAsync(exact,scores,n*Keep*sizeof(float),cudaMemcpyDeviceToHost,stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        for(int s=0;s<n;++s) {
            float* y=host.data()+s*Rows;
            for(int j=0;j<Keep;++j) {
                int i=s*Keep+j;
                y[index[i]]=exact[i]; order[j]=index[i];
            }
            std::partial_sort(order.begin(),order.begin()+8,order.begin()+Keep,[&](int a,int b){
                return y[a]>y[b] || (y[a]==y[b] && a<b);
            });
            for(int j=0;j<8;++j) {
                top[s].ids[j]=vocab[order[j]];
                top[s].values[j]=y[order[j]];
            }
            double z=0;
            for(int j=0;j<Rows;++j) if(vocab[j]>=0) z+=std::exp(double(y[j]-top[s].values[0]));
            top[s].probability=float(1./z);
        }
        return true;
    }
};
} // namespace strata::nemochonk::draft
