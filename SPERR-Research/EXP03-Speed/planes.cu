#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

// Per-worker storage survives the hand-off between quantization and SPECK.
// The CPU still owns the stream and the ordering of all lists.
using U = unsigned long long;
struct Region { unsigned x,y,z,nx,ny,nz,offset; };
struct Buffer {
  void* ptr=nullptr;
  size_t size=0;
  cudaError_t reserve(size_t bytes) {
    if (bytes<=size) return cudaSuccess;
    auto e=cudaFree(ptr);
    if (e!=cudaSuccess) return e;
    ptr=nullptr;
    size=0;
    e=cudaMalloc(&ptr,bytes);
    if (e==cudaSuccess) size=bytes;
    return e;
  }
  ~Buffer(){ if(ptr) cudaFree(ptr); }
};
struct Workspace {
  Buffer input,coeff,aux,regions;
  cudaEvent_t begin=nullptr,end=nullptr;
  ~Workspace(){ if(begin)cudaEventDestroy(begin); if(end)cudaEventDestroy(end); }
};
__global__ void maximum(const double* in,unsigned n,U* out){
  const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  U v=i<n?__double_as_longlong(fabs(in[i])):0;
  for(int k=16;k;k>>=1) v=max(v,__shfl_down_sync(~0u,v,k));
  if((threadIdx.x&31)==0) atomicMax(out,v);
}
template<class T>
__global__ void quant(const double* in,T* coeff,unsigned* signs,unsigned n,double inv){
  const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  const long long a=i<n?__double2ll_rn(__dmul_rn(in[i],inv)):0;
  const auto word=__ballot_sync(~0u,i<n && a>=0);
  if(i<n) coeff[i]=static_cast<T>(a<0?0ull-U(a):U(a));
  if(i<n && !(i&31)) signs[i>>5]=word;
}

// Derive the exact recursive SPERR offset even when axes have odd lengths.
// A z-high child skips the whole z-low slab, then y and x apply inside it.
template<class T>
__global__ void deposit(const T* coeff,signed char* morton,const Region* sets,
                        unsigned count,unsigned X,unsigned Y,unsigned n){
  unsigned pos=blockIdx.x*blockDim.x+threadIdx.x;
  if(pos>=n)return;
  unsigned lo=0,hi=count;
  while(lo+1<hi){
    unsigned m=(lo+hi)/2;
    if(sets[m].offset<=pos) lo=m; else hi=m;
  }
  auto r=sets[lo];
  unsigned a=r.nx,b=r.ny,c=r.nz,idx=pos-r.offset;
  unsigned x=idx%a,y=idx/a%b,z=idx/(a*b);
  auto val=coeff[((r.z+z)*Y+r.y+y)*X+r.x+x];
  unsigned off=r.offset;
  while(a>1 || b>1 || c>1){
    unsigned hx=(a+1)/2,hy=(b+1)/2,hz=(c+1)/2;
    if(z>=hz){off+=hz*a*b; z-=hz; c-=hz;}else c=hz;
    if(y>=hy){off+=hy*a*c; y-=hy; b-=hy;}else b=hy;
    if(x>=hx){off+=hx*b*c; x-=hx; a-=hx;}else a=hx;
  }
  morton[off]=63-__clzll(U(val));
}

// A coefficient is already significant iff its leading bit is strictly
// above this plane. Compact the refinement bits in raster order per warp.
template<class T>
__global__ void refine(const T* coeff,uint2* out,unsigned n,U threshold){
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x,lane=i&31;
  U v=i<n?coeff[i]:0;
  unsigned active=__ballot_sync(~0u,v/2>=threshold);
  unsigned dst=__popc(active&((1u<<lane)-1));
  unsigned bits=__reduce_or_sync(~0u,(v&threshold)&&(active&(1u<<lane))?1u<<dst:0);
  if(i<n && !lane)out[i>>5]=make_uint2(bits,__popc(active));
}
#define GPU(call) do{auto rc=(call); if(rc!=cudaSuccess)return int(rc);}while(false)
#define DISPATCH(f,...) do {switch(width){ \
 case 1:f<<<blocks,256>>>(static_cast<unsigned char*>(w.coeff.ptr),__VA_ARGS__);break; \
 case 2:f<<<blocks,256>>>(static_cast<unsigned short*>(w.coeff.ptr),__VA_ARGS__);break; \
 case 4:f<<<blocks,256>>>(static_cast<unsigned*>(w.coeff.ptr),__VA_ARGS__);break; \
 case 8:f<<<blocks,256>>>(static_cast<U*>(w.coeff.ptr),__VA_ARGS__);break; \
 default:return -4;}}while(false)
extern "C" __declspec(dllexport) int planes(int op,const void* input,void* data,void* aux,
    unsigned n,int width,double inv,unsigned X,unsigned Y,unsigned count,U threshold,float* ms){
  static thread_local Workspace w;
  if(!n)return -2;
  unsigned blocks=(n+255)/256,warps=(n+31)/32;
  if(!w.begin) GPU(cudaEventCreate(&w.begin));
  if(!w.end) GPU(cudaEventCreate(&w.end));
  GPU(w.aux.reserve(n>8?n:8));
  if(op==0){
    GPU(w.input.reserve(size_t(n)*8));
    GPU(cudaMemcpy(w.input.ptr,input,size_t(n)*8,cudaMemcpyHostToDevice));
    GPU(cudaMemset(w.aux.ptr,0,8));
  }else if(op==1){
    GPU(w.coeff.reserve(size_t(n)*width));
    GPU(cudaMemset(w.aux.ptr,0,((n+63)/64)*8));
  }else if(op==2){
    if(!count)return -3;
    GPU(w.regions.reserve(sizeof(Region)*count));
    GPU(cudaMemcpy(w.regions.ptr,input,sizeof(Region)*count,cudaMemcpyHostToDevice));
  }
  GPU(cudaEventRecord(w.begin));
  if(op==0) maximum<<<blocks,256>>>(static_cast<double*>(w.input.ptr),n,static_cast<U*>(w.aux.ptr));
  else if(op==1){
    auto src=static_cast<double*>(w.input.ptr);
    auto s=static_cast<unsigned*>(w.aux.ptr);
    switch(width){
      case 1:quant<<<blocks,256>>>(src,static_cast<unsigned char*>(w.coeff.ptr),s,n,inv); break;
      case 2:quant<<<blocks,256>>>(src,static_cast<unsigned short*>(w.coeff.ptr),s,n,inv); break;
      case 4:quant<<<blocks,256>>>(src,static_cast<unsigned*>(w.coeff.ptr),s,n,inv); break;
      case 8:quant<<<blocks,256>>>(src,static_cast<U*>(w.coeff.ptr),s,n,inv); break;
      default:return -4;
    }
  }else if(op==2){
    DISPATCH(deposit,static_cast<signed char*>(w.aux.ptr),static_cast<Region*>(w.regions.ptr),count,X,Y,n);
  }else if(op==3){
    DISPATCH(refine,static_cast<uint2*>(w.aux.ptr),n,threshold);
  }else return -5;
  GPU(cudaGetLastError());
  GPU(cudaEventRecord(w.end));
  if(op==1){
    GPU(cudaMemcpy(data,w.coeff.ptr,size_t(n)*width,cudaMemcpyDeviceToHost));
    GPU(cudaMemcpy(aux,w.aux.ptr,((n+63)/64)*8,cudaMemcpyDeviceToHost));
  }else GPU(cudaMemcpy(data,w.aux.ptr,op==0?8:op==2?n:warps*8,cudaMemcpyDeviceToHost));
  GPU(cudaEventSynchronize(w.end));
  GPU(cudaEventElapsedTime(ms,w.begin,w.end));
  return 0;
}
