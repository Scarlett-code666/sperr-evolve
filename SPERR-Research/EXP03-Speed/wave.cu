#include <cuda_runtime.h>
#include <algorithm>
#include <vector>
// One block per line. All lifting steps operate on shared memory in FP64.
// Use coefficients supplied by the same CPU object and disable contraction.
struct Params { double a,b,g,d,e,r; };
struct Pass {int n, step, rows, pitch, plane, count;};
__global__ void lift(double* data, Pass p, Params w, int inverse) {
  extern __shared__ double s[];
  int i=threadIdx.x, k=blockIdx.x;
  int ne=(p.n+1)/2, no=p.n/2;
  double* l=data+k%p.rows*p.pitch+k/p.rows*p.plane;
  double* o=s+ne;
  int next=min(i+1,ne-1), prev=max(i-1,0), cur=min(i,no-1);
  if(!inverse){
    if(i<ne) s[i]=l[2*i*p.step];
    if(i<no) o[i]=l[(2*i+1)*p.step];
    __syncthreads();
    if(i<no) o[i]+=w.a*(s[i]+s[next]);
    __syncthreads();
    if(i<ne) s[i]+=w.b*(o[prev]+o[cur]);
    __syncthreads();
    if(i<no) o[i]+=w.g*(s[i]+s[next]);
    __syncthreads();
    if(i<ne) l[i*p.step]=w.e*(s[i]+w.d*(o[prev]+o[cur]));
    if(i<no) l[(i+ne)*p.step]=o[i]*(-w.r);
  } else {
    if(i<ne) s[i]=l[i*p.step];
    if(i<no) o[i]=l[(i+ne)*p.step]*(-w.e);
    __syncthreads();
    if(i<ne) s[i]=s[i]*w.r-w.d*(o[prev]+o[cur]);
    __syncthreads();
    if(i<no) o[i]-=w.g*(s[i]+s[next]);
    __syncthreads();
    if(i<ne) s[i]-=w.b*(o[prev]+o[cur]);
    __syncthreads();
    if(i<no) o[i]-=w.a*(s[i]+s[next]);
    __syncthreads();
    if(i<ne) l[2*i*p.step]=s[i];
    if(i<no) l[(2*i+1)*p.step]=o[i];
  }
}
#define CHECK(x) do { auto e=(x); if(e!=cudaSuccess) return int(e); } while(0)
struct Device {
  double* buf=nullptr;
  size_t size=0;
  cudaEvent_t start=nullptr,stop=nullptr;
  ~Device(){ if(buf)cudaFree(buf); if(start)cudaEventDestroy(start); if(stop)cudaEventDestroy(stop); }
};
extern "C" __declspec(dllexport) int wave(double* host,int X,int Y,int Z,int xy,int z,
    int dyadic,int inv,const double* w,float* ms,int group) {
  static thread_local Device dev;
  size_t bytes=size_t(X)*Y*Z*sizeof(double);
  if(dev.size<bytes){
    if(dev.buf) CHECK(cudaFree(dev.buf));
    dev.buf=nullptr; dev.size=0;
    CHECK(cudaMalloc(&dev.buf,bytes)); dev.size=bytes;
  }
  if(!dev.start) CHECK(cudaEventCreate(&dev.start));
  if(!dev.stop) CHECK(cudaEventCreate(&dev.stop));
  Params params{w[0],w[1],w[2],w[3],w[4],w[5]};
  std::vector<Pass> passes;
  auto half=[](int n,int i){return (n+(1<<i)-1)>>i;};
  if(!dyadic) for(int i=0;i<z;i++) passes.push_back({half(Z,i),X*Y,X,1,X,X*Y});
  for(int i=0;i<xy;i++){
    int a=half(X,i),b=half(Y,i),c=dyadic?half(Z,i):Z;
    passes.push_back({a,1,b,X,X*Y,b*c});
    passes.push_back({b,X,a,1,X*Y,a*c});
    if(dyadic) passes.push_back({c,X*Y,a,1,X,a*b});
  }
  if(inv) std::reverse(passes.begin(),passes.end());
  CHECK(cudaMemcpy(dev.buf,host,bytes,cudaMemcpyHostToDevice));
  CHECK(cudaEventRecord(dev.start));
  for(auto p:passes){
    int threads=((p.n+1)/2+group-1)/group*group;
    lift<<<p.count,threads,p.n*sizeof(double)>>>(dev.buf,p,params,inv);
    CHECK(cudaGetLastError());
  }
  CHECK(cudaEventRecord(dev.stop));
  CHECK(cudaMemcpy(host,dev.buf,bytes,cudaMemcpyDeviceToHost));
  CHECK(cudaEventSynchronize(dev.stop));
  CHECK(cudaEventElapsedTime(ms,dev.start,dev.stop));
  return 0;
}
