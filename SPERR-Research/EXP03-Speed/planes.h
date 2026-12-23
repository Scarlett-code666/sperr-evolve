#pragma once
#include "benchmark/lab.h"
namespace planes {
using Launch=int(*)(int,const void*,void*,void*,unsigned,int,double,unsigned,unsigned,unsigned,uint64_t,float*);
inline Launch launch=nullptr;
inline std::atomic<long long> ns[4]{},calls[4]{};
struct Region{unsigned x,y,z,nx,ny,nz,offset;};
static thread_local std::vector<Region> regions;
static thread_local std::vector<uint64_t> scratch;
inline thread_local double maximum=0;
inline thread_local bool active=false;
inline thread_local size_t significant=0;
constexpr int QUANT=16384, MORTON=32768, REFINE=65536;
inline bool run(int op,const void* src,void* dst,void* aux,size_t n,unsigned width=0,
                double inv=0,unsigned x=0,unsigned y=0,unsigned count=0,uint64_t t=0){
  float ms=0;
  auto rc=launch?launch(op,src,dst,aux,unsigned(n),width,inv,x,y,count,t,&ms):-1;
  if(rc){lab::gpu_error=rc;return false;}
  ns[op]+=static_cast<long long>(ms*1e6);
  ++calls[op];
  return true;
}
}
