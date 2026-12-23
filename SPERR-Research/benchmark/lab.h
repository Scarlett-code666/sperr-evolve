#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <vector>
#include <cstdint>
namespace lab {
using clock=std::chrono::steady_clock;
inline int mask=0, tile=64, width=8, group=32;
inline double strength=0, context=0, target=0, shrink=0;
inline std::atomic<long long> ticks[18]{};
inline std::atomic<int> gpu_error{0};
using Kernel=int(*)(double*,int,int,int,int,int,int,int,const double*,float*,int);
inline Kernel kernel=nullptr;
enum Flags { GLOBAL=1, DEAD=2, BAND=4, RDO=8, STRIPE=16, ROUND=32,
             INDEX=64, PACK=128, REUSE=256, GPU=512, SYNTH=1024 };
inline bool has(int f){return mask&f;}
struct Watch{
 int i; clock::time_point t=clock::now();
 explicit Watch(int n):i(n){}
 ~Watch(){ ticks[i].fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-t).count(),std::memory_order_relaxed); }
};
inline void device(std::vector<double>& data,std::array<size_t,3> dims,int xy,int z,
                   int dyadic,int inv,std::array<double,6> coeffs){
 float ms=0;
 int e=kernel?kernel(data.data(),dims[0],dims[1],dims[2],xy,z,dyadic,inv,coeffs.data(),&ms,group):-1;
 if(e) gpu_error=e;
 ticks[inv?14:13]+=static_cast<long long>(ms*1e6);
}
}
