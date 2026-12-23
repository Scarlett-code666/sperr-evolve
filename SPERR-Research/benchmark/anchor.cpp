// Offline measurement only. Fixed chunk geometry, original precision, 1 thread.
#include "SPERR_C_API.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using Buffer = std::unique_ptr<void, decltype(&std::free)>;
struct Point {
  double request, psnr, rmse, maxerr, enc, dec;
  size_t bytes;
};

template<class T>
int run(const char* file, size_t x, size_t y, size_t z, bool quality, double target, int reps) {
  if (!x || !y || !z || x > SIZE_MAX/y || x*y > SIZE_MAX/z ||
      x*y*z > size_t(std::numeric_limits<std::streamsize>::max())/sizeof(T))
    throw std::runtime_error("invalid dimensions");
  const size_t n=x*y*z, raw=n*sizeof(T);
  std::ifstream f(file, std::ios::binary | std::ios::ate);
  if (!f || f.tellg()!=std::streamoff(raw)) throw std::runtime_error("file size mismatch");
  std::vector<T> data(n);
  f.seekg(0);
  if (!f.read(reinterpret_cast<char*>(data.data()),raw)) throw std::runtime_error("read failed");
  for (auto a : data) if (!std::isfinite(a)) throw std::runtime_error("nonfinite input");
  auto [lo,hi]=std::minmax_element(data.begin(),data.end());
  const double span=double(*hi)-double(*lo);
  if (!(span>0 && std::isfinite(span))) throw std::runtime_error("undefined range PSNR");
  const size_t cap=quality ? 0 : size_t(std::floor(target*n/8));
  if (!quality && !cap) throw std::runtime_error("zero budget");
  auto eligible=[&](const Point& p) {
    return quality ? p.psnr>=target && p.psnr<=target+0.1 :
                     p.bytes<=cap && p.bytes>=cap*0.999;
  };
  std::cout << std::setprecision(17)
    << "phase,index,mode,target,request,n,raw_bytes,span,cap,bytes,bpp,cr,psnr,rmse,max_error,match,enc_s,dec_s,enc_MBps,dec_MBps\n";
  auto measure=[&](double request, const char* phase, int index) {
    size_t bytes=0, dx=0,dy=0,dz=0;
    void *stream=nullptr, *recon=nullptr;
    constexpr bool fp32=sizeof(T)==4;
    const auto t0=Clock::now();
    int status=C_API::sperr_comp_3d(data.data(),fp32,x,y,z,256,256,256,
                                    quality?2:1,request,1,&stream,&bytes);
    const auto t1=Clock::now();
    Buffer packed(stream,std::free);
    if (status || !stream || !bytes) throw std::runtime_error("encode failed");
    const auto t2=Clock::now();
    status=C_API::sperr_decomp_3d(stream,bytes,fp32,1,&dx,&dy,&dz,&recon);
    const auto t3=Clock::now();
    Buffer decoded(recon,std::free);
    if (status || !recon || dx!=x || dy!=y || dz!=z) throw std::runtime_error("decode failed");
    double sq=0,maxerr=0;
    for (size_t i=0;i<n;i++) {
      double err=double(data[i])-double(static_cast<T*>(recon)[i]);
      if (!std::isfinite(err)) throw std::runtime_error("nonfinite output");
      sq+=err*err;
      maxerr=std::max(maxerr,std::abs(err));
    }
    if (!std::isfinite(sq)) throw std::runtime_error("SSE overflow");
    double rmse=std::sqrt(sq/n);
    Point p{request,20*std::log10(span/rmse),rmse,maxerr,
            std::chrono::duration<double>(t1-t0).count(),
            std::chrono::duration<double>(t3-t2).count(),bytes};
    std::cout << phase<<','<<index<<','<<(quality?"psnr":"bpp")<<','<<target<<','
              <<request<<','<<n<<','<<raw<<','<<span<<','<<cap<<','<<bytes<<','
              <<8.0*bytes/n<<','<<double(raw)/bytes<<','<<p.psnr<<','<<rmse<<','
              <<maxerr<<','<<eligible(p)<<','<<p.enc<<','<<p.dec<<','
              <<raw/1.e6/p.enc<<','<<raw/1.e6/p.dec<<std::endl;
    return p;
  };
  // Identical first-hit matching rule on both sides. Do not rank failed matches.
  double lower=quality?1.:1.e-6, upper=quality?150.:32., request=target;
  if (target<lower || target>upper) throw std::runtime_error("target out of range");
  for(int probe=1;probe<=12;probe++) {
    auto p=measure(request,"probe",probe);
    if (eligible(p)) {
      for (int i=-1;i<=reps;i++) {
        auto again=measure(request,i<=0?"warmup":"timed",i<=0?i+2:i);
        if (!eligible(again) || again.bytes!=p.bytes || again.rmse!=p.rmse)
          throw std::runtime_error("unstable matched point");
      }
      return 0;
    }
    if (quality ? p.psnr<target : p.bytes<cap) lower=request;
    else upper=request;
    double next=quality ? request+(target+0.05-p.psnr) :
                          request+8.0*(double(cap)-double(p.bytes))/n;
    if (!(lower<next && next<upper)) next=(lower+upper)/2;
    request=next;
  }
  std::cerr<<"unmatched after 12 probes\n";
  return 3;
}

int main(int argc,char** argv) try {
  if (argc!=9) throw std::runtime_error("anchor file x y z f32|f64 psnr|bpp target repeats");
  size_t x=std::stoull(argv[2]),y=std::stoull(argv[3]),z=std::stoull(argv[4]);
  std::string dtype=argv[5], mode=argv[6];
  double target=std::stod(argv[7]);
  int reps=std::stoi(argv[8]);
  if ((dtype!="f32" && dtype!="f64") || (mode!="psnr" && mode!="bpp") ||
      !std::isfinite(target) || reps<1) throw std::runtime_error("invalid arguments");
  return (dtype=="f32"?run<float>:run<double>)(argv[1],x,y,z,mode=="psnr",target,reps);
} catch (const std::exception& e) {
  std::cerr<<e.what()<<'\n';
  return 1;
}
