#pragma once
#include "benchmark/lab.h"
#include "sperr_helper.h"
namespace lab {
// Scalar q is still stored by SPERR. Alter integer decisions only.
inline void optimize(std::vector<double>& c,std::array<size_t,3> dim,double q){
 using namespace std;
 double inv=1/q;
 size_t n=c.size(),hits=0,samples=0;
 for(size_t i=0;i<n;i+=max(size_t(1),n/2048)){hits+=abs(c[i])<q;samples++;}
 double sparse=double(hits)/samples;
 double dead=.5+(has(DEAD)?strength*sparse:0.);
 // Estimate the marginal distortion price in units of q^2.
 double lambda=strength*clamp(target*target/(q*q),.005,.6);
 auto dy=sperr::can_use_dyadic(dim);
 int xy=dy?*dy:sperr::num_of_xforms(min(dim[0],dim[1]));
 int nz=dy?*dy:sperr::num_of_xforms(dim[2]);
 array<vector<int>,3> depth;
 for(int k=0;k<3;k++){
   depth[k].resize(dim[k]);
   size_t length=dim[k];
   for(int lev=0;lev<(k==2?nz:xy);lev++){
     length=(length+1)/2;
     for(size_t j=0;j<length;j++) depth[k][j]++;
   }
 }
 for(size_t start=0;start<n;start+=8){
   auto end=min(n,start+8);
   int active=0;
   for(size_t i=start;i<end;i++) active+=abs(c[i])*inv>=.5;
   for(size_t i=start;i<end;i++){
     double v=abs(c[i])*inv;
     if(v<.5 || v>1.e12) continue;
     double weight=1.;
     if(has(BAND)){
       int x=depth[0][i%dim[0]],y=depth[1][i/dim[0]%dim[1]],z=depth[2][i/(dim[0]*dim[1])];
       int lev=dy?min({x,y,z}):min(x,y);
       int high=(x==lev && x<xy)+(y==lev && y<xy)+(dy?(z==lev && z<nz):z<nz);
       // Heuristic synthesis gain proxy. No inverse-transform side information.
       weight=clamp(1.+context*(.25*lev-.16*high),.55,2.);
     }
     auto best=uint64_t(nearbyint(v));
     if(v<.5+(dead-.5)/weight+(has(BAND)?.10*(1./weight-0.5):0.)) best=0;
     else if(has(RDO)){
       auto cost=[&](uint64_t k){
         double err=v-double(k);
         double rate=k?1.+std::bit_width(k)+context*(active==1?3.:1./active):0.;
         return weight*err*err+lambda*rate;
       };
       for(uint64_t k: {best-1,best+1,uint64_t(0)})
         if(cost(k)<cost(best)) best=k;
     }
     if(best!=uint64_t(nearbyint(v))) c[i]=copysign(double(best)*q,c[i]);
   }
 }
}
}
