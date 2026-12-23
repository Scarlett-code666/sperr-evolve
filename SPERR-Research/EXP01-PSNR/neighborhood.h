#pragma once
#include "benchmark/lab.h"
#include "CDF97.h"

namespace lab {
inline thread_local bool transpose_synthesis=false;
// Compare the all-zero group with its coded descendants in q^2 units.
// Approximate the cost of a newly significant set in 2x2x2 neighborhoods.
// The encoder stores only the ordinary SPERR integers and scalar q.
inline void neighborhood(std::vector<double>& c, std::array<size_t,3> shape, double q) {
  const auto [X,Y,Z]=shape;
  const auto stride=std::max(size_t(1),c.size()/4096);
  size_t hits=0,total=0;
  for(size_t k=0;k<c.size();k+=stride){
    hits+=std::abs(c[k])>=.5*q;
    ++total;
  }
  const double rarity=std::clamp(std::log2((total+1.)/(hits+1.)),0.,8.);
  const double lambda=strength/(1.+.12*rarity);
  for(size_t z=0;z<Z;z+=2) for(size_t y=0;y<Y;y+=2) for(size_t x=0;x<X;x+=2){
    size_t loc[8];
    double value[8];
    unsigned m[8],n=0;
    bool large=false;
    for(size_t k=z;k<std::min(z+2,Z);++k)
      for(size_t j=y;j<std::min(y+2,Y);++j)
        for(size_t i=x;i<std::min(x+2,X);++i){
          const size_t idx=(k*Y+j)*X+i;
          const double v=std::abs(c[idx])/q;
          if(v<=.5)continue;
          if(v>65535.){large=true;continue;}
          loc[n]=idx; value[n]=v; m[n]=unsigned(std::nearbyint(v)); ++n;
        }
    if(!n)continue;
    // The rate is constant between adjacent changes in bit width. Only the
    // rounded integer, preceding bit-width boundary and zero can win here.
    const double flag=1.+context*(8.-n)/8.;
    double benefit=0;
    for(unsigned i=0;i<n;++i){
      auto gain=[&](unsigned k){
        return k*(2.*value[i]-k)-lambda*(std::bit_width(k)+flag);
      };
      const unsigned boundary=std::bit_floor(m[i])-1;
      if(boundary && gain(boundary)>gain(m[i]))m[i]=boundary;
      const auto g=gain(m[i]);
      if(g>0.)benefit+=g;
      else m[i]=0;
    }
    const bool drop=!large && benefit<=lambda*context*(2.+rarity);
    for(unsigned i=0;i<n;++i){
      auto k=drop?0u:m[i];
      if(k!=std::nearbyint(value[i])) c[loc[i]]=std::copysign(k*q,c[loc[i]]);
    }
  }
}

inline void feedback(std::vector<double>& c,std::array<size_t,3> shape,double q){
  auto residual=c;
  neighborhood(residual,shape,q);
  for(size_t i=0;i<c.size();++i)
    residual[i]=q*std::nearbyint(residual[i]/q)-c[i];
  sperr::CDF97 transform;
  transform.copy_data(residual.data(),residual.size(),shape);
  transform.idwt3d();
  transpose_synthesis=true;
  transform.dwt3d();
  transpose_synthesis=false;
  const auto& grad=transform.view_data();
  // Keep the diagonal rounding term in the ordinary scalar cost. Dampen
  // cross-coefficient feedback to avoid overshooting near boundaries.
  const double gain=width/100.;
  for(size_t i=0;i<c.size();++i)
    c[i]-=gain*std::clamp(grad[i]-residual[i],-.48*q,.48*q);
  neighborhood(c,shape,q);
}
}
