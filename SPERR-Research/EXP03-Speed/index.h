#pragma once
#include "benchmark/lab.h"
namespace lab {
// m_morton_buf is immutable during all bitplanes. Index only complete aligned
// intervals, checking unaligned edges against the original buffer.
struct MaxTree {
 std::vector<std::vector<int8_t>> levels;
 void build(const std::vector<int8_t>& a){
   Watch w(12);
   levels.clear();
   if(!has(INDEX)) return;
   auto* src=&a;
   while(src->size()>=size_t(tile)){
     std::vector<int8_t> next(src->size()/tile);
     for(size_t i=0;i<next.size();i++)
       next[i]=*std::max_element(src->begin()+i*tile,src->begin()+(i+1)*tile);
     levels.push_back(std::move(next));
     src=&levels.back();
   }
 }
 bool test(const std::vector<int8_t>& a,size_t l,size_t n,int8_t t) const{
   size_t r=l+n;
   auto* src=&a;
   if(has(INDEX)) for(const auto& next:levels){
     if(r-l<size_t(tile*2)) break;
     while(l<r && l%tile) if((*src)[l++]>=t) return true;
     while(l<r && r%tile) if((*src)[--r]>=t) return true;
     l/=tile; r/=tile; src=&next;
   }
   return std::any_of(src->begin()+l,src->begin()+r,[t](auto v){return v>=t;});
 }
};
// Each OpenMP worker processes one encoder at a time.
inline thread_local MaxTree tree;
}
