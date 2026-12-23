"""Create an independent SPERR CPU/GPU encoder. Leave frozen libraries intact."""
from pathlib import Path
import subprocess as sp
import sys
from build import gpu

d=Path("build/planes")

def change(src,old,new):
    if src.count(old)!=1:raise ValueError(old)
    return src.replace(old,new)

def patch(name):
    src='#include "EXP03-Speed/planes.h"\n'+Path("build/mod",name+".cpp").read_text()
    if name=="bridge":
        return src+'''
extern "C" void set_planes(planes::Launch f){
  planes::launch=f;
  for(int i=0;i<4;i++){planes::ns[i]=0;planes::calls[i]=0;}
}
extern "C" void get_planes(double* p){
  for(int i=0;i<4;i++){p[i]=planes::ns[i].load()*1e-9;p[4+i]=double(planes::calls[i]);}
}
'''
    if name=="SPECK_FLT":
        marker='  // Step 2.1:'
        src=change(src,marker,'''  planes::active=lab::has(planes::QUANT) && m_dims[2]>1 &&
      (m_mode==CompMode::Rate || (m_mode==CompMode::PSNR && !lab::has(15))) &&
      total_vals<=0x7fffffff && planes::run(0,m_vals_d.data(),&planes::maximum,nullptr,total_vals);
'''+marker)
        src=change(src,'    auto itr = std::max_element(m_vals_d.cbegin(),','''    if(planes::active) param_q=planes::maximum;
    else {
    auto itr = std::max_element(m_vals_d.cbegin(),''')
        src=change(src,'    param_q = std::abs(*itr);','    param_q = std::abs(*itr);\n    }')
        src=change(src,'  auto maxd = *std::max_element','  auto maxd = planes::active?planes::maximum:*std::max_element')
        anchor='  m_sign_array.resize(total_vals);'
        src=change(src,anchor,anchor+'''
  if(planes::active){
    planes::scratch.resize((total_vals+63)/64);
    bool ok=std::visit([&](auto& vec){
      return planes::run(1,nullptr,vec.data(),planes::scratch.data(),total_vals,sizeof(vec[0]),1./m_q);
    },m_vals_ui);
    if(ok){
      m_sign_array.use_bitstream(planes::scratch.data());
      return RTNType::Good;
    }
    planes::active=false;
  }''')
    if name=="SPECK3D_INT_ENC":
        anchor='  size_t morton_offset = 0;'
        src=change(src,anchor,anchor+'''
  const bool device=planes::active && lab::has(planes::MORTON);
  planes::regions.clear();
  planes::significant=0;''')
        src=change(src,'      m_deposit_set(set);','''      if(!device) m_deposit_set(set);
      else if(set.num_elem()) planes::regions.push_back({set.start_x,set.start_y,set.start_z,
          set.length_x,set.length_y,set.length_z,unsigned(morton_offset)});''')
        src=change(src,'  lab::tree.build(m_morton_buf);','''  if(device && !planes::run(2,planes::regions.data(),m_morton_buf.data(),nullptr,
       morton_offset,sizeof(T),0,m_dims[0],m_dims[1],planes::regions.size()))
    for(auto& list:m_LIS)for(auto& set:list)m_deposit_set(set);
  lab::tree.build(m_morton_buf);''')
    if name=="SPECK_INT":
        anchor='  // First, process significant pixels previously found.'
        # Once selected, the active population only increases. No CPU pass
        # subsequently needs an updated residual of an already active sample.
        src=change(src,anchor,'''  if(planes::active && lab::has(planes::REFINE) && m_dims[2]>1){
    const auto n=m_coeff_buf.size();
    bool dense=planes::significant>n/32;
    planes::significant+=m_LSP_new.size();
    if(dense){
      planes::scratch.resize((n+31)/32);
      if(planes::run(3,nullptr,planes::scratch.data(),nullptr,n,sizeof(T),0,0,0,0,m_threshold)){
        for(uint64_t val:planes::scratch)
          if(val>>32)m_bit_buffer.wbatch(uint32_t(val),unsigned(val>>32));
        m_LSP_new.clear();
        return;
      }
    }
  }
'''+anchor)
    return src

def main():
    d.mkdir(parents=True,exist_ok=True)
    if '--cpp-only' not in sys.argv:
        gpu('EXP03-Speed/planes.cu','build/planes/kernels.dll')
    rules=Path('build/compile.ninja').read_text().splitlines()
    objects=next(s for s in rules if s.startswith('build build/candidate.dll:')).split(': dll ')[1].split()
    overlay=rules[:next(i for i,s in enumerate(rules) if s.startswith('build '))]
    for name in ['bridge','SPECK_FLT','SPECK3D_INT_ENC','SPECK_INT']:
        (d/(name+'.cpp')).write_text(patch(name))
        out=f'{d.as_posix()}/{name}.o'
        objects[objects.index('build/mod/'+name+'.o')]=out
        overlay.extend([f'build {out}: cc {d.as_posix()}/{name}.cpp','  inc = -Ibuild/mod'])
    overlay.append('build build/planes/codec.dll: dll '+' '.join(objects))
    (d/'overlay.ninja').write_text('\n'.join(overlay)+'\n')
    sp.run(['ninja','-f','build/planes/overlay.ninja','-j','3'],check=True)

if __name__=='__main__':main()
