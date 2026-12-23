"""Cache only the stages invariant to the global quantizer step and phase."""
from pathlib import Path
import subprocess
from build_planes import change

def generate(name):
    path=Path("build/v2" if name=="SPECK_FLT" else "build/mod",name+".cpp")
    src='#include "EXP01-PSNR/probe_cache.h"\n'+path.read_text()
    if name=="bridge":
        return src+'''
namespace probes {
std::vector<Entry> entries;
thread_local size_t index=0;
std::atomic<size_t> hits=0;
}
extern "C" size_t begin_volume(size_t chunks){
  size_t old=probes::hits.exchange(0);
  probes::entries.clear();
  probes::entries.resize(chunks);
  return old;
}
'''
    if name=="SPERR3D_OMP_C":
        anchor='    auto chunk = [&]'
        return change(src,anchor,'    probes::index=i;\n'+anchor)
    a=src.index('  // Step 1: data goes through the conditioner')
    b=src.index('  bool high_prec = false;',a)
    # All calls use a global RMSE target or a phase of the same rate source.
    src=src[:a]+'''
  const bool rate=m_mode==CompMode::Rate;
  if(!rate && (m_mode!=CompMode::PSNR || !lab::has(lab::GLOBAL)))return RTNType::Error;
  auto& entry=probes::entries.at(probes::index);
  if(entry.wavelet.empty()){
    m_condi_bitstream=m_conditioner.condition(m_vals_d,m_dims);
    if(m_conditioner.is_constant(m_condi_bitstream[0]))return RTNType::Good;
    entry.condition=m_condi_bitstream;
    m_cdf.take_data(std::move(m_vals_d),m_dims);
    m_wavelet_xform();
    m_vals_d=m_cdf.release_data();
    entry.wavelet=m_vals_d;
    if(rate)for(double v:m_vals_d)entry.max_abs=std::max(entry.max_abs,std::abs(v));
  }else{
    ++probes::hits;
    m_vals_d=entry.wavelet;
    m_condi_bitstream=entry.condition;
  }
  const auto param_q=entry.max_abs;
'''+src[b:]
    return change(src,'m_q=m_estimate_q(param_q,high_prec);','if(rate)m_q=m_estimate_q(param_q,high_prec);')

def main():
    d=Path("build/probes")
    d.mkdir(exist_ok=True)
    rules=Path('build/compile.ninja').read_text().splitlines()
    objects=next(s for s in rules if s.startswith('build build/candidate.dll:')).split(': dll ')[1].split()
    overlay=rules[:next(i for i,s in enumerate(rules) if s.startswith('build '))]
    objects[objects.index('build/mod/CDF97.o')]='build/v2/CDF97.o'
    for name in ['bridge','SPECK_FLT','SPERR3D_OMP_C']:
        (d/(name+'.cpp')).write_text(generate(name))
        out=f'{d.as_posix()}/{name}.o'
        objects[objects.index('build/mod/'+name+'.o')]=out
        overlay.extend([f'build {out}: cc {d.as_posix()}/{name}.cpp','  inc = -Ibuild/mod'])
    overlay.append('build build/probes/codec.dll: dll '+' '.join(objects))
    (d/'overlay.ninja').write_text('\n'.join(overlay)+'\n')
    subprocess.run(['ninja','-f','build/probes/overlay.ninja','-j','3'],check=True)

if __name__=='__main__':main()
