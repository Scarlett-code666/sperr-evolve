"""Link only the new floating-point encoder overlay. Do not rebuild frozen DLLs."""
from pathlib import Path
import hashlib, subprocess, json

def build():
    d=Path('build/v2')
    d.mkdir(exist_ok=True)
    src=Path('build/mod/SPECK_FLT.cpp').read_text()
    marker='m_q=m_estimate_q(param_q,high_prec);'
    assert src.count(marker)==1
    # In rate mode change the alignment of the terminal bit plane while
    # keeping the maximum quantized integer within the upstream range.
    src=src.replace(marker,marker+'''
    if(m_mode==CompMode::Rate && lab::has(4096))
      m_q*=std::exp2(lab::strength);
    ''')
    marker='lab::optimize(m_vals_d,m_dims,m_q);'
    assert src.count(marker)==1
    src=src.replace(marker,marker+'''
      if(m_mode==CompMode::PSNR && lab::has(8192))
        lab::feedback(m_vals_d,m_dims,m_q);
      else if(m_mode==CompMode::PSNR && lab::has(2048))
        lab::neighborhood(m_vals_d,m_dims,m_q);
    ''')
    source=d/'SPECK_FLT.cpp'
    source.write_text('#include "EXP01-PSNR/neighborhood.h"\n'+src)
    rules=Path('build/compile.ninja').read_text().splitlines()
    compile_cmd=next(s for s in rules if 'command = g++ -O3' in s).split(' = ')[1].split(' -MMD')[0]
    objs=next(s for s in rules if s.startswith('build build/candidate.dll:')).split(': dll ')[1].split()
    objs[objs.index('build/mod/SPECK_FLT.o')]='build/v2/SPECK_FLT.o'
    wave=d/'CDF97.cpp'
    wave_src=Path('build/mod/CDF97.cpp').read_text()
    idx=wave_src.index('{',wave_src.index('void sperr::CDF97::QccWAVCDF97AnalysisSymmetric('))+1
    wave.write_text('#include "EXP01-PSNR/neighborhood.h"\n'+wave_src[:idx]+'\n#include "EXP01-PSNR/adjoint.inc"\n'+wave_src[idx:]+'''
extern "C" void check_transform(double* buf,size_t x,size_t y,size_t z,int transpose){
  sperr::CDF97 op;
  op.copy_data(buf,x*y*z,{x,y,z});
  if(transpose){lab::transpose_synthesis=true;op.dwt3d();lab::transpose_synthesis=false;}
  else op.idwt3d();
  std::copy_n(op.view_data().data(),x*y*z,buf);
}
''')
    objs[objs.index('build/mod/CDF97.o')]='build/v2/CDF97.o'
    for file in (source,wave):
        subprocess.run(compile_cmd.replace('$inc','-Ibuild/mod').split()+['-c',str(file),'-o',str(file.with_suffix('.o'))],check=True)
    lib=d/'research.dll'
    subprocess.run(['g++','-shared','-Wl,--export-all-symbols','-fopenmp',*objs,'-o',str(lib)],check=True)
    paths=[source,wave,lib,Path('EXP01-PSNR/neighborhood.h'),Path('EXP01-PSNR/adjoint.inc'),Path('build/stock.dll')]
    (d/'hashes.json').write_text(json.dumps({p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}))

if __name__=='__main__':build()
