"""Small checked overlays on the pinned tree, never edit upstream."""
from pathlib import Path as P
def swap(src,old,new,count=1):
    if src.count(old)<count: raise ValueError(old)
    return src.replace(old,new,count)
def generate(write):
    def read(name): return '#include "benchmark/lab.h"\n'+P('upstream/src/'+name+'.cpp').read_text()
    def save(name,s): write('build/mod/'+name+'.cpp',s)
    src=read('CDF97')
    for inv,name in enumerate(['dwt','idwt']):
        key='void sperr::CDF97::'+name+'3d()\n{\n  auto dyadic = sperr::can_use_dyadic(m_dims);'
        src=swap(src,key,key+'''
  if(lab::has(lab::GPU)){
    int xy=dyadic?*dyadic:sperr::num_of_xforms(std::min(m_dims[0],m_dims[1]));
    int z=dyadic?*dyadic:sperr::num_of_xforms(m_dims[2]);
    lab::device(m_data_buf,m_dims,xy,z,dyadic.has_value(),'''+str(inv)+''',
        {ALPHA,BETA,GAMMA,DELTA,EPSILON,INV_EPSILON});
    return;
  }''')
    src=swap(src,'x += 8) {','x += lab::has(lab::STRIPE)?lab::width:8) {',2)
    src=swap(src,'std::min(size_t{8}, len_xyz[0] - x);',
       'std::min(size_t(lab::has(lab::STRIPE)?lab::width:8), len_xyz[0] - x);',2)
    src=swap(src,'auto max_slice = std::max','auto max_slice = std::max',2)
    src=swap(src,'if (max_slice > m_slice_buf.size())','max_slice=std::max(max_slice,size_t(lab::width)*dims[2]);\n  if (max_slice > m_slice_buf.size())',2)
    save('CDF97',src)
    src=read('SPECK3D_INT_ENC')
    src=swap(src,'void sperr::SPECK3D_INT_ENC<T>::m_process_S','void sperr::SPECK3D_INT_ENC<T>::m_process_S')
    src=swap(src,'morton_offset += set.num_elem();\n    }\n  }','morton_offset += set.num_elem();\n    }\n  }\n  lab::tree.build(m_morton_buf);')
    start=src.index('    auto first = m_morton_buf.begin()')
    end=src.index('    m_bit_buffer.wbit(is_sig);',start)
    src=src[:start]+'''    is_sig=lab::tree.test(m_morton_buf,set.morton_idx,set.num_elem(),m_morton_threshold);
'''+src[end:]
    save('SPECK3D_INT_ENC','#include "EXP03-Speed/index.h"\n'+src)
    src=read('SPECK_FLT')
    src=swap(src,'m_condi_bitstream = m_conditioner.condition(m_vals_d, m_dims);','{ lab::Watch t(0); m_condi_bitstream = m_conditioner.condition(m_vals_d, m_dims); }')
    src=swap(src,'m_wavelet_xform();','{ lab::Watch t(1); m_wavelet_xform(); }')
    src=swap(src,'m_q = m_estimate_q(param_q, high_prec);','''{
    lab::Watch t(2);
    m_q=m_estimate_q(param_q,high_prec);
    if(m_mode==CompMode::PSNR && lab::has(lab::GLOBAL)){
      // Synthesize the quantization residual instead of estimating spatial
      // distortion by assuming that the biorthogonal transform is orthogonal.
      double q=lab::target*std::sqrt(12.);
      if(lab::has(lab::SYNTH)){
        auto residual=m_vals_d;
        for(auto& c:residual) c-=q*std::nearbyint(c/q);
        sperr::CDF97 synth;
        synth.take_data(std::move(residual),m_dims);
        synth.idwt3d();
        double sse=0;
        for(auto v:synth.view_data()) sse+=v*v;
        if(sse>0) q*=std::clamp(lab::target/std::sqrt(sse/total_vals),.7,1.8);
      }
      m_q=q;
    }
    if(m_mode==CompMode::PSNR && lab::has(lab::DEAD|lab::BAND|lab::RDO))
       lab::optimize(m_vals_d,m_dims,m_q);
  }''')
    src=swap(src,'auto rtn = m_midtread_quantize();','auto rtn = [&]{lab::Watch t(3);return m_midtread_quantize();}();')
    for j in ['i + j','i']:
        k='auto ll = std::llrint(vals_d['+j+'] * inv);'
        src=swap(src,k,'double value=vals_d['+j+']*inv;\n          auto ll=lab::has(lab::ROUND)?static_cast<long long>(std::nearbyint(value)):std::llrint(value);')
    for t,k in [(6,'encoder->encode();'),(7,'decoder->decode();'),(8,'  // Step 2: Inverse quantization\n  m_midtread_inv_quantize();'),(9,'m_inverse_wavelet_xform(multi_res);')]:
        src=swap(src,k,'{ lab::Watch t('+str(t)+'); '+k+' }')
    save('SPECK_FLT','#include "EXP01-PSNR/quant.h"\n'+src)
    src=read('SPERR3D_OMP_C')
    src=swap(src,'auto chunk = m_gather_chunk<T>(buf, m_dims, chunk_idx[i]);',
        'auto chunk = [&]{lab::Watch t(10);return m_gather_chunk<T>(buf,m_dims,chunk_idx[i]);}();')
    src=swap(src,'compressor->append_encoded_bitstream(m_encoded_streams[i]);','''{lab::Watch t(11); compressor->append_encoded_bitstream(m_encoded_streams[i]);}
    if(lab::has(lab::REUSE)) recycled=compressor->release_decoded_data();''')
    src=swap(src,'auto chunk_buf = vecd_type();','auto chunk_buf = lab::has(lab::REUSE)?std::move(recycled):vecd_type();')
    save('SPERR3D_OMP_C','#include <vector>\nstatic thread_local std::vector<double> recycled;\n'+src)
    src=read('SPECK_INT')
    for i,k in [(4,'m_sorting_pass();'),(5,'m_refinement_pass_encode();'),(15,'m_refinement_pass_decode();')]:
        src=swap(src,k,'{lab::Watch t('+str(i)+'); '+k+'}')
    src=swap(src,'if (m_avail_bits == m_total_bits)\n    assert(m_bit_buffer.rtell()', '''if(lab::shrink && m_avail_bits<m_total_bits && m_threshold>1){
    for(auto& x:m_coeff_buf) if(x>0) x-=std::min(x,uint_type(lab::shrink*double(m_threshold)));
  }
  if (m_avail_bits == m_total_bits)
    assert(m_bit_buffer.rtell()''')
    src=swap(src,'auto value = m_LSP_mask.rlong(i);','''auto value = m_LSP_mask.rlong(i);
    if(lab::has(lab::PACK) && value){
      uint64_t bits=0; unsigned count=0;
      while(value){
        auto j=std::countr_zero(value);
        bool on=m_coeff_buf[i+j]>=m_threshold;
        m_coeff_buf[i+j]-=tmp1[on];
        bits|=uint64_t(on)<<count++;
        value&=value-1;
      }
      m_bit_buffer.wbatch(bits,count);
      continue;
    }''')
    save('SPECK_INT',src)
    for h in P('upstream/include').glob('*.h'):
        s=h.read_text()
        if h.name=='Bitstream.h':
            s=swap(s,'void wbit(bool bit);','''void wbit(bool bit);
  void wbatch(uint64_t bits,unsigned count){
    unsigned space=64-m_bits;
    if(count<space){m_buffer|=bits<<m_bits; m_bits+=count; return;}
    m_buffer|=bits<<m_bits;
    m_bits=63;
    wbit(false);
    if(count>space){m_buffer=bits>>space; m_bits=count-space;}
  }''')
        write('build/mod/'+h.name,s)
    save('bridge',P('benchmark/bridge.cpp').read_text()+'''
#include "benchmark/lab.h"
extern "C" void configure(int mask,int tile,int width,int group,double a,double b,double target,double shrink,lab::Kernel kernel){
 lab::mask=mask; lab::tile=tile; lab::width=width; lab::group=group; lab::strength=a;
 lab::context=b; lab::target=target; lab::shrink=shrink; lab::kernel=kernel;
 lab::gpu_error=0;
 for(auto& v:lab::ticks) v=0;
}
extern "C" int profile(double* p){
 for(auto& t:lab::ticks) *p++=t.load()*1.e-9;
 return lab::gpu_error.load();
}
''')
