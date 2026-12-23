"""Build a shared device workspace for DWT, quantization and SPECK."""
from pathlib import Path
from build_planes import change
from build import gpu

def main():
    d=Path('build/planes')
    d.mkdir(parents=True,exist_ok=True)
    wave=Path('EXP03-Speed/wave.cu').read_text()
    planes=Path('EXP03-Speed/planes.cu').read_text()
    # The C++ encoder calls both interfaces on the same OMP worker. In
    # fixed rate mode no host operation consumes the transformed doubles.
    wave=change(wave,'struct Device {','''static thread_local double* transformed=nullptr;
static thread_local size_t length=0;
static int mode=0;
extern "C" __declspec(dllexport) void set_mode(int m){mode=m;}
struct Device {''')
    wave=change(wave,'  static thread_local Device dev;','''  static thread_local Device dev;
  transformed=nullptr;
  length=0;''')
    wave=change(wave,'  CHECK(cudaMemcpy(host,dev.buf,bytes,cudaMemcpyDeviceToHost));','''
  if(inv || mode!=1 || Z==1) CHECK(cudaMemcpy(host,dev.buf,bytes,cudaMemcpyDeviceToHost));
  if(!inv){transformed=dev.buf;length=bytes;}''')
    planes=change(planes,'''    GPU(w.input.reserve(size_t(n)*8));
    GPU(cudaMemcpy(w.input.ptr,input,size_t(n)*8,cudaMemcpyHostToDevice));''',
                  '''    if(!transformed || length!=size_t(n)*8)return -8;''')
    planes=planes.replace('static_cast<double*>(w.input.ptr)','transformed')
    # Callback API for resident encoding is only used after the matching
    # forward transform. A retry at higher precision reuses that buffer.
    src=d/'resident.cu'
    src.write_text(wave+'\n'+planes)
    gpu(str(src),str(d/'resident.dll'))

if __name__=='__main__':main()
