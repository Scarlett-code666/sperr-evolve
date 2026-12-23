"""Rebuild pristine and research DLLs with identical options. Run from this directory."""
from pathlib import Path as P
import os, sys, subprocess as sp, shutil, hashlib, json
def write(p,s):
    p=P(p)
    if not p.exists() or p.read_text(encoding='utf8')!=s: p.write_text(s,encoding='utf8')
def digest(p): return hashlib.sha256(P(p).read_bytes()).hexdigest()
def gpu(source='EXP03-Speed/wave.cu',output='build/wave.dll'):
    P('build').mkdir(exist_ok=True)
    root=P(os.getenv('SPERR_TOOLS','../EXP07_RTX5060_ZFP/EXP07/.tools'))
    vc=next((root/'vs/VC/Tools/MSVC').glob('14.*'))
    sdk=root/'sdk/Windows Kits/10'
    ver=next((sdk/'Include').glob('10.*')).name
    env=os.environ.copy()
    env['TEMP']=env['TMP']=str(P('build').resolve())
    bindir=vc/'bin/Hostx64/x64'
    env['PATH']=str(bindir.resolve())+';'+str((root/'cuda/bin').resolve())+';'+env['PATH']
    env['INCLUDE']=';'.join(str(p.resolve()) for p in [vc/'include',*[sdk/'Include'/ver/x for x in ['ucrt','um','shared']]])
    env['LIB']=';'.join(str(p.resolve()) for p in [vc/'lib/x64',*[sdk/'Lib'/ver/x/'x64' for x in ['ucrt','um']]])
    sp.run([str(root/'cuda/bin/nvcc.exe'),'--use-local-env','--shared',
            '-arch=sm_120','-O3','--fmad=false','-std=c++17','-Xcompiler=/utf-8',
            source,'-o',output],check=True,env=env)
def build(stock_only=False):
    src=P('upstream/src')
    (P('build')/'mod').mkdir(parents=True,exist_ok=True)
    config=(P('upstream/SperrConfig.h.in').read_text().replace('@SPERR_VERSION_MAJOR@','0')
            .replace('@SPERR_VERSION_MINOR@','8').replace('@SPERR_VERSION_PATCH@','5')
            .replace('@GIT_SHA1@','').replace('@GIT_BRANCH@','').replace('#cmakedefine USE_OMP','#define USE_OMP'))
    write('build/SperrConfig.h',config)
    if not stock_only:
        from instrument import generate
        generate(write)
    ninja="""rule cc
  command = g++ -O3 -DNDEBUG -std=c++20 -msse4.2 -mstackrealign -ffp-contract=off -fopenmp -Ibuild $inc -Iupstream/include -I. -MMD -MF $out.d -c $in -o $out
  depfile = $out.d
  deps = gcc
rule dll
  command = g++ -shared -Wl,--export-all-symbols -fopenmp $in -o $out
"""
    for version in ['stock'] if stock_only else ['stock','candidate']:
        objs=[]
        for f in sorted(src.glob('*.cpp'))+[P('benchmark/bridge.cpp')]:
            alt=P('build/mod')/f.name
            use=version=='candidate'
            obj='build/'+('mod/' if use else '')+f.stem+'.o'
            if version=='stock' or use: ninja+=f"build {obj}: cc {alt.as_posix() if use and alt.exists() else f.as_posix()}\n  inc = {'-Ibuild/mod' if use else ''}\n"
            objs.append(obj)
        ninja+=f"build build/{version}.dll: dll {' '.join(objs)}\n"
    write('build/compile.ninja',ninja)
    sp.run(['ninja','-f','build/compile.ninja','-j','8'],check=True)
    write('build/provenance.json',json.dumps({'compiler':sp.check_output(['g++','--version'],text=True).splitlines()[0],
        'hashes':{str(p):digest(p) for p in [*src.glob('*.cpp'),*P('upstream/include').glob('*.h'),*P('build').glob('*.dll'),P('build/compile.ninja')]}},indent=2))
if __name__=='__main__':
    if '--gpu' in sys.argv: gpu()
    if '--gpu-only' not in sys.argv: build('--stock' in sys.argv)
