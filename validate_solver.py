#!/usr/bin/env python3
"""Reproduce the short same-IC performance and conservation checks; no previous results used."""
import argparse, json, os, struct, subprocess, time
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import h5py
from softiso_ic import generate
P=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('validation_local'));p.add_argument('--n',type=int,default=100000);p.add_argument('--duration',type=float,default=.1);a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    n=a.n;mass=1.1e10;c=18.;h0=70.
    hp,info=generate(out/'ics',mass=mass,c=c,h0=h0,n=n,seed=42,ngrid=10000)
    ic=out/'ic.bin'
    with h5py.File(hp) as f,ic.open('wb') as o:
        g=f['PartType1'];o.write(struct.pack('<Qd',n,info['total_mass_msun']));np.column_stack((g['Coordinates'][:],g['Velocities'][:])).astype('<f8').tofile(o)
    cc=os.environ.get('CC','cc');flags=['-O3','-std=c11','-ffp-contract=off']
    exe={}
    for name,source,extra in [('reference','SphericalDM.c',['-DDGDM_REFERENCE_FORCE']),('optimized','SphericalDM.c',[])]:
        exe[name]=out/name;subprocess.run([cc,*flags,*extra,str(P/source),'-lm','-o',str(exe[name])],check=True)
    args=['--n',str(n),'--mass',str(mass),'--c',str(c),'--h0',str(h0),'--eps','.005','--bins','2048','--dt','.001','--start','1.16','--end',str(1.16+a.duration),'--t0','13.7','--v0','40','--tau',str(47.95*1.0581349407272),'--clock','trigger','--seed','1','--average','0','--ic',str(ic),'--pairing','random','--shell-width-kpc','.04','--save-radial','1']
    results={}
    for name,key,mode in [('reference_central','reference','central'),('optimized_central','optimized','central'),('reference_isotropic','reference','isotropic'),('optimized_isotropic','optimized','isotropic')]:
        cmd=[str(exe[key]),*args,'--out',str(out/name)];cmd+=['--kick-direction',mode] if mode else []
        t=time.monotonic()
        with (out/(name+'.log')).open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
        results[name]={'wall_seconds':time.monotonic()-t}
        for line in (out/(name+'.log')).read_text().splitlines():
            if line.startswith(('recoil_pairing=','recoil_direction=')):results[name].update(dict(x.split('=',1) for x in line.split()))
    for a1,b1 in [('reference_central','optimized_central'),('reference_isotropic','optimized_isotropic')]:
        for suffix in ('final_radial.bin','profile.csv','diagnostics.csv'):
            if (out/(a1+'_'+suffix)).read_bytes()!=(out/(b1+'_'+suffix)).read_bytes():raise RuntimeError(f'{a1} vs {b1}: {suffix} differs')
    z=results['optimized_central'];assert max(float(z['max_relative_dp']),float(z['max_relative_dj']))<1e-9
    (out/'results.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results,indent=2));print('Both same-physics comparisons byte-identical; central recoil audit passed.')
if __name__=='__main__':main()
