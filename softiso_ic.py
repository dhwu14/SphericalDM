#!/usr/bin/env python3
"""Generate equal-mass NFW ICs using the supplied isolated_halo_v2_1 sampler.
DMO only; HDF5 writer independent of snap_utils.
"""
import argparse, hashlib, json, math, os, tempfile
from pathlib import Path
import h5py
import numpy as np
from isolated_halo_v2_1 import BaseICs
from halo_parameters import HALOS, params, G

HERE=Path(__file__).resolve().parent

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class NFWICs(BaseICs):
    def __init__(self, mass, c, h0, n, eps_ic, seed, ngrid, rmin, rmax_factor, profile_max_factor):
        self.rvir=(G*mass/(100*(h0/1000)**2))**(1/3)
        self.rs=self.rvir/c
        self.rhos=mass/(4*np.pi*self.rs**3*(np.log1p(c)-c/(1+c)))
        self.c=c
        self.ed=1-(1+3*c)/(1+c)
        super().__init__(r_bin_min=min(1e-5*self.rs,rmin/10),r_bin_max=profile_max_factor*self.rvir,N_bins=ngrid,
            r_sample_min=rmin,r_sample_max=rmax_factor*self.rvir,N200=n,r200=self.rvir,
            epsilon=eps_ic,seed=seed)
        # The supplied API specifies N200. Override the resulting total count
        # BEFORE drawing positions/velocities, so --n means total, as in DGDM.
        self.N_part=n
    def _get_rho_bins(self,r):
        r=np.asarray(r,dtype=float); x=r/self.rs
        # Evaluate only the relevant branch to avoid unnecessary exponentials.
        ans=np.empty_like(r); inner=r<=self.rvir
        ans[inner]=self.rhos/(x[inner]*(1+x[inner])**2)
        y=r[~inner]/self.rvir
        ans[~inner]=self.rhos/(self.c*(1+self.c)**2)*y**self.ed*np.exp(1-y)
        return ans

def generate(cache, *, mass,c,h0,n=1000000,eps_ic=0.,seed=42,ngrid=10000,rmin=None,rmax_factor=3.,profile_max_factor=30.):
    if not all(np.isfinite([mass,c,h0])) or min(mass,c,h0)<=0:
        raise ValueError("Invalid halo parameters")
    if rmin is None:
        rmin=1e-4*(G*mass/(100*(h0/1000)**2))**(1/3)/c
    if not all(np.isfinite([mass,c,h0,eps_ic,rmin,rmax_factor,profile_max_factor])) or min(mass,c,h0,rmin)<=0 or eps_ic<0 or not 200<=n<2**31 or ngrid<256 or not 0<rmax_factor<profile_max_factor/1.05:
        raise ValueError('Invalid IC parameters')
    rvir=(G*mass/(100*(h0/1000)**2))**(1/3)
    if not rmin<rvir: raise ValueError('rmin must be below r200')
    spec=dict(M200=float(mass),c=float(c),H0=float(h0),n=int(n),eps_ic_kpc=float(eps_ic),seed=int(seed),ngrid=int(ngrid),rmin_kpc=float(rmin),rbin_min_kpc=float(min(1e-5*rvir/c,rmin/10)),rmax_factor=float(rmax_factor),profile_max_factor=float(profile_max_factor),generator_sha256=digest(HERE/'isolated_halo_v2_1.py'),adapter_sha256=digest(__file__))
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:24]
    cache=Path(cache).resolve();cache.mkdir(parents=True,exist_ok=True)
    path=cache/(key+'.hdf5'); audit=cache/(key+'.json')
    if path.exists() and audit.exists():
        with h5py.File(path,'r') as f:
            if f['PartType1/Coordinates'].shape!=(n,3) or f['PartType1/Velocities'].shape!=(n,3):raise ValueError('Invalid cached IC')
        return path,json.loads(audit.read_text())
    ic=NFWICs(mass,c,h0,n,eps_ic,seed,ngrid,rmin,rmax_factor,profile_max_factor)
    pm,x,y,z,vx,vy,vz=ic.generate_ICs(output=None)
    xyz=np.column_stack((x,y,z));vel=np.column_stack((vx,vy,vz));rr=np.linalg.norm(xyz,axis=1)
    total=float(pm*n*1e10); m200_sample=float(pm*1e10*np.count_nonzero(rr<ic.rvir))
    info=dict(spec,r200_kpc=ic.rvir,rs_kpc=ic.rs,rho_s=ic.rhos,particle_mass_msun=float(pm*1e10),total_mass_msun=total,sampled_M200_msun=m200_sample,M200_ratio=m200_sample/mass,df_validation=ic.eddington_validation,sampled_rmax_kpc=float(rr.max()),generator_G=ic.G)
    fd,tmp=tempfile.mkstemp(dir=cache,suffix='.hdf5.tmp');os.close(fd)
    try:
        with h5py.File(tmp,'w') as f:
            h=f.create_group('Header'); counts=np.array([0,n,0,0,0,0],dtype=np.uint32)
            for k in ['NumPart_ThisFile','NumPart_Total']:h.attrs[k]=counts
            h.attrs['NumPart_Total_HighWord']=np.zeros(6,dtype=np.uint32)
            h.attrs['MassTable']=np.array([0,pm,0,0,0,0],dtype=float);h.attrs['NumFilesPerSnapshot']=1;h.attrs['Time']=0.;h.attrs['BoxSize']=0.
            p=f.create_group('PartType1');p.create_dataset('Coordinates',data=xyz);p.create_dataset('Velocities',data=vel);p.create_dataset('ParticleIDs',data=np.arange(1,n+1,dtype=np.uint64))
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
    fd,tmp=tempfile.mkstemp(dir=cache,suffix='.json.tmp')
    with os.fdopen(fd,'w') as f:json.dump(info,f,indent=2)
    os.replace(tmp,audit)
    return path,info

def config_entry(path,info,mesh):
    return dict(hdf5=str(path),length_unit_kpc=1.,velocity_unit_kms=1.,mass_unit_msun=1e10,center=[0.,0.,0.],eps_kpc=mesh,M200=info['M200'],c=info['c'],H0=info['H0'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--galaxies',nargs='+',choices=list(HALOS),required=True);p.add_argument('--halo-config',type=Path);p.add_argument('--n',type=int,default=1000000);p.add_argument('--eps-ic',type=float,default=0.);p.add_argument('--mesh',type=float,default=.005);p.add_argument('--ngrid',type=int,default=10000);p.add_argument('--rmin',type=float,default=None,help='minimum sampling radius in kpc; default 1e-4 rs');p.add_argument('--rmax-factor',type=float,default=3.);p.add_argument('--profile-max-factor',type=float,default=30.);p.add_argument('--seed',type=int,default=42);p.add_argument('--cache',type=Path,default=Path('softiso_cache'));p.add_argument('--out',type=Path,required=True);a=p.parse_args();over=json.loads(a.halo_config.read_text()) if a.halo_config else {};cfg={}
    if a.mesh<=0: p.error('mesh must be positive')
    for g in a.galaxies:
        m,c,h=params(g); z=over.get(g,{})
        path,info=generate(a.cache,mass=z.get('M200',m),c=z.get('c',c),h0=z.get('H0',h),n=a.n,eps_ic=a.eps_ic,seed=a.seed,ngrid=a.ngrid,rmin=a.rmin,rmax_factor=a.rmax_factor,profile_max_factor=a.profile_max_factor)
        cfg[g]=config_entry(path,info,a.mesh);print(g,json.dumps(info,indent=2),flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(cfg,indent=2)+'\n');print('Wrote',a.out)
if __name__=='__main__':main()
