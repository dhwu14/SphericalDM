#!/usr/bin/env python3
"""Stream an isolated equal-mass AREPO/Gadget HDF5 IC or snapshot; audit and optionally export physical phase space."""
import argparse, json, os, struct, tempfile
from pathlib import Path
import h5py
import numpy as np
G=4.30091e-6

def f_nfw(x):
    return np.log1p(x)-x/(1+x)

def fit_nfw(edges, counts, mp, r200, eps):
    from scipy.optimize import least_squares
    lo,hi=edges[:-1],edges[1:]
    mask=(lo>=2.8*eps)&(hi<=r200)&(lo>0)
    k=counts[mask].astype(float)
    if len(k)<4 or k.sum()<100: return None
    def residual(z):
        rs,rho=np.exp(z)
        mu=np.maximum(4*np.pi*rho*rs**3*(f_nfw(hi[mask]/rs)-f_nfw(lo[mask]/rs))/mp,1e-30)
        term=mu-k; pos=k>0; term[pos]+=k[pos]*np.log(k[pos]/mu[pos])
        return np.sign(mu-k)*np.sqrt(2*np.maximum(term,0))
    res=least_squares(residual,np.log([r200/13.0845132625396,1.1004563926412389e7]),bounds=(np.log([eps/100,1e-6]),np.log([r200*1e3,1e15])))
    rs,rho=np.exp(res.x)
    return dict(rs_kpc=float(rs),rho_s_Msun_kpc3=float(rho),c_at_reference_r200=float(r200/rs),M_at_reference_r200_Msun=float(4*np.pi*rho*rs**3*f_nfw(r200/rs)),central_r_rho_Msun_kpc2=float(rs*rho),poisson_deviance=float(np.sum(res.fun**2)),success=bool(res.success))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('hdf5',type=Path);p.add_argument('out',type=Path,nargs='?',help='binary path; omit for audit only')
    p.add_argument('--audit-prefix',type=Path);p.add_argument('--sample',type=int,help='random independent tracers; default all')
    p.add_argument('--representatives',type=int,help='alias for --sample (old interface)');p.add_argument('--type',type=int,default=1)
    p.add_argument('--length-unit-kpc',type=float,required=True);p.add_argument('--velocity-unit-kms',type=float,required=True);p.add_argument('--mass-unit-msun',type=float,required=True)
    p.add_argument('--center',nargs=3,type=float,default=[0,0,0],help='native units; default origin');p.add_argument('--bulk',nargs=3,type=float,default=[0,0,0]);p.add_argument('--periodic',action='store_true',help='minimum-image wrapping about specified center')
    p.add_argument('--radii',type=Path,help='optional one-column radii file in physical kpc for exact circular velocities');p.add_argument('--r200',type=float,default=45.532117491769334);p.add_argument('--reference-mass',type=float,default=1e10);p.add_argument('--eps',type=float,default=.041);p.add_argument('--seed',type=int,default=42);p.add_argument('--chunk',type=int,default=250000)
    a=p.parse_args(); prefix=a.audit_prefix or (a.out.with_suffix('') if a.out else a.hdf5.with_suffix(''));prefix.parent.mkdir(parents=True,exist_ok=True)
    if not all(np.isfinite(z) and z>0 for z in [a.length_unit_kpc,a.velocity_unit_kms,a.mass_unit_msun,a.r200,a.reference_mass,a.eps,a.chunk]):p.error('units, scales and chunk size must be positive')
    if a.sample is not None and a.representatives is not None:p.error('choose one sample option')
    if not np.isfinite(a.center+a.bulk).all():p.error('invalid center or bulk')
    # Include both original figure grid and exact reference r200 in audit; also extend to 3*r200.
    fig_edges=.06*np.exp(np.log(150/.06)*np.arange(81)/80)
    edges=np.unique(np.r_[0,fig_edges,a.r200,3*a.r200,max(150,3*a.r200)+1e-7])
    raw=np.zeros(len(edges)-1,dtype=np.int64); selected=raw.copy(); rng=np.random.default_rng(a.seed)
    requested_r=None
    if a.radii:
        vals=np.atleast_1d(np.genfromtxt(a.radii,delimiter=',',comments='#'))
        if vals.ndim!=1:raise ValueError('radii must be one column')
        requested_r=np.unique(vals[np.isfinite(vals)])
        if not len(requested_r) or np.any(requested_r<=0):raise ValueError('radii must be positive')
        counts_r=np.zeros(len(requested_r),dtype=np.int64);selected_r=counts_r.copy()
    tmp=None
    try:
      with h5py.File(a.hdf5,'r') as f:
        hdr=f['Header'].attrs; g=f[f'PartType{a.type}']; n=len(g['Coordinates'])
        if int(hdr.get('NumFilesPerSnapshot',1))!=1:raise ValueError('multi-file snapshot unsupported; provide a single consolidated file')
        if n<1 or g['Coordinates'].shape!=(n,3) or g['Velocities'].shape!=(n,3):raise ValueError('invalid coordinate/velocity shape')
        if 'NumPart_ThisFile' in hdr and int(hdr['NumPart_ThisFile'][a.type])!=n:raise ValueError('header particle count differs from dataset')
        requested=a.sample if a.sample is not None else a.representatives
        k=n if requested is None else requested
        if not 1<=k<=n:raise ValueError(f'sample must lie in [1,{n}]')
        if 'Masses' in g:
            if g['Masses'].shape!=(n,):raise ValueError('Masses must be a 1D array')
            m=float(g['Masses'][0]);mass_source='Masses'
        else:m=float(hdr['MassTable'][a.type]);mass_source='Header/MassTable'
        mp=m*a.mass_unit_msun; total=n*mp
        if not np.isfinite(total) or mp<=0:raise ValueError('invalid particle mass')
        box=float(hdr.get('BoxSize',0));
        if a.periodic and box<=0:raise ValueError('periodic mode needs positive Header/BoxSize')
        if a.out:
            a.out.parent.mkdir(parents=True,exist_ok=True);tmp=tempfile.NamedTemporaryFile(dir=a.out.parent,delete=False)
            tmp.write(struct.pack('<Qd',k,total))
        remaining=n; need=k; sumx=np.zeros(3);sumv=np.zeros(3); sumv2=0.; maxr=0.; n200=s200=0; minr=np.inf
        for i in range(0,n,a.chunk):
            j=min(n,i+a.chunk); size=j-i
            x=np.asarray(g['Coordinates'][i:j],dtype=float)-a.center
            if a.periodic:x-=box*np.rint(x/box)
            x*=a.length_unit_kpc; v=(np.asarray(g['Velocities'][i:j],dtype=float)-a.bulk)*a.velocity_unit_kms
            if not np.isfinite(x).all() or not np.isfinite(v).all():raise ValueError('nonfinite phase-space data')
            if 'Masses' in g and not np.allclose(g['Masses'][i:j],m,rtol=1e-7,atol=0):raise ValueError('unequal masses not supported by this C solver')
            r=np.linalg.norm(x,axis=1);raw+=np.histogram(r,edges)[0];n200+=int(np.count_nonzero(r<a.r200));sumx+=x.sum(0);sumv+=v.sum(0);sumv2+=float(np.sum(v*v));maxr=max(maxr,float(r.max()));minr=min(minr,float(r.min()))
            take=size if need==remaining else int(rng.hypergeometric(size,remaining-size,need)) if need else 0
            ix=slice(None) if take==size else np.sort(rng.choice(size,take,replace=False));rr=r[ix];selected+=np.histogram(rr,edges)[0];s200+=int(np.count_nonzero(rr<a.r200))
            if tmp is not None:tmp.write(np.column_stack([x[ix],v[ix]]).astype('<f8',copy=False).tobytes())
            if requested_r is not None:
                counts_r+=np.bincount(np.searchsorted(requested_r,r,side='right'),minlength=len(requested_r)+1)[:-1]
                selected_r+=np.bincount(np.searchsorted(requested_r,rr,side='right'),minlength=len(requested_r)+1)[:-1]
            remaining-=size;need-=take
        assert need==0
        meta=dict(source=str(a.hdf5.resolve()),particle_type=a.type,N_total=n,N200=n200,N_selected=k,N200_selected=s200,original_mass_per_particle_Msun=mp,selected_mass_per_trajectory_Msun=total/k,total_mass_Msun=total,M200_measured_Msun=n200*mp,M200_selected_Msun=s200*total/k,reference_mass_Msun=a.reference_mass,r200_reference_kpc=a.r200,eps_kpc=a.eps,center_native=a.center,bulk_native=a.bulk,box_size_native=box,periodic=a.periodic,mass_source=mass_source,units=dict(length_kpc=a.length_unit_kpc,velocity_kms=a.velocity_unit_kms,mass_Msun=a.mass_unit_msun),mean_position_kpc=(sumx/n).tolist(),mean_velocity_kms=(sumv/n).tolist(),rms_speed_kms=float(np.sqrt(sumv2/n)),max_radius_kpc=maxr,min_radius_kpc=minr,seed=a.seed,unbinned_particles=int(n-raw.sum()),selected_unbinned_particles=int(k-selected.sum()),header_time=float(hdr.get('Time',0)))
      meta['nfw_fit']=fit_nfw(edges,raw,mp,a.r200,a.eps)
      if tmp is not None:
          tmp.close();os.replace(tmp.name,a.out);tmp=None
      vol=4*np.pi/3*np.diff(edges**3); mid=np.sqrt(edges[:-1]*edges[1:]);mid[0]=.5*edges[1]
      mass=raw*mp; smass=selected*total/k; cum=np.cumsum(mass); scum=np.cumsum(smass)
      np.savetxt(str(prefix)+'_profile.csv',np.column_stack([edges[:-1],edges[1:],mid,raw,selected,mass,cum,mass/vol,mid*mass/vol,np.sqrt(G*cum/edges[1:]),smass,scum,mid*smass/vol]),delimiter=',',header='r_lo_kpc,r_hi_kpc,r_mid_kpc,N_shell,N_selected_shell,M_shell_Msun,M_enclosed_Msun,rho_Msun_kpc3,r_rho_Msun_kpc2,Vcirc_at_r_hi_kms,M_selected_shell_Msun,M_selected_enclosed_Msun,r_rho_selected_Msun_kpc2',comments='')
      if requested_r is not None:
          m_r=mp*np.cumsum(counts_r); sm_r=total/k*np.cumsum(selected_r)
          np.savetxt(str(prefix)+'_at_radii.csv',np.column_stack([requested_r,np.cumsum(counts_r),m_r,np.sqrt(G*m_r/requested_r),np.cumsum(selected_r),sm_r,np.sqrt(G*sm_r/requested_r)]),delimiter=',',header='r_kpc,N_enclosed,M_enclosed_Msun,Vcirc_kms,N_selected_enclosed,M_selected_enclosed_Msun,Vcirc_selected_kms',comments='')
      Path(str(prefix)+'_audit.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta,indent=2))
      if abs(meta['M200_measured_Msun']/a.reference_mass-1)>.1: print('WARNING: enclosed mass differs from stated reference by >10%; check IC and units/center; not rescaled.')
    finally:
      if tmp is not None:
          tmp.close();os.unlink(tmp.name)
if __name__=='__main__':main()
