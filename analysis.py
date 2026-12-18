"""Exact enclosed-mass scoring of completed DMO simulations. No dynamics here."""
import json, struct
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from halo_parameters import HALOS, G
P=Path(__file__).resolve().parent
H=.5290674703636; TH=13.7; FACTOR=2*H

def load_observations(root, galaxy, mode='mask'):
    root=Path(root)
    if mode=='mask':
        path=root/galaxy/'observed_points_with_fit_mask.csv';d=pd.read_csv(path)
        flags=d['fitted'].astype(str).str.lower().str.strip()
        if not flags.isin(['true','false','1','0','1.0','0.0','yes','no']).all():raise ValueError(f'{path}: invalid fitted flag')
        d=d.loc[flags.isin(['true','1','1.0','yes'])]
    elif mode=='catalogue':path=root/(galaxy+'.csv');d=pd.read_csv(path)
    else:raise ValueError('mode must be mask or catalogue')
    d=d[['r_kpc','v_kms','sigma_kms']].sort_values('r_kpc').reset_index(drop=True).astype(float)
    if len(d)<3 or not np.isfinite(d.to_numpy()).all() or (d.r_kpc<=0).any() or (d.sigma_kms<=0).any():raise ValueError(f'{path}: invalid observations')
    return d

def radial(path):
    path=Path(path)
    with path.open('rb') as f:n,mp=struct.unpack('<Qd',f.read(16))
    if not n or not np.isfinite(mp) or mp<=0 or path.stat().st_size!=16+8*n:raise ValueError(f'Invalid radial binary {path}')
    r=np.memmap(path,mode='r',dtype='<f8',offset=16,shape=(n,))
    if not np.isfinite(r).all() or r[0]<0 or np.any(r[1:]<r[:-1]):raise ValueError(f'Invalid sorted radii {path}')
    return r,mp

def enclosed_stats(path,radii):
    r,mp=radial(path);count=np.searchsorted(r,np.asarray(radii),side='left')
    return count*mp,count,count.astype(float)

def enclosed(path,radii):
    m,n,_=enclosed_stats(path,radii);return m,n

def final_masses(pre,z,r,measurement='final'):
    m,n,eff=enclosed_stats(str(pre)+'_final_radial.bin',r)
    if measurement=='final':return m,n,eff
    if measurement!='average' or not z.get('avg_samples'):raise ValueError('average requested but no average samples saved')
    # Equally spaced exact-mass samples; trapezoidal average, NOT average V.
    ns=z['avg_samples'];samples=[enclosed_stats(str(pre)+f'_avg{i:03d}_radial.bin',r) for i in range(ns)]
    a,b,c=map(np.asarray,zip(*samples));weights=np.ones(ns);weights[[0,-1]]=.5;weights/=weights.sum()
    return weights@a,b.min(0),c.min(0)

def amplitude(v,y,s):
    v,y,s=map(np.asarray,(v,y,s));w=1/s**2;den=np.sum(w*v*v)
    A=max(0.,float(np.sum(w*v*y)/den)) if den>0 else 0.
    return A,float(np.sum(((A*v-y)/s)**2))

def f_nfw(x):
    x=np.asarray(x,dtype=float);z=np.empty_like(x);m=x<1e-3
    u=x[m];z[m]=u*u*(.5+u*(-2/3+u*(.75+u*(-.8+u*5/6))))
    u=x[~m];z[~m]=np.log1p(u)-u/(1+u);return z

def fit_nfw(r,y,s):
    # Shape from positive NFW scale radius; amplitude profiled analytically.
    # Include the rs->infinity (c->0) limit V proportional to sqrt(r).
    r=np.asarray(r);y=np.asarray(y);s=np.asarray(s);pivot=np.median(r)
    def shape(logrs):
        rs=np.exp(logrs);return np.sqrt((f_nfw(r/rs)/r)/(f_nfw(np.array([pivot/rs]))[0]/pivot))
    def objective(logrs):return amplitude(shape(logrs),y,s)[1]
    grid=np.linspace(np.log(r.min()*1e-5),np.log(r.max()*1e5),161);values=np.array([objective(z) for z in grid]);i=int(values.argmin());z=grid[i];boundary=i in (0,len(grid)-1)
    if not boundary:z=minimize_scalar(objective,bounds=(grid[i-1],grid[i+1]),method='bounded').x
    v=shape(z);A,chi=amplitude(v,y,s);vlim=np.sqrt(r/pivot);Alim,chilim=amplitude(vlim,y,s)
    if chilim<=chi+1e-8:return Alim*vlim,chilim,np.inf,True
    return A*v,chi,float(np.exp(z)),boundary
