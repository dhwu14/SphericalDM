#!/usr/bin/env python3
"""Equal-mass spherical dark matter halo simulations."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import argparse, concurrent.futures as cf, hashlib, json, math, struct, subprocess, sys, time
from pathlib import Path
from halo_parameters import HALOS, params, G
P=Path(__file__).resolve().parent
H=0.5290674703636; TH=13.7; FACTOR=2*H

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def write_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)

def points(a):
    if a.v0 is None:raise ValueError('Specify --v0 (0 for CDM)')
    vals=[a.tau_physical,a.tau_sim,a.tau_mass];factors=[FACTOR,1,2]
    if all(x is None for x in vals):raise ValueError('Specify one lifetime convention, even for CDM')
    T=next(x*k for x,k in zip(vals,factors) if x is not None)
    return [(a.v0,T)]

def tag(v,T): return f'v{v:g}_T{T:.8f}'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v0',type=float)
    q=p.add_mutually_exclusive_group();q.add_argument('--tau-physical',type=float);q.add_argument('--tau-sim',type=float);q.add_argument('--tau-mass',type=float)
    p.add_argument('--n',type=int,default=200000,help='Total represented particles, not N200; ignored for full imported IC')
    p.add_argument('--dt',type=float,default=.001);p.add_argument('--bins',type=int,default=512);p.add_argument('--eps',type=float,default=.08)
    p.add_argument('--start',type=float,default=1.16);p.add_argument('--end',type=float,default=13.7);p.add_argument('--t0',type=float,default=TH)
    p.add_argument('--jobs',type=int,default=4);p.add_argument('--seed',type=int,default=1);p.add_argument('--seeds',type=int,nargs='+',help='Independent realizations; overrides --seed')
    p.add_argument('--galaxies',nargs='+',choices=list(HALOS),default=list(HALOS));p.add_argument('--out',type=Path,default=P/'runs')
    p.add_argument('--exe',type=Path,default=P/'SphericalDM');p.add_argument('--ic-config',type=Path,help='JSON mapping galaxy names to HDF5 paths, units, center, optional sample and halo overrides')
    p.add_argument("--halo-config",type=Path)
    p.add_argument("--average",type=float,default=0.,help="Final averaging window Gyr, 0 for snapshot");p.add_argument("--avg-samples",type=int,default=11)
    p.add_argument("--snapshot-times",type=float,nargs="*",help="Intermediate elapsed Gyr, exact output times; excludes 0 and end");p.add_argument("--save-history",action="store_true",help="Save sorted radial binaries at intermediate times")
    p.add_argument('--shell-width-kpc',type=float,default=.04)
    p.add_argument('--kick-direction',choices=['central','isotropic'],default='central')
    a=p.parse_args();a.out=a.out.resolve();a.exe=a.exe.resolve()
    ps=points(a);seeds=a.seeds or [a.seed]
    if len(set(seeds))!=len(seeds) or len(set(a.galaxies))!=len(a.galaxies):p.error('duplicate seeds or galaxies')
    if not all(math.isfinite(x) for v,T in ps for x in (v,T)) or any(v<0 or T<=0 for v,T in ps):p.error('invalid kick/lifetime')
    if not math.isfinite(a.shell_width_kpc) or a.shell_width_kpc<0:p.error('invalid shell width')
    if a.n<200 or a.n%2 or a.jobs<1 or a.dt<=0 or a.bins<32 or a.eps<=0 or not 0<a.start<a.end or a.t0<=0:p.error('invalid numerical settings')
    if not a.exe.is_file():p.error('Compile with make first')
    a.out.mkdir(parents=True,exist_ok=True);exesha=sha(a.exe)
    times=a.snapshot_times if a.snapshot_times is not None else [t for t in [4.89,9.78] if t<a.end-a.start-1e-9]
    if times!=sorted(set(times)) or any(not 0<t<a.end-a.start-1e-9 for t in times):p.error("invalid intermediate elapsed times")
    timefile=a.out/("times_"+hashlib.sha256(repr(times).encode()).hexdigest()[:12]+".txt");timefile.write_text("".join(f"{t:.17g}\n" for t in times))
    config=json.loads(a.ic_config.read_text()) if a.ic_config else {}
    if a.ic_config and set(a.galaxies)-set(config):p.error('IC config must cover every selected galaxy; no silent fallback')
    if not 0<=a.average<=a.end-a.start or a.avg_samples<2:p.error('invalid averaging settings')
    halos=json.loads(a.halo_config.read_text()) if a.halo_config else {}
    specs={}
    started=time.monotonic()
    for g in a.galaxies:
        m,c,h=params(g);zz=halos.get(g,{});m=float(zz.get('M200',m));c=float(zz.get('c',c));h=float(zz.get('H0',h));eps=float(zz.get('eps_kpc',a.eps));n=a.n;ic=None;ic_digest=None;pair='antipodal';source='NFW starting parameters; approximate Eddington IC'
        if a.ic_config:
            z=config[g];m=float(z.get('M200',m));c=float(z.get('c',c));h=float(z.get('H0',h));eps=float(z.get('eps_kpc',eps));r200=(G*m/(100*(h/1000)**2))**(1/3)
            hp=Path(z['hdf5']).expanduser();hp=(a.ic_config.resolve().parent/hp).resolve() if not hp.is_absolute() else hp.resolve()
            # Cache input conversion by source bytes, options and exporter version.
            key=hashlib.sha256(json.dumps([sha(hp),z,sha(P/'export_ic.py')],sort_keys=True).encode()).hexdigest()[:20]
            icfolder=a.out/'ics';icfolder.mkdir(exist_ok=True);ic=icfolder/(g+'_'+key+'.bin');audit=ic.with_suffix('')
            if not ic.exists() or not Path(str(audit)+'_audit.json').exists():
                cmd=[sys.executable,str(P/'export_ic.py'),str(hp),str(ic),'--audit-prefix',str(audit),'--length-unit-kpc',str(z['length_unit_kpc']),'--velocity-unit-kms',str(z['velocity_unit_kms']),'--mass-unit-msun',str(z['mass_unit_msun']),'--center',*map(str,z['center']),'--bulk',*map(str,z.get('bulk',[0,0,0])),'--type',str(z.get('type',1)),'--r200',str(r200),'--reference-mass',str(m),'--eps',str(eps),'--seed',str(z.get('sample_seed',42))]
                if z.get('periodic',False):cmd+=['--periodic']
                if z.get('sample') is not None:cmd+=['--sample',str(z['sample'])]
                subprocess.run(cmd,check=True)
            with ic.open('rb') as f:n,total=struct.unpack('<Qd',f.read(16))
            if ic.stat().st_size!=16+48*n:raise ValueError(f'{g}: truncated binary IC')
            ic_digest=sha(ic);pair='random';source=str(hp)
        specs[g]=dict(M200=m,c=c,H0=h,eps_kpc=eps,n=n,pairing=pair,ic=str(ic) if ic else None,ic_sha256=ic_digest,source=source)
    def one(task):
        g,v,T,seed=task;z=specs[g];folder=a.out/tag(v,T)/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True);pre=folder/g
        cmd=[str(a.exe),'--mass',str(z['M200']),'--c',str(z['c']),'--h0',str(z['H0']),'--n',str(z['n']),'--eps',str(z['eps_kpc']),'--taper','1','--bins',str(a.bins),'--start',str(a.start),'--end',str(a.end),'--t0',str(a.t0),'--dt',str(a.dt),'--v0',str(v),'--tau',str(T),'--ratefactor','2','--clock','trigger','--average',str(a.average),'--seed',str(seed),'--out',str(pre),'--pairing',z['pairing'],'--save-radial','1']
        cmd+=['--snap-times',str(timefile),'--save-history',str(int(a.save_history))]
        if z['ic']:cmd+=['--ic',z['ic']]
        if z['pairing']=='random':cmd+=['--shell-width-kpc',str(a.shell_width_kpc),'--kick-direction',a.kick_direction]
        if a.average:cmd+=['--avg-samples',str(a.avg_samples)]
        meta=dict(shell_width_kpc=a.shell_width_kpc,kick_direction=a.kick_direction,galaxy=g,v0=v,tau_sim=T,tau_physical=T/FACTOR,tau_mass=T/2,tau_over_tH=T/FACTOR/TH,seed=seed,dt=a.dt,bins=a.bins,start=a.start,end=a.end,t0=a.t0,halo=z,average=a.average,avg_samples=a.avg_samples if a.average else 0,snapshot_times=times,save_history=a.save_history,command=cmd,exe_sha256=exesha)
        done=Path(str(pre)+'.json');files=[Path(str(pre)+suffix) for suffix in ['_initial_radial.bin','_final_radial.bin','_diagnostics.csv','_profile.csv','_snapshots.csv']]
        radialfiles=files[:2]+[Path(str(pre)+f'_avg{i:03d}_radial.bin') for i in range(meta['avg_samples'])];files+=radialfiles[2:]
        if a.save_history:
            hfiles=[Path(str(pre)+f'_snap{i+1:03d}_radial.bin') for i in range(len(times))];radialfiles+=hfiles;files+=hfiles
        if done.exists():
            old=json.loads(done.read_text());expected=old.pop('wall_seconds');old.pop('complete',None)
            if old!=meta:raise ValueError(f'Configuration differs for {pre}; use a new --out directory')
            if all(f.is_file() for f in files) and all(f.stat().st_size==16+8*(z['n'] if z['pairing']=='random' else z['n']//2) for f in radialfiles):return dict(**meta,wall_seconds=expected,complete=True,cached=True)
        t=time.monotonic();done.unlink(missing_ok=True)
        with Path(str(pre)+'.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
        if not all(f.is_file() for f in files):raise RuntimeError(f'{g}: missing outputs')
        elapsed=time.monotonic()-t;meta.update(wall_seconds=elapsed,complete=True);write_json(done,meta);print(g,tag(v,T),f'seed={seed}: {elapsed:.2f}s',flush=True);return dict(**meta,cached=False)
    tasks=[(g,v,T,s) for v,T in ps for s in seeds for g in a.galaxies];results=[]
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for f in cf.as_completed([ex.submit(one,x) for x in tasks]):results.append(f.result())
    wall=time.monotonic()-started;write_json(a.out/'last_batch.json',dict(wall_seconds=wall,jobs=a.jobs,runs=results));print(f'{len(results)} runs; batch wall time {wall:.2f} s',flush=True)
if __name__=='__main__':main()
