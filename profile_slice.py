#!/usr/bin/env python3
"""Fixed-lifetime DMO profile likelihood with frozen masks and multistart search."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import concurrent.futures as cf
import contextlib
import multiprocessing as mp
import argparse, fcntl, hashlib, itertools, json, math, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from analysis import load_observations, final_masses, G, fit_nfw
from halo_parameters import HALOS, params
from run import TH, FACTOR, sha, write_json
from softiso_ic import generate, config_entry
P=Path(__file__).resolve().parent
SOURCES=['profile_slice.py','softiso_ic.py','isolated_halo_v2_1.py','run.py','export_ic.py','analysis.py','halo_parameters.py','SphericalDM.c','SphericalDM']

def fingerprint(): return {k:sha(P/k) for k in SOURCES}
def read(p): return json.loads(Path(p).read_text())
def csv_atomic(d,p):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp'); pd.DataFrame(d).to_csv(tmp,index=False); tmp.replace(p)
def lifetime(t):
    return dict(tau_physical_over_tH=float(t),tau_physical_Gyr=float(t*TH),tau_mass_Gyr=float(t*TH*FACTOR/2),tau_sim_Gyr=float(t*TH*FACTOR))
def ident(z): return hashlib.sha256(json.dumps(z,sort_keys=True,allow_nan=False).encode()).hexdigest()[:24]
def stage_spec(s):
    n,dm,dc,tol,cap=s.split(':'); n,cap=int(n),int(cap); dm,dc,tol=map(float,(dm,dc,tol))
    if n<200 or n%2 or cap<9 or not 0<tol<=min(dm,dc) or not all(map(math.isfinite,(dm,dc,tol))): raise ValueError('stage must be N:mass_step_dex:c_step_dex:tol_dex:max_trials')
    return dict(n=n,step=[dm,dc],tol=tol,cap=cap)

def init(a):
    root=a.out.resolve(); root.mkdir(parents=True,exist_ok=True)
    if (root/'plan.json').exists(): raise ValueError('Plan exists. Resume with worker; use a new directory to change settings.')
    if len(set(a.galaxies))!=len(a.galaxies) or len(set(a.v))!=len(a.v) or len(set(a.tau))!=len(a.tau) or not all(np.isfinite(a.v+a.tau)) or min(a.v)<0 or min(a.tau)<=0: raise ValueError('Invalid or duplicate grid')
    stages=[stage_spec(s) for s in a.stages];
    if len(stages)!=2: raise ValueError('Use exactly two stages: broad/coarse and precision')
    if not np.isfinite(a.shell_width_kpc) or a.shell_width_kpc<=0: raise ValueError('Positive adaptive shell width required')
    if len(a.tau)!=1: raise ValueError('This driver is for a fixed lifetime slice')
    if a.coarse_starts<1 or a.fine_starts<1 or a.fine_starts>a.coarse_starts: raise ValueError('Invalid multistart counts')
    if a.wlm_rmax<=0 or not np.isfinite(a.wlm_rmax): raise ValueError('Invalid WLM radius cut')
    if not a.seeds or not a.coarse_seeds or len(set(a.coarse_seeds))!=len(a.coarse_seeds): raise ValueError('Invalid seeds')
    stages[0]['seeds']=a.coarse_seeds; stages[1]['seeds']=a.seeds
    lo=[a.logmass[0],a.logc[0]]; hi=[a.logmass[1],a.logc[1]]
    if any(x>=y for x,y in zip(lo,hi)) or not all(np.isfinite(lo+hi)) or not 0<a.dt or not 0<a.mesh or not 0<=a.eps_ic or a.bins<32 or a.ngrid<256 or not 0<a.start<a.end or len(set(a.seeds))!=len(a.seeds): raise ValueError('Invalid numerical settings')
    if not a.end==TH or a.start!=1.16: print('WARNING: nonstandard cosmic interval; test only')
    if any(stages[i]['n']>=stages[i+1]['n'] for i in range(len(stages)-1)): raise ValueError('Stage particle counts must increase')
    source=fingerprint(); override=read(a.halo_config) if a.halo_config else {}; unknown=set(override)-set(a.galaxies)
    if unknown: raise ValueError('Unknown halo overrides: '+str(unknown))
    obsdir=root/'observations'; obsdir.mkdir(exist_ok=True); obs={}; initial={}
    for g in a.galaxies:
        d=load_observations(a.obs,g,a.mode); before=len(d)
        if g=='WLM': d=d.loc[d.r_kpc.between(0,a.wlm_rmax)].reset_index(drop=True)
        if len(d)<3: raise ValueError(f'{g}: too few retained observations')
        path=obsdir/(g+'.csv');csv_atomic(d,path); obs[g]=dict(sha=sha(path),n=len(d),n_original=before,rmax_kpc=float(d.r_kpc.max()))
        print(f'{g}: retained {len(d)}/{before} observations',flush=True)
        m,c,h=params(g); o=override.get(g,{}); h=float(o.get('H0',70.)); m=float(o.get('M200',m));c=float(o.get('c',c));
        if not all(np.isfinite([m,c,h])) or min(m,c,h)<=0: raise ValueError('invalid halo starting point')
        initial[g]=dict(M200=m,c=c,H0=h)
    jobs=[]; points=[]
    for v,t in itertools.product(sorted(a.v),sorted(a.tau)):
        point=dict(point_id=len(points),v0=float(v),**lifetime(t));points.append(point)
        for g in a.galaxies:
            m,c,h=(initial[g][k] for k in ('M200','c','H0'))
            warm_logs=[]
            jobs.append(dict(task_id=len(jobs),galaxy=g,**point,initial_log=[math.log10(m),math.log10(c)],warm_logs=warm_logs,H0=h))
    plan=dict(version=3,shell_width_kpc=a.shell_width_kpc,kick_direction=a.kick_direction,coarse_starts=a.coarse_starts,fine_starts=a.fine_starts,wlm_rmax=a.wlm_rmax,search='broad 5x5 anchors + separated multistart local pattern search',source=source,galaxies=a.galaxies,points=points,jobs=jobs,obs=obs,obs_mode=a.mode,obs_source=str(a.obs.resolve()),stages=stages,lo=lo,hi=hi,dt=a.dt,mesh=a.mesh,eps_ic=a.eps_ic,bins=a.bins,ngrid=a.ngrid,ic_seed=a.ic_seed,seeds=a.seeds,start=a.start,end=a.end,keep_raw=a.keep_raw,initial=initial,TH_Gyr=TH,lifetime_factor=FACTOR,amplitude=1.)
    write_json(root/'plan.json',plan);csv_atomic(jobs,root/'tasks.csv');csv_atomic(points,root/'points.csv')
    print(pd.DataFrame(points).to_string(index=False)); print(f'{len(jobs)} tasks, array indices 0-{len(jobs)-1}. Submit using dgdm_slice.sbatch. Local trial budget PER START: {[s["cap"] for s in stages]}')

def load_plan(root,verify=False):
    plan=read(root/'plan.json')
    if verify and plan['source']!=fingerprint():raise ValueError('Code or executable differs from frozen plan; use original code or initialize a new plan.')
    return plan

def task_folder(root,i):return root/'tasks'/f'{i:04d}'

def worker(a):
    root=a.out.resolve();plan=load_plan(root,True); i=a.task
    if not 0<=i<len(plan['jobs']):raise ValueError('Task index out of range')
    job=plan['jobs'][i]; folder=task_folder(root,i);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (folder/'best.json').exists(): print('Task already complete:',i);return
        workers=a.workers if a.workers is not None else int(os.environ.get('SLURM_CPUS_PER_TASK','1'))
        if workers<1: raise ValueError('workers must be >=1')
        allowed=min(int(os.environ.get('SLURM_CPUS_PER_TASK',str(workers))),len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1))
        if workers>allowed: raise ValueError(f'Requested {workers} workers but only {allowed} CPUs are available')
        workers=min(workers,8)
        print(f'Independent trial workers: {workers}',flush=True)
        if workers==1: optimize(root,plan,job,folder,None)
        else:
            with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
                optimize(root,plan,job,folder,pool)

def evaluate_trial(root,p,j,st,base,z,r,y,s):
    # Each trial owns its paths and process-local RNG. No shared IC state.
    g=j['galaxy']; td=base/ident(z);td.mkdir(exist_ok=True)
    with (td/'trial.log').open('a',buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        key=ident(z);td=base/key;td.mkdir(exist_ok=True); result=td/'score.json'
        if result.exists():
            row=read(result)
            if tuple(row['log_parameters'])!=z:raise ValueError('Trial key mismatch')
        else:
            t0=time.monotonic(); m,c=10**z[0],10**z[1]
            metas=[]; audits=[]; ic_seeds=[]; batches=[]
            # Distinct IC realizations as well as distinct recoil RNGs.
            # The same ordered seed pairs are used at every halo/velocity.
            for i,seed in enumerate(st['seeds']):
                ic_seed=p['ic_seed']+i; ic_seeds.append(ic_seed)
                hp,info=generate(td/'ic_cache'/f'ic_{ic_seed}',mass=m,c=c,h0=j['H0'],n=st['n'],eps_ic=p['eps_ic'],seed=ic_seed,ngrid=p['ngrid'])
                cfg=td/('ic.json' if i==0 else f'ic_{ic_seed}.json');write_json(cfg,{g:config_entry(hp,info,p['mesh'])})
                out=td/'runs'/f'realization_{i}'
                cmd=[sys.executable,str(P/'run.py'),'--ic-config',str(cfg),'--galaxies',g,'--v0',str(j['v0']),'--tau-physical',str(j['tau_physical_Gyr']),'--dt',str(p['dt']),'--bins',str(p['bins']),'--start',str(p['start']),'--end',str(p['end']),'--seeds',str(seed),'--jobs','1','--shell-width-kpc',str(p['shell_width_kpc']),'--kick-direction',p['kick_direction'],'--out',str(out)]
                subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
                batch=read(out/'last_batch.json');batches.append(batch);metas.extend(batch['runs']);audits.append(info)
            if sorted(z0['seed'] for z0 in metas)!=sorted(st['seeds']):raise RuntimeError('Incomplete ensemble')
            info=audits[0];batch=dict(runs=metas,realizations=batches,ic_seeds=ic_seeds)
            rr=np.unique(np.r_[r,np.geomspace(max(min(r)/2,1e-4),max(max(r)*2,info['r200_kpc']*3),180)])
            mm=[]; nn=[]; individual=[]; recoil_audits=[]
            for meta in metas:
                if not meta['complete'] or meta['halo']['n']!=st['n'] or meta['galaxy']!=g or not np.isclose(meta['tau_sim'],j['tau_sim_Gyr'],rtol=1e-13):raise RuntimeError('Unexpected simulation metadata')
                pre=Path(meta['command'][meta['command'].index('--out')+1]);mass,count,_=final_masses(pre,meta,rr);mm.append(mass);nn.append(count)
                if meta['halo']['pairing']!='random' or meta['shell_width_kpc']!=p['shell_width_kpc'] or meta['kick_direction']!=p['kick_direction']:raise RuntimeError('Unexpected recoil prescription')
                solver_log=Path(str(pre)+'.log').read_text()
                audit={}
                for line in solver_log.splitlines():
                    if line.startswith(('recoil_pairing=','recoil_direction=')):
                        audit.update(dict(field.split('=',1) for field in line.split()))
                if audit.get('recoil_pairing')!='adaptive_radial_shell' or audit.get('recoil_direction')!=p['kick_direction'] or not np.isclose(float(audit['shell_width_kpc']),p['shell_width_kpc']):raise RuntimeError('Missing or inconsistent recoil audit')
                if p['kick_direction']=='central' and max(float(audit['max_relative_dp']),float(audit['max_relative_dj']))>1e-9:raise RuntimeError('Pair momentum conservation audit failed')
                recoil_audits.append(dict(seed=meta['seed'],**audit))
                mv=mass[np.searchsorted(rr,r)];individual.append(float(np.sum((np.sqrt(G*mv/r)-y)**2/s**2)))
            mean=np.mean(mm,axis=0); counts=np.min(nn,axis=0); idx=np.searchsorted(rr,r); pred=np.sqrt(G*mean[idx]/r);chi=float(np.sum(((pred-y)/s)**2))
            if not np.isfinite(chi):raise RuntimeError('Nonfinite chi2')
            csv_atomic(dict(r_kpc=rr,M_msun=mean,V_kms=np.sqrt(G*mean/rr),min_particle_count=counts),td/'profile.csv')
            csv_atomic(dict(r_kpc=r,v_obs=y,sigma=s,v_model=pred,residual_sigma=(pred-y)/s,min_particle_count=counts[idx]),td/'rotation.csv')
            write_json(td/'recoil_audit.json',recoil_audits);write_json(td/'ic_audit.json',dict(**info,ensemble_audits=audits,ensemble_ic_seeds=ic_seeds));write_json(td/'simulation_metadata.json',batch)
            row=dict(log_parameters=list(z),logM=z[0],logc=z[1],M200=m,c=c,chi2=chi,N=st['n'],A=1.,min_count=int(counts[idx].min()),n_lt100=int(np.sum(counts[idx]<100)),individual_chi2=individual,max_pair_dp_rel=max(float(a['max_relative_dp']) for a in recoil_audits),max_pair_dj_rel=max(float(a['max_relative_dj']) for a in recoil_audits),max_pair_sep_kpc=max(float(a['max_pair_sep_kpc']) for a in recoil_audits),max_shell_width_kpc=max(float(a['max_shell_width_kpc']) for a in recoil_audits),expanded_fraction_mean=float(np.mean([float(a['expanded_fraction']) for a in recoil_audits])),ic_seeds=ic_seeds,chi2_zero=float(np.sum((y/s)**2)),n_seeds=len(individual),seed_chi2_std=float(np.std(individual,ddof=1)) if len(individual)>1 else None,wall_seconds=time.monotonic()-t0,solver_seconds=sum(x['wall_seconds'] for x in metas),trial=str(td.relative_to(root)))
            write_json(result,row)
        if not p['keep_raw']:
            for d in ('runs','ic_cache'):shutil.rmtree(td/d,ignore_errors=True)
        return row

def optimize(root,p,j,folder,pool):
    g=j['galaxy']; obs=root/'observations'/(g+'.csv')
    if sha(obs)!=p['obs'][g]['sha']: raise ValueError('Frozen observation file changed')
    r,y,s=pd.read_csv(obs).to_numpy().T; lo=np.array(p['lo']);hi=np.array(p['hi']); reports=[]; alltrials=[]
    def canonical(z): return tuple(float(x) for x in np.round(np.clip(z,lo,hi),8))
    print(json.dumps(j,indent=2),flush=True)
    for k,st in enumerate(p['stages']):
        base=folder/f'stage_{k:02d}_N{st["n"]}';base.mkdir(exist_ok=True); trials={}
        def evaluate_batch(candidates):
            todo=sorted(set(canonical(z) for z in candidates)-set(trials))
            def record(z,row):
                trials[z]=row
                csv_atomic([trials[x] for x in sorted(trials)],base/'trials.csv')
                print(f'{g} N={st["n"]} eval {len(trials)} logM={z[0]:.5f} logc={z[1]:.5f} chi2={row["chi2"]:.5f}',flush=True)
            args=(root,p,j,st,base)
            if pool is None:
                for z in todo: record(z,evaluate_trial(*args,z,r,y,s))
            else:
                futures={pool.submit(evaluate_trial,*args,z,r,y,s):z for z in todo}
                for future in cf.as_completed(futures):
                    z=futures[future]
                    try: row=future.result()
                    except Exception as exc: raise RuntimeError(f'Trial {z} failed; see {base/ident(z)/"trial.log"}') from exc
                    record(z,row)
        def separated_rank(candidates,n,dist):
            chosen=[]
            for z in sorted(set(candidates),key=lambda z:(trials[z]['chi2'],z)):
                if all(np.max(np.abs(np.array(z)-q))>=dist for q in chosen): chosen.append(z)
                if len(chosen)>=n: break
            return chosen
        if k==0:
            anchors=list(itertools.product(np.linspace(lo[0],hi[0],5),np.linspace(lo[1],hi[1],5)))
            anchors += [j['initial_log'],*j['warm_logs']]
            evaluate_batch(anchors)
            starts=separated_rank(trials,p['coarse_starts'],.45)
        else:
            # Re-evaluate all coarse branch winners at the FINAL resolution and
            # with the final seed set before ranking them. Retain distinct basins.
            candidates=[canonical(b['best']['log_parameters']) for b in reports[-1]['branches']]
            candidates.append(canonical(reports[-1]['best']['log_parameters']))
            evaluate_batch(candidates)
            starts=separated_rank(trials,p['fine_starts'],.20)
        branches=[]
        for start in starts:
            center=start;step=np.array(st['step']);visited={center};converged=False
            while True:
                neighbors=sorted({canonical(np.array(center)+step*np.array(d)) for d in itertools.product([-1,0,1],repeat=2)}-{center})
                todo=[z for z in neighbors if z not in visited]
                available=st['cap']-len(visited)
                selected=todo[:max(0,available)]; complete=len(selected)==len(todo)
                evaluate_batch(selected);visited.update(selected)
                best=min(visited,key=lambda z:(trials[z]['chi2'],z))
                if not complete: center=best;break
                if trials[best]['chi2'] < trials[center]['chi2']-1e-10: center=best;continue
                if max(step)<=st['tol']+1e-12: converged=True;break
                step=np.maximum(step/2,st['tol'])
            row=trials[center]
            branches.append(dict(start=list(start),evaluations=len(visited),converged_local=converged,final_step=step.tolist(),best=row))
        best=min(trials,key=lambda z:(trials[z]['chi2'],z));row=trials[best]
        winners=[b for b in branches if tuple(b['best']['log_parameters'])==best]
        converged=any(b['converged_local'] for b in winners)
        boundary=bool(np.any(np.isclose(best,lo,atol=1e-7)) or np.any(np.isclose(best,hi,atol=1e-7)))
        report=dict(stage=k,n=st['n'],seeds=st['seeds'],evaluations=len(trials),converged_local=converged,all_branches_converged=all(b['converged_local'] for b in branches),at_boundary=boundary,branches=branches,best=row)
        reports.append(report);write_json(base/'summary.json',report);alltrials.extend(trials.values())
    final=reports[-1]; row=final['best']; suspect=bool(row['chi2']>=.95*row['chi2_zero'] and row['n_lt100']>=.5*len(r))
    result=dict(**j,**row,converged_local=final['converged_local'],all_branches_converged=final['all_branches_converged'],at_boundary=final['at_boundary'],evaporation_suspect=suspect,stage_reports=reports,all_stages_converged=all(x['converged_local'] for x in reports),n_obs=len(r),n_trials=len(alltrials),total_solver_seconds=sum(x['solver_seconds'] for x in alltrials),H0_kms_Mpc=j['H0'])
    write_json(folder/'best.json',result);print('FINAL',json.dumps({k:result[k] for k in ('galaxy','M200','c','chi2','converged_local','all_branches_converged','at_boundary','N','n_lt100','evaporation_suspect')}),flush=True)

def collect(a):
    root=a.out.resolve();p=load_plan(root); rows=[];missing=[]
    for j in p['jobs']:
        path=task_folder(root,j['task_id'])/'best.json'
        if not path.exists():missing.append(j['task_id']);continue
        z=read(path)
        if any(z[k]!=j[k] for k in j) or z['N']!=p['stages'][-1]['n']:raise ValueError('Inconsistent task result')
        rows.append({k:v for k,v in z.items() if k not in ('stage_reports','individual_chi2','initial_log','log_parameters')})
    csv_atomic(rows,root/'best_by_galaxy.csv'); joint=[];baseline=0;baseline_rows=[]
    for g in p['galaxies']:
        r,y,s=pd.read_csv(root/'observations'/(g+'.csv')).to_numpy().T;_,chi,rs,boundary=fit_nfw(r,y,s);baseline+=chi;baseline_rows.append(dict(galaxy=g,chi2=chi,rs_kpc=rs,boundary=boundary))
    csv_atomic(baseline_rows,root/'nfw_unbounded_baseline.csv')
    for q in p['points']:
        rr=[z for z in rows if z['point_id']==q['point_id']];complete=len(rr)==len(p['galaxies']);conv=complete and all(z['converged_local'] for z in rr);boundary=any(z['at_boundary'] for z in rr)
        chi=sum(z['chi2'] for z in rr) if complete else np.nan
        joint.append(dict(**q,chi2=chi,delta_vs_unbounded_NFW=chi-baseline,n_galaxies=len(rr),complete=complete,converged_local=conv,any_at_boundary=boundary,all_branches_converged=complete and all(z['all_branches_converged'] for z in rr),any_evaporation_suspect=any(z['evaporation_suspect'] for z in rr),n_seeds=len(p['stages'][-1]['seeds']),n_lt100=sum(z['n_lt100'] for z in rr),N=p['stages'][-1]['n'],n_obs=sum(z['n_obs'] for z in rr),solver_cpu_hours=sum(z['total_solver_seconds'] for z in rr)/3600))
    df=pd.DataFrame(joint);ok=df.complete&df.converged_local&df.all_branches_converged&~df.any_at_boundary&~df.any_evaporation_suspect;df['delta_chi2_sampled']=df.chi2-df.loc[ok,'chi2'].min() if ok.any() else np.nan;csv_atomic(df,root/'joint.csv');print(df.to_string(index=False));print('Missing tasks:',missing,'; unbounded analytic NFW baseline:',baseline,'(not a matched bounded baseline; descriptive only)')
    if missing:print('Missing array indices (resubmit ONLY if not running):',','.join(map(str,missing)))
    if (~ok&df.complete).any():print('WARNING: some complete points failed multistart convergence, boundary or evaporation diagnostics; inspect before inference.')

def main():
    q=argparse.ArgumentParser(description=__doc__);sub=q.add_subparsers(dest='cmd',required=True);a=sub.add_parser('init');a.add_argument('--out',type=Path,required=True);a.add_argument('--galaxies',nargs='+',choices=list(HALOS),default=[g for g in HALOS if g!='DDO_168']);a.add_argument('--v',nargs='+',type=float,default=[10,20,25,30,35,40,45,50,55,60,65,70]);a.add_argument('--tau',nargs='+',type=float,default=[3.5],help='PHYSICAL tau0/tH, not trigger Gyr');a.add_argument('--stages',nargs='+',default=['100000:0.25:0.20:0.05:45','1000000:0.08:0.08:0.01:65']);a.add_argument('--logmass',nargs=2,type=float,default=[8,12]);a.add_argument('--logc',nargs=2,type=float,default=[0,2]);a.add_argument('--obs',type=Path,default=P/'catalogue');a.add_argument('--mode',choices=['catalogue','mask'],default='catalogue');a.add_argument('--halo-config',type=Path);a.add_argument('--shell-width-kpc',type=float,default=.04);a.add_argument('--kick-direction',choices=['central','isotropic'],default='central');a.add_argument('--dt',type=float,default=.001);a.add_argument('--mesh',type=float,default=.005);a.add_argument('--eps-ic',type=float,default=0);a.add_argument('--bins',type=int,default=2048);a.add_argument('--ngrid',type=int,default=10000);a.add_argument('--ic-seed',type=int,default=42);a.add_argument('--seeds',type=int,nargs='+',default=[1,2]);a.add_argument('--coarse-seeds',type=int,nargs='+',default=[1]);a.add_argument('--coarse-starts',type=int,default=3);a.add_argument('--fine-starts',type=int,default=2);a.add_argument('--wlm-rmax',type=float,default=3.0);a.add_argument('--start',type=float,default=1.16);a.add_argument('--end',type=float,default=TH);a.add_argument('--keep-raw',action='store_true');a.set_defaults(func=init)
    a=sub.add_parser('worker');a.add_argument('--out',type=Path,required=True);a.add_argument('--task',type=int,required=True);a.add_argument('--workers',type=int,help='Independent trial processes (default SLURM_CPUS_PER_TASK or 1; capped at 8)');a.set_defaults(func=worker)
    a=sub.add_parser('collect');a.add_argument('--out',type=Path,required=True);a.set_defaults(func=collect)
    a=q.parse_args();a.func(a)
if __name__=='__main__':main()
