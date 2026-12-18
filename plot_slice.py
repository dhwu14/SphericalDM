#!/usr/bin/env python3
"""Plot the fixed-lifetime scan; report a local quadratic only as a diagnostic."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_slice(root, fit_window=None, save=True):
    root = Path(root)
    p = json.loads((root/'plan.json').read_text())
    d = pd.read_csv(root/'joint.csv').sort_values('v0').copy()
    if len(p['points']) != len(d) or d.v0.duplicated().any():
        raise ValueError('Expected a single fixed-lifetime grid')
    nobs = sum(o['n'] for o in p['obs'].values())
    def flag(k):
        return d[k].astype(str).str.lower().eq('true')
    complete = flag('complete') & (d.n_galaxies == len(p['galaxies'])) & (d.n_obs == nobs) & (d.N == p['stages'][-1]['n']) & (d.n_seeds == len(p['stages'][-1]['seeds'])) & np.isfinite(d.chi2)
    good = complete & flag('converged_local') & flag('all_branches_converged') & ~flag('any_at_boundary') & ~flag('any_evaporation_suspect')
    print(f'Complete: {complete.sum()}/{len(d)}; pass optimizer flags: {good.sum()}/{len(d)}; observations: {nobs}')
    fig, ax = plt.subplots(figsize=(7.6,5.2))
    ax.axhline(0, color='0.65', lw=0.8, ls='--')
    # Preserve gaps; no line through missing or suspect points.
    ax.plot(d.v0, d.delta_vs_unbounded_NFW.where(good), color='#991b1b', lw=1.1, alpha=.65)
    ax.scatter(d.loc[good,'v0'],d.loc[good,'delta_vs_unbounded_NFW'],color='#991b1b',label='Pass optimizer flags',zorder=4)
    bad=complete&~good
    ax.scatter(d.loc[bad,'v0'],d.loc[bad,'delta_vs_unbounded_NFW'],facecolors='none',edgecolors='0.3',marker='o',label='Inspect diagnostics',zorder=5)
    for v in d.loc[~complete,'v0']:
        ax.plot(v,.025,marker='|',color='0.6',ms=8,transform=ax.get_xaxis_transform())
    result=None
    if complete.any():
        best=d.loc[d.loc[complete,'chi2'].idxmin()]
        print(f'Sampled best (all complete): v={best.v0:g}, chi2={best.chi2:.6f}, delta_NFW={best.delta_vs_unbounded_NFW:.6f}')
        print(d.loc[complete,['v0','chi2','delta_vs_unbounded_NFW','converged_local','all_branches_converged','any_at_boundary','any_evaporation_suspect','n_lt100']].to_string(index=False))
        ax.scatter(best.v0,best.delta_vs_unbounded_NFW,marker='s',s=110,facecolors='none',edgecolors='black',zorder=6)
        if fit_window is not None:
            q=d.loc[good & d.v0.between(*fit_window)]
            if not good.loc[best.name] or best.name not in q.index or len(q)<5:
                print('No quadratic: need sampled best passing diagnostics and at least five eligible local points.')
            elif not (q.v0.min()<best.v0<q.v0.max()):
                print('No quadratic: sampled minimum is not bracketed.')
            elif not good.loc[d.v0.between(q.v0.min(),q.v0.max())].all():
                print('No quadratic: incomplete or flagged points within fitting range.')
            else:
                x=q.v0.to_numpy()-best.v0; y=q.chi2.to_numpy()-best.chi2
                a,b,c=np.polyfit(x,y,2); rmse=float(np.sqrt(np.mean((np.polyval([a,b,c],x)-y)**2)))
                print(f'Quadratic diagnostic: RMSE={rmse:.4f}, max residual={np.max(np.abs(np.polyval([a,b,c],x)-y)):.4f}')
                if a>0:
                    vstar=best.v0-b/(2*a); sigma=1/np.sqrt(a); chi=best.chi2+c-b*b/(4*a)
                    bracket=q.v0.min()<=vstar-2*sigma and vstar+2*sigma<=q.v0.max()
                    print(f'Candidate minimum v={vstar:.5f}; chi2={chi:.5f}; quadratic sigma={sigma:.5f}; 2sigma bracketed={bracket}')
                    if bracket and rmse<1:
                        vv=np.linspace(q.v0.min(),q.v0.max(),400);baseline=best.chi2-best.delta_vs_unbounded_NFW
                        ax.plot(vv,best.chi2+np.polyval([a,b,c],vv-best.v0)-baseline,'--',color='black',label='Local quadratic (diagnostic)')
                        ax.scatter(vstar,chi-baseline,marker='*',s=130,facecolors='white',edgecolors='black',zorder=7)
                        result=dict(v_best=float(vstar),chi2=float(chi),sigma_v=float(sigma),rmse=rmse,fit_window=list(fit_window))
                    else: print('Do not interpret quadratic uncertainty: poor fit or extrapolation.')
                else: print('No minimum: nonpositive quadratic curvature.')
    ax.set_xlabel(r'$v_{\rm kick,0}\ [{\rm km/s}]$');ax.set_ylabel(r'$\Delta\chi^2_{\rm NFW}$')
    ax.set_title(r'$\tau_0/t_H=%.2f$; %d/%d points complete'%(p['points'][0]['tau_physical_over_tH'],complete.sum(),len(d)))
    ax.grid(alpha=.12);ax.legend(frameon=False);fig.tight_layout()
    if save: fig.savefig(root/'slice_likelihood.pdf',bbox_inches='tight');fig.savefig(root/'slice_likelihood.png',dpi=200,bbox_inches='tight')
    return fig,ax,result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--fit-window',type=float,nargs=2);parser.add_argument('--show',action='store_true');args=parser.parse_args()
    plot_slice(args.out,args.fit_window)
    if args.show: plt.show()
