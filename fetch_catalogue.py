#!/usr/bin/env python3
"""Fetch public LITTLE THINGS DM rotation curves from VizieR (Oh et al. 2015)."""
import argparse
import io
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode
import pandas as pd
import numpy as np

BASES = ('https://vizier.cds.unistra.fr/viz-bin/asu-tsv',
         'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv',
         'https://vizier.idia.ac.za/viz-bin/asu-tsv')


def fetch(table):
    query = urlencode({'-source': 'J/AJ/149/180/' + table, '-out.all': '', '-out.max': 'unlimited'})
    errors = []
    for base in BASES:
        try:
            with urlopen(base + '?' + query, timeout=45) as response:
                data = response.read().decode('utf-8')
            if '\tName\t' not in data:
                raise ValueError('No table in response')
            return data
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
    raise RuntimeError('VizieR download failed; use --rotdm with a downloaded TSV: ' + '; '.join(errors))


def convert(data, out):
    d = pd.read_csv(io.StringIO(data), sep='\t', comment='#', dtype=str)
    d = d.loc[d.Type.str.strip().eq('Data')].copy()
    for col in ('R0.3', 'V0.3', 'R', 'V', 'e_V'):
        d[col] = pd.to_numeric(d[col], errors='coerce')
    d['r_kpc'] = d['R'] * d['R0.3']
    d['v_kms'] = d['V'] * d['V0.3']
    d['sigma_kms'] = d['e_V'] * d['V0.3']
    cols = ['r_kpc', 'v_kms', 'sigma_kms']
    for name, group in d.groupby(d.Name.str.strip()):
        if not name.replace('_', '').isalnum():
            raise ValueError('Unexpected catalogue identifier: ' + name)
        group = group[cols].sort_values('r_kpc')
        group = group[np.isfinite(group).all(axis=1) & (group.r_kpc > 0) & (group.sigma_kms > 0)]
        if len(group) >= 3:
            group.to_csv(out / (name + '.csv'), index=False)
            print(name, len(group))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'catalogue')
    p.add_argument('--rotdm', type=Path, help='Use a local VizieR rotdm TSV instead of downloading')
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    data = a.rotdm.read_text() if a.rotdm else fetch('rotdm')
    convert(data, a.out)


if __name__ == '__main__':
    main()
