# -*- coding: utf-8 -*-
"""Rainflow cycles and stress ratios of the thirteen experimental records (Section 4.4, Table 3).

Uses the reading, trimming and stress conversion of experimental_postprocessing.py and the
HDF5 records in experimental_data/. Writes to results/experimental/:
  experimental_R_summary.csv              count-weighted R percentiles, process mean and
                                          count-weighted amplitude of every test
  rainflow_grouped/<test>_rainflow_grouped.csv
                                          counted cycles grouped in BIN_MPA x BIN_MPA bins of (Sa, Sm),
                                          with the stress ratio of each group
  rainflow_cycles/<test>_rainflow_cycles.csv.gz   (only with WRITE_CYCLES = True)
                                          every counted cycle: Sa, Sm, Smax, Smin, R and count
R = Smin/Smax is reported only for Smax > 0; cycles with Smax <= 0 are counted separately.
Run from the repository root:  python analysis/experimental_cycle_R.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import rainflow

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import experimental_postprocessing as ep

BIN_MPA = 2.0
WRITE_CYCLES = False          # True writes every counted cycle (about 90 MB compressed)
OUT = ROOT / 'results' / 'experimental'
ep.TESTS = None               # all thirteen tests


def weighted_quantile(x, w, q):
    o = np.argsort(x); x, w = x[o], w[o]
    return np.interp(q, np.cumsum(w) / w.sum(), x)


def main():
    (OUT / 'rainflow_grouped').mkdir(parents=True, exist_ok=True)
    if WRITE_CYCLES:
        (OUT / 'rainflow_cycles').mkdir(exist_ok=True)
    rows = []
    for name, paths in ep.discover_files(ROOT / 'experimental_data').items():
        _, clean, _ = ep.read_and_trim(paths)
        s = clean[ep.LOAD_COLUMN].to_numpy(float) * 1000 / (np.pi * ep.DIAMETER_MM ** 2 / 4)
        c = np.asarray([(rng, mean, cnt) for rng, mean, cnt, *_ in rainflow.extract_cycles(s)], float)
        sa, sm, n = c[:, 0] / 2, c[:, 1], c[:, 2]
        smax, smin = sm + sa, sm - sa
        pos = smax > 0
        R = np.full_like(sa, np.nan); R[pos] = smin[pos] / smax[pos]
        cyc = pd.DataFrame(dict(Sa_MPa=sa, Sm_MPa=sm, Smax_MPa=smax, Smin_MPa=smin, R=R, count=n))
        if WRITE_CYCLES:
            cyc.to_csv(OUT / 'rainflow_cycles' / f'{name}_rainflow_cycles.csv.gz', index=False,
                       float_format='%.4f')
        g = cyc.assign(Sa_bin_MPa=np.round(sa / BIN_MPA) * BIN_MPA, Sm_bin_MPa=np.round(sm / BIN_MPA) * BIN_MPA)
        g = g.groupby(['Sa_bin_MPa', 'Sm_bin_MPa'], as_index=False)['count'].sum()
        sb, mb = g.Sa_bin_MPa.to_numpy(), g.Sm_bin_MPa.to_numpy()
        g['R_bin'] = np.where(mb + sb > 0, (mb - sb) / np.where(mb + sb > 0, mb + sb, 1), np.nan)
        g.to_csv(OUT / 'rainflow_grouped' / f'{name}_rainflow_grouped.csv', index=False, float_format='%.4f')
        w, Rp = n[pos], R[pos]
        sa_bar, smean = np.sum(n * sa) / n.sum(), float(s.mean())
        rows.append(dict(Test=name, process_mean_MPa=smean, count_weighted_Sa_MPa=sa_bar,
                         R_nominal=(smean - sa_bar) / (smean + sa_bar),
                         R_p05=weighted_quantile(Rp, w, .05), R_p25=weighted_quantile(Rp, w, .25),
                         R_median=weighted_quantile(Rp, w, .5), R_p75=weighted_quantile(Rp, w, .75),
                         R_p95=weighted_quantile(Rp, w, .95),
                         fraction_Smax_le_0=n[~pos].sum() / n.sum(), counted_cycles=n.sum(), groups=len(g)))
        print(name, 'done', flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / 'experimental_R_summary.csv', index=False, float_format='%.4f')
    print(summary.to_string(index=False, float_format=lambda v: f'{v:.3f}'))


if __name__ == '__main__':
    main()
