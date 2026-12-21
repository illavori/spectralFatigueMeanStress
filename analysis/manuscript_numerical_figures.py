# -*- coding: utf-8 -*-
"""Figures and tables of the numerical assessment (Section 5 and Appendix B).

Reads the saved 3600 s results in results/numerical and writes, to figures/:
  Fig. 10    Fig7_IEC_spectra.pdf                   acceleration spectra
  Fig. 11    Fig8_parity_T2_precision.pdf           FD-RFC parity, T2, cycle-mean RFC
  Fig. 12    Numerical_baseline_delta_z_precision.pdf   baseline-adjusted deviations (global-mean RFC)
  Fig. 13    Numerical_error_log_RMS_both_RFC.pdf   RMS logarithmic differences, both RFC references
  Fig. 14    Numerical_cycle_mean_ratio_precision.pdf   d_TD,cycle / d_TD,global
  Figs. B.17-B.22  Appendix_parity_<case>_precision.pdf, Parity_NB_control_precision.pdf
and, to results/numerical/derived/:
  numerical_FD_deviations_by_condition.csv  mean and SD of z_cycle, z_global and Q (Table 9)
  numerical_RMS_common_conditions.csv       values plotted in Fig. 13
  numerical_loading_descriptors.csv         alpha1, alpha2 and residual cycle-mean spread (Table 7)
  numerical_mean_ratios.csv                 values plotted in Fig. 14

No signals are synthesised and no fatigue model is re-evaluated: the inputs are the
per-history results written by numerical_evaluation.py (Welch PSD, main comparison).
Run from the repository root:  python analysis/manuscript_numerical_figures.py
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.legend_handler import HandlerPatch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, MultipleLocator, NullFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numerical_evaluation as nev  # PSD definitions of the IEC cases only

RESULTS = ROOT / 'results' / 'numerical'
DERIVED = RESULTS / 'derived'
FIGURES = ROOT / 'figures'
DERIVED.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(exist_ok=True)

PSD_SOURCE = 'welch'  # record-matched main comparison
METHODS = ('NB', 'TB', 'DK')
CORRECTIONS = ('SWT', 'Walker', 'Goodman')
R_LIST = [-1.0, -0.5, 0.0, 0.1, 0.5, 0.7]
IEC_CASES = ['T2', 'S1', 'WV1', 'WV5a', 'AH1d', 'AH3a']
COLORS = {'NB': '#009EB4', 'TB': '#999999', 'DK': '#004851'}
CORRECTION_COLORS = {'SWT': '#999999', 'Walker': '#004851', 'Goodman': '#823320'}
R_MARKERS = {-1.0: 'o', -0.5: 'd', 0.0: 's', 0.1: '^', 0.5: '*', 0.7: 'P'}
RC = {'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix',
      'font.size': 14, 'axes.labelsize': 14, 'axes.titlesize': 14, 'legend.fontsize': 14,
      'xtick.labelsize': 12, 'ytick.labelsize': 12, 'axes.linewidth': 0.8,
      'figure.dpi': 100, 'pdf.fonttype': 42, 'ps.fonttype': 42}
plt.rcParams.update(RC)


def save(fig, stem):
    fig.savefig(FIGURES / f'{stem}.pdf', bbox_inches='tight')
    fig.savefig(FIGURES / f'{stem}.png', dpi=160, bbox_inches='tight')
    plt.close(fig)


fd = pd.read_csv(RESULTS / 'FD_main_3600s.csv')
td = pd.read_csv(RESULTS / 'TD_main_3600s.csv')
chars = pd.read_csv(RESULTS / 'characteristics_3600s.csv')
data = fd[(fd.psd_source == PSD_SOURCE) & (fd.duration_s == 3600)].copy()


# Fig. 10: acceleration spectra of the six IEC cases.
def plot_spectra():
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
    f = np.geomspace(1, 2500, 10000)
    for ax, (case, psd_fn, *_) in zip(axes.flat, nev.SCENARIOS[:6]):
        S = psd_fn(f); mask = S > 0
        ax.loglog(f[mask], S[mask], color=COLORS['DK'], lw=1.5)
        ax.set_title(case, pad=7, fontweight='bold')
        ax.set_xlabel('Frequency [Hz]'); ax.set_ylabel(r'ASD [$(\mathrm{m/s^2})^2$/Hz]')
        ax.grid(True, which='major', lw=0.45, alpha=0.20)
        ax.grid(True, which='minor', lw=0.35, alpha=0.10)
        ax.tick_params(which='major', direction='in', length=4, width=0.8)
        ax.tick_params(which='minor', direction='in', length=2, width=0.5)
        ax.yaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout()
    save(fig, 'Fig7_IEC_spectra')


# Figs. 11 and B.17-B.22: FD-RFC parity, one point per history and reference ratio.
def wide_case(case, reference):
    sub = data[data.Case == case]
    keys = ['Case', 'Material', 'Seed', 'R_ref', 'corr']
    wide = sub.pivot(index=keys, columns='method', values='D_FD')
    wide.columns = [f'D_{c}' for c in wide.columns]
    wide['D_RFC'] = sub.drop_duplicates(keys).set_index(keys)[f'D_RFC_{reference}']
    return wide.reset_index().rename(columns={'R_ref': 'R'}).dropna()


def plot_parity(df, case):
    values = df[['D_RFC', 'D_NB', 'D_TB', 'D_DK']].to_numpy().ravel()
    lo = 10.0 ** np.floor(np.log10(values.min())); hi = 10.0 ** np.ceil(np.log10(values.max()))
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.5), sharex=True, sharey=True)
    xx = np.geomspace(lo, hi, 300)
    for ax, corr in zip(axes, CORRECTIONS):
        sub = df[df['corr'] == corr]
        ax.plot(xx, xx, color='black', lw=1.0, zorder=1)
        for factor in (0.5, 2):
            ax.plot(xx, factor * xx, color='0.45', ls='--', lw=0.7, zorder=1)
        for method in METHODS:
            for R in R_LIST:
                row = sub[sub['R'] == R]
                ax.scatter(row['D_RFC'], row[f'D_{method}'], marker=R_MARKERS[R], s=42,
                           facecolor=to_rgba(COLORS[method], 0.75), edgecolor=COLORS[method],
                           linewidth=0.7, zorder=3)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_aspect('equal', adjustable='box')
        ticks = 10.0 ** np.arange(int(np.log10(lo)), int(np.log10(hi)) + 1)
        ax.set_xticks(ticks); ax.set_yticks(ticks)
        ax.set_title(corr, pad=7, fontweight='bold')
        ax.set_xlabel(r'RFC damage rate [s$^{-1}$]')
        ax.grid(True, which='major', lw=0.45, alpha=0.20)
        ax.grid(True, which='minor', lw=0.35, alpha=0.10)
        ax.tick_params(which='major', direction='in', length=4, width=0.8)
        ax.tick_params(which='minor', direction='in', length=2, width=0.5)
    axes[0].set_ylabel(r'FD damage rate [s$^{-1}$]')
    handles = [Line2D([], [], marker='o', linestyle='none', markersize=6,
                      markerfacecolor=to_rgba(COLORS[m], 0.75), markeredgecolor=COLORS[m], label=m)
               for m in METHODS]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.075), ncol=3,
               frameon=False, columnspacing=1.1, handletextpad=0.4)
    handles = [Line2D([], [], marker=R_MARKERS[R], linestyle='none', markersize=6,
                      markerfacecolor='none', markeredgecolor='0.25',
                      label=rf'$R_{{\mathrm{{ref}}}}$ = {R:g}') for R in R_LIST]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.005), ncol=6,
               frameon=False, fontsize=11, columnspacing=0.9, handletextpad=0.3)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.28, top=0.93, wspace=0.12)
    return fig


# Fig. 12: baseline-adjusted deviations with global-mean RFC (same process mean in FD and RFC).
def plot_baseline():
    keys = ['Case', 'Seed', 'corr', 'method']
    iec = data[data.Case.isin(IEC_CASES)]
    base = iec[iec.R_ref == -1].set_index(keys).z_global
    iec = iec.assign(delta=iec.z_global.to_numpy() - base.reindex(
        pd.MultiIndex.from_frame(iec[keys])).to_numpy())
    case_means = iec.groupby(['Case', 'R_ref', 'corr', 'method']).delta.mean().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0), sharex=True, sharey=True)
    x = np.asarray(R_LIST)
    for ax, method in zip(axes, METHODS):
        for corr in CORRECTIONS:
            s = case_means[(case_means.method == method) & (case_means['corr'] == corr)]
            st = s.groupby('R_ref').delta.agg(['mean', 'min', 'max']).reindex(R_LIST)
            ax.plot(x, st['mean'], marker='o', markersize=4.5, linewidth=1.4,
                    color=CORRECTION_COLORS[corr], label=corr)
            ax.fill_between(x, st['min'], st['max'], color=to_rgba(CORRECTION_COLORS[corr], 0.12),
                            linewidth=0)
        ax.axhline(0.0, color='0.45', linewidth=0.8, linestyle='--', zorder=0)
        ax.set_title(method, pad=7, fontweight='bold')
        ax.set_xlabel(r'Reference ratio, $R_{\mathrm{ref}}$')
        ax.set_xticks(R_LIST)
        labels = ax.set_xticklabels([f'{v:g}' for v in R_LIST], fontsize=10)
        labels[2].set_horizontalalignment('right')   # 0 and 0.1 are close: separate them
        labels[3].set_horizontalalignment('left')
        ax.tick_params(axis='x', pad=2)
        ax.grid(True, axis='y', linewidth=0.45, alpha=0.15); ax.grid(False, axis='x')
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.tick_params(direction='out', length=4, width=0.8)
    axes[0].set_ylabel(r'Baseline-adjusted deviation, $\Delta z_{\mathrm{global}}$')
    handles = [Line2D([], [], color=CORRECTION_COLORS[c], marker='o', linestyle='-', label=c)
               for c in CORRECTIONS]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.08), ncol=3,
               frameon=False, columnspacing=1.5, handlelength=1.5, handletextpad=0.4)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.90, bottom=0.25, wspace=0.12)
    save(fig, 'Numerical_baseline_delta_z_precision')


# Fig. 13: RMS logarithmic differences, 35 common IEC conditions, both RFC references.
def rms_common():
    common = data.groupby(['Case', 'Seed', 'R_ref']).D_RFC_cycle.transform(
        lambda x: np.all(np.isfinite(x) & (x > 0)))
    pooled = data[data.Case.isin(IEC_CASES) & common]
    rows = []
    for reference in ['cycle', 'global']:
        for (method, corr), g in pooled.groupby(['method', 'corr']):
            err = np.log10(g.D_FD / g[f'D_RFC_{reference}'])
            sq = g.assign(e2=err ** 2).groupby(['Case', 'R_ref']).e2.mean()
            rows.append(dict(reference=reference, method=method, corr=corr,
                             rms_log10=float(np.sqrt(sq.mean())), n=len(g)))
    out = pd.DataFrame(rows)
    out.to_csv(DERIVED / 'numerical_RMS_common_conditions.csv', index=False)
    return out


def hatch(ax, patch, color, spacing=0.09, lw=0.6):
    """45-degree lines clipped geometrically to a bar (visible in every PDF viewer)."""
    x0, y0, w, h = patch.get_x(), patch.get_y(), patch.get_width(), patch.get_height()
    tr = ax.transData; inv = tr.inverted()
    (X0, Y0), (X1, Y1) = tr.transform((x0, y0)), tr.transform((x0 + w, y0 + h))
    step = spacing * ax.figure.dpi
    for c in np.arange(X0 - (Y1 - Y0), X1, step):
        ya, yb = max(Y0, Y0 + X0 - c), min(Y1, Y0 + X1 - c)
        if yb > ya:
            p = inv.transform([(c + ya - Y0, ya), (c + yb - Y0, yb)])
            ax.add_line(Line2D(p[:, 0], p[:, 1], color=color, lw=lw, solid_capstyle='butt', zorder=3))


class HatchHandler(HandlerPatch):
    def create_artists(self, legend, orig, xd, yd, w, h, fs, trans):
        grey = (0.28, 0.28, 0.28)
        arts = [Rectangle((xd, yd), w, h, facecolor=(*grey, 0.10), edgecolor=grey, lw=0.8,
                          transform=trans)]
        for t in np.linspace(-h, w, 6)[1:-1]:
            ya, yb = max(0, -t), min(h, w - t)
            if yb > ya:
                arts.append(Line2D([xd + t + ya, xd + t + yb], [yd + ya, yd + yb], color=grey,
                                   lw=0.6, transform=trans))
        return arts


def plot_rms(rms):
    with plt.rc_context({'font.size': 12}):
        col = {'SWT': (0.6, 0.6, 0.6), 'Walker': (0, 72 / 255, 81 / 255),
               'Goodman': (130 / 255, 51 / 255, 32 / 255)}
        W, GAP = 0.135, 0.02
        fig, ax = plt.subplots(figsize=(5.24, 3.76))
        ax.set_xlim(-0.6, 2.6); ax.set_ylim(0, 0.125)
        hatched = []
        for i, m in enumerate(METHODS):
            xs = i - 2.5 * W - GAP + np.array([0, W, 2 * W + GAP, 3 * W + GAP,
                                               4 * W + 2 * GAP, 5 * W + 2 * GAP])
            k = 0
            for c in CORRECTIONS:
                for ref in ['cycle', 'global']:
                    v = float(rms[(rms.reference == ref) & (rms.method == m) & (rms['corr'] == c)].rms_log10.iloc[0])
                    face = (*col[c], 0.5) if ref == 'cycle' else (*col[c], 0.10)
                    b = ax.bar(xs[k] + W / 2, v, width=W, color=face, edgecolor=col[c], linewidth=0.8, zorder=2)[0]
                    if ref == 'global':
                        hatched.append((b, col[c]))
                    k += 1
        fig.canvas.draw()
        for b, c in hatched:
            hatch(ax, b, c)
        ax.set_xticks(range(3)); ax.set_xticklabels(METHODS)
        ax.set_xlabel('Spectral method', fontsize=14)
        ax.set_ylabel(r'RMS logarithmic difference, $s^{\mathrm{RFC}}_{\log,D}$', fontsize=14)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis='x', length=0)
        ax.yaxis.grid(True, color=(0.93, 0.93, 0.93), lw=0.6, zorder=0); ax.set_axisbelow(True)
        h1 = [Patch(facecolor=(*col[c], 0.5), edgecolor=col[c], lw=0.8, label=c) for c in CORRECTIONS]
        fig.legend(handles=h1, loc='upper center', ncol=3, frameon=False,
                   bbox_to_anchor=(0.56, 1.075), fontsize=14, handlelength=2.0)
        solid = Patch(facecolor=(0.28, 0.28, 0.28, 0.5), edgecolor=(0.28, 0.28, 0.28), lw=0.8,
                      label='Cycle-mean RFC')
        hp = Patch(label='Global-mean RFC')
        fig.legend(handles=[solid, hp], loc='upper center', ncol=2, frameon=False,
                   bbox_to_anchor=(0.56, 0.99), fontsize=12, handlelength=2.0,
                   handler_map={hp: HatchHandler()})
        save(fig, 'Numerical_error_log_RMS_both_RFC')


# Fig. 14: cycle-mean to global-mean RFC damage ratio Q, one panel per IEC case
# (mean +/- sample SD over the independent histories).
def plot_mean_ratio():
    rc = {'font.size': 13, 'axes.labelsize': 13, 'axes.titlesize': 13, 'legend.fontsize': 12,
          'xtick.labelsize': 11, 'ytick.labelsize': 11}
    styles = {'SWT': ('#009EB4', 'o'), 'Walker': ('#004851', 's'), 'Goodman': ('#823320', '^')}
    rows = []
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)
        for ax, case in zip(axes.flat, IEC_CASES):
            for corr, (color, marker) in styles.items():
                g = td[(td.Case == case) & (td['corr'] == corr)]
                st = g.groupby('R_ref').agg(x=('Sm_over_sigma', 'mean'),
                                            mean=('ratio_cycle_global', 'mean'),
                                            std=('ratio_cycle_global', 'std'),
                                            n=('ratio_cycle_global', 'count')).reset_index()
                rows += [dict(Case=case, corr=corr, **r) for r in st.to_dict('records')]
                ok = np.isfinite(st['mean'].to_numpy())
                ax.errorbar(st.x[ok], st['mean'][ok], yerr=st['std'][ok], color=color, marker=marker,
                            markersize=4, linewidth=1.2, elinewidth=.8, capsize=2, capthick=.8,
                            label=corr, zorder=3)
            ax.axhline(1, color='.4', linestyle='--', linewidth=.9, zorder=0)
            ax.set_title(case, fontweight='bold', pad=8)
            ax.set_xlabel(r'$S_{m,c}/\sigma$')
            ax.set_ylim(.98, 1.15); ax.yaxis.set_major_locator(MultipleLocator(.05))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f'{v:.2f}'.rstrip('0').rstrip('.')))
            ax.grid(axis='y', linewidth=.45, alpha=.2); ax.spines[['top', 'right']].set_visible(False)
            ax.tick_params(direction='out', length=4, width=.8)
        for ax in axes[:, 0]:
            ax.set_ylabel(r'$Q=d_{\mathrm{TD,cycle}}/d_{\mathrm{TD,global}}$')
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=3, loc='lower center', bbox_to_anchor=(.5, .015),
                   frameon=False, columnspacing=2)
        fig.subplots_adjust(left=.085, right=.99, top=.95, bottom=.14, wspace=.13, hspace=.38)
        save(fig, 'Numerical_cycle_mean_ratio_precision')
    pd.DataFrame(rows).to_csv(DERIVED / 'numerical_mean_ratios.csv', index=False)


def tables():
    g = data.groupby(['Case', 'Material', 'R_ref', 'corr', 'method'])
    dev = g.agg(N=('z_cycle', 'size'), N_valid=('z_cycle', 'count'),
                mean_z_cycle=('z_cycle', 'mean'), SD_z_cycle=('z_cycle', 'std'),
                mean_z_global=('z_global', 'mean'), SD_z_global=('z_global', 'std'),
                mean_Q_cycle_over_global=('ratio_cycle_global', 'mean'),
                SD_Q_cycle_over_global=('ratio_cycle_global', 'std')).reset_index()
    dev.to_csv(DERIVED / 'numerical_FD_deviations_by_condition.csv', index=False, float_format='%.6f')
    main = chars[chars.duration_s == 3600] if 'duration_s' in chars else chars
    main.groupby('Case', sort=False)[['alpha1_welch', 'alpha2_welch', 'mr_std_over_Sa_mean']].agg(
        ['mean', 'std']).to_csv(DERIVED / 'numerical_loading_descriptors.csv')


if __name__ == '__main__':
    plot_spectra()
    for case in IEC_CASES + ['NB-control']:
        fig = plot_parity(wide_case(case, 'cycle'), case)
        save(fig, 'Fig8_parity_T2_precision' if case == 'T2' else
             'Parity_NB_control_precision' if case == 'NB-control' else
             f'Appendix_parity_{case}_precision')
    plot_baseline()
    plot_rms(rms_common())
    plot_mean_ratio()
    tables()
    print(f'Figures written to {FIGURES}; tables written to {DERIVED}')
