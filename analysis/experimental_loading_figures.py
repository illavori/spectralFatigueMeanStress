# -*- coding: utf-8 -*-
"""Loading-quality figures of the experimental campaign (Section 4.4).

  Fig. 5  Experimental_clipping.pdf                   estimated percentage of clipped loading cycles
  Fig. 6  Experimental_amplitude_distributions.pdf    measured rainflow force-amplitude distributions

Inputs in results/experimental/:
  clipping_summary.csv     clipped-cycle percentages estimated from the recorded histories
                           (trough reconstruction using the measured oscillation centre)
  amplitude_histograms.csv count-weighted rainflow force-amplitude densities in 0.25 kN bins and the
                           complete Rayleigh density for the prescribed mean amplitude
                           (the prescribed amplitudes were limited to 2.5 times that value)
Run from the repository root:  python analysis/experimental_loading_figures.py
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results' / 'experimental'
FIGURES = ROOT / 'figures'
FIGURES.mkdir(exist_ok=True)
MEANS = {'CM1': 16, 'CM2': 14, 'CM3': 10, 'CM4': 6, 'CM5': 0}          # prescribed mean force [kN]
AMPS = {'VA1': 7.25, 'VA2': 6.50, 'VA3': 5.00, 'VA4': 3.50}            # prescribed mean amplitude [kN]


def clipping_figure():
    data = pd.read_csv(DATA / 'clipping_summary.csv').set_index('Test')
    rc = {'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral'],
          'mathtext.fontset': 'stix', 'font.size': 9, 'pdf.fonttype': 42}
    with plt.rc_context(rc):
        matrix = np.full((4, 5), np.nan)
        for va in range(1, 5):
            for cm in range(1, 6):
                name = f'VA{va}-CM{cm}'
                if name in data.index:
                    matrix[va - 1, cm - 1] = data.loc[name, 'Estimated_clipped_cycle_fraction_pct']
        cmap = LinearSegmentedColormap.from_list('clipping', ['white', '#bce9ee', '#009fb5'])
        cmap.set_bad('#e6e6e6')
        fig, ax = plt.subplots(figsize=(4.0, 2.8))
        im = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=0, vmax=25, aspect='auto')
        ax.set_xticks(range(5), [f'CM{i + 1}\n{MEANS[f"CM{i + 1}"]} kN' for i in range(5)])
        ax.set_yticks(range(4), [f'VA{i + 1} ({AMPS[f"VA{i + 1}"]:.2f} kN)' for i in range(4)])
        ax.set_xlabel('Prescribed mean force'); ax.set_ylabel('Prescribed mean amplitude')
        ax.set_xticks(np.arange(-.5, 5, 1), minor=True); ax.set_yticks(np.arange(-.5, 4, 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=1)
        ax.tick_params(which='minor', bottom=False, left=False)
        for i in range(4):
            for j in range(5):
                v = matrix[i, j]
                ax.text(j, i, '—' if np.isnan(v) else f'{v:.1f}%', ha='center', va='center', fontsize=10)
        fig.colorbar(im, ax=ax, pad=.03).set_label('Clipped loading cycles [%]')
        fig.tight_layout()
        fig.savefig(FIGURES / 'Experimental_clipping.pdf')
        fig.savefig(FIGURES / 'Experimental_clipping.png', dpi=180)
        plt.close(fig)


def amplitude_figure():
    d = pd.read_csv(DATA / 'amplitude_histograms.csv')
    rc = {'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix',
          'font.size': 10, 'axes.linewidth': 0.8, 'pdf.fonttype': 42}
    colours = {'CM1': '#823320', 'CM2': '#C77D2E', 'CM3': '#009EB4', 'CM4': '#004851', 'CM5': '#7F7F7F'}

    def rebin(g, k=2):  # 0.25 kN bins merged to 0.5 kN
        n = len(g) // k * k; g = g.iloc[:n]
        left = g.Bin_left_kN.to_numpy()[::k]; right = g.Bin_right_kN.to_numpy()[k - 1::k]
        m = g.Measured_density_per_kN.to_numpy().reshape(-1, k).mean(1)
        t = g.Target_density_per_kN.to_numpy().reshape(-1, k).mean(1)
        return (left + right) / 2, m, t

    with plt.rc_context(rc):
        fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True)
        for ax, va in zip(axs.flat, ['VA1', 'VA2', 'VA3', 'VA4']):
            tests = [t for t in d.Test.unique() if t.startswith(va)]
            # Curves drawn first lie underneath and are thicker, so overlapping curves stay visible.
            widths = np.linspace(1.5, 0.8, len(tests)) if len(tests) > 1 else [1.2]
            for z, (t, lw) in enumerate(zip(tests, widths)):
                cm = t.split('-')[1]
                x, m, tgt = rebin(d[d.Test == t])
                ax.step(x, m, where='mid', color=colours[cm], lw=lw, zorder=2 + z,
                        label=f'{cm} ({MEANS[cm]} kN)')
            ax.plot(x, tgt, '--', color='black', lw=0.9, zorder=10, label='Rayleigh reference')
            ax.set_title(f'{va} ($\\overline{{F_a}}$ = {AMPS[va]:.2f} kN)', fontsize=10, pad=3)
            ax.set_xlim(0, 22); ax.grid(alpha=0.15, lw=0.5)
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)
            ax.legend(frameon=False, fontsize=8.5, loc='upper right', handlelength=1.6)
        for ax in axs[1]:
            ax.set_xlabel('Force amplitude [kN]')
        for ax in axs[:, 0]:
            ax.set_ylabel('Density [1/kN]')
        fig.tight_layout(w_pad=1.0, h_pad=0.8)
        fig.savefig(FIGURES / 'Experimental_amplitude_distributions.pdf', bbox_inches='tight')
        fig.savefig(FIGURES / 'Experimental_amplitude_distributions.png', dpi=220, bbox_inches='tight')
        plt.close(fig)


if __name__ == '__main__':
    clipping_figure()
    amplitude_figure()
    print(f'Figures written to {FIGURES}')
