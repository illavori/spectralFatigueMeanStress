# -*- coding: utf-8 -*-
"""Experimental results figures for the manuscript.

Four figures only: experimental/predicted parity (two panels), FD/RFC
logarithmic difference, experimental logarithmic error and FD/RFC
appendix parity (two panels). Predictions are input values, not recalculated.
Displays figures only. Does not save figures or produce output files.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

# Figure output
SAVE_FIGURES = False
SAVE_DIR = Path('fatigue_results_plots')
SHOW_FIGURES = True

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral'],
                     'mathtext.fontset': 'stix', 'font.size': 13,
                     'axes.labelsize': 13, 'axes.titlesize': 13,
                     'legend.fontsize': 11, 'xtick.labelsize': 11,
                     'ytick.labelsize': 11, 'axes.linewidth': 0.8,
                     'figure.dpi': 100})

# Data order for each test: [Experimental, RFC, NB, TB, DK]

data_swt = {
    "VA1-CM3": [74783, 112934, 82054, 88616, 83548],
    "VA1-CM4": [84634, 153740, 137321, 149117, 139810],
    "VA1-CM5": [166708, 415345, 383652, 418184, 390979],
    "VA2-CM2": [125662, 216755, 117207, 124405, 120430],
    "VA2-CM3": [90875, 153521, 125805, 136343, 128107],
    "VA2-CM4": [139497, 236102, 227619, 248222, 231998],
    "VA3-CM1": [209089, 375013, 235991, 251889, 241755],
    "VA3-CM2": [158609, 334320, 264754, 284969, 269780],
    "VA3-CM3": [220737, 441051, 434716, 471486, 442652],
    "VA3-CM4": [499077, 944729, 913984, 988754, 930597],
    "VA4-CM1": [874671, 1053748, 929614, 993323, 948011],
    "VA4-CM2": [904118, 1198758, 1189783, 1273211, 1212306],
    "VA4-CM3": [1209786, 2378437, 2369549, 2543681, 2412574],
}

data_walker = {
    "VA1-CM3": [74783, 113187, 82250, 88825, 83747],
    "VA1-CM4": [84634, 153939, 137513, 149322, 140006],
    "VA1-CM5": [166708, 415128, 383508, 418015, 390832],
    "VA2-CM2": [125662, 217433, 117580, 124798, 120813],
    "VA2-CM3": [90875, 153875, 126107, 136667, 128414],
    "VA2-CM4": [139497, 236403, 227921, 248544, 232306],
    "VA3-CM1": [209089, 376556, 236945, 252904, 242734],
    "VA3-CM2": [158609, 335512, 265695, 285975, 270739],
    "VA3-CM3": [220737, 442137, 435793, 472642, 443748],
    "VA3-CM4": [499077, 945826, 915086, 989923, 931719],
    "VA4-CM1": [874671, 1058612, 933835, 997816, 952318],
    "VA4-CM2": [904118, 1203559, 1194530, 1278269, 1217145],
    "VA4-CM3": [1209786, 2385018, 2376076, 2550637, 2419222],
}

data_goodman = {
    "VA1-CM3": [74783, 59387, 29275, 31653, 29811],
    "VA1-CM4": [84634, 116406, 92863, 100975, 94549],
    "VA1-CM5": [166708, 423877, 388292, 423858, 395708],
    "VA2-CM2": [125662, 104668, 24705, 26239, 25433],
    "VA2-CM3": [90875, 83041, 50629, 54939, 51560],
    "VA2-CM4": [139497, 188934, 171230, 186999, 174532],
    "VA3-CM1": [209089, 128626, 32321, 34525, 33161],
    "VA3-CM2": [158609, 135661, 65397, 70464, 66661],
    "VA3-CM3": [220737, 297531, 267481, 290478, 272391],
    "VA3-CM4": [499077, 1057779, 953517, 1032771, 970922],
    "VA4-CM1": [874671, 457405, 265594, 284045, 271085],
    "VA4-CM2": [904118, 720255, 626426, 670976, 638684],
    "VA4-CM3": [1209786, 3254947, 2949577, 3169564, 3004120],
}

CORRECTIONS = {"SWT": data_swt, "Goodman": data_goodman}  # Walker retained above for reference only



METHODS = ('RFC', 'NB', 'TB', 'DK')
FD_METHODS = ('NB', 'TB', 'DK')
INDEX = {'RFC': 1, 'NB': 2, 'TB': 3, 'DK': 4}
COLORS = {'RFC': '#823320', 'NB': '#009EB4', 'TB': '#999999', 'DK': '#004851'}
MARKERS = {'RFC': 's', 'NB': 'D', 'TB': 'o', 'DK': '^'}


def save_figure(fig, name):
    if SAVE_FIGURES:
        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(SAVE_DIR / (name + '.pdf'), bbox_inches='tight')
        fig.savefig(SAVE_DIR / (name + '.png'), dpi=300, bbox_inches='tight')


def validate_data():
    tests = list(data_swt)
    for correction, data in CORRECTIONS.items():
        if list(data) != tests:
            raise ValueError(f'Tests or ordering differ for {correction}')
        vals = np.asarray(list(data.values()), dtype=float)
        if vals.shape != (len(tests), 5) or not np.all(np.isfinite(vals) & (vals > 0)):
            raise ValueError(f'Invalid fatigue-life values for {correction}')
        if not np.array_equal(vals[:, 0], np.asarray(list(data_swt.values()))[:, 0]):
            raise ValueError('Experimental lives must match between corrections')


def parity_axes(ax, xlabel, ylabel, lower=1e4, upper=1e7):
    x = np.geomspace(lower, upper, 300)
    ax.plot(x, x, color='black', lw=1.0, zorder=1)
    for fac, style in [(2, '--'), (0.5, '--'), (3, ':'), (1/3, ':')]:
        ax.plot(x, fac*x, color='0.55', ls=style, lw=0.7, zorder=1)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(lower, upper); ax.set_ylim(lower, upper)
    ticks = [1e4, 1e5, 1e6, 1e7]
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_aspect('equal', adjustable='box')
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)
    ax.grid(True, which='major', lw=0.45, alpha=0.20)
    ax.grid(True, which='minor', lw=0.35, alpha=0.10)
    ax.tick_params(which='both', direction='in')


def save_individual_parity_panels(reference='experimental'):
    """Save the SWT and Goodman parity panels as independent figures."""
    if reference not in ('experimental', 'rfc'):
        raise ValueError('Unknown reference')
    methods = METHODS if reference == 'experimental' else FD_METHODS
    x_label = (r'Experimental cycles, $N_{f,\mathrm{exp}}$' if reference == 'experimental'
               else r'RFC cycles, $N_{f,\mathrm{RFC}}$')
    y_label = (r'Predicted cycles, $N_{f,\mathrm{pred}}$' if reference == 'experimental'
               else r'FD cycles, $N_{f,\mathrm{FD}}$')
    prefix = ('Parity_experimental_vs_predicted' if reference == 'experimental'
              else 'Parity_FD_vs_RFC_appendix')

    for correction, data in CORRECTIONS.items():
        fig, ax = plt.subplots(figsize=(5.0, 4.6))
        values = np.asarray(list(data.values()), dtype=float)
        x = values[:, 0] if reference == 'experimental' else values[:, INDEX['RFC']]
        parity_axes(ax, x_label, y_label)
        for method in methods:
            ax.scatter(x, values[:, INDEX[method]], marker=MARKERS[method], s=58 if method == 'RFC' else 42,
                       facecolor=to_rgba(COLORS[method], 0.65), edgecolor=COLORS[method],
                       linewidth=0.7, label=method, zorder=3)
        # ax.set_title(correction, pad=8, fontweight='bold')
        ax.legend(loc='upper left', frameon=False, ncol=1, borderpad=0.2,
                  labelspacing=0.25, handletextpad=0.4)
        fig.tight_layout()
        save_figure(fig, f'{prefix}_{correction}')


def parity_figure(reference='experimental'):
    """Two panels: SWT and Goodman, with all four models or only FD models."""
    if reference not in ('experimental', 'rfc'):
        raise ValueError('Unknown reference')
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.6), sharex=True, sharey=True)
    methods = METHODS if reference == 'experimental' else FD_METHODS
    x_label = (r'Experimental cycles, $N_{f,\mathrm{exp}}$' if reference == 'experimental'
               else r'RFC cycles, $N_{f,\mathrm{RFC}}$')
    y_label = (r'Predicted cycles, $N_{f,\mathrm{pred}}$' if reference == 'experimental'
               else r'FD cycles, $N_{f,\mathrm{FD}}$')
    for j, (ax, (correction, data)) in enumerate(zip(axs, CORRECTIONS.items())):
        values = np.asarray(list(data.values()), dtype=float)
        x = values[:, 0] if reference == 'experimental' else values[:, INDEX['RFC']]
        parity_axes(ax, x_label, y_label if j == 0 else None)
        for method in methods:
            ax.scatter(x, values[:, INDEX[method]], marker=MARKERS[method], s=42,
                       facecolor=to_rgba(COLORS[method], 0.65), edgecolor=COLORS[method],
                       linewidth=0.7, label=method, zorder=3)
        ax.set_title(correction, pad=8, fontweight='bold')
    handles = [Line2D([], [], linestyle='none', marker=MARKERS[m], markersize=6,
                      markerfacecolor=to_rgba(COLORS[m], 0.65),
                      markeredgecolor=COLORS[m], label=m) for m in methods]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.02),
               ncol=len(methods), frameon=False, columnspacing=1.4, handletextpad=0.4)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.14, top=0.85, wspace=0.17)
    save_figure(fig, 'Parity_experimental_vs_predicted_SWT_Goodman' if reference == 'experimental'
                else 'Parity_FD_vs_RFC_appendix_SWT_Goodman')
    return fig


def calculate_log_metrics():
    """RMS log10 difference with either experimental life or RFC as reference."""
    rows = []
    for corr, data in CORRECTIONS.items():
        v = np.asarray(list(data.values()), dtype=float)
        for method in METHODS:
            pred = v[:, INDEX[method]]
            e_exp = np.log10(pred / v[:, 0])
            e_rfc = np.log10(pred / v[:, INDEX['RFC']])
            rows.append({'Correction': corr, 'Method': method,
                         's_exp': float(np.sqrt(np.mean(e_exp**2))),
                         's_rfc': float(np.sqrt(np.mean(e_rfc**2)))})
    return pd.DataFrame(rows)


def plot_log_summary(metrics, reference):
    if reference not in ('exp', 'rfc'):
        raise ValueError('Unknown reference')
    methods = METHODS if reference == 'exp' else FD_METHODS
    col = 's_exp' if reference == 'exp' else 's_rfc'
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    x = np.arange(len(CORRECTIONS)); width = 0.10 if reference == 'exp' else 0.12
    for i, method in enumerate(methods):
        yy = [metrics.loc[(metrics.Correction == corr) & (metrics.Method == method), col].iloc[0]
              for corr in CORRECTIONS]
        xpos = x + (i - (len(methods)-1)/2)*width
        ax.bar(xpos, yy, width=width, facecolor=to_rgba(COLORS[method], 0.50),
               edgecolor=COLORS[method], linewidth=0.8, label=method, zorder=3)
    ax.set_xticks(x, list(CORRECTIONS))
    ax.set_xlabel('Mean-stress correction')
    ax.set_ylabel(r'Logarithmic error, $s_{\log,N}^{\mathrm{exp}}$' if reference == 'exp'
                  else r'Logarithmic difference, $s_{\log,N}^{\mathrm{RFC}}$')
    ax.set_ylim(0, max(0.05, float(metrics[col].max())*1.16))
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.grid(axis='y', lw=0.45, alpha=0.15); ax.set_axisbelow(True)
    ax.tick_params(direction='out', length=4, width=0.8)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=len(methods),
              frameon=False, columnspacing=1.0, handlelength=1.2)
    fig.tight_layout()
    save_figure(fig, 'Accuracy_slogN_experimental_SWT_Goodman' if reference == 'exp'
                else 'RFC_difference_slogN_SWT_Goodman')
    return fig


def main():
    plt.close('all')
    validate_data()
    parity_figure('experimental')
    metrics = calculate_log_metrics()
    print('\nRMS logarithmic differences (based on the supplied lifetime predictions):')
    print(metrics.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    plot_log_summary(metrics, 'rfc')
    plot_log_summary(metrics, 'exp')
    parity_figure('rfc')  # Appendix of manuscript
    if SHOW_FIGURES:
        plt.show()
    return metrics


if __name__ == '__main__':
    main()
