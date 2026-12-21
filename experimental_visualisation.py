# -*- coding: utf-8 -*-
"""Experimental results figures for the manuscript.

Figures (revised manuscript numbering), with SAVE_FIGURES = True:
  Fig. 7     Parity_experimental_vs_predicted_SWT / _Goodman   predicted versus measured lives
  Fig. 8     RFC_difference_slogN_SWT_Goodman                  RMS log FD-RFC differences
  Fig. 9     Accuracy_slogN_experimental_SWT_Goodman           RMS log errors versus measured lives
  Fig. A.15  Parity_FD_vs_RFC_appendix_SWT / _Goodman          FD versus cycle-mean RFC lives
  Fig. A.16  the same files with suffix _global_mean_reference  (set RFC_REFERENCE = 'global')
Predictions are input values from experimental_postprocessing.py; they are not recalculated.
TB lives use the component formulation (spectral_fatigue.Tovo_Benasciutti_components).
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
# RFC reference for the RFC lives: 'cycle' (individual cycle means, main text) or
# 'global' (process mean assigned to every cycle, Fig. A.16).
RFC_REFERENCE = 'cycle'

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral'],
                     'mathtext.fontset': 'stix', 'font.size': 13,
                     'axes.labelsize': 13, 'axes.titlesize': 13,
                     'legend.fontsize': 11, 'xtick.labelsize': 11,
                     'ytick.labelsize': 11, 'axes.linewidth': 0.8,
                     'figure.dpi': 100})

# Data order for each test: [Experimental, RFC, NB, TB, DK]

data_swt = {
    "VA1-CM3": [74783, 112934, 82054, 87290.67409517431, 83548],
    "VA1-CM4": [84634, 153740, 137321, 147368.48772632092, 139810],
    "VA1-CM5": [166708, 415345, 383652, 418173.1778486872, 390979],
    "VA2-CM2": [125662, 216755, 117207, 122894.27267997195, 120430],
    "VA2-CM3": [90875, 153521, 125805, 134038.0997852908, 128107],
    "VA2-CM4": [139497, 236102, 227619, 244894.0213946916, 231998],
    "VA3-CM1": [209089, 375013, 235991, 247528.95491159227, 241755],
    "VA3-CM2": [158609, 334320, 264754, 279180.9403580735, 269780],
    "VA3-CM3": [220737, 441051, 434716, 462115.5366571241, 442652],
    "VA3-CM4": [499077, 944729, 913984, 975035.5405763594, 930597],
    "VA4-CM1": [874671, 1053748, 929614, 972206.539487896, 948011],
    "VA4-CM2": [904118, 1198758, 1189783, 1246414.867443425, 1212306],
    "VA4-CM3": [1209786, 2378437, 2369549, 2493584.9072972303, 2412574],
}

data_walker = {  # gamma = 0.4774 (Dowling et al., 2009)
    "VA1-CM3": [74783, 104683, 75823, 80648.84049231786, 77202],
    "VA1-CM4": [84634, 147241, 131164, 140780.54360817242, 133541],
    "VA1-CM5": [166708, 422735, 388832, 424160.03507878695, 396258],
    "VA2-CM2": [125662, 194501, 105311, 110385.04845900027, 108194],
    "VA2-CM3": [90875, 141957, 116077, 123646.18732722904, 118200],
    "VA2-CM4": [139497, 226084, 217705, 234251.3872067884, 221893],
    "VA3-CM1": [209089, 324986, 205460, 215378.1227646802, 210452],
    "VA3-CM2": [158609, 295420, 234380, 247005.93967983345, 238821],
    "VA3-CM3": [220737, 404814, 398959, 423933.5082716591, 406238],
    "VA3-CM4": [499077, 905367, 875027, 933419.171855791, 890929],
    "VA4-CM1": [874671, 896071, 793230, 828922.5570102563, 808855],
    "VA4-CM2": [904118, 1041065, 1034058, 1082486.8051394897, 1053567],
    "VA4-CM3": [1209786, 2152114, 2145609, 2256634.788078145, 2184502],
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

# Global-mean RFC lives (RFC_MEAN_STRESS_MODE = 'global' in experimental_postprocessing.py).
RFC_GLOBAL_LIVES = {
    "SWT": {
        "VA1-CM3": 104118.5,
        "VA1-CM4": 150205.4,
        "VA1-CM5": 417867.3,
        "VA2-CM2": 190337.3,
        "VA2-CM3": 144700.1,
        "VA2-CM4": 234623.0,
        "VA3-CM1": 333736.0,
        "VA3-CM2": 314413.3,
        "VA3-CM3": 436885.9,
        "VA3-CM4": 933843.5,
        "VA4-CM1": 1020781.0,
        "VA4-CM2": 1188063.1,
        "VA4-CM3": 2371191.0,
    },
    "Walker": {
        "VA1-CM3": 96138.9,
        "VA1-CM4": 143664.0,
        "VA1-CM5": 425443.1,
        "VA2-CM2": 169773.5,
        "VA2-CM3": 133412.5,
        "VA2-CM4": 224588.6,
        "VA3-CM1": 287867.8,
        "VA3-CM2": 277128.4,
        "VA3-CM3": 400788.9,
        "VA3-CM4": 894358.6,
        "VA4-CM1": 867030.2,
        "VA4-CM2": 1031344.9,
        "VA4-CM3": 2145252.7,
    },
    "Goodman": {
        "VA1-CM3": 46838.6,
        "VA1-CM4": 110054.1,
        "VA1-CM5": 426517.4,
        "VA2-CM2": 68762.3,
        "VA2-CM3": 69535.5,
        "VA2-CM4": 186669.9,
        "VA3-CM1": 77070.5,
        "VA3-CM2": 105648.9,
        "VA3-CM3": 290429.7,
        "VA3-CM4": 1038704.7,
        "VA4-CM1": 387429.8,
        "VA4-CM2": 695500.2,
        "VA4-CM3": 3231628.7,
    },
}
if RFC_REFERENCE == 'global':
    for _corr, _data in {"SWT": data_swt, "Walker": data_walker, "Goodman": data_goodman}.items():
        for _test, _vals in _data.items():
            _vals[1] = RFC_GLOBAL_LIVES[_corr][_test]



METHODS = ('RFC', 'NB', 'TB', 'DK')
FD_METHODS = ('NB', 'TB', 'DK')
INDEX = {'RFC': 1, 'NB': 2, 'TB': 3, 'DK': 4}
COLORS = {'RFC': '#823320', 'NB': '#009EB4', 'TB': '#999999', 'DK': '#004851'}
MARKERS = {'RFC': 's', 'NB': 'D', 'TB': 'o', 'DK': '^'}


def save_figure(fig, name):
    if RFC_REFERENCE == 'global':
        name += '_global_mean_reference'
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
    save_individual_parity_panels('experimental')  # Fig. 7 panels
    save_individual_parity_panels('rfc')           # Fig. A.15 (A.16 with RFC_REFERENCE = 'global')
    if SHOW_FIGURES:
        plt.show()
    return metrics


if __name__ == '__main__':
    main()
