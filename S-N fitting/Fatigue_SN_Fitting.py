# -*- coding: utf-8 -*-
"""Basquin calibration following the Dowling regression.

Run: python Fatigue_SN_Fitting.py
Place Test_data.txt beside this script. Requires numpy, pandas and matplotlib.
Run-outs are shown but excluded from fitting. 
USE_2NF selects reversals (True) or cycles (False); coefficients depend on this
convention, while the fitted physical S-N curve remains the same.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

# ============================================================
# 1. SETTINGS
# ============================================================
USE_2NF = True
SU_MPA = 572.0
DATA_FILE = Path(__file__).resolve().parent / 'Test_data.txt'
SHOW_FIGURES = True
MAIN_FIGURE_MODE = 'triptych'


plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral'],
    'mathtext.fontset': 'stix', 'font.size': 15,
    'axes.labelsize': 15, 'axes.titlesize': 15,
    'legend.fontsize': 15, 'xtick.labelsize': 14,
    'ytick.labelsize': 14, 'axes.linewidth': 0.8,
    'figure.dpi': 100
})

CORRECTION_COLOURS = {'SWT': '#009EB4', 'Walker': '#004851', 'Goodman': '#823320'}
RUNOUT_COLOUR = '0.55'
FAIL_MARKER = 'o'
RUNOUT_MARKER = '>'
LINEWIDTH = 1.6
POINT_SIZE = 38

# ============================================================
# 2. DATA AND EQUIVALENT STRESSES
# ============================================================
def read_data(path):
    df = pd.read_csv(path, sep='\t', engine='python')
    for col in ['R', 'Smax', 'Nf', '2Nf']:
        df[col] = pd.to_numeric(df[col], errors='raise')
    if 'Runout' not in df:
        df['Runout'] = 'No'
    df['Runout'] = df['Runout'].fillna('No').astype(str).str.strip()
    df['IsRunout'] = df['Runout'].str.lower().eq('yes')
    return df


def equivalent_stress(df, model, gamma=None, su=SU_MPA):
    r = df['R'].to_numpy(dtype=float)
    smax = df['Smax'].to_numpy(dtype=float)
    sa = smax * (1.0 - r) / 2.0
    sm = smax * (1.0 + r) / 2.0
    if model == 'Walker':
        stress = smax * ((1.0 - r) / 2.0) ** gamma
    elif model == 'SWT':
        stress = np.sqrt(smax * sa)
    elif model == 'Goodman':
        denom = 1.0 - sm / su
        if np.any(denom <= 0):
            raise ValueError('Goodman correction invalid: mean stress >= ultimate strength.')
        stress = sa / denom
    else:
        raise ValueError('Unknown model: ' + model)
    if np.any(~np.isfinite(stress)) or np.any(stress <= 0):
        raise ValueError('All equivalent stresses must be positive and finite.')
    return stress

# ============================================================
# 3. REGRESSION (LOG LIFE AS DEPENDENT VARIABLE)
# ============================================================
def inverse_basquin_fit(stress, life):
    x = np.log10(np.asarray(stress, dtype=float))
    y = np.log10(np.asarray(life, dtype=float))
    m, d = np.polyfit(x, y, 1)
    y_hat = m * x + d
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - np.sum((y - y_hat) ** 2) / ss_tot if ss_tot > 0 else np.nan
    return {'b': 1.0 / m, 'sigma_f': 10.0 ** (-d / m), 'R2': r2, 'm': m, 'd': d}


def walker_fit(df, life_col):
    failures = df.loc[~df['IsRunout']]
    smax = failures['Smax'].to_numpy(dtype=float)
    r = failures['R'].to_numpy(dtype=float)
    life = failures[life_col].to_numpy(dtype=float)
    if np.any(smax <= 0) or np.any((1.0 - r) / 2.0 <= 0) or np.any(life <= 0):
        raise ValueError('Smax, life and (1-R)/2 must be positive.')
    x1 = np.log10(smax)
    x2 = np.log10((1.0 - r) / 2.0)
    y = np.log10(life)
    X = np.column_stack([x1, x2, np.ones_like(x1)])
    coeffs, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank < 3:
        raise ValueError('Insufficient independent data to fit Walker gamma.')
    m1, m2, d = coeffs
    y_hat = X @ coeffs
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - np.sum((y - y_hat) ** 2) / ss_tot if ss_tot > 0 else np.nan
    return {'b': 1.0 / m1, 'gamma': m2 / m1, 'sigma_f': 10.0 ** (-d / m1),
            'R2': r2, 'm1': m1, 'm2': m2, 'd': d}

# ============================================================
# 4. HELPERS
# ============================================================

def format_axes(ax, boxed=False):
    for spine in ax.spines.values():
        spine.set_visible(boxed or spine.spine_type not in ('top', 'right'))
        spine.set_linewidth(0.8)
    ax.tick_params(direction='out', length=4, width=0.8)
    ax.grid(True, which='major', linewidth=0.45, alpha=0.16, zorder=0)
    ax.grid(True, which='minor', linewidth=0.25, alpha=0.07, zorder=0)


def fit_annotation(model, fit):
    """Equation and inverse-regression quality, following the original plot."""
    life_symbol = r'2N_f' if USE_2NF else r'N_f'
    eq = (rf'$S_{{\mathrm{{ar}}}}={fit["sigma_f"]:.2f}'
          rf'({life_symbol})^{{{fit["b"]:.3f}}}$')
    if model in ('SWT', 'Walker'):
        gamma = 0.5 if model == 'SWT' else fit['gamma']
        eq += '\n' + rf'$\gamma={gamma:.5f}$'
    eq += '\n' + rf'$R^2_{{\log N}}={fit["R2"]:.3f}$'
    return eq


def plot_single_panel(ax, df, life_col, x_curve, model, fit, x_label, y_limits=None):
    """Match the original S–N plot's boxed axes and regression inset."""
    colour = CORRECTION_COLOURS[model]
    failures = df.loc[~df['IsRunout']]
    runouts = df.loc[df['IsRunout']]

    ax.scatter(failures[life_col], failures[f'Sar_{model}'], s=POINT_SIZE,
               marker='o', facecolor=colour, edgecolor=colour,
               linewidth=0.6, zorder=3, label='Failure')
    if len(runouts):
        ax.scatter(runouts[life_col], runouts[f'Sar_{model}'], s=POINT_SIZE,
                   marker='>', facecolor=RUNOUT_COLOUR, edgecolor=RUNOUT_COLOUR,
                   linewidth=0.6, zorder=3, label='Run-out')

    ax.plot(x_curve, fit['sigma_f'] * x_curve ** fit['b'], '--', color='black',
            linewidth=1.0, zorder=2, label='Basquin fit')
    ax.set_xscale('log')
    ax.set_xlim(4e4 if USE_2NF else 2e4, 7e6 if USE_2NF else 3.5e6)
    ax.set_xlabel(x_label)
    if y_limits is not None:
        ax.set_ylim(*y_limits)
    ax.set_title(model, pad=7, fontweight='normal')
    format_axes(ax, boxed=True)
    ax.text(0.04, 0.05, fit_annotation(model, fit),
            transform=ax.transAxes, ha='left', va='bottom',
            fontsize=13, linespacing=1.05, zorder=5,
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                      edgecolor='black', linewidth=0.8))


def plot_triptych(df, fits, life_col):
    x_min = 4e4 if USE_2NF else 2e4
    x_max = 7e6 if USE_2NF else 3.5e6
    x_curve = np.logspace(np.log10(x_min), np.log10(x_max), 400)
    x_label = r'Reversals, $2N_{\mathrm{f}}$' if USE_2NF else r'Cycles to failure, $N_{\mathrm{f}}$'

    # The same y range in each panel, following the supplied example.
    y_all = np.concatenate([df[f'Sar_{m}'].to_numpy(dtype=float) for m in ('SWT', 'Walker', 'Goodman')])
    y_min = min(150.0, np.floor(np.min(y_all) / 10) * 10 - 10)
    y_max = max(360.0, np.ceil(np.max(y_all) / 10) * 10 + 10)

    fig, axs = plt.subplots(1, 3, figsize=(12.0, 4.1), sharex=True, sharey=True)
    for i, model in enumerate(('SWT', 'Walker', 'Goodman')):
        plot_single_panel(axs[i], df, life_col, x_curve, model, fits[model],
                          x_label, y_limits=(y_min, y_max))
        if i == 0:
            axs[i].set_ylabel(r'$S_{\mathrm{ar}}$ [MPa]')
        if model == 'SWT':
            handles, labels = axs[i].get_legend_handles_labels()

    legend_handles = [
        Line2D([], [], linestyle='none', marker='o', markerfacecolor='none',
               markeredgecolor='black', markersize=6, label='Failure'),
        Line2D([], [], linestyle='none', marker='>', markerfacecolor=RUNOUT_COLOUR,
               markeredgecolor=RUNOUT_COLOUR, markersize=6, label='Run-out'),
        Line2D([], [], linestyle='--', color='black', linewidth=1.0, label='Basquin fit')
    ]
    fig.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, 1.03),
               ncol=3, frameon=False, columnspacing=1.2, handlelength=1.4, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.1)
    return fig



def export_fit_table(fits):
    rows = []
    for model in ('SWT', 'Walker', 'Goodman'):
        fit = fits[model]
        rows.append({
            'Model': model,
            "sigma_f_MPa": fit['sigma_f'],
            'b': fit['b'],
            'gamma': fit.get('gamma', 0.5 if model == 'SWT' else np.nan),
            'R2_logN': fit['R2']
        })
    df_out = pd.DataFrame(rows)

    return df_out

# ============================================================
# 5. FIT ALL MODELS AND PLOT
# ============================================================
def main():
    df = read_data(DATA_FILE)
    life_col = '2Nf' if USE_2NF else 'Nf'
    failures = df.loc[~df['IsRunout']]
    if len(failures) < 3:
        raise ValueError('At least three failure tests are required.')
    if np.any(df[life_col].to_numpy(dtype=float) <= 0):
        raise ValueError('Fatigue life must be positive.')

    fits = {'Walker': walker_fit(df, life_col)}
    for model in ('SWT', 'Goodman'):
        stress_failure = equivalent_stress(failures, model)
        fits[model] = inverse_basquin_fit(stress_failure, failures[life_col])

    for model in fits:
        df[f'Sar_{model}'] = equivalent_stress(df, model, gamma=fits['Walker']['gamma'] if model == 'Walker' else None)

    print('\nDowling-type regression: log10(life) as dependent variable')
    print('Life convention:', life_col, '| Failures:', len(failures), '| Run-outs:', int(df['IsRunout'].sum()))
    print('Goodman ultimate strength Su = {:.2f} MPa'.format(SU_MPA))
    print('{:<10} {:>16} {:>12} {:>12} {:>12}'.format('Model', "sigma_f' [MPa]", 'b', 'gamma', 'R2'))
    for model in ('SWT', 'Walker', 'Goodman'):
        fit = fits[model]
        gamma_text = '{:.6f}'.format(fit['gamma']) if model == 'Walker' else ('0.500000' if model == 'SWT' else 'N/A')
        print('{:<10} {:>16.3f} {:>12.6f} {:>12} {:>12.5f}'.format(
            model, fit['sigma_f'], fit['b'], gamma_text, fit['R2']))

    fit_table = export_fit_table(fits)
    print('\nFitted parameters')
    print(fit_table.to_string(index=False, float_format=lambda x: f'{x:.6f}'))

    if MAIN_FIGURE_MODE == 'triptych':
        plot_triptych(df, fits, life_col)
    else:
        raise ValueError('Unknown MAIN_FIGURE_MODE.')

    if SHOW_FIGURES:
        plt.show()


if __name__ == '__main__':
    main()
