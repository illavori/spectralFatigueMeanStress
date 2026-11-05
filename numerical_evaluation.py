# -*- coding: utf-8 -*-
"""Numerical evaluation of mean-stress-corrected spectral fatigue models.

Run: python numerical_evaluation.py
Keep spectral_fatigue.py in the same directory.
Requires numpy, scipy, pandas, matplotlib and rainflow.
Displays only manuscript/appendix figures and prints Tables 3-6;
Goodman uses PSD scaling; Material C is range-based; Table 4 shows the
amplitude-based coefficient. main() also returns the calculated data frames.
"""
import numpy as np
import pandas as pd
import scipy.signal as sig
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
import rainflow
import spectral_fatigue as fsm

T = 1000.0
rng_seed = 7
R_list = [-1.0, -0.5, 0.0, 0.1, 0.5, 0.7]
SEED_LIST = (1, 2, 3, 4, 5)
METHODS = ('NB', 'TB', 'DK')
CORRECTIONS = ('SWT', 'Walker', 'Goodman')

# Plot-only mode: no figures, tables or other files are saved.
# Figures: 8 (spectra), 9 (T2), 10 (baseline deviations), 11 (RMS),
# and Appendix B (S1, WV1, WV5a, AH1d, AH3a).

COLORS = {'NB': '#009EB4', 'TB': '#999999', 'DK': '#004851'}
CORRECTION_COLORS = {'SWT': '#999999', 'Walker': '#004851', 'Goodman': '#823320'}
R_MARKERS = {-1.0: 'o', -0.5: 'd', 0.0: 's', 0.1: '^', 0.5: '*', 0.7: 'P'}

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral'],
    'mathtext.fontset': 'stix', 'font.size': 14, 'axes.labelsize': 14,
    'axes.titlesize': 14, 'legend.fontsize': 14, 'xtick.labelsize': 12,
    'ytick.labelsize': 12, 'axes.linewidth': 0.8, 'figure.dpi': 100})

trapezoid = getattr(np, "trapezoid", None) or np.trapz

MATERIALS = {
    "S355": {
        "name": "S355 (structural steel)",
        "family": "steel",
        "Su": 732.0,            # A.M.P. de Jesus et al. (2012)
        "Sy": 419.0,            # typical nominal yield for S355
        "gamma": None,          # if None, computed by steel fit below
        "b": -0.089,
        "sigmaf_prime": 952.2,
    },

    "AISI1045": {
        "name": "AISI 1045 (medium carbon steel)", # G. Szala and B. Ligaj (2016)
        "family": "steel",
        "Su": 682.0,           
        "Sy": 458.0,            
        "b": -0.102,
        "sigmaf_prime": 913.9,
        "gamma": None,
    },

    "42CrMo4": {
        "name": "42CrMo4 (AISI 4140)", # Dowling et al. (2009)
        "family": "steel",
        "Su": 1111.0,
        "Sy": 998.0,            
        "b": -0.0758,
        "sigmaf_prime": 1452.0,
        "gamma": 0.7781,
    },

    "AA2024T3": {
        "name": "AA 2024-T3", # Dowling et al. (2009)
        "family": "aluminum",
        "Su": 486.0,
        "Sy": 375.0,            
        "b": -0.1324,
        "sigmaf_prime": 1328.0,
        "gamma": 0.5655,
    },

    "AA7075T6": {
        "name": "AA 7075-T6",
        "family": "aluminum",
        "Su": 572.0,
        "Sy": 521.0,            
        "b": -0.155824,
        "sigmaf_prime": 1809.01,  # Experimental Walker fit
        "gamma": 0.500667,
    },
}

def gamma_steel_from_Su(Su):
    """Empirical linear fit for steels (MPa)."""
    return -0.0002 * float(Su) + 0.8818

def get_material_params(material_key):
    """
    Build scenario-specific fatigue params:
      - Su, Sy
      - gamma (Walker)
      - Basquin amplitude form: s = sigmaf' (2N)^b
      - Convert to range form: N = C_range * (Delta S)^(-k)
    """
    mat = MATERIALS[material_key].copy()
    Su = float(mat["Su"])
    Sy = float(mat["Sy"])
    b = float(mat["b"])
    sigmaf_prime = float(mat["sigmaf_prime"])

    if mat.get("gamma", None) is None:
        if mat.get("family", "").lower() == "steel":
            gamma = gamma_steel_from_Su(Su)
        else:
            gamma = 0.50
    else:
        gamma = float(mat["gamma"])

    k = -1.0 / b
    # The spectral implementations use stress ranges (Delta S = 2*Sa).
    # C_range = 2**k * C_amplitude, with C_amplitude = sigmaf_prime**k / 2.
    C = 0.5 * (2.0 * sigmaf_prime) ** k

    return {
        "material_key": material_key,
        "material_name": mat.get("name", material_key),
        "family": mat.get("family", ""),
        "Su": Su,
        "Sy": Sy,
        "b": b,
        "sigmaf_prime": sigmaf_prime,
        "k": float(k),
        "C": float(C),
        "gamma": float(gamma),
            }

def piecewise_loglog_psd(f, breakpoints):
    """Log-log linear segments between (fi, Si). Outside [f1,f2]: zero."""
    bp = sorted(breakpoints, key=lambda t: t[0])
    S = np.zeros_like(f, dtype=float)
    if len(bp) < 2:
        return S
    for i in range(len(bp) - 1):
        fL, SL = bp[i]
        fR, SR = bp[i + 1]
        if fR <= fL:
            continue
        seg = ((f >= fL) & (f < fR)) if i < len(bp) - 2 else ((f >= fL) & (f <= fR))
        if SL > 0.0 and SR > 0.0:
            p = np.log(SR / SL) / np.log(fR / fL)
            S[seg] = SL * (f[seg] / fL) ** p
    for fi, Si in bp:
        j = np.argmin(np.abs(f - fi))
        S[j] = Si
    f1, f2 = bp[0][0], bp[-1][0]
    S[(f < f1) | (f > f2)] = 0.0
    return S

def psd_basic_metrics(f, S):
    """Return a_rms and Vanmarcke bandwidth B."""
    m0 = trapezoid(S, f)
    m2 = trapezoid((f**2) * S, f)
    m4 = trapezoid((f**4) * S, f)
    a_rms = np.sqrt(max(m0, 0.0))
    B = np.sqrt(max(0.0, 1.0 - (m2**2) / (m0 * m4))) if (m0 > 0 and m4 > 0) else 0.0
    return float(a_rms), float(B)

def pick_fs_from_psd(psd_fn, fmin=1.0, fmax_guess=6000.0, app_label=None):
    """Detect highest non-zero freq and choose fs (pre-validated table else 4 times fmax rounded to 128)."""
    f_dense = np.logspace(np.log10(max(fmin, 1e-2)), np.log10(max(fmax_guess, fmin * 10)), 6000)
    Sa_dense = psd_fn(f_dense)
    nz = Sa_dense > 0
    if not np.any(nz):
        return 2048.0, 100.0, 0.0

    f2 = float(f_dense[nz][-1])
    m0 = trapezoid(Sa_dense, f_dense)
    m2 = trapezoid((f_dense**2) * Sa_dense, f_dense)
    m4 = trapezoid((f_dense**4) * Sa_dense, f_dense)
    B = np.sqrt(max(0.0, 1.0 - (m2**2) / (m0 * m4))) if (m0 > 0 and m4 > 0) else 0.0

    label = (app_label or getattr(psd_fn, "__name__", "") or "").lower()

    aliases = {
        "stationary installation cat 1": "stationary1",
        "psd_stationary_cat1":          "stationary1",
        "transportation cat 2":         "transport2",
        "psd_transportation_cat2":      "transport2",
        "wheeled vehicles cat 1":       "wheeled1",
        "psd_wheeled_cat1":             "wheeled1",
        "wheeled vehicles cat 5a":      "wheeled5a",
        "psd_wheeled_cat5a":            "wheeled5a",
        "airplanes_helicopters cat 1d": "air1d",
        "psd_air_cat1d":                "air1d",
        "airplanes_helicopters cat 3a": "air3a",
        "psd_air_cat3a":                "air3a",
    }
    key = aliases.get(label, label)

    fs_table = {
        "stationary1": 2048.0,
        "transport2":  4096.0,
        "wheeled1":    8192.0,
        "wheeled5a":   8192.0,
        "air1d":      12032.0,
        "air3a":       8192.0,
    }

    if key in fs_table:
        fs_sel = fs_table[key]
    else:
        fs_sel = 4.0 * f2
        fs_sel = 128.0 * np.ceil(fs_sel / 128.0)

    return float(fs_sel), f2, float(B)

def psd_transportation_cat2(f):
    breaks = [(10.0, 1.0), (10.0, 1.0), (200.0, 1.0), (500.0, 0.3)]
    return piecewise_loglog_psd(f, breaks)

def psd_stationary_cat1(f):
    breaks = [(5.0, 0.0013), (10.0, 0.02), (50.0, 0.02), (100.0, 0.0013)]
    return piecewise_loglog_psd(f, breaks)

def psd_wheeled_cat1(f):
    breaks = [(10.0, 10.0), (10.0, 10.0), (50.0, 10.0), (1000.0, 0.1)]
    return piecewise_loglog_psd(f, breaks)

def psd_wheeled_cat5a(f):
    breaks = [(10.0, 68.6), (20.0, 545.0), (100.0, 545.0), (500.0, 22.0)]
    return piecewise_loglog_psd(f, breaks)

def psd_air_cat1d(f):
    breaks = [(10.0, 4.0), (10.0, 4.0), (40.0, 4.0), (200.0, 8.0),
              (500.0, 8.0), (2000.0, 0.5)]
    return piecewise_loglog_psd(f, breaks)

def psd_air_cat3a(f):
    breaks = [(5.0, 0.2), (70.0, 2.0), (500.0, 2.0), (500.0, 0.2)]
    return piecewise_loglog_psd(f, breaks)

def accel_to_stress_psd_gain(Sa, G):
    """Constant gain mapping: S_sigma = G^2 * S_a."""
    return (float(G) ** 2) * Sa

def synthesise_from_psd(Sf, fs, N, seed=None):
    if N % 2:
        raise ValueError("N must be even.")
    dt = 1.0 / fs
    f = np.fft.rfftfreq(N, d=dt)
    rng = np.random.default_rng(seed)
    X = np.zeros_like(f, dtype=np.complex128)
    k1, k2 = 1, (N // 2) - 1
    if k2 >= k1:
        var_comp = (N / (4.0 * dt)) * Sf[k1:k2 + 1]
        X[k1:k2 + 1] = (rng.normal(scale=np.sqrt(var_comp))
                        + 1j * rng.normal(scale=np.sqrt(var_comp)))
    return np.fft.irfft(X, n=N)

def welch_psd_variance_corrected(x, fs):
    nperseg = 8192 if len(x) >= 8192 else max(1024, len(x) // 8)
    noverlap = nperseg // 2
    f, Pxx = sig.welch(x, fs=fs, nperseg=nperseg, noverlap=noverlap,
                       window="hann", detrend="constant")
    v = float(np.var(x))
    a = trapezoid(Pxx, f)
    if a > 0:
        Pxx *= (v / a)
    return f, Pxx

def spectral_state_from_signal(x, fs):
    """Compute Welch PSD + spectral moments ONCE; reuse for all mean-stress models."""
    f, Pxx = welch_psd_variance_corrected(x, fs)
    Mo = fsm.spectral_moments(f, Pxx)
    ZUCF = (1.0 / (2.0 * np.pi)) * np.sqrt(Mo[2] / Mo[0])
    return f, Pxx, Mo, ZUCF

def calibrate_gain_to_peak(psd_fn, fgrid, fs, N, Sy, target_peak_frac=0.75,
                           seed_list=(1, 2, 3, 4, 5), G0=1.0,
                           rtol=1e-8, max_iter=10):
    """Iteratively match the median zero-mean tensile peak to alpha*Sy.

    Fixed independent acceleration realisations are reused across iterations.
    Scaling them by G is equivalent to synthesis from G**2*Sa with the same
    random phases. This prevents random seed changes from moving the target.
    Calibration precedes addition of mean stress and is not a yield bound.
    """
    Sa = psd_fn(fgrid)
    a_rms = float(np.sqrt(trapezoid(Sa, fgrid)))
    target_peak = float(target_peak_frac) * float(Sy)
    if not np.isfinite(a_rms) or a_rms <= 0 or target_peak <= 0 or G0 <= 0:
        raise ValueError('Calibration requires positive PSD variance, target and gain.')
    seeds = tuple(seed_list)
    if not seeds:
        raise ValueError('At least one calibration seed is required.')
    peaks, rms = [], []
    for sd in seeds:
        a = synthesise_from_psd(Sa, fs, N, seed=int(sd))
        peaks.append(float(np.max(a))); rms.append(float(np.std(a)))
    peaks, rms = np.asarray(peaks), np.asarray(rms)
    if not np.all(np.isfinite(peaks) & (peaks > 0) & np.isfinite(rms) & (rms > 0)):
        raise ValueError('Invalid calibration realisation statistics.')
    G_cal = float(G0)
    for iteration in range(1, max_iter + 1):
        median_peak = float(np.median(G_cal * peaks))
        if abs(median_peak - target_peak) <= rtol * target_peak:
            break
        G_cal *= target_peak / median_peak
    else:
        raise RuntimeError('Median tensile peak calibration did not converge.')
    diag = dict(a_rms=a_rms, target_peak=target_peak,
        median_peak=median_peak, peak_list=(G_cal * peaks).tolist(),
        sigma_rms_median=float(np.median(G_cal * rms)),
        sigma_rms_psd=G_cal * a_rms, iterations=iteration,
        calibration_seeds=list(seeds))
    return G_cal, diag

def Smith_Watson_Topper_factor(Sa, Smax):
    Sa_eff = max(Sa, 1e-15)
    Smax_eff = max(Smax, 0.0)
    return np.sqrt(Sa_eff * Smax_eff) / Sa_eff

def Walker_factor(Sa, Smax, gamma):
    Sa_eff = max(Sa, 1e-15)
    Smax_eff = max(Smax, 1e-15)
    return (Smax_eff ** (1.0 - gamma) * Sa_eff ** gamma) / Sa_eff

def Goodman_factor(Sm, Su):
    dnm = 1.0 - Sm / float(Su)
    if dnm <= 1e-15:
        dnm = 1e-15
    return 1.0 / dnm

def RFC_damage_from_cycles(cycles, Sm, Ttot, k, C, Sm_correction=None, Su=None, gamma=None):
    """Compute RFC damage using precomputed rainflow cycles."""
    D = 0.0
    for rng, n, *_ in cycles:
        Sa = 0.5 * rng

        if Sm_correction == "SWT":
            fac = Smith_Watson_Topper_factor(Sa, Sm + Sa)
            Sar = Sa * fac
            N = C / ((2.0 * Sar) ** k)

        elif Sm_correction == "Walker":
            if gamma is None:
                raise ValueError("gamma must be provided for Walker correction.")
            fac = Walker_factor(Sa, Sm + Sa, gamma)
            Sar = Sa * fac
            N = C / ((2.0 * Sar) ** k)

        elif Sm_correction == "Goodman":
            if Su is None:
                raise ValueError("Su must be provided for Goodman correction.")
            fac = Goodman_factor(Sm, Su)
            Sar = Sa * fac
            N = C / ((2.0 * Sar) ** k)

        else:
            N = C / (rng ** k)

        D += (n / N) / Ttot

    return float(D)

def estimate_Sm_from_R(x_zero_mean, R_target):
    """Estimate a constant mean to add to a zero-mean process to achieve a target R ratio."""
    if R_target <= -0.9999:
        return 0.0
    cycles = rainflow.count_cycles(x_zero_mean)
    if len(cycles) == 0:
        Sa_bar = np.std(x_zero_mean) / np.sqrt(2.0)
    else:
        ranges = np.array([c[0] for c in cycles])
        counts = np.array([c[1] for c in cycles])
        Sa_bar = 0.5 * np.average(ranges, weights=counts)
    return Sa_bar * (1.0 + R_target) / (1.0 - R_target)

SCENARIOS = [
    ('T2', psd_transportation_cat2, 'S355', 0.75),
    ('S1', psd_stationary_cat1, 'AISI1045', 0.75),
    ('WV1', psd_wheeled_cat1, '42CrMo4', 0.50),
    ('WV5a', psd_wheeled_cat5a, '42CrMo4', 0.50),
    ('AH1d', psd_air_cat1d, 'AA2024T3', 0.75),
    ('AH3a', psd_air_cat3a, 'AA7075T6', 0.75),
]


def plot_spectra():
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
    f = np.geomspace(1, 2500, 10000)
    for ax, (case, psd_fn, _, _) in zip(axes.flat, SCENARIOS):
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


def plot_parity(df, case):
    values = df[['D_RFC', 'D_NB', 'D_TB', 'D_DK']].to_numpy().ravel()
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f'Non-positive or non-finite damage in {case}.')
    lo = 10.0 ** np.floor(np.log10(values.min()))
    hi = 10.0 ** np.ceil(np.log10(values.max()))
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.5), sharex=True, sharey=True)
    xx = np.geomspace(lo, hi, 300)
    for ax, corr in zip(axes, CORRECTIONS):
        sub = df[df['corr'] == corr]
        ax.plot(xx, xx, color='black', lw=1.0, zorder=1)
        for factor in (0.5, 2): ax.plot(xx, factor*xx, color='0.45', ls='--', lw=0.7, zorder=1)
        for method in METHODS:
            for R in R_list:
                row = sub[sub['R'] == R]
                ax.scatter(row['D_RFC'], row[f'D_{method}'], marker=R_MARKERS[R], s=42,
                    facecolor=to_rgba(COLORS[method], 0.75), edgecolor=COLORS[method], linewidth=0.7, zorder=3)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_aspect('equal', adjustable='box')
        first, last = int(np.log10(lo)), int(np.log10(hi))
        # step = max(1, int(np.ceil((last-first)/3)))
        ticks = 10.0 ** np.arange(first, last+1)
        ax.set_xticks(ticks); ax.set_yticks(ticks)
        ax.set_title(corr, pad=7, fontweight='bold')
        ax.set_xlabel(r'RFC damage rate [s$^{-1}$]')
        ax.grid(True, which='major', lw=0.45, alpha=0.20)
        ax.grid(True, which='minor', lw=0.35, alpha=0.10)
        ax.tick_params(which='major', direction='in', length=4, width=0.8)
        ax.tick_params(which='minor', direction='in', length=2, width=0.5)
    axes[0].set_ylabel(r'FD damage rate [s$^{-1}$]')
    handles = [Line2D([], [], marker='o', linestyle='none', markersize=6,
        markerfacecolor=to_rgba(COLORS[m], 0.75), markeredgecolor=COLORS[m], label=m) for m in METHODS]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.075), ncol=3,
        frameon=False, columnspacing=1.1, handletextpad=0.4)
    handles = [Line2D([], [], marker=R_MARKERS[R], linestyle='none', markersize=6,
        markerfacecolor='none', markeredgecolor='0.25', label=f'R = {R:g}') for R in R_list]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.005), ncol=6,
        frameon=False, fontsize=11, columnspacing=0.9, handletextpad=0.3)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.28, top=0.93, wspace=0.12)
    fig.suptitle(case, y=0.995, fontsize=14)


def plot_error_summary(summary):
    """Plot the RMS log FD/RFC damage discrepancy."""
    fig, ax = plt.subplots(figsize=(5.5, 4.0)); x = np.arange(3); width = 0.22
    for j, corr in enumerate(CORRECTIONS):
        y = [summary.loc[(summary['method'] == m) & (summary['corr'] == corr), 's_log_D_RFC'].iloc[0] for m in METHODS]
        ax.bar(x + (j-1)*width, y, width=width, facecolor=to_rgba(CORRECTION_COLORS[corr], 0.5),
            edgecolor=CORRECTION_COLORS[corr], linewidth=0.8, label=corr, zorder=3)
    ax.set_xticks(x, METHODS); ax.set_xlabel('Spectral method')
    ax.set_ylabel(r'RMS logarithmic difference, $s_{\log,D}^{\mathrm{RFC}}$'); ax.set_ylim(bottom=0)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.tick_params(direction='out', length=4, width=0.8)
    ax.yaxis.grid(True, linewidth=0.45, alpha=0.15, zorder=0); ax.xaxis.grid(False)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False,
        columnspacing=1.1, handlelength=1.2, handletextpad=0.4)
    ax.margins(x=0.07); fig.tight_layout()



def baseline_adjusted_metrics(df):
    """Signed deviation change relative to R=-1, matched by case and correction."""
    detailed = df[['Case', 'Material', 'R', 'corr']].copy()
    for method in METHODS:
        z = df[f'z_{method}']
        baseline = (z.where(df['R'].eq(-1.0))
                    .groupby([df['Case'], df['corr']]).transform('max'))
        detailed[f'delta_z_{method}'] = z - baseline
    return detailed


def plot_baseline_lines(detailed):
    """Line plot of baseline-adjusted deviations versus stress ratio.

    One panel per spectral method; lines are six-case means and shaded bands
    represent the min-max range. The R=-1 baseline equals zero.
    """
    fig, axes = plt.subplots(1, len(METHODS), figsize=(12.0, 4.0), sharex=True, sharey=True)
    if len(METHODS) == 1:
        axes = [axes]

    r_values = sorted(detailed['R'].unique())
    x = np.asarray(r_values, dtype=float)

    for ax, method in zip(axes, METHODS):
        col = f'delta_z_{method}'
        for corr in CORRECTIONS:
            sub = detailed.loc[detailed['corr'] == corr, ['Case', 'R', col]].copy()
            stats = sub.groupby('R')[col].agg(['mean', 'min', 'max', 'std']).reindex(r_values)
            y = stats['mean'].to_numpy(dtype=float)
            ax.plot(x, y, marker='o', markersize=4.5, linewidth=1.4,
                    color=CORRECTION_COLORS[corr], label=corr)
            ylow = stats['min'].to_numpy(dtype=float)
            yhigh = stats['max'].to_numpy(dtype=float)
            ax.fill_between(x, ylow, yhigh,
                            color=to_rgba(CORRECTION_COLORS[corr], 0.12), linewidth=0)
        ax.axhline(0.0, color='0.45', linewidth=0.8, linestyle='--', zorder=0)
        ax.set_title(method, pad=7, fontweight='bold')
        ax.set_xlabel(r'Stress ratio, $R$')
        ax.set_xticks(r_values)
        ax.set_xticklabels([f'{v:g}' for v in r_values], fontsize=10)
        ax.tick_params(axis='x', pad=2)
        ax.grid(True, axis='y', linewidth=0.45, alpha=0.15)
        ax.grid(False, axis='x')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(direction='out', length=4, width=0.8)

    axes[0].set_ylabel(r'Baseline-adjusted deviation, $\Delta z$')
    handles = [Line2D([], [], color=CORRECTION_COLORS[c], marker='o', linestyle='-', label=c)
               for c in CORRECTIONS]
    fig.legend( handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.08), ncol=3, frameon=False,
        columnspacing=1.5, handlelength=1.5, handletextpad=0.4)
    
    fig.subplots_adjust(left=0.09, right=0.98, top=0.90, bottom=0.25, wspace=0.12)




def run_case(case, psd_fn, material_key, alpha):
    mp = get_material_params(material_key)
    fs, _, _ = pick_fs_from_psd(psd_fn, app_label=psd_fn.__name__)
    N = int(fs*T); N += N % 2
    f = np.fft.rfftfreq(N, d=1/fs); Sa = psd_fn(f)
    arms, beta = psd_basic_metrics(f, Sa); Ma = fsm.spectral_moments(f, Sa)
    nu0 = float(np.sqrt(Ma[2]/Ma[0])/(2*np.pi)); vp = float(np.sqrt(Ma[4]/Ma[2])/(2*np.pi))
    G, diag = calibrate_gain_to_peak(psd_fn, f, fs, N, mp['Sy'], alpha, SEED_LIST)
    x0 = synthesise_from_psd(accel_to_stress_psd_gain(Sa, G), fs, N, seed=rng_seed)
    nonzero = f[Sa > 0]
    characteristics = dict(Case=case, a_rms=arms, beta=beta, nu0_Hz=nu0, vp_Hz=vp,
        fmin_Hz=nonzero[0], fmax_Hz=nonzero[-1], G=G,
        sigma_rms=diag['sigma_rms_median'], sigma_max=diag['median_peak'])
    rows = []
    # Exposure is the elapsed time between the first and last samples.
    Ttot = (N-1)/fs
    for R in R_list:
        Sm = estimate_Sm_from_R(x0, R); x = x0 + Sm
        cycles = rainflow.count_cycles(x)
        f_w, Pxx, Mo, ZUCF = spectral_state_from_signal(x, fs)
        for corr in CORRECTIONS:
            if corr == 'Goodman':
                K_g = Goodman_factor(Sm, mp['Su'])
                Pxx_goodman = Pxx * K_g**2
                Mo_used = fsm.spectral_moments(f_w, Pxx_goodman)
                ZUCF_used = float(np.sqrt(Mo_used[2]/Mo_used[0])/(2*np.pi))
                args = {}  # PSD already corrected: use uncorrected damage models.
            else:
                Mo_used, ZUCF_used = Mo, ZUCF
                args = dict(Sm_cor=corr, Sm=Sm, Su=mp['Su'])
                if corr == 'Walker': args['gamma'] = mp['gamma']
            d_nb = fsm.Narrowband(mp['k'], mp['C'], Mo_used, ZUCF_used, **args)
            damage = {'NB': d_nb, 'TB': d_nb*fsm.Tovo_Benasciutti(Mo_used, mp['k']),
                'DK': fsm.Dirlik(Mo_used, mp['k'], mp['C'], **args)}
            d_rfc = RFC_damage_from_cycles(cycles, float(x.mean()), Ttot, mp['k'], mp['C'],
                Sm_correction=corr, Su=mp['Su'], gamma=mp['gamma'])
            row = dict(Case=case, Material=mp['material_name'], R=R, corr=corr, D_RFC=d_rfc)
            for m in METHODS: row[f'D_{m}'] = damage[m]; row[f'z_{m}'] = (damage[m]-d_rfc)/d_rfc
            rows.append(row)
    print(f'Completed {case}: nu0={nu0:.2f} Hz, vp={vp:.2f} Hz, G={G:.5g}', flush=True)
    return pd.DataFrame(rows), characteristics


def display_table(table, title, index=True):
    """Print every table row and column without writing output files."""
    print(f'\n{title}\n')
    print(table.to_string(index=index, float_format=lambda value: f'{value:.6g}'))


def main():
    plt.close('all')

    # Fig. 8: six IEC acceleration spectra.
    plot_spectra()

    # Table 3: loading scenarios and assigned materials.
    applications = {
        'T2': ('Transportation', '2'),
        'S1': ('Stationary installation', '1'),
        'WV1': ('Wheeled vehicles', '1'),
        'WV5a': ('Wheeled vehicles', '5a'),
        'AH1d': ('Aircraft', '1d'),
        'AH3a': ('Aircraft', '3a'),
    }
    material_labels = {
        'S355': 'S355', 'AISI1045': 'C45', '42CrMo4': '42CrMo4',
        'AA2024T3': 'AA 2024-T3', 'AA7075T6': 'AA 7075-T6',
    }
    scenarios_table = pd.DataFrame([
        {'Case': case, 'Application': applications[case][0],
         'Category': applications[case][1], 'Material': material_labels[key]}
        for case, _, key, _ in SCENARIOS
    ])
    display_table(scenarios_table, 'Table 3: selected IEC loading scenarios and materials', index=False)

    results = []
    characteristics = []
    for case, psd_fn, material_key, alpha in SCENARIOS:
        df_case, char = run_case(case, psd_fn, material_key, alpha)
        results.append(df_case)
        characteristics.append(char)
        # Fig. 9 (T2); Appendix B (the other five scenarios).
        plot_parity(df_case, case)

    df = pd.concat(results, ignore_index=True)

    # Table 4: spectral characteristics and calibrated gains.
    characteristics_table = pd.DataFrame(characteristics)
    display_table(characteristics_table, 'Table 4: spectral characteristics and stress scaling', index=False)

    # Table 5: material fatigue parameters.
    materials = []
    for key in dict.fromkeys(scenario[2] for scenario in SCENARIOS):
        p = get_material_params(key)
        materials.append(dict(Material=material_labels[key], Sy=p['Sy'], Su=p['Su'],
                              b=p['b'], sigma_f_prime=p['sigmaf_prime'], k=p['k'],
                              C_amplitude=p['C'] / 2 ** p['k'], gamma=p['gamma']))
    materials_table = pd.DataFrame(materials)
    display_table(materials_table, 'Table 5: fatigue material parameters', index=False)

    # Table 6: normalised damage deviations z (printed to three decimals).
    deviation_table = df.pivot(index=['Case', 'Material', 'R'], columns='corr',
                               values=[f'z_{m}' for m in METHODS])
    deviation_table = deviation_table.reindex(columns=pd.MultiIndex.from_product(
        [[f'z_{m}' for m in METHODS], CORRECTIONS]))
    order = pd.MultiIndex.from_tuples(
        [(scenario[0], get_material_params(scenario[2])['material_name'], R)
         for scenario in SCENARIOS for R in R_list],
        names=['Case', 'Material', 'R'])
    deviation_table = deviation_table.reindex(order)
    deviation_table.columns = [f'{method}_{corr}' for method, corr in deviation_table.columns]
    print('\nTable 6: normalised damage deviations, z\n')
    print(deviation_table.to_string(float_format=lambda v: f'{v:.3f}'))

    # Fig. 10: baseline-adjusted signed deviations and min-max bands.
    baseline_detail = baseline_adjusted_metrics(df)
    plot_baseline_lines(baseline_detail)

    # Fig. 11: overall RMS logarithmic FD/RFC damage difference.
    summary = []
    for method in METHODS:
        for corr in CORRECTIONS:
            subset = df.loc[df['corr'].eq(corr)]
            d_fd = subset[f'D_{method}'].to_numpy()
            d_rfc = subset['D_RFC'].to_numpy()
            if not np.all((d_fd > 0) & (d_rfc > 0)):
                raise ValueError('RMS logarithmic comparison requires positive damage rates.')
            e_log = np.log10(d_fd / d_rfc)
            summary.append(dict(method=method, corr=corr,
                                s_log_D_RFC=float(np.sqrt(np.mean(e_log ** 2)))))
    summary = pd.DataFrame(summary)
    plot_error_summary(summary)

    # Show all manuscript and appendix figures. No files are written.
    plt.show()
    return df, scenarios_table, characteristics_table, materials_table, deviation_table, summary, baseline_detail


if __name__ == '__main__':
    main()
