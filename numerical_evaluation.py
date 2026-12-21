# -*- coding: utf-8 -*-
"""Numerical evaluation of mean-stress-corrected spectral fatigue models.

Run: python numerical_evaluation.py
Keep spectral_fatigue.py in the same directory.
Requires numpy, scipy, pandas, matplotlib and rainflow.

Compares FD predictions with BOTH global-mean and cycle-mean RFC references.
Six IEC spectra and a 95-105 Hz Gaussian narrow-band control are evaluated
over independent realisations. Welch PSD is the primary, record-matched FD
comparison. Target PSD is a deterministic reliability reference. CSV tables,
figures, configuration and numerical checks are saved.
This benchmarks an extension conditional on adequate constant-cycle-mean
accuracy; it does not assume that the approximation is valid for all spectra.
TB corrects its LC/NB and RC components independently by default.
Use --tb-formulation multiplier to reproduce the earlier nonlinear approximation.

Manuscript results (3600 s histories, calibration on 1000 s):
  python numerical_evaluation.py --duration 3600 --output-dir numerical_results_3600s
  python numerical_evaluation.py --duration 3600 --cases WV1 WV5a --seeds 43 47 53 59 61 67 71 73 79 83 --output-dir numerical_results_3600s_extra
  python numerical_evaluation.py --duration 3600 --cases NB-control --seeds 43 47 53 59 61 67 71 73 79 83 89 97 101 103 107 109 113 127 131 137 --output-dir numerical_results_3600s_extra_NB

Options: --duration 1000 --seeds 7 11 13 17 19 23 29 31 37 41
         --psd-source both --output-dir PATH --show --no-plots --self-check
         --sensitivity --durations 250 500 1000 2000
         --stress-scales 0.25 0.50 0.75 --calibration-duration 1000
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy
import scipy.signal as sig
from scipy import stats
import matplotlib
if '--show' not in sys.argv:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter
import rainflow
import spectral_fatigue as fsm

T = 1000.0
rng_seed = 7
R_list = [-1.0, -0.5, 0.0, 0.1, 0.5, 0.7]
SEED_LIST = (1, 2, 3, 4, 5)
EVALUATION_SEEDS = (7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
OFFSET_REFERENCE_SEED = 6
NB_CENTRE_HZ = 100.0
NB_HALF_WIDTH_HZ = 5.0
NB_SAMPLE_RATE_HZ = 4096.0
DURATION_GRID = (250.0, 500.0, 1000.0, 2000.0)
STRESS_SCALE_GRID = (0.25, 0.50, 0.75)
METHODS = ('NB', 'TB', 'DK')
CORRECTIONS = ('SWT', 'Walker', 'Goodman')
TB_FORMULATION = 'component'

# Seeds 1-5 calibrate G; seed 6 defines a fixed reference rainflow amplitude.
# Neither calibration nor reference histories enter the evaluation ensemble.
# 5%/10% mean-approximation bands are descriptive tolerances, not universal
# applicability criteria. Stress-limit flags are reported without clipping.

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
        "Sy": 419.0,            # S355 reference strength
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
        "b": -0.154130,
        "sigmaf_prime": 1778.30,  # Walker fit of the nine CA failures with gamma fixed
        "gamma": 0.4774,          # Dowling et al. (2009), Table 2, AA 7075-T6 (Sy 521, Su 572 MPa)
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
    return 1.0 / dnm if dnm > 0 else np.nan

def RFC_damage_from_cycles(cycles, Sm, Ttot, k, C, Sm_correction=None,
                           Su=None, gamma=None, use_cycle_mean=False):
    """Damage rate using extracted zero-mean cycles [range, mean, count].

    Sm is the constant offset. C is range-based, as in the original script.
    SWT and Walker assign zero damage to cycles with Smax <= 0.
    Goodman is undefined when its denominator is non-positive.
    """
    rng, mr, n = cycles.T
    Sa = rng / 2.0
    mean = Sm + mr if use_cycle_mean else Sm
    if Sm_correction == 'SWT':
        Sar = np.sqrt(Sa * np.maximum(Sa + mean, 0.0))
    elif Sm_correction == 'Walker':
        if gamma is None:
            raise ValueError('gamma is required for Walker.')
        Sar = Sa**gamma * np.maximum(Sa + mean, 0.0)**(1.0-gamma)
    elif Sm_correction == 'Goodman':
        if Su is None:
            raise ValueError('Su is required for Goodman.')
        denominator = 1.0 - mean / Su
        if np.any(denominator <= 0):
            return np.nan
        Sar = Sa / denominator
    else:
        Sar = Sa
    return float(np.sum(n * (2.0 * Sar)**k) / (Ttot * C))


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


def psd_narrowband_control(f):
    """Unit-variance rectangular PSD, 95-105 Hz by default.

    The Gaussian Fourier coefficients in synthesise_from_psd create a
    continuous random envelope. Cycle amplitudes are not prescribed.
    A finite band approaches, but is not, the zero-bandwidth limit.
    """
    inside = ((f >= NB_CENTRE_HZ - NB_HALF_WIDTH_HZ)
              & (f <= NB_CENTRE_HZ + NB_HALF_WIDTH_HZ))
    return inside.astype(float) / (2.0 * NB_HALF_WIDTH_HZ)

SCENARIOS = [
    ('T2', psd_transportation_cat2, 'S355', 0.75),
    ('S1', psd_stationary_cat1, 'AISI1045', 0.75),
    ('WV1', psd_wheeled_cat1, '42CrMo4', 0.50),
    ('WV5a', psd_wheeled_cat5a, '42CrMo4', 0.50),
    ('AH1d', psd_air_cat1d, 'AA2024T3', 0.75),
    ('AH3a', psd_air_cat3a, 'AA7075T6', 0.75),
    ('NB-control', psd_narrowband_control, 'S355', 0.75),
]


def extract_rainflow_cycles(x):
    """Return [range, residual mean, count] with half cycles retained.

    Finding reversals in SciPy avoids iterating through millions of ordinary
    samples in Python. Rainflow counting itself is unchanged. The check suite
    verifies equivalence to extracting directly from the sampled history.
    """
    peaks = sig.find_peaks(x)[0]
    valleys = sig.find_peaks(-x)[0]
    idx = np.sort(np.concatenate((peaks, valleys)))
    reversals = np.concatenate(([x[0]], x[idx], [x[-1]]))
    cycles = np.fromiter(
        (v for r, m, n, _, _ in rainflow.extract_cycles(reversals)
         for v in (r, m, n)), dtype=float).reshape(-1, 3)
    if not len(cycles):
        raise ValueError('No rainflow cycles were extracted.')
    return cycles


def bandwidth_parameters(moments):
    return (float(moments[1] / np.sqrt(moments[0] * moments[2])),
            float(moments[2] / np.sqrt(moments[0] * moments[4])))


def evaluate_spectral_damage(moments, Sm, material, correction, tb_formulation=None):
    """NB and DK retain their implementation, with selectable TB formulation."""
    formulation = TB_FORMULATION if tb_formulation is None else tb_formulation
    if formulation not in ('component', 'multiplier'):
        raise ValueError('TB formulation must be component or multiplier.')
    k, C = material['k'], material['C']
    if correction == 'Goodman':
        factor = Goodman_factor(Sm, material['Su'])
        if not np.isfinite(factor):
            return {method: np.nan for method in METHODS}
        # All spectral moments scale by K^2; characteristic rates do not.
        moments = moments * factor**2
        args = {}
    else:
        args = dict(Sm_cor=correction, Sm=Sm, Su=material['Su'])
        if correction == 'Walker':
            args['gamma'] = material['gamma']
    nu0 = float(np.sqrt(moments[2] / moments[0]) / (2 * np.pi))
    d_nb = fsm.Narrowband(k, C, moments, nu0, **args)
    d_tb = (fsm.Tovo_Benasciutti_components(moments, k, C, **args)
            if formulation == 'component' else
            d_nb * fsm.Tovo_Benasciutti(moments, k))
    return {'NB': d_nb, 'TB': d_tb,
            'DK': fsm.Dirlik(moments, k, C, **args)}


def prepare_case(case, psd_fn, material_key, alpha, duration):
    """Calibrate once, then hold PSD, gain and mean offsets fixed across seeds."""
    material = get_material_params(material_key)
    fs = (NB_SAMPLE_RATE_HZ if case == 'NB-control'
          else pick_fs_from_psd(psd_fn, app_label=psd_fn.__name__)[0])
    N = int(round(fs * duration))
    N += N % 2
    f = np.fft.rfftfreq(N, d=1 / fs)
    Sa = psd_fn(f)
    gain, calibration = calibrate_gain_to_peak(
        psd_fn, f, fs, N, material['Sy'], alpha, SEED_LIST)
    stress_psd = accel_to_stress_psd_gain(Sa, gain)
    target_moments = fsm.spectral_moments(f, stress_psd)
    a1, a2 = bandwidth_parameters(target_moments)

    # An independent pilot defines R_ref once. Per-realisation cycle amplitudes
    # do not change the loading offsets or the target-PSD FD predictions.
    pilot = synthesise_from_psd(stress_psd, fs, N, OFFSET_REFERENCE_SEED)
    pilot -= pilot.mean()
    pilot_cycles = extract_rainflow_cycles(pilot)
    Sa_reference = float(np.average(pilot_cycles[:, 0] / 2,
                                   weights=pilot_cycles[:, 2]))
    support = f[Sa > 0]
    properties = dict(
        Case=case, Material=material['material_name'],
        material_key=material_key, is_NB_control=case == 'NB-control',
        fs_Hz=fs, duration_s=duration, sample_count=N, G=gain,
        fmin_Hz=float(support[0]), fmax_Hz=float(support[-1]),
        alpha1_target=a1, alpha2_target=a2,
        beta_target=float(np.sqrt(max(0., 1 - a2**2))),
        sigma_rms_target=float(np.sqrt(target_moments[0])),
        nu0_target_Hz=float(np.sqrt(target_moments[2] / target_moments[0])
                            / (2 * np.pi)),
        vp_target_Hz=float(np.sqrt(target_moments[4] / target_moments[2])
                           / (2 * np.pi)),
        peak_fraction_zero_mean=alpha,
        median_calibration_peak=calibration['median_peak'],
        Sa_reference=Sa_reference, reference_seed=OFFSET_REFERENCE_SEED,
        Sy=material['Sy'], Su=material['Su'], k=material['k'],
        C_range=material['C'], C_amplitude=material['C'] / 2**material['k'],
        gamma=material['gamma'])
    # Target predictions are deterministic for the fixed imposed means.
    target_damage = {}
    for R in R_list:
        Sm = Sa_reference * (1 + R) / (1 - R)
        for corr in CORRECTIONS:
            target_damage[R, corr] = evaluate_spectral_damage(
                target_moments, Sm, material, corr)
    del pilot, pilot_cycles, f, Sa
    return dict(case=case, material=material, fs=fs, N=N,
                stress_psd=stress_psd, target_moments=target_moments,
                target_damage=target_damage, properties=properties)


def generate_history_state(prepared, seed):
    """Count one history once and retain only the statistics needed below."""
    fs, N = prepared['fs'], prepared['N']
    x0 = synthesise_from_psd(prepared['stress_psd'], fs, N, seed)
    x0 -= x0.mean()
    cycles = extract_rainflow_cycles(x0)
    _, _, moments, _ = spectral_state_from_signal(x0, fs)
    return dict(cycles=cycles, welch_moments=moments,
                sigma=float(np.std(x0)), peak=float(x0.max()),
                valley=float(x0.min()))


def scale_history_state(history, factor):
    """Positive scaling preserves reversal ordering and rainflow counts."""
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError('History scale must be finite and positive.')
    return dict(cycles=history['cycles'] * np.array([factor, factor, 1.]),
                welch_moments=history['welch_moments'] * factor**2,
                sigma=history['sigma'] * factor,
                peak=history['peak'] * factor, valley=history['valley'] * factor)


def run_realisation(prepared, seed, psd_sources, history=None, quiet=False):
    case = prepared['case']
    mp = prepared['material']
    fs, N = prepared['fs'], prepared['N']
    started = time.perf_counter()
    history = generate_history_state(prepared, seed) if history is None else history
    cycles = history['cycles']
    ranges, mr, counts = cycles.T
    amplitudes = ranges / 2
    ncycles = float(counts.sum())
    Sa_mean = float(np.average(amplitudes, weights=counts))
    mr_mean = float(np.average(mr, weights=counts))
    mr_std = float(np.sqrt(np.average((mr - mr_mean)**2, weights=counts)))
    sigma, peak, valley = history['sigma'], history['peak'], history['valley']
    welch_moments = history['welch_moments']
    a1, a2 = bandwidth_parameters(welch_moments)
    Ttot = (N - 1) / fs
    char = dict(Case=case, Seed=seed, weighted_cycle_count=ncycles,
                Sa_mean=Sa_mean, mr_mean=mr_mean, mr_std=mr_std,
                mr_std_over_Sa_mean=mr_std / Sa_mean,
                sigma_rms_realisation=sigma, zero_mean_peak=peak,
                zero_mean_valley=valley, alpha1_welch=a1, alpha2_welch=a2)
    td_rows, fd_rows = [], []
    for R in R_list:
        Sm = prepared['properties']['Sa_reference'] * (1 + R) / (1 - R)
        true_means = Sm + mr
        cycle_maxima = true_means + amplitudes
        cycle_minima = true_means - amplitudes
        goodman_invalid_fraction = float(counts[true_means >= mp['Su']].sum()
                                          / ncycles)
        shared = dict(
            Case=case, Seed=seed, Material=mp['material_name'], R_ref=R,
            Sm=Sm, Sm_over_sigma=Sm / sigma,
            R_from_realised_Sa_mean=(Sm - Sa_mean) / (Sm + Sa_mean),
            alpha2_target=prepared['properties']['alpha2_target'],
            alpha2_welch=a2, mr_std_over_Sa_mean=mr_std / Sa_mean,
            stress_max=Sm + peak, stress_min=Sm + valley,
            observed_within_yield=(max(abs(Sm + peak), abs(Sm + valley))
                                   <= mp['Sy']),
            observed_below_ultimate=(Sm + peak < mp['Su']),
            cycle_fraction_over_yield=float(counts[
                (cycle_maxima > mp['Sy']) | (cycle_minima < -mp['Sy'])
            ].sum() / ncycles),
            cycle_fraction_Smax_ge_Su=float(counts[
                cycle_maxima >= mp['Su']].sum() / ncycles),
            cycle_fraction_Smax_le_zero=float(counts[
                cycle_maxima <= 0].sum() / ncycles),
            goodman_invalid_mean_fraction=goodman_invalid_fraction)
        for corr in CORRECTIONS:
            kwargs = dict(Sm_correction=corr, Su=mp['Su'], gamma=mp['gamma'])
            d_global = RFC_damage_from_cycles(cycles, Sm, Ttot, mp['k'],
                                              mp['C'], **kwargs)
            d_cycle = RFC_damage_from_cycles(cycles, Sm, Ttot, mp['k'],
                                             mp['C'], use_cycle_mean=True,
                                             **kwargs)
            ratio = d_cycle / d_global if d_global > 0 else np.nan
            epsilon_mean = d_global / d_cycle - 1 if d_cycle > 0 else np.nan
            status = ('invalid_global_Goodman_denominator'
                      if corr == 'Goodman' and Sm >= mp['Su'] else
                      'invalid_cycle_Goodman_denominator'
                      if corr == 'Goodman' and goodman_invalid_fraction > 0 else
                      'finite_numerical_comparison')
            td_row = dict(
                **shared, corr=corr, status=status,
                D_RFC_global=d_global, D_RFC_cycle=d_cycle,
                ratio_cycle_global=ratio, epsilon_mean=epsilon_mean,
                damage_difference_pct=100 * epsilon_mean,
                life_difference_pct=100 * (ratio - 1),
                life_global_s=1 / d_global if d_global > 0 else np.nan,
                life_cycle_s=1 / d_cycle if d_cycle > 0 else np.nan,
                log10_global_over_cycle=(np.log10(d_global / d_cycle)
                                        if d_global > 0 and d_cycle > 0
                                        else np.nan))
            td_rows.append(td_row)
            for source in psd_sources:
                damage = (prepared['target_damage'][R, corr]
                          if source == 'target' else
                          evaluate_spectral_damage(welch_moments, Sm, mp, corr))
                for method, d_fd in damage.items():
                    fd_row = dict(**td_row, psd_source=source, method=method,
                                  D_FD=d_fd)
                    for reference, d_ref in [('global', d_global),
                                             ('cycle', d_cycle)]:
                        ok = (np.isfinite(d_fd) and d_fd > 0
                              and np.isfinite(d_ref) and d_ref > 0)
                        fd_row[f'z_{reference}'] = (d_fd / d_ref - 1
                                                    if ok else np.nan)
                        fd_row[f'log10_FD_over_{reference}'] = (
                            np.log10(d_fd / d_ref) if ok else np.nan)
                    fd_rows.append(fd_row)
    if not quiet:
        print(f'Completed {case}, seed {seed}: alpha2={a2:.6f}, '
              f'std(mr)/mean(Sa)={mr_std / Sa_mean:.5f}, '
              f'{time.perf_counter() - started:.1f} s', flush=True)
    return td_rows, fd_rows, char


def log_statistics(values):
    """Across-realisation statistics; CI concerns the ensemble mean log ratio."""
    arr = np.asarray(values, dtype=float)
    valid = arr[np.isfinite(arr)]
    n = len(valid)
    mean = float(valid.mean()) if n else np.nan
    std = float(valid.std(ddof=1)) if n > 1 else np.nan
    se = std / np.sqrt(n) if n > 1 else np.nan
    half_width = stats.t.ppf(.975, n - 1) * se if n > 1 else np.nan
    return dict(n_requested=len(arr), n_valid=n, n_invalid=len(arr) - n,
                mean_log10=mean, std_log10=std, mcse_log10=se,
                rms_log10=float(np.sqrt(np.mean(valid**2))) if n else np.nan,
                geometric_ratio=10**mean,
                geometric_ratio_ci95_low=10**(mean - half_width),
                geometric_ratio_ci95_high=10**(mean + half_width))


def cycle_mean_summary(td):
    rows = []
    for keys, group in td.groupby(['Case', 'R_ref', 'corr'], sort=False):
        vals = group['damage_difference_pct'].to_numpy()
        finite = vals[np.isfinite(vals)]
        row = dict(zip(['Case', 'R_ref', 'corr'], keys))
        row.update(log_statistics(group['log10_global_over_cycle']))
        # Invert the log-ratio interval when reporting cycle/global.
        row.update(
            ratio_cycle_global_geometric=1 / row['geometric_ratio'],
            ratio_cycle_global_ci95_low=1 / row['geometric_ratio_ci95_high'],
            ratio_cycle_global_ci95_high=1 / row['geometric_ratio_ci95_low'],
            mean_damage_difference_pct=float(finite.mean()) if len(finite) else np.nan,
            std_damage_difference_pct=(float(finite.std(ddof=1))
                                        if len(finite) > 1 else np.nan),
            max_abs_damage_difference_pct=(float(np.abs(finite).max())
                                            if len(finite) else np.nan),
            within_5pct_count=int(np.sum(np.abs(finite) <= 5)),
            within_10pct_count=int(np.sum(np.abs(finite) <= 10)),
            observed_within_yield_count=int(group['observed_within_yield'].sum()),
            observed_below_ultimate_count=int(group['observed_below_ultimate'].sum()),
            Sm_over_sigma_mean=float(group['Sm_over_sigma'].mean()),
            mr_std_over_Sa_mean=float(group['mr_std_over_Sa_mean'].mean()))
        rows.append(row)
    return pd.DataFrame(rows)


def fd_comparison_summary(fd):
    rows = []
    keys = ['Case', 'R_ref', 'corr', 'psd_source', 'method']
    for labels, group in fd.groupby(keys, sort=False):
        for reference in ['global', 'cycle']:
            row = dict(zip(keys, labels), reference=reference)
            row.update(log_statistics(group[f'log10_FD_over_{reference}']))
            z = group[f'z_{reference}']
            row.update(mean_z=float(z.mean()), std_z=float(z.std(ddof=1)))
            rows.append(row)
    return pd.DataFrame(rows)


def fd_overall_summary(fd):
    """Descriptive pooled RMS across R; correlated R rows are not CI samples."""
    iec = fd[fd['Case'] != 'NB-control'].copy()
    iec['Case'] = 'IEC-pooled'
    data = pd.concat([fd, iec], ignore_index=True)
    keys = ['Case', 'corr', 'psd_source', 'method']
    rows = []
    for labels, group in data.groupby(keys, sort=False):
        for reference in ['global', 'cycle']:
            values = group[f'log10_FD_over_{reference}'].to_numpy()
            finite = values[np.isfinite(values)]
            rows.append(dict(zip(keys, labels), reference=reference,
                n_requested=len(values), n_valid=len(finite),
                n_invalid=len(values) - len(finite),
                mean_log10=float(finite.mean()) if len(finite) else np.nan,
                rms_log10=(float(np.sqrt(np.mean(finite**2)))
                           if len(finite) else np.nan)))
    return pd.DataFrame(rows)


def convergence_summary(td, seeds):
    """Prefix estimates diagnose Monte Carlo stability, not length convergence."""
    rows = []
    sizes = sorted({n for n in (2, 5, len(seeds)) if n <= len(seeds)})
    for labels, group in td.groupby(['Case', 'R_ref', 'corr'], sort=False):
        for size in sizes:
            prefix = group[group['Seed'].isin(seeds[:size])]
            rows.append(dict(zip(['Case', 'R_ref', 'corr'], labels),
                             prefix_realisations=size,
                             **log_statistics(prefix['log10_global_over_cycle'])))
    return pd.DataFrame(rows)


def baseline_adjusted_metrics(fd):
    keys = ['Case', 'Seed', 'corr', 'psd_source', 'method']
    baseline = fd[fd['R_ref'] == -1][keys + ['z_global', 'z_cycle']]
    baseline = baseline.rename(columns={f'z_{r}': f'baseline_z_{r}'
                                       for r in ('global', 'cycle')})
    detail = fd.merge(baseline, on=keys, how='left', validate='many_to_one')
    for ref in ('global', 'cycle'):
        detail[f'delta_z_{ref}'] = detail[f'z_{ref}'] - detail[f'baseline_z_{ref}']
    return detail


def verify_results(td, fd, characteristics):
    checks = {}
    finite = fd[['log10_FD_over_global', 'log10_FD_over_cycle',
                 'log10_global_over_cycle']].dropna()
    residual = (finite['log10_FD_over_cycle']
                - finite['log10_FD_over_global']
                - finite['log10_global_over_cycle'])
    checks['max_abs_log_decomposition_residual'] = float(residual.abs().max())
    if checks['max_abs_log_decomposition_residual'] > 1e-10:
        raise AssertionError('FD/global/cycle error decomposition failed.')
    checks['positive_finite_FD_rows'] = int((np.isfinite(fd.D_FD) & (fd.D_FD > 0)).sum())
    if ((fd.D_FD <= 0) | np.isinf(fd.D_FD)).any():
        raise AssertionError('Non-positive or infinite FD damage.')
    for (_, _, _, _, _), group in fd.groupby(
            ['Case', 'R_ref', 'corr', 'psd_source', 'method'], sort=False):
        if group['psd_source'].iloc[0] == 'target':
            values = group['D_FD'].dropna()
            if len(values) and not np.all(values == values.iloc[0]):
                raise AssertionError('Target-PSD damage changed across realisations.')
    checks['fixed_target_predictions_across_seeds'] = True
    checks['invalid_TD_comparisons'] = int((~np.isfinite(td.D_RFC_cycle)).sum())
    checks['observed_yield_exceedance_conditions'] = int((~td.observed_within_yield).sum())
    nb = characteristics[characteristics['Case'] == 'NB-control']
    checks['NB_control_min_measured_alpha2'] = float(nb.alpha2_welch.min()) if len(nb) else None
    if len(nb) and (nb.alpha2_welch < .99).any():
        raise AssertionError('NB control is not sufficiently narrow band.')
    return checks


def run_self_checks():
    """Mathematical controls and counting checks independent of paper results."""
    fs, N = 4096., 40960
    f = np.fft.rfftfreq(N, 1 / fs)
    x = synthesise_from_psd(psd_narrowband_control(f), fs, N, 101)
    raw = np.asarray([(r, m, n) for r, m, n, _, _ in
                      rainflow.extract_cycles(x)])
    np.testing.assert_array_equal(raw, extract_rainflow_cycles(x))
    cycles = np.array([[20., 0., .5], [30., -4., 1.],
                       [10., 3., 1.], [40., 1., .5]])
    zero_means = cycles.copy()
    zero_means[:, 1] = 0
    for corr in CORRECTIONS:
        kw = dict(Ttot=10., k=8., C=1e20, Sm_correction=corr,
                  Su=572., gamma=.7)
        global_damage = RFC_damage_from_cycles(cycles, 15., **kw)
        np.testing.assert_allclose(
            RFC_damage_from_cycles(zero_means, 15., use_cycle_mean=True, **kw),
            global_damage, rtol=1e-13, atol=0.)
        if corr != 'Goodman':
            a = RFC_damage_from_cycles(cycles, 15., use_cycle_mean=True, **kw)
            scaled = cycles * np.array([2., 2., 1.])
            b = RFC_damage_from_cycles(scaled, 30., use_cycle_mean=True, **kw)
            np.testing.assert_allclose(b, a * 2**kw['k'], rtol=1e-13, atol=0.)
    # An invalid denominator is reported, not clamped to enormous damage.
    assert np.isnan(RFC_damage_from_cycles(
        cycles, 575., 10., 8., 1e20, Sm_correction='Goodman', Su=572.))
    mp = get_material_params('S355')
    moments = fsm.spectral_moments(f, psd_narrowband_control(f) * 50**2)
    nu0 = np.sqrt(moments[2] / moments[0]) / (2 * np.pi)
    scaled = evaluate_spectral_damage(moments, 30., mp, 'Goodman')
    direct_nb = fsm.Narrowband(mp['k'], mp['C'], moments, nu0,
                              Sm_cor='Goodman', Sm=30., Su=mp['Su'])
    direct_dk = fsm.Dirlik(moments, mp['k'], mp['C'],
                          Sm_cor='Goodman', Sm=30., Su=mp['Su'])
    np.testing.assert_allclose(scaled['NB'], direct_nb, rtol=1e-8, atol=0.)
    np.testing.assert_allclose(scaled['DK'], direct_dk, rtol=1e-8, atol=0.)
    narrow_swt = evaluate_spectral_damage(moments, 30., mp, 'SWT')
    for method in ('TB', 'DK'):
        assert abs(narrow_swt[method] / narrow_swt['NB'] - 1) < .02
    print('Self-checks passed: rainflow reversals; zero residual means; '
          'SWT/Walker scaling; Goodman domain and PSD equivalence; NB limit.',
          flush=True)


def save_figure(fig, output_dir, stem, show):
    fig.savefig(output_dir / f'{stem}.png', dpi=160, bbox_inches='tight')
    fig.savefig(output_dir / f'{stem}.pdf', bbox_inches='tight')
    if not show:
        plt.close(fig)


def plot_spectra(output_dir, show):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    for ax, (case, fn, _, _) in zip(axes.flat, SCENARIOS):
        f = np.unique(np.concatenate((np.geomspace(1, 2500, 10000),
                                      np.linspace(94, 106, 500))))
        S = fn(f)
        good = S > 0
        ax.loglog(f[good], S[good], color=COLORS['DK'])
        ax.set_title(case)
        ax.set_xlabel('Frequency [Hz]')
        ax.set_ylabel(r'Acceleration PSD [$(\mathrm{m/s^2})^2$/Hz]')
        ax.grid(alpha=.2)
    for ax in axes.flat[len(SCENARIOS):]:
        ax.set_visible(False)
    fig.tight_layout()
    save_figure(fig, output_dir, 'input_spectra', show)


def plot_parity(fd, case, source, output_dir, show):
    sub = fd[(fd.Case == case) & (fd.psd_source == source)]
    values = sub[['D_FD', 'D_RFC_global', 'D_RFC_cycle']].to_numpy().ravel()
    values = values[np.isfinite(values) & (values > 0)]
    if not len(values):
        return
    lo, hi = 10**np.floor(np.log10(values.min())), 10**np.ceil(np.log10(values.max()))
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), sharex=True, sharey=True)
    for i, reference in enumerate(('global', 'cycle')):
        for ax, corr in zip(axes[i], CORRECTIONS):
            ax.plot([lo, hi], [lo, hi], color='black', lw=.8)
            for factor in (.5, 2):
                ax.plot([lo, hi], [lo * factor, hi * factor], '--', color='.6', lw=.7)
            for method in METHODS:
                for R in R_list:
                    group = sub[(sub['corr'] == corr) & (sub['method'] == method)
                                & (sub.R_ref == R)]
                    good = np.isfinite(group[f'D_RFC_{reference}']) & np.isfinite(group.D_FD)
                    ax.scatter(group.loc[good, f'D_RFC_{reference}'],
                               group.loc[good, 'D_FD'], color=COLORS[method],
                               marker=R_MARKERS[R], alpha=.4, s=22)
            ax.set(xscale='log', yscale='log', xlim=(lo, hi), ylim=(lo, hi))
            ax.set_aspect('equal', adjustable='box')
            ax.set_title(f'{corr}: {reference}-mean RFC')
            ax.set_xlabel(r'RFC damage rate [s$^{-1}$]')
            ax.grid(alpha=.15)
        axes[i, 0].set_ylabel(r'FD damage rate [s$^{-1}$]')
    handles = [Line2D([], [], marker='o', ls='', color=COLORS[m], label=m)
               for m in METHODS]
    handles += [Line2D([], [], marker=R_MARKERS[r], ls='', color='.4',
                       label=f'$R_{{ref}}={r:g}$') for r in R_list]
    fig.legend(handles=handles, loc='lower center', ncol=9, fontsize=10)
    fig.suptitle(f'{case}; {source} PSD; all independent realisations')
    fig.tight_layout(rect=(0, .06, 1, .95))
    save_figure(fig, output_dir, f'parity_{case}_{source}_both_references', show)


def plot_cycle_mean_effect(summary, output_dir, show):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7), sharey=True)
    colours = ['#004851', '#823320', '#009EB4', '#999999', '#78649A', '#B58A45', 'black']
    for ax, corr in zip(axes, CORRECTIONS):
        for (case, *_), colour in zip(SCENARIOS, colours):
            g = summary[(summary.Case == case) & (summary['corr'] == corr)]
            g = g.sort_values('Sm_over_sigma_mean')
            x = g.Sm_over_sigma_mean.to_numpy()
            y = g.ratio_cycle_global_geometric.to_numpy()
            ax.plot(x, y, 'o--' if case == 'NB-control' else 'o-',
                    color=colour, ms=4, label=case)
            ax.fill_between(x, g.ratio_cycle_global_ci95_low.to_numpy(),
                            g.ratio_cycle_global_ci95_high.to_numpy(),
                            color=colour, alpha=.10)
        ax.axhline(1, color='.4', lw=.8)
        ax.axhspan(1 / 1.05, 1 / .95, color='.8', alpha=.2)
        ax.set(title=corr, xlabel=r'$S_{m,c}/\sigma$ (ensemble mean)', yscale='log')
        # Show ordinary decimals (1, 1.05, 1.1, ...) at the existing log-axis
        # tick positions, including minor ticks in this narrow ratio range.
        decimal_ticks = FuncFormatter(
            lambda value, position: f'{value:.2f}'.rstrip('0').rstrip('.'))
        ax.yaxis.set_major_formatter(decimal_ticks)
        ax.yaxis.set_minor_formatter(decimal_ticks)
        ax.grid(alpha=.15)
    axes[0].set_ylabel(r'$d_{\mathrm{TD,cycle}}/d_{\mathrm{TD,global}}$')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=7, fontsize=10)
    fig.suptitle('Geometric ratios; 95% CI of mean log ratio; grey: 5% damage-error band',
                 fontsize=12)
    fig.tight_layout(rect=(0, .09, 1, .92))
    save_figure(fig, output_dir, 'cycle_mean_approximation', show)


def plot_error_summary(overall, psd_sources, output_dir, show,
                       stem='FD_errors_both_references'):
    fig, axes = plt.subplots(2, len(psd_sources), figsize=(6 * len(psd_sources), 8),
                             squeeze=False, sharey=True)
    for j, source in enumerate(psd_sources):
        for i, reference in enumerate(('global', 'cycle')):
            ax = axes[i, j]
            for k, corr in enumerate(CORRECTIONS):
                group = overall[(overall.Case == 'IEC-pooled')
                                & (overall.psd_source == source)
                                & (overall.reference == reference)
                                & (overall['corr'] == corr)].set_index('method')
                y = group.reindex(METHODS).rms_log10.to_numpy()
                ax.bar(np.arange(3) + (k - 1) * .24, y, .24,
                       color=CORRECTION_COLORS[corr], alpha=.7, label=corr)
            ax.set_xticks(np.arange(3), METHODS)
            ax.set_title(f'{source} PSD; {reference}-mean RFC')
            ax.set_ylabel('RMS log10(FD / RFC)')
            ax.grid(axis='y', alpha=.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3)
    fig.suptitle('Six IEC cases pooled; NB control excluded; finite comparisons only')
    fig.tight_layout(rect=(0, .06, 1, .95))
    save_figure(fig, output_dir, stem, show)


def plot_baseline_lines(detail, source, output_dir, show):
    data = detail[(detail.Case != 'NB-control') & (detail.psd_source == source)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
    for i, reference in enumerate(('global', 'cycle')):
        col = f'delta_z_{reference}'
        for ax, method in zip(axes[i], METHODS):
            for corr in CORRECTIONS:
                sub = data[(data['method'] == method) & (data['corr'] == corr)]
                means = sub.groupby(['Case', 'R_ref'])[col].mean().reset_index()
                values = means.groupby('R_ref')[col].agg(['mean', 'min', 'max'])
                ax.plot(values.index, values['mean'], 'o-', color=CORRECTION_COLORS[corr],
                        ms=4, label=corr)
                ax.fill_between(values.index.to_numpy(), values['min'].to_numpy(),
                                values['max'].to_numpy(), color=CORRECTION_COLORS[corr], alpha=.12)
            ax.axhline(0, color='.5', lw=.8)
            ax.set_title(f'{method}: {reference}-mean RFC')
            ax.set_xlabel(r'$R_{ref}$')
            ax.set_ylabel(r'Signed $\Delta z$')
            ax.grid(alpha=.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3)
    fig.suptitle(f'{source} PSD; six-case mean and min-max of ensemble case means')
    fig.tight_layout(rect=(0, .06, 1, .95))
    save_figure(fig, output_dir, f'baseline_deviations_{source}_both_references', show)


def prepare_duration_case(reference, psd_fn, duration):
    """Change record length without recalibrating the loading or target FD.

    Calibration and offset-reference histories retain their original duration.
    Target moments use the fixed reference grid, not the evaluation grid.
    Histories at different durations have the same seed labels but are separate
    Fourier syntheses, not nested prefixes of a longest history.
    """
    prepared = reference.copy()
    fs = reference['fs']
    N = int(round(fs * duration))
    N += N % 2
    if N != reference['N']:
        frequencies = np.fft.rfftfreq(N, d=1 / fs)
        prepared['stress_psd'] = accel_to_stress_psd_gain(
            psd_fn(frequencies), reference['properties']['G'])
    prepared['N'] = N
    prepared['properties'] = dict(reference['properties'], duration_s=duration,
                                  sample_count=N,
                                  calibration_duration_s=reference['properties']['duration_s'])
    return prepared


def prepare_stress_scale(prepared, alpha):
    """Scale amplitudes and imposed mean together at fixed R_ref.

    The peak calibration is performed once at the reference alpha. Positive
    scaling gives the exact calibrated gain at another alpha. The target PSD
    changes intentionally with alpha and remains fixed across realisations.
    """
    factor = alpha / prepared['properties']['peak_fraction_zero_mean']
    if factor == 1:
        return prepared
    scaled = prepared.copy()
    scaled['stress_psd'] = prepared['stress_psd'] * factor**2
    scaled['target_moments'] = prepared['target_moments'] * factor**2
    props = prepared['properties'].copy()
    for key in ('G', 'Sa_reference', 'sigma_rms_target', 'median_calibration_peak'):
        props[key] *= factor
    props['peak_fraction_zero_mean'] = float(alpha)
    scaled['properties'] = props
    scaled['target_damage'] = {}
    for R in R_list:
        Sm = props['Sa_reference'] * (1 + R) / (1 - R)
        for corr in CORRECTIONS:
            scaled['target_damage'][R, corr] = evaluate_spectral_damage(
                scaled['target_moments'], Sm, scaled['material'], corr)
    return scaled


def sensitivity_tags(prepared, args, base_alpha):
    props = prepared['properties']
    duration, alpha = props['duration_s'], props['peak_fraction_zero_mean']
    return dict(duration_s=duration, alpha=alpha, baseline_alpha=base_alpha,
                calibration_duration_s=args.calibration_duration,
                is_duration_sweep=bool(alpha == base_alpha),
                is_stress_scale_sweep=bool(duration == args.duration),
                is_main_condition=bool(duration == args.duration and alpha == base_alpha))


def run_sensitivity_case(scenario, args, sources, output_dir):
    """One independent case, with per-duration checkpoints for recovery."""
    case, fn, material, base_alpha = scenario
    td_rows, fd_rows, characters, properties, warning_records = [], [], [], [], []
    checkpoint_dir = Path(output_dir) / 'checkpoints' / case
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        reference = prepare_case(case, fn, material, base_alpha, args.calibration_duration)
        print(f'Calibrated {case}: fixed G={reference["properties"]["G"]:.8g}, '
              f'reference duration={args.calibration_duration:g} s', flush=True)
        durations = sorted(set(args.durations) | {args.duration})
        for duration in durations:
            prepared = prepare_duration_case(reference, fn, duration)
            alphas = (sorted(set(args.stress_scales) | {base_alpha})
                      if duration == args.duration else [base_alpha])
            scaled_cases = {alpha: prepare_stress_scale(prepared, alpha) for alpha in alphas}
            for alpha, scaled in scaled_cases.items():
                properties.append(dict(scaled['properties'],
                                       **sensitivity_tags(scaled, args, base_alpha)))
            for seed in args.seeds:
                tick = time.perf_counter()
                history = generate_history_state(prepared, seed)
                for alpha, scaled in scaled_cases.items():
                    factor = alpha / base_alpha
                    state = history if factor == 1 else scale_history_state(history, factor)
                    td, fd, char = run_realisation(scaled, seed, sources, history=state, quiet=True)
                    tags = sensitivity_tags(scaled, args, base_alpha)
                    for row in td + fd:
                        row.update(tags)
                    char.update(tags)
                    td_rows.extend(td)
                    fd_rows.extend(fd)
                    characters.append(char)
                del history, state
                print(f'Completed {case}, T={duration:g} s, seed={seed}, '
                      f'alpha={alphas}, {time.perf_counter() - tick:.1f} s', flush=True)
            pd.DataFrame(td_rows).to_csv(checkpoint_dir / 'TD.csv', index=False)
            pd.DataFrame(fd_rows).to_csv(checkpoint_dir / 'FD.csv', index=False)
            pd.DataFrame(characters).to_csv(checkpoint_dir / 'characteristics.csv', index=False)
            pd.DataFrame(properties).to_csv(checkpoint_dir / 'properties.csv', index=False)
            del prepared, scaled_cases, scaled
        warning_records.extend(dict(Case=case, category=w.category.__name__,
                                    message=str(w.message)) for w in caught)
    return td_rows, fd_rows, characters, properties, warning_records


def sensitivity_summaries(td, fd):
    """Retain loading condition, duration and alpha in all ensemble summaries."""
    mean_tables, comparison_tables = [], []
    for (duration, alpha), group in td.groupby(['duration_s', 'alpha'], sort=False):
        table = cycle_mean_summary(group)
        table.insert(0, 'alpha', alpha)
        table.insert(0, 'duration_s', duration)
        mean_tables.append(table)
    for (duration, alpha), group in fd.groupby(['duration_s', 'alpha'], sort=False):
        table = fd_comparison_summary(group)
        table.insert(0, 'alpha', alpha)
        table.insert(0, 'duration_s', duration)
        comparison_tables.append(table)
    keys = ['Case', 'duration_s', 'alpha', 'R_ref', 'corr', 'psd_source', 'method']
    reliability_rows = []
    for labels, group in fd.groupby(keys, sort=False):
        for ref in ('cycle', 'global'):
            row = dict(zip(keys, labels), reference=ref)
            z = group[f'z_{ref}'].to_numpy()
            valid = np.isfinite(z)
            values = z[valid]
            n = len(values)
            std_z = float(values.std(ddof=1)) if n > 1 else np.nan
            mcse_z = std_z / np.sqrt(n) if n > 1 else np.nan
            mean_z = float(values.mean()) if n else np.nan
            half_width = stats.t.ppf(.975, n - 1) * mcse_z if n > 1 else np.nan
            row.update(n_requested=len(group), n_valid=n, n_invalid=len(group) - n,
                       mean_z=mean_z, std_z=std_z, mcse_z=mcse_z,
                       mean_z_ci95_low=mean_z - half_width,
                       mean_z_ci95_high=mean_z + half_width)
            for name, column in [('RFC', f'D_RFC_{ref}'), ('FD', 'D_FD')]:
                rates = group[column].to_numpy()[valid]
                mean = float(rates.mean()) if n else np.nan
                std = float(rates.std(ddof=1)) if n > 1 else np.nan
                row.update({f'mean_{name}_rate': mean, f'std_{name}_rate': std,
                            f'cv_{name}_rate': std / mean if mean > 0 else np.nan})
            reliability_rows.append(row)
    return (pd.concat(mean_tables, ignore_index=True),
            pd.concat(comparison_tables, ignore_index=True),
            pd.DataFrame(reliability_rows))


def duration_changes(reliability, duration_data):
    selection = duration_data[['Case', 'duration_s', 'alpha']].drop_duplicates()
    data = reliability.merge(selection, on=['Case', 'duration_s', 'alpha'],
                             validate='many_to_one')
    keys = ['Case', 'alpha', 'R_ref', 'corr', 'psd_source', 'method', 'reference']
    longest = data[data.duration_s == data.duration_s.max()][keys + [
        'mean_z', 'mean_RFC_rate', 'std_z', 'cv_RFC_rate']].rename(columns={
            k: f'longest_{k}' for k in ('mean_z', 'mean_RFC_rate', 'std_z', 'cv_RFC_rate')})
    result = data.merge(longest, on=keys, validate='many_to_one')
    result['change_mean_z_vs_longest_percentage_points'] = 100 * (
        result.mean_z - result.longest_mean_z)
    result['ratio_mean_RFC_to_longest'] = result.mean_RFC_rate / result.longest_mean_RFC_rate
    result['longest_duration_s'] = data.duration_s.max()
    return result


def verify_sensitivity(td, fd, char, properties, args):
    checks = {}
    for (duration, alpha), group in td.groupby(['duration_s', 'alpha']):
        chosen = fd[(fd.duration_s == duration) & (fd.alpha == alpha)]
        chars = char[(char.duration_s == duration) & (char.alpha == alpha)]
        verify_results(group, chosen, chars)
    conditions = ['Case', 'duration_s', 'alpha', 'R_ref', 'corr']
    sizes = td.groupby(conditions).size()
    if not (sizes == len(args.seeds)).all():
        raise AssertionError('Incomplete realisation ensemble.')
    duration_td = td[td.is_duration_sweep]
    if (duration_td.groupby(['Case', 'R_ref']).Sm.nunique() != 1).any():
        raise AssertionError('Mean offset changed in the duration sweep.')
    duration_properties = properties[properties.is_duration_sweep]
    if (duration_properties.groupby('Case').G.nunique() != 1).any():
        raise AssertionError('Gain changed in the duration sweep.')
    target = fd[(fd.psd_source == 'target') & fd.is_duration_sweep]
    target_groups = target.groupby(['Case', 'R_ref', 'corr', 'method']).D_FD
    if (target_groups.nunique() > 1).any():
        raise AssertionError('Target reference changed with duration or seed.')
    checks.update(fixed_gain_across_durations=True, fixed_mean_across_durations=True,
                  fixed_target_across_durations_and_seeds=True,
                  complete_realisation_ensembles=True,
                  log_error_decomposition_passed=True)
    scale_fd = fd[fd.is_stress_scale_sweep & fd['corr'].isin(['SWT', 'Walker'])]
    baseline = scale_fd[scale_fd.is_main_condition]
    keys = ['Case', 'Seed', 'R_ref', 'corr', 'psd_source', 'method']
    columns = ['D_FD', 'D_RFC_global', 'D_RFC_cycle', 'z_global', 'z_cycle']
    pairs = scale_fd.merge(baseline[keys + columns], on=keys,
                           suffixes=('', '_baseline'), validate='many_to_one')
    k_map = properties.drop_duplicates('Case').set_index('Case').k
    expected_scale = (pairs.alpha / pairs.baseline_alpha)**pairs.Case.map(k_map)
    residuals = []
    for column in ('D_FD', 'D_RFC_global', 'D_RFC_cycle'):
        relative = pairs[column] / (pairs[f'{column}_baseline'] * expected_scale) - 1
        residuals.append(float(relative.abs().max()))
    for column in ('z_global', 'z_cycle'):
        residuals.append(float((pairs[column] - pairs[f'{column}_baseline']).abs().max()))
    checks['max_SWT_Walker_homogeneity_residual'] = max(residuals)
    if max(residuals) > 2e-7:
        raise AssertionError('SWT/Walker stress-scale homogeneity failed.')
    checks['SWT_Walker_relative_error_scale_invariance'] = True
    checks['invalid_cycle_RFC_rows'] = int((~np.isfinite(td.D_RFC_cycle)).sum())
    checks['TD_rows'] = len(td)
    checks['FD_rows'] = len(fd)
    checks['generated_histories'] = int(char[char.is_duration_sweep].shape[0])
    if args.baseline_results is not None:
        original_dir = args.baseline_results
        baseline_td = td[td.is_main_condition]
        baseline_fd = fd[fd.is_main_condition]
        maxima = []
        for filename, current, extra, numeric in [
            ('TD_mean_references_realizations.csv', baseline_td, [],
             ['D_RFC_global', 'D_RFC_cycle', 'Sm']),
            ('FD_TD_comparison_realizations.csv', baseline_fd, ['psd_source', 'method'],
             ['D_FD', 'z_cycle', 'z_global'])]:
            old = pd.read_csv(original_dir / filename)
            old = old[old.Case.isin(current.Case.unique()) & old.Seed.isin(args.seeds)]
            identifiers = ['Case', 'Seed', 'R_ref', 'corr'] + extra
            matched = current.merge(old[identifiers + numeric], on=identifiers,
                                    suffixes=('', '_old'), validate='one_to_one')
            if len(matched) != len(current) or len(old) != len(current):
                raise AssertionError('Baseline regression condition inventory differs.')
            for column in numeric:
                left, right = matched[column].to_numpy(), matched[f'{column}_old'].to_numpy()
                np.testing.assert_allclose(left, right, rtol=2e-10, atol=1e-14, equal_nan=True)
                finite = np.isfinite(left) & np.isfinite(right)
                if finite.any():
                    maxima.append(float(np.max(np.abs(left[finite] - right[finite])
                                               / np.maximum(np.abs(right[finite]), 1e-20))))
        checks['original_1000s_results_reproduced'] = True
        checks['baseline_max_relative_difference'] = max(maxima, default=0.)
    return checks


def plot_reliability(reliability, means, properties, out, show):
    """Use the original serif fonts, correction panels, method colours and PDF/PNG.

    The duration figure uses R_ref=0.1 and TB as an explicitly labelled example.
    Complete results for all R values and all three methods are saved as CSV.
    Bands are one sample standard deviation, not confidence intervals.
    """
    case_colours = dict(zip([s[0] for s in SCENARIOS],
                           ['#004851', '#823320', '#009EB4', '#999999',
                            '#78649A', '#B58A45', 'black']))
    for case in properties.Case.unique():
        base_alpha = float(properties.loc[properties.Case == case, 'baseline_alpha'].iloc[0])
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
        for axcol, corr in enumerate(CORRECTIONS):
            for source, colour, linestyle in [('welch', COLORS['DK'], '-'),
                                               ('target', COLORS['NB'], '--')]:
                group = reliability[(reliability.Case == case)
                                    & (reliability.alpha == base_alpha)
                                    & (reliability.R_ref == .1)
                                    & (reliability['corr'] == corr)
                                    & (reliability.method == 'TB')
                                    & (reliability.reference == 'cycle')
                                    & (reliability.psd_source == source)].sort_values('duration_s')
                x = group.duration_s.to_numpy()
                y, sd = 100 * group.mean_z.to_numpy(), 100 * group.std_z.to_numpy()
                axes[0, axcol].plot(x, y, 'o' + linestyle, color=colour, ms=4, label=source)
                axes[0, axcol].fill_between(x, y - sd, y + sd, color=colour, alpha=.10)
                axes[1, axcol].plot(x, sd, 'o' + linestyle, color=colour, ms=4)
            axes[0, axcol].axhline(0, color='.5', lw=.8)
            axes[0, axcol].set_title(corr)
            axes[1, axcol].set_xlabel('Record duration [s]')
            for ax in axes[:, axcol]:
                ax.grid(alpha=.15)
                ax.ticklabel_format(axis='y', style='plain', useOffset=False)
        axes[0, 0].set_ylabel(r'Mean $z_{\mathrm{cycle}}$ [%]')
        axes[1, 0].set_ylabel(r'SD of $z_{\mathrm{cycle}}$ [percentage points]')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=2)
        fig.suptitle(f'{case}, TB, $R_{{ref}}=0.1$, alpha={base_alpha:g}, '
                     'cycle-mean RFC reference, bands: mean +/- 1 SD', fontsize=12)
        fig.tight_layout(rect=(0, .06, 1, .95))
        save_figure(fig, out, f'duration_reliability_{case}', show)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7))
    main_duration = float(properties.loc[properties.is_main_condition, 'duration_s'].iloc[0])
    for ax, corr in zip(axes, CORRECTIONS):
        for case, colour in case_colours.items():
            group = means[(means.Case == case) & (means['corr'] == corr)
                          & (means.duration_s == main_duration) & (means.R_ref == .1)].sort_values('alpha')
            if group.empty:
                continue
            x = group.alpha.to_numpy()
            y = group.mean_damage_difference_pct.to_numpy()
            sd = group.std_damage_difference_pct.to_numpy()
            ax.plot(x, y, 'o--' if case == 'NB-control' else 'o-', color=colour,
                    ms=4, label=case)
            ax.fill_between(x, y - sd, y + sd, color=colour, alpha=.10)
        ax.axhline(0, color='.4', lw=.8)
        ax.axhspan(-10, 10, color='.8', alpha=.15)
        ax.set(title=corr, xlabel=r'Stress-scale fraction $\alpha$')
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)
        ax.grid(alpha=.15)
    axes[0].set_ylabel(r'$100(D_{\mathrm{global}}/D_{\mathrm{cycle}}-1)$ [%]')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=7, fontsize=10)
    fig.suptitle(f'$R_{{ref}}=0.1$, T={main_duration:g} s, mean +/- 1 SD, '
                 'grey: adopted 10% mean-approximation tolerance', fontsize=12)
    fig.tight_layout(rect=(0, .09, 1, .92))
    save_figure(fig, out, 'stress_scale_mean_approximation', show)


def run_sensitivity(args, scenarios, sources, out):
    started = time.perf_counter()
    metadata = dict(
        started_UTC=datetime.now(timezone.utc).isoformat(), status='running',
        main_psd_source='welch', reliability_psd_reference='target',
        primary_RFC_reference='cycle', secondary_RFC_reference='global',
        duration_grid_s=sorted(set(args.durations) | {args.duration}),
        main_duration_s=args.duration, calibration_duration_s=args.calibration_duration,
        stress_scale_grid=sorted(args.stress_scales), stress_scale_duration_s=args.duration,
        evaluation_seeds=args.seeds, calibration_seeds=list(SEED_LIST),
        offset_reference_seed=OFFSET_REFERENCE_SEED, R_ref_values=R_list,
        cases=[s[0] for s in scenarios], workers=args.workers,
        duration_design='Independent Fourier syntheses at each duration. Fixed gain, '
                        'pilot-derived means and target spectral moments from the reference '
                        'calibration duration. Same seed labels do not imply nested records.',
        stress_scale_design='Paired positive scaling of the same cycles and Welch moments. '
                            'Amplitudes and imposed mean scale together at fixed R_ref. '
                            'Original alpha is retained for every case.',
        Welch_definition='Original variance-corrected Hann Welch PSD, nperseg=8192, '
                         '50% overlap. Segment length is fixed within a case across durations.',
        target_definition='Deterministic expected damage RATE from fixed reference-grid '
                          'moments. Fixed across evaluation seeds and durations at each alpha.',
        comparison_rates='All damages are rates per second. RFC uses actual elapsed time '
                         '(N-1)/fs, not an unnormalised accumulated damage.',
        uncertainty='Sample SD across independent seeds within each fixed condition. '
                    'Student-t 95% CIs concern the mean at that condition, conditional on '
                    'calibration and material parameters. Differences between durations are '
                    'descriptive, not independent-sample significance tests.',
        mean_tolerance='Adopted abs(D_RFC_global/D_RFC_cycle - 1) <= 10%. '
                       'This concerns residual means only, not total spectral-model accuracy.',
        homogeneity='SWT and Walker corrected damages scale as stress**k. Their relative '
                    'errors are invariant to the proportional alpha sweep under these '
                    'power-law assumptions. This is a mathematical check, not independent '
                    'evidence of material or loading-domain validity.',
        invalid_values='Undefined Goodman denominators remain NaN with explicit status and '
                       'valid/invalid counts. No stress clipping or silent case deletion.',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        shared_model_sha256=hashlib.sha256(Path(fsm.__file__).read_bytes()).hexdigest(),
        versions=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                      pandas=pd.__version__, matplotlib=matplotlib.__version__,
                      rainflow=rainflow.__version__))
    metadata_path = out / 'sensitivity_run_metadata.json'
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Sensitivity assessment: durations={metadata["duration_grid_s"]}, '
          f'alpha={args.stress_scales}, seeds={args.seeds}, workers={args.workers}', flush=True)
    accumulated = [[], [], [], [], []]
    if args.workers == 1:
        for scenario in scenarios:
            result = run_sensitivity_case(scenario, args, sources, out)
            for dest, rows in zip(accumulated, result):
                dest.extend(rows)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(run_sensitivity_case, scenario, args, sources, out): scenario[0]
                       for scenario in scenarios}
            for future in as_completed(futures):
                result = future.result()
                for dest, rows in zip(accumulated, result):
                    dest.extend(rows)
                print(f'Case checkpoint complete: {futures[future]}', flush=True)
    td, fd, char, properties = [pd.DataFrame(rows) for rows in accumulated[:4]]
    warning_records = accumulated[4]
    ordering = ['Case', 'duration_s', 'alpha', 'Seed', 'R_ref', 'corr']
    td = td.sort_values(ordering).reset_index(drop=True)
    fd = fd.sort_values(ordering + ['psd_source', 'method']).reset_index(drop=True)
    for name, data in [('TD_sensitivity_realizations.csv', td),
                       ('FD_TD_sensitivity_realizations.csv', fd),
                       ('sensitivity_characteristics.csv', char),
                       ('sensitivity_case_properties.csv', properties)]:
        data.to_csv(out / name, index=False)
    means, comparisons, reliability = sensitivity_summaries(td, fd)
    durations = duration_changes(reliability, td[td.is_duration_sweep])
    for name, data in [('cycle_mean_sensitivity_summary.csv', means),
                       ('FD_TD_sensitivity_summary.csv', comparisons),
                       ('reliability_by_condition.csv', reliability),
                       ('duration_changes_vs_longest.csv', durations),
                       ('stress_scale_reliability.csv', reliability.merge(
                           td[td.is_stress_scale_sweep][['Case', 'duration_s', 'alpha']].drop_duplicates(),
                           on=['Case', 'duration_s', 'alpha'], validate='many_to_one'))]:
        data.to_csv(out / name, index=False)
    main_td, main_fd = td[td.is_main_condition], fd[fd.is_main_condition]
    main_dir = out / 'main_comparison_welch'
    main_dir.mkdir(exist_ok=True)
    main_td.to_csv(main_dir / 'TD_mean_references_realizations.csv', index=False)
    main_fd[main_fd.psd_source == 'welch'].to_csv(
        main_dir / 'FD_TD_comparison_realizations.csv', index=False)
    main_properties = properties[properties.is_main_condition]
    main_properties.to_csv(main_dir / 'case_properties.csv', index=False)
    main_means, main_comparison, _ = sensitivity_summaries(main_td, main_fd)
    main_means.to_csv(main_dir / 'cycle_mean_summary.csv', index=False)
    main_comparison[main_comparison.psd_source == 'welch'].to_csv(
        main_dir / 'FD_TD_summary_by_condition.csv', index=False)
    main_overall = fd_overall_summary(main_fd)
    main_overall[main_overall.psd_source == 'welch'].to_csv(
        main_dir / 'FD_TD_overall_summary.csv', index=False)
    convergence_summary(main_td, args.seeds).to_csv(
        main_dir / 'ensemble_convergence.csv', index=False)
    target_dir = out / 'target_PSD_reliability_reference'
    target_dir.mkdir(exist_ok=True)
    main_fd[main_fd.psd_source == 'target'].to_csv(
        target_dir / 'FD_TD_reference_realizations.csv', index=False)
    checks = verify_sensitivity(td, fd, char, properties, args)
    (out / 'sensitivity_checks.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    (out / 'sensitivity_warnings.json').write_text(json.dumps(warning_records, indent=2), encoding='utf-8')
    if not args.no_plots:
        figures = out / 'reliability_figures'
        figures.mkdir(exist_ok=True)
        plot_reliability(reliability, means, properties, figures, args.show)
        plot_cycle_mean_effect(main_means, main_dir, args.show)
        plot_error_summary(main_overall, ['welch'], main_dir, args.show)
        baseline = baseline_adjusted_metrics(main_fd)
        plot_baseline_lines(baseline, 'welch', main_dir, args.show)
        for case, *_ in scenarios:
            plot_parity(main_fd, case, 'welch', main_dir, args.show)
    metadata.update(status='complete', completed_UTC=datetime.now(timezone.utc).isoformat(),
                    elapsed_s=time.perf_counter() - started,
                    TD_rows=len(td), FD_rows=len(fd), warning_count=len(warning_records),
                    checks=checks)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Sensitivity assessment complete in {metadata["elapsed_s"]:.1f} s. '
          f'Checks: {checks}', flush=True)
    if args.show:
        plt.show()
    return dict(TD=td, FD=fd, means=means, reliability=reliability,
                duration_changes=durations, checks=checks, metadata=metadata)


def main(argv=None):
    global TB_FORMULATION
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=T)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(EVALUATION_SEEDS))
    parser.add_argument('--cases', nargs='+', choices=[s[0] for s in SCENARIOS])
    parser.add_argument('--psd-source', choices=['target', 'welch', 'both'], default='both')
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).resolve().parent / 'numerical_results')
    parser.add_argument('--show', action='store_true')
    parser.add_argument('--no-plots', action='store_true')
    parser.add_argument('--self-check', action='store_true')
    parser.add_argument('--tb-formulation', choices=['component','multiplier'],
                        default='component', help='TB component integrals or earlier multiplier.')
    parser.add_argument('--sensitivity', action='store_true',
                        help='Run duration and proportional stress-scale sensitivity checks.')
    parser.add_argument('--durations', type=float, nargs='+', default=list(DURATION_GRID))
    parser.add_argument('--stress-scales', type=float, nargs='+', default=list(STRESS_SCALE_GRID))
    parser.add_argument('--calibration-duration', type=float, default=T)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--baseline-results', type=Path,
                        help='Optional original result directory for regression checks.')
    args = parser.parse_args(argv)
    TB_FORMULATION = args.tb_formulation
    if not np.isfinite(args.duration) or args.duration < 10:
        parser.error('Use at least 10 seconds to resolve the 10 Hz NB-control band.')
    if len(args.seeds) != len(set(args.seeds)):
        parser.error('Evaluation seeds must be unique.')
    if set(args.seeds) & (set(SEED_LIST) | {OFFSET_REFERENCE_SEED}):
        parser.error('Evaluation seeds must not overlap calibration or reference seeds 1-6.')
    if args.sensitivity:
        if any(not np.isfinite(t) or t < 10 for t in args.durations + [args.calibration_duration]):
            parser.error('Sensitivity durations must be finite and at least 10 seconds.')
        if any(not np.isfinite(a) or a <= 0 for a in args.stress_scales):
            parser.error('Stress-scale fractions must be finite and positive.')
        if len(set(args.durations)) < 2 or len(set(args.stress_scales)) < 2:
            parser.error('Sensitivity requires at least two durations and two stress scales.')
        if len(args.seeds) < 2 or args.workers < 1:
            parser.error('Sensitivity requires at least two seeds and a positive worker count.')
        if args.psd_source != 'both':
            parser.error('Sensitivity retains Welch and target results. Use --psd-source both.')
        if args.show and args.workers > 1:
            parser.error('Use one worker with --show. Batch workers use hidden figures.')
        if args.baseline_results is not None:
            args.baseline_results = args.baseline_results.resolve()
    if args.self_check:
        run_self_checks()
        return
    sources = ['welch', 'target'] if args.psd_source == 'both' else [args.psd_source]
    scenarios = [s for s in SCENARIOS if args.cases is None or s[0] in args.cases]
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})
    if args.sensitivity:
        return run_sensitivity(args, scenarios, sources, out)
    started = time.perf_counter()
    metadata = dict(
        started_UTC=datetime.now(timezone.utc).isoformat(), duration_s=args.duration,
        evaluation_seeds=args.seeds, calibration_seeds=list(SEED_LIST),
        offset_reference_seed=OFFSET_REFERENCE_SEED, psd_sources=sources,
        main_psd_source='welch' if 'welch' in sources else 'target',
        primary_RFC_reference='cycle',
        reliability_psd_reference='target' if 'target' in sources else None,
        cases=[s[0] for s in scenarios],
        R_ref_values=R_list,
        R_definition='Sm = Sa_reference * (1+R_ref)/(1-R_ref); '
                     'Sa_reference is count-weighted RFC amplitude from independent seed 6; '
                     'Sm is fixed across evaluation realisations; individual cycle R varies.',
        NB_control=dict(shape='rectangular one-sided PSD', centre_Hz=NB_CENTRE_HZ,
                        half_width_Hz=NB_HALF_WIDTH_HZ, fs_Hz=NB_SAMPLE_RATE_HZ,
                        material='S355', zero_mean_peak_fraction=.75,
                        expected_property='alpha2 approaches 1; residual cycle means small, not exactly zero'),
        scope='Conditional extension when constant-cycle-mean approximation is adequate; '
              '5% and 10% bands are descriptive diagnostics, not universal validity thresholds.',
        TB_implementation=TB_FORMULATION,
        TB_component_formula='b*d_NB(Sm)+(1-b)*alpha2**(k-1)*d_NB(Sm/alpha2) for SWT/Walker.',
        stress_limits='No stress clipping or removal of over-limit histories. '
                      'Yield/ultimate exceedances are reported; numerical agreement alone '
                      'does not establish physical applicability. Nonpositive Goodman '
                      'denominators produce NaN with explicit status and invalid counts.',
        CI_definition='Student-t 95% CI of ensemble mean log10 ratio, transformed back. '
                      'Conditional on calibration, material parameters and finite comparisons. '
                      'Not a prediction interval or a material-parameter confidence interval.',
        convergence='Prefix realisation counts assess Monte Carlo stability only. '
                    'No record-length convergence is claimed.',
        versions=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                      pandas=pd.__version__, matplotlib=matplotlib.__version__,
                      rainflow=rainflow.__version__),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        shared_model_sha256=hashlib.sha256(Path(fsm.__file__).read_bytes()).hexdigest())
    (out / 'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Running {len(scenarios)} cases x {len(args.seeds)} realisations; '
          f'T={args.duration:g} s; FD PSD sources: {sources}', flush=True)
    print(f'Output directory: {out}', flush=True)
    td_all, fd_all, characteristics, properties = [], [], [], []
    warning_records = []
    for case, fn, material, alpha in scenarios:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            # The gain and the reference mean are calibrated on --calibration-duration
            # (1000 s by default). Longer evaluation records reuse that calibration.
            prepared = prepare_case(case, fn, material, alpha, args.calibration_duration)
            if args.duration != args.calibration_duration:
                prepared = prepare_duration_case(prepared, fn, args.duration)
            properties.append(prepared['properties'])
            print(f'Prepared {case}: target alpha2='
                  f'{prepared["properties"]["alpha2_target"]:.6f}, '
                  f'fixed G={prepared["properties"]["G"]:.6g}', flush=True)
            for seed in args.seeds:
                td_rows, fd_rows, char = run_realisation(prepared, seed, sources)
                td_all.extend(td_rows)
                fd_all.extend(fd_rows)
                characteristics.append(char)
            del prepared
            warning_records.extend(dict(Case=case, category=w.category.__name__,
                                        message=str(w.message)) for w in caught)
        # Checkpoints preserve completed cases if a later calculation fails.
        pd.DataFrame(td_all).to_csv(out / 'TD_mean_references_realizations.csv', index=False)
        pd.DataFrame(fd_all).to_csv(out / 'FD_TD_comparison_realizations.csv', index=False)
        pd.DataFrame(characteristics).to_csv(out / 'realization_characteristics.csv', index=False)
        pd.DataFrame(properties).to_csv(out / 'case_properties.csv', index=False)
    td, fd = pd.DataFrame(td_all), pd.DataFrame(fd_all)
    char = pd.DataFrame(characteristics)
    means = cycle_mean_summary(td)
    fd_summary = fd_comparison_summary(fd)
    overall = fd_overall_summary(fd)
    convergence = convergence_summary(td, args.seeds)
    baseline = baseline_adjusted_metrics(fd)
    for filename, table in [('cycle_mean_summary.csv', means),
                            ('FD_TD_summary_by_condition.csv', fd_summary),
                            ('FD_TD_overall_summary.csv', overall),
                            ('ensemble_convergence.csv', convergence),
                            ('baseline_adjusted_deviations.csv', baseline)]:
        table.to_csv(out / filename, index=False)
    checks = verify_results(td, fd, char)
    (out / 'numerical_checks.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    (out / 'numerical_warnings.json').write_text(json.dumps(warning_records, indent=2), encoding='utf-8')
    if not args.no_plots:
        plot_spectra(out, args.show)
        plot_cycle_mean_effect(means, out, args.show)
        plot_error_summary(overall, ['welch'] if 'welch' in sources else sources, out, args.show)
        if 'target' in sources:
            plot_error_summary(overall, ['target'], out, args.show,
                               stem='target_PSD_reliability_errors_both_references')
        for source in sources:
            plot_baseline_lines(baseline, source, out, args.show)
        parity_source = 'welch' if 'welch' in sources else 'target'
        for case, *_ in scenarios:
            plot_parity(fd, case, parity_source, out, args.show)
    metadata.update(completed_UTC=datetime.now(timezone.utc).isoformat(),
                    elapsed_s=time.perf_counter() - started,
                    TD_rows=len(td), FD_rows=len(fd), warning_count=len(warning_records))
    (out / 'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('\nCycle-mean approximation (10% band is descriptive):', flush=True)
    print(means.groupby(['Case', 'corr'], sort=False).agg(
        maximum_abs_damage_error_pct=('max_abs_damage_difference_pct', 'max'),
        finite_comparisons=('n_valid', 'sum'), invalid_comparisons=('n_invalid', 'sum'),
        within_10pct=('within_10pct_count', 'sum')).to_string(), flush=True)
    print('\nPooled IEC RMS log10 errors:', flush=True)
    print(overall[overall.Case == 'IEC-pooled'].to_string(index=False), flush=True)
    print(f'\nCompleted in {metadata["elapsed_s"]:.1f} s. Checks: {checks}', flush=True)
    if args.show:
        plt.show()
    return dict(TD=td, FD=fd, properties=pd.DataFrame(properties),
                characteristics=char, cycle_mean_summary=means,
                FD_summary=fd_summary, overall=overall, convergence=convergence,
                baseline=baseline, checks=checks, metadata=metadata)


if __name__ == '__main__':
    main()


