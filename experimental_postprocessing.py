# -*- coding: utf-8 -*-
"""Batch fatigue assessment of measured experimental force histories.

Keep this script and spectral_fatigue.py in the repository root, with the
recorded histories in experimental_data/ (single or multipart HDF5).
Run: python experimental_postprocessing.py
TB uses the component formulation (spectral_fatigue.Tovo_Benasciutti_components).

"""
from pathlib import Path
import re
import h5py
import numpy as np
import pandas as pd
import scipy.signal as sig
from scipy.stats import linregress
import rainflow
import spectral_fatigue as fsm

# 1. Settings: paths are relative to this script, not the working directory.
DATA_DIR = Path(__file__).resolve().parent / 'experimental_data'
TESTS = ['VA1-CM3']  # None: all files; or ['VA1-CM3', 'VA2-CM2'].
CORRECTIONS = ('SWT', 'Walker', 'Goodman')
RFC_MEAN_STRESS_MODE = 'cycle'  # 'cycle' or 'global'; supplied script used cycle.
DIAMETER_MM = 8.0
# Correction-specific calibrations from S-N fitting/Fatigue_SN_Fitting.py (Dowling regression).
# S_ar = sigma_f_prime * (2*N_f)**b, with N_f in cycles.
SN_FITS_2NF = {
    'SWT':     {'sigma_f_prime': 1807.93, 'b': -0.155766},
    'Walker':  {'sigma_f_prime': 1778.30, 'b': -0.154130},  # gamma fixed at 0.4774
    'Goodman': {'sigma_f_prime': 1751.80, 'b': -0.152827},
}
SU_MPA = 572.0
GAMMA_WALKER = 0.4774  # Dowling et al. (2009), Table 2, AA 7075-T6


def get_material_params(correction):
    """Return the S-N calibration of the selected correction in the stress-range convention."""
    fit = SN_FITS_2NF[correction]
    k = -1.0 / fit['b']
    # N_f = C_range / (2 * S_ar)**k (reversals-to-cycles conversion).
    C_range = 0.5 * (2.0 * fit['sigma_f_prime'])**k
    return {'k': k, 'C_range': C_range, 'b': fit['b'],
            'sigma_f_prime': fit['sigma_f_prime']}


WINDOW_SIZE = 100  # Samples in the rolling standard-deviation window.
START_STD_KN = 0.2  # Rolling standard deviation threshold for detecting fatigue start.
PEAK_PROMINENCE_KN = 0.5  # Minimum peak prominence, used for trimming and cycle detection.
TIME_COLUMN = 'C_1_Time[s]'
LOAD_COLUMN = 'C_1_Load[kN]'
STROKE_COLUMN = 'C_1_Stroke[mm]'


# 2. File discovery and cleaning (HDF5/GZIP9).
def canonical_test_name(name):
    match = re.fullmatch(r'VA(\d+)-CM(\d+)', name, re.IGNORECASE)
    if match is None:
        raise ValueError(f'Unrecognised test name: {name}')
    return f'VA{int(match[1])}-CM{int(match[2])}'


def discover_files(data_dir=DATA_DIR):
    """Group single-file and numbered HDF5 parts into complete tests."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f'Place HDF5 experimental data in {data_dir}')

    groups = {}
    pattern = re.compile(r'(VA\d+-CM\d+)(?:_part_(\d+))?', re.IGNORECASE)
    for path in sorted(data_dir.iterdir()):
        if path.suffix.lower() not in ('.h5', '.hdf5'):
            continue
        match = pattern.fullmatch(path.stem)
        if match is None:
            continue
        name = canonical_test_name(match.group(1))
        part_number = int(match.group(2)) if match.group(2) else None
        groups.setdefault(name, []).append((part_number, path))

    selected = None if TESTS is None else {canonical_test_name(name) for name in TESTS}
    if selected is not None:
        missing = selected - groups.keys()
        if missing:
            raise FileNotFoundError(f'Missing selected tests: {sorted(missing)}')
        groups = {name: parts for name, parts in groups.items() if name in selected}
    if not groups:
        raise FileNotFoundError(f'No matching VAx-CMx HDF5 files in {data_dir}')

    files = {}
    for name, entries in sorted(groups.items()):
        singles = [path for number, path in entries if number is None]
        parts = [(number, path) for number, path in entries if number is not None]
        if singles and parts:
            raise ValueError(f'{name}: both a complete file and numbered parts found; '
                             'remove the duplicate representation')
        if len(singles) > 1:
            raise ValueError(f'{name}: multiple unsplit HDF5 files found')
        if singles:
            files[name] = [singles[0]]
            continue
        numbers = [number for number, _ in parts]
        if len(numbers) != len(set(numbers)):
            raise ValueError(f'{name}: duplicate part numbers: {numbers}')
        ordered = sorted(parts)
        expected = list(range(1, len(ordered) + 1))
        if [number for number, _ in ordered] != expected:
            raise ValueError(f'{name}: missing HDF5 part(s), found {numbers}, '
                             f'expected {expected}')
        files[name] = [path for _, path in ordered]
    return files


def load_hdf5_parts(paths):
    """Read consecutive HDF5 parts and reconstruct original sample order."""
    required = ('S/No', TIME_COLUMN, LOAD_COLUMN, STROKE_COLUMN)
    frames = []
    total_samples = None
    previous_stop = None
    previous_time = None
    expected_source = None

    for part_index, path in enumerate(paths, start=1):
        with h5py.File(path, 'r') as h5:
            missing = [col for col in required if col not in h5]
            if missing:
                raise ValueError(f'{path.name}: missing datasets {sorted(missing)}')
            lengths = {len(h5[col]) for col in required}
            if len(lengths) != 1:
                raise ValueError(f'{path.name}: columns have different row counts')
            n = lengths.pop()
            if n == 0:
                raise ValueError(f'{path.name}: empty HDF5 part')

            if len(paths) > 1:
                attrs = h5.attrs
                for key in ('part_number', 'total_parts', 'start_row_zero_based',
                            'stop_row_exclusive', 'total_samples'):
                    if key not in attrs:
                        raise ValueError(f'{path.name}: missing split metadata {key}')
                if int(attrs['part_number']) != part_index or int(attrs['total_parts']) != len(paths):
                    raise ValueError(f'{path.name}: inconsistent part numbering')
                start, stop = int(attrs['start_row_zero_based']), int(attrs['stop_row_exclusive'])
                if stop - start != n or start != (0 if previous_stop is None else previous_stop):
                    raise ValueError(f'{path.name}: gap or overlap in stored row boundaries')
                previous_stop = stop
                part_total = int(attrs['total_samples'])
                if total_samples is None:
                    total_samples = part_total
                elif total_samples != part_total:
                    raise ValueError(f'{path.name}: inconsistent total sample count')
                source = attrs.get('source_filename', None)
                if expected_source is None:
                    expected_source = source
                elif source != expected_source:
                    raise ValueError(f'{path.name}: inconsistent source filename')

            # Keep float32 load/stroke as they were stored. Calculations
            # subsequently follow the original post-processing implementation.
            data = {col: h5[col][:] for col in (TIME_COLUMN, LOAD_COLUMN, STROKE_COLUMN)}
            time = data[TIME_COLUMN]
            if previous_time is not None and time[0] <= previous_time:
                raise ValueError(f'{path.name}: non-increasing time between parts')
            previous_time = time[-1]
            frames.append(pd.DataFrame(data))
        print(f'  Loaded {path.name}: {n:,} samples', flush=True)

    raw = pd.concat(frames, ignore_index=True, copy=False)
    if total_samples is not None and len(raw) != total_samples:
        raise ValueError(f'Incomplete reconstruction: expected {total_samples:,} '
                         f'rows, obtained {len(raw):,}')
    return raw


def read_and_trim(paths):
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    raw = load_hdf5_parts(paths)
    label = paths[0].name
    raw = raw.loc[:, ~raw.columns.str.contains('^Unnamed')]
    for column in (TIME_COLUMN, LOAD_COLUMN):
        if column not in raw:
            raise ValueError(f'{label}: missing {column}')
        raw[column] = pd.to_numeric(raw[column], errors='raise')
    t, load = raw[TIME_COLUMN].to_numpy(), raw[LOAD_COLUMN].to_numpy()
    if len(t) < WINDOW_SIZE or not np.all(np.isfinite(t) & np.isfinite(load)):
        raise ValueError(f'{label}: short or non-finite signal')
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError(f'{label}: time must increase strictly')
    fs = 1 / np.mean(dt)
    starts = np.flatnonzero(raw[LOAD_COLUMN].rolling(WINDOW_SIZE).std() > START_STD_KN)
    start = int(starts[0]) if len(starts) else 0
    high, low = np.percentile(load, [95, 5])
    end = len(raw) - 1
    for i in range(len(raw)-1, start, -1):
        if load[i] > high - 0.5*(high-low) and load[i] > low:
            end = i
            break
    clean = raw.iloc[start:end].reset_index(drop=True)
    peaks, _ = sig.find_peaks(clean[LOAD_COLUMN], prominence=PEAK_PROMINENCE_KN)
    if len(peaks):
        clean = clean.iloc[:peaks[-1]].reset_index(drop=True)
    if len(clean) < 3 or clean[TIME_COLUMN].iloc[-1] <= clean[TIME_COLUMN].iloc[0]:
        raise ValueError(f'{label}: insufficient data after trimming')
    return raw, clean, fs


# 3. Fatigue calculations.
def equivalent_amplitude(sa, sm, correction):
    su, gamma = SU_MPA, GAMMA_WALKER
    if correction == 'SWT':
        return np.sqrt(np.maximum(sa*(sa+sm), 0))
    if correction == 'Walker':
        return np.where(sa+sm > 0, np.maximum(sa+sm, 1e-6)**(1-gamma)*sa**gamma, 0)
    if correction == 'Goodman':
        if np.any(sm >= su):
            raise ValueError('Goodman requires mean stress below ultimate strength')
        return sa/(1-sm/su)
    raise ValueError(f'Unknown correction: {correction}')


def process_test(name, path):
    raw, clean, fs = read_and_trim(path)
    time, load = clean[TIME_COLUMN].to_numpy(), clean[LOAD_COLUMN].to_numpy()
    stress = load*1000/(np.pi*DIAMETER_MM**2/4)
    duration = float(time[-1]-time[0]); mean = float(stress.mean())
    peaks, _ = sig.find_peaks(load, prominence=PEAK_PROMINENCE_KN)
    n_exp = max(len(peaks)-1, 0)
    if n_exp == 0:
        raise ValueError(f'{name}: no complete peak-to-peak cycles detected')
    cycles = np.asarray(list(rainflow.extract_cycles(stress)), dtype=float)
    sa, cycle_mean, count = cycles[:, 0]/2, cycles[:, 1], cycles[:, 2]
    if RFC_MEAN_STRESS_MODE not in ('cycle', 'global'):
        raise ValueError('RFC_MEAN_STRESS_MODE must be cycle or global')
    sm = cycle_mean if RFC_MEAN_STRESS_MODE == 'cycle' else np.full_like(sa, mean)
    # Preserve the supplied postprocessor's conversion from predicted seconds
    # to predicted cycles. This counts RFC records, including half-cycle records
    # individually; it is not the count-weighted RFC frequency.
    life_frequency = len(cycles)/duration
    su, gamma = SU_MPA, GAMMA_WALKER
    f, Pxx = sig.welch(stress-mean, fs=fs, nperseg=min(len(stress), 8192))
    moments = fsm.spectral_moments(f, Pxx)
    rows = []
    for correction in CORRECTIONS:
        material = get_material_params(correction)
        k, C = material['k'], material['C_range']
        sar = equivalent_amplitude(sa, sm, correction)
        d_rfc = float(np.sum(count*(2*sar)**k/C)/duration)
        if correction == 'Goodman':
            factor = float(equivalent_amplitude(np.array([1.0]), np.array([mean]), correction)[0])
            mo = fsm.spectral_moments(f, Pxx*factor**2)
            args = {}  # Avoid applying Goodman twice.
        else:
            mo = moments
            args = dict(Sm_cor=correction, Sm=mean, Su=su, gamma=gamma)
        nu0 = np.sqrt(mo[2]/mo[0])/(2*np.pi)
        nb = fsm.Narrowband(k, C, mo, nu0, **args)
        damage = {'RFC': d_rfc, 'NB': nb, 'TB': fsm.Tovo_Benasciutti_components(mo, k, C, **args),
            'DK': fsm.Dirlik(mo, k, C, **args)}
        for method, rate in damage.items():
            life = life_frequency/rate if rate > 0 else np.inf
            rows.append(dict(Test=name, Correction=correction, Method=method,
                N_f_pred=life, N_f_exp_detected=n_exp, Error_percent=100*(life/n_exp-1)))
    stats = dict(Test=name, Duration_s=duration, Sampling_Hz=fs,
        Start_s=float(time[0]), End_s=float(time[-1]), N_f_exp_detected=n_exp,
        Test_frequency_Hz=n_exp/duration, Life_conversion_Hz=life_frequency,
        Mean_force_kN=float(load.mean()), Std_force_kN=float(load.std()),
        Mean_stress_MPa=mean, Std_stress_MPa=float(stress.std()),
        R_est=float((load.mean()-load.std())/(load.mean()+load.std())),
        RFC_weighted_cycles=float(count.sum()), RFC_mean_mode=RFC_MEAN_STRESS_MODE)
    if STROKE_COLUMN in clean and clean[STROKE_COLUMN].std() > 0:
        stats['Stiffness_kN_per_mm'] = float(linregress(clean[STROKE_COLUMN], load).slope)
    return stats, pd.DataFrame(rows)


# 4. Main routine: prints the prediction tables (figures: experimental_visualisation.py).
def main(data_dir=DATA_DIR):
    statistics, results = [], []
    for name, paths in discover_files(Path(data_dir)).items():
        print(f'Reading {name}: {len(paths)} HDF5 file(s)', flush=True)
        stats, fatigue = process_test(name, paths)
        statistics.append(stats); results.append(fatigue)
        print(f'Completed {name}', flush=True)
    statistics = pd.DataFrame(statistics); results = pd.concat(results, ignore_index=True)
    print('\nFatigue results: correction-specific S-N fits (SWT, Walker, Goodman)\n')
    print(results.to_string(index=False, float_format=lambda value: f'{value:.6g}'))
    return statistics, results


if __name__ == '__main__':
    main()
