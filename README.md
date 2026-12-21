# Mean-stress corrections in spectral fatigue assessment

Python implementations and data accompanying *A spectral fatigue assessment framework integrating nonlinear SWT and Walker mean-stress corrections*. The repository supports S–N calibration, experimental fatigue-life assessment and numerical frequency-domain (FD) versus time-domain (TD) benchmarking.

The spectral methods are narrow-band (NB), Tovo–Benasciutti (TB) and Dirlik (DK). Rainflow counting (RFC) provides the TD reference. SWT and Walker are incorporated directly into the spectral damage integrals, while Goodman is evaluated using the established PSD-transformation approach.

This version corresponds to the **revised manuscript**. Figure and table numbers below refer to the revised manuscript.

## Authors

Eguzkiñe Martinez-Puente, Diego Díaz-Salamanca, Iñigo Llavori, Miguel Muñiz-Calvente and Markel Penalba.

## Citation

If you use this code or the experimental data, please cite the accompanying article:

> E. Martinez-Puente, D. Díaz-Salamanca, I. Llavori, M. Muñiz-Calvente, M. Penalba. *A spectral fatigue assessment framework integrating nonlinear SWT and Walker mean-stress corrections*. Submitted, 2026.

The DOI will be added here upon publication.

## Repository structure

| File or directory | Purpose |
|-|-|
| `spectral_fatigue.py` | Shared spectral moments and NB, TB and DK damage implementations, including the nonlinear mean-stress corrections. |
| `numerical_evaluation.py` | Synthesises stationary Gaussian stress histories from six IEC 60068-2-64 spectra and a Gaussian narrow-band control, and compares FD damage with cycle-mean and global-mean RFC. Writes CSV tables and diagnostic figures. |
| `experimental_postprocessing.py` | Processes the recorded variable-amplitude histories and prints RFC, NB, TB and DK fatigue-life predictions for SWT, Walker and Goodman. |
| `experimental_visualisation.py` | Draws the experimental figures from the predicted lives embedded in the script. |
| `S-N fitting/` | Constant-amplitude data and the S–N calibration of SWT, Walker and Goodman (Fig. 2). |
| `experimental_data/` | Recorded variable-amplitude force histories (HDF5, large records split into parts). |
| `analysis/` | Scripts that regenerate the manuscript figures and tables from the saved results. |
| `results/` | Saved results used in the manuscript (see below). |
| `Supplementary experimental fatigue-life results and predictions.xlsx` | Measured and predicted lives of the thirteen tests and their logarithmic errors. |

## Requirements

```bash
pip install numpy scipy pandas matplotlib rainflow h5py openpyxl
```

Run every script from the repository root.

## Calculation conventions

* The Basquin relationship is calibrated with equivalent fully reversed stress amplitudes. The assessment routines convert the coefficients to the **stress-range** convention used by `spectral_fatigue.py`.
* **TB** corrects its narrow-band (LC) and range-counting (RC) components independently: `b·d_NB(Sm) + (1−b)·α2^(k−1)·d_NB(Sm/α2)` for SWT and Walker (`Tovo_Benasciutti_components`). The earlier multiplier form remains available as `Tovo_Benasciutti` and through `--tb-formulation multiplier`.
* **Dirlik** with SWT and Walker is evaluated by direct integration of the Dirlik amplitude density, without a calibration factor.
* **Two RFC references** are reported. *Cycle-mean RFC* applies each correction with the mean of every counted cycle and is the primary reference. *Global-mean RFC* assigns the process mean to every cycle, as in the spectral calculation. Their ratio `Q = d_TD,cycle / d_TD,global` measures the effect of the constant-mean approximation.
* **Reference ratio** `R_ref` labels the imposed process mean, `Sm = Sa_ref (1 + R_ref)/(1 − R_ref)`, where `Sa_ref` is the count-weighted RFC amplitude of an independent reference history. Individual cycle stress ratios remain distributed around `R_ref`.

The framework is intended for stationary loading with an approximately constant mean stress.

## S–N material calibration

```bash
python "S-N fitting/Fatigue_SN_Fitting.py"
```

Calibrates the Basquin parameters independently for SWT, Walker and Goodman by inverse regression (logarithmic life as the dependent variable); for Walker, γ is fixed at 0.4774 (Dowling et al., 2009, AA 7075-T6), because the two tests at R = 0.03 cannot determine it. Run-outs are excluded from fitting and retained for display. Saves and displays Fig. 2 (`SN_corrections.pdf`).

## Experimental assessment

```bash
python experimental_postprocessing.py        # set TESTS = None to process all thirteen tests
python experimental_visualisation.py         # set SAVE_FIGURES = True to write the figures
python analysis/experimental_loading_figures.py
python analysis/experimental_cycle_R.py
```

| Output | Script |
|-|-|
| Fig. 5, estimated clipped-cycle percentages | `analysis/experimental_loading_figures.py` |
| Fig. 6, measured rainflow amplitude distributions and Rayleigh reference | `analysis/experimental_loading_figures.py` |
| Fig. 7, predicted versus measured lives | `experimental_visualisation.py` |
| Fig. 8, RMS logarithmic FD–RFC differences | `experimental_visualisation.py` |
| Fig. 9, RMS logarithmic errors relative to measured lives | `experimental_visualisation.py` |
| Fig. A.15, FD versus cycle-mean RFC lives | `experimental_visualisation.py` |
| Fig. A.16, FD versus global-mean RFC lives | `experimental_visualisation.py` with `RFC_REFERENCE = 'global'` |
| Stress ratio of every rainflow cycle (Section 4.4) | `analysis/experimental_cycle_R.py` |

`experimental_postprocessing.py` uses the mean of each counted cycle by default (`RFC_MEAN_STRESS_MODE = 'cycle'`); set `'global'` for the global-mean reference. The spectral methods use the mean of the measured history; Goodman is applied by PSD scaling.

`analysis/experimental_cycle_R.py` writes the count-weighted stress-ratio percentiles of each test and the counted cycles grouped in 2 MPa × 2 MPa bins of amplitude and mean, with the stress ratio of each group. Set `WRITE_CYCLES = True` to also write every counted cycle.

Figs. 1, 3 and 4 (specimen and loading histories) are not generated by these scripts.

## Numerical assessment

`numerical_evaluation.py` considers six IEC 60068-2-64 broadband spectra and a Gaussian narrow-band control (95–105 Hz):

| Case | Application | Material |
|-|-|-|
| T2 | Transportation, Category 2 | S355 |
| S1 | Stationary installation, Category 1 | C45 |
| WV1 | Wheeled vehicles, Category 1 | 42CrMo4 |
| WV5a | Wheeled vehicles, Category 5a | 42CrMo4 |
| AH1d | Aircraft, Category 1d | AA 2024-T3 |
| AH3a | Aircraft, Category 3a | AA 7075-T6 |
| NB-control | Gaussian narrow-band control | S355 |

The stress gain and the reference amplitude are calibrated on 1000 s histories (seeds 1–6). The manuscript results use independent 3600 s histories with fixed seeds: ten for T2, S1, AH1d and AH3a, twenty for WV1 and WV5a, and thirty for the narrow-band control. Each history is analysed at the six reference ratios `R_ref = −1, −0.5, 0, 0.1, 0.5, 0.7`. Welch PSD estimates of each record are the main FD input; target-PSD predictions are also written.

To regenerate the manuscript results (about 10 s per history):

```bash
python numerical_evaluation.py --duration 3600 --output-dir numerical_results_3600s
python numerical_evaluation.py --duration 3600 --cases WV1 WV5a --seeds 43 47 53 59 61 67 71 73 79 83 --output-dir numerical_results_3600s_extra
python numerical_evaluation.py --duration 3600 --cases NB-control --seeds 43 47 53 59 61 67 71 73 79 83 89 97 101 103 107 109 113 127 131 137 --output-dir numerical_results_3600s_extra_NB
```

Other options: `--self-check` runs analytical checks; `--sensitivity` runs the record-length and stress-scale sensitivity studies; `--help` lists all options.

The figures and tables of the manuscript are regenerated from the saved results:

```bash
python analysis/manuscript_numerical_figures.py
python analysis/stress_scale_summary.py
```

| Output | Script |
|-|-|
| Fig. 10, IEC acceleration spectra | `analysis/manuscript_numerical_figures.py` |
| Fig. 11, FD–RFC parity for T2 | `analysis/manuscript_numerical_figures.py` |
| Fig. 12, baseline-adjusted deviations (global-mean RFC) | `analysis/manuscript_numerical_figures.py` |
| Fig. 13, RMS logarithmic differences with both RFC references | `analysis/manuscript_numerical_figures.py` |
| Fig. 14, cycle-mean to global-mean RFC damage ratio Q | `analysis/manuscript_numerical_figures.py` |
| Figs. B.17–B.21, parity for S1, WV1, WV5a, AH1d and AH3a; Fig. B.22, narrow-band control | `analysis/manuscript_numerical_figures.py` |
| Table 7, loading descriptors | `results/numerical/derived/numerical_loading_descriptors.csv` |
| Table 9, mean deviations relative to cycle-mean RFC | `results/numerical/derived/numerical_FD_deviations_by_condition.csv` |
| Stress-scale sensitivity (Section 5.1) | `analysis/stress_scale_summary.py` |

## Saved results

| File | Content |
|-|-|
| `results/numerical/FD_main_3600s.csv` | FD damage rates for every history, reference ratio, correction, spectral method and PSD source, with both RFC references, `z_cycle`, `z_global` and `Q`. |
| `results/numerical/TD_main_3600s.csv` | RFC damage rates with both references, `Q` and the stress-limit diagnostics of every history. |
| `results/numerical/characteristics_3600s.csv` | Spectral parameters and residual cycle-mean spread of every history. |
| `results/numerical/derived/` | Tables written by `analysis/manuscript_numerical_figures.py`: deviations by condition (mean and SD of `z_cycle`, `z_global` and `Q`), RMS values and loading descriptors. |
| `results/sensitivity/stress_scale_alpha.csv` | NB, TB and DK damage rates at 0.25, 0.50 and 0.75 of the calibrated stress scale, with both RFC references. |
| `results/experimental/experimental_R_summary.csv` | Count-weighted stress-ratio percentiles of the thirteen tests. |
| `results/experimental/rainflow_grouped/` | Counted cycles of each test grouped by amplitude and mean, with their stress ratio. |
| `results/experimental/amplitude_histograms.csv` | Measured rainflow force-amplitude densities and the Rayleigh reference of each test. |
| `results/experimental/clipping_summary.csv` | Estimated clipped-cycle percentages of each test. |

The numerical results include conditions whose stress maxima exceed the yield or ultimate strength. They are retained as numerical tests and require stress-limit checks before physical application.

## License

The code is released under the MIT License (`LICENSE`). The experimental data and result tables are released under CC BY 4.0 (`LICENSE-DATA`).
