# Mean-stress corrections in spectral fatigue assessment

Python implementations accompanying *A spectral fatigue assessment framework integrating nonlinear SWT and Walker mean-stress corrections*. The repository supports S–N calibration, experimental fatigue-life assessment and numerical frequency-domain (FD) versus time-domain (TD) benchmarking.

The spectral methods are narrow-band (NB), Tovo–Benasciutti (TB) and Dirlik (DK). Rainflow counting (RFC) provides the TD comparison. SWT and Walker are incorporated directly into spectral damage calculations, while Goodman is evaluated using the established PSD-transformation approach.

## Authors

Eguzkiñe Martinez-Puente, Diego Díaz-Salamanca, Iñigo Llavori, Miguel Muñiz-Calvente and Markel Penalba.

## Citation

If you use this code or the experimental data, please cite the accompanying article:

> E. Martinez-Puente, D. Díaz-Salamanca, I. Llavori, M. Muñiz-Calvente, M. Penalba. *A spectral fatigue assessment framework integrating nonlinear SWT and Walker mean-stress corrections*. Submitted, 2026.

The DOI will be added here upon publication.

## Repository structure

|File or directory|Purpose|
|-|-|
|`spectral\_fatigue.py`|Shared spectral moments and NB, TB and DK damage implementations, including nonlinear mean-stress corrections.|
|`S-N fitting/Fatigue\_SN\_Fitting.py`|Dowling-type inverse regression of SWT, Walker and Goodman S–N parameters; displays the three-panel S–N calibration figure (Fig. 2).|
|`S-N fitting/Test\_data.txt`|Constant-amplitude fatigue data used for fitting, including failure and run-out information.|
|`experimental\_postprocessing.py`|Processes recorded variable-amplitude test histories, identifies the fatigue interval and prints RFC, NB, TB and DK fatigue-life predictions for SWT, Walker and Goodman.|
|`experimental\_visualisation.py`|Displays experimental figures using precomputed measured and predicted fatigue lives embedded in the script.|
|`numerical\_evaluation.py`|Synthesises stationary Gaussian stress histories from six IEC 60068-2-64 spectra and compares FD damage estimates with RFC under different mean-stress conditions.|
|`experimental\_data/`|Recorded variable-amplitude fatigue test histories used by the postprocessor.|

## Requirements

Python with the following packages:

```bash
pip install numpy scipy pandas matplotlib rainflow h5py
```

## Running the scripts

Keep `spectral\_fatigue.py` beside `experimental\_postprocessing.py` and `numerical\_evaluation.py`. Place `Fatigue\_SN\_Fitting.py` and `Test\_data.txt` in the `S-N fitting/` directory.

Run each script independently from the repository root:

```bash
python "S-N fitting/Fatigue\_SN\_Fitting.py"
python experimental\_postprocessing.py
python experimental\_visualisation.py
python numerical\_evaluation.py
```

Configuration options are defined near the top of each script. Figures are displayed interactively through Matplotlib; **the scripts do not save figures or analysis tables**.

## S–N material calibration

`Fatigue\_SN\_Fitting.py` calibrates the Basquin parameters independently for SWT, Walker and Goodman using the inverse-regression methodology, with logarithmic fatigue life as the dependent variable. The Walker fit additionally estimates the mean-stress sensitivity parameter, gamma.

The `USE\_2NF` setting selects a reversals (`2Nf`) or cycles (`Nf`) convention. Run-outs are excluded from parameter fitting and retained for display. The script prints the fitted strength coefficients, exponents, gamma and regression coefficients of determination, and displays the SWT, Walker and Goodman S–N fits together (manuscript Fig. 2). No parameter file is written automatically.

## Experimental assessment

### Fatigue-life postprocessing

`experimental\_postprocessing.py` analyses recorded force histories from the variable-amplitude test campaign. It detects the fatigue-loading interval, converts axial force to nominal stress, performs RFC and evaluates the NB, TB and DK predictions with the correction-specific calibrated S–N relationships.

By default, the RFC calculation uses the mean stress of each extracted cycle (`RFC\_MEAN\_STRESS\_MODE = 'cycle'`). The spectral methods use the mean stress of the measured history. Goodman is applied using PSD scaling in the FD calculations.

Only the following fatigue-result columns are printed:

`Test`, `Correction`, `Method`, `N\_f\_pred`, `N\_f\_exp\_detected`, `Error\_percent`.

### Experimental figures

`experimental\_visualisation.py` uses precomputed experimental and predicted fatigue lives; it does **not** rerun the postprocessing of raw test histories. It displays:

|Manuscript reference|Content|
|-|-|
|Fig. 5|Experimental–predicted fatigue-life parity for SWT and Goodman|
|Fig. 6|RMS logarithmic FD–RFC fatigue-life differences|
|Fig. 7|RMS logarithmic errors relative to measured fatigue lives|
|Appendix A, Fig. A.12|FD–RFC fatigue-life parity for SWT and Goodman|

The script also prints the RMS logarithmic metrics. The loading-history figures (Figs. 3 and 4) are not generated by this script. Walker calibration data are retained in its source but Walker is excluded from the experimental figures.

## Numerical assessment

`numerical\_evaluation.py` considers six IEC 60068-2-64 broadband spectra and their associated engineering materials:

|Case|Application|Material|
|-|-|-|
|T2|Transportation, Category 2|S355|
|S1|Stationary installation, Category 1|C45|
|WV1|Wheeled vehicles, Category 1|42CrMo4|
|WV5a|Wheeled vehicles, Category 5a|42CrMo4|
|AH1d|Aircraft, Category 1d|AA 2024-T3|
|AH3a|Aircraft, Category 3a|AA 7075-T6|

The excitation acceleration spectra are converted to stress PSDs by a calibrated constant gain. The default duration is 1000 s per synthetic history. Fixed random seeds support reproducibility. The six prescribed nominal stress ratios are `-1`, `-0.5`, `0`, `0.1`, `0.5` and `0.7`; each condition is generated by adding a constant mean stress to a zero-mean Gaussian history.

The script prints the numerical tables and displays the figures used in the manuscript:

|Manuscript reference|Output|
|-|-|
|Table 3|Selected loading scenarios and assigned materials|
|Table 4|Spectral characteristics and calibrated stress-scaling parameters|
|Table 5|Fatigue material parameters|
|Table 6|Normalised FD–RFC damage deviations|
|Fig. 8|Six IEC acceleration spectra|
|Fig. 9|FD–TD parity plots for T2|
|Fig. 10|Mean baseline-adjusted damage deviations with minimum–maximum ranges|
|Fig. 11|RMS logarithmic FD–TD damage differences|
|Appendix B|FD–TD parity plots for S1, WV1, WV5a, AH1d and AH3a|

## Calculation conventions and limitations

The Basquin fatigue relationship is calibrated using equivalent fully reversed stress amplitudes. The assessment routines convert the coefficients into the **stress-range** convention required by the shared spectral functions; the life convention must remain consistent with the fitted coefficients.

For the numerical assessment, nominal stress ratios are defined from a representative rainflow amplitude. The FD and RFC implementations use the same imposed constant mean stress for each condition. The TB implementation applies its conventional broadband multiplier to the corrected NB damage estimate, which remains an approximation for nonlinear SWT and Walker corrections.

The framework is intended for stationary loading conditions with an approximately constant mean stress. Variable cycle-mean and non-Gaussian loading conditions are outside the present numerical assessment.

## License

The code is released under the MIT License (`LICENSE`). The experimental data and result tables are released under CC BY 4.0 (`LICENSE-DATA`).
