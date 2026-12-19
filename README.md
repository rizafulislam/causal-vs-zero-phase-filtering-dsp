# Causal vs. Zero-Phase Butterworth Filtering

How much does a low-pass filter delay a signal? At 20 Hz, the Butterworth filters I tested introduced 5.99 to 20.98 ms of phase delay across orders 2, 4 and 8. Filtering the record forward and backward removed that delay.

The second pass also squared the magnitude response (`|H(f)|^2`), doubling stopband attenuation in dB and lowering the `-3 dB` cutoff unless compensated. The reverse pass needs future samples, so this method works offline.

*Md. Rizaful Islam · EEE 4242, Digital Signal Processing Sessional · Department of EEE, JUST*

For this individual coursework project, I implemented the filters, steady-state initialization (`zi`), frequency response and boundary extension in NumPy in `dsp_filters.py`. I used `scipy.signal.butter` to generate second-order section (SOS) coefficients and checked my implementation against `sosfilt`, `sosfilt_zi`, `sosfiltfilt` and `sosfreqz`. The [original course report](docs/EEE_4242_Project_15_Report.pdf) describes the project.

## Synthetic Signal and Filter Settings

All experiments use a synthetic signal consisting of a DC offset, three in-band tones (5, 12, and 20 Hz), and a narrow Gaussian pulse with 15 ms standard deviation centered at `t = 1.0 s`, sampled at `fs = 1000 Hz` for `T = 2.0 s` (`N = 2000` samples):

```text
s(t) = 0.5 + sin(2π·5t) + 0.5 sin(2π·12t + π/4)
       + 0.3 sin(2π·20t) + 0.8 exp(−(t−1)² / (2·0.015²))
```

For noise trials, additive Gaussian noise is tested across 20 seeded runs at SNR = 20, 10, and 0 dB (fixed seed `211116 + k` for reproducibility). Filters are Butterworth low-pass SOS cascades of orders `N = 2, 4, 8` with nominal cutoff `fc = 40 Hz`.

Because forward–backward filtering applies `H(f)` twice, matching the single-pass `-3 dB` cutoff requires pre-warping the one-pass cutoff `fc'` so that `|H(fc)|^4 = 1/2`: `N = 2 → 49.72 Hz`, `N = 4 → 44.60 Hz`, `N = 8 → 42.24 Hz`. Constant-delay alignment of a causal filter also requires look-ahead and still leaves frequency-dependent group-delay distortion.

## Results on Synthetic Data

### Cutoff Shift, Attenuation, and Phase Delay

| Order | Causal `f_-3dB` (Hz) | FB `f_-3dB` (Hz) | FB-matched `f_-3dB` (Hz) | Atten. @ 80 Hz Causal / FB (dB) | Phase delay @ 20 Hz (ms) |
|---:|---:|---:|---:|---:|---:|
| 2 | 40.00 | 32.15 | 40.00 | 12.6 / 25.2 | 5.99 |
| 4 | 40.00 | 35.86 | 40.00 | 24.7 / 49.4 | 10.78 |
| 8 | 40.00 | 37.88 | 40.00 | 49.3 / 98.6 | 20.98 |

![Magnitude response comparing single-pass causal, forward-backward, and matched-cutoff Butterworth filters](figures/fig04_magnitude_response.png)
*Figure 1. Single-pass causal `|H(f)|` versus two-pass `|H(f)|^2` magnitude response. Squaring the response doubles stopband attenuation (dB) while shifting the `-3 dB` point inward unless `fc'` is pre-warped.*

### Endpoint Transients (Clean Signal)

Edge error is measured as RMSE against an edge-free reference:

| Order | Causal (zero state) start | FB plain (no pad) end | FB odd-pad + `zi` start / end |
|---:|---:|---:|---:|
| 2 | 0.0898 | 0.1312 | 0.0037 / 0.0064 |
| 4 | 0.1008 | 0.1372 | 0.0034 / 0.0147 |
| 8 | 0.1764 | 0.1881 | 0.0013 / 0.0216 |

![Boundary transients with and without odd reflection padding and steady-state initialization](figures/fig08_boundary_effects.png)
*Figure 2. Endpoint transients on the clean synthetic signal: unpadded zero-state passes produce large edge errors (up to 0.1881 RMSE at order 8), which odd reflection extension and steady-state initialization (`sos_step_zi`) reduce substantially.*

With default `padlen = 3 * (2 * n_sections + 1)`, order 8 still leaves an end RMSE of 0.0216; increasing `padlen` to 100 samples lowers it to 0.0013 (see `results/results.txt`).

### Agreement with SciPy Reference Functions

Maximum absolute error comparing the NumPy routines in `dsp_filters.py` against SciPy across orders 2, 4, and 8:

| Order | Causal vs. `sosfilt` | `zi` vs. `sosfilt_zi` | FB vs. `sosfiltfilt` | `H(f)` vs. `sosfreqz` |
|---:|---:|---:|---:|---:|
| 2 | `0.00e+00` | `1.11e-16` | `1.33e-15` | `4.04e-15` |
| 4 | `0.00e+00` | `5.55e-16` | `5.55e-15` | `6.00e-15` |
| 8 | `0.00e+00` | `2.22e-16` | `1.24e-14` | `1.17e-14` |

Tests in `tests/test_dsp_filters.py` enforce `<= 1e-14` for `zi`, `<= 1e-13` for causal filtering, and `<= 1e-12` for forward–backward filtering and frequency response.

## Limitations

- All tests use synthetic stationary-plus-Gaussian-pulse signals; non-stationary real power-system transients with saturation or missing samples were not evaluated.
- Forward–backward filtering cannot run in real-time feedback loops because it depends on future samples.
- Default padding leaves modest residual error at order 8 (0.0216 end RMSE) unless `padlen` is increased.

## Reproduce

Tested with Python 3.13.7, NumPy 2.5.1, SciPy 1.16.2, and Matplotlib 3.10.6 on Windows AMD64.

```bash
pip install -r requirements.txt
python main.py
python -m pytest -q
```

Windows PowerShell uses the same commands from the repository root. Running `main.py` regenerates all 11 figures in `figures/` and the output tables in `results/` (`boundary_effects.csv`, `frequency_response_check.csv`, `noise_experiment.csv`, `all_results.json`, `results.txt`). Across platforms and BLAS builds, compare regenerated tables using numerical tolerances (`1e-12`–`1e-14` for reference checks) rather than strict byte equality.

## References

- A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed., Pearson, 2009.
- SciPy `scipy.signal.sosfiltfilt` documentation (odd-extension boundary initialization, Gustafsson's method).
