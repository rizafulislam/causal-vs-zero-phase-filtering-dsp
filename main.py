"""
EEE 4242 Digital Signal Processing Sessional - Individual Mini-Project 15
Causal Filtering versus Forward-Backward Filtering
Md. Rizaful Islam

MAIN SCRIPT. Run:  python main.py
Outputs: figures/*.png, results/results.txt, results/*.csv

Self-written processing (dsp_filters.py): biquad DF-II-T filter, cascade filter,
steady-state initial conditions, odd extension, forward-backward filter,
frequency response, phase/group delay, tone LS fit, lag search, RMSE/SNR.
Built-in functions used: scipy.signal.butter (coefficients only); SciPy
sosfilt / sosfiltfilt / sosfilt_zi / sosfreqz ONLY as reference implementations
for validation; NumPy for arrays, random numbers, FFT (plots only); Matplotlib.
"""
import os
import sys
import time
import platform
import numpy as np
import scipy
import matplotlib
matplotlib.use('Agg')                       # save figures without opening windows
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy import signal

import dsp_filters as dsp

# ============================================================================
# 0. Parameters (all settings in one place)
# ============================================================================
FS = 1000.0               # sampling frequency (Hz)
T = 2.0                   # record duration (s)
FC = 40.0                 # low-pass cut-off (Hz), -3 dB point of the causal filter
ORDERS = [2, 4, 8]        # Butterworth orders tested (condition 1)
SNRS_DB = [20, 10, 0]     # input SNR levels tested (condition 2)
N_TRIALS = 20             # independent noise trials per condition
EDGE_S = 0.100            # length of each "edge" region (s)
BASE_SEED = 211116        # fixed RNG seed for reproducibility (trial k uses BASE_SEED + k)
T_EXT = 1.0               # extra signal on each side for the edge-free reference (s)
PROBE_F = [2, 5, 10, 15, 20, 30, 40, 50, 60, 80]   # probe tones for measured response (Hz)
PADLENS = [0, 'default', 50, 100, 200, 400]        # extension lengths tested (condition 3)
DEMO_ORDER, DEMO_SNR = 4, 10

N = int(FS * T)
EDGE = int(EDGE_S * FS)
t = np.arange(N) / FS
HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, 'figures')
RES = os.path.join(HERE, 'results')
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

plt.rcParams.update({'font.size': 13, 'axes.titlesize': 14, 'axes.labelsize': 13,
                     'legend.fontsize': 11, 'figure.facecolor': 'white',
                     'axes.grid': True, 'grid.alpha': 0.35, 'lines.linewidth': 1.6})
C_REF, C_CAU, C_FB, C_FBM, C_PL = 'k', 'tab:red', 'tab:blue', 'tab:green', 'tab:orange'

log_lines = []
def log(s=''):
    print(s)
    log_lines.append(s)

def savefig(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=200, bbox_inches='tight')
    plt.close(fig)

log('EEE 4242 Mini-Project 15: Causal vs Forward-Backward Filtering')
log(f'Python {platform.python_version()} | NumPy {np.__version__} | SciPy {scipy.__version__} | '
    f'Matplotlib {matplotlib.__version__} | {platform.system()} {platform.machine()}')
log(f'fs = {FS:.0f} Hz, T = {T} s (N = {N}), fc = {FC} Hz, orders = {ORDERS}, '
    f'SNR = {SNRS_DB} dB, trials = {N_TRIALS}, edge = {EDGE} samples, seed = {BASE_SEED}+k')

# ============================================================================
# 1. Test signal (reproducible synthetic)
# ============================================================================
def clean_signal(tt):
    """DC + three in-band tones + a narrow Gaussian pulse at t = 1 s."""
    return (0.5 + 1.0 * np.sin(2 * np.pi * 5 * tt)
            + 0.5 * np.sin(2 * np.pi * 12 * tt + np.pi / 4)
            + 0.3 * np.sin(2 * np.pi * 20 * tt)
            + 0.8 * np.exp(-(tt - 1.0) ** 2 / (2 * 0.015 ** 2)))

s = clean_signal(t)
P_s = np.mean(s ** 2)
n_ext = int(T_EXT * FS)
t_ext = np.arange(-n_ext, N + n_ext) / FS          # longer record, same signal
s_ext = clean_signal(t_ext)
crop = slice(n_ext, n_ext + N)                       # extended -> [0, T)

def noise(snr_db, seed, length):
    sigma = np.sqrt(P_s / 10 ** (snr_db / 10))
    return sigma * np.random.default_rng(seed).standard_normal(length)

log(f'Clean signal power = {P_s:.4f};  noise sigma at 20/10/0 dB = ' +
    ', '.join(f'{np.sqrt(P_s / 10 ** (q / 10)):.4f}' for q in SNRS_DB))

# ============================================================================
# 2. Filter design
# ============================================================================
SOS = {N_: dsp.design_butter_lowpass(N_, FC, FS) for N_ in ORDERS}
FCM = {N_: dsp.fb_matched_cutoff(N_, FC, FS) for N_ in ORDERS}
SOSM = {N_: dsp.design_butter_lowpass(N_, FCM[N_], FS) for N_ in ORDERS}
log('\nForward-backward matched cut-off fc\' (two-pass response -3 dB at 40 Hz): ' +
    ', '.join(f'N={k}: {v:.2f} Hz' for k, v in FCM.items()))

# ============================================================================
# 3. Validation of the self-written code against SciPy (trusted reference)
# ============================================================================
log('\n=== 3. Self-written implementation vs SciPy reference (max |difference|) ===')
x_val = s + noise(10, BASE_SEED, N)
fgrid = np.linspace(0, FS / 2, 2001)
val_rows = []
for N_ in ORDERS:
    sos = SOS[N_]
    e1 = np.max(np.abs(dsp.sos_filter(sos, x_val)[0] - signal.sosfilt(sos, x_val)))
    zi_s = signal.sosfilt_zi(sos)
    e2 = np.max(np.abs(dsp.sos_step_zi(sos) - zi_s))
    e3 = np.max(np.abs(dsp.forward_backward(sos, x_val) - signal.sosfiltfilt(sos, x_val)))
    # plain forward-backward (no padding, zero state) reference built from sosfilt:
    ref_plain = signal.sosfilt(sos, signal.sosfilt(sos, x_val)[::-1])[::-1]
    e4 = np.max(np.abs(dsp.forward_backward(sos, x_val, padlen=0, use_zi=False) - ref_plain))
    _, Hs = signal.sosfreqz(sos, worN=fgrid, fs=FS)
    e5 = np.max(np.abs(dsp.sos_freq_response(sos, fgrid, FS) - Hs))
    val_rows.append((N_, e1, e2, e3, e4, e5))
    log(f'N={N_}: causal vs sosfilt {e1:.2e} | zi vs sosfilt_zi {e2:.2e} | '
        f'FB vs sosfiltfilt {e3:.2e} | plain FB vs 2x sosfilt {e4:.2e} | H vs sosfreqz {e5:.2e}')

# ============================================================================
# 4. Frequency domain: theory and measurement with probe tones
# ============================================================================
log('\n=== 4. Magnitude and phase delay: theory vs measurement (probe tones) ===')
f = np.linspace(0.05, FS / 2 - 0.1, 5000)     # stop just below Nyquist (H = 0 there)
Tp = 10.0
tp = np.arange(int(Tp * FS)) / FS
fit_idx = (tp >= 2) & (tp < 8)                         # steady-state interior, 6 s
meas = {}
theory_rows = []
for N_ in ORDERS:
    sos = SOS[N_]
    for fp in PROBE_F:
        xp = np.cos(2 * np.pi * fp * tp)
        g_c, ph_c = dsp.tone_gain_phase(xp, dsp.sos_filter(sos, xp)[0], fp, FS, fit_idx)
        g_f, ph_f = dsp.tone_gain_phase(xp, dsp.forward_backward(sos, xp), fp, FS, fit_idx)
        g_m, _ = dsp.tone_gain_phase(xp, dsp.forward_backward(SOSM[N_], xp), fp, FS, fit_idx)
        H = dsp.sos_freq_response(sos, [fp], FS)[0]
        Hm = dsp.sos_freq_response(SOSM[N_], [fp], FS)[0]
        tau_th = dsp.phase_delay(dsp.sos_freq_response(sos, np.linspace(0.01, fp, 400), FS),
                                 np.linspace(0.01, fp, 400), FS)[-1]        # unwrapped from ~DC
        # measured causal phase: unwrap using theory as the guide (phase can exceed pi)
        ph_c_unw = ph_c + 2 * np.pi * np.round((-tau_th * 2 * np.pi * fp / FS - ph_c) / (2 * np.pi))
        tau_meas = -ph_c_unw / (2 * np.pi * fp / FS)
        meas[(N_, fp)] = (g_c, g_f, g_m, tau_meas, ph_f)
        theory_rows.append((N_, fp, abs(H), g_c, abs(H) ** 2, g_f, abs(Hm) ** 2, g_m,
                            tau_th, tau_meas, np.degrees(ph_f)))
log(' N   f(Hz) |H|th  |H|meas | |H|^2th |H|^2meas | FBm th  FBm meas | tau_p th  tau_p meas (samples) | FB phase (deg)')
for r in theory_rows:
    log(f'{r[0]:2d} {r[1]:6.0f}  {r[2]:.4f} {r[3]:.4f}  | {r[4]:.4f}  {r[5]:.4f}   | '
        f'{r[6]:.4f}  {r[7]:.4f}  | {r[8]:8.3f}  {r[9]:8.3f}  | {r[10]:+.2e}')
max_gain_err = max(max(abs(r[2] - r[3]), abs(r[4] - r[5]), abs(r[6] - r[7])) for r in theory_rows)
max_tau_err = max(abs(r[8] - r[9]) for r in theory_rows)
max_fb_phase = max(abs(r[10]) for r in theory_rows)
log(f'Max |gain error| = {max_gain_err:.2e}, max |phase-delay error| = {max_tau_err:.2e} samples, '
    f'max |FB phase| = {max_fb_phase:.2e} deg')

# Summary numbers used in the report
summary_rows = []
for N_ in ORDERS:
    H = dsp.sos_freq_response(SOS[N_], f, FS)
    Hm = dsp.sos_freq_response(SOSM[N_], f, FS)
    tg = dsp.group_delay(H, f, FS)
    tp_ = dsp.phase_delay(H, f, FS)
    pb = f <= 20
    HALF_DB = 10 * np.log10(0.5)                      # half-power level, -3.01 dB
    def f_at(level_db, mag):
        db = 20 * np.log10(np.abs(mag))
        i = int(np.argmax(db <= level_db))            # first grid point below the level
        return f[i - 1] + (level_db - db[i - 1]) * (f[i] - f[i - 1]) / (db[i] - db[i - 1])
    i5 = np.argmin(np.abs(f - 5)); i20 = np.argmin(np.abs(f - 20))
    summary_rows.append(dict(order=N_, f3_causal=f_at(HALF_DB, H), f3_fb=f_at(HALF_DB, np.abs(H) ** 2),
                             f3_fbm=f_at(HALF_DB, np.abs(Hm) ** 2),
                             att80_c=-20 * np.log10(abs(H[np.argmin(np.abs(f - 80))])),
                             att80_f=-40 * np.log10(abs(H[np.argmin(np.abs(f - 80))])),
                             tp5=tp_[i5], tp20=tp_[i20], tg_max=tg[f <= FS / 2].max(),
                             f_tg_max=f[np.argmax(tg)], tg_spread=tg[pb].max() - tg[pb].min()))
log('\n N | f-3dB causal | f-3dB FB | f-3dB FB-matched | atten @80 Hz causal / FB (dB) | '
    'tau_p(5 Hz) tau_p(20 Hz) (ms) | max tau_g (ms) @ f | tau_g spread 0-20 Hz (ms)')
for r in summary_rows:
    log(f'{r["order"]:2d} | {r["f3_causal"]:8.2f} | {r["f3_fb"]:8.2f} | {r["f3_fbm"]:8.2f} | '
        f'{r["att80_c"]:6.1f} / {r["att80_f"]:6.1f} | {r["tp5"]:6.2f} {r["tp20"]:6.2f} | '
        f'{r["tg_max"]:6.2f} @ {r["f_tg_max"]:5.1f} Hz | {r["tg_spread"]:5.2f}')

# ============================================================================
# 5. Boundary effects (clean signal, deterministic)
# ============================================================================
log('\n=== 5. Boundary effects: edge RMSE w.r.t. the edge-free reference (clean input) ===')
def methods_output(sos, x):
    return {
        'Causal, zero state':          dsp.sos_filter(sos, x)[0],
        'Causal, steady-state start':  dsp.sos_filter(sos, x, dsp.sos_step_zi(sos) * x[0])[0],
        'FB plain (no pad, zero state)': dsp.forward_backward(sos, x, padlen=0, use_zi=False),
        'FB odd pad + init. state':    dsp.forward_backward(sos, x),
    }
REF_KIND = {'Causal, zero state': 'c', 'Causal, steady-state start': 'c',
            'FB plain (no pad, zero state)': 'f', 'FB odd pad + init. state': 'f'}
edge_rows = []
boundary_outputs = {}
for N_ in ORDERS:
    sos = SOS[N_]
    ref_c = dsp.sos_filter(sos, s_ext)[0][crop]          # infinitely long past -> no start transient
    ref_f = dsp.forward_backward(sos, s_ext)[crop]       # signal exists beyond both ends
    outs = methods_output(sos, s)
    boundary_outputs[N_] = (ref_c, ref_f, outs)
    for name, y in outs.items():
        ref = ref_c if REF_KIND[name] == 'c' else ref_f
        e_start = dsp.rmse(y[:EDGE], ref[:EDGE])
        e_end = dsp.rmse(y[-EDGE:], ref[-EDGE:])
        e_mid = dsp.rmse(y[EDGE:-EDGE], ref[EDGE:-EDGE])
        err = np.abs(y - ref)
        above = np.where(err > 0.01)[0]                  # settling: last sample with error > 0.01 near start
        settle = above[above < N // 2].max() + 1 if np.any(above < N // 2) else 0
        edge_rows.append((N_, name, e_start, e_end, e_mid, settle / FS * 1000))
log(' N | method                         | start RMSE | end RMSE | interior RMSE | start settling (ms, |e|>0.01)')
for r in edge_rows:
    log(f'{r[0]:2d} | {r[1]:30s} | {r[2]:.4f}     | {r[3]:.4f}   | {r[4]:.2e}      | {r[5]:6.1f}')

# padding-length sensitivity (forward-backward, odd extension + init state)
log('\nPad-length sensitivity (FB odd ext. + initial state), start/end RMSE:')
pad_rows = []
for N_ in ORDERS:
    ref_f = boundary_outputs[N_][1]
    for pl in PADLENS:
        p = dsp.default_padlen(SOS[N_]) if pl == 'default' else pl
        y = dsp.forward_backward(SOS[N_], s, padlen=p, use_zi=True)
        pad_rows.append((N_, p, pl == 'default', dsp.rmse(y[:EDGE], ref_f[:EDGE]),
                         dsp.rmse(y[-EDGE:], ref_f[-EDGE:])))
        log(f'  N={N_} padlen={p:4d}{" (default)" if pl == "default" else "          "}: '
            f'start {pad_rows[-1][3]:.4f}, end {pad_rows[-1][4]:.4f}')

# ============================================================================
# 6. Monte-Carlo noise experiment (20 trials per condition)
# ============================================================================
log('\n=== 6. Noisy-signal experiment: interior RMSE w.r.t. clean s[n] '
    f'(edges of {EDGE} samples excluded), mean +/- std over {N_TRIALS} trials ===')
MAXLAG = 60
mc = {}
for q in SNRS_DB:
    for N_ in ORDERS:
        sos, sosm = SOS[N_], SOSM[N_]
        R = {k: [] for k in ['in', 'c_raw', 'c_al', 'fb', 'fbm', 'lag', 'snr_c_al', 'snr_fb', 'snr_fbm', 'snr_in']}
        for k in range(N_TRIALS):
            x = s + noise(q, BASE_SEED + k, N)
            yc = dsp.sos_filter(sos, x)[0]
            yf = dsp.forward_backward(sos, x)
            ym = dsp.forward_backward(sosm, x)
            L = dsp.estimate_lag(s, yc, MAXLAG)
            mid = slice(EDGE, N - EDGE)
            mid_al = slice(EDGE + L, N - EDGE + L)
            R['in'].append(dsp.rmse(x[mid], s[mid]))
            R['c_raw'].append(dsp.rmse(yc[mid], s[mid]))
            R['c_al'].append(dsp.rmse(yc[mid_al], s[mid]))
            R['fb'].append(dsp.rmse(yf[mid], s[mid]))
            R['fbm'].append(dsp.rmse(ym[mid], s[mid]))
            R['lag'].append(L)
            R['snr_in'].append(dsp.snr_db(s[mid], x[mid]))
            R['snr_c_al'].append(dsp.snr_db(s[mid], yc[mid_al]))
            R['snr_fb'].append(dsp.snr_db(s[mid], yf[mid]))
            R['snr_fbm'].append(dsp.snr_db(s[mid], ym[mid]))
        mc[(q, N_)] = {k: (np.mean(v), np.std(v, ddof=1)) for k, v in R.items()}
log('SNRin N | input RMSE    | causal raw    | causal aligned | FB            | FB matched    | lag (samples) | SNRout aligned/FB/FBm (dB)')
for (q, N_), m in mc.items():
    fmt = lambda key: f'{m[key][0]:.4f}+/-{m[key][1]:.4f}'
    log(f'{q:4d} {N_:2d} | {fmt("in")} | {fmt("c_raw")} | {fmt("c_al")}  | {fmt("fb")} | {fmt("fbm")} | '
        f'{m["lag"][0]:5.1f}+/-{m["lag"][1]:.1f}  | {m["snr_c_al"][0]:.2f}/{m["snr_fb"][0]:.2f}/{m["snr_fbm"][0]:.2f}')

# Noise-free reference: how much error is due to the filter alone (no noise)
log('\nNoise-free check (filter distortion only), interior RMSE vs s:')
nf_rows = []
for N_ in ORDERS:
    yc = dsp.sos_filter(SOS[N_], s)[0]
    L = dsp.estimate_lag(s, yc, MAXLAG)
    r = (N_, L, dsp.rmse(yc[EDGE:N - EDGE], s[EDGE:N - EDGE]),
         dsp.rmse(yc[EDGE + L:N - EDGE + L], s[EDGE:N - EDGE]),
         dsp.rmse(dsp.forward_backward(SOS[N_], s)[EDGE:N - EDGE], s[EDGE:N - EDGE]),
         dsp.rmse(dsp.forward_backward(SOSM[N_], s)[EDGE:N - EDGE], s[EDGE:N - EDGE]))
    nf_rows.append(r)
    log(f'  N={N_}: lag={L}, causal raw {r[2]:.4f}, causal aligned {r[3]:.4f}, FB {r[4]:.4f}, FB matched {r[5]:.4f}')

# Pulse peak position (time-domain phase-delay evidence), demo order
log('\nGaussian-pulse peak location (true peak at 1000.0 ms), noise-free:')
peak_rows = []
for N_ in ORDERS:
    w = (t > 0.95) & (t < 1.10)
    pulse_only = 0.8 * np.exp(-(t - 1.0) ** 2 / (2 * 0.015 ** 2))
    pc = dsp.sos_filter(SOS[N_], pulse_only)[0]
    pf = dsp.forward_backward(SOS[N_], pulse_only)
    peak_rows.append((N_, t[w][np.argmax(pc[w])] * 1000, pc.max(), t[w][np.argmax(pf[w])] * 1000, pf.max()))
    log(f'  N={N_}: causal peak at {peak_rows[-1][1]:.1f} ms (height {pc.max():.4f}), '
        f'FB peak at {peak_rows[-1][3]:.1f} ms (height {pf.max():.4f}), true height 0.8000')

# ============================================================================
# 7. Computational cost
# ============================================================================
log('\n=== 7. Run time per call (N = 2000 samples), median of repeated runs ===')
def timeit(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return np.median(ts) * 1e3
time_rows = []
for N_ in ORDERS:
    sos = SOS[N_]
    r = (N_, timeit(lambda: dsp.sos_filter(sos, x_val), 15), timeit(lambda: dsp.forward_backward(sos, x_val), 15),
         timeit(lambda: signal.sosfilt(sos, x_val), 300), timeit(lambda: signal.sosfiltfilt(sos, x_val), 300))
    time_rows.append(r)
    log(f'  N={N_}: self-written causal {r[1]:.2f} ms, self-written FB {r[2]:.2f} ms (ratio {r[2]/r[1]:.2f}) | '
        f'SciPy sosfilt {r[3]:.3f} ms, sosfiltfilt {r[4]:.3f} ms (ratio {r[4]/r[3]:.2f})')

# ============================================================================
# 8. Figures
# ============================================================================
# ---- Fig 1: block diagram ----
def box(ax, x, y, w, h, text, fc='white'):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.02',
                                fc=fc, ec='k', lw=1.4))
    ax.text(x, y, text, ha='center', va='center', fontsize=12)
def arrow(ax, x0, y0, x1, y1, txt=None):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='->', lw=1.5))
    if txt: ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.12, txt, ha='center', fontsize=12)

fig, ax = plt.subplots(figsize=(13, 4.6)); ax.axis('off'); ax.set_xlim(0, 13); ax.set_ylim(0, 4.6)
ax.text(0.2, 4.25, '(a) Causal filtering', fontsize=13, weight='bold')
box(ax, 4.2, 3.4, 2.4, 0.8, 'H(z)\nButterworth LPF')
arrow(ax, 0.8, 3.4, 3.0, 3.4, 'x[n]'); arrow(ax, 5.4, 3.4, 8.0, 3.4, 'y_c[n]')
ax.text(8.2, 3.4, 'Y_c = H(e^jω)·X\nmagnitude |H|, phase ∠H  →  delay', va='center', fontsize=12)
ax.text(0.2, 1.9, '(b) Forward-backward (zero-phase) filtering', fontsize=13, weight='bold')
box(ax, 1.9, 0.9, 1.6, 0.8, 'odd\nextension', 'white')
box(ax, 4.0, 0.9, 1.3, 0.8, 'H(z)')
box(ax, 5.9, 0.9, 1.3, 0.8, 'time\nreverse', 'white')
box(ax, 7.8, 0.9, 1.3, 0.8, 'H(z)')
box(ax, 9.7, 0.9, 1.3, 0.8, 'time\nreverse', 'white')
box(ax, 11.6, 0.9, 1.3, 0.8, 'crop\nends', 'white')
arrow(ax, 0.3, 0.9, 1.1, 0.9, 'x[n]'); arrow(ax, 2.7, 0.9, 3.35, 0.9); arrow(ax, 4.65, 0.9, 5.25, 0.9)
arrow(ax, 6.55, 0.9, 7.15, 0.9); arrow(ax, 8.45, 0.9, 9.05, 0.9); arrow(ax, 10.35, 0.9, 10.95, 0.9)
arrow(ax, 12.25, 0.9, 12.95, 0.9)
ax.text(12.6, 1.45, 'y_fb[n]', ha='center', fontsize=12)
ax.text(6.85, 0.1, 'overall:  Y_fb = H(e^jω)·H*(e^jω)·X = |H(e^jω)|²·X   (zero phase)', ha='center', fontsize=12)
savefig(fig, 'fig01_block_diagram.png')

# ---- Fig 2: flowchart ----
fig, ax = plt.subplots(figsize=(8.5, 12)); ax.axis('off'); ax.set_xlim(0, 8.5); ax.set_ylim(0, 12)
steps = ['Start: set fs, T, fc, orders, SNRs, seed',
         'Generate clean s[n] (DC + 5, 12, 20 Hz tones + pulse)\nand edge-free extended copy',
         'Design Butterworth LPF (SOS) for N = 2, 4, 8;\nmatched cut-off fc\' for FB',
         'Validate self-written filters vs SciPy\n(sosfilt, sosfilt_zi, sosfiltfilt, sosfreqz)',
         'Probe tones: measured gain & phase delay\nvs theoretical |H|, |H|², τp(ω)',
         'Boundary test: filter finite s[n]; compare with\nedge-free reference → start/end RMSE',
         'Monte-Carlo: for each SNR, N and trial k (20):\nx = s + w_k → causal / FB / FB-matched',
         'Align causal output (lag search), compute interior\nRMSE & SNR vs s[n]; mean ± std',
         'Measure run time; save figures and tables',
         'End']
ys = np.linspace(11.3, 0.6, len(steps))
for i, (yy, st) in enumerate(zip(ys, steps)):
    fc_ = 'white'
    box(ax, 4.25, yy, 7.2, 0.78, st, fc_)
    if i < len(steps) - 1:
        arrow(ax, 4.25, yy - 0.42, 4.25, ys[i + 1] + 0.42)
savefig(fig, 'fig02_flowchart.png')

# ---- Fig 3: input signal ----
xd = s + noise(DEMO_SNR, BASE_SEED, N)
fig, axs = plt.subplots(2, 1, figsize=(12, 8))
axs[0].plot(t, xd, color='0.6', lw=0.8, label=f'noisy x[n] (SNR {DEMO_SNR} dB)')
axs[0].plot(t, s, C_REF, lw=1.4, label='clean s[n]')
axs[0].set(xlabel='Time (s)', ylabel='Amplitude', title='Test signal: DC + 5, 12, 20 Hz tones + Gaussian pulse at 1 s')
axs[0].legend(loc='upper right')
Xf = np.fft.rfft(xd * np.hanning(N)); Sf = np.fft.rfft(s * np.hanning(N)); ff = np.fft.rfftfreq(N, 1 / FS)
norm = np.abs(Sf).max()
axs[1].plot(ff, 20 * np.log10(np.abs(Xf) / norm + 1e-12), color='0.6', lw=0.8, label='noisy x[n]')
axs[1].plot(ff, 20 * np.log10(np.abs(Sf) / norm + 1e-12), C_REF, lw=1.2, label='clean s[n]')
axs[1].plot(f, 20 * np.log10(np.abs(dsp.sos_freq_response(SOS[4], f, FS))), C_CAU, lw=2, label='|H| (N=4, fc=40 Hz)')
axs[1].set(xlim=(0, 200), ylim=(-100, 5), xlabel='Frequency (Hz)', ylabel='Magnitude (dB)',
           title='Spectrum (Hann-windowed FFT, normalised) and filter response')
axs[1].legend(loc='upper right')
plt.tight_layout(); savefig(fig, 'fig03_input_signal.png')

# ---- Fig 4: magnitude response ----
fig, axs = plt.subplots(1, 3, figsize=(17, 5.6), sharey=True)
for ax, N_ in zip(axs, ORDERS):
    H = dsp.sos_freq_response(SOS[N_], f, FS); Hm = dsp.sos_freq_response(SOSM[N_], f, FS)
    ax.plot(f, 20 * np.log10(np.abs(H)), C_CAU, label='causal |H|')
    ax.plot(f, 40 * np.log10(np.abs(H)), C_FB, label='FB |H|²')
    ax.plot(f, 40 * np.log10(np.abs(Hm)), C_FBM, ls='--', label="FB matched |H'|²")
    for fp in PROBE_F:
        g_c, g_f, g_m, _, _ = meas[(N_, fp)]
        ax.plot(fp, 20 * np.log10(g_c), 'o', mfc='none', mec=C_CAU, ms=8)
        ax.plot(fp, 20 * np.log10(g_f), 's', mfc='none', mec=C_FB, ms=8)
        ax.plot(fp, 20 * np.log10(g_m), '^', mfc='none', mec=C_FBM, ms=8)
    ax.axhline(-3, color='0.4', ls=':'); ax.axhline(-6, color='0.4', ls=':')
    ax.axvline(FC, color='0.4', ls=':')
    ax.set(xscale='log', xlim=(1, 500), ylim=(-80, 3), xlabel='Frequency (Hz)', title=f'Order N = {N_}')
axs[0].set_ylabel('Magnitude (dB)')
axs[0].plot([], [], 'ko', mfc='none', label='measured (probe tones)')
axs[0].legend(loc='lower left')
fig.suptitle('Magnitude response: lines = theory, markers = measured from filtered probe tones', y=1.02)
plt.tight_layout(); savefig(fig, 'fig04_magnitude_response.png')

# ---- Fig 5: phase and delay ----
fig, axs = plt.subplots(1, 2, figsize=(15, 5.6))
fz = np.linspace(0.05, 150, 3000)
for N_, ls in zip(ORDERS, ['-', '--', '-.']):
    H = dsp.sos_freq_response(SOS[N_], fz, FS)
    axs[0].plot(fz, np.degrees(np.unwrap(np.angle(H))), C_CAU, ls=ls, label=f'causal N={N_}')
    axs[1].plot(fz, dsp.phase_delay(H, fz, FS) / FS * 1000, C_CAU, ls=ls, label=f'causal τp, N={N_}')
    axs[1].plot(fz, dsp.group_delay(H, fz, FS) / FS * 1000, color='tab:purple', ls=ls, lw=1.1,
                label=f'causal τg, N={N_}')
    pm = [meas[(N_, fp)][3] / FS * 1000 for fp in PROBE_F if fp <= 150]
    axs[1].plot([fp for fp in PROBE_F if fp <= 150], pm, 'o', mfc='none', mec='k', ms=8)
axs[0].plot(fz, 0 * fz, C_FB, lw=2.5, label='forward-backward (all N)')
axs[1].plot(fz, 0 * fz, C_FB, lw=2.5, label='forward-backward (all N)')
axs[1].plot([], [], 'ko', mfc='none', label='measured τp (probe tones)')
axs[0].axvline(FC, color='0.4', ls=':'); axs[1].axvline(FC, color='0.4', ls=':')
axs[0].set(xlabel='Frequency (Hz)', ylabel='Phase (degrees)', title='Phase response (unwrapped)')
axs[1].set(xlabel='Frequency (Hz)', ylabel='Delay (ms)', title='Phase delay τp and group delay τg', ylim=(-2, None))
axs[0].legend(); axs[1].legend(fontsize=9.5, ncol=2)
plt.tight_layout(); savefig(fig, 'fig05_phase_and_delay.png')

# ---- Fig 6: impulse responses ----
fig, axs = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
L_imp = 401; imp = np.zeros(L_imp); imp[200] = 1.0
n_axis = np.arange(L_imp) - 200
for ax, N_ in zip(axs, ORDERS):
    hc = dsp.sos_filter(SOS[N_], imp)[0]
    hf = dsp.forward_backward(SOS[N_], imp, padlen=0, use_zi=False)
    ax.plot(n_axis / FS * 1000, hc, C_CAU, marker='.', ms=4, label='causal h[n]')
    ax.plot(n_axis / FS * 1000, hf, C_FB, marker='.', ms=4, label='FB h[n] * h[-n]')
    ax.axvline(0, color='0.4', ls=':')
    ax.set(xlim=(-60, 80), xlabel='Time relative to impulse (ms)', title=f'Order N = {N_}')
axs[0].set_ylabel('Amplitude'); axs[0].legend()
fig.suptitle('Impulse responses: causal (one-sided, delayed peak) vs forward-backward (symmetric about 0)', y=1.03)
plt.tight_layout(); savefig(fig, 'fig06_impulse_response.png')

# ---- Fig 7: time-domain comparison ----
yc = dsp.sos_filter(SOS[DEMO_ORDER], xd)[0]
yf = dsp.forward_backward(SOS[DEMO_ORDER], xd)
Ld = dsp.estimate_lag(s, yc, MAXLAG)
fig, axs = plt.subplots(2, 1, figsize=(12, 8.5))
axs[0].plot(t, xd, color='0.75', lw=0.7, label='noisy input')
axs[0].plot(t, s, C_REF, lw=1.6, label='clean s[n]')
axs[0].plot(t, yc, C_CAU, label='causal output')
axs[0].plot(t, yf, C_FB, label='forward-backward output')
axs[0].set(xlabel='Time (s)', ylabel='Amplitude', title=f'Order {DEMO_ORDER}, fc = {FC:.0f} Hz, input SNR = {DEMO_SNR} dB')
axs[0].legend(loc='upper right', ncol=2)
w = (t > 0.90) & (t < 1.12)
axs[1].plot(t[w] * 1000, s[w], C_REF, lw=2, label='clean s[n]')
axs[1].plot(t[w] * 1000, yc[w], C_CAU, label=f'causal (lags by {Ld} ms)')
axs[1].plot(t[w] * 1000, yf[w], C_FB, label='forward-backward (no lag)')
axs[1].set(xlabel='Time (ms)', ylabel='Amplitude', title='Zoom around the Gaussian pulse')
axs[1].legend(loc='upper right')
plt.tight_layout(); savefig(fig, 'fig07_time_domain_comparison.png')

# ---- Fig 8: boundary effects ----
ref_c, ref_f, outs = boundary_outputs[DEMO_ORDER]
fig, axs = plt.subplots(2, 2, figsize=(15, 9))
st = t < 0.15; en = t > T - 0.15
styles = {'Causal, zero state': (C_CAU, '-'), 'Causal, steady-state start': (C_PL, '--'),
          'FB plain (no pad, zero state)': ('tab:purple', '-'), 'FB odd pad + init. state': (C_FB, '--')}
for col, (msk, lab) in enumerate([(st, 'Start of record'), (en, 'End of record')]):
    axs[0, col].plot(t[msk] * 1000, s[msk], color='0.5', lw=3, alpha=0.5, label='clean input s[n]')
    axs[0, col].plot(t[msk] * 1000, ref_c[msk], C_REF, ls=':', lw=2, label='causal edge-free ref.')
    axs[0, col].plot(t[msk] * 1000, ref_f[msk], C_REF, lw=1.2, label='FB edge-free ref.')
    for name, y in outs.items():
        c, ls = styles[name]
        axs[0, col].plot(t[msk] * 1000, y[msk], color=c, ls=ls, label=name)
        ref = ref_c if REF_KIND[name] == 'c' else ref_f
        axs[1, col].plot(t[msk] * 1000, y[msk] - ref[msk], color=c, ls=ls, label=name)
    axs[0, col].set(title=f'{lab}: outputs (N = {DEMO_ORDER}, clean input)', xlabel='Time (ms)', ylabel='Amplitude')
    axs[1, col].set(title=f'{lab}: error vs edge-free reference', xlabel='Time (ms)', ylabel='Error')
axs[0, 0].legend(fontsize=10); axs[1, 1].legend(fontsize=10)
plt.tight_layout(); savefig(fig, 'fig08_boundary_effects.png')

# ---- Fig 9: edge RMSE vs order ----
fig, axs = plt.subplots(1, 2, figsize=(15, 5.4), sharey=True)
names = list(styles.keys()); wbar = 0.2
for col, idx_e, lab in [(0, 2, 'Start edge (first 100 ms)'), (1, 3, 'End edge (last 100 ms)')]:
    for i, nm in enumerate(names):
        vals = [r[idx_e] for r in edge_rows if r[1] == nm]
        axs[col].bar(np.arange(len(ORDERS)) + (i - 1.5) * wbar, vals, wbar, color=styles[nm][0], label=nm)
    axs[col].set(xticks=range(len(ORDERS)), xticklabels=[f'N = {o}' for o in ORDERS], yscale='log',
                 title=lab, ylabel='RMSE vs edge-free reference')
axs[0].legend(fontsize=10)
axs[1].text(0.03, 0.95, 'Causal methods: end RMSE = 0 (a causal filter\nhas no end effect), so no bar is drawn',
            transform=axs[1].transAxes, fontsize=10.5, color=C_CAU, va='top',
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#ddd', alpha=0.92))
plt.tight_layout(); savefig(fig, 'fig09_edge_error_vs_order.png')

# ---- Fig 10: pad-length sensitivity ----
fig, ax = plt.subplots(figsize=(10, 5.4))
for N_, mk in zip(ORDERS, ['o', 's', '^']):
    rows = sorted([r for r in pad_rows if r[0] == N_], key=lambda r: r[1])
    ax.plot([r[1] for r in rows], [r[3] for r in rows], marker=mk, color=C_FB, label=f'start, N={N_}')
    ax.plot([r[1] for r in rows], [r[4] for r in rows], marker=mk, color=C_CAU, ls='--', label=f'end, N={N_}')
    d = [r for r in rows if r[2]][0]
    ax.plot(d[1], d[3], marker='*', ms=16, color='gold', mec='k')
ax.set_xscale('symlog', linthresh=10)
ax.set(yscale='log', xlabel='Odd-extension length padlen (samples)',
       ylabel='Edge RMSE vs edge-free reference', title='Forward-backward boundary error vs extension length (★ = SciPy default)')
ax.legend(ncol=2, fontsize=10)
plt.tight_layout(); savefig(fig, 'fig10_padlen_sensitivity.png')

# ---- Fig 11: Monte-Carlo results ----
fig, axs = plt.subplots(1, 3, figsize=(17, 5.4), sharey=True)
for ax, N_ in zip(axs, ORDERS):
    for key, c, lab, mk in [('in', '0.5', 'noisy input', 'x'), ('c_raw', C_CAU, 'causal (not aligned)', 'o'),
                            ('c_al', C_PL, 'causal (delay-aligned)', 's'), ('fb', C_FB, 'FB', 'D'),
                            ('fbm', C_FBM, 'FB matched', '^')]:
        mu = [mc[(q, N_)][key][0] for q in SNRS_DB]; sd = [mc[(q, N_)][key][1] for q in SNRS_DB]
        ax.errorbar(SNRS_DB, mu, yerr=sd, color=c, marker=mk, capsize=4, label=lab)
    ax.set(yscale='log', xlabel='Input SNR (dB)', title=f'Order N = {N_}')
    ax.invert_xaxis()
axs[0].set_ylabel('Interior RMSE vs clean s[n]'); axs[0].legend(fontsize=10)
fig.suptitle(f'Noisy-signal experiment: mean ± std over {N_TRIALS} trials', y=1.02)
plt.tight_layout(); savefig(fig, 'fig11_noise_experiment_rmse.png')

# ============================================================================
# 9. Save results
# ============================================================================
with open(os.path.join(RES, 'results.txt'), 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(log_lines) + '\n')
import csv
with open(os.path.join(RES, 'noise_experiment.csv'), 'w', newline='') as fh:
    wr = csv.writer(fh)
    keys = ['in', 'c_raw', 'c_al', 'fb', 'fbm', 'lag', 'snr_in', 'snr_c_al', 'snr_fb', 'snr_fbm']
    wr.writerow(['snr_in_db', 'order'] + [f'{k}_{p}' for k in keys for p in ('mean', 'std')])
    for (q, N_), m in mc.items():
        wr.writerow([q, N_] + [f'{m[k][i]:.6g}' for k in keys for i in (0, 1)])
with open(os.path.join(RES, 'boundary_effects.csv'), 'w', newline='') as fh:
    wr = csv.writer(fh); wr.writerow(['order', 'method', 'start_rmse', 'end_rmse', 'interior_rmse', 'start_settling_ms'])
    for r in edge_rows: wr.writerow([r[0], r[1]] + [f'{v:.6g}' for v in r[2:]])
with open(os.path.join(RES, 'frequency_response_check.csv'), 'w', newline='') as fh:
    wr = csv.writer(fh)
    wr.writerow(['order', 'f_hz', 'H_theory', 'H_meas', 'H2_theory', 'H2_meas', 'Hm2_theory', 'Hm2_meas',
                 'tau_p_theory_samples', 'tau_p_meas_samples', 'fb_phase_deg'])
    for r in theory_rows: wr.writerow([r[0], r[1]] + [f'{v:.6g}' for v in r[2:]])
log(f'\nSaved figures to {FIG} and tables to {RES}')

# machine-readable copy of every table (used to build the report tables)
import json
with open(os.path.join(RES, 'all_results.json'), 'w') as fh:
    json.dump({'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                            'scipy': scipy.__version__, 'matplotlib': matplotlib.__version__},
               'fcm': FCM, 'validation': val_rows, 'probe': theory_rows, 'summary': summary_rows,
               'edge': edge_rows, 'pad': pad_rows, 'noise_free': nf_rows, 'peaks': peak_rows,
               'timing': time_rows,
               'mc': [[q, N_, {k: list(v) for k, v in m.items()}] for (q, N_), m in mc.items()]},
              fh, indent=1, default=float)
