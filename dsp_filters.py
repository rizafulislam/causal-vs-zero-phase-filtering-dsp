"""
dsp_filters.py  -  Self-written DSP routines for EEE 4242 Digital Signal Processing Sessional
"Causal Filtering versus Forward-Backward Filtering"
Md. Rizaful Islam

Everything in this file is written by hand with plain NumPy array arithmetic,
EXCEPT the one function marked [BUILT-IN], which only calls scipy.signal.butter
to obtain the Butterworth coefficients. The SciPy functions sosfilt, sosfiltfilt,
sosfilt_zi and sosfreqz are NOT used here; main.py uses them only as trusted
reference implementations to check these routines.
"""
import numpy as np
from scipy import signal  # used ONLY inside design_butter_lowpass()


# --------------------------------------------------------------------------
# 1. Filter design
# --------------------------------------------------------------------------
def design_butter_lowpass(order, fc, fs):
    """[BUILT-IN] Butterworth low-pass coefficients as second-order sections.
    Each row of sos is [b0 b1 b2 1 a1 a2]."""
    return signal.butter(order, fc, btype='low', fs=fs, output='sos')


def fb_matched_cutoff(order, fc, fs):
    """Self-written. Cut-off fc' for the forward-backward design such that the
    one-pass magnitude satisfies |H(fc)|^2 = 1/sqrt(2), so the TWO-PASS response
    |H(fc)|^4 = 1/2 is -3 dB at fc (same -3 dB point as the single causal pass).

    Butterworth (bilinear, pre-warped):  |H|^2 = 1 / (1 + (W/Wc')^(2N)),
    W = tan(pi f / fs).  Two passes give |H|^4 = 1/2 at fc
      ->  1 + (Wc/Wc')^(2N) = sqrt(2)  ->  Wc' = Wc / (sqrt(2)-1)^(1/(2N)).
    """
    Wc = np.tan(np.pi * fc / fs)
    Wc_new = Wc / (np.sqrt(2.0) - 1.0) ** (1.0 / (2 * order))
    return fs / np.pi * np.arctan(Wc_new)


# --------------------------------------------------------------------------
# 2. Causal filtering: cascade of biquads, Direct Form II Transposed
# --------------------------------------------------------------------------
def biquad_df2t(b, a, x, z):
    """Self-written. One second-order section in Direct-Form-II-Transposed.
        y[n]   = b0 x[n] + z1[n-1]
        z1[n]  = b1 x[n] - a1 y[n] + z2[n-1]
        z2[n]  = b2 x[n] - a2 y[n]
    b = [b0 b1 b2], a = [1 a1 a2], z = [z1 z2] initial state.
    Returns output y and final state."""
    b0, b1, b2 = b
    _, a1, a2 = a
    z1, z2 = float(z[0]), float(z[1])
    y = np.empty(len(x))
    for n, xn in enumerate(x):
        yn = b0 * xn + z1
        z1 = b1 * xn - a1 * yn + z2
        z2 = b2 * xn - a2 * yn
        y[n] = yn
    return y, np.array([z1, z2])


def sos_filter(sos, x, zi=None):
    """Self-written causal IIR filter (cascade of biquads).
    zi: (n_sections, 2) initial states (zeros if None).
    Returns y and final states zf."""
    x = np.asarray(x, dtype=float)
    ns = sos.shape[0]
    zi = np.zeros((ns, 2)) if zi is None else np.asarray(zi, dtype=float)
    zf = np.zeros_like(zi)
    y = x
    for k in range(ns):
        y, zf[k] = biquad_df2t(sos[k, :3], sos[k, 3:], y, zi[k])
    return y, zf


def sos_step_zi(sos):
    """Self-written steady-state initial state for a UNIT-STEP input at the
    cascade input (the same quantity scipy.signal.sosfilt_zi returns).
    For a biquad with DC gain g = (b0+b1+b2)/(1+a1+a2) driven by a constant u:
        y = g u,   z2 = (b2 - a2 g) u,   z1 = (b1 - a1 g) u + z2.
    Section k is driven by the product of the DC gains of sections 0..k-1."""
    ns = sos.shape[0]
    zi = np.zeros((ns, 2))
    u = 1.0
    for k in range(ns):
        b0, b1, b2, _, a1, a2 = sos[k]
        g = (b0 + b1 + b2) / (1.0 + a1 + a2)
        z2 = (b2 - a2 * g) * u
        z1 = (b1 - a1 * g) * u + z2
        zi[k] = [z1, z2]
        u *= g
    return zi


# --------------------------------------------------------------------------
# 3. Forward-backward (zero-phase) filtering
# --------------------------------------------------------------------------
def default_padlen(sos):
    """Same default extension length that scipy.signal.sosfiltfilt uses."""
    ns = sos.shape[0]
    ntaps = 2 * ns + 1
    ntaps -= min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    return 3 * ntaps


def odd_extend(x, padlen):
    """Self-written odd (point-symmetric) extension of both ends:
    left  = 2 x[0]  - x[padlen:0:-1]
    right = 2 x[-1] - x[-2:-padlen-2:-1]"""
    if padlen == 0:
        return x.copy()
    left = 2 * x[0] - x[padlen:0:-1]
    right = 2 * x[-1] - x[-2:-padlen - 2:-1]
    return np.concatenate([left, x, right])


def forward_backward(sos, x, padlen=None, use_zi=True):
    """Self-written forward-backward filter.
      1. extend x at both ends (odd extension, padlen samples)       [optional]
      2. filter forward  with initial state zi * (first sample)      [optional]
      3. reverse, filter again with zi * (first sample of reversed)  [optional]
      4. reverse back and remove the extension
    padlen=0, use_zi=False gives the 'plain' textbook version (zero padding,
    zero initial state). padlen=None uses SciPy's default length.
    The overall response is H(e^jw) H*(e^jw) = |H(e^jw)|^2 -> zero phase."""
    x = np.asarray(x, dtype=float)
    if padlen is None:
        padlen = default_padlen(sos)
    ext = odd_extend(x, padlen)
    zi = sos_step_zi(sos) if use_zi else np.zeros((sos.shape[0], 2))
    y, _ = sos_filter(sos, ext, zi * ext[0] if use_zi else None)
    yr = y[::-1]
    y2, _ = sos_filter(sos, yr, zi * yr[0] if use_zi else None)
    y2 = y2[::-1]
    return y2[padlen:len(y2) - padlen] if padlen > 0 else y2


# --------------------------------------------------------------------------
# 4. Frequency response, phase delay, group delay
# --------------------------------------------------------------------------
def sos_freq_response(sos, f, fs):
    """Self-written. H(e^jw) = prod_k (b0 + b1 z^-1 + b2 z^-2)/(1 + a1 z^-1 + a2 z^-2)
    evaluated at z = exp(j 2 pi f / fs)."""
    w = 2 * np.pi * np.asarray(f, dtype=float) / fs
    zm1 = np.exp(-1j * w)
    H = np.ones_like(zm1)
    for b0, b1, b2, a0, a1, a2 in sos:
        H *= (b0 + b1 * zm1 + b2 * zm1 ** 2) / (a0 + a1 * zm1 + a2 * zm1 ** 2)
    return H


def phase_delay(H, f, fs):
    """Self-written. tau_p(w) = -phi(w)/w  (in samples), phi = unwrapped phase."""
    w = 2 * np.pi * np.asarray(f, dtype=float) / fs
    phi = np.unwrap(np.angle(H))
    with np.errstate(divide='ignore', invalid='ignore'):
        return -phi / w


def group_delay(H, f, fs):
    """Self-written. tau_g(w) = -d phi / d w  (in samples), numerical derivative."""
    w = 2 * np.pi * np.asarray(f, dtype=float) / fs
    phi = np.unwrap(np.angle(H))
    return -np.gradient(phi, w)


# --------------------------------------------------------------------------
# 5. Measurement helpers and metrics
# --------------------------------------------------------------------------
def tone_gain_phase(x, y, f, fs, idx):
    """Self-written least-squares sinusoid fit at frequency f over samples idx.
    Returns measured gain |Y|/|X| and phase difference angle(Y) - angle(X) (rad)."""
    n = np.arange(len(x))[idx]
    E = np.column_stack([np.cos(2 * np.pi * f * n / fs), np.sin(2 * np.pi * f * n / fs)])
    cx, *_ = np.linalg.lstsq(E, x[idx], rcond=None)
    cy, *_ = np.linalg.lstsq(E, y[idx], rcond=None)
    X = cx[0] - 1j * cx[1]          # a cos + b sin = Re{(a - jb) e^{jwn}}
    Y = cy[0] - 1j * cy[1]
    return np.abs(Y) / np.abs(X), np.angle(Y / X)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def snr_db(ref, est):
    """SNR of an estimate with respect to the clean reference (dB)."""
    return float(10 * np.log10(np.sum(ref ** 2) / np.sum((ref - est) ** 2)))


def estimate_lag(ref, y, max_lag):
    """Self-written integer lag search: lag L (samples) maximising the
    cross-correlation sum_n ref[n] y[n+L] for 0 <= L <= max_lag, computed on
    mean-removed signals. Positive L means y is delayed with respect to ref."""
    r = ref - ref.mean()
    v = y - y.mean()
    N = len(r)
    best, best_val = 0, -np.inf
    for L in range(max_lag + 1):
        val = np.dot(r[:N - L], v[L:])
        if val > best_val:
            best, best_val = L, val
    return best
