import numpy as np
import pytest
from scipy import signal

import dsp_filters as df


FS = 1000.0
FC = 40.0
N_SAMPLES = 2000


def _test_signal():
    t = np.arange(N_SAMPLES) / FS
    rng = np.random.default_rng(211116)
    clean = 0.5 + np.sin(2 * np.pi * 5.0 * t) + 0.8 * np.exp(-((t - 1.0) / 0.03) ** 2)
    return clean + 0.1 * rng.standard_normal(N_SAMPLES)


@pytest.mark.parametrize("order", [2, 4, 8])
def test_causal_and_zi_match_scipy(order):
    x = _test_signal()
    sos = df.design_butter_lowpass(order, FC, FS)

    zi_custom = df.sos_step_zi(sos)
    zi_scipy = signal.sosfilt_zi(sos)
    max_zi_err = np.max(np.abs(zi_custom - zi_scipy))
    assert max_zi_err <= 1e-14, f"order={order} zi max err={max_zi_err:.2e}"

    y_custom, _ = df.sos_filter(sos, x, zi=zi_custom * x[0])
    y_scipy = signal.sosfilt(sos, x, zi=zi_scipy * x[0])[0]
    max_causal_err = np.max(np.abs(y_custom - y_scipy))
    assert max_causal_err <= 1e-13, f"order={order} causal max err={max_causal_err:.2e}"


@pytest.mark.parametrize("order", [2, 4, 8])
def test_forward_backward_matches_sosfiltfilt(order):
    x = _test_signal()
    sos = df.design_butter_lowpass(order, FC, FS)

    y_custom = df.forward_backward(sos, x)
    y_scipy = signal.sosfiltfilt(sos, x)
    max_err = np.max(np.abs(y_custom - y_scipy))
    # Observed worst-case error across orders 2, 4, 8 is <= 1.3e-14
    assert max_err <= 1e-12, f"order={order} FB max err={max_err:.2e}"


@pytest.mark.parametrize("order", [2, 4, 8])
def test_frequency_response_and_matched_cutoff(order):
    sos = df.design_butter_lowpass(order, FC, FS)
    f = np.linspace(0.5, FS / 2 - 0.5, 500)
    H_custom = df.sos_freq_response(sos, f, FS)
    _, H_scipy = signal.sosfreqz(sos, worN=f, fs=FS)
    assert np.max(np.abs(H_custom - H_scipy)) <= 1e-12

    fc_matched = df.fb_matched_cutoff(order, FC, FS)
    assert fc_matched > FC
    sos_m = df.design_butter_lowpass(order, fc_matched, FS)
    H_at_fc = df.sos_freq_response(sos_m, np.array([FC]), FS)[0]
    # Two-pass magnitude |H(fc)|^2 must equal 1/sqrt(2) (-3 dB)
    assert abs(abs(H_at_fc) ** 2 - 1.0 / np.sqrt(2.0)) <= 1e-12


def test_zero_phase_symmetry_and_edge_padding():
    x = _test_signal()
    sos = df.design_butter_lowpass(4, FC, FS)
    y_padded = df.forward_backward(sos, x, padlen=df.default_padlen(sos), use_zi=True)
    y_plain = df.forward_backward(sos, x, padlen=0, use_zi=False)
    # Odd extension reduces boundary transient relative to zero-state unpadded pass
    edge_diff = np.sqrt(np.mean((y_padded[-100:] - x[-100:]) ** 2))
    plain_diff = np.sqrt(np.mean((y_plain[-100:] - x[-100:]) ** 2))
    assert edge_diff < plain_diff

    # Impulse response of FB filter around center is symmetric (zero phase)
    imp = np.zeros(501)
    imp[250] = 1.0
    h_fb = df.forward_backward(sos, imp)
    assert np.max(np.abs(h_fb - h_fb[::-1])) <= 1e-12
