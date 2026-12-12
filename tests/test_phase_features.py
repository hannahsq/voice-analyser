"""Per-frame phase features (vocal_analysis.features.phase): torch against the numpy reference, invariances, and
agreement with D-234's clip-level phase distortion on a stationary pulse train."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vocal_analysis.features import phase as PF  # noqa: E402


def _pulse_train(f0, n, fs=PF.FS, skew=0.7, jitter_cents=0.0, seed=0):
    """A skewed Rosenberg-like flow derivative train (asymmetric, so its phases are not trivial)."""
    rng = np.random.default_rng(seed)
    f_s = np.full(n, float(f0)) if np.isscalar(f0) else np.asarray(f0, float)
    if jitter_cents:
        f_s = f_s * 2 ** (rng.normal(0, jitter_cents, n) / 1200 / 50)
    ph = (np.cumsum(f_s) / fs) % 1.0
    flow = np.where(ph < skew, 0.5 - 0.5 * np.cos(np.pi * ph / skew), np.cos(0.5 * np.pi * (ph - skew) / (1 - skew)))
    flow = np.where(ph < 0.95, flow, 0.0)
    return np.diff(flow, prepend=flow[0])


def test_torch_matches_numpy_reference_moving_f0():
    n = 8000
    T = n // PF.HOP + 1
    f0_frames = np.linspace(120, 180, T)
    f0_frames[5:8] = 0  # unvoiced frames
    f_s, phi = PF.phase_track(f0_frames, n)
    y = _pulse_train(f_s, n)
    centres = np.arange(T) * PF.HOP
    centres = np.minimum(centres, n - 1)
    X = PF.frame_phasors_numpy(y, phi, centres, f0_frames)
    ref = PF.features_from_phasors(X)
    mod = PF.TorchPhaseFeatures("cpu")
    got = mod(torch.tensor(y[None]), torch.tensor(f0_frames[None]))[0].numpy().T
    inner = slice(5, T - 5)  # the numpy reference doesn't pad past the clip's end the same way
    assert got.shape == (T, PF.n_features())
    np.testing.assert_allclose(got[inner], ref[inner], atol=2e-4)
    assert np.all(got[5:8] == 0)


def test_invariances_gain_shift_and_polarity():
    n = 8000
    T = n // PF.HOP + 1
    f0 = np.full(T, 150.0)
    y = _pulse_train(150.0, n + 400)
    mod = PF.TorchPhaseFeatures("cpu")
    a = mod(torch.tensor(y[None, :n]), torch.tensor(f0[None]))[0].numpy()
    g = mod(torch.tensor(3.0 * y[None, :n]), torch.tensor(f0[None]))[0].numpy()
    s = mod(torch.tensor(y[None, 37:n + 37]), torch.tensor(f0[None]))[0].numpy()
    inv = mod(torch.tensor(-y[None, :n]), torch.tensor(f0[None]))[0].numpy()
    mid = slice(10, T - 10)
    np.testing.assert_allclose(g[:, mid], a[:, mid], atol=1e-5)
    # a shift moves the windows' sample boundaries by a fraction of a sample along the phase track
    assert np.median(np.abs(s[:, mid] - a[:, mid])) < 5e-3 and np.max(np.abs(s[:, mid] - a[:, mid])) < 0.1
    k = PF.K
    pd_a, pd_i = a[2 * k:, mid], inv[2 * k:, mid]
    np.testing.assert_allclose(pd_i, -pd_a, atol=1e-5)  # PD negates under inversion
    even = np.r_[np.arange(1, k, 2), k + np.arange(1, k, 2)]  # RPS cos and sin parts of harmonics 2, 4, ...
    odd = np.r_[np.arange(0, k, 2), k + np.arange(0, k, 2)]
    np.testing.assert_allclose(inv[even][:, mid], -a[even][:, mid], atol=1e-5)
    np.testing.assert_allclose(inv[odd][:, mid], a[odd][:, mid], atol=1e-5)


def test_clip_average_matches_d234_pd_short():
    """Averaging the per-frame PD over D-223's measurement window reproduces D-234's clip-level PD (stationary f0)."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/analysis"))
    D34 = pytest.importorskip("d234_short_frames")
    P = pytest.importorskip("d223_area_pulse_probe")
    f0 = 137.0
    n = int(P.FS)
    y = _pulse_train(f0, n)
    ref = D34.pd_short(y, f0, PF.K)
    T = n // PF.HOP + 1
    got = PF.TorchPhaseFeatures("cpu")(torch.tensor(y[None]), torch.tensor(np.full((1, T), f0)))[0].numpy()
    fr = np.arange(T) * PF.HOP / P.FS
    m = (fr >= P.MEAS[0] + 2 / f0) & (fr <= P.MEAS[1] - 2 / f0)
    k = PF.K
    pd = got[2 * k:, m]
    z = (pd[:k - 1] + 1j * pd[k - 1:]).mean(1)
    zr = ref[:k - 1] + 1j * ref[k - 1:]
    used = np.abs(zr) > 0
    assert np.median(np.abs(np.angle(z[used] / zr[used]))) < 0.02


def test_fast_float32_matches_float64():
    n = 16000
    T = n // PF.HOP + 1
    f0 = np.linspace(90, 300, T)
    y = _pulse_train(PF.phase_track(f0, n)[0], n)
    a = PF.TorchPhaseFeatures("cpu", fast=False)(torch.tensor(y[None]), torch.tensor(f0[None]))[0].numpy()
    b = PF.TorchPhaseFeatures("cpu", fast=True)(torch.tensor(y[None]), torch.tensor(f0[None]))[0].numpy()
    assert np.max(np.abs(a - b)) < 1e-2 and np.median(np.abs(a - b)) < 1e-4
