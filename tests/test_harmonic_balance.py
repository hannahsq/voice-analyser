"""The harmonic-balance steady state against the coupled renderer, and its implicit gradients (D-225)."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from vocal_analysis.train import harmonic_balance as hb

FS = 16000.0
P_LUNG = 7750.0


def _clip(f0=180.0, L=16.0, seed=3):
    from voice_analyser_synth.synth import coupling, tube
    from voice_analyser_synth.synth import interactive as isrc
    shape = tube.build_shape(0.2, -0.3, L, area_scale=(L / tube.STORY_LENGTH_CM) ** 2)
    g = replace(coupling.sample_glottis(np.random.default_rng(seed), L), pressure=P_LUNG)
    resp = isrc.tract_responses(shape, FS, sub_scale=g.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)
    return resp, g


def _pulse(n=128, oq=0.6, skew=0.65):
    """A Rosenberg-like cycle: rises over skew * oq, falls over the rest of oq, closed after."""
    t = np.arange(n) / n
    c = np.zeros(n)
    tp, te = skew * oq, oq
    m = t < tp
    c[m] = 0.5 * (1 - np.cos(np.pi * t[m] / tp))
    m = (t >= tp) & (t < te)
    c[m] = np.cos(0.5 * np.pi * (t[m] - tp) / (te - tp))
    return c


def _inputs(resp, g, f0, M, K):
    Zk, Hk = hb.tract_harmonics(resp, f0, M, K, FS)
    T = lambda x: torch.tensor(np.atleast_1d(x), dtype=torch.float64)
    return (torch.tensor(Zk)[None], torch.tensor(Hk)[None], T(f0), T(g.depth_cm), T(g.length_cm), T(P_LUNG))


def _render_db(c, f0, peak, resp, g, K):
    from voice_analyser_synth.synth import interactive as isrc
    from voice_analyser_synth.synth.voice import CTRL
    n = int(0.6 * FS)
    ph = (f0 * np.arange(n) / FS) % 1.0
    a = np.interp(ph * len(c), np.arange(len(c) + 1), np.r_[c, c[0]]) / c.max() * peak
    cc = n // CTRL + 1
    y = isrc.render(a, [resp], np.zeros(cc, np.int64), np.zeros(cc), g, CTRL, FS, True)["pressure"][:n]
    n0 = int(0.3 * FS)
    per = FS / f0
    n1 = n0 + int(np.floor((n - n0) / per) * per)
    t = np.arange(n0, n1) / FS
    A = np.abs(np.exp(-2j * np.pi * np.outer(np.arange(1, K + 1) * f0, t)) @ y[n0:n1])
    return 20 * np.log10(A + 1e-12)


@pytest.mark.slow
def test_matches_renderer():
    f0, peak, M = 180.0, 0.15, 512
    K = int(5000 / f0)
    resp, g = _clip(f0)
    c = _pulse()
    Zk, Hk, f0t, d, l, p = _inputs(resp, g, f0, M, K)
    a = hb.pulse_to_area(torch.tensor(c)[None], torch.tensor([peak], dtype=torch.float64), M)
    u, ok = hb.solve(a, Zk, f0t, d, l, p, FS)
    assert bool(ok[0])
    db = hb.radiated_db(u, Hk, f0t, FS)[0].detach().numpy()
    ref = _render_db(c, f0, peak, resp, g, K)
    diff = db - ref
    diff -= diff.mean()
    assert np.sqrt(np.mean(diff ** 2)) < 0.5


def test_closed_points_have_no_flow():
    f0, M = 220.0, 256
    resp, g = _clip(f0)
    Zk, Hk, f0t, d, l, p = _inputs(resp, g, f0, M, 10)
    a = hb.pulse_to_area(torch.tensor(_pulse())[None], torch.tensor([0.12], dtype=torch.float64), M)
    u, ok = hb.solve(a, Zk, f0t, d, l, p, FS)
    assert bool(ok[0])
    closed = a[0] == 0
    assert closed.any() and torch.all(u[0][closed].abs() < 1e-9)
    assert u[0][~closed].mean() > 0  # flow can briefly reverse while open (the load above the lung pressure), as in the loop


def test_implicit_gradient_matches_finite_differences():
    f0, M = 200.0, 128
    K = int(5000 / f0)
    resp, g = _clip(f0)
    Zk, Hk, f0t, d, l, p = _inputs(resp, g, f0, M, K)
    base = _pulse(64)
    z0 = torch.tensor(np.log(np.expm1(np.maximum(base, 1e-3))))  # softplus pre-activation, closure near 1e-3
    tgt = torch.tensor(np.linspace(0, -30, K))[None]
    mask = torch.ones_like(tgt)
    peak = torch.tensor([0.12], dtype=torch.float64)

    def loss(z):
        a = hb.pulse_to_area(torch.nn.functional.softplus(z)[None], peak, M)
        u, ok = hb.solve(a, Zk, f0t, d, l, p, FS, tol=1e-13)
        assert bool(ok[0])
        return hb.misfit(hb.radiated_db(u, Hk, f0t, FS), tgt, mask)[0]

    z = z0.clone().requires_grad_(True)
    loss(z).backward()
    g_auto = z.grad.numpy()
    # points: mid-opening, the peak, the closing edge and inside the closed phase
    for i in (10, int(np.argmax(base)), int(np.flatnonzero(base > 0)[-1]), 60):
        e = np.zeros(len(base))
        e[i] = 1e-5
        with torch.no_grad():
            fd = (loss(z0 + torch.tensor(e)) - loss(z0 - torch.tensor(e))).item() / 2e-5
        assert abs(fd - g_auto[i]) <= 1e-4 * max(1.0, abs(fd)), (i, fd, g_auto[i])


def test_gradient_reaches_the_tract_and_f0():
    f0, M = 200.0, 128
    K = int(5000 / f0)
    resp, g = _clip(f0)
    Zk, Hk, f0t, d, l, p = _inputs(resp, g, f0, M, K)
    Zk.requires_grad_(True)
    Hk.requires_grad_(True)
    f0t.requires_grad_(True)
    a = hb.pulse_to_area(torch.tensor(_pulse())[None], torch.tensor([0.12], dtype=torch.float64), M)
    u, ok = hb.solve(a, Zk, f0t, d, l, p, FS)
    hb.misfit(hb.radiated_db(u, Hk, f0t, FS), torch.zeros(1, K, dtype=torch.float64),
              torch.ones(1, K, dtype=torch.float64))[0].backward()
    for t in (Zk, Hk, f0t):
        assert t.grad is not None and torch.isfinite(t.grad.abs()).all() and t.grad.abs().sum() > 0
