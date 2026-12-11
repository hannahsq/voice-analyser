"""Differentiable periodic steady state of the coupled glottis-tract loop (`interactive.render`), by harmonic balance.

For a glottal area pulse repeating at a constant f0, the loop settles to a periodic glottal flow u. On M points of one
cycle, each point satisfies the loop's own equation (Bernoulli, viscous and inertive terms, backward-difference
inertance, as `interactive._render`):

    p_lung - (z * u)(t) = kt rho u|u| / (2 a^2) + 12 mu d l^2 u / a^3 + rho d (Du)(t) / a,

with the load z * u and the difference D applied harmonic by harmonic through the discrete-time responses at k f0 (the
same `TractResponses` the renderer uses). Multiplied through by a^3, the residual is a polynomial in a, so closed points
(a = 0) solve to u = 0 with no open/closed switch, and the Jacobian stays non-singular there. The radiated pressure's
harmonics follow as (1 - e^{-j w / fs}) H(w) U_k (the renderer's output is the first difference of the lip flow).

Gradients: the solve runs without autograd (damped Newton, dense Jacobian); one Newton step is then taken with autograd
at the solution, with the Jacobian detached, which gives exactly the implicit-function gradient -J^{-1} dR/dtheta for
everything the residual depends on (area, f0, the tract's responses, glottis geometry). Clips whose solve doesn't
converge are flagged; callers should mask them.

D-225 (decisions.md) checks it against the renderer; on calibration clips (not a record) M = 512 is within 0.1 dB median
of the re-rendered harmonics below 5 kHz, M = 256 within 0.2.
"""
from __future__ import annotations

import math

import numpy as np
import torch

RHO, MU, KT = 1.14e-3, 1.86e-4, 1.0  # the loop's constants (`tube.RHO`, `tube.MU`, `interactive.KT`)


# ---------------------------------------------------------------- inputs (numpy, per clip)

def dtft(x: np.ndarray, freqs: np.ndarray, fs: float) -> np.ndarray:
    n = np.arange(len(x))
    return np.exp(-2j * np.pi * np.outer(freqs, n) / fs) @ x


def tract_harmonics(resp, f0: float, M: int, n_harm: int, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """The load impedance at k f0 (k = 0..M/2) and the lip-flow response at k f0 (k = 1..n_harm), both complex."""
    Zk = dtft(np.asarray(resp.z, float), np.arange(M // 2 + 1) * f0, fs)
    Hk = dtft(np.asarray(resp.h, float), np.arange(1, n_harm + 1) * f0, fs)
    return Zk, Hk


# ---------------------------------------------------------------- torch

def pulse_to_area(c: torch.Tensor, peak: torch.Tensor, M: int) -> torch.Tensor:
    """(B, N) non-negative cycle -> (B, M) area on M phase points (periodic linear interpolation), scaled so its
    maximum is `peak` (B,)."""
    B, N = c.shape
    x = torch.arange(M, dtype=c.dtype, device=c.device) * (N / M)
    i0 = torch.floor(x).long()
    w = (x - i0).to(c.dtype)
    i1 = (i0 + 1) % N
    a = c[:, i0] * (1 - w) + c[:, i1] * w
    return a / a.amax(1, keepdim=True).clamp_min(1e-12) * peak[:, None]


def _ops(Zk: torch.Tensor, f0: torch.Tensor, M: int, fs: float):
    """Circulant kernels of the load and the backward difference on M points (B, M), and the difference's spectrum."""
    k = torch.arange(M // 2 + 1, dtype=f0.dtype, device=f0.device)
    w = 2 * math.pi * k[None, :] * f0[:, None]
    Dk = (1 - torch.exp(-1j * w / fs)) * fs
    return torch.fft.irfft(Zk, M), torch.fft.irfft(Dk, M), Dk


def _residual(u, a, Zk, Dk, p, depth, length, M):
    U = torch.fft.rfft(u)
    load = torch.fft.irfft(Zk * U, M)
    du = torch.fft.irfft(Dk * U, M)
    a2 = a * a
    return (a2 * a * (p[:, None] - load) - RHO * depth[:, None] * a2 * du
            - 0.5 * KT * RHO * a * u * u.abs() - 12 * MU * depth[:, None] * (length * length)[:, None] * u)


def _circ(k: torch.Tensor) -> torch.Tensor:
    """(B, M) kernel -> (B, M, M) circulant C[i, j] = k[(i - j) mod M]."""
    M = k.shape[1]
    idx = (torch.arange(M)[:, None] - torch.arange(M)[None, :]) % M
    return k[:, idx.to(k.device)]


def _jacobian(u, a, zt, dt, depth, length):
    a2 = a * a
    J = -(a2 * a)[:, :, None] * _circ(zt) - (RHO * depth[:, None] * a2)[:, :, None] * _circ(dt)
    diag = -(KT * RHO * a * u.abs() + 12 * MU * depth[:, None] * (length * length)[:, None])
    return J + torch.diag_embed(diag)


def solve(a: torch.Tensor, Zk: torch.Tensor, f0: torch.Tensor, depth: torch.Tensor, length: torch.Tensor,
          p_lung: torch.Tensor, fs: float, tol: float = 1e-10, max_iter: int = 60,
          u0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Periodic glottal flow (B, M) for areas a (B, M) at f0 (B,), with the load Zk (B, M/2 + 1) complex; and a (B,)
    converged flag. Differentiable (implicit) in a, Zk, f0, depth, length and p_lung. Use float64. u0: a starting flow
    (B, M), e.g. the clip's last solution (warm start); by default half the uncoupled Bernoulli flow."""
    M = a.shape[1]
    with torch.no_grad():
        ad, Zd, fd, dd, ld, pd = (t.detach() for t in (a, Zk, f0, depth, length, p_lung))
        zt, dt, Dk = _ops(Zd, fd, M, fs)
        scale = pd * ad.amax(1).clamp_min(1e-12) ** 3  # residual scale
        u = ad * torch.sqrt(2 * pd / RHO)[:, None] * 0.5 if u0 is None else u0.detach().clone()
        r = _residual(u, ad, Zd, Dk, pd, dd, ld, M)
        err = (r.abs().amax(1) / scale)
        for _ in range(max_iter):
            act = err > tol
            if not act.any():
                break
            J = _jacobian(u[act], ad[act], zt[act], dt[act], dd[act], ld[act])
            step = torch.linalg.solve(J, r[act])
            ua, ea = u[act], err[act]
            lam = torch.ones(len(ua), dtype=u.dtype, device=u.device)
            for _ in range(12):  # backtracking on the max residual
                un = ua - lam[:, None] * step
                rn = _residual(un, ad[act], Zd[act], Dk[act], pd[act], dd[act], ld[act], M)
                en = rn.abs().amax(1) / scale[act]
                bad = en > ea
                if not bad.any():
                    break
                lam = torch.where(bad, lam * 0.5, lam)
            u[act], r[act], err[act] = un, rn, en
        ok = err <= max(tol, 1e-8)
        J = _jacobian(u, ad, zt, dt, dd, ld)
    # one Newton step with autograd at the solution: d u / d theta = -J^{-1} dR/dtheta
    _, _, Dk_g = _ops(Zk, f0, M, fs)
    rg = _residual(u, a, Zk, Dk_g, p_lung, depth, length, M)
    return u - torch.linalg.solve(J, rg), ok


def radiated_db(u: torch.Tensor, Hk: torch.Tensor, f0: torch.Tensor, fs: float) -> torch.Tensor:
    """The radiated pressure's harmonics in dB (B, K) for K = Hk.shape[1] harmonics (k = 1..K)."""
    M = u.shape[1]
    K = Hk.shape[1]
    U = torch.fft.rfft(u)[:, 1:K + 1] / M
    k = torch.arange(1, K + 1, dtype=f0.dtype, device=f0.device)
    w = 2 * math.pi * k[None, :] * f0[:, None]
    P = (1 - torch.exp(-1j * w / fs)) * Hk * U
    return 20 * torch.log10(P.abs() + 1e-12)


def misfit(db: torch.Tensor, target_db: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """RMS over the masked harmonics of the dB difference, its mean removed (gain matched); (B,)."""
    n = mask.sum(1).clamp_min(1)
    d = (db - target_db) * mask
    d = (d - (d.sum(1) / n)[:, None]) * mask
    return torch.sqrt((d * d).sum(1) / n + 1e-12)
