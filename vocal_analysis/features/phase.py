"""Per-frame harmonic phase features on the GPU (T2 groundwork; D-231 to D-236).

The phase sets that let a pulse head read the glottal pulse (D-232, D-235) were computed clip by clip in numpy. This
module computes the two cheap ones per frame, at the VQT's frame rate, from audio and an f0 track:

- RPS, relative phase shift: e^{j(phi_k - k phi_1)}, k = 1..K;
- PD, phase distortion (Degottex): e^{j(phi_{k+1} - phi_k - phi_1)}, k = 1..K-1;

where phi_k is harmonic k's phase over a rectangular window of N_PER periods centred on the frame, read along the f0
phase track Phi(n) = cumsum(f0) / fs (D-236's framing for moving f0; with a constant f0 it is D-234's 4-period
frame). Harmonics above F_MAX, or frames that are unvoiced (f0 <= 0), give zeros. Both sets are invariant to a time
shift and to gain; a polarity inversion adds pi to every phi_k, which negates PD and RPS's even harmonics (the
polarity detector, D-239's note, reads this).

Output layout (B, 2 K + 2 (K - 1), T): RPS's cos parts, RPS's sin parts, PD's cos parts, PD's sin parts.
"""

from __future__ import annotations

import numpy as np

FS = 16000
HOP = 160
N_PER = 4
K = 62  # harmonics below 5 kHz at 80 Hz (D-225's KH)
F_MAX = 5000.0
WIN_MAX = 1280  # samples: 4 periods down to 50 Hz, the VQT's N_MAX


def n_features(k: int = K) -> int:
    return 2 * k + 2 * (k - 1)


def phase_track(f0_frames, n_samples: int, hop: int = HOP, fs: int = FS):
    """Sample-rate f0 (frames centred at i * hop, linearly interpolated, held at the ends; unvoiced frames take the
    nearest voiced value for the track only) and its phase Phi(n) = cumsum(f0) / fs, in cycles. Numpy, (S,)."""
    f = np.asarray(f0_frames, float)
    good = np.isfinite(f) & (f > 0)
    if not good.any():
        return np.zeros(n_samples), np.zeros(n_samples)
    idx = np.arange(len(f))
    f = np.interp(idx, idx[good], f[good])
    fs_track = np.interp(np.arange(n_samples) / hop, idx, f)
    return fs_track, np.cumsum(fs_track) / fs


def frame_phasors_numpy(y, phi, centres, f0c, k: int = K, n_per: int = N_PER, f_max: float = F_MAX):
    """Reference (loops): per centre sample c, harmonic phasors X_k = sum over n with |Phi(n) - Phi(c)| < n_per / 2
    of y[n] e^{-j 2 pi k (Phi(n) - Phi(c))}; returns (len(centres), k) complex, zero above f_max or unvoiced."""
    out = np.zeros((len(centres), k), complex)
    kk = np.arange(1, k + 1)
    for i, (c, f0) in enumerate(zip(centres, f0c)):
        if not (np.isfinite(f0) and f0 > 0):
            continue
        lo, hi = max(c - WIN_MAX // 2, 0), min(c + WIN_MAX // 2, len(y))
        d = phi[lo:hi] - phi[c]
        m = np.abs(d) < n_per / 2
        X = np.exp(-2j * np.pi * np.outer(kk, d[m])) @ y[lo:hi][m]
        X[kk * f0 > f_max] = 0
        out[i] = X
    return out


def features_from_phasors(X):
    """RPS and PD from harmonic phasors (..., k) (numpy or torch complex); zeros where a harmonic is zero."""
    try:
        import torch

        is_t = isinstance(X, torch.Tensor)
    except ImportError:  # pragma: no cover
        is_t = False
    ang = torch.angle if is_t else np.angle
    absf = torch.abs if is_t else np.abs
    ph = ang(X)
    present = absf(X) > 0
    k = X.shape[-1]
    kk = (torch.arange(1, k + 1, device=X.device, dtype=ph.dtype) if is_t else np.arange(1, k + 1))
    rel = ph - kk * ph[..., :1]
    pdv = ph[..., 1:] - ph[..., :-1] - ph[..., :1]
    m_r = present & present[..., :1]
    m_p = present[..., 1:] & present[..., :-1] & present[..., :1]
    if is_t:
        cat = torch.cat
        r = [torch.cos(rel) * m_r, torch.sin(rel) * m_r, torch.cos(pdv) * m_p, torch.sin(pdv) * m_p]
        return cat(r, -1)
    return np.concatenate([np.cos(rel) * m_r, np.sin(rel) * m_r, np.cos(pdv) * m_p, np.sin(pdv) * m_p], -1)


class TorchPhaseFeatures:
    """GPU version: audio (B, S) and frame f0 (B, T) -> features (B, n_features, T), frames centred at i * HOP.

    Each frame's window is the samples within N_PER / 2 cycles of the frame centre along the f0 phase track, inside
    a fixed WIN_MAX span (so f0 below about 50 Hz is truncated). Harmonic projections are one batched product per
    harmonic block, chunked over frames to keep single GPU operations short."""

    def __init__(self, device, k: int = K, n_per: int = N_PER, f_max: float = F_MAX, chunk: int = 64, fast: bool = True):
        import torch

        self.torch = torch
        self.device = device
        self.k = k
        self.n_per = n_per
        self.f_max = f_max
        self.chunk = chunk
        self.fast = fast  # the phase track in float64, the harmonic products in float32
        self.kk = torch.arange(1, k + 1, device=device, dtype=torch.float64)

    def __call__(self, audio, f0):
        torch = self.torch
        B, S = audio.shape
        T = f0.shape[1]
        y = audio.to(self.device, torch.float64)
        f0 = f0.to(self.device, torch.float64)
        voiced = torch.isfinite(f0) & (f0 > 0)
        # sample-rate f0: frames at i * HOP, linear between, held at the ends; unvoiced frames bridged for the track
        idx = torch.arange(T, device=self.device, dtype=torch.float64)
        f_fill = torch.empty_like(f0)
        for b in range(B):
            g = voiced[b]
            if g.any():
                xi, yi = idx[g], f0[b][g]
                f_fill[b] = _interp(idx, xi, yi)
            else:
                f_fill[b] = 100.0
        ts = torch.arange(S, device=self.device, dtype=torch.float64) / HOP
        f_s = torch.stack([_interp(ts, idx, f_fill[b]) for b in range(B)])
        phi = torch.cumsum(f_s, 1) / FS
        half = WIN_MAX // 2
        yp = torch.nn.functional.pad(y, (half, half + T * HOP))
        pp = torch.nn.functional.pad(phi, (half, half + T * HOP), value=float("nan"))
        yf = yp.unfold(-1, WIN_MAX, HOP)[:, :T]  # (B, T, W); frame i spans samples i*HOP - half .. + W
        pf = pp.unfold(-1, WIN_MAX, HOP)[:, :T]
        centre = pf[..., half:half + 1]
        out = []
        for t0 in range(0, T, self.chunk):
            sl = slice(t0, t0 + self.chunk)
            d = pf[:, sl] - centre[:, sl]
            m = (d.abs() < self.n_per / 2) & torch.isfinite(d)
            d = torch.where(m, d, torch.zeros_like(d))
            if self.fast:
                d = d.float()
            z = torch.polar(torch.ones_like(d), -2 * np.pi * d)  # e^{-j 2 pi d}, (B, t, W)
            cur = torch.complex((yf[:, sl] * m).to(d.dtype), torch.zeros_like(d))
            cols = []
            for _ in range(self.k):  # harmonic k's kernel is z^k: one (B, t, W) product per harmonic
                cur = cur * z
                cols.append(cur.sum(-1))
            X = torch.stack(cols, -1)  # (B, t, k)
            fc = f0[:, sl]
            keep = (self.kk[None, None, :] * fc[..., None] <= self.f_max) & voiced[:, sl][..., None]
            X = X * keep.to(X.real.dtype)
            out.append(features_from_phasors(X))
        return torch.cat(out, 1).transpose(1, 2).to(torch.float32)


def _interp(x, xp, fp):
    """torch linear interpolation, held at the ends (np.interp)."""
    import torch

    if len(xp) == 1:
        return torch.full_like(x, float(fp[0]))
    i = torch.clamp(torch.searchsorted(xp, x) - 1, 0, len(xp) - 2)
    x0, x1 = xp[i], xp[i + 1]
    t = torch.clamp((x - x0) / (x1 - x0), 0.0, 1.0)
    return fp[i] + t * (fp[i + 1] - fp[i])
