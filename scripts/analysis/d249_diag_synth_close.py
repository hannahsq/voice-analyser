r"""Exploratory, after D-249's result (not registered): does D-249's tract head read close vowels on *synthetic*
clips? On the clips of D-249's training set held out for early stopping (10 % of speaker draws, never fitted, though
used to stop), the predicted shape's closed poles (exact, `tube.poles`) against the true ones, for /i/-like
(F1 < 350 Hz, F2 > 1900), /u/-like (F1 < 400, F2 < 1000) and all held-out clips. If the head reads them here but
not in real recordings, the gap is between synthetic and real voices; if not here either, it's the head or trunk.

    python scripts/analysis/d249_diag_synth_close.py
"""
from __future__ import annotations

import importlib.util
import json
import os
from concurrent.futures import ProcessPoolExecutor

import d249_close_prior as D  # sets the D-249 caches before d218/d220 load
import numpy as np

d218, d220 = D.d218, D.d220


def main():
    lab = d220._ext(d218._labels(d218.TRAIN, d218.N_TRAIN), dict(np.load(d220.CACHE / "labels_train.npz")))
    _, va_c = d218._split(lab)
    Ftrue = d218._labels(d218.TRAIN, d218.N_TRAIN)["F"][:, :4].astype(float)
    spec = importlib.util.spec_from_file_location("d222m", D.ROOT / "scripts/analysis/d222_cascade_derived.py")
    os.environ["D222_CACHE"] = str(D.C49 / "d222")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    va = np.array(sorted(va_c))
    F = Ftrue[va]
    sel = {"i-like": (F[:, 0] < 350) & (F[:, 1] > 1900), "u-like": (F[:, 0] < 400) & (F[:, 1] < 1000),
           "all": np.ones(len(va), bool)}
    out = {}
    for tk in D.TRUNKS:
        z = np.load(d218._featfile("train", tk, "C"))
        off = z["off"]
        hd = m._load_head(tk, "LF", "cpu")
        M = np.full((len(va), len(d220.OUT_T)), np.nan)
        for k, j in enumerate(va):
            if off[j + 1] > off[j]:
                M[k] = m._apply(*hd, z["h"][off[j]:off[j + 1]].astype(np.float32), "cpu").mean(0)
        ok = np.all(np.isfinite(M), 1) & np.all(np.isfinite(F[:, :3]), 1)
        rows = d220._params(M[ok])
        with ProcessPoolExecutor(d220.WORKERS) as ex:
            P = np.array(list(ex.map(D._poles_row, rows, chunksize=20)))
        Pf = np.full((len(va), 4), np.nan)
        Pf[ok] = P
        for name, s in sel.items():
            s = s & ok
            c = 1200 * np.log2(Pf[s, :3] / F[s, :3])
            out[f"{tk} {name}"] = {"n": int(s.sum()), "true_median_Hz": np.nanmedian(F[s, :3], 0).round().tolist(),
                                   "pred_median_Hz": np.nanmedian(Pf[s, :3], 0).round().tolist(),
                                   "median_signed_cents": np.nanmedian(c, 0).round(1).tolist(),
                                   "median_abs_cents": np.nanmedian(np.abs(c), 0).round(1).tolist()}
            print(f"{tk} {name}: {out[f'{tk} {name}']}", flush=True)
    p = D.REP / "diag_synth_close.json"
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
