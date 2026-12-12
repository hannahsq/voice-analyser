r"""D-249: does a tract prior that covers the close vowels fix the round trip's /i/ and /u/? See decisions.md D-249.

D-218's tract-head training set re-rendered with the synth's opt-in close-vowel prior (vowel_dist "close", jitter 0.10,
minimum area 0.02 cm^2; D203_PRIOR=close), D-220's tube emulator retrained on a draw that mixes its own prior with the
close one, and D-222's L+F head refitted on the new set; then D-246 (E1) and D-241's tract leg rerun with it.
Every step reuses the earlier scripts' functions with this entry's paths (cache/d249); their defaults are unchanged.

    python scripts/analysis/d249_close_prior.py render     (CPU: 5000 speaker draws x 2 targets, C and U, seed 5249)
    python scripts/analysis/d249_close_prior.py features   (GPU: bi1 and bi2 on the new training clips; D-203's
                                                            evaluation features linked from cache/d218)
    python scripts/analysis/d249_close_prior.py labels     (CPU: D-220's label recovery and check on the new clips)
    python scripts/analysis/d249_close_prior.py emudata    (CPU: the emulator's draws, half D-220's prior, half close)
    python scripts/analysis/d249_close_prior.py emutrain   (GPU: the emulator and D-220's bar)
    python scripts/analysis/d249_close_prior.py heads      (GPU: L+F heads, lambda 1, D-221's recipe)
    python scripts/analysis/d249_close_prior.py synth      (CPU: D-203's evaluation clips, new heads against D-222's)
    python scripts/analysis/d249_close_prior.py report     (CPU: E1 old against new, paired; the rule)
(D-246 and D-241 are rerun by the chain with D222_CACHE pointing here.)
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
C49 = Path(os.environ.get("D249_CACHE", ROOT / "cache/d249"))
REP = Path(os.environ.get("D249_REP", ROOT / "reports/analysis/d249"))
os.environ.setdefault("D218_CACHE", str(C49))
os.environ.setdefault("D220_CACHE", str(C49 / "d220"))
os.environ.setdefault("D222_CACHE", str(C49 / "d222"))
os.environ["D203_PRIOR"] = "close"
os.environ.setdefault("D203_SEED", "5249")
sys.path.insert(0, str(ROOT / "scripts/analysis"))

import numpy as np  # noqa: E402

import d203_tract_probe as d203  # noqa: E402
import d218_tract_head as d218  # noqa: E402
import d220_tract_emulator as d220  # noqa: E402

SEED = 5249
N_SPK = int(os.environ.get("D249_NSPK", 5000))
TRUNKS = ("bi1", "bi2")
JITTER, MIN_AREA = 0.10, 0.02
BAR = 3.87
LO_GAIN, A_COST = 1.0, 0.3
N_BOOT = 2000

d218.TRUNKS = {k: d218.TRUNKS[k] for k in TRUNKS}
d218.N_TRAIN = 2 * N_SPK
d220.SETS["train"] = (C49 / "train", SEED, N_SPK)
d220.SEED = SEED
d220.N_EMU = int(os.environ.get("D249_NEMU", 1_000_000))
d220.N_TEST = int(os.environ.get("D249_NTEST", 50_000))
d220.WORKERS = int(os.environ.get("D249_WORKERS", 20))
d220.TRUNKS = {k: d220.TRUNKS[k] for k in TRUNKS}
_draw_d220 = d220._draw


def _draw_mixed(rng):
    """Half D-220's own draw, half the same draw with q from the close prior (minimum area 0.02 cm^2)."""
    from voice_analyser_synth.synth import tube
    p = _draw_d220(rng)
    if rng.random() < 0.5:
        return p
    warp = np.exp(d220.COS_B @ np.array([p[f"c{k}"] for k in range(1, 5)], float))
    qd = tube.vowel_q_sampler(tube.CLOSE_VOWELS, tube.vowel_centres(float(p["Ln"])), jitter=JITTER)
    for _ in range(1000):
        q1, q2 = qd(rng)
        if tube.vowel_areas(q1, q2, tube.OMEGA * warp).min() >= MIN_AREA:
            break
    p.update(q1=float(q1), q2=float(q2))
    return p


d220._draw = _draw_mixed


def _link(src: Path, dst: Path):
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(src, dst)


def render():
    out = C49 / "train"
    if (out / "rendered").exists():
        return
    d203.N_SPK = N_SPK
    d203.render(out)
    (out / "rendered").touch()


def features():
    for tk in TRUNKS:
        for a in ("C", "U"):
            _link(ROOT / f"cache/d218/feat_eval_{tk}_{a}.npz", d218._featfile("eval", tk, a))
    d218.features()


def labels():
    _link(ROOT / "cache/d220/labels_eval.npz", d220.CACHE / "labels_eval.npz")
    d220.labels()
    lab = d220._ext(d218._labels(d218.TRAIN, d218.N_TRAIN), dict(np.load(d220.CACHE / "labels_train.npz")))
    F = lab["F"][:, :2].astype(float)
    print(f"coverage: F1 < 350 Hz {np.mean(F[:, 0] < 350):.3f}, u-like (F1 < 400, F2 < 1000) "
          f"{np.mean((F[:, 0] < 400) & (F[:, 1] < 1000)):.3f}, i-like (F1 < 350, F2 > 1900) "
          f"{np.mean((F[:, 0] < 350) & (F[:, 1] > 1900)):.3f}", flush=True)


def emudata():
    d220.emudata()


def emutrain():
    """Amendment 1: D-220's bar is reported; the gate is the emulator's median error on this entry's own training
    shapes (the ones the head's pole loss acts on), at most 3 cents per pole."""
    d220.emutrain()
    bar = json.load(open(d220.CACHE / "emu_bar.json"))
    le = dict(np.load(d220.CACHE / "labels_train.npz"))
    F = d218._labels(d218.TRAIN, d218.N_TRAIN)["F"][:, :4].astype(float)
    e = d220._cents_err(d220._emu_predict(np.stack([le[k] for k in d220.EMU_IN], 1), d220._dev()), F)
    med = [float(np.nanmedian(e[:, i])) for i in range(4)]
    p99 = [float(np.nanpercentile(e[:, i], 99)) for i in range(4)]
    gate = {"d220_bar_passes": bar["passes"], "train_median": med, "train_p99": p99, "passes": max(med) <= 3.0}
    (d220.CACHE / "emu_gate.json").write_text(json.dumps(gate, indent=1))
    print("emulator gate (amendment 1): " + json.dumps(gate), flush=True)
    if not gate["passes"] and not os.environ.get("D249_SMOKE"):
        raise SystemExit("FAILED: the retrained emulator misses amendment 1's gate")


def heads():
    import torch
    dev = d220._dev()
    out = C49 / "d222"
    out.mkdir(parents=True, exist_ok=True)
    lab = d220._ext(d218._labels(d218.TRAIN, d218.N_TRAIN), dict(np.load(d220.CACHE / "labels_train.npz")))
    tr_c, va_c = d218._split(lab)
    emu = d220.Emu(dev)
    for tk in TRUNKS:
        p = out / f"head_{tk}_LF.pt"
        if p.exists():
            continue
        Xtr, Ytr, Ftr, _ = d220._frames(d218, "train", tk, tr_c, lab)
        Xva, Yva, Fva, _ = d220._frames(d218, "train", tk, va_c, lab)
        net, mx, sx, my, sy, log = d220._fit(dev, Xtr, Ytr, Ftr, Xva, Yva, Fva, 1.0, emu)
        torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "mx": mx, "sx": sx, "my": my,
                    "sy": sy, "epochs": len(log)}, p)
        print(f"head {tk} LF: {len(log)} epochs, best val loss {min(log):.4f}", flush=True)
        del net, Xtr, Ytr, Ftr, Xva, Yva, Fva
        torch.cuda.empty_cache()


def _poles_row(p):
    try:
        return d220._poles4(d220._shape(p), d220._fmax())
    except Exception:  # noqa: BLE001
        return np.full(4, np.nan)


def synth():
    """D-203's evaluation clips (box prior, arm C): R^2 of q1, q2 and the pharynx, and the predicted shape's closed
    poles against the true ones (median |cents|), D-222's head against this entry's, per trunk."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("d222_old", ROOT / "scripts/analysis/d222_cascade_derived.py")
    out = {}
    lab_e = d220._ext(d218._labels(d218.D203, d218.N_EVAL), dict(np.load(ROOT / "cache/d220/labels_eval.npz")))
    Ftrue = d218._labels(d218.D203, d218.N_EVAL)["F"][:, :4].astype(float)
    ix = {t: i for i, t in enumerate(d220.OUT_T)}
    for name, cdir in (("D-222", ROOT / "cache/d222"), ("D-249", C49 / "d222")):
        os.environ["D222_CACHE"] = str(cdir)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        for tk in TRUNKS:
            z = np.load(d218._featfile("eval", tk, "C"))
            C = np.repeat(np.arange(len(z["off"]) - 1), np.diff(z["off"]))
            hd = m._load_head(tk, "LF", "cpu")
            raw = m._apply(*hd, z["h"].astype(np.float32), "cpu")
            ids = np.arange(len(lab_e["q1"]))
            M = np.stack([raw[C == j].mean(0) if np.any(C == j) else np.full(raw.shape[1], np.nan) for j in ids])
            r = {t: d220._r2(lab_e[t].astype(float), M[:, ix[t]]) for t in ("q1", "q2", "phar")}
            ok = np.all(np.isfinite(M), 1)
            rows = d220._params(M[ok])
            with ProcessPoolExecutor(d220.WORKERS) as ex:
                Pp = np.array(list(ex.map(_poles_row, rows, chunksize=50)))
            e = np.abs(1200 * np.log2(Pp / Ftrue[ok]))
            r.update({f"F{i + 1}_cents": float(np.nanmedian(e[:, i])) for i in range(4)})
            out[f"{name} {tk}"] = r
            print(f"{name} {tk}: " + ", ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
    os.environ["D222_CACHE"] = str(C49 / "d222")
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "synth.json").write_text(json.dumps(out, indent=1))


def _load_scores(d: Path):
    S = {}
    for f in sorted((d / "score").glob("*.json")):
        r = json.loads(f.read_text())
        S[f.stem] = r
    return S


def _pp(r, tk):
    v = [r[k]["lo"] for k in (f"{tk}_s243_PP", f"{tk}_s244_PP") if r.get(k) is not None and np.isfinite(r[k]["lo"])]
    return float(np.mean(v)) if len(v) == 2 else np.nan


def report():
    import d238_prereg as S8
    old, new = _load_scores(ROOT / "cache/d246"), _load_scores(C49 / "d246")
    files = S8._files(S8.recordings())
    keys = sorted(set(old) & set(new))
    person = np.array([files[int(k)][1] for k in keys])
    vowel = np.array([old[k]["vowel"] for k in keys])
    e1 = json.loads((REP / "e1" / "d246.json").read_text())
    rng = np.random.default_rng(249)
    L = [f"D-249: the close-vowel tract prior. E1 (D-246) rerun with the new tract heads; {len(keys)} recordings paired "
         f"with D-246's; PP seed means, harmonics below 2.5 kHz (dB).", ""]
    L.append("New E1 report: reports/analysis/d249/e1/d246.txt")
    J = {"e1": e1, "paired": {}}
    passes = True
    for tk in TRUNKS:
        a = np.array([_pp(old[k], tk) for k in keys]); b = np.array([_pp(new[k], tk) for k in keys])
        d = b - a
        row = {}
        for v in ("a", "i", "u", "all"):
            m = np.isfinite(d) & ((vowel == v) if v != "all" else True)
            up = np.unique(person[m])
            idx = {p: np.flatnonzero(m & (person == p)) for p in up}
            bs = [np.median(np.concatenate([d[idx[p]] for p in rng.choice(up, len(up))])) for _ in range(N_BOOT)]
            row[v] = (float(np.median(d[m])), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)),
                      float(np.median(a[m])), float(np.median(b[m])))
            L.append(f"{tk} {v}: PP {row[v][3]:.2f} -> {row[v][4]:.2f}; paired median change {row[v][0]:+.2f} "
                     f"[{row[v][1]:+.2f}, {row[v][2]:+.2f}] (95 % over speakers)")
        J["paired"][tk] = row
    fix = all(J["paired"][tk][v][0] <= -LO_GAIN and J["paired"][tk][v][2] < 0 for tk in TRUNKS for v in ("i", "u"))
    cost = any(J["paired"][tk]["a"][0] > A_COST for tk in TRUNKS)
    L.append(f"1. Close vowels fixed (median change <= -{LO_GAIN} dB on /i/ and /u/, both trunks, intervals below zero): {fix}")
    L.append(f"2. /a/ costs more than {A_COST} dB on either trunk: {cost}")
    ex = {tk: e1["groups"][tk]["PP_excess_over_floor"][0] for tk in TRUNKS}
    J["beyond_floor"], J["fix"], J["a_cost"] = ex, fix, cost
    L.append("3. E1 with the new heads: PP beyond the floor " + " / ".join(f"{ex[tk]:.2f}" for tk in TRUNKS)
             + f" dB (bar {BAR}); verdict: the round trip {e1['readings']['verdict']}")
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "d249.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "d249.json").write_text(json.dumps(J, indent=1, default=float), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    {"render": render, "features": features, "labels": labels, "emudata": emudata, "emutrain": emutrain,
     "heads": heads, "synth": synth, "report": report}[sys.argv[1]]()
