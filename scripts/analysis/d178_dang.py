r"""D-178: Dang, Honda & Suzuki (1994)'s measured nose in KL, on its own (D1 against D-170's A1) and with the band
levels held at A5's by a recalibrated filter (D5 against D-177's A5). See decisions.md D-178.

    python d178_dang.py render                  (CPU: D-170's clips with Dang's nose into cache/d178/D1; label check)
    python d178_dang.py calib PRIVATE_DIR       (CPU: D5's filter on D1's fitting clips, D-177's procedure; gate)
    python d178_dang.py features                (GPU, VA_DEVICE=cuda: trunk output on D1's and D5's KL clips)
    python d178_dang.py probe PRIVATE_DIR OUT_DIR   (CPU: probes, the rule; OUT_DIR gets no private values)

The nose is patched in each render worker only (voice-analyser-synth is unchanged): `branches.nasal` is still called,
so the clip's random stream is consumed as before, and its result replaced by D-174's `dang_nose` scaled to the speaker
(lengths x k, areas x k^2, sinus volume x k^3, ostium area x k^2, ostium length x k; k = tract length / Story's). The
waveguide's nasal losses and the continuous model (the murmur labels) take its per-section perimeter factor, the port
section getting the first section's.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

CACHE = Path("cache/d178")
D170 = Path("cache/d170")
PLACES = ("m", "n", "ng")
ARMS = ("D1", "D5")
MARGIN_MATTERS, MARGIN_NOT = 0.10, 0.05
GATE_BAND, GATE_LEVEL = 1.0, 0.5
# Dang, Honda & Suzuki (1994) Table II averages, as D-174 (d174_fit.py)
DANG_L, DANG_A, DANG_PF = (3.9, 4.4, 3.4), (2.0, 2.43, 1.35), (1.16, 3.65, 2.08)
DANG_SINUS = (33.0, np.pi * 0.198**2, 0.41, 6.1)  # both maxillary sinuses lumped: volume, ostium area, length, position


def _here():
    sys.path.insert(0, str(Path(__file__).resolve().parent))


def _d170():
    _here()
    import d170_murmur_probe as d

    return d


def _d176():
    _here()
    import d176_bright as d

    return d


def _d177():
    _here()
    import d177_level as d

    return d


# ----------------------------------------------------------------------------- the nose


def dang_nose(length_cm: float, dx: float):
    """D-174's `dang_nose` scaled to a speaker as `branches.nasal` scales its own."""
    from voice_analyser_synth.synth import branches as br

    k = br._size(length_cm)
    L = np.array(DANG_L) * k
    n = int(round(L.sum() / dx))
    x = (np.arange(n) + 0.5) * dx
    e = np.cumsum(L)
    h = 0.5 * k  # the 1 cm joins, scaled
    xs = [0, e[0] - h, e[0] + h, e[1] - h, e[1] + h, e[2]]
    a = np.interp(x, xs, [DANG_A[0]] * 2 + [DANG_A[1]] * 2 + [DANG_A[2]] * 2) * k * k
    pf = np.interp(x, xs, [DANG_PF[0]] * 2 + [DANG_PF[1]] * 2 + [DANG_PF[2]] * 2)
    vol, neck, neck_len, pos = DANG_SINUS
    return br.Nasal(a, dx, pf, int(np.searchsorted(x, pos * k)), vol * k**3, neck * k * k, neck_len * k)


def _pf_full(nas) -> np.ndarray:
    """Per-section perimeter factor with the port section first (it gets the first section's)."""
    pf = np.asarray(nas.perimeter_factor, float)
    return np.r_[pf[0], pf]


_PATCHED = False


def patch():
    """Dang's nose in kl_set, and per-section nasal perimeter in the waveguide and the continuous model (same
    equations as the originals). Idempotent; call in every worker."""
    global _PATCHED
    if _PATCHED:
        return
    from voice_analyser_synth.synth import branches as br
    from voice_analyser_synth.synth import kl
    from voice_analyser_synth.synth.tube import TubeShape, _radiation, chain_matrix

    nasal0 = br.nasal

    def nasal(length_cm, dx, rng=None):
        nasal0(length_cm, dx, rng)  # the draw is made, so the clip's stream is unchanged; its values are discarded
        return dang_nose(length_cm, dx)

    br.nasal = nasal  # kl_set calls branches.nasal through the module

    def _nasal_load(s, nas, port_cm2, loss):  # d174_fit.patch_branches
        k = nas.sinus_at + 1
        pfa = np.asarray(nas.perimeter_factor, float)
        pf_head = (pfa[:k] if port_cm2 is None else np.r_[pfa[0], pfa[:k]]).reshape(-1, 1)
        pf_rest = pfa[k:].reshape(-1, 1)
        head = nas.areas[:k] if port_cm2 is None else np.r_[port_cm2, nas.areas[:k]]
        first = TubeShape(head, np.full(len(head), nas.dx), pf_head)
        rest = TubeShape(nas.areas[k:], np.full(len(nas.areas) - k, nas.dx), pf_rest)
        m, r, cinv = nas.helmholtz()
        zh = loss * r + s * m + cinv / s
        one = np.ones_like(s)
        M = br._mul(br._mul(chain_matrix(s, first, loss, walls=False), (zh, 0 * s, one, zh)),
                    chain_matrix(s, rest, loss, walls=False))
        zr = loss * _radiation(s, nas.areas[-1])
        return M[2] * zr + M[3], M[0] * zr + M[1]

    def _mats(s, areas, dx, pfs, walls):
        return [chain_matrix(np.array([s]), TubeShape(np.array([a]), np.array([dx]), float(p)), walls=walls)
                for a, p in zip(areas, pfs)]

    def mode(s, oral, j, port_cm2, nas):  # branches.mode with the nose's per-section perimeter
        dx = float(oral.lengths[0])
        a = np.asarray(oral.areas, float)
        lo, p, u = br._field(br._section_mats(s, a[: j + 1], dx, oral.perimeter_factor, True), a[: j + 1], dx, 1.0 + 0j, 0j)
        if port_cm2 > 0:
            num, den = _nasal_load(np.array([s]), nas, port_cm2, 1.0)
            un = complex(num[0] / den[0] * p)
        else:
            un = 0j
        hi, _, _ = br._field(br._section_mats(s, a[j + 1:], dx, oral.perimeter_factor, True), a[j + 1:], dx, p, u - un)
        vec = np.r_[lo.ravel(), hi.ravel()]
        eo = float(np.sum(np.abs(vec) ** 2))
        en = 0.0
        if port_cm2 > 0:
            na = np.r_[port_cm2, nas.areas]
            pf = _pf_full(nas)
            m, r, cinv = nas.helmholtz()
            head = nas.sinus_at + 2
            n1, pn, qn = br._field(_mats(s, na[:head], nas.dx, pf[:head], False), na[:head], nas.dx, p, un)
            qn -= pn / (r + s * m + cinv / s)
            n2, _, _ = br._field(_mats(s, na[head:], nas.dx, pf[head:], False), na[head:], nas.dx, pn, qn)
            en = float(np.sum(np.abs(n1) ** 2) + np.sum(np.abs(n2) ** 2))
        return eo / (eo + en), vec

    br._nasal_load = _nasal_load
    br.mode = mode

    nargs0 = kl._nasal_args

    def _nasal_args(nas, nj, port_cm2, n_ctrl, oversample):
        if nas is None or not np.ndim(nas.perimeter_factor):
            return nargs0(nas, nj, port_cm2, n_ctrl, oversample)
        dx = kl.section_length(oversample)
        if abs(nas.dx - dx) > 1e-9:
            raise ValueError("nasal sections must be the waveguide's")
        port = np.broadcast_to(np.asarray(port_cm2, float), (n_ctrl,))
        n_areas = np.concatenate([np.maximum(port, 0.0)[:, None], np.broadcast_to(nas.areas, (n_ctrl, len(nas.areas)))], 1)
        eps = kl._loss_eps(np.maximum(n_areas, 1e-3), _pf_full(nas)[None, :], dx)
        g, z, _ = kl._loss_filters(eps, oversample)
        n_lip = np.broadcast_to(np.array(kl._lip_filter(nas.areas[-1], kl.FS * oversample)), (n_ctrl, 3)).copy()
        m, r, cinv = nas.helmholtz()
        return int(nj), n_areas, g, z, n_lip, np.array([nas.sinus_at + 1.0, m, r, cinv])

    kl._nasal_args = _nasal_args
    _PATCHED = True


# ----------------------------------------------------------------------------- render (CPU)


def _clip(args):
    from dataclasses import replace

    patch()
    from voice_analyser_synth.synth import kl_set

    d = _d170()
    split, i = args
    place = PLACES[i % 3]
    cfg = replace(kl_set.KLSetConfig(), p_murmur_target=0.5, murmur_places=(place,))
    c = kl_set.generate(i, cfg, seed=d.SEEDS[split])
    L = c.labels
    n = len(L["t"])
    closure = L.get("closure", np.zeros(n, bool)).astype(bool)
    port = np.asarray(L.get("port_cm2", np.zeros(n)), np.float32)
    pole = np.full((n, 2), np.nan, np.float32)
    if "murmur_poles" in L:
        pole[:, 0], pole[:, 1] = L["murmur_poles"][:, 0], L["murmur_bandwidths"][:, 0]
    return c.audio.astype(np.float32), L["voiced"].astype(bool), closure, port, PLACES.index(place), pole


def render():
    from concurrent.futures import ProcessPoolExecutor

    d = _d170()
    out_dir = CACHE / "D1"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, n in d.N_CLIPS.items():
        out = out_dir / f"kl_{split}.npz"
        if out.exists():
            continue
        with ProcessPoolExecutor(int(os.environ.get("D178_WORKERS", "12"))) as ex:
            res = list(ex.map(_clip, [(split, i) for i in range(n)], chunksize=2))
        np.savez(out, audio=np.concatenate([r[0] for r in res]), a_off=np.cumsum([0] + [len(r[0]) for r in res]),
                 voiced=np.concatenate([r[1] for r in res]), closure=np.concatenate([r[2] for r in res]),
                 port=np.concatenate([r[3] for r in res]), f_off=np.cumsum([0] + [len(r[1]) for r in res]),
                 place=np.array([r[4] for r in res]), pole=np.concatenate([r[5] for r in res]))
        print(f"render {split}: {n} clips", flush=True)
    if not check_labels():
        sys.exit(1)


def check_labels() -> bool:
    """D1's voicing, closure and port labels against D-170's, frame for frame (and the clip layout)."""
    ok = True
    for split in ("train", "val"):
        a, b = np.load(D170 / f"kl_{split}.npz"), np.load(CACHE / "D1" / f"kl_{split}.npz")
        for k in ("a_off", "f_off", "place", "voiced", "closure", "port"):
            same = a[k].shape == b[k].shape and bool(np.array_equal(a[k], b[k]))
            ok &= same
            print(f"label check {split} {k}: {'identical' if same else 'DIFFERENT'}", flush=True)
    print("label check:", "passed" if ok else "FAILED", flush=True)
    return ok


# ----------------------------------------------------------------------------- D5's filter (CPU)


def calib(priv: Path):
    """D-176's band-shape calibration (Fujimura's targets; one step, one refinement) on D1's fitting clips, then
    D-177's A5 level step (the constant moved to the private target; one step, one refinement); filter both splits;
    gate: Fujimura's bands within 1 dB and the level within 0.5 dB of the target, per place, on the fitting clips."""
    import shutil

    d6, d7 = _d176(), _d177()
    fs = d6._fstft()
    tgt = json.loads((priv / "target.json").read_text(encoding="utf-8"))["target"]
    src = CACHE / "D1"
    z = dict(np.load(src / "kl_train.npz"))
    m0 = d6.measure(z)
    g = {p: dict(g=[t - m for t, m in zip(d6.TARGET[p], m0[p]["bands"])], const=0.0) for p in PLACES}
    z["f"] = d6._filter_all(z, g)
    m1 = d6.measure(z, "f")
    g = {p: dict(g=[gg + t - m for gg, t, m in zip(g[p]["g"], d6.TARGET[p], m1[p]["bands"])], const=0.0) for p in PLACES}
    log = {"D1_fujimura": m0, "step1": m1}
    for step in range(2):
        z["f"] = d7.filter_all(z, {p: d6.gain_db(fs, g[p]["g"], g[p]["const"]) for p in PLACES})
        m = d7.measure170(z, "f")
        log[f"level_step{step}"] = m
        for p in PLACES:
            g[p]["const"] += tgt[p]["level"] - m[p]["level"]
    (priv / "d178_gains.json").write_text(json.dumps(dict(gains=g, log=log), indent=1), encoding="utf-8")
    out = CACHE / "D5"
    out.mkdir(parents=True, exist_ok=True)
    curves = {p: d6.gain_db(fs, g[p]["g"], g[p]["const"]) for p in PLACES}
    for split in ("train", "val"):
        zz = dict(np.load(src / f"kl_{split}.npz"))
        zz["audio"] = d7.filter_all(zz, curves)
        np.savez(out / f"kl_{split}.npz", **zz)
        if split == "train":
            m170, mf = d7.measure170(zz), d6.measure(zz)
    for arm in ARMS:
        if not (CACHE / arm / "cv_labels.json").exists():
            shutil.copy(D170 / "cv_labels.json", CACHE / arm / "cv_labels.json")
    ok = {}
    for p in PLACES:
        lev_ok = abs(m170[p]["level"] - tgt[p]["level"]) <= GATE_LEVEL
        band_ok = bool(np.all(np.abs(np.array(mf[p]["bands"]) - np.array(d6.TARGET[p])) <= GATE_BAND))
        ok[p] = bool(lev_ok and band_ok)
    gate = dict(passed=all(ok.values()), per_place=ok, m170=m170, fujimura=mf)
    (priv / "d178_gate.json").write_text(json.dumps(gate, indent=1), encoding="utf-8")
    print(f"D5: gate {'passed' if gate['passed'] else 'FAILED'} " + " ".join(f"/{p}/ {'ok' if v else 'fail'}" for p, v in ok.items()))
    if not gate["passed"]:
        sys.exit(1)


# ----------------------------------------------------------------------------- GPU and probes


def features():
    d = _d176()
    for arm in ARMS:
        d.CACHE = CACHE / arm
        d.features()


def _measures() -> dict:
    """Reported, deciding nothing (KL only, no private values): D-170's level and four bands and Fujimura's bands on
    A1's and D1's fitting clips (KL against KL's own vowels), and D1's lowest murmur pole from its labels."""
    d6, d7 = _d176(), _d177()
    out = {}
    for arm, path in (("A1", D170 / "kl_train.npz"), ("D1", CACHE / "D1" / "kl_train.npz")):
        z = dict(np.load(path))
        out[arm] = dict(d170=d7.measure170(z), fujimura=d6.measure(z))
    z = np.load(CACHE / "D1" / "kl_train.npz")
    pole = {}
    for p in PLACES:
        clip = np.repeat(np.arange(len(z["f_off"]) - 1), np.diff(z["f_off"]))
        sel = z["closure"] & (z["place"][clip] == PLACES.index(p)) & np.isfinite(z["pole"][:, 0])
        pole[p] = dict(f_hz=float(np.median(z["pole"][sel, 0])), b_hz=float(np.median(z["pole"][sel, 1])), n=int(sel.sum()))
    out["D1"]["lowest_pole"] = pole
    return out


def probe(priv: Path, out_dir: Path):
    d0 = _d170()
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"A1": json.loads(Path("reports/analysis/d170/d170.json").read_text(encoding="utf-8")),
           "A5": json.loads(Path("reports/analysis/d177/d177_a5_probe.json").read_text(encoding="utf-8"))}
    for arm in ARMS:
        js = out_dir / f"d178_{arm.lower()}_probe.json"
        if not js.exists():
            d0.CACHE = CACHE / arm
            tmp = out_dir / "_probe"
            d0.probe(tmp)
            (tmp / "d170.txt").replace(out_dir / f"d178_{arm.lower()}_probe.txt")
            (tmp / "d170.json").replace(js)
            tmp.rmdir()
        res[arm] = json.loads(js.read_text(encoding="utf-8"))
    gate = json.loads((priv / "d178_gate.json").read_text(encoding="utf-8"))
    M = d0.MODELS
    t = {a: [res[a][m]["trunk"]["transfer_auc"] for m in M] for a in res}

    def rule(new, old, yes):
        dv = [x - y for x, y in zip(t[new], t[old])]
        v = yes if all(x >= MARGIN_MATTERS for x in dv) else "it doesn't" if all(x < MARGIN_NOT for x in dv) else "unclear"
        return dv, v

    d_nose, v_nose = rule("D1", "A1", "Dang's nose helps")
    d_struct, v_struct = rule("D5", "A5", "the resonance structure matters")
    ms = _measures()
    lines = ["D-178: transfer AUC (trunk, KL-fitted probe on Common Voice), per seed " + " / ".join(M),
             f"Label check: passed (render step); D5 gate (fitting clips; values private): {'passed' if gate['passed'] else 'FAILED'}"]
    for a in ("A1", "D1", "A5", "D5"):
        r = [res[a][m]["trunk"] for m in M]
        lines.append(f"  {a}: " + " / ".join(f"{x['transfer_auc']:.3f} [{x['transfer_ci'][0]:.3f}, {x['transfer_ci'][1]:.3f}]" for x in r)
                     + "; KL held-out " + " / ".join(f"{x['kl_auc']:.3f}" for x in r)
                     + "; input transfer " + " / ".join(f"{res[a][m]['input']['transfer_auc']:.3f}" for m in M))
    lines.append(f"Dang's nose (D1 - A1): {', '.join(f'{x:+.3f}' for x in d_nose)} -> {v_nose}")
    lines.append(f"Resonance structure (D5 - A5): {', '.join(f'{x:+.3f}' for x in d_struct)} -> {v_struct}")
    for a in ("D1", "D5"):
        q2 = "yes" if all(x >= 0.85 for x in t[a]) else "no" if all(x < 0.70 for x in t[a]) else "partly"
        lines.append(f"D-170's Q2 on {a} (reported): {q2}; {a} - A1: " + ", ".join(f"{x - y:+.3f}" for x, y in zip(t[a], t['A1'])))
    for p in PLACES:
        lp = ms["D1"]["lowest_pole"][p]
        lines.append(f"/{p}/ (fitting clips; reported): D-170 level and bands A1 {ms['A1']['d170'][p]['level']:+.1f} "
                     f"{np.round(ms['A1']['d170'][p]['bands'], 1).tolist()} -> D1 {ms['D1']['d170'][p]['level']:+.1f} "
                     f"{np.round(ms['D1']['d170'][p]['bands'], 1).tolist()}; Fujimura's bands A1 "
                     f"{np.round(ms['A1']['fujimura'][p]['bands'], 1).tolist()} -> D1 {np.round(ms['D1']['fujimura'][p]['bands'], 1).tolist()}; "
                     f"D1's lowest murmur pole {lp['f_hz']:.0f} Hz (bandwidth {lp['b_hz']:.0f}; {lp['n']} frames)")
    print("\n".join(lines))
    (out_dir / "d178.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "d178.json").write_text(json.dumps(dict(transfer=t, nose=dict(diff=d_nose, verdict=v_nose),
                                                       structure=dict(diff=d_struct, verdict=v_struct),
                                                       gate=gate["passed"], measures=ms), indent=1), encoding="utf-8")


def reverse(out_dir: Path, arms=ARMS, cache: Path = CACHE, prefix: str = "d178"):
    """Reported, deciding nothing (registered, added after the run since D-170's probe has no such output): reverse
    transfer as D-176 computes it, a Common Voice probe (the arm's own C) scored on the arm's KL held-out frames."""
    d = _d170()
    lines = [f"{prefix.upper().replace('D', 'D-', 1)}: reverse transfer (CV-fitted trunk probe on each arm's KL held-out frames), per seed "
             + " / ".join(d.MODELS)]
    res = {}
    for arm in arms:
        d.CACHE = cache / arm
        pj = json.loads((out_dir / f"{prefix}_{arm.lower()}_probe.json").read_text(encoding="utf-8"))
        tr_va = d._kl_frames("val")
        cv = json.loads((cache / arm / "cv_labels.json").read_text(encoding="utf-8"))
        cls = np.concatenate([np.array(r["cls"], int) for r in cv])
        spk = np.concatenate([[r["speaker"]] * len(r["frames"]) for r in cv])
        res[arm] = []
        for name in d.MODELS:
            F = np.load(cache / arm / f"feat_{name}.npz")
            Xcv, Xva = F["cv_h"].astype(np.float32), F["kl_val_h"].astype(np.float32)
            ok = np.isfinite(Xcv).all(1) & (F["cv_vp"] > 0.5) & np.isin(cls, (0, 1))
            idx = np.sort(np.random.default_rng(5).choice(np.flatnonzero(ok), min(80000, int(ok.sum())), replace=False))
            m, _ = d._fit(Xcv[idx], (cls[idx] == 1).astype(int), spk[idx], Cs=(pj[name]["trunk"]["C"],))
            okv = tr_va["use"] & np.isfinite(Xva).all(1)
            res[arm].append(float(d._auc(tr_va["y"][okv], m.decision_function(Xva[okv]))))
        lines.append(f"  {arm}: " + " / ".join(f"{x:.3f}" for x in res[arm]))
    print("\n".join(lines))
    (out_dir / f"{prefix}_reverse.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / f"{prefix}_reverse.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "reverse":
        reverse(Path(sys.argv[2]))
        sys.exit(0)
    if cmd == "render":
        render()
    elif cmd == "calib":
        calib(Path(sys.argv[2]))
    elif cmd == "features":
        features()
    elif cmd == "probe":
        probe(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        print(__doc__)
        sys.exit(2)
