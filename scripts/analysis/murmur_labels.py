r"""Mechanics check, no model (docs/considering.md, 2026-12-02): are nasal-murmur labels well posed in the continuous tube
model that `voice_analyser_synth.synth.branches` labels nasalised vowels with?

A murmur: glottis closed (labels' convention), the pharynx up to the velopharyngeal port, the nose open to the nostrils,
and the oral tract closed at a place (/m/ lips, /n/ about 2 cm behind them, /ŋ/ about 2 cm in front of the port; scaled
with the tract), so the oral cavity is a side branch ending in a rigid wall. For each speaker, context vowel, place and
port opening it reports:
- the nostril output's zeros: where the oral side branch's input impedance vanishes (A of its chain matrix), and the
  sinus resonator's;
- the coupled system's poles, each one's share of energy in the oral tract, and a label by mode shape against the oral
  tract's own modes with the port closed (`branches.branched_poles`' rule: MAC x oral share, Hungarian, the same
  thresholds for "mixed");
- for each zero, the nearest pole and whether it is a clear partner.

    python murmur_labels.py run OUT_JSON [N_SPEAKERS]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

F_MAX = 5000.0
LENGTHS = (12.95, 14.5, 15.6, 17.46)
CONTEXTS = ("A", "i", "u")
PORTS = (0.2, 0.8)  # cm^2
PLACES = ("m", "n", "ŋ")
FRONT_CM = 2.0  # /n/: closure this far behind the lips at Story's size; /ŋ/: this far in front of the port
CLEAR_CENTS = 300.0
MIN_POLE_HZ = 100.0  # the closed tract's wall mode (~20-40 Hz) is real but far below any f0


def _uniform(shape, n):
    """Resample a TubeShape onto n equal sections (the continuous labels assume them)."""
    from voice_analyser_synth.synth.tube import TubeShape

    edges = np.r_[0.0, np.cumsum(shape.lengths)]
    mids = 0.5 * (edges[1:] + edges[:-1])
    L = edges[-1]
    x = (np.arange(n) + 0.5) * L / n
    return TubeShape(np.interp(x, mids, shape.areas), np.full(n, L / n), shape.perimeter_factor)


def _roots(fun, f_max=F_MAX, bws=(60.0, 200.0, 500.0)):
    """Complex roots of fun below f_max: minima of |fun| along lines of fixed bandwidth, refined by Newton."""
    from voice_analyser_synth.synth.branches import _newton

    f = np.arange(30.0, f_max + 400.0, 2.0)
    out: list[complex] = []
    for b in bws:
        z = -np.pi * b + 2j * np.pi * f
        q = np.abs(fun(z))
        idx = np.nonzero((q[1:-1] < q[:-2]) & (q[1:-1] < q[2:]))[0] + 1
        for s0 in z[idx]:
            try:
                r = _newton(fun, np.array([s0]), 1e-4)[0]
            except (RuntimeError, FloatingPointError, ZeroDivisionError):
                continue
            if np.isfinite(r) and r.real < 0 and 20.0 < r.imag / (2 * np.pi) <= f_max and all(abs(r - o) > 2 * np.pi * 1.0 for o in out):
                out.append(complex(r))
    return np.array(sorted(out, key=lambda r: r.imag), complex)


def murmur(oral, j, k, port, nas):
    """(poles, zeros, labels) of a murmur closed after oral section k (k >= j + 1)."""
    from scipy.optimize import linear_sum_assignment

    from voice_analyser_synth.synth.branches import ORAL_CLEAR, LABEL_MARGIN, SHAPE_CLEAR, _nasal_load, mode
    from voice_analyser_synth.synth.tube import TubeShape, chain_matrix

    tr = TubeShape(oral.areas[: k + 1], oral.lengths[: k + 1], oral.perimeter_factor)
    lo = TubeShape(tr.areas[: j + 1], tr.lengths[: j + 1], tr.perimeter_factor)
    hi = TubeShape(tr.areas[j + 1:], tr.lengths[j + 1:], tr.perimeter_factor)

    def char(s):
        Cl, Dl = chain_matrix(s, lo)[2:]
        Ah, _, Ch, _ = chain_matrix(s, hi)
        num, den = _nasal_load(s, nas, port, 1.0)
        return Cl * Ah + Dl * (Ch + num / den * Ah)

    poles = _roots(char)
    poles = poles[poles.imag / (2 * np.pi) >= MIN_POLE_HZ]
    zeros = _roots(lambda s: chain_matrix(s, hi)[0])
    m, r, cinv = nas.helmholtz()
    sz = np.roots([m, r, cinv])
    sz = sz[sz.imag > 0]
    ref = _roots(lambda s: chain_matrix(s, tr)[2])  # the closed oral tract's own modes, port closed
    ref = ref[ref.imag / (2 * np.pi) >= MIN_POLE_HZ]
    # labels by mode shape, as branched_poles
    rv = [mode(z, tr, j, 0.0, nas)[1] for z in ref]
    md = [mode(z, tr, j, port, nas) for z in poles]
    phi = np.array([x[0] for x in md])
    mac = np.array([[abs(np.vdot(a, x[1])) ** 2 / (np.vdot(a, a).real * np.vdot(x[1], x[1]).real) for x in md] for a in rv])
    lab = {}
    if len(ref) and len(poles):
        score = mac * phi[None, :]
        rows, cols = linear_sum_assignment(-score)
        for i, c in zip(rows, cols):
            runner = np.max(np.delete(score[i], c)) if len(poles) > 1 else 0.0
            lab[int(c)] = dict(ref_hz=float(ref[i].imag / (2 * np.pi)),
                               mixed=bool(phi[c] < ORAL_CLEAR or mac[i, c] < SHAPE_CLEAR or score[i, c] - runner < LABEL_MARGIN))
    return poles, zeros, sz, phi, lab


def _pairs(poles, zeros):
    """Per zero: nearest pole (cents), second nearest (cents), that pole's index."""
    out = []
    fp = poles.imag / (2 * np.pi)
    for z in zeros:
        c = np.abs(1200 * np.log2(fp / (z.imag / (2 * np.pi))))
        o = np.argsort(c)
        out.append((float(c[o[0]]), float(c[o[1]]) if len(o) > 1 else np.inf, int(o[0])))
    return out


def run(out_json: Path, n_spk: int) -> None:
    from voice_analyser_synth.synth import branches, tube

    rows = []
    for L in LENGTHS:
        rng = np.random.default_rng(int(L * 100))
        cen = tube.vowel_centres(L)
        for sp in range(n_spk):
            spk = tube.sample_speaker(rng, L)
            nas_seed = int(rng.integers(1 << 30))
            for ctx in CONTEXTS:
                q1, q2 = cen[ctx]
                sh = tube.build_shape(q1, q2, L, pharynx_ratio=spk.pharynx_ratio, area_scale=spk.area_scale,
                                      omega_warp=spk.omega_warp, perimeter_factor=spk.perimeter_factor)
                port_cm = branches.port_position_cm(sh)
                oral = _uniform(sh, tube.N_SECTIONS)
                dx = float(oral.lengths[0])
                nas = branches.nasal(L, dx, np.random.default_rng(nas_seed))
                j = branches.port_junction(port_cm, tube.N_SECTIONS, dx)
                rel = L / tube.STORY_LENGTH_CM
                ks = {"m": tube.N_SECTIONS - 1,
                      "n": tube.N_SECTIONS - 1 - max(1, round(FRONT_CM * rel / dx)),
                      "ŋ": j + max(1, round(FRONT_CM * rel / dx))}
                for port in PORTS:  # baseline: the same tract with the lips open (a nasalised vowel), branched_poles itself
                    try:
                        F, _, _, _, mx = branches.branched_poles(oral, j, port, nas)
                        rows.append(dict(L=L, spk=sp, ctx=ctx, place="open", port=port, open_mixed=mx[F < 4000].tolist()))
                    except Exception as e:  # noqa: BLE001
                        rows.append(dict(L=L, spk=sp, ctx=ctx, place="open", port=port, error=repr(e)))
                for place, k in ks.items():
                    for port in PORTS:
                        try:
                            P, Z, SZ, phi, lab = murmur(oral, j, k, port, nas)
                        except Exception as e:  # noqa: BLE001 - a mechanics check: count failures, keep going
                            rows.append(dict(L=L, spk=sp, ctx=ctx, place=place, port=port, error=repr(e)))
                            continue
                        fp = P.imag / (2 * np.pi)
                        rows.append(dict(
                            L=L, spk=sp, ctx=ctx, place=place, port=port, side_cm=float(np.sum(oral.lengths[j + 1: k + 1])),
                            poles_hz=fp.tolist(), poles_bw=(-P.real / np.pi).tolist(), oral_share=phi.tolist(),
                            labels={str(c): v for c, v in lab.items()},
                            zeros_hz=(Z.imag / (2 * np.pi)).tolist(), zeros_bw=(-Z.real / np.pi).tolist(),
                            sinus_zero_hz=(SZ.imag / (2 * np.pi)).tolist(),
                            pairs=_pairs(P, Z) if len(P) else []))
        print(L, "done", flush=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    report(rows)


def report(rows) -> None:
    ok = [r for r in rows if "error" not in r]
    print(f"{len(rows)} configurations, {len(rows) - len(ok)} failed")
    om = [m for r in ok if r["place"] == "open" for m in r["open_mixed"]]
    print(f"== lips open (nasalised vowel, branched_poles): oral labels below 4 kHz {len(om)}, mixed {np.mean(om):.0%}")
    for port in PORTS:
        om = [m for r in ok if r["place"] == "open" and r["port"] == port for m in r["open_mixed"]]
        print(f"     port {port} cm2: mixed {np.mean(om):.0%}")
    for place in PLACES:
        R = [r for r in ok if r["place"] == place]
        z1 = [r["zeros_hz"][0] for r in R if r["zeros_hz"]]
        p1 = [r["poles_hz"][0] for r in R if r["poles_hz"]]
        sh1 = [r["oral_share"][0] for r in R if r["oral_share"]]
        npol = [sum(f < 4000 for f in r["poles_hz"]) for r in R]
        side = [r["side_cm"] for r in R]
        print(f"== /{place}/ ({len(R)}): side branch {np.median(side):.1f} cm [{min(side):.1f}-{max(side):.1f}]")
        if z1:
            print(f"   first oral zero median {np.median(z1):.0f} Hz [5-95 % {np.percentile(z1, 5):.0f}-{np.percentile(z1, 95):.0f}]"
                  f"; none below {F_MAX:.0f} Hz in {sum(not r['zeros_hz'] for r in R)}")
        for L in LENGTHS:
            zz = [r["zeros_hz"][0] for r in R if r["L"] == L and r["zeros_hz"]]
            if zz:
                print(f"     L {L:5.2f}: first zero median {np.median(zz):.0f} Hz")
        print(f"   lowest pole median {np.median(p1):.0f} Hz [5-95 % {np.percentile(p1, 5):.0f}-{np.percentile(p1, 95):.0f}], "
              f"its oral share median {np.median(sh1):.2f}; poles below 4 kHz median {np.median(npol):.0f}")
        sz = [r["sinus_zero_hz"][0] for r in R if r["sinus_zero_hz"]]
        print(f"   sinus zero median {np.median(sz):.0f} Hz")
        for port in PORTS:
            labs = [v for r in R if r["port"] == port for c, v in r["labels"].items() if r["poles_hz"][int(c)] < 4000]
            print(f"   port {port} cm2: oral labels below 4 kHz {len(labs)}, mixed {np.mean([v['mixed'] for v in labs]):.0%}")
        prs = [p for r in R for p, z in zip(r["pairs"], r["zeros_hz"]) if z < 4000]
        if prs:
            near = np.array([p[0] for p in prs])
            second = np.array([p[1] for p in prs])
            clear = (near < CLEAR_CENTS) & (second > 2 * near)
            print(f"   zeros below 4 kHz {len(prs)}: nearest pole median {np.median(near):.0f} c, second {np.median(second):.0f} c; "
                  f"clear partner (< {CLEAR_CENTS:.0f} c, the next at least twice as far) {clear.mean():.0%}")
            part = [r["oral_share"][p[2]] for r in R for p, z in zip(r["pairs"], r["zeros_hz"]) if z < 4000]
            print(f"   partner pole's oral share median {np.median(part):.2f}; partner labelled oral (clear) "
                  f"{np.mean([str(p[2]) in r['labels'] and not r['labels'][str(p[2])]['mixed'] for r in R for p, z in zip(r['pairs'], r['zeros_hz']) if z < 4000]):.0%}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.argv[1] == "run":
        run(Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 6)
    elif sys.argv[1] == "report":
        report(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")))
    else:
        raise SystemExit(__doc__)
