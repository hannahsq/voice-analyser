r"""D-169's checks C3 and C4: nasal murmurs in the KL waveguide (`voice_analyser_synth.synth.murmur`, `kl`, `kl_set`).

C3, the places stay apart across speakers (no audio): N murmur targets per place with `kl_set`'s distributions (the
sampler's length draws, `tube.sample_speaker`, larynx and lip changes with chance 0.3 each, the context vowel as
`tube.sample_target` draws it with `kl_set`'s default (uniform over Story's q box, open tracts only; amendment 2), w and
port area as `kl_set`, the speaker's port position and nose), labelled with `kl.frame_murmurs`. Measure: the first
zero below 7.5 kHz, length-normalised (Hz x L / 17.46 cm); no zero ranks above every value. Pass: medians ordered
/m/ < /n/ < /ŋ/, /m/'s 95th percentile below /n/'s 5th, /n/'s 95th below /ŋ/'s 5th, label failures at most 1 %.
The same with conversational context vowels is reported, deciding nothing.

C4, clips render: 20 KL clips at p_murmur_target 0.5: finite audio; on every closed frame `formants` NaN with
`formants_mixed` True and at least 3 finite murmur poles; murmur labels NaN on every open frame.

    python d169_murmur_check.py OUT_DIR [N_PER_PLACE] [N_CLIPS]
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

FUJIMURA = {"m": (750, 1250), "n": (1450, 2200), "ng": (3000, None)}  # as usually cited, Hz
NONE_SENTINEL = 1e9  # no zero below the label band: ranks above every value
SEED = 169


def _target(place: str, i: int, conversational: bool):
    from voice_analyser_synth.synth import branches, kl, kl_set, murmur, sampler, tube

    cfg = kl_set.KLSetConfig()
    sc = cfg.synth
    pi = murmur.PLACES.index(place)
    v = sampler._voice_and_length(i, sc, SEED * 10 + pi)
    L = v.length
    rng = np.random.default_rng([SEED, pi, i, int(conversational)])
    spk = tube.sample_speaker(rng, L)
    rel = L / tube.STORY_LENGTH_CM
    pg = float(rng.uniform(*tube.PG_RANGE) * rel) if rng.random() < cfg.p_larynx else 0.0
    pm = float(rng.uniform(*tube.PM_RANGE) * rel) if rng.random() < cfg.p_lips else 0.0
    q_draw = tube.vowel_q_sampler(tube.CONVERSATIONAL_VOWELS, tube.vowel_centres(L)) if conversational else None
    for _ in range(100):  # as tube.sample_target: open tracts only
        q = q_draw(rng) if q_draw else (rng.uniform(*tube.Q1_RANGE), rng.uniform(*tube.Q2_RANGE))
        if tube.vowel_areas(*q, tube.OMEGA * spk.omega_warp).min() >= 0.1:
            break
    w = float(rng.uniform(0.0, murmur.CONTEXT_MAX[place]))
    port = float(np.exp(rng.uniform(*np.log(cfg.murmur_port_cm2))))
    shape = murmur.murmur_shape(place, spk, q, w, pg, pm)
    dx = kl.section_length(cfg.oversample)
    nas = branches.nasal(L, dx, rng)
    pc = branches.port_position_cm(shape, rng)
    row = dict(place=place, i=i, L=L, w=w, port=port, q=[float(q[0]), float(q[1])], pg=pg, pm=pm)
    try:
        (mu,) = kl.frame_murmurs([shape], cfg.oversample, nasal=nas, port_cm=pc, port_cm2=port)
    except Exception as e:  # noqa: BLE001 - counted as a label failure
        return row | dict(error=repr(e))
    return row | dict(poles=mu.F.tolist(), bws=mu.B.tolist(), share=mu.oral_share.tolist(), zeros=mu.zeros_F.tolist(),
                      zero_bws=mu.zeros_B.tolist(), partner=mu.partner.tolist(), clear=mu.partner_clear.tolist(),
                      sinus=mu.sinus_F)


def _first_zero_norm(r) -> float:
    return r["zeros"][0] * r["L"] / 17.46 if r["zeros"] else NONE_SENTINEL


def _pct(x, q) -> str:
    v = float(np.percentile(x, q))
    return "none below 7.5 kHz" if v >= NONE_SENTINEL / 2 else f"{v:.0f}"


def c3(rows: list[dict], lines: list[str], deciding: bool) -> bool:
    ok = [r for r in rows if "error" not in r]
    fail = (len(rows) - len(ok)) / len(rows)
    z = {p: np.array([_first_zero_norm(r) for r in ok if r["place"] == p]) for p in ("m", "n", "ng")}
    med = {p: float(np.median(z[p])) for p in z}
    p5 = {p: float(np.percentile(z[p], 5)) for p in z}
    p95 = {p: float(np.percentile(z[p], 95)) for p in z}
    ordered = med["m"] < med["n"] < med["ng"]
    sep_mn, sep_nng = p95["m"] < p5["n"], p95["n"] < p5["ng"]
    passed = ordered and sep_mn and sep_nng and fail <= 0.01
    lines.append(f"label failures {len(rows) - len(ok)} of {len(rows)} ({fail:.1%})")
    for p in z:
        lines.append(f"  /{p}/ first zero x L/17.46: median {_pct(z[p], 50)}, 5-95 % {_pct(z[p], 5)}-{_pct(z[p], 95)} Hz; "
                     f"none below 7.5 kHz {np.mean(z[p] >= NONE_SENTINEL / 2):.0%}")
    lines.append(f"  medians ordered {ordered}; /m/ 95th < /n/ 5th {sep_mn}; /n/ 95th < /ŋ/ 5th {sep_nng}"
                 + (f" -> C3 {'PASS' if passed else 'FAIL'}" if deciding else " (deciding nothing)"))
    # reported
    for p in z:
        R = [r for r in ok if r["place"] == p]
        lo, hi = FUJIMURA[p]
        raw = np.array([r["zeros"][0] if r["zeros"] else np.nan for r in R])
        for name, sel in (("L < 14", lambda r: r["L"] < 14), ("14-16", lambda r: 14 <= r["L"] < 16), ("L >= 16", lambda r: r["L"] >= 16)):
            x = np.array([r["zeros"][0] for r in R if sel(r) and r["zeros"]])
            n = sum(sel(r) for r in R)
            if n:
                inside = np.mean((x >= lo) & ((x <= hi) if hi else True)) * len(x) / n if len(x) else 0.0
                lines.append(f"    {name:7s} ({n:3d}): raw first zero median {np.median(x) if len(x) else float('nan'):.0f} Hz, "
                             f"inside Fujimura's {lo}-{hi or ''} Hz {inside:.0%}")
        zz = [(zf, r["partner"][k], r["clear"][k], r["share"][r["partner"][k]]) for r in R
              for k, zf in enumerate(r["zeros"]) if zf < 4000 and r["partner"][k] >= 0]
        if zz:
            lines.append(f"    zeros below 4 kHz {len(zz)}: clear partner {np.mean([c for _, _, c, _ in zz]):.0%}, "
                         f"partner's oral share median {np.median([s for *_, s in zz]):.2f}")
        npol = [sum(f < 4000 for f in r["poles"]) for r in R]
        p1 = [r["poles"][0] for r in R if r["poles"]]
        s1 = [r["share"][0] for r in R if r["share"]]
        lines.append(f"    poles below 4 kHz median {np.median(npol):.0f}; lowest pole median {np.median(p1):.0f} Hz, "
                     f"its oral share {np.median(s1):.2f}; raw zero nan-median {np.nanmedian(raw):.0f} Hz")
    return passed


def c4(n_clips: int, lines: list[str]) -> tuple[bool, list[dict]]:
    from voice_analyser_synth.synth import kl_set

    cfg = replace(kl_set.KLSetConfig(), p_murmur_target=0.5)
    out, passed = [], True
    for i in range(n_clips):
        t0 = time.time()
        c = kl_set.generate(i, cfg, seed=SEED)
        dt = time.time() - t0
        L = c.labels
        cl = L["closure"]
        checks = dict(
            finite=bool(np.isfinite(c.audio).all()),
            formants_masked=bool(np.all(np.isnan(L["formants"][cl])) and np.all(L["formants_mixed"][cl])),
            poles_on_closed=bool(np.all(np.sum(np.isfinite(L["murmur_poles"][cl]), 1) >= 3)),
            nan_on_open=bool(np.all(np.isnan(L["murmur_poles"][~cl])) and np.all(np.isnan(L["murmur_zeros"][~cl]))),
        )
        passed &= all(checks.values())
        out.append(dict(i=i, seconds=dt, duration_s=c.meta["duration_s"], frames=int(len(cl)), closed=int(cl.sum()),
                        murmurs=[m["place"] for m in c.meta["kl"].get("murmurs", [])], **checks))
    closed = sum(r["closed"] for r in out) / sum(r["frames"] for r in out)
    rt = sum(r["seconds"] for r in out) / sum(r["duration_s"] for r in out)
    places = [p for r in out for p in r["murmurs"]]
    lines.append(f"C4: {n_clips} clips, closed frames {closed:.0%}, murmur targets {len(places)} "
                 f"(m {places.count('m')}, n {places.count('n')}, ng {places.count('ng')}), {rt:.1f} s per s of audio; "
                 f"failed checks: {[(r['i'], k) for r in out for k in ('finite', 'formants_masked', 'poles_on_closed', 'nan_on_open') if not r[k]]}"
                 f" -> C4 {'PASS' if passed else 'FAIL'}")
    return passed, out


def main(out_dir: Path, n: int, n_clips: int) -> None:
    from voice_analyser_synth.synth import murmur

    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"D-169 checks C3 (N {n} per place) and C4 ({n_clips} clips)"]
    res = {}
    for conv in (False, True):
        rows = [_target(p, i, conv) for p in murmur.PLACES for i in range(n)]
        res["c3_conversational" if conv else "c3"] = rows
        lines.append("C3, context vowel " + ("conversational (reported)" if conv else "as kl_set (box; deciding)") + ":")
        ok = c3(rows, lines, deciding=not conv)
        if not conv:
            res["c3_pass"] = ok
        print("\n".join(lines), flush=True)
    ok4, clips = c4(n_clips, lines)
    res["c4"], res["c4_pass"] = clips, ok4
    print(lines[-1], flush=True)
    (out_dir / "d169_murmur_check.json").write_text(json.dumps(res), encoding="utf-8")
    (out_dir / "d169_murmur_check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 200, int(sys.argv[3]) if len(sys.argv) > 3 else 20)
