r"""D-168: are the low F1 readings on a high, breathy voice failures? Vowel identity from forced alignment as the label.

A recording's lines (outside the repo, inference only), aligned with MFA (korean_mfa). Every path comes in as an
argument; per-line and per-token numbers stay in OUT, which must be outside the repo's committed paths.

    python d168_vowel_labels.py run CORPUS OUT [MODEL ...]           # CORPUS: <spk>/<line>.wav (16 kHz)
    python d168_vowel_labels.py report ALIGNED OUT [OOV_LIST]        # ALIGNED: MFA TextGrids; OOV_LIST: words whose pronunciation came from G2P
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = {"v3.1": ("d040_5b_s1_b20k", "d040_5b_s2_b20k"), "D-160": ("d160_s1", "d160_s2")}
MODELS = tuple(m for ms in FAMILIES.values() for m in ms)
HOP = 0.01  # s per frame
GROUPS = {
    "open": ("ɐ", "ɐː", "a", "aː", "ʌ", "ʌː"),
    "close": ("i", "iː", "u", "uː"),
    "mid": ("e", "eː", "ɛ", "ɛː", "o", "oː"),
}
LOW_HZ = 300.0
MIN_DUR = 0.06
MIN_FRAMES = 3
N_BOOT = 2000


def _d165():
    spec = importlib.util.spec_from_file_location("d165", ROOT / "scripts/analysis/d165_mode_ratio.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read_tg(path: Path) -> dict:
    """TextGrid (long format) intervals per tier: {tier: [(xmin, xmax, text)]}."""
    t = path.read_text(encoding="utf-8")
    tiers = {}
    for blk in re.split(r"item \[\d+\]:", t)[1:]:
        name = re.search(r'name = "([^"]*)"', blk).group(1)
        iv = re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "([^"]*)"', blk)
        tiers[name] = [(float(a), float(b), x) for a, b, x in iv]
    return tiers


def n_modes(p, centres, rel=0.3, sep=150.0) -> int:
    """Local maxima at least rel x the peak, more than sep cents from a higher one (as D-167)."""
    pk = [i for i in range(1, len(p) - 1) if p[i] >= p[i - 1] and p[i] > p[i + 1] and p[i] >= rel * p.max()]
    pk.sort(key=lambda i: -p[i])
    keep: list[int] = []
    for i in pk:
        if all(abs(1200 * np.log2(centres[i] / centres[j])) > sep for j in keep):
            keep.append(i)
    return len(keep)


def b_hi(y, n, fs=16000):
    """2-5 kHz band level per frame (dB, 40 ms Hann), and 0.1-1 kHz, for the reported acoustic contrast."""
    win, w = 640, np.hanning(640)
    fr = np.fft.rfftfreq(2048, 1 / fs)
    hi, lo = (fr >= 2000) & (fr < 5000), (fr >= 100) & (fr < 1000)
    out = np.full((n, 2), np.nan)
    for i in range(n):
        a, b = i * 160 - win // 2, i * 160 + win // 2
        if a < 0 or b > len(y):
            continue
        S = np.abs(np.fft.rfft(y[a:b] * w, 2048)) ** 2 + 1e-12
        out[i] = 10 * np.log10([S[hi].sum(), S[lo].sum()])
    return out


def cmd_run(corpus: Path, out: Path, models: list[str]) -> None:
    import soundfile as sf
    import torch

    from vocal_analysis.models import infer
    from vocal_analysis.models.bins import FORMANT_AXIS

    d165 = _d165()
    torch.set_num_threads(16)
    dev = torch.device("cpu")
    wavs = sorted(corpus.rglob("*.wav"))
    for m in models:
        od = out / "cache" / m
        od.mkdir(parents=True, exist_ok=True)
        todo = [w for w in wavs if not (od / f"{w.stem}.npz").exists()]
        if not todo:
            continue
        md = infer.load_teacher(str(ROOT / f"runs/{m}/ckpt_last.pt"), dev)[0]
        for w in todo:
            y, sr = sf.read(w, dtype="float32")
            assert sr == 16000
            a = d165._analyse_with_logits(md, y, dev)
            lg = a["formant_logits"][:, 0]
            p = np.exp(lg - lg.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
            modes = np.array([n_modes(p[t], FORMANT_AXIS.centres_hz) for t in range(len(p))], np.int8)
            np.savez_compressed(od / f"{w.stem}.npz", F=a["formants"], f0=a["f0"], vp=a["voiced_p"], f1_modes=modes,
                                vtl=a.get("vtl_log2cm", np.full(len(p), np.nan)))
        print(m, "done", flush=True)
    ad = out / "cache" / "acoustics"
    ad.mkdir(parents=True, exist_ok=True)
    for w in wavs:
        if not (ad / f"{w.stem}.npy").exists():
            y, _ = sf.read(w, dtype="float64")
            np.save(ad / f"{w.stem}.npy", b_hi(y, len(y) // 160 + 1))


def _tokens(aligned: Path, oov: set[str]):
    """Vowel tokens of >= MIN_DUR: (line, group, phone, middle-50% frame indices, from_g2p)."""
    grp = {ph: g for g, phs in GROUPS.items() for ph in phs}
    toks = []
    for tg in sorted(aligned.rglob("*.TextGrid")):
        T = read_tg(tg)
        for a, b, ph in T["phones"]:
            if ph not in grp or b - a < MIN_DUR:
                continue
            mid = 0.5 * (a + b)
            word = next((x for wa, wb, x in T["words"] if wa <= mid < wb), "")
            q = 0.25 * (b - a)
            fr = np.arange(int(np.ceil((a + q) / HOP)), int(np.floor((b - q) / HOP)) + 1)
            toks.append((tg.stem, grp[ph], ph, fr, word in oov))
    return toks


def _boot_lines(lines, fn, rng):
    """Mean of fn over a bootstrap of lines (clusters); returns (estimate, lo, hi)."""
    u = sorted(set(lines))
    est = fn(u)
    bs = [fn(list(rng.choice(u, len(u)))) for _ in range(N_BOOT)]
    bs = [b for b in bs if np.isfinite(b)]
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def cmd_report(aligned: Path, out: Path, oov_path: Path | None) -> None:
    oov = set(oov_path.read_text(encoding="utf-8").split()) if oov_path else set()
    toks = _tokens(aligned, oov)
    rng = np.random.default_rng(0)
    res: dict = {"n_tokens": {g: sum(t[1] == g for t in toks) for g in GROUPS}, "models": {}}
    lines_txt = [f"D-168: {len(toks)} vowel tokens >= {MIN_DUR*1000:.0f} ms " + str(res["n_tokens"])]
    ac = {p.stem: np.load(p) for p in (out / "cache" / "acoustics").glob("*.npy")}
    for m in MODELS:
        cache = {p.stem: np.load(p) for p in (out / "cache" / m).glob("*.npz")}
        rows = []  # per token: line, group, phone, g2p, median F1, median F2, F1/f0, vtl, frames
        for line, g, ph, fr, g2p in toks:
            z = cache[line]
            fr = fr[fr < len(z["F"])]
            ok = fr[(z["vp"][fr] > 0.5) & np.isfinite(z["F"][fr, 0]) & np.isfinite(z["F"][fr, 1])]
            if len(ok) < MIN_FRAMES:
                continue
            f1 = np.median(z["F"][ok, 0])
            rows.append(dict(line=line, g=g, ph=ph, g2p=g2p, f1=f1, f2=np.median(z["F"][ok, 1]),
                             r=np.median(z["F"][ok, 0] / z["f0"][ok]), vtl=np.nanmedian(2 ** z["vtl"][ok]),
                             frames=ok, low_fr=z["F"][ok, 0] < LOW_HZ, multi=z["f1_modes"][ok] >= 2,
                             bhi=np.nanmedian(ac[line][ok, 0] - ac[line][ok, 1]) if line in ac else np.nan))
        R: dict = {}
        by_line = defaultdict(list)
        for r in rows:
            by_line[r["line"]].append(r)

        def low_share(g, keep=lambda r: True):
            def fn(ls):
                v = [r["f1"] < LOW_HZ for l in ls for r in by_line[l] if r["g"] == g and keep(r)]
                return float(np.mean(v)) if v else np.nan
            return fn

        rl = [r["line"] for r in rows]
        for g in GROUPS:
            R[f"low_share_{g}"] = _boot_lines(rl, low_share(g), rng)
            R[f"n_{g}"] = sum(r["g"] == g for r in rows)
        R["low_share_open_dict_only"] = _boot_lines(rl, low_share("open", lambda r: not r["g2p"]), rng)
        R["low_share_open_long"] = _boot_lines(rl, low_share("open", lambda r: len(r["frames"]) >= 4), rng)
        # Q2: frames read F1 < 300 Hz, open-vowel (wrong) against close-vowel (plausible): F1 posterior multimodal share
        def multi_diff(ls):
            def share(g):
                v = np.concatenate([r["multi"][r["low_fr"]] for l in ls for r in by_line[l] if r["g"] == g] or [np.array([])])
                return float(v.mean()) if len(v) else np.nan
            return share("open") - share("close")
        o_low = [r for r in rows if r["g"] == "open"]
        R["open_low_frames"] = int(sum(r["low_fr"].sum() for r in o_low))
        R["open_low_lines"] = len({r["line"] for r in o_low if r["low_fr"].any()})
        R["close_low_frames"] = int(sum(r["low_fr"].sum() for r in rows if r["g"] == "close"))
        R["multi_open_low_minus_close_low"] = _boot_lines(rl, multi_diff, rng)
        for g in ("open", "close"):
            v = np.concatenate([r["multi"][r["low_fr"]] for r in rows if r["g"] == g] or [np.array([])])
            R[f"multi_{g}_low"] = float(v.mean()) if len(v) else np.nan
        v = np.concatenate([r["multi"][~r["low_fr"]] for r in rows if r["g"] == "open"] or [np.array([])])
        R["multi_open_notlow"] = float(v.mean()) if len(v) else np.nan
        # reported: per-phone medians, F1/f0 and band balance of open tokens read low against the rest, length
        R["per_phone"] = {ph: dict(n=len(x), f1=float(np.median([r["f1"] for r in x])), f2=float(np.median([r["f2"] for r in x])),
                                   low=float(np.mean([r["f1"] < LOW_HZ for r in x])))
                          for ph in sorted({r["ph"] for r in rows}) for x in [[r for r in rows if r["ph"] == ph]]}
        for tag, sel in (("open_low", [r for r in o_low if r["f1"] < LOW_HZ]), ("open_ok", [r for r in o_low if r["f1"] >= LOW_HZ]),
                         ("close", [r for r in rows if r["g"] == "close"])):
            R[f"{tag}_f1_over_f0"] = float(np.median([r["r"] for r in sel])) if sel else np.nan
            R[f"{tag}_hi_minus_lo_db"] = float(np.nanmedian([r["bhi"] for r in sel])) if sel else np.nan
            R[f"{tag}_vtl_cm"] = float(np.nanmedian([r["vtl"] for r in sel])) if sel else np.nan
        res["models"][m] = R
        np.save(out / f"d168_tokens_{m}.npy", np.array([(r["line"], r["ph"], r["f1"], r["f2"], r["vtl"]) for r in rows], dtype=object))
        f = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"  # noqa: E731
        lines_txt += [f"== {m}", "  low-F1 token share (median F1 < 300 Hz), bootstrap over lines: "
                      + "; ".join(f"{g} {f(R[f'low_share_{g}'])} (n {R[f'n_{g}']})" for g in GROUPS),
                      f"  open, dictionary words only {f(R['low_share_open_dict_only'])}; open, >= 4 usable middle frames {f(R['low_share_open_long'])}",
                      f"  frames read low: open {R['open_low_frames']} ({R['open_low_lines']} lines), close {R['close_low_frames']}; "
                      f"F1 multimodal: open-low {R['multi_open_low']:.2f}, close-low {R['multi_close_low']:.2f}, open-not-low {R['multi_open_notlow']:.2f}; "
                      f"open-low minus close-low {f(R['multi_open_low_minus_close_low'])}",
                      "  F1/f0, hi-lo band (dB), aVTL (cm): " + "; ".join(
                          f"{t} {R[f'{t}_f1_over_f0']:.2f} / {R[f'{t}_hi_minus_lo_db']:.1f} / {R[f'{t}_vtl_cm']:.1f}" for t in ("open_low", "open_ok", "close")),
                      "  per phone (n, F1, F2, low share): " + "; ".join(
                          f"{ph} {d['n']} {d['f1']:.0f} {d['f2']:.0f} {d['low']:.2f}" for ph, d in R["per_phone"].items())]
    res["verdict"] = verdicts(res["models"])
    lines_txt += ["", "Verdicts: " + json.dumps(res["verdict"], ensure_ascii=False)]
    (out / "d168.txt").write_text("\n".join(lines_txt) + "\n", encoding="utf-8")
    (out / "d168.json").write_text(json.dumps(res, indent=1, default=float, ensure_ascii=False), encoding="utf-8")
    print("\n".join(lines_txt))


def verdicts(M: dict) -> dict:
    """The registered rules (D-168)."""
    q1 = [M[m]["low_share_open"] for m in MODELS]
    if all(e >= 0.05 and lo > 0.02 for e, lo, _ in q1):
        v1 = "real failures"
    elif all(e < 0.02 for e, _, _ in q1):
        v1 = "no failures on open vowels"
    else:
        v1 = "mixed"
    if not all(M[m]["open_low_frames"] >= 50 and M[m]["open_low_lines"] >= 5 for m in MODELS):
        v2 = "too few"
    else:
        q2 = [M[m]["multi_open_low_minus_close_low"] for m in MODELS]
        if all(e >= 0.15 and lo > 0 for e, lo, _ in q2):
            v2 = "the posterior flags them"
        elif all(abs(e) < 0.05 for e, _, _ in q2):
            v2 = "the posterior doesn't flag them"
        else:
            v2 = "mixed"
    return {"Q1": v1, "Q2": v2}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = sys.argv[1]
    if cmd == "run":
        cmd_run(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:] or list(MODELS))
    elif cmd == "report":
        cmd_report(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]) if len(sys.argv) > 4 else None)
    else:
        raise SystemExit(__doc__)
