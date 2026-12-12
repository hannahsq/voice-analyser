r"""D-238: does the phase input read the open quotient of real voices?

Saarbrücken's healthy dev speakers (D-095 amendment 1; 50 women, 50 men; each person's first recording), the
sustained /a/, /i/, /u/ at low, normal and high pitch, against the EGG's open quotient (dEGG closure and opening,
`bench eval/closed_phase.egg_instants`). Clips, trunk pass and phase features as D-238's pre-registration
(`d238_prereg.py`): recordings of >= 1 s give their central second, shorter ones (>= 0.6 s) are padded around the
measurement span; the EGG over the same span, shifted by the acoustic delay.

    trunk    both trunks over every clip (GPU)
    feats    the four phase sets on each trunk's phase track; the EGG reference
    report   measures, bootstraps over speakers, nulls, rule
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d238_prereg as G  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache/d238"
REP = Path(os.environ.get("D238_REP", ROOT / ("reports/analysis/d239" if G.POLARITY < 0 else "reports/analysis/d238")))
SMOKE_N = int(os.environ["D238_SMOKE_N"]) if "D238_SMOKE_N" in os.environ else None  # speakers
SEED = 238
N_BOOT = 2000
N_PERM = 1000
TRUNKS = G.TRUNKS
AUG = ROOT / "cache/d237/heads"
CUR = CACHE / "heads"
# head name -> (input arm, weight files averaged over initialisations)
HEADS = {"T": ("A", [CUR / "H_{tk}_A.pt", CUR / "H_{tk}_A2.pt"]),
         "ALLs_aug": ("ALL", [AUG / "H_{tk}_ALL.pt", AUG / "H_{tk}_ALL2.pt"]),
         "ALLs_cur": ("ALL", [CUR / "H_{tk}_ALL.pt", CUR / "H_{tk}_ALL2.pt"]),
         "PDs_aug": ("PD", [AUG / "H_{tk}_PD.pt"]),
         "PDs_cur": ("PD", [CUR / "H_{tk}_PD.pt"])}
DECIDE = ("T", "ALLs_aug")


def files():
    recs = G.recordings()
    if SMOKE_N:
        recs = G.pilot_set()[:SMOKE_N]
    return G._files(recs)


def _suffix():
    return "_smoke" if SMOKE_N else ""


def _fsuffix():
    """Features and reports follow the polarity (D-239); the trunk pass doesn't (VQT power is sign-invariant)."""
    return _suffix() + ("_flip" if G.POLARITY < 0 else "")


NAME = "d239" if G.POLARITY < 0 else "d238"


def trunk():
    G.trunk_pass(files(), CACHE / f"trunk{_suffix()}.npz")


def feats():
    G.feature_pass(files(), CACHE / f"trunk{_suffix()}.npz", CACHE / f"feats{_fsuffix()}.npz")


def _estimate(paths, X):
    import torch
    import d232_phase_input_head as D32
    out = []
    for p in paths:
        ck = torch.load(p, weights_only=False)
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                  torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                  torch.nn.Linear(256, D32.NPC)).double()
        net.load_state_dict(ck["state"])
        net.eval()
        ok = np.all(np.isfinite(X), 1)
        with torch.no_grad():
            e = (ck["M0"] + net(torch.from_numpy(np.nan_to_num((np.where(ok[:, None], X, 0) - ck["mx"]) / ck["sx"])))
                 @ ck["V"]).numpy()
        e[~ok] = np.nan
        out.append(e)
    return np.mean(out, 0)


def _ranks(x):
    from scipy.stats import rankdata
    return rankdata(x)


def partial_spearman(x, y, z, extra=None):
    """Spearman correlation of x and y with the ranks of z (and extra columns, e.g. sex) regressed out."""
    rx, ry, rz = _ranks(x), _ranks(y), _ranks(z)
    D = np.c_[np.ones(len(x)), rz] if extra is None else np.c_[np.ones(len(x)), rz, extra]
    res = lambda v: v - D @ np.linalg.lstsq(D, v, rcond=None)[0]  # noqa: E731
    a, b = res(rx), res(ry)
    return float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b)))


def _centre(v, spk):
    out = v.astype(float).copy()
    for s in np.unique(spk):
        m = spk == s
        out[m] -= v[m].mean()
    return out


def measures(oq, egg, lf0, sex, spk):
    """Measure 1 (across recordings, beyond log f0 and sex) and measure 2 (within speaker, beyond log f0)."""
    m1 = partial_spearman(oq, egg, lf0, sex[:, None].astype(float))
    m2 = partial_spearman(_centre(oq, spk), _centre(egg, spk), _centre(lf0, spk))
    return m1, m2


def report():
    from scipy.stats import spearmanr
    import d225_hb_pulse_head as RR
    import d228_unnormalised_head as D8
    REP.mkdir(parents=True, exist_ok=True)
    fl = files()
    T, F = np.load(CACHE / f"trunk{_suffix()}.npz"), dict(np.load(CACHE / f"feats{_fsuffix()}.npz"))
    spk = np.array([f[1] for f in fl])
    sex = np.array([f[2] == "w" for f in fl])
    pitch = np.array([f[4] for f in fl])
    vowel = np.array([f[3] for f in fl])
    rec_s = np.array([len(G.read_nsp(G.ROOT / f[0] / "vowels" / f"{f[0]}-{f[3]}_{f[4]}.nsp")[0]) / 50000 for f in fl])
    egg, lf0 = F["oq_egg"], np.log(F["f0_egg"])
    usable = T["keep"].astype(bool)
    enough = usable & (F["n_egg"] >= G.MIN_CYCLES)
    oq = {}
    for tk in TRUNKS:
        H = T[f"h_{tk}"].astype(float)
        X = {"A": H, "PD": np.c_[H, F[f"pd_{tk}"]],
             "ALL": np.c_[H, F[f"rps_{tk}"], F[f"pd_{tk}"], F[f"st_{tk}"], F[f"cc_{tk}"]]}
        for h, (arm, paths) in HEADS.items():
            e = _estimate([Path(str(p).format(tk=tk)) for p in paths], X[arm])
            fin = np.isfinite(e[:, 0])
            v = np.full(len(fl), np.nan)
            v[fin] = RR.oq128(D8._shape(e[fin]))
            oq[(tk, h)] = v
    ok = enough & np.all([np.isfinite(v) for v in oq.values()], 0) & np.isfinite(lf0)
    n_spk = len(np.unique(spk[ok]))
    lines = [("D-239 (D-238 with the recordings' polarity inverted): " if G.POLARITY < 0 else "D-238: ") + f"the phase heads' open quotient against the EGG's, Saarbrücken healthy dev (first recording per person),"
             f" /a/ /i/ /u/ at low, normal and high pitch.",
             f"Files {len(fl)}; under {G.MIN_S} s {int((~usable).sum())}; fewer than {G.MIN_CYCLES} EGG cycles in the span "
             f"{int((usable & ~enough).sum())}; other missing {int((enough & ~ok).sum())}; used {int(ok.sum())} from {n_spk} "
             f"speakers ({int((ok & sex).sum())} women's files, {int((ok & ~sex).sum())} men's).",
             f"Heads: T = D-232's trunk-only head, ALLs = D-235's four sets in the 4-cycle framing; aug = trained through D-237's"
             f" random high-passes, cur = without; T and ALLs averaged over two initialisations, PDs one.", ""]
    oe, oo = F["oq_odd"][ok], F["oq_even"][ok]
    r_half = np.corrcoef(oe, oo)[0, 1]
    lines += [f"EGG reference: OQ_EGG median {np.median(egg[ok]):.3f} (IQR {np.subtract(*np.percentile(egg[ok], [75, 25])):.3f});"
              f" split-half r {r_half:.3f} (Spearman-Brown {2 * r_half / (1 + r_half):.3f}); cycles per span median "
              f"{np.median(F['n_egg'][ok]):.0f}; acoustic delay median {np.nanmedian(F['lag_ms'][ok]):.2f} ms.",
              f"Raw Spearman of log f0 with OQ_EGG {spearmanr(lf0[ok], egg[ok])[0]:+.3f}.", ""]
    s_ok, sx, sp, lf, eg = spk[ok], sex[ok], pitch[ok], lf0[ok], egg[ok]
    uniq = np.unique(s_ok)
    idx = {s: np.flatnonzero(s_ok == s) for s in uniq}
    draws = [np.random.default_rng([SEED, b]).choice(uniq, len(uniq)) for b in range(N_BOOT)]
    boots = [np.concatenate([idx[s] for s in d]) for d in draws]
    # each resampled speaker gets its own id, so within-speaker centring treats repeated copies separately
    boot_spk = [np.concatenate([np.full(len(idx[s]), k) for k, s in enumerate(d)]) for d in draws]
    res = {}
    for tk in TRUNKS:
        for h in HEADS:
            v = oq[(tk, h)][ok]
            m1, m2 = measures(v, eg, lf, sx, s_ok)
            bs = np.array([measures(v[j], eg[j], lf[j], sx[j], bk) for j, bk in zip(boots, boot_spk)])
            res[(tk, h)] = {"m1": m1, "m2": m2, "ci1": np.percentile(bs[:, 0], [2.5, 97.5]).tolist(),
                            "ci2": np.percentile(bs[:, 1], [2.5, 97.5]).tolist(), "_b": bs,
                            "raw": float(spearmanr(v, eg)[0]), "mean": float(np.mean(v)),
                            "offset": float(np.mean(v - eg))}
    q = lambda a: np.percentile(a, [2.5, 97.5]).tolist()  # noqa: E731
    lines.append("Per head: measure 1 = partial Spearman with OQ_EGG across recordings, controlling log f0 (ranks) and sex;"
                 " measure 2 = the same within speaker (values centred per speaker, controlling centred log f0);"
                 " 95 % intervals from 2,000 speaker bootstraps; raw Spearman; mean OQ and its offset from OQ_EGG.")
    for tk in TRUNKS:
        lines.append(f"{tk}:")
        for h in HEADS:
            r = res[(tk, h)]
            lines.append(f"  {h:9s}: m1 {r['m1']:+.3f} [{r['ci1'][0]:+.3f}, {r['ci1'][1]:+.3f}]; m2 {r['m2']:+.3f} "
                         f"[{r['ci2'][0]:+.3f}, {r['ci2'][1]:+.3f}]; raw {r['raw']:+.3f}; mean {r['mean']:.3f}, offset {r['offset']:+.3f}")
        for a, b in (("T", "ALLs_aug"), ("T", "ALLs_cur"), ("T", "PDs_aug"), ("ALLs_cur", "ALLs_aug")):
            d = res[(tk, b)]["_b"] - res[(tk, a)]["_b"]
            d1, d2 = res[(tk, b)]["m1"] - res[(tk, a)]["m1"], res[(tk, b)]["m2"] - res[(tk, a)]["m2"]
            res[(tk, f"{b}-{a}")] = {"d1": d1, "d2": d2, "ci1": q(d[:, 0]), "ci2": q(d[:, 1])}
            c = res[(tk, f"{b}-{a}")]
            lines.append(f"  {b} - {a}: m1 {d1:+.3f} [{c['ci1'][0]:+.3f}, {c['ci1'][1]:+.3f}]; m2 {d2:+.3f} "
                         f"[{c['ci2'][0]:+.3f}, {c['ci2'][1]:+.3f}]")
        lines.append("")
    # nulls (the deciding phase head): OQ_EGG permuted within sex x pitch x vowel cells (m1) and within speaker (m2)
    vw = vowel[ok]
    cells = {}
    for i, key in enumerate(zip(sx, sp, vw)):
        cells.setdefault(key, []).append(i)
    lines.append("Nulls (1,000 permutations of OQ_EGG; 95th percentile of |measure|): m1 within sex x pitch x vowel, m2 within speaker.")
    for tk in TRUNKS:
        v = oq[(tk, "ALLs_aug")][ok]
        prng = np.random.default_rng([SEED, 7, TRUNKS.index(tk)])
        n1, n2 = [], []
        for _ in range(N_PERM):
            e1, e2 = eg.copy(), eg.copy()
            for ii in cells.values():
                e1[ii] = eg[prng.permutation(ii)]
            for ii in idx.values():
                e2[ii] = eg[prng.permutation(ii)]
            n1.append(abs(measures(v, e1, lf, sx, s_ok)[0]))
            n2.append(abs(measures(v, e2, lf, sx, s_ok)[1]))
        res[(tk, "null")] = {"m1_95": float(np.percentile(n1, 95)), "m2_95": float(np.percentile(n2, 95))}
        lines.append(f"  {tk} ALLs_aug: m1 null 95th {np.percentile(n1, 95):.3f}; m2 null 95th {np.percentile(n2, 95):.3f}")
    lines.append("")
    # sensitivity: recordings of >= 1 s only (no padding)
    long_ = rec_s[ok] >= G.CLIP_S
    lines.append(f"Sensitivity, recordings of >= {G.CLIP_S} s only ({int(long_.sum())} files):")
    for tk in TRUNKS:
        parts = []
        for h in DECIDE:
            v = oq[(tk, h)][ok][long_]
            m1, m2 = measures(v, eg[long_], lf[long_], sx[long_], s_ok[long_])
            parts.append(f"{h} m1 {m1:+.3f}, m2 {m2:+.3f}")
        lines.append(f"  {tk}: " + "; ".join(parts))
    lines.append("")
    lines.append("Mean OQ by sex and pitch (EGG; T; ALLs_aug), trunk bi1:")
    for s_lab, s_val in (("women", True), ("men", False)):
        for p in G.PITCHES:
            m = (sx == s_val) & (sp == p)
            lines.append(f"  {s_lab} {p}: EGG {np.mean(eg[m]):.3f}; T {np.mean(oq[('bi1', 'T')][ok][m]):.3f};"
                         f" ALLs_aug {np.mean(oq[('bi1', 'ALLs_aug')][ok][m]):.3f} ({int(m.sum())} files)")
    lines.append("")
    reads = all(res[(tk, "ALLs_aug")]["ci1"][0] > 0 and res[(tk, "ALLs_aug")]["ci2"][0] > 0
                and res[(tk, "ALLs_aug")]["m1"] > 0 and res[(tk, "ALLs_aug")]["m2"] > 0 for tk in TRUNKS)
    helps = all((res[(tk, "ALLs_aug-T")]["d1"] > 0 and res[(tk, "ALLs_aug-T")]["ci1"][0] > 0)
                or (res[(tk, "ALLs_aug-T")]["d2"] > 0 and res[(tk, "ALLs_aug-T")]["ci2"][0] > 0) for tk in TRUNKS)
    lines.append(f"Rule (both trunks): reads real voices {'yes' if reads else 'no'}; phase helps on real voices {'yes' if helps else 'no'}.")
    txt = "\n".join(lines)
    (REP / f"{NAME}{_suffix()}.txt").write_text(txt + "\n", encoding="utf-8")
    js = {f"{k[0]}|{k[1]}": {a: b for a, b in v.items() if not a.startswith("_")} for k, v in res.items()}
    (REP / f"{NAME}{_suffix()}.json").write_text(json.dumps({"rows": js, "reads": reads, "helps": helps,
                                                         "n_files": int(ok.sum()), "n_speakers": n_spk}, indent=1))
    print(txt)


if __name__ == "__main__":
    {"trunk": trunk, "feats": feats, "report": report}[sys.argv[1]]()
