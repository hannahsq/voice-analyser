r"""D-238 pre-registration checks (draft entry; nothing here is the test).

    pilot-egg   the EGG reference on five healthy dev speakers (seeded): cycle yield, OQ_EGG's split-half
                reliability, its spread within and between speakers, the EGG's f0
    pilot-trunk both trunks over the pilot clips (GPU)
    pilot-feats the phase sets on each trunk's phase track; the EGG reference over the measurement span
    heads       D-232's heads (A, PD, ALL; A2, ALL2 the second initialisations) retrained deterministically,
                weights saved this time
    pilot-apply the heads on the pilot clips: runs end to end (five speakers decide nothing)
    channel     the heads' OQ on synthetic evaluation clips through microphone-like high-passes

Saarbrücken's vowels are Kay CSL files (`.nsp` speech, `.egg` EGG): a FORM/DS16 container with a HEDR chunk (a
recording timestamp, then the sample rate) and an SDA_ chunk of int16 samples. `read_nsp` skips the timestamp:
recording dates never leave the reader.
"""
import json
import random
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path("C:/github/datasets/saarbruecken/healthy_dev")
CACHE = Path("cache/d238")
VOWELS = ("a", "i", "u")
PITCHES = ("l", "n", "h")
WIN = 0.55  # s, the heads' measurement window length (D-223's MEAS)
MIN_CYCLES = 20
N_PILOT = 5


def read_nsp(path: Path) -> tuple[np.ndarray, int]:
    """Samples (float, int16 scale) and sample rate of a CSL file. The HEDR timestamp is skipped, never returned."""
    b = path.read_bytes()
    if b[:8] != b"FORMDS16":
        raise ValueError(f"{path.name}: not a CSL DS16 file")
    pos, fs, data = 12, None, None
    while pos + 8 <= len(b):
        tag, n = b[pos:pos + 4], struct.unpack("<I", b[pos + 4:pos + 8])[0]
        body = b[pos + 8:pos + 8 + n]
        if tag == b"HEDR":
            fs = struct.unpack("<I", body[20:24])[0]  # bytes 0-19: timestamp, skipped
        elif tag == b"SDA_":
            data = np.frombuffer(body, "<i2").astype(float)
        pos += 8 + n + (n & 1)
    if fs is None or data is None:
        raise ValueError(f"{path.name}: no HEDR or SDA_ chunk")
    return data, fs


def recordings() -> list[tuple[str, str, str]]:
    """(recording id, person, sex), one per person: the person's first recording by id."""
    idx = json.loads((ROOT / "dev_index.json").read_text())
    first = {}
    for a in sorted(idx, key=int):
        first.setdefault(idx[a]["person"], (a, idx[a]["person"], idx[a]["sex"]))
    return sorted(first.values(), key=lambda r: int(r[0]))


def pilot_set() -> list[tuple[str, str, str]]:
    recs = recordings()
    return sorted(random.Random(237).sample(recs, N_PILOT), key=lambda r: int(r[0]))


def egg_window(egg: np.ndarray, fs: int) -> dict:
    """OQ_EGG per accepted cycle whose closure lies in the central WIN seconds."""
    from voice_analyser_bench.eval.closed_phase import egg_instants

    e = egg_instants(egg, fs)
    lo = (len(egg) - WIN * fs) / 2
    keep = (e["gci"] >= lo) & (e["next_gci"] <= lo + WIN * fs)
    g, o, nx = e["gci"][keep], e["goi"][keep], e["next_gci"][keep]
    T = (nx - g).astype(float)
    return {"oq": (nx - o) / T, "f0": fs / T}


def pilot_egg() -> None:
    rows = []
    for a, person, sex in pilot_set():
        for v in VOWELS:
            for p in PITCHES:
                egg, fs = read_nsp(ROOT / a / "vowels" / f"{a}-{v}_{p}-egg.egg")
                dur = len(egg) / fs
                w = egg_window(egg, fs)
                n = len(w["oq"])
                rows.append(dict(sex=sex, spk=person, v=v, p=p, dur=dur, n=n,
                                 oq=float(np.median(w["oq"])) if n else np.nan,
                                 oq_odd=float(np.median(w["oq"][0::2])) if n > 1 else np.nan,
                                 oq_even=float(np.median(w["oq"][1::2])) if n > 1 else np.nan,
                                 oq_iqr=float(np.subtract(*np.percentile(w["oq"], [75, 25]))) if n else np.nan,
                                 f0=float(np.median(w["f0"])) if n else np.nan))
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "pilot_egg.json").write_text(json.dumps(rows, indent=1))
    n = np.array([r["n"] for r in rows])
    ok = n >= MIN_CYCLES
    print(f"pilot: {N_PILOT} speakers ({sum(1 for r in pilot_set() if r[2] == 'w')} women), {len(rows)} files;"
          f" durations {min(r['dur'] for r in rows):.2f}-{max(r['dur'] for r in rows):.2f} s")
    print(f"accepted cycles in the window: median {np.median(n):.0f}, min {n.min()}; files with >= {MIN_CYCLES}: {ok.sum()}/{len(rows)}")
    oq = np.array([r["oq"] for r in rows])
    odd, even = np.array([r["oq_odd"] for r in rows]), np.array([r["oq_even"] for r in rows])
    m = ok & np.isfinite(odd) & np.isfinite(even)
    r_half = np.corrcoef(odd[m], even[m])[0, 1]
    print(f"OQ_EGG: median {np.nanmedian(oq[ok]):.3f}, range {np.nanmin(oq[ok]):.3f}-{np.nanmax(oq[ok]):.3f};"
          f" within-file IQR median {np.nanmedian([r['oq_iqr'] for r, k in zip(rows, ok) if k]):.3f}")
    print(f"split-half (odd vs even cycles) r = {r_half:.3f}, Spearman-Brown {2 * r_half / (1 + r_half):.3f};"
          f" |odd - even| median {np.median(np.abs(odd[m] - even[m])):.4f}")
    spk = np.array([r["spk"] for r in rows])
    means = {s: np.nanmean(oq[ok & (spk == s)]) for s in set(spk)}
    within = oq[ok] - np.array([means[s] for s in spk[ok]])
    print(f"spread: between-speaker SD {np.std(list(means.values())):.3f}, within-speaker SD {np.std(within):.3f}")
    for v in VOWELS:
        for p in PITCHES:
            sel = [r for r, k in zip(rows, ok) if k and r["v"] == v and r["p"] == p]
            print(f"  {v}_{p}: OQ {np.mean([r['oq'] for r in sel]):.3f}, f0 {np.median([r['f0'] for r in sel]):5.0f} Hz"
                  f" ({len(sel)} files)")


# ---------------------------------------------------------------- the heads on real audio (pilot)

MAX_S = float(__import__("os").environ["D238_MAX_S"]) if "D238_MAX_S" in __import__("os").environ else None
SUF = "" if MAX_S is None else f"_cut{MAX_S:g}"  # the padding check: every recording cut to MAX_S
CLIP_S = 1.0  # the heads' clips: 1 s at 16 kHz, measured over P.MEAS (0.3-0.85 s) and pooled over P.WIN
MIN_S = 0.6  # s: P.MEAS (0.55 s) and a fade at each end
POLARITY = float(__import__("os").environ.get("D238_POLARITY", "1"))  # D-239: -1 inverts the clips
LEVEL_RMS = 8.2  # the synthetic evaluation clips' median RMS (unnormalised synthesiser units); real clips scaled to it
ARMS = ("A", "PD", "ALL")  # D-232's trunk-only head, D-234's PDs, D-235's ALLs
TRUNKS = ("bi1", "bi2")


def _mods():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import d223_area_pulse_probe as P
    return P


def cut(a: str, v: str, p: str, max_s: float | None = None):
    """A CLIP_S clip at 16 kHz (level-matched), the recording and its EGG at the original rate, and s0: the recording
    sample at the clip's time 0 (negative when padded). A recording of at least CLIP_S gives its central CLIP_S. A
    shorter one (or one cut to max_s, the padding check) is centred on the measurement span P.MEAS, faded in and out
    over P.FADE and padded with zeros to CLIP_S; it must cover P.MEAS plus a fade at each end (MIN_S), else None."""
    from scipy.signal import resample_poly
    P = _mods()
    x, fs = read_nsp(ROOT / a / "vowels" / f"{a}-{v}_{p}.nsp")
    egg, fs_e = read_nsp(ROOT / a / "vowels" / f"{a}-{v}_{p}-egg.egg")
    L = len(x) if max_s is None else min(len(x), int(max_s * fs))
    n = int(CLIP_S * fs)
    if fs != fs_e or L < MIN_S * fs:
        return None
    if L >= n:
        s0 = (len(x) - n) // 2
        seg = x[s0:s0 + n]
    else:
        r0 = (len(x) - L) // 2  # the recording's central L samples
        piece = x[r0:r0 + L].copy()
        nf_ = int(P.FADE * fs)
        fade = 0.5 - 0.5 * np.cos(np.pi * np.arange(nf_) / nf_)
        piece[:nf_] *= fade
        piece[-nf_:] *= fade[::-1]
        c = int(np.mean(P.MEAS) * fs)  # the clip sample where the piece's centre goes
        start = int(np.clip(c - L // 2, 0, n - L))
        seg = np.zeros(n)
        seg[start:start + L] = piece
        s0 = r0 - start
    g = np.gcd(16000, fs)
    y = resample_poly(seg, 16000 // g, fs // g)[:16000]
    y = POLARITY * y * (LEVEL_RMS / max(y[int(P.MEAS[0] * 16000):int(P.MEAS[1] * 16000)].std(), 1e-9))
    return y, x, egg, fs, s0


def _files(recs):
    return [(a, person, sex, v, p) for a, person, sex in recs for v in VOWELS for p in PITCHES]


def pilot_trunk() -> None:
    trunk_pass(_files(pilot_set()), CACHE / f"pilot_trunk{SUF}.npz")


def trunk_pass(files, out) -> None:
    """Both trunks over the clips of `files` (GPU), as D-236's pass: fade, per-frame f0 / voicing / sonorance, H."""
    import os
    import torch
    P = _mods()
    from vocal_analysis.device import DeviceConfig, setup_device
    if out.exists():
        return
    dev = setup_device(DeviceConfig(device=os.environ.get("VA_DEVICE", "cuda")))
    nf_ = int(P.FADE * P.FS)
    fade = 0.5 - 0.5 * np.cos(np.pi * np.arange(nf_) / nf_)
    lo, hi = int(P.WIN[0] * 100), int(P.WIN[1] * 100)
    clips = []
    for f in files:
        c = cut(f[0], f[3], f[4], MAX_S)
        clips.append(None if c is None else c[0])
    R = {"keep": np.array([c is not None for c in clips])}
    for tk in TRUNKS:
        m = P._d203().V31(P.CKPT[tk], dev)
        F = V = S = None
        med, h = np.full(len(files), np.nan), np.full((len(files), 128), np.nan, np.float32)
        for j, y in enumerate(clips):
            if y is None:
                continue
            x = y.copy()
            x[:nf_] *= fade
            x[-nf_:] *= fade[::-1]
            r = m.file(x.astype(np.float32))
            if F is None:
                F, V, S = (np.full((len(files), len(r["f0"])), np.nan, np.float32) for _ in range(3))
            F[j], V[j], S[j] = r["f0"], r["voiced_p"], r["sonorant_p"]
            ok = (r["voiced_p"] > 0.5) & (r["sonorant_p"] > 0.5) & (r["f0"] > 0)
            ok[:lo] = False
            ok[hi:] = False
            if ok.any():
                med[j] = np.median(np.asarray(r["f0"])[ok])
                h[j] = r["h"][ok].mean(0)
        del m
        torch.cuda.empty_cache()
        R.update({f"f0_{tk}": F, f"voiced_{tk}": V, f"sonorant_{tk}": S, f"med_{tk}": med, f"h_{tk}": h})
    np.savez(out, **R)
    print(f"trunk pass: {int(R['keep'].sum())}/{len(files)} clips usable (>= {MIN_S} s)")


def pilot_feats() -> None:
    feature_pass(_files(pilot_set()), CACHE / f"pilot_trunk{SUF}.npz", CACHE / f"pilot_feats{SUF}.npz")


def feature_pass(files, trunk_path, out) -> None:
    """The four phase sets on each trunk's phase track (D-236's `all_sets`), and the EGG reference over the same
    measurement span (shifted by the acoustic delay)."""
    _mods()
    import d231_phase_feature_probe as D31
    import d225_hb_pulse_head as RR
    import d236_moving_f0 as M
    import d236_phase_track as PF
    from voice_analyser_bench.eval.closed_phase import egg_instants, speech_lag
    P = _mods()
    if out.exists():
        return
    lag = float(np.load(D31.CACHE / "feat_train.npz")["lag"])
    T = np.load(trunk_path)
    res = {k: [] for k in ("oq_egg", "oq_odd", "oq_even", "n_egg", "f0_egg", "lag_ms")}
    sets = {f"{s}_{tk}": [] for s in ("rps", "pd", "st", "cc") for tk in TRUNKS}
    for j, (a, person, sex, v, p) in enumerate(files):
        c = cut(a, v, p, MAX_S)
        if c is None:
            for k in res:
                res[k].append(np.nan)
            for k in sets:
                sets[k].append(None)
            continue
        y, x, egg, fs, s0 = c
        e = egg_instants(egg, fs)
        d = speech_lag(x, e["gci"], fs)
        m0, m1 = s0 + int(P.MEAS[0] * fs) - d, s0 + int(P.MEAS[1] * fs) - d
        k = (e["gci"] >= m0) & (e["next_gci"] <= m1)
        Tc = (e["next_gci"][k] - e["gci"][k]).astype(float)
        oq = (e["next_gci"][k] - e["goi"][k]) / Tc
        res["oq_egg"].append(float(np.median(oq)) if len(oq) else np.nan)
        res["oq_odd"].append(float(np.median(oq[0::2])) if len(oq) > 1 else np.nan)
        res["oq_even"].append(float(np.median(oq[1::2])) if len(oq) > 1 else np.nan)
        res["n_egg"].append(int(k.sum()))
        res["f0_egg"].append(float(np.median(fs / Tc)) if len(Tc) else np.nan)
        res["lag_ms"].append(1000 * d / fs)
        for tk in TRUNKS:
            ft = M.track(T[f"f0_{tk}"][j], T[f"voiced_{tk}"][j], len(y))
            s = PF.all_sets(y.astype(np.float64), ft, RR.KH, lag) if ft is not None else None
            for nm, key in (("rps", "RPS"), ("pd", "PD"), ("st", "ST"), ("cc", "CC")):
                sets[f"{nm}_{tk}"].append(None if s is None else s[key])
    dims = {k: next(len(v) for v in vs if v is not None) for k, vs in sets.items()}
    arr = {k: np.array([np.full(dims[k], np.nan) if v is None else v for v in vs]) for k, vs in sets.items()}
    np.savez(out, **{k: np.array(v, float) for k, v in res.items()}, **arr)
    print(f"features: EGG cycles in the span median {np.nanmedian(res['n_egg']):.0f}; lag median"
          f" {np.nanmedian(res['lag_ms']):.2f} ms")


def _train_X(inp, arm):
    _mods()
    import d224_pulse_sources as Q
    import d234_short_frames as D34
    import d235_all_short_frames as D35
    return {"A": lambda: Q._arm_X("train", inp), "PD": lambda: D34._X("train", inp, "PD"),
            "ALL": lambda: D35._X("train", inp, "ALL")}[arm]()


def heads() -> None:
    """D-232's head training, unchanged (as D-236's retraining), for arms A, PD and ALL on both trunks; this time the
    weights and the input standardisation are saved. Checked against the cached stationary estimates."""
    import time
    import torch
    _mods()
    import d224_pulse_sources as Q
    import d225_hb_pulse_head as R
    import d227_true_area_head as T7
    import d232_phase_input_head as D32
    import d234_short_frames as D34
    import d235_all_short_frames as D35
    P = _mods()
    torch.set_num_threads(D32.THREADS)
    (CACHE / "heads").mkdir(parents=True, exist_ok=True)
    mt, me = P._meta("train"), P._meta("eval")
    Tt = T7._truth("train")["area"]
    for tk in TRUNKS:
        inp = f"H_{tk}"
        for arm2 in ARMS + ("A2", "ALL2"):
            arm = arm2.rstrip("2")
            outp = CACHE / "heads" / f"{inp}_{arm2}.pt"
            if outp.exists():
                continue
            ok_t = mt["valid"] & np.all(np.isfinite(Q._arm_X("train", inp)), 1) & np.all(np.isfinite(Tt), 1)
            tr, va = Q._split(ok_t)
            t_mean = np.nanmean(Tt[tr], 0)
            _, _, Vt = np.linalg.svd(Tt[tr] - t_mean, full_matrices=False)
            V, M0 = torch.from_numpy(np.ascontiguousarray(Vt[:D32.NPC])), torch.from_numpy(t_mean)
            TT = torch.from_numpy(np.nan_to_num(Tt))
            Xt = _train_X(inp, arm)
            mx, sx = Q._std(Xt[tr])
            XT = torch.from_numpy(np.nan_to_num((Xt - mx) / sx).astype(np.float64))
            torch.manual_seed(R.SEED + 1 if arm2.endswith("2") else R.SEED)
            net = torch.nn.Sequential(torch.nn.Linear(XT.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                      torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                      torch.nn.Linear(256, D32.NPC)).double()
            with torch.no_grad():
                net[-1].weight.mul_(0.1)
                net[-1].bias.zero_()
            opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
            loss_of = lambda b: (M0 + net(XT[b]) @ V - TT[b]).abs().mean(1).mean()  # noqa: E731
            best, state, wait, n_ep = np.inf, None, 0, 0
            rng = np.random.default_rng([R.SEED, R.LOSSES.index("L")])
            t0 = time.time()
            for ep in range(D32.MAX_EPOCHS):
                n_ep += 1
                net.train()
                perm = rng.permutation(tr)
                for s in range(0, len(perm), R.BATCH):
                    loss = loss_of(perm[s:s + R.BATCH])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    v = sum(float(loss_of(va[s:s + R.BATCH])) * len(va[s:s + R.BATCH])
                            for s in range(0, len(va), R.BATCH)) / len(va)
                if not np.isfinite(best) or v < best - 1e-4 * abs(best):
                    best, wait = v, 0
                    state = {k: x.detach().clone() for k, x in net.state_dict().items()}
                else:
                    wait += 1
                    if wait >= R.PATIENCE:
                        break
            net.load_state_dict(state)
            net.eval()
            Xe = {"A": lambda: Q._arm_X("eval", inp), "PD": lambda: D34._X("eval", inp, "PD"),
                  "ALL": lambda: D35._X("eval", inp, "ALL")}[arm]()
            ok_e = me["valid"] & np.all(np.isfinite(Q._arm_X("eval", inp)), 1)
            with torch.no_grad():
                est = (M0 + net(torch.from_numpy(np.nan_to_num((np.where(ok_e[:, None], Xe, 0) - mx) / sx))) @ V).numpy()
            cached = {"A": D32.CACHE / f"head_{inp}_A.npz", "PD": D34.CACHE / f"head_{inp}_PD.npz",
                      "ALL": D35.CACHE / f"head_{inp}_ALL.npz", "A2": D32.CACHE / f"head_{inp}_A2.npz",
                      "ALL2": D35.CACHE / f"head_{inp}_ALL2.npz"}[arm2]
            c = np.load(cached)["est"]
            fin = ok_e & np.isfinite(c[:, 0])
            diff = float(np.max(np.abs(c[fin] - est[fin])))
            torch.save({"state": state, "mx": mx, "sx": sx, "V": V, "M0": M0, "epochs": n_ep, "cached_max_diff": diff},
                       outp)
            print(f"head {inp} {arm2}: {n_ep} epochs ({time.time() - t0:.0f} s); against the cached estimates max |diff|"
                  f" {diff:.2e}", flush=True)


def apply_heads(H: np.ndarray, feats: dict, tk: str) -> dict:
    """Each arm's 128-point cycle estimate from pooled trunk features H and the phase sets (rows: clips)."""
    import torch
    import d232_phase_input_head as D32
    X = {"A": H, "PD": np.c_[H, feats[f"pd_{tk}"]],
         "ALL": np.c_[H, feats[f"rps_{tk}"], feats[f"pd_{tk}"], feats[f"st_{tk}"], feats[f"cc_{tk}"]]}
    out = {}
    for arm in ARMS:
        ck = torch.load(CACHE / "heads" / f"H_{tk}_{arm}.pt", weights_only=False)
        net = torch.nn.Sequential(torch.nn.Linear(X[arm].shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                  torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                  torch.nn.Linear(256, D32.NPC)).double()
        net.load_state_dict(ck["state"])
        net.eval()
        ok = np.all(np.isfinite(X[arm]), 1)
        with torch.no_grad():
            e = (ck["M0"] + net(torch.from_numpy(np.nan_to_num((np.where(ok[:, None], X[arm], 0) - ck["mx"]) / ck["sx"])))
                 @ ck["V"]).numpy()
        e[~ok] = np.nan
        out[arm] = e
    return out


def pilot_apply() -> None:
    _mods()
    import d225_hb_pulse_head as RR
    from scipy.stats import spearmanr
    T, F = np.load(CACHE / f"pilot_trunk{SUF}.npz"), dict(np.load(CACHE / f"pilot_feats{SUF}.npz"))
    files = _files(pilot_set())
    ok_egg = F["n_egg"] >= MIN_CYCLES
    print(f"pilot: {len(files)} files, {int(T['keep'].sum())} usable (>= {MIN_S} s), {int(ok_egg.sum())} with >= {MIN_CYCLES}"
          f" EGG cycles in the span")
    for tk in TRUNKS:
        fe = F["f0_egg"]
        m = ok_egg & np.isfinite(T[f"med_{tk}"])
        cents = 1200 * np.log2(T[f"med_{tk}"][m] / fe[m])
        print(f" {tk}: trunk f0 against the EGG's: median |error| {np.median(np.abs(cents)):.1f} c, max {np.max(np.abs(cents)):.0f} c")
        est = apply_heads(T[f"h_{tk}"].astype(float), F, tk)
        for arm, e in est.items():
            fin = ok_egg & np.isfinite(e[:, 0])
            oq = np.full(len(files), np.nan)
            oq[fin] = RR.oq128(e[fin])
            rho = spearmanr(oq[fin], F["oq_egg"][fin])[0]
            print(f"   {arm:3s}: {int(fin.sum())} clips; head OQ mean {np.nanmean(oq[fin]):.3f} (EGG {np.mean(F['oq_egg'][fin]):.3f});"
                  f" Spearman with OQ_EGG {rho:+.2f} (5 speakers: shows the path runs, decides nothing)")
    if not (CACHE / "pilot_trunk_cut0.65.npz").exists():
        return
    T2, F2 = np.load(CACHE / "pilot_trunk_cut0.65.npz"), dict(np.load(CACHE / "pilot_feats_cut0.65.npz"))
    full = np.array([len(read_nsp(ROOT / f[0] / "vowels" / f"{f[0]}-{f[3]}_{f[4]}.nsp")[0]) >= CLIP_S * 50000 for f in files])
    print(f"padding check: the {int(full.sum())} recordings of >= {CLIP_S} s, central second against a padded 0.65 s cut")
    for tk in TRUNKS:
        e1 = apply_heads(T[f"h_{tk}"].astype(float), F, tk)
        e2 = apply_heads(T2[f"h_{tk}"].astype(float), F2, tk)
        for arm in ARMS:
            m = full & np.isfinite(e1[arm][:, 0]) & np.isfinite(e2[arm][:, 0])
            o1, o2 = RR.oq128(e1[arm][m]), RR.oq128(e2[arm][m])
            print(f"  {tk} {arm:3s}: OQ difference median {np.median(o2 - o1):+.3f}, median |d| {np.median(np.abs(o2 - o1)):.3f},"
                  f" r {np.corrcoef(o1, o2)[0, 1]:.2f} (spread of OQ across these clips {np.std(o1):.3f})")


# ---------------------------------------------------------------- the channel's phase (synthetic)

N_CHAN = 300
CONDITIONS = (("none", None), ("hp1_20", (1, 20.0, False)), ("hp1_50", (1, 50.0, False)), ("hp1_80", (1, 80.0, False)),
              ("hp2_20", (2, 20.0, False)), ("hp2_50", (2, 50.0, False)), ("hp2_80", (2, 80.0, False)),
              ("zero_phase_hp1_80", (1, 80.0, True)))  # the last: a magnitude change with no phase shift (control)


def _filter(y, spec):
    from scipy.signal import butter, sosfilt, sosfiltfilt
    if spec is None:
        return y
    order, fc, zero = spec
    sos = butter(order, fc, "highpass", fs=16000, output="sos")
    return sosfiltfilt(sos, y) if zero else sosfilt(sos, y)


def _chan_one(args):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import d223_area_pulse_probe as P
    import d225_hb_pulse_head as RR
    import d234_short_frames as D34
    import d235_all_short_frames as D35
    i, f0s, lag = args
    y = np.load(P.CACHE / "eval" / f"{i:05d}.npz")["audio"].astype(np.float64)
    out = {}
    for name, spec in CONDITIONS:
        z = _filter(y, spec)
        for tk, f0 in f0s.items():
            r, st, cc = D35.clip_short(z, f0, RR.KH, lag)
            out[(name, tk)] = (r, D34.pd_short(z, f0, RR.KH), st, cc)
    return i, out


def channel() -> None:
    """The heads' OQ when the synthetic evaluation audio passes a microphone-like high-pass (causal: phase and
    magnitude) or a zero-phase one (magnitude only). The trunk's H is held at the unfiltered clip's, so the shift is
    the phase input's."""
    from concurrent.futures import ProcessPoolExecutor
    P = _mods()
    import d224_pulse_sources as Q
    import d225_hb_pulse_head as RR
    import d227_true_area_head as T7
    import d231_phase_feature_probe as D31
    lag = float(np.load(D31.CACHE / "feat_train.npz")["lag"])
    F0 = dict(np.load(Path("cache/d233") / "f0_eval.npz"))
    me = P._meta("eval")
    ok = me["valid"] & np.all([np.isfinite(F0[f"f0_{tk}"]) for tk in TRUNKS], 0)
    ids = np.flatnonzero(ok)[:N_CHAN]
    jobs = [(int(i), {tk: float(F0[f"f0_{tk}"][i]) for tk in TRUNKS}, lag) for i in ids]
    res = {}
    with ProcessPoolExecutor(16) as ex:
        for i, o in ex.map(_chan_one, jobs, chunksize=4):
            res[i] = o
    truth = T7._truth("eval")["area"][ids]
    oq_true = RR.oq128(truth)
    print(f"channel check: {len(ids)} synthetic evaluation clips; true OQ spread (SD) {np.std(oq_true):.3f}")
    for tk in TRUNKS:
        H = Q._arm_X("eval", f"H_{tk}")[ids]
        base = None
        for name, _ in CONDITIONS:
            feats = {f"{k}_{tk}": np.array([res[i][(name, tk)][j] if res[i][(name, tk)][j] is not None
                                            else np.full(d, np.nan) for i in ids])
                     for j, (k, d) in enumerate((("rps", 2 * RR.KH), ("pd", 2 * (RR.KH - 1)),
                                                 ("st", D31.NST * (1 + 2 * D31.NB)), ("cc", D31.NCC + D31.NSEG + 1)))}
            est = apply_heads(H, feats, tk)
            oq = {arm: RR.oq128(np.nan_to_num(e)) for arm, e in est.items() if arm != "A"}
            if base is None:
                base = oq
                err = {arm: np.sqrt(np.mean((oq[arm] - oq_true) ** 2)) for arm in oq}
                print(f" {tk}: unfiltered OQ RMS error against the truth: " + ", ".join(f"{a} {e:.3f}" for a, e in err.items()))
                continue
            print(f"   {name:18s}: " + "; ".join(
                f"{arm} shift median {np.median(oq[arm] - base[arm]):+.3f}, |shift| median {np.median(np.abs(oq[arm] - base[arm])):.3f}"
                f", 90th {np.percentile(np.abs(oq[arm] - base[arm]), 90):.3f}" for arm in oq))


if __name__ == "__main__":
    {"pilot-egg": pilot_egg, "pilot-trunk": pilot_trunk, "pilot-feats": pilot_feats, "heads": heads,
     "pilot-apply": pilot_apply, "channel": channel}[sys.argv[1]]()
