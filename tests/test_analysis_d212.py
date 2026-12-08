"""D-212: vocal_analysis.analysis, checked against the copies the scripts already used."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from vocal_analysis import analysis as A

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("VA_ROOT", ROOT))  # caches live in the main checkout, not a worktree


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/analysis" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_cents():
    assert A.cents(200.0, 100.0, signed=True) == pytest.approx(1200)
    assert A.cents([100.0, 50.0], 100.0, signed=False) == pytest.approx([0, 1200])
    assert A.cents([100.0, 50.0], 100.0, signed=True) == pytest.approx([0, -1200])
    with np.errstate(all="raise"):  # no warnings either
        r = A.cents([0.0, -1.0, np.nan, 100.0], [100.0, 100.0, 100.0, 0.0], signed=True)
    assert np.isnan(r).all()


def test_cluster_draws_match_d211_score():
    """The same resamples as d211_score._boot_groups (D-211's rules) for the same generator."""
    s = _script("d211_score")
    g = np.repeat(np.arange(30), 3)[np.random.default_rng(5).permutation(90)]
    ref = list(s._boot_groups(g, np.random.default_rng(211)))
    new = list(A.cluster_draws(g, s.N_BOOT, np.random.default_rng(211)))
    assert len(ref) == len(new) and all(np.array_equal(a, b) for a, b in zip(ref, new))


def test_bootstrap_counts_repeated_units():
    """A unit drawn twice contributes its rows twice (np.isin on the drawn units would count it once)."""
    units = np.array([0, 1, 2, 3])
    sizes = [len(ix) for ix in A.cluster_draws(units, 200, np.random.default_rng(0))]
    assert set(sizes) == {4}  # always n units' worth of rows, duplicates included


def test_bootstrap_nan_policy():
    units = np.arange(20)
    x = np.r_[np.full(19, 1.0), np.nan]
    drop = A.bootstrap(lambda ix: np.mean(x[ix]), units, n=200, seed=0, nan="drop")
    assert drop.lo == drop.hi == 1.0 and drop.n_dropped > 0 and np.isnan(drop.point)
    prop = A.bootstrap(lambda ix: np.mean(x[ix]), units, n=200, seed=0, nan="propagate")
    assert np.isnan(prop.lo) and np.isnan(prop.hi)
    with pytest.raises(ValueError):
        A.bootstrap(np.mean, units, n=10, seed=0, nan="ignore")


def test_paired_diff():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 60)
    b = a + 0.5
    ci = A.paired_diff(a, b, np.arange(60) // 3, stat=np.median, n=500, seed=0, nan="propagate")
    assert ci.point == pytest.approx(0.5) and ci.lo == pytest.approx(0.5) and ci.hi == pytest.approx(0.5)
    assert ci.n_units == 20 and ci.fmt(2) == "+0.50 [+0.50, +0.50]"


def test_rule():
    assert A.rule(0.06, 0.01, 0.1, bar=0.05, direction="up")
    assert not A.rule(0.06, -0.01, 0.1, bar=0.05, direction="up")
    assert A.rule(-16, -20, -3, bar=-15, direction="down")
    assert not A.rule(-14, -20, -3, bar=-15, direction="down")
    assert A.rule(-2.5, -3, -1, bar=2.0, direction="either") and A.rule(2.5, 1, 3, bar=2.0, direction="either")
    assert not A.rule(np.nan, 0, 1, bar=0, direction="up")
    with pytest.raises(ValueError):
        A.rule(1, 0, 2, bar=0, direction="sideways")


PAIRED = """\
  [d114_s1/ptdb_tug] 1500/1579  (RTF 0.022)
tiers: dev

Hillenbrand, d040_5b_s1_b20k vs d114_s1 (paired speaker bootstrap, 95 %)
  F1 MAE women   :    44.4    41.6  diff   -2.8 [-3.5, -2.1]  better
  F1 MAE all     :    39.1    37.5  diff   -1.5 [-2.0, -1.1]  better
  F2 DR  all     :    98.2    98.3  diff   +0.1 [-0.1, +0.3]  within noise

PTDB-TUG f0 RPA, d040_5b_s1_b20k vs d114_s1
  all frames    :  87.4  87.4  diff  -0.0 [-0.0, +0.0]  within noise  (n 154653)
  modal < 85 Hz :  86.9  86.9  diff  +0.0 [-0.0, +0.4]  within noise  (n 11014)
"""


def test_read_paired(tmp_path):
    p = tmp_path / "x_vs_y.txt"
    p.write_text(PAIRED, encoding="utf-8")
    r = A.read_paired(p)
    assert set(r) == {"Hillenbrand", "PTDB-TUG f0 RPA"}
    assert r["Hillenbrand"]["F1 MAE all"] == {"a": 39.1, "b": 37.5, "diff": -1.5, "lo": -2.0, "hi": -1.1,
                                              "verdict": "better", "n": None}
    assert r["PTDB-TUG f0 RPA"]["modal < 85 Hz"]["n"] == 11014
    assert r["PTDB-TUG f0 RPA"]["all frames"]["verdict"] == "within noise"
    # the decide_*.py scripts' regex gives the same diffs
    import re
    for key, sec in (("F1 MAE all", "Hillenbrand"), ("all frames", "PTDB-TUG f0 RPA")):
        old = float(re.search(rf"{key}\s*:.*?diff\s+([+-][\d.]+)", PAIRED).group(1))
        assert r[sec][key]["diff"] == old


def test_read_paired_committed_reports():
    files = sorted((ROOT / "reports/analysis/paired").rglob("*_vs_*.txt"))
    if not files:
        pytest.skip("no committed paired reports")
    n = 0
    for f in files:
        try:
            r = A.read_paired(f)
        except ValueError:
            continue  # an old format, or a failed run's log
        n += 1
        for sec in r.values():
            for row in sec.values():
                assert row["lo"] <= row["hi"] or np.isnan(row["lo"])
    assert n > 0


def test_write_report(tmp_path):
    ci = A.CI(1.0, 0.5, 1.5, 10)
    t, j = A.write_report(tmp_path / "sub" / "r", ["line 1", "línea 2"],
                          {"x": np.float32(1.5), "a": np.arange(3), "ci": ci, "p": Path("a/b")})
    assert t.read_text(encoding="utf-8") == "line 1\nlínea 2\n"
    assert json.loads(j.read_text(encoding="utf-8")) == {"x": 1.5, "a": [0, 1, 2], "p": "a/b",
                                                         "ci": {"point": 1.0, "lo": 0.5, "hi": 1.5, "n_units": 10,
                                                                "n_dropped": 0}}


def test_workers(monkeypatch):
    monkeypatch.delenv("VA_WORKERS", raising=False)
    assert A.workers(8) == 8
    monkeypatch.setenv("VA_WORKERS", "0")
    assert A.workers(8) == 1
    monkeypatch.setenv("X_W", "3")
    assert A.workers(8, env="X_W") == 3


def test_reproduces_d211_bar_cluster_interval():
    """d211_bar.py's corrected (cluster bootstrap) seed-difference interval on D-203's C clips."""
    if not (DATA_ROOT / "cache/d203/labels").exists():
        pytest.skip("cache/d203 not here (set VA_ROOT)")
    L = {}
    for p in sorted((DATA_ROOT / "cache/d203/labels").glob("*.npz")):
        z = np.load(p)
        L[int(p.stem)] = (z["Fa"][:4], float(z["residual"]))
    e = {}
    for s in (1, 2):
        z = np.load(DATA_ROOT / f"cache/d203/feat_s{s}_C.npz")
        e[s] = np.array([np.nan if int(i) not in L or k == 0 or L[int(i)][1] > 0.01
                         else abs(1200 * np.log2(f[0] / L[int(i)][0][0])) for i, f, k in zip(z["ids"], z["F"], z["n"])])
    ok = np.isfinite(e[2] - e[1])
    units = np.arange(len(ok))[ok] // 2
    a, b = e[1][ok], e[2][ok]
    ci = A.bootstrap(lambda ix: np.nanmedian(b[ix]) - np.nanmedian(a[ix]), units, n=500, seed=1, nan="propagate")
    assert (round(ci.point, 1), round(ci.lo, 1), round(ci.hi, 1)) == (0.2, -1.6, 2.0)
