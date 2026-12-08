"""D-212: shared helpers for analysis scripts (scripts/analysis/), for what the scripts kept re-typing: cents, cluster
bootstrap intervals, paired differences, decision rules, reading the paired reports, writing txt + json reports, worker
counts. Earlier scripts keep their own copies (they are the record of what was reported); new ones use these.

The choices that used to vary silently between scripts are arguments here, with no defaults where they matter: the
resampling unit, whether a NaN statistic is dropped or kept, and whether an error is signed.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------------------- cents

def cents(est, ref, *, signed: bool) -> np.ndarray:
    """1200 log2(est / ref); |.| unless signed. Non-positive or non-finite inputs give NaN (not -inf or a warning)."""
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    ok = (est > 0) & (ref > 0) & np.isfinite(est) & np.isfinite(ref)
    out = np.full(np.broadcast(est, ref).shape, np.nan)
    e, r = np.broadcast_arrays(est, ref)
    out[ok] = 1200.0 * np.log2(e[ok] / r[ok])
    return out if signed else np.abs(out)


# ----------------------------------------------------------------------------- bootstrap

def cluster_draws(units, n: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
    """Row indices for n cluster-bootstrap resamples: each draws len(unique units) units with replacement (sorted unique
    units, one rng.choice per resample) and concatenates every drawn unit's rows, so a unit drawn twice counts twice.
    Pass the same draws to every statistic of a comparison to pair them."""
    units = np.asarray(units)
    u = np.unique(units)
    idx = {k: np.flatnonzero(units == k) for k in u}
    for _ in range(n):
        yield np.concatenate([idx[k] for k in rng.choice(u, len(u))])


@dataclass(frozen=True)
class CI:
    point: float
    lo: float
    hi: float
    n_units: int
    n_dropped: int = 0  # resamples whose statistic was NaN (nan="drop")

    def fmt(self, digits: int = 1, signed: bool = True) -> str:
        f = f"{{:{'+' if signed else ''}.{digits}f}}"
        return f"{f.format(self.point)} [{f.format(self.lo)}, {f.format(self.hi)}]"


def bootstrap(stat: Callable[[np.ndarray], float], units, *, n: int, seed, nan: str, level: float = 0.95,
              draws: list[np.ndarray] | None = None) -> CI:
    """Percentile interval of stat(row indices) over cluster resamples of `units` (one unit label per row: speaker,
    recording, clip...). nan: "drop" ignores resamples whose statistic is NaN (counted in n_dropped), "propagate" makes
    the interval NaN if any is. `draws` reuses given resamples (cluster_draws), e.g. to pair two statistics."""
    if nan not in ("drop", "propagate"):
        raise ValueError("nan: 'drop' or 'propagate'")
    units = np.asarray(units)
    if draws is None:
        draws = list(cluster_draws(units, n, np.random.default_rng(seed)))
    b = np.array([stat(ix) for ix in draws], float)
    a = (1 - level) / 2 * 100
    if nan == "drop":
        fin = np.isfinite(b)
        lo, hi = np.percentile(b[fin], [a, 100 - a]) if fin.any() else (np.nan, np.nan)
        dropped = int((~fin).sum())
    else:
        lo, hi = np.percentile(b, [a, 100 - a])
        dropped = 0
    return CI(float(stat(np.arange(len(units)))), float(lo), float(hi), len(np.unique(units)), dropped)


def paired_diff(a, b, units, *, stat: Callable[[np.ndarray], float], n: int, seed, nan: str,
                level: float = 0.95) -> CI:
    """stat(b) - stat(a) on rows aligned between a and b (same item, two models), resampled together by unit."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape[0] != b.shape[0] or a.shape[0] != len(units):
        raise ValueError("a, b and units must be row-aligned")
    return bootstrap(lambda ix: stat(b[ix]) - stat(a[ix]), units, n=n, seed=seed, nan=nan, level=level)


# ----------------------------------------------------------------------------- decision rules

def rule(point: float, lo: float, hi: float, *, bar: float, direction: str) -> bool:
    """A pre-registered "effect at least the bar, interval clear of 0" rule. direction "up": point >= bar and lo > 0;
    "down": point <= bar and hi < 0 (bar negative for a reduction); "either": |point| >= |bar| with the interval clear
    of 0 on the point's side. NaN anywhere fails."""
    if not all(np.isfinite(v) for v in (point, lo, hi, bar)):
        return False
    if direction == "up":
        return point >= bar and lo > 0
    if direction == "down":
        return point <= bar and hi < 0
    if direction == "either":
        return abs(point) >= abs(bar) and (lo > 0 if point > 0 else hi < 0)
    raise ValueError("direction: 'up', 'down' or 'either'")


# ----------------------------------------------------------------------------- paired reports

_ROW = re.compile(r"^\s+(?P<label>\S.*?)\s*:\s+(?P<a>[+-]?[\d.]+|nan)\s+(?P<b>[+-]?[\d.]+|nan)\s+diff\s+(?P<diff>[+-]?[\d.]+|nan)"
                  r"\s+\[(?P<lo>[+-]?[\d.]+|nan),\s*(?P<hi>[+-]?[\d.]+|nan)\]\s*(?P<verdict>[^(]*?)\s*(?:\(n (?P<n>\d+)\))?\s*$")


def read_paired(path) -> dict[str, dict[str, dict]]:
    """m2_paired.py / m2_paired_sub.py's text report -> {section: {row label: {a, b, diff, lo, hi, verdict, n}}}.
    A section is a non-indented line ("Hillenbrand, X vs Y (...)" -> "Hillenbrand"); rows are its indented lines with a
    diff and an interval. Progress lines and anything else are skipped. Raises if no row is found."""
    out: dict[str, dict[str, dict]] = {}
    section = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line and not line[0].isspace():
            section = line.split(",")[0].strip()
            continue
        m = _ROW.match(line)
        if m and section is not None:
            d = m.groupdict()
            out.setdefault(section, {})[d["label"]] = {
                **{k: float(d[k]) for k in ("a", "b", "diff", "lo", "hi")},
                "verdict": d["verdict"].strip(), "n": int(d["n"]) if d["n"] else None}
    if not out:
        raise ValueError(f"{path}: no paired rows found")
    return out


# ----------------------------------------------------------------------------- reports and plumbing

def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, CI):
        return {"point": o.point, "lo": o.lo, "hi": o.hi, "n_units": o.n_units, "n_dropped": o.n_dropped}
    if isinstance(o, Path):
        return o.as_posix()  # the same on every machine
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def write_report(stem, text: str | list[str], data: dict) -> tuple[Path, Path]:
    """stem.txt (text, UTF-8, ending in a newline) and stem.json (data; numpy scalars and arrays, CI and Path converted;
    indent 1). Creates the directory. Returns both paths."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    txt, js = stem.with_suffix(".txt"), stem.with_suffix(".json")
    body = text if isinstance(text, str) else "\n".join(text)
    txt.write_text(body if body.endswith("\n") else body + "\n", encoding="utf-8")
    js.write_text(json.dumps(data, indent=1, default=_jsonable, ensure_ascii=False) + "\n", encoding="utf-8")
    return txt, js


def workers(default: int, env: str = "VA_WORKERS") -> int:
    """Worker count for a process pool: the environment variable if set (0 or 1: serial), else `default`."""
    v = os.environ.get(env)
    return max(int(v), 1) if v not in (None, "") else default
