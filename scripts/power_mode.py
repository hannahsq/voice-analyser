"""Read or set Windows' power-mode slider (the overlay on the active power plan), without admin rights.

    python scripts/power_mode.py                  -> prints the current mode
    python scripts/power_mode.py efficiency       -> Best power efficiency (GPU, or GPU + CPU work)
    python scripts/power_mode.py balanced         -> Balanced (mainly CPU work)
    python scripts/power_mode.py performance      -> Best performance (very bursty loads only)

Chains call it at phase boundaries; each switch is read back and appended to runs/orchestrator.log.
Hannah's rule (2026-12-10): efficiency for GPU or GPU + CPU work, balanced or higher for mainly CPU work. The setting is
machine-wide; G-Helper sets the same slider when its mode changes.
"""

from __future__ import annotations

import ctypes
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODES = {
    "efficiency": "961cc777-2547-4f9d-8174-7d86181b8a7a",
    "balanced": "00000000-0000-0000-0000-000000000000",
    "performance": "ded574b5-45a0-4f42-8737-46345c09c238",
}


class GUID(ctypes.Structure):
    _fields_ = [("data", ctypes.c_ubyte * 16)]

    @classmethod
    def of(cls, s: str) -> "GUID":
        g = cls()
        ctypes.memmove(g.data, uuid.UUID(s).bytes_le, 16)
        return g

    def __str__(self) -> str:
        return str(uuid.UUID(bytes_le=bytes(self.data)))


def _pp():
    return ctypes.WinDLL("powrprof.dll")


def get() -> str:
    g = GUID()
    rc = _pp().PowerGetEffectiveOverlayScheme(ctypes.byref(g))
    if rc != 0:
        raise OSError(f"PowerGetEffectiveOverlayScheme returned {rc}")
    s = str(g)
    return next((k for k, v in MODES.items() if v == s), s)


def set_mode(name: str) -> str:
    rc = _pp().PowerSetActiveOverlayScheme(GUID.of(MODES[name]))
    if rc != 0:
        raise OSError(f"PowerSetActiveOverlayScheme returned {rc}")
    now = get()
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} power mode -> {name} (read back: {now})"
    with open(ROOT / "runs/orchestrator.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")
    return now


def main():
    if len(sys.argv) < 2:
        print(get())
        return
    name = sys.argv[1]
    if name not in MODES:
        raise SystemExit(__doc__)
    now = set_mode(name)
    print(now)
    if now != name:
        raise SystemExit(f"power mode is {now}, not {name}")


if __name__ == "__main__":
    main()
