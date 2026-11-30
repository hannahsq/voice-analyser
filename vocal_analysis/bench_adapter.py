"""voice-bench's model adapter for voice-analyser's teachers (D-164; the protocol is in voice_bench/model.py).

`vocal_analysis` sets VOICE_BENCH_ADAPTER to this module when imported, so the probes and the acceptance scorer call
the same `load_teacher` and `analyse` they called before the split.
"""

from __future__ import annotations

from .models.infer import analyse  # noqa: F401  (the protocol's analyse(model, audio, device, sr, window_frames))


def load(checkpoint: str, device):
    from .models.infer import load_teacher

    return load_teacher(checkpoint, device)[0]
