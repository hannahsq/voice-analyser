"""voice-analyser-bench's model adapter for voice-analyser's teachers (D-164; the protocol is in voice_analyser_bench/model.py).

`vocal_analysis` sets VOICE_ANALYSER_BENCH_ADAPTER to this module when imported, so the probes and the acceptance scorer call
the same `load_teacher` and `analyse` they called before the split. The optional attributes keep the gold sets' cache
keys and descriptions as `eval/teacher_eval.py` made them (D-164 amendment 1).
"""

from __future__ import annotations

from pathlib import Path

from .models.infer import DEFAULT_WINDOW, analyse  # noqa: F401  (analyse(model, audio, device, sr, window_frames))


def load(checkpoint: str, device):
    return load_with_info(checkpoint, device)[0]


def load_with_info(checkpoint: str, device):
    """(model, checkpoint dict); the dict's "step" goes into the description."""
    from .models.infer import load_teacher

    return load_teacher(checkpoint, device)


def version_tag() -> str:
    """"-fp32" unless $VA_EVAL_BF16=1: fp32 and bf16 results are cached apart."""
    from .models.infer import eval_bf16

    return "" if eval_bf16() else "-fp32"


def describe(checkpoint: str, step, version: str) -> str:
    ema = " (EMA)" if checkpoint.endswith("#ema") else ""
    return (f"teacher {Path(checkpoint.removesuffix('#ema')).parent.name}{ema} step {step} (sha {version}), "
            "trained on synthetic data only")
