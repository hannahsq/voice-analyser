"""Real-time vocal analysis pipeline (MK II). See docs/voice-analyser-mk2-plan.md.

Since D-164 the synthesisers, the resynthesis render path and the back end live in the `voice-analyser-synth` package, and the
evaluation code (gold-set loaders, tiers, metrics, references, probes, baselines, manifests, config, device) in
`voice-analyser-bench`. Their old import paths stay valid as aliases of the same module objects (`_PACKAGES`, `_PARTIAL`), so
every older script and decision's code path runs unchanged.
"""

import importlib
import importlib.abc
import importlib.util
import os
import sys

__version__ = "0.0.1"

# whole packages or modules: old name -> new name (a prefix match, so submodules follow)
_PACKAGES = {
    "vocal_analysis.synth": "voice_analyser_synth.synth",
    "vocal_analysis.backend": "voice_analyser_synth.backend",
    "vocal_analysis.baselines": "voice_analyser_bench.baselines",
    "vocal_analysis.config": "voice_analyser_bench.config",
    "vocal_analysis.device": "voice_analyser_bench.device",
    "vocal_analysis.model": "voice_analyser_bench.model",  # the probes' `from ...model import` when run as `-m vocal_analysis...`
    "vocal_analysis.data.manifest": "voice_analyser_bench.data.manifest",
    "vocal_analysis.data.download": "voice_analyser_bench.data.download",
    "vocal_analysis.eval.teacher_eval": "voice_analyser_bench.eval.model_eval",  # D-164 amendment 1: moved and renamed
}
# packages that stay here but had some submodules moved: package -> (new package, moved submodules)
_PARTIAL = {
    "vocal_analysis.resynth": ("voice_analyser_synth.resynth", frozenset(("render", "tracks", "inverse", "audio"))),
    "vocal_analysis.eval": ("voice_analyser_bench.eval", frozenset(("datasets", "probes", "tiers", "metrics", "phonation",
                                                           "closed_phase", "qcp", "invariance", "report"))),
}


def _target(name: str) -> str | None:
    for alias, real in _PACKAGES.items():
        if name == alias or name.startswith(alias + "."):
            return real + name[len(alias):]
    for alias, (real, moved) in _PARTIAL.items():
        if name.startswith(alias + ".") and name[len(alias) + 1:].split(".")[0] in moved:
            return real + name[len(alias):]
    return None


class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolves an old path to the moved module itself (one object under two names, so patching and isinstance agree)."""

    def find_spec(self, name, path=None, target=None):
        real = _target(name)
        if real is None:
            return None
        module = importlib.import_module(real)
        return importlib.util.spec_from_loader(name, self, is_package=hasattr(module, "__path__"))

    def __init__(self):
        self._real_specs = {}

    def create_module(self, spec):
        module = importlib.import_module(_target(spec.name))
        self._real_specs[spec.name] = module.__spec__
        return module

    def get_code(self, fullname):
        """For `python -m <old path>` (runpy runs the moved module's own code as __main__)."""
        real = _target(fullname)
        return importlib.util.find_spec(real).loader.get_code(real)

    def is_package(self, fullname):
        return hasattr(importlib.import_module(_target(fullname)), "__path__")

    def exec_module(self, module):
        # importlib sets __spec__ to the alias's spec even on a module it did not create; put the real one back, so
        # the module's relative imports keep resolving inside voice_analyser_synth (__package__ and __spec__.parent agree)
        for alias, real in self._real_specs.items():
            if real.name == module.__name__:
                module.__spec__ = real


if not any(isinstance(f, _Alias) for f in sys.meta_path):
    sys.meta_path.insert(0, _Alias())

# voice-analyser-bench scores models through an adapter (voice_analyser_bench/model.py); ours wraps models.infer. An environment
# variable, so worker processes inherit it; a value already set wins
os.environ.setdefault("VOICE_ANALYSER_BENCH_ADAPTER", "vocal_analysis.bench_adapter")
