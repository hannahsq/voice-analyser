"""Real-time vocal analysis pipeline (MK II). See docs/voice-analyser-mk2-plan.md.

Since D-164 the synthesisers, the resynthesis render path and the back end live in the `vocal-synth` package. Their old
import paths stay valid: `vocal_analysis.synth[.x]`, `vocal_analysis.backend[.x]` and `vocal_analysis.resynth.{render,
tracks,inverse,audio}` are aliases of the same module objects in `vocal_synth`, so every older script and decision's code
path runs unchanged.
"""

import importlib
import importlib.abc
import importlib.util
import sys

__version__ = "0.0.1"

_PACKAGES = {"vocal_analysis.synth": "vocal_synth.synth", "vocal_analysis.backend": "vocal_synth.backend"}
_RESYNTH = "vocal_analysis.resynth."
_RESYNTH_MOVED = frozenset(("render", "tracks", "inverse", "audio"))


def _target(name: str) -> str | None:
    for alias, real in _PACKAGES.items():
        if name == alias or name.startswith(alias + "."):
            return real + name[len(alias):]
    if name.startswith(_RESYNTH) and name[len(_RESYNTH):].split(".")[0] in _RESYNTH_MOVED:
        return "vocal_synth.resynth." + name[len(_RESYNTH):]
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

    def exec_module(self, module):
        # importlib sets __spec__ to the alias's spec even on a module it did not create; put the real one back, so
        # the module's relative imports keep resolving inside vocal_synth (__package__ and __spec__.parent agree)
        for alias, real in self._real_specs.items():
            if real.name == module.__name__:
                module.__spec__ = real


if not any(isinstance(f, _Alias) for f in sys.meta_path):
    sys.meta_path.insert(0, _Alias())
