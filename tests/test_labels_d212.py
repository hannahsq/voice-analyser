"""D-212: consolidate() keeps the labels the renderer stores (length, instantaneous length, 40 source harmonics, the
per-clip length flags), and train() refuses to start when a synthetic training set lacks a label a head trains on."""
import json
import shutil

import numpy as np
import pytest


def _set(tmp_path, name="s", n=4):
    from vocal_analysis.synth.sampler import SynthConfig
    from vocal_analysis.synth.shards import write_set
    from vocal_analysis.train.data import consolidate

    root = write_set(tmp_path / name, n, SynthConfig(duration_s=(2.5, 2.5), p_tube=0.5), seed=3, shard_size=2, workers=1,
                     log=lambda m: None)
    return root, consolidate(root, log=lambda m: None)


def test_consolidate_keeps_derived_labels(tmp_path):
    from vocal_analysis.synth.sampler import SynthConfig, clip_tract
    from vocal_analysis.synth.shards import ShardReader

    root, flat = _set(tmp_path)
    reader = ShardReader(root)
    fo = np.load(flat / "frame_offsets.npy")
    for k in ("length_cm", "length_inst_cm", "source_h_db40"):
        assert np.load(flat / f"label_{k}.npy").dtype == np.float32
    length, from_f0, tube = (np.load(flat / f) for f in ("clip_length_cm.npy", "clip_length_from_f0.npy", "clip_tube.npy"))
    cfg = SynthConfig(**{k: tuple(v) if isinstance(v, list) else v
                         for k, v in json.loads((root / "index.json").read_text())["synth_config"].items()})
    for i in range(4):
        _, lab, meta = reader[i]
        sl = slice(fo[i], fo[i + 1])
        assert np.allclose(np.load(flat / "label_length_cm.npy")[sl], lab["length_cm"])
        assert np.allclose(np.load(flat / "label_length_inst_cm.npy")[sl], lab["length_inst_cm"])
        assert np.allclose(np.load(flat / "label_source_h_db40.npy")[sl], lab["source_h_db40"], atol=1e-4)
        # the flags are vtl_labels.py's (clip_tract, no rendering)
        t_len, t_f0, t_tube = clip_tract(i, cfg, 3)
        assert length[i] == np.float32(t_len) and bool(from_f0[i]) == t_f0 and bool(tube[i]) == t_tube
        assert t_tube == (meta["tract"] == "tube")
        assert np.allclose(np.load(flat / "label_length_cm.npy")[sl], length[i])


def _cfg(flat, **kw):
    from vocal_analysis.train.teacher import TrainConfig

    return TrainConfig(data=str(flat.parent), **kw)


def test_check_labels(tmp_path):
    from vocal_analysis.train.teacher import check_labels

    root, flat = _set(tmp_path)
    check_labels(_cfg(flat, vtl="new", vtl_inst=True, source="x"), flat, log=lambda m: None)
    (flat / "label_length_cm.npy").unlink()
    with pytest.raises(FileNotFoundError, match="label_length_cm"):
        check_labels(_cfg(flat, vtl="new"), flat, log=lambda m: None)
    check_labels(_cfg(flat, vtl="new", allow_missing_labels=("vtl",)), flat, log=lambda m: None)
    check_labels(_cfg(flat), flat, log=lambda m: None)  # no head needs it
    with pytest.raises(FileNotFoundError, match="obs_sig"):
        check_labels(_cfg(flat), flat, obs=True, log=lambda m: None)


def test_check_labels_replacement_set(tmp_path):
    """D-211's case: the main set has the length labels but is only validated on; the replacement set lacks them."""
    from vocal_analysis.train.teacher import check_labels

    _, flat = _set(tmp_path, "main")
    xroot, xflat = _set(tmp_path, "extra")
    for f in ("label_length_cm.npy", "clip_tube.npy", "clip_length_from_f0.npy"):
        (xflat / f).unlink()
    kw = dict(vtl="new", synth_extra=(str(xroot),), synth_extra_replace=True)
    with pytest.raises(FileNotFoundError, match="extra"):
        check_labels(_cfg(flat, **kw), flat, log=lambda m: None)
    # an added (not replacing) extra set is checked too
    with pytest.raises(FileNotFoundError, match="extra"):
        check_labels(_cfg(flat, **{**kw, "synth_extra_replace": False}), flat, log=lambda m: None)
    shutil.rmtree(xflat)  # re-consolidated by the check: the shards still hold the labels
    check_labels(_cfg(flat, **kw), flat, log=lambda m: None)


def test_check_labels_extra_acoustic(tmp_path):
    from vocal_analysis.train.teacher import check_labels

    _, flat = _set(tmp_path, "main")
    xroot, xflat = _set(tmp_path, "extra")
    kw = dict(synth_extra=(str(xroot),), synth_extra_replace=True, extra_acoustic_labels=True)
    if not (xflat / "label_formants_acoustic.npy").exists():
        with pytest.raises(FileNotFoundError, match="formants_acoustic"):
            check_labels(_cfg(flat, **kw), flat, log=lambda m: None)
    else:
        check_labels(_cfg(flat, **kw), flat, log=lambda m: None)
