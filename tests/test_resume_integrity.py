"""Resume integrity: request fingerprinting and checkpoint state consistency.

An existing export output only counts as "already done" for the *same*
request. These tests pin the fingerprint gate on both layouts and the
combined-checkpoint consistency rules (ok-only, arrays-present, stale-model
cleanup).
"""

import json
import os

import numpy as np
import pytest

from rs_embed.core import registry
from rs_embed.core.embedding import Embedding
from rs_embed.core.specs import OutputSpec, PointBuffer, TemporalSpec
from rs_embed.core.types import ExportConfig, ExportTarget
from rs_embed.pipelines.checkpoint import CheckpointManager
from rs_embed.tools.runtime import get_embedder_bundle_cached


@pytest.fixture(autouse=True)
def clean_registry():
    registry._REGISTRY.clear()
    get_embedder_bundle_cached.cache_clear()
    yield
    registry._REGISTRY.clear()


def _register_counting_model(name: str):
    class _Dummy:
        calls = 0

        def describe(self):
            return {"type": "precomputed", "backend": ["local"], "output": ["pooled"]}

        def get_embedding(
            self,
            *,
            spatial,
            temporal,
            sensor,
            output,
            backend,
            device="auto",
            input_chw=None,
        ):
            _Dummy.calls += 1
            return Embedding(data=np.array([1.0], dtype=np.float32), meta={})

    registry.register(name)(_Dummy)
    return _Dummy


_SPATIALS = [PointBuffer(lon=0, lat=0, buffer_m=10), PointBuffer(lon=1, lat=1, buffer_m=10)]


def _export(out, *, model: str, temporal=None, resume=False, per_item=True):
    import rs_embed.api as api

    return api.export_batch(
        spatials=_SPATIALS,
        temporal=temporal or TemporalSpec.year(2022),
        models=[model],
        target=(ExportTarget.per_item(str(out)) if per_item else ExportTarget.combined(str(out))),
        config=ExportConfig(
            save_inputs=False, save_embeddings=True, resume=resume, show_progress=False
        ),
        backend="local",
        output=OutputSpec.pooled(),
    )


# ── per-item fingerprint gate ─────────────────────────────────────────


def test_per_item_resume_recomputes_when_request_changed(tmp_path):
    """resume=True must not reuse files written by a different request."""
    dummy = _register_counting_model("dummy_fp_item")
    out = tmp_path / "d"

    _export(out, model="dummy_fp_item")
    assert dummy.calls == 2

    second = _export(out, model="dummy_fp_item", temporal=TemporalSpec.year(2023), resume=True)
    assert dummy.calls == 4
    assert not any(m.get("resume_skipped") for m in second)


def test_per_item_resume_skips_only_matching_request(tmp_path):
    """Identical request → skip (resume still works after the fingerprint gate)."""
    dummy = _register_counting_model("dummy_fp_item_same")
    out = tmp_path / "d"

    _export(out, model="dummy_fp_item_same")
    second = _export(out, model="dummy_fp_item_same", resume=True)
    assert dummy.calls == 2
    assert all(m.get("resume_skipped") for m in second)


# ── combined fingerprint gate ─────────────────────────────────────────


def test_combined_completed_resume_requires_matching_request(tmp_path):
    """A complete combined file for a different request must be re-exported."""
    dummy = _register_counting_model("dummy_fp_comb")
    out = tmp_path / "c.npz"

    _export(out, model="dummy_fp_comb", per_item=False)
    assert dummy.calls == 2

    second = _export(
        out, model="dummy_fp_comb", temporal=TemporalSpec.year(2023), resume=True, per_item=False
    )
    assert dummy.calls == 4
    assert not second.get("resume_skipped")


def test_combined_completed_resume_ignores_missing_sidecar(tmp_path):
    """out_file exists but the sidecar is missing/corrupt → re-export, not 'skipped'."""
    dummy = _register_counting_model("dummy_fp_sidecar")
    out = tmp_path / "c.npz"

    _export(out, model="dummy_fp_sidecar", per_item=False)
    os.remove(tmp_path / "c.json")

    second = _export(out, model="dummy_fp_sidecar", resume=True, per_item=False)
    assert dummy.calls == 4
    assert not second.get("resume_skipped")
    assert second.get("status") == "ok"


def test_combined_completed_resume_skips_matching_request(tmp_path):
    dummy = _register_counting_model("dummy_fp_comb_same")
    out = tmp_path / "c.npz"

    _export(out, model="dummy_fp_comb_same", per_item=False)
    second = _export(out, model="dummy_fp_comb_same", resume=True, per_item=False)
    assert dummy.calls == 2
    assert second.get("resume_skipped")


# ── combined_init_state consistency (unit) ────────────────────────────


def _write_checkpoint(tmp_path, *, manifest: dict, arrays: dict[str, np.ndarray]):
    out = str(tmp_path / "c.npz")
    with open(out, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    with open(tmp_path / "c.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    return out


def _init_state(out, *, fingerprint="fp"):
    mgr = CheckpointManager(
        ExportTarget.combined(out), ExportConfig(format="npz", resume=True, show_progress=False)
    )
    return mgr.combined_init_state(
        spatials=_SPATIALS,
        temporal=None,
        output=OutputSpec.pooled(),
        backend="local",
        device="cpu",
        models=["m1", "m2"],
        out_path=out,
        fingerprint=fingerprint,
    )


def _ckpt_manifest(*model_entries, fingerprint="fp"):
    return {
        "resume_incomplete": True,
        "request_fingerprint": fingerprint,
        "models": list(model_entries),
    }


_OK_M1 = {
    "model": "m1",
    "status": "ok",
    "embeddings": {"npz_key": "embeddings__m1"},
    "inputs": None,
}


def test_init_state_keeps_ok_model_with_arrays(tmp_path):
    out = _write_checkpoint(
        tmp_path,
        manifest=_ckpt_manifest(_OK_M1),
        arrays={"embeddings__m1": np.zeros((2, 4), dtype=np.float32)},
    )
    arrays, manifest, pending, _ = _init_state(out)
    assert pending == ["m2"]
    assert [m["model"] for m in manifest["models"]] == ["m1"]
    assert "embeddings__m1" in arrays


def test_init_state_rejects_fingerprint_mismatch(tmp_path):
    """A checkpoint from a different request must not be spliced in."""
    out = _write_checkpoint(
        tmp_path,
        manifest=_ckpt_manifest(_OK_M1, fingerprint="other"),
        arrays={"embeddings__m1": np.zeros((2, 4), dtype=np.float32)},
    )
    with pytest.warns(UserWarning, match="different export request"):
        arrays, manifest, pending, _ = _init_state(out)
    assert pending == ["m1", "m2"]
    assert manifest["models"] == []
    assert arrays == {}
    assert manifest["request_fingerprint"] == "fp"


def test_init_state_reruns_partial_model(tmp_path):
    """'partial' is not complete: its failed points must be retried."""
    entry = dict(_OK_M1, status="partial")
    out = _write_checkpoint(
        tmp_path,
        manifest=_ckpt_manifest(entry),
        arrays={"embeddings__m1": np.zeros((2, 4), dtype=np.float32)},
    )
    _, manifest, pending, _ = _init_state(out)
    assert pending == ["m1", "m2"]
    assert manifest["models"] == []


def test_init_state_reruns_ok_model_with_missing_arrays(tmp_path):
    """A manifest entry whose referenced arrays are gone is not complete."""
    out = _write_checkpoint(
        tmp_path,
        manifest=_ckpt_manifest(_OK_M1),
        arrays={"unrelated": np.zeros(2, dtype=np.float32)},
    )
    _, manifest, pending, _ = _init_state(out)
    assert pending == ["m1", "m2"]
    assert manifest["models"] == []


def test_init_state_reruns_all_when_arrays_unreadable(tmp_path):
    """Corrupt checkpoint arrays → nothing can be trusted as complete."""
    out = _write_checkpoint(tmp_path, manifest=_ckpt_manifest(_OK_M1), arrays={})
    with open(out, "wb") as f:
        f.write(b"not an npz")
    with pytest.warns(UserWarning, match="Could not load checkpoint arrays"):
        _, manifest, pending, _ = _init_state(out)
    assert pending == ["m1", "m2"]
    assert manifest["models"] == []


def test_init_state_drops_arrays_of_removed_models(tmp_path):
    """Arrays of models no longer in the request must not leak into the file."""
    removed = {
        "model": "gone",
        "status": "ok",
        "embeddings": {"npz_key": "embeddings__gone"},
        "inputs": None,
    }
    out = _write_checkpoint(
        tmp_path,
        manifest=_ckpt_manifest(_OK_M1, removed),
        arrays={
            "embeddings__m1": np.zeros((2, 4), dtype=np.float32),
            "embeddings__gone": np.ones((2, 4), dtype=np.float32),
        },
    )
    arrays, manifest, pending, _ = _init_state(out)
    assert "embeddings__gone" not in arrays
    assert "embeddings__m1" in arrays
    assert pending == ["m2"]


@pytest.mark.parametrize(
    ("model_type", "input_prep", "expect_change"),
    [
        ("onthefly", None, True),  # default tile prep: affected
        ("onthefly", "auto", True),
        ("onthefly", "resize", True),  # the ROI crop changed under resize too
        ("precomputed", None, False),  # precomputed models do not tile
    ],
)
def test_request_fingerprint_tracks_input_prep_version_only_when_it_matters(
    monkeypatch, model_type, input_prep, expect_change
):
    """Resume must drop outputs from an older input_prep version, and only those."""
    from types import SimpleNamespace

    from rs_embed.core.types import ModelConfig
    from rs_embed.tools import manifest

    config = SimpleNamespace(
        format="npz", save_inputs=False, save_embeddings=True, input_prep=input_prep
    )
    models = [ModelConfig(name="m", backend="gee", model_type=model_type)]

    def _fp():
        return manifest.export_request_fingerprint(
            models=models, temporal=None, output=OutputSpec.pooled(), config=config
        )

    before = _fp()
    monkeypatch.setattr(manifest, "INPUT_PREP_VERSION", manifest.INPUT_PREP_VERSION + 1)
    assert (_fp() != before) is expect_change


def test_request_fingerprint_tracks_a_models_output_revision():
    """A model whose embeddings changed bumps ``_output_revision``: resume must
    re-run its earlier outputs. Revision 0 leaves fingerprints as they were."""
    from types import SimpleNamespace

    from rs_embed.core.types import ModelConfig
    from rs_embed.tools import manifest

    config = SimpleNamespace(format="npz", save_inputs=False, save_embeddings=True, input_prep=None)

    def _fp(**kw):
        return manifest.export_request_fingerprint(
            models=[ModelConfig(name="m", backend="gee", model_type="onthefly", **kw)],
            temporal=None,
            output=OutputSpec.pooled(),
            config=config,
        )

    assert _fp(output_revision=0) == _fp()
    assert "output_revision" not in manifest._model_fingerprint_fields(
        ModelConfig(name="m", backend="gee")
    )
    assert len({_fp(), _fp(output_revision=1), _fp(output_revision=2)}) == 3


def test_request_fingerprint_is_stable_across_processes_for_range_temporal():
    """Resume compares fingerprints written by an earlier process.

    A range-mode TemporalSpec used to carry the ``year`` constructor as its
    ``year`` value, whose repr (a memory address) made the fingerprint differ
    in every process, so range-mode exports never resumed.
    """
    import subprocess
    import sys

    code = (
        "from types import SimpleNamespace\n"
        "from rs_embed.core.specs import OutputSpec, TemporalSpec\n"
        "from rs_embed.core.types import ModelConfig\n"
        "from rs_embed.tools.manifest import export_request_fingerprint\n"
        "print(export_request_fingerprint(\n"
        "    models=[ModelConfig(name='m', backend='gee', model_type='onthefly')],\n"
        "    temporal=TemporalSpec.range('2022-01-01', '2022-06-01'),\n"
        "    output=OutputSpec.pooled(),\n"
        "    config=SimpleNamespace(format='npz', save_inputs=False,\n"
        "                           save_embeddings=True, input_prep=None),\n"
        "))\n"
    )
    runs = [
        subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        ).stdout.strip()
        for _ in range(2)
    ]
    assert runs[0] and runs[0] == runs[1]


def test_temporal_identity_leaves_out_unset_frame_dates():
    """Adding ``TemporalSpec.dates`` must not change existing export fingerprints."""
    from rs_embed.tools.serialization import jsonable

    assert jsonable(TemporalSpec.year(2022)) == {
        "mode": "year",
        "year": 2022,
        "start": None,
        "end": None,
    }
    assert jsonable(TemporalSpec.at("2022-04-03", "2022-04-13"))["dates"] == [
        "2022-04-03",
        "2022-04-13",
    ]


def test_prefetch_checkpoint_round_trips_fetch_meta():
    """A resumed combined export must get each input's fetch metadata back (#139).

    Restored inputs skip the fetch, so without it they lost the square fetch's
    ROI window (never cropped back) and processing flags such as
    ``already_unit_scaled``.
    """
    from rs_embed.core.specs import SensorSpec
    from rs_embed.pipelines.checkpoint import CheckpointManager
    from rs_embed.tools.checkpoint_utils import store_prefetch_checkpoint_arrays
    from rs_embed.tools.serialization import jsonable

    arrays: dict = {}
    manifest: dict = {}
    sensor = SensorSpec(collection="COPERNICUS/S2_SR_HARMONIZED", bands=("B4",))
    fetch_meta = {
        (0, "s2"): {"roi_window_geo": (0.25, 0.75, 0.0, 1.0)},
        (1, "s2"): {"already_unit_scaled": True},
    }
    store_prefetch_checkpoint_arrays(
        arrays=arrays,
        manifest=manifest,
        sensor_by_key={"s2": sensor},
        inputs_cache={(0, "s2"): np.ones((1, 4, 4)), (1, "s2"): np.ones((1, 4, 4))},
        n_items=2,
        fetch_meta=fetch_meta,
    )
    # The manifest goes through JSON on disk.
    manifest = json.loads(json.dumps(jsonable(manifest)))

    restored = CheckpointManager.restore_prefetch_fetch_meta(manifest)
    assert restored[(1, "s2")] == {"already_unit_scaled": True}
    # JSON turns the window tuple into a list; geo_roi_from_meta reads either.
    from rs_embed.tools.shape import geo_roi_from_meta

    assert geo_roi_from_meta(restored[(0, "s2")]) == (0.25, 0.75, 0.0, 1.0)
    assert set(CheckpointManager.restore_prefetch_cache(manifest, arrays)) == set(restored)


def test_final_manifest_drops_prefetch_fetch_meta():
    """The fetch metadata only serves a resume, so the final manifest drops it."""
    from rs_embed.pipelines.checkpoint import CheckpointManager

    manifest = {"prefetch": {"s2": {"npz_key": "k", "fetch_meta": {"0": {"a": 1}}}}}
    CheckpointManager.drop_prefetch_arrays({}, manifest)
    assert manifest == {"prefetch": {"s2": {"npz_key": "k"}}}
