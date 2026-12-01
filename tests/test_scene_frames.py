"""Models that take one real scene per frame (anysat, agrifm).

Their window is split into one bin per 5 days (at most ``max_frames``), each
bin's least cloudy scene is fetched, and the frames are dated by those scenes'
acquisition days on every path, tiles included.
"""

from __future__ import annotations

import os
import warnings
from datetime import date, timedelta

import numpy as np
import pytest

import rs_embed
from rs_embed import PointBuffer, TemporalSpec
from rs_embed.core.errors import ModelError
from rs_embed.core.registry import get_embedder_cls
from rs_embed.core.specs import OutputSpec
from rs_embed.embedders import onthefly_anysat
from rs_embed.tools.temporal import scene_frame_plan, split_date_range

_SUMMER = TemporalSpec.range("2022-06-01", "2022-09-01")  # 92 days


def _clear_frame_env(monkeypatch):
    for key in [k for k in os.environ if k.endswith(("_MAX_FRAMES", "_FRAMES"))]:
        monkeypatch.delenv(key)


# ── how many bins a window gives ───────────────────────────────────


@pytest.mark.parametrize(
    "start, end, max_frames, n_bins",
    [
        ("2022-06-01", "2022-06-15", 16, 2),  # 14 days: two bins of 7
        ("2022-06-01", "2022-06-04", 16, 1),  # shorter than a revisit: one bin
        ("2022-06-01", "2022-09-01", 16, 16),  # 92 days would give 18: capped
        ("2022-06-01", "2022-09-01", 32, 18),  # a raised cap: one bin per 5 days
        ("2022-01-01", "2023-01-01", 16, 16),  # a year: longer bins, not more frames
    ],
)
def test_one_bin_per_five_days_up_to_the_cap(start, end, max_frames, n_bins):
    plan = scene_frame_plan(TemporalSpec.range(start, end), max_frames=max_frames)
    assert plan.frames == "scene"
    assert plan.bins == split_date_range(start, end, n_bins)
    assert plan.meta == {
        "temporal_mode": "multi",
        "temporal_sampling": "scene_per_bin",
        "n_bins": n_bins,
        "max_frames": max_frames,
        "cadence_days": 5,
    }


# ── where max_frames comes from ────────────────────────────────────


@pytest.mark.parametrize("model, env", [("anysat", "ANYSAT"), ("agrifm", "AGRIFM")])
def test_max_frames_from_config_then_env_then_default(model, env, monkeypatch):
    _clear_frame_env(monkeypatch)
    emb = get_embedder_cls(model)()

    def n_bins(cfg=None):
        return emb.plan_frames(_SUMMER, cfg).n_frames

    assert n_bins() == 16
    monkeypatch.setenv(f"RS_EMBED_{env}_MAX_FRAMES", "6")
    assert n_bins() == 6
    assert n_bins({"max_frames": 32}) == 18  # model_config wins
    with pytest.raises(ModelError, match="max_frames must be positive"):
        n_bins({"max_frames": 0})


@pytest.mark.parametrize("model, env", [("anysat", "ANYSAT"), ("agrifm", "AGRIFM")])
def test_the_old_frame_count_variable_is_read_as_the_cap_with_a_warning(model, env, monkeypatch):
    _clear_frame_env(monkeypatch)
    monkeypatch.setenv(f"RS_EMBED_{env}_FRAMES", "4")
    emb = get_embedder_cls(model)()
    with pytest.warns(FutureWarning, match=f"RS_EMBED_{env}_FRAMES is renamed"):
        assert emb.plan_frames(_SUMMER).n_frames == 4
    monkeypatch.setenv(f"RS_EMBED_{env}_MAX_FRAMES", "5")  # the new name wins, silently
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert emb.plan_frames(_SUMMER).n_frames == 5


# ── end to end: picked scenes date the frames, tiles included ──────


class _Provider:
    """Lists a scene every 3 days (cloud varying) and serves 60x60 frames."""

    def __init__(self):
        self.multi_calls: list[dict] = []

    def ensure_ready(self):
        return None

    def list_acquisitions(self, *, spatial, temporal, collection):
        day, end = date.fromisoformat(temporal.start), date.fromisoformat(temporal.end)
        listed = []
        while day < end:
            listed.append((day.isoformat(), float((len(listed) * 37) % 100)))
            day += timedelta(days=3)
        return listed

    def fetch_multiframe_collection_raw_tchw(self, *, bands, n_frames, **kw):
        self.multi_calls.append(kw)
        frames = np.arange(1, n_frames + 1, dtype=np.float32)[:, None, None, None] * 100.0
        return np.broadcast_to(frames, (n_frames, len(bands), 60, 60)).copy()


@pytest.fixture
def anysat_run(monkeypatch):
    """The public API and the embedder on a fake provider; the model is stubbed
    after the frame dates are turned into days of year (recorded per call)."""
    import rs_embed.api as api_mod
    from rs_embed.tools import runtime

    _clear_frame_env(monkeypatch)
    provider = _Provider()
    for mod in (api_mod, runtime):
        monkeypatch.setattr(mod, "provider_factory_for_backend", lambda b: lambda: provider)
    doy_dates: list[tuple[str, ...]] = []
    real_doy = onthefly_anysat._doy0_from_dates

    def _doy(dates):
        doy_dates.append(tuple(dates))
        return real_doy(dates)

    monkeypatch.setattr(onthefly_anysat, "_doy0_from_dates", _doy)
    monkeypatch.setattr(
        onthefly_anysat, "_load_anysat", lambda **kw: (object(), {"loaded_from": "test"}, "cpu")
    )
    monkeypatch.setattr(
        onthefly_anysat,
        "_prepare_anysat_s2_input",
        lambda raw_tchw, **kw: ({"hw": tuple(raw_tchw.shape[-2:])}, None),
    )
    monkeypatch.setattr(
        onthefly_anysat,
        "_anysat_spatial_features",
        lambda model, s2_input, **kw: (np.ones((4, *s2_input["hw"]), np.float32), {}),
    )
    return provider, doy_dates


def test_picked_scene_dates_reach_every_tile_and_the_direct_path(anysat_run):
    provider, doy_dates = anysat_run
    point = PointBuffer(lon=-88.2, lat=40.1, buffer_m=300)
    common = dict(spatial=point, temporal=_SUMMER, output=OutputSpec.pooled(), backend="gee")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        api_out = rs_embed.get_embedding("anysat", input_prep="tile", max_frames=6, **common)
    (scene_call,) = provider.multi_calls
    picked = [a for a, _ in scene_call["bins"]]
    assert len(picked) == 6 and (scene_call["cloudy_pct"], scene_call["backfill"]) == (None, False)

    # the prefetched square was tiled, and every tile encoded the picked days
    assert api_out.meta["input_prep"]["tile_count"] > 1
    assert len(doy_dates) == api_out.meta["input_prep"]["tile_count"]
    assert set(doy_dates) == {tuple(picked)}
    assert api_out.meta["frame_dates"] == picked
    assert api_out.meta["frame_dates_source"] == "selected"
    assert api_out.meta["temporal_sampling"] == "scene_per_bin"
    assert api_out.meta["sensor"]["cloudy_pct"] is None  # no scene cloud filter applied

    # the embedder's own fetch picks and dates the same scenes
    doy_dates.clear()
    emb = get_embedder_cls("anysat")()
    emb._get_provider = lambda backend: provider
    direct = emb.get_embedding(sensor=None, model_config={"max_frames": 6}, **common)
    assert doy_dates == [tuple(picked)]
    assert direct.meta["frame_dates"] == picked
    assert direct.meta["frame_dates_source"] == "selected"


def test_agrifm_records_the_picked_scene_dates(monkeypatch):
    from rs_embed.embedders import onthefly_agrifm
    from rs_embed.tools import inspection

    _clear_frame_env(monkeypatch)
    provider = _Provider()
    monkeypatch.setattr(onthefly_agrifm, "_resolve_ckpt_path", lambda: "/nonexistent.pth")
    monkeypatch.setattr(onthefly_agrifm, "_load_agrifm", lambda **kw: (object(), {}, "cpu"))
    monkeypatch.setattr(inspection, "maybe_inspect_chw", lambda *a, **k: None)
    seen = {}

    def _forward(model, x_tchw, *, device):
        seen["T"] = int(x_tchw.shape[0])
        return np.ones((2, 3, 3), np.float32), {}

    monkeypatch.setattr(onthefly_agrifm, "_agrifm_forward_grid", _forward)
    emb = get_embedder_cls("agrifm")()
    emb._get_provider = lambda backend: provider
    out = emb.get_embedding(
        spatial=PointBuffer(lon=-88.2, lat=40.1, buffer_m=300),
        temporal=_SUMMER,
        sensor=None,
        output=OutputSpec.pooled(),
        backend="gee",
        model_config={"max_frames": 5},
    )
    (scene_call,) = provider.multi_calls
    picked = [a for a, _ in scene_call["bins"]]
    assert seen["T"] == len(picked) == 5
    assert out.meta["frame_dates"] == picked
    assert out.meta["frame_dates_source"] == "selected"
    assert out.meta["sensor"]["cloudy_pct"] is None


def test_an_explicit_cloudy_pct_is_reported_as_not_applied(anysat_run):
    import dataclasses

    provider, _ = anysat_run
    emb = get_embedder_cls("anysat")()
    emb._get_provider = lambda backend: provider
    common = dict(
        spatial=PointBuffer(lon=-88.2, lat=40.1, buffer_m=100),
        temporal=_SUMMER,
        output=OutputSpec.pooled(),
        backend="gee",
    )
    strict = dataclasses.replace(emb.resolve_input_sensor(None), cloudy_pct=5)
    with pytest.warns(UserWarning, match="cloudy_pct=5 is not applied"):
        emb.get_embedding(sensor=strict, **common)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the default sensor is not a request to filter
        emb.get_embedding(sensor=None, **common)


def test_a_provided_series_is_not_described_as_picked_scenes(anysat_run):
    emb = get_embedder_cls("anysat")()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = emb.get_embedding(
            spatial=PointBuffer(lon=-88.2, lat=40.1, buffer_m=100),
            temporal=_SUMMER,
            sensor=None,
            output=OutputSpec.pooled(),
            backend="gee",
            input_chw=np.ones((4, 10, 24, 24), np.float32) * 1000.0,
        )
    assert out.meta["frame_dates_source"] == "window"
    assert "temporal_sampling" not in out.meta and "n_bins" not in out.meta


def test_export_configs_carry_the_output_revision():
    from rs_embed.tools.export_requests import resolve_export_model_configs

    configs, _ = resolve_export_model_configs(
        models=["anysat", "agrifm", "prithvi", "clay", "olmoearth"],
        backend_n="gee",
        temporal=_SUMMER,
        output=OutputSpec.pooled(),
        sensor=None,
        fetch=None,
        modality=None,
    )
    assert {c.name: c.output_revision for c in configs} == {
        "anysat": 1,
        "agrifm": 1,
        "prithvi": 1,
        "clay": 1,
        "olmoearth": 0,
    }
