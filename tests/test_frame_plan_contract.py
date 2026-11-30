"""Contract: every fetch path of a model fetches the frames its plan names.

A model that samples its own frames (overrides ``sample_frames``) used to work
out "which frames" separately on each path, and the prefetch path did not see
the request's ``model_config``: galileo ignored ``n_frames``, prithvi ignored
``max_frames`` (with ``max_frames=1`` the prefetch fetched a series the single
path then refused), anysat and agrifm ignored ``RS_EMBED_*_FRAMES``. Here the
direct ``get_embedding`` fetch, the API/export prefetch
(``fetch_embedder_input``) and the batch fetch must each request exactly
``plan_frames(temporal, model_config).bins``.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from rs_embed import PointBuffer, TemporalSpec
from rs_embed.core.registry import get_embedder_cls
from rs_embed.core.specs import OutputSpec
from rs_embed.embedders import (
    onthefly_agrifm,
    onthefly_anysat,
    onthefly_galileo,
    onthefly_olmoearth,
    onthefly_prithvi,
)
from rs_embed.embedders.base import EmbedderBase
from rs_embed.embedders.catalog import MODEL_SPECS
from rs_embed.providers import fetch as provider_fetch
from rs_embed.tools import runtime
from rs_embed.tools.runtime import fetch_embedder_input
from rs_embed.tools.temporal import split_date_range

_POINT = PointBuffer(lon=-88.2, lat=40.1, buffer_m=320)
_YEAR = TemporalSpec.range("2022-01-01", "2023-01-01")
_SUMMER = TemporalSpec.range("2022-06-01", "2022-09-01")
_DECLARED = TemporalSpec.at("2022-04-03", "2022-07-22", "2022-09-30")


class _Stop(BaseException):
    """Raised by a fetch spy once it has recorded the frames (not an Exception)."""


_MODULES = {
    "galileo": onthefly_galileo,
    "prithvi": onthefly_prithvi,
    "olmoearth": onthefly_olmoearth,
    "anysat": onthefly_anysat,
    "agrifm": onthefly_agrifm,
}

# model -> (temporal, model_config, env) cases
_CASES = [
    ("galileo", _YEAR, None, {}),
    ("galileo", _YEAR, {"n_frames": 5}, {}),
    ("galileo", _YEAR, {"temporal_mode": "single"}, {}),
    ("prithvi", _YEAR, None, {}),
    ("prithvi", _YEAR, {"max_frames": 2}, {}),
    ("prithvi", _YEAR, {"max_frames": 1}, {}),
    ("olmoearth", _SUMMER, None, {}),
    ("olmoearth", _SUMMER, {"temporal_mode": "single"}, {}),
    ("anysat", _YEAR, None, {"RS_EMBED_ANYSAT_FRAMES": "4"}),
    ("agrifm", _YEAR, None, {"RS_EMBED_AGRIFM_FRAMES": "5"}),
    # declared acquisition dates: one day each, whatever the model's own sampling
    ("galileo", _DECLARED, {"n_frames": 5}, {}),
    ("prithvi", _DECLARED, None, {}),
    ("olmoearth", _DECLARED, None, {}),
    ("anysat", _DECLARED, None, {"RS_EMBED_ANYSAT_FRAMES": "4"}),
    ("agrifm", _DECLARED, None, {}),
]


def _self_sampling_models() -> set[str]:
    return {
        m
        for m in MODEL_SPECS
        if getattr(get_embedder_cls(m), "sample_frames", None) is not EmbedderBase.sample_frames
    }


def test_every_self_sampling_model_is_covered():
    assert {m for m, *_ in _CASES} == _self_sampling_models()


def _install_spies(monkeypatch, module, seen: list):
    def multi(provider, *, temporal, bins=None, n_frames=8, **kw):
        if bins is None:  # the provider's own equal split
            bins = split_date_range(temporal.start, temporal.end, n_frames)
        seen.append(tuple(tuple(b) for b in bins))
        raise _Stop

    def single(provider, *, temporal, **kw):
        seen.append(((temporal.start, temporal.end),))
        raise _Stop

    def binned(provider, *, bins, **kw):
        seen.append(tuple(tuple(b) for b in bins))
        raise _Stop

    for target in (module, provider_fetch):
        for name, spy in (
            ("fetch_multiframe_patch_raw_tchw", multi),
            ("fetch_collection_patch_chw", single),
            ("fetch_collection_binned_raw_tchw", binned),
        ):
            for attr in (name, f"_{name}"):
                if hasattr(target, attr):
                    monkeypatch.setattr(target, attr, spy)
    monkeypatch.setattr(runtime, "_fetch_sensor_patch_chw", single)
    # loaders that run before the fetch on some paths
    for loader in ("_load_olmoearth", "_load_prithvi"):
        if hasattr(module, loader):
            monkeypatch.setattr(module, loader, lambda *a, **k: (object(), {}, "cpu"))
    if hasattr(module, "_resolve_ckpt_path"):
        monkeypatch.setattr(module, "_resolve_ckpt_path", lambda: "/nonexistent/agrifm.pth")


def _kw(fn, model_config):
    accepts = "model_config" in inspect.signature(fn).parameters
    return {"model_config": model_config} if accepts and model_config is not None else {}


@pytest.mark.parametrize(
    "model, temporal, model_config, env",
    _CASES,
    ids=[f"{c[0]}-{'at' if c[1].dates else c[2]}" for c in _CASES],
)
def test_direct_prefetch_and_batch_fetch_the_planned_frames(
    model, temporal, model_config, env, monkeypatch
):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    seen: list = []
    _install_spies(monkeypatch, _MODULES[model], seen)
    emb = get_embedder_cls(model)()
    emb._get_provider = lambda backend: object()
    planned = emb.plan_frames(temporal, model_config).bins
    common = dict(sensor=None, output=OutputSpec.pooled(), backend="gee", device="cpu")

    with pytest.raises(_Stop):  # direct path
        emb.get_embedding(
            spatial=_POINT, temporal=temporal, **common, **_kw(emb.get_embedding, model_config)
        )
    with pytest.raises(_Stop):  # API / export prefetch
        fetch_embedder_input(
            embedder=emb,
            provider=object(),
            spatial=_POINT,
            temporal=temporal,
            sensor=emb.resolve_input_sensor(None),
            model_config=model_config,
        )
    with pytest.raises(_Stop):  # batch path
        emb.get_embeddings_batch(
            spatials=[_POINT],
            temporal=temporal,
            **common,
            **_kw(emb.get_embeddings_batch, model_config),
        )
    assert seen == [planned] * 3


def test_declared_dates_are_the_planned_frames_for_every_self_sampling_model():
    t = TemporalSpec.at("2022-04-03", "2022-07-22", "2022-09-30")
    expected = (
        ("2022-04-03", "2022-04-04"),
        ("2022-07-22", "2022-07-23"),
        ("2022-09-30", "2022-10-01"),
    )
    for model in _self_sampling_models():
        assert get_embedder_cls(model)().plan_frames(t).bins == expected, model


def test_public_api_prefetch_follows_the_requests_model_config(monkeypatch):
    """get_embedding("prithvi", max_frames=1) over a year prefetched a 4-frame
    series that the single-frame path then refused ("input_chw must be CHW")."""
    import rs_embed
    import rs_embed.api as api_mod

    fetched: list[int] = []

    def multi(provider, *, bins, bands, **kw):
        fetched.append(len(bins))
        return np.ones((len(bins), len(bands), 16, 16), np.float32)

    def single(provider, **kw):
        fetched.append(1)
        bands = kw.get("bands") or kw["sensor"].bands
        return np.ones((len(bands), 16, 16), np.float32)

    for target in (onthefly_prithvi, provider_fetch):
        for attr, spy in (
            ("_fetch_multiframe_patch_raw_tchw", multi),
            ("fetch_multiframe_patch_raw_tchw", multi),
            ("_fetch_collection_patch_chw", single),
            ("fetch_collection_patch_chw", single),
        ):
            if hasattr(target, attr):
                monkeypatch.setattr(target, attr, spy)
    monkeypatch.setattr(runtime, "_fetch_sensor_patch_chw", single)
    for mod in (api_mod, runtime):
        monkeypatch.setattr(mod, "provider_factory_for_backend", lambda b: lambda: object())

    def _loaded(*a, **k):
        raise _Stop

    monkeypatch.setattr(onthefly_prithvi, "_load_prithvi", _loaded)
    with pytest.raises(_Stop):
        rs_embed.get_embedding(
            "prithvi",
            spatial=_POINT,
            temporal=_YEAR,
            output=OutputSpec.pooled(),
            backend="gee",
            max_frames=1,
        )
    assert fetched == [1]  # one whole-window composite, as the direct path fetches
