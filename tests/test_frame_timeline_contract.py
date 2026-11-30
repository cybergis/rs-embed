"""Contract: a time-encoding model encodes the acquisition dates the user declared.

Each model that declares ``_temporal_regime`` gets user data with
``TemporalSpec.at(...)`` through the public API. A spy on the function that
turns frame dates into the model's time input records the dates it received
and stops the call before any weights are needed. Before the shared frame
timeline, every model re-derived evenly spaced dates from the window here.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from rs_embed import PointBuffer, TemporalSpec, UserData, get_embedding_from_data
from rs_embed.api import _resolve_user_data_sensor
from rs_embed.core.registry import get_embedder_cls
from rs_embed.embedders import (
    onthefly_anysat,
    onthefly_clay,
    onthefly_galileo,
    onthefly_olmoearth,
    onthefly_prithvi,
)
from rs_embed.embedders.catalog import MODEL_SPECS

# Irregular acquisitions (clear scenes) inside one growing season.
_DATES = ("2022-04-03", "2022-04-13", "2022-07-22", "2022-09-30")
_POINT = PointBuffer(lon=-88.2, lat=40.1, buffer_m=320)


class _Stop(BaseException):
    """Raised by a spy once it has seen the frame dates (not caught as Exception)."""


def _iso_from_olmoearth(kwargs):
    ts = kwargs["timestamps"]
    rows = ts[0] if ts and isinstance(ts[0], list) else ts  # batch sample: one list per item
    return [date(y, m + 1, d).isoformat() for d, m, y in rows]


# model id -> (module, spied function, frame dates from its call args, functions to stub)
_SPIES = {
    "galileo": (onthefly_galileo, "_months_from_dates", lambda a, k: list(a[0]), {}),
    "anysat": (onthefly_anysat, "_doy0_from_dates", lambda a, k: list(a[0]), {}),
    "prithvi": (
        onthefly_prithvi,
        "_temporal_coords_from_dates",
        lambda a, k: list(a[0]),
        {"_load_prithvi": lambda *a, **k: (object(), {}, "cpu")},
    ),
    "olmoearth": (
        onthefly_olmoearth,
        ("_build_sample", "_build_batch_sample"),
        lambda a, k: _iso_from_olmoearth(k),
        {"_load_olmoearth": lambda *a, **k: (None, {}, "cpu")},
    ),
    "clay": (
        onthefly_clay,
        "_normalize_clay_timestamp",
        lambda a, k: [a[0].date().isoformat()],
        {},
    ),
}


def _time_encoding_models() -> set[str]:
    return {
        m for m in MODEL_SPECS if getattr(get_embedder_cls(m), "_temporal_regime", None) is not None
    }


def test_every_time_encoding_model_is_covered():
    assert set(_SPIES) == _time_encoding_models()


def _user_data(model: str, dates: tuple[str, ...], *, multi: bool) -> UserData:
    sensor = _resolve_user_data_sensor(model, modality=None)
    rng = np.random.default_rng(0)
    shape = (len(dates), len(sensor.bands), 64, 64) if multi else (len(sensor.bands), 64, 64)
    return UserData(
        data=rng.uniform(500, 3000, size=shape).astype(np.float32),
        collection=sensor.collection,
        bands=tuple(sensor.bands),
        spatial=_POINT,
        temporal=TemporalSpec.at(*dates),
    )


@pytest.mark.parametrize("model", sorted(_SPIES))
def test_declared_acquisition_dates_reach_the_time_encoding(model, monkeypatch):
    module, names, frame_dates, stubs = _SPIES[model]
    for name, stub in stubs.items():
        monkeypatch.setattr(module, name, stub)
    seen: list[list[str]] = []

    def _spy(*args, **kwargs):
        seen.append(frame_dates(args, kwargs))
        raise _Stop

    for name in (names,) if isinstance(names, str) else names:
        monkeypatch.setattr(module, name, _spy)

    multi = model != "clay"  # clay embeds one image
    dates = _DATES if multi else _DATES[2:3]
    with pytest.raises(_Stop):
        get_embedding_from_data(model, _user_data(model, dates, multi=multi), device="cpu")
    assert seen == [list(dates)]


# ── provider fetches (get_embedding with TemporalSpec.at) ───────────


def _install_fake_fetches(monkeypatch, module, fetched: list):
    """Fake provider fetches that record the bins asked for and return random frames."""
    import rs_embed.api as api_mod
    from rs_embed.providers import fetch as provider_fetch
    from rs_embed.tools import runtime

    rng = np.random.default_rng(0)

    def multi(provider, *, bins, bands, **kw):
        fetched.append(tuple(tuple(b) for b in bins))
        return rng.uniform(500, 3000, (len(bins), len(bands), 64, 64)).astype(np.float32)

    def binned(provider, *, bins, bands, **kw):
        fetched.append(tuple(tuple(b) for b in bins))
        arr = rng.uniform(500, 3000, (len(bins), len(bands), 64, 64)).astype(np.float32)
        return arr, {"frames": [], "n_empty": 0}

    def single(provider, *, temporal, **kw):
        fetched.append(((temporal.start, temporal.end),))
        bands = kw.get("bands") or kw["sensor"].bands
        return rng.uniform(500, 3000, (len(bands), 64, 64)).astype(np.float32)

    for target in (module, provider_fetch):
        for name, fake in (
            ("fetch_multiframe_patch_raw_tchw", multi),
            ("fetch_collection_binned_raw_tchw", binned),
            ("fetch_collection_patch_chw", single),
            ("fetch_sensor_patch_chw", single),
        ):
            for attr in (name, f"_{name}"):
                if hasattr(target, attr):
                    monkeypatch.setattr(target, attr, fake)
    monkeypatch.setattr(runtime, "_fetch_sensor_patch_chw", single)
    for mod in (api_mod, runtime):
        monkeypatch.setattr(mod, "provider_factory_for_backend", lambda b: lambda: object())


@pytest.mark.parametrize("model", sorted(_SPIES))
def test_declared_dates_of_a_provider_fetch_reach_the_time_encoding(model, monkeypatch):
    from rs_embed import get_embedding

    module, names, frame_dates, stubs = _SPIES[model]
    for name, stub in stubs.items():
        monkeypatch.setattr(module, name, stub)
    fetched: list = []
    _install_fake_fetches(monkeypatch, module, fetched)
    seen: list[list[str]] = []

    def _spy(*args, **kwargs):
        seen.append(frame_dates(args, kwargs))
        raise _Stop

    for name in (names,) if isinstance(names, str) else names:
        monkeypatch.setattr(module, name, _spy)

    dates = _DATES if model != "clay" else _DATES[2:3]  # clay embeds one image
    with pytest.raises(_Stop):
        get_embedding(model, spatial=_POINT, temporal=TemporalSpec.at(*dates), backend="gee")
    one_day_bins = tuple(
        (d, (date.fromisoformat(d) + timedelta(days=1)).isoformat()) for d in dates
    )
    assert fetched == [one_day_bins]  # each declared date fetched as its own day
    assert seen == [list(dates)]


def test_a_single_image_model_refuses_several_declared_dates(monkeypatch):
    """One composite cannot stand for several acquisitions: refused before any request."""
    from rs_embed import get_embedding
    from rs_embed.core.errors import ModelError

    for target in ("rs_embed.api", "rs_embed.tools.runtime"):
        monkeypatch.setattr(f"{target}.provider_factory_for_backend", lambda b: lambda: object())
    with pytest.raises(ModelError, match="declares 2 acquisition dates"):
        get_embedding("clay", spatial=_POINT, temporal=TemporalSpec.at(*_DATES[:2]), backend="gee")


def test_precomputed_models_refuse_declared_dates():
    from rs_embed import get_embedding
    from rs_embed.core.errors import SpecError

    with pytest.raises(SpecError, match="precomputed embeddings looked up by year"):
        get_embedding("tessera", spatial=_POINT, temporal=TemporalSpec.at(*_DATES))


def test_export_refuses_declared_dates_for_a_precomputed_model(tmp_path, monkeypatch):
    """The refusal must stop export_batch too, not be swallowed while resolving models."""
    from rs_embed import ExportTarget, export_batch
    from rs_embed.core.errors import SpecError
    from rs_embed.embedders import precomputed_tessera

    def _no_lookup(*a, **k):  # fail fast (no download) if the refusal is ever lost
        raise AssertionError("export reached the precomputed lookup")

    for method in ("get_embedding", "get_embeddings_batch"):
        monkeypatch.setattr(precomputed_tessera.TesseraEmbedder, method, _no_lookup)
    with pytest.raises(SpecError, match="precomputed embeddings looked up by year"):
        export_batch(
            spatials=[_POINT],
            temporal=TemporalSpec.at(*_DATES),
            models=["tessera"],
            target=ExportTarget.per_item(str(tmp_path), names=["p0"]),
        )
