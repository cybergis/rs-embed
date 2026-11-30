"""Contract: a time-encoding model encodes the acquisition dates the user declared.

Each model that declares ``_temporal_regime`` gets user data with
``TemporalSpec.at(...)`` through the public API. A spy on the function that
turns frame dates into the model's time input records the dates it received
and stops the call before any weights are needed. Before the shared frame
timeline, every model re-derived evenly spaced dates from the window here.
"""

from __future__ import annotations

from datetime import date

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
