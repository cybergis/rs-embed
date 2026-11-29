"""Every embedder fetch path takes its collection and bands from the resolved sensor.

A hardcoded collection in a fetch helper makes the direct path fetch different
data from the API prefetch / export path (which uses the sensor), while cache
keys and meta record the sensor's collection. These tests pin the sensor-driven
fetch for each converted embedder.
"""

import numpy as np
import pytest

from rs_embed.core.specs import OutputSpec, PointBuffer, SensorSpec, TemporalSpec
from rs_embed.embedders.onthefly_remoteclip import RemoteCLIPS2RGBEmbedder
from rs_embed.embedders.onthefly_satmae import SatMAERGBEmbedder
from rs_embed.embedders.onthefly_satmaepp import SatMAEPPEmbedder
from rs_embed.embedders.onthefly_scalemae import ScaleMAERGBEmbedder
from rs_embed.embedders.onthefly_wildsat import WildSATEmbedder
from rs_embed.providers.fetch import sensor_fetch_kwargs

_RGB_EMBEDDERS = [
    RemoteCLIPS2RGBEmbedder,
    SatMAERGBEmbedder,
    SatMAEPPEmbedder,
    ScaleMAERGBEmbedder,
    WildSATEmbedder,
]
_CUSTOM = SensorSpec(collection="RSEMBED/TEST_COLL", bands=("B4", "B3", "B2"), scale_m=20)
_SPATIAL = PointBuffer(lon=10.0, lat=45.0, buffer_m=320)
_TEMPORAL = TemporalSpec.range("2022-06-01", "2022-09-01")


class _Stop(Exception):
    """Raised by the recording fetch once it has seen the request."""


@pytest.fixture
def recorded(monkeypatch):
    calls = []

    def _record(provider, *, spatial, temporal, **kwargs):
        calls.append(kwargs)
        raise _Stop

    monkeypatch.setattr("rs_embed.providers.fetch.fetch_collection_patch_chw", _record)
    return calls


def test_sensor_fetch_kwargs_carries_the_fetch_fields():
    assert sensor_fetch_kwargs(_CUSTOM) == {
        "collection": "RSEMBED/TEST_COLL",
        "bands": ("B4", "B3", "B2"),
        "scale_m": 20,
        "cloudy_pct": _CUSTOM.cloudy_pct,
        "composite": _CUSTOM.composite,
        "fill_value": _CUSTOM.fill_value,
    }


@pytest.mark.parametrize("cls", _RGB_EMBEDDERS, ids=lambda c: c.__name__)
def test_default_sensor_is_the_input_spec(cls):
    emb = cls()
    assert emb.resolve_input_sensor(None) == cls.input_spec.to_sensor_spec()
    assert emb.resolve_input_sensor(_CUSTOM) is _CUSTOM


@pytest.mark.parametrize("cls", _RGB_EMBEDDERS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("path", ["single", "batch"])
def test_rgb_fetch_uses_the_sensor_collection(cls, path, recorded, monkeypatch):
    emb = cls()
    monkeypatch.setattr(emb, "_get_provider", lambda _backend: object())
    kw = dict(temporal=_TEMPORAL, sensor=_CUSTOM, output=OutputSpec.pooled(), backend="gee")
    with pytest.raises(_Stop):
        if path == "single":
            emb.get_embedding(spatial=_SPATIAL, **kw)
        else:
            emb.get_embeddings_batch(spatials=[_SPATIAL], **kw)
    assert recorded[0]["collection"] == "RSEMBED/TEST_COLL"
    assert recorded[0]["bands"] == ("B4", "B3", "B2")
    assert recorded[0]["scale_m"] == 20


def test_rgb_render_refuses_non_rgb_patch():
    from rs_embed.core.errors import ModelError
    from rs_embed.embedders.shared import s2_dn_to_rgb_u8

    with pytest.raises(ModelError, match="3-band"):
        s2_dn_to_rgb_u8(np.zeros((4, 8, 8), dtype=np.float32))
