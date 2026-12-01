"""Every embedder fetch path takes its collection and bands from the resolved sensor.

A hardcoded collection in a fetch helper makes the direct path fetch different
data from the API prefetch / export path (which uses the sensor), while cache
keys and meta record the sensor's collection. These tests run each on-the-fly
embedder's direct, batch and prefetch paths against a provider that records
what it is asked for.
"""

import dataclasses

import numpy as np
import pytest

from rs_embed.core.errors import ModelError
from rs_embed.core.registry import get_embedder_cls
from rs_embed.core.specs import OutputSpec, PointBuffer, SensorSpec, TemporalSpec
from rs_embed.embedders.catalog import MODEL_SPECS
from rs_embed.embedders.onthefly_agrifm import AgriFMEmbedder
from rs_embed.embedders.onthefly_satmaepp_s2 import SatMAEPPSentinel10Embedder
from rs_embed.embedders.shared import require_sensor_bands, s2_dn_to_rgb_u8
from rs_embed.providers.fetch import sensor_fetch_kwargs
from rs_embed.tools.model_defaults import default_sensor_for_model, resolve_sensor_for_model
from rs_embed.tools.runtime import fetch_embedder_input
from rs_embed.tools.user_data import canonical_band_names

# satvision picks among MODIS products with fallbacks of its own.
_ONTHEFLY_MODELS = sorted(
    m
    for m in MODEL_SPECS
    if not getattr(get_embedder_cls(m), "_is_precomputed", False) and m != "satvision"
)
# satmaepp's s2_10b modality delegates to an embedder outside the registry.
_EMBEDDERS = [get_embedder_cls(m) for m in _ONTHEFLY_MODELS] + [SatMAEPPSentinel10Embedder]
_SPATIAL = PointBuffer(lon=10.0, lat=45.0, buffer_m=320)
_TEMPORAL = TemporalSpec.range("2022-06-01", "2022-09-01")
_FETCH_FIELDS = ("collection", "scale_m", "cloudy_pct", "composite", "fill_value")


class _Stop(Exception):
    """Raised by the recording provider once it has seen the request."""


class _RecordingProvider:
    def __init__(self):
        self.requests = []
        self.listings = []

    def ensure_ready(self):
        return None

    def list_acquisitions(self, *, spatial, temporal, collection):
        # Models that pick scenes list them first: one scene, on the window's first day.
        self.listings.append(collection)
        return [(str(temporal.start), 0.0)]

    def fetch_sensor_patch_chw(self, *, spatial, temporal, sensor, to_float_image=False):
        self.requests.append((sensor.collection, tuple(sensor.bands), sensor.scale_m))
        raise _Stop

    def fetch_multiframe_collection_raw_tchw(self, *, collection, bands, scale_m, **kwargs):
        self.requests.append((collection, tuple(bands), scale_m))
        raise _Stop


@pytest.fixture(autouse=True)
def _no_weight_downloads(monkeypatch):
    # OlmoEarth loads its weights before it fetches; these tests need only the
    # fetch request, so they must not download or build the model.
    monkeypatch.setattr(
        "rs_embed.embedders.onthefly_olmoearth._load_olmoearth",
        lambda *args, **kwargs: (object(), {}, "cpu"),
    )


def _fetch_requests(emb, path, sensor):
    """Run one fetch path until the provider is asked; return what it was asked."""
    provider = _RecordingProvider()
    emb._get_provider = lambda _backend: provider
    kw = dict(temporal=_TEMPORAL, sensor=sensor, output=OutputSpec.pooled(), backend="gee")
    try:
        if path == "single":
            emb.get_embedding(spatial=_SPATIAL, device="cpu", **kw)
        elif path == "batch":
            emb.get_embeddings_batch(spatials=[_SPATIAL], device="cpu", **kw)
        else:
            fetch_embedder_input(
                embedder=emb, provider=provider, spatial=_SPATIAL, temporal=_TEMPORAL, sensor=sensor
            )
    except Exception as exc:  # _Stop, possibly wrapped by a parallel fetch
        error = exc
    else:
        error = None
    assert set(provider.listings) <= {sensor.collection}, provider.listings
    return provider.requests, error


def test_sensor_fetch_kwargs_carries_the_fetch_fields():
    s = SensorSpec(
        collection="C/X", bands=("B1", "B2"), scale_m=30, cloudy_pct=5, composite="mosaic"
    )
    assert sensor_fetch_kwargs(s) == {
        "collection": "C/X",
        "bands": ("B1", "B2"),
        "scale_m": 30,
        "cloudy_pct": 5,
        "composite": "mosaic",
        "fill_value": 0.0,
    }


@pytest.mark.parametrize("model", _ONTHEFLY_MODELS)
def test_direct_default_sensor_is_the_export_default(model):
    # The export/tiling paths resolve the default from describe(); the direct
    # path from the embedder. Both must name the same fetch.
    export = default_sensor_for_model(model)
    direct = get_embedder_cls(model)().resolve_input_sensor(None)
    assert {f: getattr(direct, f) for f in _FETCH_FIELDS} == {
        f: getattr(export, f) for f in _FETCH_FIELDS
    }
    assert canonical_band_names(direct.collection, direct.bands) == canonical_band_names(
        export.collection, export.bands
    )


@pytest.mark.parametrize("path", ["single", "batch", "prefetch"])
@pytest.mark.parametrize("cls", _EMBEDDERS, ids=lambda c: c.__name__)
def test_fetch_uses_the_sensor_collection(cls, path):
    emb = cls()
    sensor = dataclasses.replace(
        emb.resolve_input_sensor(None), collection="RSEMBED/TEST_COLL", scale_m=20
    )
    requests, error = _fetch_requests(emb, path, sensor)
    assert requests[:1] == [("RSEMBED/TEST_COLL", tuple(sensor.bands), 20)], (requests, error)


@pytest.mark.parametrize("cls", _EMBEDDERS, ids=lambda c: c.__name__)
def test_other_bands_are_refused_or_fetched_as_given(cls):
    # A model never swaps its own band list in for the sensor's: it either
    # fetches the sensor's bands or refuses them before fetching.
    emb = cls()
    default = emb.resolve_input_sensor(None)
    sensor = dataclasses.replace(default, bands=tuple(reversed(default.bands)))
    if cls._fixed_input_bands:
        provider = _RecordingProvider()
        emb._get_provider = lambda _backend: provider
        with pytest.raises(ModelError, match="takes the bands"):
            emb.get_embedding(
                spatial=_SPATIAL,
                temporal=_TEMPORAL,
                sensor=sensor,
                output=OutputSpec.pooled(),
                backend="gee",
            )
        assert provider.requests == []
    else:
        requests, error = _fetch_requests(emb, "single", sensor)
        assert requests[:1] == [(sensor.collection, sensor.bands, sensor.scale_m)], (
            requests,
            error,
        )


def test_api_refuses_other_bands_before_fetching():
    # Export, tiling and inspect resolve the model's sensor first; a sensor the
    # model cannot take is refused there, before any imagery is fetched.
    default = AgriFMEmbedder().resolve_input_sensor(None)
    with pytest.raises(ModelError, match="agrifm takes the bands"):
        resolve_sensor_for_model(
            "agrifm", sensor=dataclasses.replace(default, bands=tuple(reversed(default.bands)))
        )


def test_base_prefetch_fetches_a_band_union_as_given():
    # The export plan may hand a multi-frame model's base fetch_input a band
    # union shared with other models; each model checks its own sensor later.
    emb = AgriFMEmbedder()
    default = emb.resolve_input_sensor(None)
    union = dataclasses.replace(default, bands=tuple(sorted(default.bands)) + ("B1",))
    provider = _RecordingProvider()
    with pytest.raises(_Stop):
        emb.fetch_input(provider, spatial=_SPATIAL, temporal=_TEMPORAL, sensor=union)
    assert provider.requests[0][1] == union.bands


@pytest.mark.parametrize("model", ["olmoearth", "terrafm", "thor"])
def test_s1_sensor_takes_the_s1_bands(model):
    emb = get_embedder_cls(model)()
    s1 = default_sensor_for_model(model, modality="s1")
    assert emb.resolve_input_sensor(s1) is s1
    with pytest.raises(ModelError, match="takes the bands"):
        emb.resolve_input_sensor(dataclasses.replace(s1, bands=tuple(reversed(s1.bands))))


def test_require_sensor_bands_compares_resolved_names_in_order():
    s2 = "COPERNICUS/S2_SR_HARMONIZED"
    require_sensor_bands(
        SensorSpec(collection=s2, bands=("BLUE", "GREEN", "RED")), ("B2", "B3", "B4"), model="m"
    )
    with pytest.raises(ModelError, match=r"m takes the bands \(B2, B3, B4\)"):
        require_sensor_bands(
            SensorSpec(collection=s2, bands=("B4", "B3", "B2")), ("B2", "B3", "B4"), model="m"
        )
    # The fetch sends band names as written, and the provider has no "b2".
    with pytest.raises(ModelError, match="takes the bands"):
        require_sensor_bands(
            SensorSpec(collection=s2, bands=("b2", "b3", "b4")), ("B2", "B3", "B4"), model="m"
        )


def test_rgb_render_refuses_non_rgb_patch():
    with pytest.raises(ModelError, match="3-band"):
        s2_dn_to_rgb_u8(np.zeros((4, 8, 8), dtype=np.float32))


def test_base_prefetch_still_refuses_a_legacy_remoteclip_collection():
    from rs_embed.embedders.onthefly_remoteclip import RemoteCLIPS2RGBEmbedder

    emb = RemoteCLIPS2RGBEmbedder()
    sensor = dataclasses.replace(emb.resolve_input_sensor(None), collection="hf:org/ckpt")
    provider = _RecordingProvider()
    with pytest.raises(ModelError, match="model_id"):
        emb.fetch_input(provider, spatial=_SPATIAL, temporal=_TEMPORAL, sensor=sensor)
    assert provider.requests == []
