"""Tests for the STAC provider that need neither network nor odc-stac.

``StacProvider._search`` and ``_load_stack`` are replaced by fakes, so these
cover the provider's own logic: collection mapping, S2 baseline harmonization,
compositing, multi-frame binning/back-fill and acquisition listing.
"""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from rs_embed.core.errors import ProviderError
from rs_embed.core.products import product_for_collection
from rs_embed.core.specs import BBox, SensorSpec, TemporalSpec
from rs_embed.providers import get_provider, has_provider, list_providers
from rs_embed.providers import stac as stac_mod
from rs_embed.providers.stac import (
    StacProvider,
    _s2_boa_shift_dn,
    reduce_stack,
    resolve_source,
)
from rs_embed.tools.projection import common_grid

_SPATIAL = BBox(minlon=149.05, minlat=-35.35, maxlon=149.0505, maxlat=-35.3495)


def _item(iid: str, day: str, *, cloud: float | None = 5.0, **props):
    p = {"datetime": f"{day}T00:00:00Z", **props}
    if cloud is not None:
        p["eo:cloud_cover"] = cloud
    return SimpleNamespace(
        id=iid,
        properties=p,
        datetime=datetime.fromisoformat(f"{day}T00:00:00+00:00"),
        assets={},
        geometry={
            "type": "Polygon",
            "coordinates": [[[149, -36], [150, -36], [150, -35], [149, -35], [149, -36]]],
        },
    )


def test_registered_without_optional_deps():
    assert has_provider("stac")
    assert "stac" in list_providers()
    assert isinstance(get_provider("stac"), StacProvider)


def test_default_backend_stays_gee():
    from rs_embed.providers.resolution import default_provider_backend_name

    assert default_provider_backend_name() in {"gee", None} or has_provider("gee")


def test_core_product_registry_is_untouched():
    # STAC ids stay out of the shared registry so user-data aliases keep folding to GEE ids.
    assert product_for_collection("sentinel-2-l2a") is None
    assert product_for_collection("COPERNICUS/S2_SR_HARMONIZED").id == "s2_l2a"


@pytest.mark.parametrize(
    "cid,expected",
    [
        ("COPERNICUS/S2_SR_HARMONIZED", "sentinel-2-l2a"),
        ("copernicus/s2_harmonized", "sentinel-2-l1c"),
        ("sentinel-2-l2a", "sentinel-2-l2a"),
        ("HLSS30_2.0", "HLSS30_2.0"),
    ],
)
def test_resolve_source(cid, expected):
    assert resolve_source(cid).collection == expected


def test_resolve_source_unknown_is_actionable():
    with pytest.raises(ProviderError, match="no source for collection"):
        resolve_source("COPERNICUS/S1_GRD")


def test_band_aliases_map_to_assets():
    p = StacProvider()
    src = resolve_source("sentinel-2-l2a")
    bands = p.normalize_bands(collection="sentinel-2-l2a", bands=("BLUE", "B8A", "SWIR1"))
    assert [src.asset_for(b) for b in bands] == ["blue", "nir08", "swir16"]
    hls = resolve_source("HLSS30_2.0")
    assert [hls.asset_for(b) for b in ("B2", "B8A", "B12")] == ["B02", "B8A", "B12"]


@pytest.mark.parametrize(
    "props,shift",
    [
        ({"s2:processing_baseline": "05.10", "earthsearch:boa_offset_applied": True}, 0.0),
        ({"s2:processing_baseline": "05.10"}, -1000.0),  # raw ESA values (e.g. Planetary Computer)
        ({"s2:processing_baseline": "04.00", "earthsearch:boa_offset_applied": False}, -1000.0),
        ({"s2:processing_baseline": "03.01", "earthsearch:boa_offset_applied": False}, 0.0),
        ({}, 0.0),
        ({"s2:processing_baseline": "n/a"}, 0.0),
    ],
)
def test_s2_boa_shift(props, shift):
    assert _s2_boa_shift_dn(_item("x", "2024-01-01", **props)) == shift


def test_reduce_stack_median_ignores_nan_and_mosaic_prefers_latest():
    nan = np.nan
    stack = np.array([[[[1.0, nan]]], [[[3.0, 5.0]]], [[[nan, 7.0]]]], dtype=np.float32)
    assert reduce_stack(stack, composite="median").tolist() == [[[2.0, 6.0]]]
    assert reduce_stack(stack, composite="mosaic").tolist() == [[[3.0, 7.0]]]
    all_nan = np.full((2, 1, 1, 1), nan, dtype=np.float32)
    assert np.isnan(reduce_stack(all_nan, composite="median")).all()
    with pytest.raises(ProviderError, match="composite"):
        reduce_stack(stack, composite="max")


class _Fake(StacProvider):
    """StacProvider whose catalogue and pixel reads are canned."""

    def __init__(self, items, value_for=None, **kw):
        super().__init__(**kw)
        self._items = items
        self._value_for = value_for or (lambda i: float(i.id[-1]))
        self.loaded_ids: list[list[str]] = []

    def _search(self, source, *, spatial, window, cloudy_pct, scale_m):
        out = []
        for it in self._items:
            c = it.properties.get("eo:cloud_cover")
            if cloudy_pct is not None and c is not None and c > cloudy_pct:
                continue
            day = it.properties["datetime"][:10]
            if window and not (window[0] <= day < window[1]):
                continue
            out.append(it)
        return sorted(out, key=lambda i: i.properties["datetime"])

    def _load_stack(self, *, source, items, bands, spatial, scale_m):
        self.loaded_ids.append([i.id for i in items])
        g = common_grid(spatial, scale_m=float(scale_m))
        arr = np.empty((len(items), len(bands), g.height, g.width), dtype=np.float32)
        for k, it in enumerate(items):
            arr[k] = self._value_for(it)
        return arr


def test_fetch_sensor_patch_composites_and_masks_outside_roi():
    items = [
        _item("a1", "2024-01-02"),
        _item("a3", "2024-01-05"),
        _item("a9", "2024-01-09", cloud=80),
    ]
    p = _Fake(items)
    sensor = SensorSpec("COPERNICUS/S2_SR_HARMONIZED", ("B2", "B3"), cloudy_pct=30)
    x = p.fetch_sensor_patch_chw(
        spatial=_SPATIAL, temporal=TemporalSpec.range("2024-01-01", "2024-02-01"), sensor=sensor
    )
    g = common_grid(_SPATIAL, scale_m=10)
    assert x.shape == (2, g.height, g.width) and x.dtype == np.float32
    assert np.isfinite(x).all()
    # median of {1, 3}; the cloudy scene is excluded; pixels outside the ROI are fill_value
    assert x.max() == 2.0
    assert p.loaded_ids == [["a1", "a3"]]


def test_fetch_sensor_patch_without_scenes_raises():
    p = _Fake([])
    sensor = SensorSpec("sentinel-2-l2a", ("B4",))
    with pytest.raises(ProviderError, match="No images found"):
        p.fetch_sensor_patch_chw(spatial=_SPATIAL, temporal=TemporalSpec.year(2024), sensor=sensor)


def test_multiframe_bins_backfill_and_alignment():
    items = [_item("a1", "2024-01-02"), _item("a5", "2024-03-10")]
    p = _Fake(items)
    out = p.fetch_multiframe_collection_raw_tchw(
        spatial=_SPATIAL,
        temporal=TemporalSpec.range("2024-01-01", "2024-04-01"),
        collection="COPERNICUS/S2_SR_HARMONIZED",
        bands=("B2", "B3", "B4"),
        n_frames=3,
        cloudy_pct=30,
    )
    assert out.shape[:2] == (3, 3)
    vals = [float(out[t].max()) for t in range(3)]
    # frame 0 = scene a1, frame 2 = scene a5, empty middle frame = whole-window median
    assert vals == [1.0, 3.0, 5.0]


def test_multiframe_declared_dates_do_not_backfill():
    p = _Fake([_item("a1", "2024-01-02")])
    with pytest.raises(ProviderError, match="2024-01-03"):
        p.fetch_multiframe_collection_raw_tchw(
            spatial=_SPATIAL,
            temporal=TemporalSpec.at("2024-01-02", "2024-01-03"),
            collection="sentinel-2-l2a",
            bands=("B2",),
            bins=(("2024-01-02", "2024-01-03"), ("2024-01-03", "2024-01-04")),
            backfill=False,
        )


def test_multiframe_clips_to_value_range():
    p = _Fake([_item("a1", "2024-01-02")], value_for=lambda i: 25000.0)
    out = p.fetch_multiframe_collection_raw_tchw(
        spatial=_SPATIAL,
        temporal=TemporalSpec.range("2024-01-01", "2024-01-10"),
        collection="sentinel-2-l2a",
        bands=("B2",),
        n_frames=1,
    )
    assert out.max() == 10000.0


def test_list_acquisitions_groups_by_day_and_reports_coverage():
    items = [
        _item("a1", "2024-01-02", cloud=10.0),
        _item("b1", "2024-01-02", cloud=30.0),
        _item("c1", "2024-01-07", cloud=None),
    ]
    p = _Fake(items)
    acq = p.list_acquisitions(
        spatial=_SPATIAL,
        temporal=TemporalSpec.range("2024-01-01", "2024-02-01"),
        collection="sentinel-2-l2a",
    )
    assert [a.date for a in acq] == ["2024-01-02", "2024-01-07"]
    assert acq[0].cloud_pct == 20.0 and acq[1].cloud_pct is None
    assert acq[0].coverage == pytest.approx(1.0)


def test_missing_optional_deps_reported(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith(("odc", "pystac_client")):
            raise ImportError(f"No module named {name!r}")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ProviderError, match=r"rs-embed\[stac\]"):
        StacProvider().ensure_ready()


def test_catalog_url_override_from_env(monkeypatch):
    monkeypatch.setenv("RS_EMBED_STAC_URL", "https://example.test/stac")
    assert StacProvider().catalog_url == "https://example.test/stac"
    assert StacProvider(catalog_url="https://x.test").catalog_url == "https://x.test"
    assert stac_mod.EARTH_SEARCH_URL.startswith("https://earth-search")


def test_requester_pays_source_needs_credentials(monkeypatch):
    for k in ("AWS_ACCESS_KEY_ID", "AWS_WEB_IDENTITY_TOKEN_FILE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(stac_mod, "_have_aws_credentials", lambda: False)
    pytest.importorskip("odc.stac")
    src = resolve_source("COPERNICUS/S2_HARMONIZED")
    assert src.requester_pays and not resolve_source("sentinel-2-l2a").requester_pays
    with pytest.raises(ProviderError, match="requester-pays.*s2_l2a"):
        StacProvider()._load_stack(
            source=src,
            items=[_item("a", "2024-01-01")],
            bands=("B2",),
            spatial=_SPATIAL,
            scale_m=10,
        )
