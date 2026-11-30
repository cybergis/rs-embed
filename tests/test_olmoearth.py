"""Tests for OlmoEarth embedder (onthefly_olmoearth.py)."""

from __future__ import annotations

import numpy as np
import pytest

from rs_embed.core.embedding import Embedding
from rs_embed.core.errors import ModelError
from rs_embed.core.specs import BBox, OutputSpec, PointBuffer, SensorSpec, TemporalSpec
from rs_embed.embedders import onthefly_olmoearth as oe
from rs_embed.tools.temporal import FrameTimeline

# ---------------------------------------------------------------------------
# Variant normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("nano", "nano"),
        ("NANO", "nano"),
        ("Nano", "nano"),
        ("nano_v1", "nano"),
        ("tiny", "tiny"),
        ("base", "base"),
        ("large", "large"),
        ("large_v1", "large"),
        ("nano_v1_1", "nano_v1_1"),
        ("NANO_V1_1", "nano_v1_1"),
        ("nano_11", "nano_v1_1"),
        ("tiny_v1_1", "tiny_v1_1"),
        ("tiny_11", "tiny_v1_1"),
        ("base_v1_1", "base_v1_1"),
        ("base_11", "base_v1_1"),
        ("nano_v1_2", "nano_v1_2"),
        ("tiny_v1_2", "tiny_v1_2"),
        ("small_v1_2", "small_v1_2"),
        ("base_v1_2", "base_v1_2"),
        ("BASE_V1_2", "base_v1_2"),
        ("base_12", "base_v1_2"),
        ("small_12", "small_v1_2"),
        ("small", "small_v1_2"),  # "small" is v1.2-only
        ("base-v1.2", "base_v1_2"),  # dashes/dots normalized to underscores
    ],
)
def test_normalize_variant_valid(raw, expected):
    assert oe._normalize_variant(raw) == expected


def test_normalize_variant_raises_on_unknown():
    with pytest.raises(ModelError, match="Unknown OlmoEarth variant"):
        oe._normalize_variant("xlarge")


# ---------------------------------------------------------------------------
# _resolve_variant
# ---------------------------------------------------------------------------


def test_resolve_variant_from_model_config():
    assert oe._resolve_variant({"variant": "base"}) == "base"
    assert oe._resolve_variant({"variant": "nano_v1_1"}) == "nano_v1_1"


def test_resolve_variant_defaults_to_base_v1_2():
    assert oe._resolve_variant(None) == "base_v1_2"
    assert oe._resolve_variant({}) == "base_v1_2"


def test_resolve_variant_env_fallback(monkeypatch):
    monkeypatch.setenv("RS_EMBED_OLMOEARTH_VARIANT", "tiny")
    assert oe._resolve_variant(None) == "tiny"


def test_resolve_variant_model_config_overrides_env(monkeypatch):
    monkeypatch.setenv("RS_EMBED_OLMOEARTH_VARIANT", "tiny")
    assert oe._resolve_variant({"variant": "base"}) == "base"


def test_resolve_variant_env_auto_gives_default(monkeypatch):
    monkeypatch.setenv("RS_EMBED_OLMOEARTH_VARIANT", "auto")
    assert oe._resolve_variant(None) == "base_v1_2"


# ---------------------------------------------------------------------------
# _resolve_patch_size / _resolve_image_size
# ---------------------------------------------------------------------------


def test_resolve_patch_size_defaults():
    assert oe._resolve_patch_size(None) == oe._DEFAULT_PATCH_SIZE


def test_resolve_patch_size_from_config():
    assert oe._resolve_patch_size({"patch_size": 8}) == 8
    assert oe._resolve_patch_size({"patch_size": "2"}) == 2


def test_resolve_patch_size_rejects_out_of_range():
    with pytest.raises(ModelError, match="patch_size must be 1"):
        oe._resolve_patch_size({"patch_size": 9})


def test_resolve_image_size_defaults():
    assert oe._resolve_image_size(None) == oe._DEFAULT_IMAGE_SIZE


def test_resolve_image_size_from_config():
    assert oe._resolve_image_size({"image_size": 128}) == 128


def test_resolve_patch_size_env_validated(monkeypatch):
    monkeypatch.setenv("RS_EMBED_OLMOEARTH_PATCH_SIZE", "16")
    with pytest.raises(ModelError, match="patch_size must be 1"):
        oe._resolve_patch_size(None)
    monkeypatch.setenv("RS_EMBED_OLMOEARTH_PATCH_SIZE", "abc")
    with pytest.raises(ModelError, match="must be an integer"):
        oe._resolve_patch_size(None)
    monkeypatch.setenv("RS_EMBED_OLMOEARTH_PATCH_SIZE", "2")
    assert oe._resolve_patch_size(None) == 2


def test_resolve_patch_size_rejects_non_integer_config():
    with pytest.raises(ModelError, match="must be an integer"):
        oe._resolve_patch_size({"patch_size": "four"})


def test_resolve_image_size_env_validated(monkeypatch):
    monkeypatch.setenv("RS_EMBED_OLMOEARTH_IMAGE_SIZE", "abc")
    with pytest.raises(ModelError, match="must be an integer"):
        oe._resolve_image_size(None)
    monkeypatch.setenv("RS_EMBED_OLMOEARTH_IMAGE_SIZE", "128")
    assert oe._resolve_image_size(None) == 128


def test_resolve_image_size_rejects_non_positive():
    with pytest.raises(ModelError, match="must be positive"):
        oe._resolve_image_size({"image_size": 0})


def test_resolve_geometry_enforces_divisibility():
    assert oe._resolve_geometry({"image_size": 128, "patch_size": 8}) == (128, 8)
    with pytest.raises(ModelError, match="divisible by"):
        oe._resolve_geometry({"image_size": 257, "patch_size": 4})


# ---------------------------------------------------------------------------
# _date_to_timestamp
# ---------------------------------------------------------------------------


def test_date_to_timestamp_known_date():
    day, month, year = oe._date_to_timestamp("2022-07-15")
    assert day == 15
    assert month == 6  # 0-indexed: July = 6
    assert year == 2022


def test_date_to_timestamp_january():
    day, month, year = oe._date_to_timestamp("2020-01-01")
    assert month == 0  # January = 0


def test_date_to_timestamp_none_returns_default():
    day, month, year = oe._date_to_timestamp(None)
    assert isinstance(day, int)
    assert isinstance(month, int)
    assert isinstance(year, int)


# ---------------------------------------------------------------------------
# Modality helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("s2", "s2"),
        ("S2", "s2"),
        ("s1", "s1"),
        ("S1", "s1"),
        (None, "s2"),
        ("", "s2"),
    ],
)
def test_normalize_modality_valid(raw, expected):
    assert oe._normalize_modality(raw) == expected


def test_normalize_modality_raises_on_unknown():
    with pytest.raises(ModelError, match="modality must be"):
        oe._normalize_modality("landsat")


def test_modality_constants():
    assert oe._modality_n_bands("s2") == 12
    assert oe._modality_n_bands("s1") == 2
    assert oe._modality_n_band_sets("s2") == 3
    assert oe._modality_n_band_sets("s1") == 1
    assert oe._modality_field("s2") == "sentinel2_l2a"
    assert oe._modality_field("s1") == "sentinel1"


def test_s1_linear_to_db():
    lin = np.array([[[1.0, 10.0], [100.0, 0.0]]] * 2, dtype=np.float32)
    db = oe._s1_linear_to_db(lin)
    assert db.dtype == np.float32
    np.testing.assert_allclose(db[0, 0, 0], 0.0, atol=1e-5)
    np.testing.assert_allclose(db[0, 0, 1], 10.0, atol=1e-5)
    np.testing.assert_allclose(db[0, 1, 0], 20.0, atol=1e-5)
    assert np.isfinite(db).all()  # zeros clamp to eps, not -inf


# ---------------------------------------------------------------------------
# _normalize_chw
# ---------------------------------------------------------------------------


def test_normalize_chw_output_shape_and_dtype():
    raw = np.random.uniform(0, 3000, (12, 32, 32)).astype(np.float32)
    out = oe._normalize_chw(raw)
    assert out.shape == (12, 32, 32)
    assert out.dtype == np.float32


def test_normalize_chw_no_nans():
    raw = np.zeros((12, 16, 16), dtype=np.float32)
    out = oe._normalize_chw(raw)
    assert not np.any(np.isnan(out))
    assert not np.any(np.isinf(out))


def test_normalize_chw_s1_shape_and_no_nans():
    raw = np.random.uniform(-25.0, 0.0, (2, 16, 16)).astype(np.float32)  # dB
    out = oe._normalize_chw(raw, modality="s1")
    assert out.shape == (2, 16, 16)
    assert out.dtype == np.float32
    assert not np.any(np.isnan(out))


# ---------------------------------------------------------------------------
# _prepare_chw
# ---------------------------------------------------------------------------


def test_prepare_chw_resizes_to_image_size():
    raw = np.random.uniform(0, 3000, (12, 64, 64)).astype(np.float32)
    out, shape_meta = oe._prepare_chw(raw, image_size=256, patch_size=4)
    assert out.shape == (12, 256, 256)
    # already square → no pad/crop, just resize
    assert shape_meta["shape_prep"]["applied"] == "none"


def test_prepare_chw_pads_non_square_to_square():
    # 33×59 rectangular ROI (the reported field case) must be padded to square,
    # not stretched: square_hw is (59, 59) before the final resize.
    raw = np.random.uniform(0, 3000, (12, 33, 59)).astype(np.float32)
    out, shape_meta = oe._prepare_chw(raw, image_size=256, patch_size=4)
    assert out.shape == (12, 256, 256)
    sp = shape_meta["shape_prep"]
    assert sp["applied"] == "pad_to_square"
    assert sp["square_hw"] == (59, 59)


def test_prepare_chw_crop_mode():
    raw = np.random.uniform(0, 3000, (12, 33, 59)).astype(np.float32)
    out, shape_meta = oe._prepare_chw(raw, image_size=64, patch_size=4, shape_adjust="crop")
    assert out.shape == (12, 64, 64)
    assert shape_meta["shape_prep"]["applied"] == "crop_to_square"


def test_prepare_chw_rejects_non_divisible_image_size():
    raw = np.random.uniform(0, 3000, (12, 64, 64)).astype(np.float32)
    with pytest.raises(ModelError, match="positive multiple"):
        oe._prepare_chw(raw, image_size=257, patch_size=4)


def test_prepare_chw_wrong_channels_raises():
    bad = np.zeros((6, 32, 32), dtype=np.float32)
    with pytest.raises(ModelError, match="12-band"):
        oe._prepare_chw(bad, image_size=256, patch_size=4)


def test_prepare_chw_s1_resizes_and_checks_channels():
    raw = np.random.uniform(-25.0, 0.0, (2, 64, 64)).astype(np.float32)
    out, _ = oe._prepare_chw(raw, image_size=256, patch_size=4, modality="s1")
    assert out.shape == (2, 256, 256)
    with pytest.raises(ModelError, match="2-band"):
        oe._prepare_chw(
            np.zeros((12, 32, 32), dtype=np.float32),
            image_size=256,
            patch_size=4,
            modality="s1",
        )


# ---------------------------------------------------------------------------
# Catalog registration
# ---------------------------------------------------------------------------


def test_olmoearth_registered_in_catalog():
    from rs_embed.embedders.catalog import MODEL_SPECS

    assert "olmoearth" in MODEL_SPECS
    module, cls_name = MODEL_SPECS["olmoearth"]
    assert module == "onthefly_olmoearth"
    assert cls_name == "OlmoEarthEmbedder"


def test_olmoearth_lazy_loads_via_registry():
    from rs_embed.core.registry import get_embedder_cls

    cls = get_embedder_cls("olmoearth")
    assert cls is oe.OlmoEarthEmbedder


# ---------------------------------------------------------------------------
# describe()
# ---------------------------------------------------------------------------


def test_describe_returns_expected_keys():
    emb = oe.OlmoEarthEmbedder()
    info = emb.describe()
    assert info["type"] == "onthefly"
    assert "pooled" in info["output"]
    assert "grid" in info["output"]
    assert "model_config" in info
    assert "variant" in info["model_config"]
    assert len(info["input_bands"]) == 12
    assert info["defaults"]["modality"] == "s2"
    assert set(info["modalities"]) == {"s2", "s1"}
    assert info["modalities"]["s1"]["bands"] == ["VV", "VH"]
    assert info["modalities"]["s1"]["defaults"]["use_float_linear"] is False


# ---------------------------------------------------------------------------
# get_embedding — mocked forward
# ---------------------------------------------------------------------------


def _fake_encoder_output(batch_size: int = 1, hw: int = 4, d: int = 128, modality: str = "s2"):
    """Return a fake tokens_and_masks NamedTuple-like object."""
    import torch
    from olmoearth_pretrain_minimal.olmoearth_pretrain_v1.nn.flexi_vit import (  # type: ignore
        TokensAndMasks,
    )

    n_sets = 3 if modality == "s2" else 1
    tokens = torch.randn(batch_size, hw, hw, 1, n_sets, d)  # (B, H', W', T, S, D)
    mask = torch.zeros(batch_size, hw, hw, 1, n_sets)  # all ONLINE_ENCODER
    field = oe._modality_field(modality)
    return TokensAndMasks(**{field: tokens, f"{field}_mask": mask})


def _s1_sensor() -> SensorSpec:
    from rs_embed.tools.model_defaults import default_sensor_for_model

    sensor = default_sensor_for_model("olmoearth", modality="s1")
    assert sensor is not None
    return sensor


def test_get_embedding_pooled_returns_embedding(monkeypatch):
    emb = oe.OlmoEarthEmbedder()
    monkeypatch.setattr(emb, "_get_provider", lambda _: object())

    monkeypatch.setattr(
        oe,
        "_fetch_collection_patch_chw",
        lambda *a, **kw: np.full((12, 64, 64), 1500.0, dtype=np.float32),
    )
    monkeypatch.setattr(
        oe,
        "_encoder_forward",
        lambda model, sample, **kw: _fake_encoder_output(1, 4, 128),
    )

    fake_model = object()
    monkeypatch.setattr(
        oe,
        "_load_olmoearth",
        lambda variant, device: (fake_model, {"hf_repo": "allenai/OlmoEarth-v1-Nano"}, "cpu"),
    )

    out = emb.get_embedding(
        spatial=PointBuffer(lon=10.0, lat=20.0, buffer_m=256),
        temporal=TemporalSpec.year(2022),
        sensor=None,
        output=OutputSpec.pooled(),
        backend="gee",
        model_config={"temporal_mode": "single"},
    )

    assert isinstance(out, Embedding)
    assert out.data.ndim == 1
    assert out.data.dtype == np.float32
    assert out.meta["model"] == "olmoearth"
    assert "variant" in out.meta
    assert "hf_repo" in out.meta


def test_get_embedding_grid_returns_dataarray(monkeypatch):
    xr = pytest.importorskip("xarray")
    emb = oe.OlmoEarthEmbedder()

    monkeypatch.setattr(emb, "_get_provider", lambda _: object())
    monkeypatch.setattr(
        oe,
        "_fetch_collection_patch_chw",
        lambda *a, **kw: np.full((12, 64, 64), 1500.0, dtype=np.float32),
    )
    monkeypatch.setattr(
        oe,
        "_encoder_forward",
        lambda model, sample, **kw: _fake_encoder_output(1, 4, 128),
    )
    fake_model = object()
    monkeypatch.setattr(
        oe,
        "_load_olmoearth",
        lambda variant, device: (fake_model, {"hf_repo": "allenai/OlmoEarth-v1-Nano"}, "cpu"),
    )

    out = emb.get_embedding(
        spatial=PointBuffer(lon=10.0, lat=20.0, buffer_m=256),
        temporal=TemporalSpec.year(2022),
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        model_config={"temporal_mode": "single"},
    )

    assert isinstance(out, Embedding)
    assert isinstance(out.data, xr.DataArray)
    assert set(out.data.dims) == {"d", "y", "x"}
    assert out.meta["grid_kind"] == "spatial_tokens"


def test_grid_and_pooled_crop_back_to_roi(monkeypatch):
    """A padded non-square ROI must be cropped out of both grid and pooled output."""
    pytest.importorskip("xarray")
    emb = oe.OlmoEarthEmbedder()
    monkeypatch.setattr(
        oe, "_encoder_forward", lambda model, sample, **kw: _fake_encoder_output(1, 8, 64)
    )
    monkeypatch.setattr(
        oe, "_load_olmoearth", lambda variant, device: (object(), {"hf_repo": "x"}, "cpu")
    )
    rect = np.full((12, 33, 59), 1500.0, dtype=np.float32)  # padded vertically to square

    grid = emb.get_embedding(
        spatial=PointBuffer(lon=10.0, lat=20.0, buffer_m=256),
        temporal=TemporalSpec.year(2022),
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        input_chw=rect,
        model_config={"temporal_mode": "single"},
    )
    h, w = grid.meta["grid_hw"]
    assert h < w  # vertical padding cropped out → grid no longer square
    assert (grid.data.sizes["y"], grid.data.sizes["x"]) == (h, w)
    assert grid.meta["shape_prep"]["applied"] == "pad_to_square"

    pooled = emb.get_embedding(
        spatial=PointBuffer(lon=10.0, lat=20.0, buffer_m=256),
        temporal=TemporalSpec.year(2022),
        sensor=None,
        output=OutputSpec.pooled(),
        backend="gee",
        input_chw=rect,
        model_config={"temporal_mode": "single"},
    )
    assert pooled.data.shape == (64,)
    assert pooled.meta["shape_prep"]["applied"] == "pad_to_square"


def test_fetch_input_enlarges_bbox_to_square(monkeypatch):
    """A rectangular BBox is enlarged to a square fetch window in EPSG:3857."""
    from rs_embed.tools.projection import lonlat_to_web_mercator as _to_mercator

    emb = oe.OlmoEarthEmbedder()
    captured: dict = {}

    def fake_fetch(provider, *, spatial, **kw):
        captured["spatial"] = spatial
        return np.full((12, 64, 64), 1500.0, dtype=np.float32)

    monkeypatch.setattr(oe, "_fetch_collection_patch_chw", fake_fetch)
    wide = BBox(minlon=-88.23131, minlat=40.09466, maxlon=-88.22436, maxlat=40.09767)
    fr = emb.fetch_input(
        object(),
        spatial=wide,
        temporal=TemporalSpec.range("2022-06-01", "2022-09-01"),
        sensor=emb._default_sensor(),
        model_config={"temporal_mode": "single"},
    )
    sq = captured["spatial"]
    x0, y0 = _to_mercator(sq.minlon, sq.minlat)
    x1, y1 = _to_mercator(sq.maxlon, sq.maxlat)
    assert abs(abs(x1 - x0) - abs(y1 - y0)) / abs(x1 - x0) < 1e-3  # square in 3857
    rw = fr.meta["roi_window_geo"]
    assert (rw[2], rw[3]) == (0.0, 1.0)  # width preserved
    assert 0.0 < rw[0] < rw[1] < 1.0  # height is a centered sub-band


def test_fetch_square_crops_grid_back_to_roi(monkeypatch):
    """End-to-end: wide BBox → fetch-square → grid cropped back to the ROI band."""
    pytest.importorskip("xarray")
    emb = oe.OlmoEarthEmbedder()
    monkeypatch.setattr(emb, "_get_provider", lambda _: object())
    monkeypatch.setattr(
        oe,
        "_fetch_collection_patch_chw",
        lambda *a, **kw: np.full((12, 64, 64), 1500.0, dtype=np.float32),
    )
    monkeypatch.setattr(
        oe, "_encoder_forward", lambda model, sample, **kw: _fake_encoder_output(1, 8, 64)
    )
    monkeypatch.setattr(
        oe, "_load_olmoearth", lambda variant, device: (object(), {"hf_repo": "x"}, "cpu")
    )
    wide = BBox(minlon=-88.23131, minlat=40.09466, maxlon=-88.22436, maxlat=40.09767)
    out = emb.get_embedding(
        spatial=wide,
        temporal=TemporalSpec.range("2022-06-01", "2022-09-01"),
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        model_config={"temporal_mode": "single"},
    )
    h, w = out.meta["grid_hw"]
    assert h < w  # ROI is wider than tall → vertical crop back to ROI
    assert out.meta["shape_prep"]["roi_source"] == "fetch_square"


def test_fetch_square_multi_crops_grid(monkeypatch):
    """The multi (binned) path must also fetch-square and crop the grid to the ROI."""
    pytest.importorskip("xarray")
    emb = oe.OlmoEarthEmbedder()
    monkeypatch.setattr(emb, "_get_provider", lambda _: object())
    monkeypatch.setattr(
        oe,
        "_fetch_collection_binned_raw_tchw",
        lambda provider, *, spatial, bins, **kw: (
            np.full((len(bins), 12, 64, 64), 1500.0, dtype=np.float32),
            {},
        ),
    )
    monkeypatch.setattr(
        oe, "_encoder_forward", lambda model, sample, **kw: _fake_encoder_output(1, 8, 64)
    )
    monkeypatch.setattr(
        oe, "_load_olmoearth", lambda variant, device: (object(), {"hf_repo": "x"}, "cpu")
    )
    out = emb.get_embedding(
        spatial=BBox(minlon=-88.23131, minlat=40.09466, maxlon=-88.22436, maxlat=40.09767),
        temporal=TemporalSpec.range("2022-06-01", "2022-10-01"),  # 4 months → auto → multi
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
    )
    assert out.meta["temporal_mode"] == "multi"
    h, w = out.meta["grid_hw"]
    assert h < w  # wide ROI cropped back out of the fetched square
    assert out.meta["shape_prep"]["roi_source"] == "fetch_square"


def test_top_level_api_fetch_square_crops_grid(monkeypatch):
    """The API prefetch + tiling path must carry the fetch-square ROI to cropping.

    Regression guard: embedder-level tests pass spatial directly, but the public
    ``rs_embed.get_embedding`` prefetches via fetch_input and feeds the embedder
    input_chw — the ROI window must ride through fetch_meta so the grid is still
    cropped back to the rectangular ROI.
    """
    pytest.importorskip("xarray")
    import rs_embed
    import rs_embed.tools.runtime as rt

    monkeypatch.setattr(rt, "provider_factory_for_backend", lambda b: lambda: object())
    monkeypatch.setattr(
        oe,
        "_fetch_collection_binned_raw_tchw",
        lambda provider, *, spatial, bins, **kw: (
            np.full((len(bins), 12, 77, 77), 1500.0, dtype=np.float32),
            {},
        ),
    )
    monkeypatch.setattr(
        oe, "_encoder_forward", lambda model, sample, **kw: _fake_encoder_output(1, 8, 64)
    )
    monkeypatch.setattr(
        oe, "_load_olmoearth", lambda variant, device: (object(), {"hf_repo": "x"}, "cpu")
    )
    emb = rs_embed.get_embedding(
        "olmoearth",
        spatial=BBox(minlon=-88.23131, minlat=40.09466, maxlon=-88.22436, maxlat=40.09767),
        temporal=TemporalSpec.range("2022-06-01", "2022-10-01"),
        output=OutputSpec.grid(),
    )
    h, w = emb.meta["grid_hw"]
    assert h < w  # rectangular ROI cropped back, not a square grid
    assert emb.meta["shape_prep"]["roi_source"] == "fetch_square"


def test_api_path_honors_temporal_mode_single(monkeypatch):
    """Prefetch path must forward temporal_mode to fetch_input (was ignored before).

    A 4-month range defaults to auto→multi, but temporal_mode='single' must win on
    the API path exactly as it does on the direct embedder path.
    """
    pytest.importorskip("xarray")
    import rs_embed
    import rs_embed.tools.runtime as rt

    called = {"single": 0, "multi": 0}

    def fsingle(provider, *, spatial, temporal, **kw):
        called["single"] += 1
        return np.full((12, 77, 77), 1500.0, dtype=np.float32)

    def fmulti(provider, *, spatial, bins, **kw):
        called["multi"] += 1
        return np.full((len(bins), 12, 77, 77), 1500.0, dtype=np.float32), {}

    monkeypatch.setattr(rt, "provider_factory_for_backend", lambda b: lambda: object())
    monkeypatch.setattr(oe, "_fetch_collection_patch_chw", fsingle)
    monkeypatch.setattr(oe, "_fetch_collection_binned_raw_tchw", fmulti)
    monkeypatch.setattr(oe, "_encoder_forward", lambda m, s, **kw: _fake_encoder_output(1, 8, 64))
    monkeypatch.setattr(
        oe, "_load_olmoearth", lambda v, device: (object(), {"hf_repo": "x"}, "cpu")
    )
    emb = rs_embed.get_embedding(
        "olmoearth",
        spatial=BBox(minlon=-88.23, minlat=40.09, maxlon=-88.22, maxlat=40.10),
        temporal=TemporalSpec.range("2022-06-01", "2022-10-01"),
        output=OutputSpec.grid(),
        temporal_mode="single",
    )
    assert emb.meta["temporal_mode"] == "single"
    assert called["single"] == 1 and called["multi"] == 0


def test_get_embedding_uses_model_config_variant(monkeypatch):
    emb = oe.OlmoEarthEmbedder()
    monkeypatch.setattr(emb, "_get_provider", lambda _: object())
    monkeypatch.setattr(
        oe,
        "_fetch_collection_patch_chw",
        lambda *a, **kw: np.full((12, 64, 64), 1500.0, dtype=np.float32),
    )
    monkeypatch.setattr(
        oe,
        "_encoder_forward",
        lambda model, sample, **kw: _fake_encoder_output(1, 8, 768),
    )
    seen = {}

    def _fake_load(variant, device):
        seen["variant"] = variant
        return object(), {"hf_repo": "allenai/OlmoEarth-v1-Base"}, "cpu"

    monkeypatch.setattr(oe, "_load_olmoearth", _fake_load)

    out = emb.get_embedding(
        spatial=PointBuffer(lon=0.0, lat=0.0, buffer_m=256),
        temporal=TemporalSpec.year(2021),
        sensor=None,
        output=OutputSpec.pooled(),
        backend="gee",
        model_config={"variant": "base", "temporal_mode": "single"},
    )

    assert seen["variant"] == "base"
    assert out.meta["variant"] == "base"
    assert out.meta["model_size"] == "base"
    assert out.meta["model_version"] == "v1"


def test_get_embedding_accepts_input_chw(monkeypatch):
    emb = oe.OlmoEarthEmbedder()
    monkeypatch.setattr(
        oe,
        "_encoder_forward",
        lambda model, sample, **kw: _fake_encoder_output(1, 4, 128),
    )
    monkeypatch.setattr(
        oe,
        "_load_olmoearth",
        lambda variant, device: (object(), {"hf_repo": "allenai/OlmoEarth-v1_1-Tiny"}, "cpu"),
    )

    x_chw = np.full((12, 64, 64), 2000.0, dtype=np.float32)
    out = emb.get_embedding(
        spatial=PointBuffer(lon=0.0, lat=0.0, buffer_m=256),
        temporal=TemporalSpec.year(2022),
        sensor=None,
        output=OutputSpec.pooled(),
        backend="gee",
        input_chw=x_chw,
        model_config={"temporal_mode": "single"},
    )

    assert isinstance(out, Embedding)
    assert out.data.ndim == 1
    assert out.meta["temporal_mode"] == "single"
    assert "requested_temporal_mode" not in out.meta


def test_get_embedding_input_tchw_meta_reports_effective_mode(monkeypatch):
    emb = oe.OlmoEarthEmbedder()
    monkeypatch.setattr(
        oe,
        "_encoder_forward",
        lambda model, sample, **kw: _fake_encoder_output(1, 4, 128),
    )
    monkeypatch.setattr(
        oe,
        "_load_olmoearth",
        lambda variant, device: (object(), {"hf_repo": "allenai/OlmoEarth-v1_1-Tiny"}, "cpu"),
    )

    # TCHW override while temporal_mode is forced to "single":
    # meta must report the layout actually used (multi), plus the requested mode.
    x_tchw = np.full((2, 12, 64, 64), 2000.0, dtype=np.float32)
    out = emb.get_embedding(
        spatial=PointBuffer(lon=0.0, lat=0.0, buffer_m=256),
        temporal=TemporalSpec.range("2022-06-15", "2022-08-14"),  # 60d → 2 bins
        sensor=None,
        output=OutputSpec.pooled(),
        backend="gee",
        input_chw=x_tchw,
        model_config={"temporal_mode": "single"},
    )

    assert out.meta["temporal_mode"] == "multi"
    assert out.meta["requested_temporal_mode"] == "single"
    assert out.meta["n_frames"] == 2


def test_get_embedding_wrong_input_chw_raises(monkeypatch):
    emb = oe.OlmoEarthEmbedder()
    monkeypatch.setattr(
        oe,
        "_load_olmoearth",
        lambda variant, device: (object(), {"hf_repo": "allenai/OlmoEarth-v1-Nano"}, "cpu"),
    )

    with pytest.raises(ModelError, match="12 bands"):
        emb.get_embedding(
            spatial=PointBuffer(lon=0.0, lat=0.0, buffer_m=256),
            temporal=TemporalSpec.year(2022),
            sensor=None,
            output=OutputSpec.pooled(),
            backend="gee",
            input_chw=np.zeros((6, 32, 32), dtype=np.float32),
        )


# ---------------------------------------------------------------------------
# S1 modality — mocked paths
# ---------------------------------------------------------------------------


def test_fetch_input_s1_routes_to_s1_helper_and_keeps_db(monkeypatch):
    emb = oe.OlmoEarthEmbedder()
    sensor = _s1_sensor()
    assert sensor.modality == "s1"
    assert sensor.use_float_linear is False

    seen = {}

    def _fake_s1_fetch(provider, *, spatial, temporal, **kw):
        seen.update(kw)
        return np.full((2, 64, 64), -15.0, dtype=np.float32), {"iw_applied": True}

    monkeypatch.setattr(oe, "_fetch_s1_vvvh_raw_chw_with_meta", _fake_s1_fetch)

    fr = emb.fetch_input(
        object(),
        spatial=PointBuffer(lon=0.0, lat=0.0, buffer_m=256),
        temporal=TemporalSpec.year(2022),
        sensor=sensor,
        model_config={"temporal_mode": "single"},
    )
    assert fr is not None
    # dB collection by default → values pass through unconverted
    np.testing.assert_allclose(fr.data, -15.0)
    assert fr.meta == {"iw_applied": True}
    assert seen["use_float_linear"] is False
    assert seen["require_iw"] is True


def test_fetch_input_s1_converts_linear_to_db(monkeypatch):
    from dataclasses import replace

    emb = oe.OlmoEarthEmbedder()
    sensor = replace(_s1_sensor(), use_float_linear=True)

    monkeypatch.setattr(
        oe,
        "_fetch_s1_vvvh_raw_chw_with_meta",
        lambda provider, **kw: (np.full((2, 8, 8), 0.1, dtype=np.float32), {}),
    )

    fr = emb.fetch_input(
        object(),
        spatial=PointBuffer(lon=0.0, lat=0.0, buffer_m=256),
        temporal=TemporalSpec.year(2022),
        sensor=sensor,
        model_config={"temporal_mode": "single"},
    )
    assert fr is not None
    np.testing.assert_allclose(fr.data, -10.0, atol=1e-4)  # 10·log10(0.1)


def test_get_embedding_s1_pooled(monkeypatch):
    emb = oe.OlmoEarthEmbedder()
    monkeypatch.setattr(emb, "_get_provider", lambda _: object())
    monkeypatch.setattr(
        oe,
        "_fetch_s1_vvvh_raw_chw_with_meta",
        lambda provider, **kw: (
            np.full((2, 64, 64), -15.0, dtype=np.float32),
            {"iw_applied": True},
        ),
    )

    seen = {}

    def _fake_forward(model, sample, **kw):
        seen["sentinel1"] = sample.sentinel1
        seen["sentinel2_l2a"] = sample.sentinel2_l2a
        return _fake_encoder_output(1, 4, 128, modality="s1")

    monkeypatch.setattr(oe, "_encoder_forward", _fake_forward)
    monkeypatch.setattr(
        oe,
        "_load_olmoearth",
        lambda variant, device: (object(), {"hf_repo": "allenai/OlmoEarth-v1-Nano"}, "cpu"),
    )

    out = emb.get_embedding(
        spatial=PointBuffer(lon=10.0, lat=20.0, buffer_m=256),
        temporal=TemporalSpec.year(2022),
        sensor=_s1_sensor(),
        output=OutputSpec.pooled(),
        backend="gee",
        model_config={"temporal_mode": "single"},
    )

    assert isinstance(out, Embedding)
    assert out.data.ndim == 1
    assert out.meta["modality"] == "s1"
    assert out.meta["s1_fetch"] == {"iw_applied": True}
    # Sample must carry S1 tokens only (B,H,W,T,C=2)
    assert seen["sentinel2_l2a"] is None
    assert seen["sentinel1"] is not None
    assert seen["sentinel1"].shape[-1] == 2


def test_get_embedding_s1_grid(monkeypatch):
    xr = pytest.importorskip("xarray")
    emb = oe.OlmoEarthEmbedder()
    monkeypatch.setattr(emb, "_get_provider", lambda _: object())
    monkeypatch.setattr(
        oe,
        "_fetch_s1_vvvh_raw_chw_with_meta",
        lambda provider, **kw: (np.full((2, 64, 64), -15.0, dtype=np.float32), {}),
    )
    monkeypatch.setattr(
        oe,
        "_encoder_forward",
        lambda model, sample, **kw: _fake_encoder_output(1, 4, 128, modality="s1"),
    )
    monkeypatch.setattr(
        oe,
        "_load_olmoearth",
        lambda variant, device: (object(), {"hf_repo": "allenai/OlmoEarth-v1-Nano"}, "cpu"),
    )

    out = emb.get_embedding(
        spatial=PointBuffer(lon=10.0, lat=20.0, buffer_m=256),
        temporal=TemporalSpec.year(2022),
        sensor=_s1_sensor(),
        output=OutputSpec.grid(),
        backend="gee",
        model_config={"temporal_mode": "single"},
    )

    assert isinstance(out.data, xr.DataArray)
    assert set(out.data.dims) == {"d", "y", "x"}
    assert out.meta["modality"] == "s1"


def test_get_embedding_s1_wrong_input_chw_raises(monkeypatch):
    emb = oe.OlmoEarthEmbedder()
    monkeypatch.setattr(
        oe,
        "_load_olmoearth",
        lambda variant, device: (object(), {"hf_repo": "allenai/OlmoEarth-v1-Nano"}, "cpu"),
    )
    with pytest.raises(ModelError, match="2 bands"):
        emb.get_embedding(
            spatial=PointBuffer(lon=0.0, lat=0.0, buffer_m=256),
            temporal=TemporalSpec.year(2022),
            sensor=_s1_sensor(),
            output=OutputSpec.pooled(),
            backend="gee",
            input_chw=np.zeros((12, 32, 32), dtype=np.float32),
        )


def test_get_embeddings_batch_from_inputs_s1_pooled(monkeypatch):
    emb = oe.OlmoEarthEmbedder()
    monkeypatch.setattr(
        oe,
        "_load_olmoearth",
        lambda variant, device: (object(), {"hf_repo": "allenai/OlmoEarth-v1-Nano"}, "cpu"),
    )
    monkeypatch.setattr(
        oe,
        "_encoder_forward",
        lambda model, sample, **kw: _fake_encoder_output(
            sample.sentinel1.shape[0], 4, 128, modality="s1"
        ),
    )

    spatials = [PointBuffer(lon=float(i), lat=0.0, buffer_m=256) for i in range(3)]
    input_chws = [np.full((2, 64, 64), -15.0, dtype=np.float32) for _ in range(3)]

    out = emb.get_embeddings_batch_from_inputs(
        spatials=spatials,
        input_chws=input_chws,
        temporal=TemporalSpec.year(2022),
        sensor=_s1_sensor(),
        output=OutputSpec.pooled(),
        backend="gee",
    )

    assert len(out) == 3
    for e in out:
        assert e.data.shape == (128,)
        assert e.meta["modality"] == "s1"


def test_api_modality_s1_resolves_sensor():
    from rs_embed.tools.model_defaults import (
        modality_profiles_for_model,
        supports_modality_for_model,
    )

    assert supports_modality_for_model("olmoearth", "s1")
    assert supports_modality_for_model("olmoearth", "s2")
    profiles = modality_profiles_for_model("olmoearth")
    s1 = profiles["s1"]
    assert s1.collection == "COPERNICUS/S1_GRD"
    assert s1.bands == ("VV", "VH")
    assert s1.modality == "s1"
    assert s1.use_float_linear is False


# ---------------------------------------------------------------------------
# get_embeddings_batch — mocked paths
# ---------------------------------------------------------------------------


def test_get_embeddings_batch_prefetch_and_dispatch(monkeypatch):
    emb = oe.OlmoEarthEmbedder()
    monkeypatch.setenv("RS_EMBED_OLMOEARTH_FETCH_WORKERS", "1")
    monkeypatch.setattr(emb, "_get_provider", lambda _: object())
    monkeypatch.setattr(
        oe,
        "_fetch_collection_patch_chw",
        lambda *a, **kw: np.full((12, 64, 64), 1500.0, dtype=np.float32),
    )

    captured = {}

    def _fake_batch_from_inputs(**kwargs):
        captured["input_chws"] = kwargs["input_chws"]
        return [
            Embedding(data=np.array([float(i)], dtype=np.float32), meta={})
            for i in range(len(kwargs["spatials"]))
        ]

    monkeypatch.setattr(emb, "get_embeddings_batch_from_inputs", _fake_batch_from_inputs)

    spatials = [PointBuffer(lon=float(i), lat=0.0, buffer_m=256) for i in range(3)]
    out = emb.get_embeddings_batch(
        spatials=spatials,
        temporal=TemporalSpec.year(2022),
        output=OutputSpec.pooled(),
        backend="gee",
        model_config={"temporal_mode": "single"},
    )

    assert len(out) == 3
    # Inputs should be raw DN arrays (not pre-normalized)
    assert len(captured["input_chws"]) == 3
    for arr in captured["input_chws"]:
        assert arr.shape == (12, 64, 64)


def test_get_embeddings_batch_from_inputs_pooled(monkeypatch):
    emb = oe.OlmoEarthEmbedder()
    monkeypatch.setattr(
        oe,
        "_load_olmoearth",
        lambda variant, device: (object(), {"hf_repo": "allenai/OlmoEarth-v1-Nano"}, "cpu"),
    )
    call_count = {"n": 0}

    def _fake_encoder_forward(model, sample, *, patch_size, device):
        batch_size = sample.sentinel2_l2a.shape[0]
        call_count["n"] += batch_size
        return _fake_encoder_output(batch_size, 4, 128)

    monkeypatch.setattr(oe, "_encoder_forward", _fake_encoder_forward)

    spatials = [PointBuffer(lon=float(i), lat=0.0, buffer_m=256) for i in range(4)]
    input_chws = [np.full((12, 64, 64), float(i + 1) * 500, dtype=np.float32) for i in range(4)]

    out = emb.get_embeddings_batch_from_inputs(
        spatials=spatials,
        input_chws=input_chws,
        temporal=TemporalSpec.year(2022),
        output=OutputSpec.pooled(),
        backend="gee",
    )

    assert len(out) == 4
    assert call_count["n"] == 4
    for emb_out in out:
        assert isinstance(emb_out, Embedding)
        assert emb_out.data.ndim == 1
        assert emb_out.data.shape == (128,)


def test_get_embeddings_batch_from_inputs_grid(monkeypatch):
    pytest.importorskip("xarray")
    emb = oe.OlmoEarthEmbedder()
    monkeypatch.setattr(
        oe,
        "_load_olmoearth",
        lambda variant, device: (object(), {"hf_repo": "allenai/OlmoEarth-v1-Nano"}, "cpu"),
    )
    monkeypatch.setattr(
        oe,
        "_encoder_forward",
        lambda model, sample, **kw: _fake_encoder_output(sample.sentinel2_l2a.shape[0], 4, 128),
    )

    spatials = [PointBuffer(lon=0.0, lat=0.0, buffer_m=256)]
    input_chws = [np.full((12, 64, 64), 2000.0, dtype=np.float32)]

    out = emb.get_embeddings_batch_from_inputs(
        spatials=spatials,
        input_chws=input_chws,
        temporal=TemporalSpec.year(2022),
        output=OutputSpec.grid(),
        backend="gee",
    )

    import xarray as xr

    assert len(out) == 1
    assert isinstance(out[0].data, xr.DataArray)
    assert out[0].data.dims == ("d", "y", "x")


def test_get_embeddings_batch_from_inputs_length_mismatch_raises():
    emb = oe.OlmoEarthEmbedder()
    with pytest.raises(ModelError, match="length mismatch"):
        emb.get_embeddings_batch_from_inputs(
            spatials=[PointBuffer(lon=0.0, lat=0.0, buffer_m=256)],
            input_chws=[],
            temporal=TemporalSpec.year(2022),
            output=OutputSpec.pooled(),
            backend="gee",
        )


def test_get_embeddings_batch_returns_empty_for_empty_spatials():
    emb = oe.OlmoEarthEmbedder()
    out = emb.get_embeddings_batch(
        spatials=[],
        temporal=TemporalSpec.year(2022),
        output=OutputSpec.pooled(),
        backend="gee",
    )
    assert out == []


# ---------------------------------------------------------------------------
# Meta fields
# ---------------------------------------------------------------------------


def test_embedding_meta_has_required_fields(monkeypatch):
    emb = oe.OlmoEarthEmbedder()
    monkeypatch.setattr(emb, "_get_provider", lambda _: object())
    monkeypatch.setattr(
        oe,
        "_fetch_collection_patch_chw",
        lambda *a, **kw: np.full((12, 64, 64), 1500.0, dtype=np.float32),
    )
    monkeypatch.setattr(
        oe,
        "_encoder_forward",
        lambda model, sample, **kw: _fake_encoder_output(1, 4, 128),
    )
    monkeypatch.setattr(
        oe,
        "_load_olmoearth",
        lambda variant, device: (object(), {"hf_repo": "allenai/OlmoEarth-v1-Nano"}, "cpu"),
    )

    out = emb.get_embedding(
        spatial=PointBuffer(lon=5.0, lat=10.0, buffer_m=256),
        temporal=TemporalSpec.range("2022-06-01", "2022-09-01"),
        sensor=None,
        output=OutputSpec.pooled(),
        backend="gee",
        model_config={"temporal_mode": "single"},
    )

    meta = out.meta
    assert meta["model"] == "olmoearth"
    assert meta["type"] == "on_the_fly"
    assert meta["backend"] == "gee"
    assert meta["variant"] == "base_v1_2"
    assert meta["model_size"] == "base"
    assert meta["model_version"] == "v1.2"
    assert meta["patch_size"] == oe._DEFAULT_PATCH_SIZE
    assert meta["hf_repo"] is not None
    assert "temporal_range" in meta
    assert "image_size" in meta


# ---------------------------------------------------------------------------
# temporal_mode='multi' — 30-day binning
# ---------------------------------------------------------------------------


def test_split_date_range_fixed_days_strides_and_truncates():
    from rs_embed.tools.temporal import split_date_range_fixed_days

    bins = split_date_range_fixed_days("2022-06-15", "2022-07-31", stride_days=30)
    assert bins == (("2022-06-15", "2022-07-15"), ("2022-07-15", "2022-07-31"))

    # full year → 13 bins of 30d, capped at 12
    bins = split_date_range_fixed_days("2022-01-01", "2023-01-01", stride_days=30, max_bins=12)
    assert len(bins) == 12
    assert bins[0] == ("2022-01-01", "2022-01-31")
    assert bins[-1][0] == "2022-11-27"


def test_resolve_temporal_mode_sources(monkeypatch):
    assert oe._resolve_temporal_mode(None) == "auto"  # new default
    assert oe._resolve_temporal_mode({"temporal_mode": "multi"}) == "multi"
    monkeypatch.setenv("RS_EMBED_OLMOEARTH_TEMPORAL_MODE", "multi")
    assert oe._resolve_temporal_mode(None) == "multi"
    assert oe._resolve_temporal_mode({"temporal_mode": "single"}) == "single"
    with pytest.raises(ModelError, match="temporal_mode must be"):
        oe._resolve_temporal_mode({"temporal_mode": "monthly"})


def test_expand_auto_mode_picks_by_window():
    def eff(start, end, cfg=None):
        t = TemporalSpec.range(start, end)
        return oe._expand_auto_mode(oe._resolve_temporal_mode(cfg), t)

    assert eff("2022-06-01", "2022-06-15") == "single"  # 1 bin -> single
    assert eff("2022-06-01", "2022-09-01") == "multi"  # >=2 bins -> multi
    assert eff("2022-06-01", "2025-06-01") == "multi"  # long window -> multi (stretched)
    # explicit modes always pass through, regardless of window
    assert eff("2022-06-01", "2025-06-01", {"temporal_mode": "single"}) == "single"
    assert eff("2022-06-01", "2022-06-10", {"temporal_mode": "multi"}) == "multi"


def test_temporal_bins_one_year_stays_fixed_monthly():
    bins, stretched = oe._temporal_bins(TemporalSpec.range("2022-01-01", "2023-01-01"))
    assert len(bins) == 12
    assert stretched is False
    assert bins[0] == ("2022-01-01", "2022-01-31")  # in-distribution 30-day cadence


def test_temporal_bins_long_window_equal_divides_to_cover_whole_range():
    # Windows beyond ~12 months no longer drop the trailing time: they are
    # equal-divided into 12 frames that span the whole window (stretched).
    bins, stretched = oe._temporal_bins(TemporalSpec.range("2022-01-01", "2024-01-01"))
    assert len(bins) == 12
    assert stretched is True
    assert bins[0][0] == "2022-01-01"
    assert bins[-1][1] == "2024-01-01"  # full 2-year window covered, not just year 1


def test_fixed_or_equal_bins_thresholds():
    from rs_embed.tools.temporal import fixed_or_equal_bins

    # short / exactly-fitting windows keep the fixed cadence
    _, s_3mo = fixed_or_equal_bins("2022-01-01", "2022-04-01", stride_days=30, max_bins=12)
    _, s_1yr = fixed_or_equal_bins("2022-01-01", "2023-01-01", stride_days=30, max_bins=12)
    assert s_3mo is False and s_1yr is False  # 5-day remainder is negligible
    # > one full bin of trailing time would be dropped -> equal-divide instead
    bins_2yr, s_2yr = fixed_or_equal_bins("2022-01-01", "2024-01-01", stride_days=30, max_bins=12)
    assert s_2yr is True and bins_2yr[-1][1] == "2024-01-01"


def test_temporal_sampling_meta_and_warning():
    bins, stretched = oe._temporal_bins(TemporalSpec.range("2022-01-01", "2024-01-01"))
    meta = oe._temporal_sampling_meta(bins, stretched)
    assert meta["temporal_sampling"] == "equal_divided"
    assert meta["temporal_spacing_stretched"] is True
    assert meta["effective_stride_days"] > 30
    with pytest.warns(UserWarning, match="equal division"):
        oe._warn_stretched_sampling(meta)

    # fixed-stride (in-distribution) -> no flag, no warning
    fbins, fstretched = oe._temporal_bins(TemporalSpec.range("2022-01-01", "2023-01-01"))
    fmeta = oe._temporal_sampling_meta(fbins, fstretched)
    assert fmeta["temporal_sampling"] == "fixed_stride"
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # would raise if any warning fired
        oe._warn_stretched_sampling(fmeta)


def test_prepare_frames_drops_nan_frames_and_aligns_timestamps():
    bins = (
        ("2022-06-15", "2022-07-15"),
        ("2022-07-15", "2022-08-14"),
        ("2022-08-14", "2022-08-31"),
    )
    x = np.random.uniform(0, 3000, (3, 12, 32, 32)).astype(np.float32)
    x[1] = np.nan  # empty-bin sentinel
    timeline = FrameTimeline(tuple(b[0] for b in bins), "window")  # bin starts
    out, kept, dropped, shape_meta = oe._prepare_frames(
        x, timeline=timeline, modality="s2", image_size=64, patch_size=4
    )
    assert out.shape == (2, 12, 64, 64)
    assert kept.dates == ("2022-06-15", "2022-08-14")  # June and August bin starts
    assert dropped == [1]  # the empty middle bin
    assert shape_meta["shape_prep"]["applied"] == "none"  # 32×32 already square


def test_warn_dropped_bins_emits_and_lists_ranges():
    with pytest.warns(UserWarning, match="dropped 1 of 3 temporal bin"):
        oe._warn_dropped_bins([("2022-07-15", "2022-08-14")], n_bins=3, n_frames=2)


def test_warn_dropped_bins_silent_when_none():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # would raise if any warning fired
        oe._warn_dropped_bins([], n_bins=3, n_frames=3)


def test_multi_meta_extra_records_bins_and_dropped():
    extra = oe._multi_meta_extra(
        "multi", {"temporal_sampling": "fixed_stride"}, 3, [("2022-07-15", "2022-08-14")]
    )
    assert extra["n_bins"] == 3
    assert extra["dropped_bins"] == [["2022-07-15", "2022-08-14"]]
    assert extra["temporal_sampling"] == "fixed_stride"
    # single mode and no-drop cases stay minimal
    assert oe._multi_meta_extra("single", {}, 3, []) == {}
    assert "dropped_bins" not in oe._multi_meta_extra("multi", {}, 3, [])


def test_prepare_frames_all_nan_raises():
    x = np.full((1, 2, 8, 8), np.nan, dtype=np.float32)
    timeline = FrameTimeline(("2022-06-15",), "window")
    with pytest.raises(ModelError, match="All frames"):
        oe._prepare_frames(x, timeline=timeline, modality="s1", image_size=32, patch_size=4)


def test_series_not_matching_the_30_day_bins_is_dated_by_splitting_the_window():
    """A user series need not have one frame per 30-day bin (it used to raise)."""
    t = TemporalSpec.range("2022-06-15", "2022-08-14")  # two 30-day bins
    bins, stretched = oe._temporal_bins(t)
    x = np.random.uniform(0, 3000, (3, 12, 8, 8)).astype(np.float32)
    item = oe._prepare_input(
        x,
        t,
        bins=bins,
        stretched=stretched,
        modality="s2",
        image_size=32,
        patch_size=4,
        shape_adjust="pad",
    )
    assert item.mode == "multi" and item.frames.shape[0] == 3
    # equal thirds of the 60-day window, each stamped with its start (OlmoEarth's anchor)
    assert item.timeline == FrameTimeline(("2022-06-15", "2022-07-05", "2022-07-25"), "window")
    assert item.sampling_meta == {}  # the frames are not the window's 30-day bins
    assert item.date_str is None


def test_single_bin_series_is_dated_at_the_bin_start():
    """A window shorter than 30 days is one bin; its frame keeps the bin start."""
    t = TemporalSpec.range("2022-06-20", "2022-07-15")
    bins, stretched = oe._temporal_bins(t)
    assert len(bins) == 1
    x = np.random.uniform(0, 3000, (1, 12, 8, 8)).astype(np.float32)
    item = oe._prepare_input(
        x,
        t,
        bins=bins,
        stretched=stretched,
        modality="s2",
        image_size=32,
        patch_size=4,
        shape_adjust="pad",
    )
    assert item.mode == "multi"
    assert item.timestamps == [(20, 5, 2022)]  # not the window midpoint (2 July)


def test_declared_acquisition_dates_are_the_olmoearth_timestamps():
    t = TemporalSpec.at("2022-06-02", "2022-06-12", "2022-08-25")
    bins, stretched = oe._temporal_bins(t)
    x = np.random.uniform(0, 3000, (3, 12, 8, 8)).astype(np.float32)
    x[1] = np.nan  # an empty frame is dropped with its own date
    item = oe._prepare_input(
        x,
        t,
        bins=bins,
        stretched=stretched,
        modality="s2",
        image_size=32,
        patch_size=4,
        shape_adjust="pad",
    )
    assert item.timestamps == [(2, 5, 2022), (25, 7, 2022)]
    assert item.timeline.source == "acquisition"
    assert item.sampling_meta == {"temporal_sampling": "acquisition"}
    # an empty user frame is reported by its date, not as a cloud-filtered 30-day bin
    assert (item.dropped, item.n_bins) == ([], 0)
    assert item.dropped_dates == ["2022-06-12"]
    with pytest.warns(UserWarning, match=r"dropped 1 of 3 frame\(s\) \(no valid pixels\)"):
        assert item.report_dropped_frames() == {"dropped_frame_dates": ["2022-06-12"]}


def test_build_sample_multi_frame_shapes():
    pytest.importorskip("torch")
    x = np.zeros((3, 2, 16, 16), dtype=np.float32)
    ts = [(15, 5, 2022), (15, 6, 2022), (14, 7, 2022)]
    sample = oe._build_sample(x, timestamps=ts, modality="s1")
    assert tuple(sample.sentinel1.shape) == (1, 16, 16, 3, 2)  # (B,H,W,T,C)
    assert tuple(sample.sentinel1_mask.shape) == (1, 16, 16, 3, 1)  # S=1 for s1
    assert tuple(sample.timestamps.shape) == (1, 3, 3)
    assert sample.timestamps[0, 2].tolist() == [14, 7, 2022]


def test_fetch_input_multi_s2_routes_to_binned_helper(monkeypatch):
    emb = oe.OlmoEarthEmbedder()
    seen = {}

    def _fake_binned(provider, *, spatial, bins, **kw):
        seen["bins"] = bins
        seen["collection"] = kw["collection"]
        return np.zeros((len(bins), 12, 8, 8), dtype=np.float32), {"frames": [], "n_empty": 0}

    monkeypatch.setattr(oe, "_fetch_collection_binned_raw_tchw", _fake_binned)
    fr = emb.fetch_input(
        object(),
        spatial=PointBuffer(lon=0.0, lat=0.0, buffer_m=256),
        temporal=TemporalSpec.range("2022-06-15", "2022-07-31"),
        sensor=None or emb._default_sensor(),
        model_config={"temporal_mode": "multi"},
    )
    assert fr is not None
    assert fr.data.shape == (2, 12, 8, 8)
    assert fr.meta["temporal_mode"] == "multi"
    assert seen["bins"][0] == ("2022-06-15", "2022-07-15")


def test_fetch_input_multi_s1_converts_linear_and_keeps_nan(monkeypatch):
    from dataclasses import replace

    emb = oe.OlmoEarthEmbedder()
    sensor = replace(_s1_sensor(), use_float_linear=True)

    def _fake_binned_s1(provider, *, spatial, bins, **kw):
        arr = np.full((len(bins), 2, 8, 8), 0.1, dtype=np.float32)
        arr[1] = np.nan  # empty bin sentinel
        return arr, {"frames": [], "n_empty": 1}

    monkeypatch.setattr(oe, "_fetch_s1_vvvh_binned_raw_tchw", _fake_binned_s1)
    fr = emb.fetch_input(
        object(),
        spatial=PointBuffer(lon=0.0, lat=0.0, buffer_m=256),
        temporal=TemporalSpec.range("2022-06-01", "2022-08-30"),
        sensor=sensor,
        model_config={"temporal_mode": "multi"},
    )
    assert fr is not None
    np.testing.assert_allclose(fr.data[0], -10.0, atol=1e-4)  # 10·log10(0.1)
    assert np.isnan(fr.data[1]).all()  # sentinel survives dB conversion


def test_get_embedding_multi_s1_pooled(monkeypatch):
    emb = oe.OlmoEarthEmbedder()
    monkeypatch.setattr(emb, "_get_provider", lambda _: object())

    def _fake_binned_s1(provider, *, spatial, bins, **kw):
        arr = np.full((len(bins), 2, 64, 64), -15.0, dtype=np.float32)
        arr[1] = np.nan
        return arr, {"frames": [{"start": s, "end": e, "empty": False} for s, e in bins]}

    monkeypatch.setattr(oe, "_fetch_s1_vvvh_binned_raw_tchw", _fake_binned_s1)

    seen = {}

    def _fake_forward(model, sample, **kw):
        seen["t"] = sample.sentinel1.shape[3]
        seen["ts"] = sample.timestamps[0].tolist()
        return _fake_encoder_output(1, 4, 128, modality="s1")

    monkeypatch.setattr(oe, "_encoder_forward", _fake_forward)
    monkeypatch.setattr(
        oe,
        "_load_olmoearth",
        lambda variant, device: (object(), {"hf_repo": "allenai/OlmoEarth-v1-Nano"}, "cpu"),
    )

    out = emb.get_embedding(
        spatial=PointBuffer(lon=10.0, lat=20.0, buffer_m=256),
        temporal=TemporalSpec.range("2022-06-15", "2022-09-15"),  # 92d → 4 bins
        sensor=_s1_sensor(),
        output=OutputSpec.pooled(),
        backend="gee",
        model_config={"temporal_mode": "multi"},
    )

    assert out.meta["temporal_mode"] == "multi"
    assert out.meta["n_frames"] == 3  # 4 bins, 1 empty → 3 frames
    assert seen["t"] == 3
    # timestamps = surviving bin starts: 06-15, 08-14, 09-13 (07-15 bin was empty)
    assert seen["ts"] == [[15, 5, 2022], [14, 7, 2022], [13, 8, 2022]]


def test_get_embeddings_batch_from_inputs_multi_variable_frames(monkeypatch):
    emb = oe.OlmoEarthEmbedder()
    monkeypatch.setattr(
        oe,
        "_load_olmoearth",
        lambda variant, device: (object(), {"hf_repo": "allenai/OlmoEarth-v1-Nano"}, "cpu"),
    )
    monkeypatch.setattr(
        oe,
        "_encoder_forward",
        lambda model, sample, **kw: _fake_encoder_output(
            sample.sentinel2_l2a.shape[0], 4, 128, modality="s2"
        ),
    )

    t = TemporalSpec.range("2022-06-15", "2022-08-14")  # 60d → 2 bins
    full = np.random.uniform(0, 3000, (2, 12, 64, 64)).astype(np.float32)
    partial = full.copy()
    partial[1] = np.nan  # second item lost its second bin

    out = emb.get_embeddings_batch_from_inputs(
        spatials=[PointBuffer(lon=0.0, lat=0.0, buffer_m=256)] * 2,
        input_chws=[full, partial],
        temporal=t,
        output=OutputSpec.pooled(),
        backend="gee",
    )

    assert len(out) == 2
    assert out[0].meta["n_frames"] == 2
    assert out[1].meta["n_frames"] == 1
    for e in out:
        assert e.data.shape == (128,)


# ── resolve_input_image_size (flexible-size tiling threshold) ──────


def test_resolve_input_image_size_defaults_to_training_tile():
    emb = oe.OlmoEarthEmbedder()
    assert emb.resolve_input_image_size(None) == oe._DEFAULT_IMAGE_SIZE


def test_resolve_input_image_size_honors_model_config():
    emb = oe.OlmoEarthEmbedder()
    assert emb.resolve_input_image_size({"image_size": 512, "patch_size": 8}) == 512


def test_resolve_input_image_size_rejects_non_divisible():
    emb = oe.OlmoEarthEmbedder()
    with pytest.raises(ModelError, match="divisible"):
        emb.resolve_input_image_size({"image_size": 130, "patch_size": 4})


def test_resolve_input_image_size_adapts_to_input():
    emb = oe.OlmoEarthEmbedder()
    # already patch-divisible -> consumed natively as-is
    assert emb.resolve_input_image_size(None, input_hw=(300, 300)) == 300
    # snapped up to the next patch multiple (default patch 4)
    assert emb.resolve_input_image_size(None, input_hw=(301, 299)) == 304
    # explicit config wins over the input
    assert (
        emb.resolve_input_image_size({"image_size": 512, "patch_size": 8}, input_hw=(300, 300))
        == 512
    )


def test_tiled_dispatch_model_config_injects_image_size():
    emb = oe.OlmoEarthEmbedder()
    assert emb.tiled_dispatch_model_config(None, tile_size=256) == {"image_size": 256}
    out = emb.tiled_dispatch_model_config({"variant": "base"}, tile_size=128)
    assert out == {"variant": "base", "image_size": 128}
