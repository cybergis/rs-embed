"""Tests for the bring-your-own-data API (get_embedding_from_data & friends).

These use mock embedders registered in the test so they don't require GEE,
torch, or any real model weights. list_models_for_data is additionally
exercised against the real catalog, which only reads static describe()
metadata.
"""

import warnings

import numpy as np
import pytest
import xarray as xr

from rs_embed import (
    UserData,
    get_embedding_from_data,
    get_embeddings_batch_from_data,
    list_models_for_data,
)
from rs_embed.core import registry
from rs_embed.core.embedding import Embedding
from rs_embed.core.errors import ModelError, SpecError
from rs_embed.core.products import ProductShiftWarning, collection_for_product
from rs_embed.core.specs import ModelInputSpec, OutputSpec, PointBuffer, TemporalSpec
from rs_embed.embedders.base import EmbedderBase
from rs_embed.embedders.catalog import MODEL_SPECS
from rs_embed.tools.temporal import TemporalRegime

S2 = "COPERNICUS/S2_SR_HARMONIZED"
_POINT = PointBuffer(lon=-88.2, lat=40.1, buffer_m=320)


class _MockFromDataEmbedder(EmbedderBase):
    """Captures the inputs it receives; no I/O."""

    model_name = "mock_from_data"
    last_input = None
    last_sensor = None
    last_model_config = None
    last_spatial = None
    seen_temporals: list = []

    def describe(self):
        return {
            "type": "mock",
            "backend": ["gee", "auto"],
            "output": ["pooled", "grid"],
            "inputs": {"collection": S2, "bands": ["B4", "B3", "B2"]},
        }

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
        model_config=None,
    ):
        type(self).last_input = input_chw
        type(self).last_sensor = sensor
        type(self).last_model_config = model_config
        type(self).last_spatial = spatial
        type(self).seen_temporals.append(temporal)
        return Embedding(
            data=np.arange(4, dtype=np.float32),
            meta={"model": self.model_name, "output": output.mode, "temporal": temporal},
        )


class _MockTimeEncodingFromDataEmbedder(_MockFromDataEmbedder):
    """Declares that its forward pass encodes acquisition time."""

    model_name = "mock_from_data_time"
    _temporal_regime = TemporalRegime(anchor="mid")


class _MockL1CFromDataEmbedder(_MockFromDataEmbedder):
    """Takes S2 L1C, and L2A as an accepted substitute."""

    model_name = "mock_from_data_l1c"
    input_spec = ModelInputSpec.from_product(
        "s2_l1c", bands=("B4", "B3", "B2"), accepts=("s2_l2a",)
    )

    def describe(self):
        return {**super().describe(), "inputs": self.input_spec.describe_inputs()}


class _MockL1CGridFromDataEmbedder(_MockL1CFromDataEmbedder):
    """Returns a grid DataArray whose attrs copy the meta, as embedders do."""

    model_name = "mock_from_data_l1c_grid"

    def get_embedding(self, **kwargs):
        meta = {"model": self.model_name, "source": self.input_spec.collection, "product": "s2_l1c"}
        grid = xr.DataArray(np.zeros((2, 2, 2), dtype=np.float32), dims=("d", "y", "x"), attrs=meta)
        return Embedding(data=grid, meta=dict(meta))


class _MockPrecomputedFromDataEmbedder(EmbedderBase):
    model_name = "mock_from_data_precomputed"
    _is_precomputed = True

    def describe(self):
        return {"type": "precomputed", "backend": ["local"], "output": ["pooled"]}


class _MockGeorefFromDataEmbedder(_MockFromDataEmbedder):
    model_name = "mock_from_data_georef"
    _requires_georef = True


class _MockChunkTrackingEmbedder(_MockFromDataEmbedder):
    model_name = "mock_from_data_chunks"
    seen_chunk_sizes: list = []

    def get_embeddings_batch_from_inputs(self, *, spatials, input_chws, **kwargs):
        type(self).seen_chunk_sizes.append(len(input_chws))
        return super().get_embeddings_batch_from_inputs(
            spatials=spatials, input_chws=input_chws, **kwargs
        )


class _MockTiledFromDataEmbedder(_MockFromDataEmbedder):
    """Advertises a tile size (defaults.image_size) so the tiler engages."""

    model_name = "mock_from_data_tiled"
    seen_input_shapes: list = []
    from_inputs_calls: int = 0

    def describe(self):
        desc = super().describe()
        desc["defaults"] = {"image_size": 4}
        return desc

    def get_embedding(self, **kwargs):
        x = kwargs.get("input_chw")
        if x is not None:
            type(self).seen_input_shapes.append(tuple(np.asarray(x).shape))
        return super().get_embedding(**kwargs)

    def get_embeddings_batch_from_inputs(self, *, spatials, input_chws, **kwargs):
        type(self).from_inputs_calls += 1
        return super().get_embeddings_batch_from_inputs(
            spatials=spatials, input_chws=input_chws, **kwargs
        )


class _MockFlexTiledEmbedder(_MockTiledFromDataEmbedder):
    """Flexible-size model: adapts to the input (patch multiple of 4) unless
    an explicit model_config image_size restores fixed-size behavior."""

    model_name = "mock_from_data_flex"

    def resolve_input_image_size(self, model_config, *, input_hw=None):
        explicit = (model_config or {}).get("image_size")
        if explicit is not None:
            return int(explicit)
        if input_hw is None:
            return 4
        side = max(int(input_hw[0]), int(input_hw[1]))
        return max(4, -(-side // 4) * 4)


@pytest.fixture(autouse=True)
def register_mocks():
    registry.register("mock_from_data")(_MockFromDataEmbedder)
    registry.register("mock_from_data_precomputed")(_MockPrecomputedFromDataEmbedder)
    registry.register("mock_from_data_georef")(_MockGeorefFromDataEmbedder)
    registry.register("mock_from_data_chunks")(_MockChunkTrackingEmbedder)
    registry.register("mock_from_data_tiled")(_MockTiledFromDataEmbedder)
    registry.register("mock_from_data_flex")(_MockFlexTiledEmbedder)
    registry.register("mock_from_data_l1c")(_MockL1CFromDataEmbedder)
    registry.register("mock_from_data_time")(_MockTimeEncodingFromDataEmbedder)
    registry.register("mock_from_data_l1c_grid")(_MockL1CGridFromDataEmbedder)
    _MockChunkTrackingEmbedder.seen_chunk_sizes = []
    _MockTiledFromDataEmbedder.seen_input_shapes = []
    _MockTiledFromDataEmbedder.from_inputs_calls = 0
    _MockFlexTiledEmbedder.seen_input_shapes = []
    _MockFlexTiledEmbedder.from_inputs_calls = 0
    _MockFromDataEmbedder.last_input = None
    _MockFromDataEmbedder.last_sensor = None
    _MockFromDataEmbedder.last_model_config = None
    _MockFromDataEmbedder.last_spatial = None
    _MockFromDataEmbedder.seen_temporals = []
    yield


def _twelve_band_userdata(
    *, fill_by_channel=True, hw=(8, 8), temporal=None, declare_bands=True, spatial=_POINT
):
    bands = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12")
    if fill_by_channel:
        arr = np.stack([np.full(hw, i * 1000.0, dtype=np.float32) for i in range(len(bands))])
    else:
        arr = np.full((len(bands), *hw), 5000.0, dtype=np.float32)
    return UserData(
        data=arr,
        collection="s2",
        spatial=spatial,
        bands=bands if declare_bands else None,
        temporal=temporal,
    )


# ── single ─────────────────────────────────────────────────────────


def test_superset_data_is_sliced_to_model_band_order():
    emb = get_embedding_from_data("mock_from_data", _twelve_band_userdata())
    x = _MockFromDataEmbedder.last_input
    assert x is not None and x.shape == (3, 8, 8)
    # model order (B4, B3, B2) -> channels 3, 2, 1 of the declared 12-band cube
    assert [float(x[i, 0, 0]) for i in range(3)] == [3000.0, 2000.0, 1000.0]
    assert emb.data.shape == (4,)


def test_omitted_bands_default_to_canonical_s2_order():
    emb = get_embedding_from_data("mock_from_data", _twelve_band_userdata(declare_bands=False))
    x = _MockFromDataEmbedder.last_input
    assert [float(x[i, 0, 0]) for i in range(3)] == [3000.0, 2000.0, 1000.0]
    assert emb.meta["user_input"]["declared_bands"][:3] == ["B1", "B2", "B3"]


def test_temporal_travels_with_the_data():
    t = TemporalSpec.year(2022)
    emb = get_embedding_from_data("mock_from_data", _twelve_band_userdata(temporal=t))
    assert emb.meta["temporal"] == t


def test_frame_dates_travel_with_the_data():
    t = TemporalSpec.at("2022-04-03")
    emb = get_embedding_from_data("mock_from_data", _twelve_band_userdata(temporal=t))
    assert _MockFromDataEmbedder.seen_temporals == [t]
    assert emb.meta["temporal"] == t


def test_provider_entry_points_refuse_frame_dates():
    from rs_embed import get_embedding, get_embeddings_batch, inspect_provider_patch
    from rs_embed.core.specs import SensorSpec

    t = TemporalSpec.at("2022-04-03")
    with pytest.raises(SpecError, match="only for user-provided data"):
        get_embedding("mock_from_data", spatial=_POINT, temporal=t)
    with pytest.raises(SpecError, match="only for user-provided data"):
        get_embeddings_batch("mock_from_data", spatials=[_POINT], temporal=t)
    with pytest.raises(SpecError, match="only for user-provided data"):
        inspect_provider_patch(
            spatial=_POINT, temporal=t, sensor=SensorSpec(collection=S2, bands=("B4",))
        )


def _series_userdata(n_frames, temporal):
    one = _twelve_band_userdata(temporal=None)
    return UserData(
        data=np.stack([one.data] * n_frames),
        collection="s2",
        spatial=_POINT,
        bands=one.bands,
        temporal=temporal,
    )


def test_series_without_frame_dates_warns_a_time_encoding_model():
    window = TemporalSpec.range("2022-04-01", "2022-10-01")
    with pytest.warns(UserWarning, match=r"3-frame UserData declares only a time window"):
        get_embedding_from_data("mock_from_data_time", _series_userdata(3, window))
    dated = TemporalSpec.at("2022-04-03", "2022-05-03", "2022-06-03")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        get_embedding_from_data("mock_from_data_time", _series_userdata(3, dated))
        # a model that does not encode time has nothing to misdate
        get_embedding_from_data("mock_from_data", _series_userdata(3, window))


def test_frame_date_warning_names_the_default_window_and_the_callers_line():
    with pytest.warns(UserWarning, match="declares no temporal, so the package default") as rec:
        get_embedding_from_data("mock_from_data_time", _series_userdata(3, None))
    with pytest.warns(UserWarning, match="declares only a time window") as rec_batch:
        get_embeddings_batch_from_data(
            "mock_from_data_time",
            [_series_userdata(3, TemporalSpec.range("2022-04-01", "2022-10-01"))],
        )
    for r in (*rec, *rec_batch):
        if "frame dates are derived" in str(r.message):
            assert r.filename == __file__


def test_user_input_meta_records_declaration_and_selection():
    emb = get_embedding_from_data("mock_from_data", _twelve_band_userdata())
    ui = emb.meta["user_input"]
    assert ui["source"] == "user_data"
    assert ui["collection"] == S2
    assert ui["bands_used"] == ["B4", "B3", "B2"]
    assert ui["channel_indices"] == [3, 2, 1]


def test_missing_band_refuses_with_band_name():
    data = UserData(
        data=np.full((2, 8, 8), 5000.0, dtype=np.float32),
        collection="s2",
        spatial=_POINT,
        bands=("B2", "B3"),
    )
    with pytest.raises(ModelError, match=r"lacks \['B4'\]"):
        get_embedding_from_data("mock_from_data", data)


def test_collection_mismatch_refuses():
    data = UserData(
        data=np.full((3, 8, 8), 0.5, dtype=np.float32),
        collection="s1",
        spatial=_POINT,
        bands=("VV", "VH", "ANGLE"),
    )
    with pytest.raises(ModelError, match="collection"):
        get_embedding_from_data("mock_from_data", data)


def test_exact_product_records_its_provenance():
    emb = get_embedding_from_data("mock_from_data", _twelve_band_userdata())
    ui = emb.meta["user_input"]
    assert (ui["product"], ui["model_product"], ui["product_match"]) == ("s2_l2a",) * 2 + ("exact",)
    assert (emb.meta["source"], emb.meta["product"]) == (S2, "s2_l2a")


def test_accepted_product_warns_and_records_the_data_product():
    with pytest.warns(ProductShiftWarning, match="takes s2_l1c input; the data is s2_l2a"):
        emb = get_embedding_from_data("mock_from_data_l1c", _twelve_band_userdata())
    ui = emb.meta["user_input"]
    assert (ui["product"], ui["model_product"], ui["product_match"]) == (
        "s2_l2a",
        "s2_l1c",
        "accepted",
    )
    # The pixels are the declaration's, whatever the model's sensor says.
    assert (emb.meta["source"], emb.meta["product"]) == (S2, "s2_l2a")
    x = _MockL1CFromDataEmbedder.last_input
    assert [float(x[i, 0, 0]) for i in range(3)] == [3000.0, 2000.0, 1000.0]


def test_accepted_product_warning_points_into_rs_embed():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        get_embeddings_batch_from_data("mock_from_data_l1c", [_twelve_band_userdata()])
    shift = [w for w in caught if issubclass(w.category, ProductShiftWarning)]
    assert shift and shift[0].filename.endswith("rs_embed/api.py")


def test_grid_attrs_record_the_declared_product():
    with pytest.warns(ProductShiftWarning):
        emb = get_embedding_from_data(
            "mock_from_data_l1c_grid", _twelve_band_userdata(), output=OutputSpec.grid()
        )
    for record in (emb.meta, emb.data.attrs):
        assert (record["source"], record["product"]) == (S2, "s2_l2a")


def test_product_neither_own_nor_accepted_refuses_naming_both():
    data = UserData(
        data=np.full((2, 8, 8), 0.5, dtype=np.float32),
        collection="s1",
        spatial=_POINT,
        bands=("VV", "VH"),
    )
    with pytest.raises(ModelError, match=r"\(s2_l1c\) and also accepts s2_l2a"):
        get_embedding_from_data("mock_from_data_l1c", data)


def test_precomputed_model_refuses():
    with pytest.raises(ModelError, match="precomputed"):
        get_embedding_from_data("mock_from_data_precomputed", _twelve_band_userdata())


def test_missing_spatial_is_accepted_by_non_georef_models():
    emb = get_embedding_from_data("mock_from_data", _twelve_band_userdata(spatial=None))
    assert emb.data.shape == (4,)
    assert _MockFromDataEmbedder.last_input is not None


def test_missing_spatial_refuses_georef_conditioned_models():
    with pytest.raises(ModelError, match="conditions on request geometry"):
        get_embedding_from_data("mock_from_data_georef", _twelve_band_userdata(spatial=None))


def test_georef_model_accepts_data_with_spatial():
    emb = get_embedding_from_data("mock_from_data_georef", _twelve_band_userdata())
    assert emb.data.shape == (4,)


def test_invalid_userdata_raises_specerror():
    bad = UserData(
        data=np.zeros((4, 8, 8), dtype=np.float32),
        collection="s2",
        spatial=_POINT,
        bands=("B2", "B3"),
    )
    with pytest.raises(SpecError, match="channels"):
        get_embedding_from_data("mock_from_data", bad)


def test_model_kwargs_are_forwarded_as_model_config():
    get_embedding_from_data("mock_from_data", _twelve_band_userdata(), variant="large")
    assert _MockFromDataEmbedder.last_model_config == {"variant": "large"}


def test_output_mode_is_passed_through():
    emb = get_embedding_from_data(
        "mock_from_data",
        _twelve_band_userdata(),
        output=OutputSpec.pooled(),
    )
    assert emb.meta["output"] == "pooled"


# ── batch ──────────────────────────────────────────────────────────


def test_batch_returns_one_embedding_per_item():
    datas = [_twelve_band_userdata(), _twelve_band_userdata()]
    embs = get_embeddings_batch_from_data("mock_from_data", datas)
    assert len(embs) == 2
    assert all(e.meta["user_input"]["channel_indices"] == [3, 2, 1] for e in embs)


def test_batch_groups_by_temporal_and_preserves_order():
    t22, t23 = TemporalSpec.year(2022), TemporalSpec.year(2023)
    datas = [
        _twelve_band_userdata(temporal=t22),
        _twelve_band_userdata(temporal=t23),
        _twelve_band_userdata(temporal=t22),
    ]
    embs = get_embeddings_batch_from_data("mock_from_data", datas)
    assert [e.meta["temporal"] for e in embs] == [t22, t23, t22]
    # two distinct temporals -> two dispatches covering all three items
    assert sorted(_MockFromDataEmbedder.seen_temporals, key=str) == sorted([t22, t22, t23], key=str)


def test_batch_splits_items_with_the_same_window_but_different_frame_dates():
    def _on(day):
        return TemporalSpec(mode="range", start="2022-04-01", end="2022-05-01", dates=(day,))

    datas = [
        _twelve_band_userdata(temporal=_on("2022-04-03")),
        _twelve_band_userdata(temporal=_on("2022-04-20")),
        _twelve_band_userdata(temporal=_on("2022-04-03")),
    ]
    embs = get_embeddings_batch_from_data("mock_from_data", datas)
    assert [e.meta["temporal"].dates for e in embs] == [
        ("2022-04-03",),
        ("2022-04-20",),
        ("2022-04-03",),
    ]
    assert sorted(t.dates for t in _MockFromDataEmbedder.seen_temporals) == [
        ("2022-04-03",),
        ("2022-04-03",),
        ("2022-04-20",),
    ]


def test_batch_empty_refuses():
    with pytest.raises(ModelError, match="non-empty"):
        get_embeddings_batch_from_data("mock_from_data", [])


def test_batch_size_chunks_the_dispatch():
    datas = [_twelve_band_userdata() for _ in range(5)]
    embs = get_embeddings_batch_from_data("mock_from_data_chunks", datas, batch_size=2)
    assert len(embs) == 5
    assert _MockChunkTrackingEmbedder.seen_chunk_sizes == [2, 2, 1]


def test_batch_size_default_dispatches_once():
    datas = [_twelve_band_userdata() for _ in range(3)]
    get_embeddings_batch_from_data("mock_from_data_chunks", datas)
    assert _MockChunkTrackingEmbedder.seen_chunk_sizes == [3]


def test_invalid_batch_size_refuses():
    with pytest.raises(ModelError, match="batch_size"):
        get_embeddings_batch_from_data("mock_from_data", [_twelve_band_userdata()], batch_size=0)


# ── input_prep: tile default vs resize ─────────────────────────────


def test_large_input_is_tiled_by_default():
    # 8x8 input, model tile size 4 -> 2x2 grid of native-resolution 4x4 tiles.
    emb = get_embedding_from_data("mock_from_data_tiled", _twelve_band_userdata(hw=(8, 8)))
    assert _MockTiledFromDataEmbedder.seen_input_shapes == [(3, 4, 4)] * 4
    prep = emb.meta["input_prep"]
    assert prep["resolved_mode"] == "tile"
    assert emb.meta["user_input"]["bands_used"] == ["B4", "B3", "B2"]


def test_input_prep_resize_opts_out_of_tiling():
    emb = get_embedding_from_data(
        "mock_from_data_tiled", _twelve_band_userdata(hw=(8, 8)), input_prep="resize"
    )
    # One call with the full-size array; the embedder handles the downsample.
    assert _MockTiledFromDataEmbedder.seen_input_shapes == [(3, 8, 8)]
    assert emb.meta["input_prep"]["resolved_mode"] == "resize"


def test_tile_sized_inputs_keep_batched_dispatch_under_tile_default():
    # Items a single tile already covers cannot tile -> one batched dispatch.
    datas = [_twelve_band_userdata(hw=(4, 4)), _twelve_band_userdata(hw=(4, 4))]
    embs = get_embeddings_batch_from_data("mock_from_data_tiled", datas)
    assert _MockTiledFromDataEmbedder.from_inputs_calls == 1
    assert _MockTiledFromDataEmbedder.seen_input_shapes == [(3, 4, 4)] * 2
    assert all(e.meta["input_prep"]["resolved_mode"] == "resize" for e in embs)


def test_flexible_model_consumes_large_input_natively_by_default():
    emb = get_embedding_from_data("mock_from_data_flex", _twelve_band_userdata(hw=(8, 8)))
    assert _MockFlexTiledEmbedder.seen_input_shapes == [(3, 8, 8)]
    assert emb.meta["input_prep"]["resolved_mode"] == "native"


def test_flexible_native_pass_warns_above_threshold(monkeypatch):
    import rs_embed.tools.runtime as rt

    monkeypatch.setattr(rt, "_FLEX_NATIVE_WARN_PX", 6)
    with pytest.warns(UserWarning, match="native pass"):
        get_embedding_from_data("mock_from_data_flex", _twelve_band_userdata(hw=(8, 8)))


def test_flexible_explicit_image_size_restores_tiling():
    emb = get_embedding_from_data(
        "mock_from_data_flex", _twelve_band_userdata(hw=(8, 8)), image_size=4
    )
    assert _MockFlexTiledEmbedder.seen_input_shapes == [(3, 4, 4)] * 4
    assert emb.meta["input_prep"]["resolved_mode"] == "tile"


def test_flexible_items_group_by_native_size():
    datas = [
        _twelve_band_userdata(hw=(8, 8)),
        _twelve_band_userdata(hw=(12, 12)),
        _twelve_band_userdata(hw=(8, 8)),
    ]
    embs = get_embeddings_batch_from_data("mock_from_data_flex", datas)
    # two distinct native sizes -> two batch dispatches, all full-size inputs
    assert _MockFlexTiledEmbedder.from_inputs_calls == 2
    assert sorted(_MockFlexTiledEmbedder.seen_input_shapes) == [(3, 8, 8), (3, 8, 8), (3, 12, 12)]
    assert len(embs) == 3


# ── list_models_for_data over the real catalog ─────────────────────


def test_list_models_for_data_over_catalog_with_12_band_s2():
    report = list_models_for_data(_twelve_band_userdata(fill_by_channel=False))
    by_model = {r["model"]: r for r in report}

    # Precomputed models are incompatible with an explicit reason.
    for name in ("tessera", "gse", "copernicus"):
        assert not by_model[name]["compatible"]
        assert "precomputed" in by_model[name]["reason"]

    # MODIS-based SatVision cannot take S2 data.
    assert not by_model["satvision"]["compatible"]

    # A 12-band S2 L2A cube serves the S2-default models.
    for name in ("galileo", "prithvi", "clay", "scalemae", "satmae"):
        assert by_model[name]["compatible"], by_model[name]["reason"]
        assert by_model[name]["bands_used"]
    # galileo takes S2 L1C and accepts L2A as a substitute.
    assert by_model["galileo"]["match"] == "accepted"
    assert by_model["prithvi"]["match"] == "exact"


def test_list_models_for_data_reports_the_product_match(monkeypatch):
    # The report walks the catalog; the registry supplies the mock class.
    monkeypatch.setitem(MODEL_SPECS, "mock_from_data_l1c", ("test", "_MockL1CFromDataEmbedder"))
    report = list_models_for_data(_twelve_band_userdata(fill_by_channel=False))
    by_model = {r["model"]: r for r in report}
    assert (by_model["agrifm"]["match"], by_model["agrifm"]["warning"]) == ("exact", None)
    for name in ("mock_from_data_l1c", "galileo"):
        l1c = by_model[name]
        assert l1c["compatible"] and l1c["match"] == "accepted"
        assert "also accepts" in l1c["warning"]
    assert by_model["gse"]["match"] == "incompatible"

    data = UserData(
        data=np.zeros((13, 8, 8), dtype=np.float32), collection="s2_l1c", spatial=_POINT
    )
    by_model = {r["model"]: r for r in list_models_for_data(data)}
    for name in ("mock_from_data_l1c", "galileo"):
        assert (by_model[name]["match"], by_model[name]["warning"]) == ("exact", None)
    assert by_model["agrifm"]["match"] == "incompatible"
    assert collection_for_product("s2_l2a") in by_model["agrifm"]["reason"]


def test_list_models_for_data_reports_the_modality_that_serves_the_data():
    l1c = UserData(data=np.zeros((13, 8, 8), dtype=np.float32), collection="s2_l1c", spatial=_POINT)
    by_model = {r["model"]: r for r in list_models_for_data(l1c)}
    satmaepp = by_model["satmaepp"]
    assert satmaepp["compatible"]
    assert (satmaepp["modality"], satmaepp["match"]) == ("s2_10b", "exact")
    # L2A serves satmaepp's default (rgb) exactly; s2_10b would only accept it.
    by_model = {r["model"]: r for r in list_models_for_data(_twelve_band_userdata())}
    assert (by_model["satmaepp"]["modality"], by_model["satmaepp"]["match"]) == (None, "exact")
    assert (by_model["galileo"]["modality"], by_model["galileo"]["match"]) == (None, "accepted")
    s1 = UserData(
        data=np.zeros((2, 8, 8), dtype=np.float32),
        collection="s1",
        bands=("VV", "VH"),
        spatial=_POINT,
    )
    by_model = {r["model"]: r for r in list_models_for_data(s1)}
    assert (by_model["olmoearth"]["compatible"], by_model["olmoearth"]["modality"]) == (True, "s1")
    assert not by_model["agrifm"]["compatible"] and by_model["agrifm"]["modality"] is None


def test_list_models_for_data_reports_undeclared_bands_per_model():
    # Without band names, a 10-channel S2 array has no canonical order; that
    # is a reason per model, not an error for the whole report.
    data = UserData(data=np.zeros((10, 8, 8), dtype=np.float32), collection="s2", spatial=_POINT)
    by_model = {r["model"]: r for r in list_models_for_data(data)}
    assert not by_model["agrifm"]["compatible"]
    assert "Declare bands explicitly" in by_model["agrifm"]["reason"]
    # The product itself is agrifm's own; only the bands are wrong.
    assert by_model["agrifm"]["match"] == "exact"


def test_list_models_for_data_without_spatial_flags_georef_models():
    report = list_models_for_data(_twelve_band_userdata(fill_by_channel=False, spatial=None))
    by_model = {r["model"]: r for r in report}
    for name in ("clay", "prithvi"):
        assert not by_model[name]["compatible"]
        assert "geometry" in by_model[name]["reason"]
    assert by_model["galileo"]["compatible"]


def test_list_models_for_data_rgb_only_declaration():
    data = UserData(
        data=np.full((3, 8, 8), 5000.0, dtype=np.float32),
        collection="s2",
        spatial=_POINT,
        bands=("B4", "B3", "B2"),
    )
    report = list_models_for_data(data)
    by_model = {r["model"]: r for r in report}
    assert by_model["scalemae"]["compatible"]
    assert not by_model["galileo"]["compatible"]
    assert "lacks" in by_model["galileo"]["reason"]


# ── georeferenced declarations (crs + transform) ───────────────────


def _utm_userdata(*, hw=(20, 20), lon=-88.2, lat=40.1, crs="EPSG:32616", spatial=None):
    """A 12-band 10 m raster in UTM centered on (lon, lat); channel i is constant i*1000."""
    from affine import Affine
    from pyproj import Transformer

    bands = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12")
    arr = np.stack([np.full(hw, i * 1000.0, dtype=np.float32) for i in range(len(bands))])
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    transform = Affine(10, 0, x - hw[1] * 5, 0, -10, y + hw[0] * 5)
    return UserData(
        data=arr, collection="s2", bands=bands, spatial=spatial, crs=crs, transform=transform
    )


def test_georeferenced_data_is_resampled_onto_common_grid():
    data = _utm_userdata()
    emb = get_embedding_from_data("mock_from_data", data)

    x = _MockFromDataEmbedder.last_input
    assert x.shape[0] == 3
    # 200 m of UTM at lat 40 spans ~260 m of EPSG:3857 -> more than 20 px at 10 m.
    assert x.shape[1] > 20 and x.shape[2] > 20
    # Nearest-neighbour keeps values exact; model band order still B4, B3, B2.
    assert [float(x[i, 5, 5]) for i in range(3)] == [3000.0, 2000.0, 1000.0]

    proj = emb.meta["user_input"]["projection"]
    assert proj["aligned"] is True
    assert proj["crs"] == "EPSG:32616"
    assert proj["output_crs"] == "EPSG:3857"
    assert proj["input_hw"] == (20, 20)
    assert proj["grid_hw"] == (x.shape[1], x.shape[2])
    assert proj["scale_m"] == _MockFromDataEmbedder.last_sensor.scale_m


def test_georeferenced_data_derives_spatial_from_footprint():
    data = _utm_userdata()
    get_embedding_from_data("mock_from_data", data)
    sp = _MockFromDataEmbedder.last_spatial
    assert sp is not None
    assert sp.minlon < -88.2 < sp.maxlon
    assert sp.minlat < 40.1 < sp.maxlat


def test_georeferenced_data_satisfies_georef_conditioned_models():
    emb = get_embedding_from_data("mock_from_data_georef", _utm_userdata())
    assert emb.data.shape == (4,)


def test_explicit_spatial_wins_over_raster_footprint():
    data = _utm_userdata(spatial=_POINT)
    get_embedding_from_data("mock_from_data", data)
    assert _MockFromDataEmbedder.last_spatial is _POINT


def test_ungeoreferenced_data_passes_through_unchanged():
    emb = get_embedding_from_data("mock_from_data", _twelve_band_userdata())
    assert _MockFromDataEmbedder.last_input.shape == (3, 8, 8)
    assert emb.meta["user_input"]["projection"] == {"crs": None, "aligned": False}


def test_georeferenced_data_near_utm_zone_edge_warns():
    # Zone 16 ends at lon -84; a zone-16 raster centered 30 m east of it spills over.
    data = _utm_userdata(lon=-83.9997, lat=40.1)
    with pytest.warns(UserWarning, match="UTM zone boundary"):
        get_embedding_from_data("mock_from_data", data)
