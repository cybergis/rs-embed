import numpy as np
import pytest

from rs_embed.core.embedding import Embedding
from rs_embed.core.specs import BBox, InputPrepSpec, OutputSpec
from rs_embed.core.types import ExportConfig
from rs_embed.tools.tiling import (
    INPUT_PREP_VERSION,
    _call_embedder_get_embedding_with_input_prep,
    _slice_and_pad_tile,
    _snap_axis_to_tile,
    _tile_yx_starts,
)


class _FakeTileEmbedder:
    model_name = "fake_tile"

    def __init__(self):
        self.single_calls = 0
        self.batch_calls = 0
        self.batch_input_shapes = []
        self.batch_input_topleft = []

    def describe(self):
        return {"defaults": {"image_size": 4}}

    def get_embedding(
        self,
        *,
        spatial,
        temporal=None,
        sensor=None,
        output=OutputSpec.pooled(),
        backend="gee",
        device="cpu",
        input_chw=None,
    ):
        self.single_calls += 1
        x = np.asarray(input_chw, dtype=np.float32)
        if output.mode == "grid":
            return Embedding(
                data=x[:1].copy(),
                meta={
                    "y_axis_direction": "north_to_south",
                    "grid_hw": (int(x.shape[-2]), int(x.shape[-1])),
                },
            )
        return Embedding(data=np.asarray([float(x.mean())], dtype=np.float32), meta={})

    def get_embeddings_batch_from_inputs(
        self,
        *,
        spatials,
        input_chws,
        temporal=None,
        sensor=None,
        output=OutputSpec.pooled(),
        backend="gee",
        device="cpu",
    ):
        self.batch_calls += 1
        self.batch_input_shapes.extend([tuple(np.asarray(x).shape) for x in input_chws])
        self.batch_input_topleft.extend([float(np.asarray(x)[0, 0, 0]) for x in input_chws])
        return [
            self.get_embedding(
                spatial=sp,
                temporal=temporal,
                sensor=sensor,
                output=output,
                backend=backend,
                device=device,
                input_chw=x,
            )
            for sp, x in zip(spatials, input_chws, strict=True)
        ]


def _bbox():
    return BBox(minlon=0.0, minlat=0.0, maxlon=1.0, maxlat=1.0)


def test_tiled_grid_stitch_restores_shape_and_values():
    emb = _FakeTileEmbedder()
    x = np.arange(36, dtype=np.float32).reshape(1, 6, 6)

    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        device="cpu",
        input_chw=x,
        input_prep=InputPrepSpec.tile(tile_size=4, max_tiles=9, pad_edges=True),
    )

    arr = np.asarray(out.data, dtype=np.float32)
    assert arr.shape == (1, 6, 6)
    np.testing.assert_allclose(arr, x)
    assert out.meta["input_prep"]["resolved_mode"] == "tile"
    assert out.meta["input_prep"]["tile_count"] == 4
    assert out.meta["input_prep"]["tile_layout"] == "cover_shift"
    assert out.meta["input_prep"]["stitch_policy"] == "midpoint_cut"
    assert out.meta["grid_hw"] == (6, 6)
    assert emb.batch_calls >= 1


def test_tiled_fixed_size_model_pads_short_axis_and_crops():
    """Wide/flat ROI: tiles are padded square; pad cells crop out of the stitch.

    The tiling layer never hands a model a rectangular tile (square-input
    embedders center-pad rectangles internally, which the stitcher cannot
    see). The short axis is edge-replicate padded to a square tile and the
    ownership mapping crops the pad cells, so the original values come back
    exactly. (regression: the old skip-padding path assumed fixed-size models
    stretch rectangles; they pad, which broke the stitch geometry.)
    """
    emb = _FakeTileEmbedder()  # describe().defaults.image_size = 4 → fixed input size
    # H=3 (< tile_size 4 → single y-tile, fed unpadded), W=6 (> 4 → two x-tiles).
    x = np.arange(18, dtype=np.float32).reshape(1, 3, 6)

    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        device="cpu",
        input_chw=x,
        input_prep=InputPrepSpec.tile(tile_size=4, max_tiles=9, pad_edges=True),
    )

    arr = np.asarray(out.data, dtype=np.float32)
    # Pad cells are cropped by the ownership mapping, so the original values
    # come back exactly and the short axis stays at its native 3 rows.
    assert arr.shape == (1, 3, 6)
    np.testing.assert_allclose(arr, x)
    assert out.meta["grid_hw"] == (3, 6)
    assert out.meta["input_prep"]["stitched_grid_shape"] == (3, 6)
    assert out.meta["input_prep"]["pad_edges"] is True
    assert out.meta["input_prep"]["pad_policy"] == "edge_replicate"


def test_tiled_fixed_size_model_anisotropic_tall_thin():
    """Tall/thin ROI is the symmetric case: tile the long (height) axis."""
    emb = _FakeTileEmbedder()
    # H=6 (> 4 → two y-tiles), W=3 (< 4 → single x-tile, fed unpadded).
    x = np.arange(18, dtype=np.float32).reshape(1, 6, 3)

    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        device="cpu",
        input_chw=x,
        input_prep=InputPrepSpec.tile(tile_size=4, max_tiles=9, pad_edges=True),
    )

    arr = np.asarray(out.data, dtype=np.float32)
    assert arr.shape == (1, 6, 3)
    np.testing.assert_allclose(arr, x)
    assert out.meta["input_prep"]["pad_policy"] == "edge_replicate"


def test_slice_and_pad_tile_replicates_edge_not_constant_fill():
    """Edge padding must replicate boundary pixels, not write a constant fill.

    A patch/ViT model tokenizes the padded tile; constant (zero) padding turns
    the patch straddling the valid/pad boundary into an out-of-distribution
    token that renders as a flat "dead band". Edge replication keeps that patch
    on real surface values. (regression: residual band on Prithvi's short edge.)
    """
    # Distinct per-row values so a replicated edge is visibly different from a
    # constant fill of 0.0.
    x = np.arange(1, 4, dtype=np.float32)[:, None] * np.ones((1, 3), dtype=np.float32)
    x = x[None]  # (1, 3, 3): rows are 1.0, 2.0, 3.0

    tile, meta = _slice_and_pad_tile(x, y0=0, x0=0, tile_size=5, pad_edges=True, fill_value=0.0)
    assert tile.shape == (1, 5, 5)
    assert meta["valid_h"] == 3 and meta["valid_w"] == 3
    # Bottom padding rows replicate the last valid row (3.0), not the 0.0 fill.
    np.testing.assert_allclose(tile[0, 3:, :3], 3.0)
    # Right padding cols replicate the last valid col of each row.
    np.testing.assert_allclose(tile[0, :3, 3:], np.broadcast_to(x[0, :, 2:3], (3, 2)))
    assert not np.any(tile == 0.0)


def test_tiled_nonresize_model_edge_pads_and_crops():
    """Models without a fixed input size keep the edge-replicate + crop fallback.

    A model that advertises no image_size may require exactly ``tile_size``
    tiles, so the short axis is edge-padded to ``tile_size`` and the stitcher
    crops the padded fraction back off (the replicated pad never reaches output).
    """

    class _NonResizePassthrough:
        model_name = "nonresize_passthrough"

        def describe(self):
            return {"defaults": {}}  # no image_size → not resize-capable

        def get_embedding(
            self,
            *,
            spatial,
            temporal=None,
            sensor=None,
            output=OutputSpec.pooled(),
            backend="gee",
            device="cpu",
            input_chw=None,
        ):
            xx = np.asarray(input_chw, dtype=np.float32)
            return Embedding(
                data=xx[:1].copy(),
                meta={"grid_hw": (int(xx.shape[-2]), int(xx.shape[-1]))},
            )

    emb = _NonResizePassthrough()
    # H=3 (< tile_size 4 → single y-tile, edge-padded to 4), W=6 (> 4 → two x-tiles).
    x = np.arange(1, 19, dtype=np.float32).reshape(1, 3, 6)

    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        device="cpu",
        input_chw=x,
        input_prep=InputPrepSpec.tile(tile_size=4, max_tiles=9, pad_edges=True),
    )

    arr = np.asarray(out.data, dtype=np.float32)
    # Padded 4th row cropped → native 3 rows; replicated pad never reaches output.
    assert arr.shape == (1, 3, 6)
    np.testing.assert_allclose(arr, x)
    assert out.meta["input_prep"]["pad_edges"] is True
    assert out.meta["input_prep"]["pad_policy"] == "edge_replicate"


def test_tiled_extreme_short_axis_pads_and_crops_exactly():
    """A very short axis is padded to a square tile and cropped back exactly —
    no upsampling of few native pixels, no warning needed."""
    emb = _FakeTileEmbedder()
    # tile_size=20: H=4 (heavily padded per tile), W=40 (> 20 → tiled).
    x = np.arange(4 * 40, dtype=np.float32).reshape(1, 4, 40)

    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        device="cpu",
        input_chw=x,
        input_prep=InputPrepSpec.tile(tile_size=20, max_tiles=16, pad_edges=True),
    )
    arr = np.asarray(out.data, dtype=np.float32)
    assert arr.shape == (1, 4, 40)
    np.testing.assert_allclose(arr, x)


def test_tiled_pooled_mean_uses_area_weighted_merge():
    emb = _FakeTileEmbedder()
    x = np.arange(36, dtype=np.float32).reshape(1, 6, 6)

    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.pooled("mean"),
        backend="gee",
        device="cpu",
        input_chw=x,
        input_prep=InputPrepSpec.tile(tile_size=4, max_tiles=9, pad_edges=False),
    )

    arr = np.asarray(out.data, dtype=np.float32)
    assert arr.shape == (1,)
    np.testing.assert_allclose(arr[0], float(x.mean()), rtol=0, atol=1e-6)
    assert out.meta["input_prep"]["merged_output"] == "pooled_reduce"


def test_tiled_pooled_max_merges_fixed_mean_tiles_as_a_mean():
    """A model whose pooled vector ignores pooling (a CLS token or fixed mean)
    records requested_pooling; its tiles merge like its pooled vector (#140)."""

    class _FixedMeanTiles(_FakeTileEmbedder):
        def get_embedding(self, *, output=OutputSpec.pooled(), **kwargs):
            emb = super().get_embedding(output=output, **kwargs)
            return Embedding(
                data=emb.data,
                meta={"pooling": "model_pooled", "requested_pooling": output.pooling},
            )

    x = np.arange(36, dtype=np.float32).reshape(1, 6, 6)

    def merged(embedder):
        return _call_embedder_get_embedding_with_input_prep(
            embedder=embedder,
            spatial=_bbox(),
            temporal=None,
            sensor=None,
            output=OutputSpec.pooled("max"),
            backend="gee",
            device="cpu",
            input_chw=x,
            input_prep=InputPrepSpec.tile(tile_size=4, max_tiles=9, pad_edges=False),
        )

    out = merged(_FixedMeanTiles())
    np.testing.assert_allclose(np.asarray(out.data)[0], float(x.mean()), rtol=0, atol=1e-6)
    assert out.meta["requested_pooling"] == "max"
    # A token-pooling model's tiles still merge by max.
    assert float(np.asarray(merged(_FakeTileEmbedder()).data)[0]) > float(x.mean())


def test_tiled_single_path_falls_back_when_batch_lacks_model_config():
    class _BatchWithoutModelConfig:
        model_name = "batch_without_model_config"

        def __init__(self):
            self.batch_calls = 0
            self.single_model_configs = []

        def describe(self):
            return {"defaults": {"image_size": 4}}

        def get_embedding(
            self,
            *,
            spatial,
            temporal=None,
            sensor=None,
            model_config=None,
            output=OutputSpec.pooled(),
            backend="gee",
            device="cpu",
            input_chw=None,
        ):
            self.single_model_configs.append(model_config)
            return Embedding(
                data=np.asarray([float(model_config["value"])], dtype=np.float32),
                meta={},
            )

        def get_embeddings_batch_from_inputs(
            self,
            *,
            spatials,
            input_chws,
            temporal=None,
            sensor=None,
            output=OutputSpec.pooled(),
            backend="gee",
            device="cpu",
        ):
            self.batch_calls += 1
            return [
                Embedding(data=np.asarray([0.0], dtype=np.float32), meta={}) for _ in input_chws
            ]

    emb = _BatchWithoutModelConfig()
    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.pooled("mean"),
        backend="gee",
        device="cpu",
        input_chw=np.ones((1, 5, 5), dtype=np.float32),
        # tile_snap_frac=0 keeps the 5x5/tile-4 cover-shift overlap (4 tiles) so this
        # test exercises the multi-tile single-call fallback; snapping would otherwise
        # collapse the 1px overhang to a single 4x4 tile.
        input_prep=InputPrepSpec.tile(tile_size=4, max_tiles=16, tile_snap_frac=0.0),
        model_config={"value": 7.0},
    )

    assert emb.batch_calls == 0
    assert emb.single_model_configs == [{"value": 7.0}] * 4
    np.testing.assert_allclose(np.asarray(out.data), np.asarray([7.0], dtype=np.float32))
    assert out.meta["input_prep"]["tile_count"] == 4


def test_auto_mode_falls_back_to_resize_when_tile_budget_exceeded():
    emb = _FakeTileEmbedder()
    x = np.arange(36, dtype=np.float32).reshape(1, 6, 6)

    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        device="cpu",
        input_chw=x,
        input_prep=InputPrepSpec.auto(tile_size=4, max_tiles=1),
    )

    arr = np.asarray(out.data, dtype=np.float32)
    assert arr.shape == (1, 6, 6)
    np.testing.assert_allclose(arr, x)
    # Auto fell back to a plain resize, but the embedding is still stamped with a
    # versioned input_prep block for reproducibility provenance.
    prep = out.meta["input_prep"]
    assert prep["requested_mode"] == "auto"
    assert prep["resolved_mode"] == "resize"
    assert prep["prep_version"] == INPUT_PREP_VERSION
    assert "tile_count" not in prep


def test_cover_shift_tile_positions_avoid_padding_for_300_with_224():
    ys, xs = _tile_yx_starts(h=300, w=300, tile_size=224, stride=224)
    assert ys == [0, 76]
    assert xs == [0, 76]

    emb = _FakeTileEmbedder()
    x = np.arange(300 * 300, dtype=np.float32).reshape(1, 300, 300)
    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        device="cpu",
        input_chw=x,
        input_prep=InputPrepSpec.tile(tile_size=224),
    )

    assert out.meta["input_prep"]["tile_count"] == 4
    assert sorted(emb.batch_input_shapes) == [(1, 224, 224)] * 4
    assert sorted(int(v) for v in emb.batch_input_topleft) == [0, 76, 22800, 22876]


# ---------------------------------------------------------------------------
# Tiled batch inference across multiple spatial points
# ---------------------------------------------------------------------------


class _FakeTileEmbedderWithBase(_FakeTileEmbedder):
    """Subclass that satisfies EmbedderBase contract checks used by InferenceEngine."""

    def describe(self):
        return {"defaults": {"image_size": 4}}

    def get_embedding(
        self,
        *,
        spatial,
        temporal=None,
        sensor=None,
        output=OutputSpec.pooled(),
        backend="gee",
        device="cpu",
        input_chw=None,
    ):
        self.single_calls += 1
        x = np.asarray(input_chw, dtype=np.float32)
        if output.mode == "grid":
            return Embedding(
                data=x[:1].copy(),
                meta={
                    "y_axis_direction": "north_to_south",
                    "grid_hw": (int(x.shape[-2]), int(x.shape[-1])),
                },
            )
        return Embedding(data=np.asarray([float(x.mean())], dtype=np.float32), meta={})


def _make_engine(tile_size: int = 4, max_tiles: int = 16, max_tiles_hard: int = 1024) -> tuple:
    from rs_embed.pipelines.inference import InferenceEngine

    cfg = ExportConfig(
        input_prep=InputPrepSpec.tile(
            tile_size=tile_size, max_tiles=max_tiles, max_tiles_hard=max_tiles_hard
        )
    )
    engine = InferenceEngine(device="cpu", output=OutputSpec.pooled("mean"), config=cfg)
    return engine


def test_run_batch_tiled_aggregates_multiple_points():
    """_run_batch_tiled should tile each image and return one result per spatial point."""
    import threading

    emb = _FakeTileEmbedderWithBase()
    lock = threading.RLock()
    engine = _make_engine(tile_size=4)

    n_points = 3
    # Each image is 6x6 → 4 tiles of size 4x4
    images = {
        i: np.arange(36, dtype=np.float32).reshape(1, 6, 6) * (i + 1) for i in range(n_points)
    }
    spatials = [
        BBox(minlon=float(i), minlat=0.0, maxlon=float(i + 1), maxlat=1.0) for i in range(n_points)
    ]

    done_indices: list[int] = []

    out, succeeded = engine._run_batch_tiled(
        idxs=list(range(n_points)),
        spatials=spatials,
        temporal=None,
        sensor=None,
        embedder=emb,
        lock=lock,
        backend="gee",
        get_input_fn=lambda i: images[i],
        batch_size=16,
        continue_on_error=False,
        on_done=done_indices.append,
        use_lock=False,
        model_name="fake_tile",
    )

    assert succeeded, "tiled batch should succeed"
    assert set(out.keys()) == set(range(n_points))
    for i in range(n_points):
        assert out[i].status.value == "ok", f"point {i} failed: {out[i].error}"
        assert out[i].embedding is not None

    assert sorted(done_indices) == list(range(n_points))
    # 3 points × 4 tiles each = 12 total tiles processed via batch API
    assert emb.batch_calls >= 1
    total_tiles = sum(len(s) for s in [emb.batch_input_shapes])
    assert total_tiles == n_points * 4


def test_run_batch_tiled_honors_max_tiles():
    """_run_batch_tiled should reject inputs that exceed input_prep.max_tiles_hard."""
    import threading

    emb = _FakeTileEmbedderWithBase()
    lock = threading.RLock()
    engine = _make_engine(tile_size=4, max_tiles=1, max_tiles_hard=1)
    image = np.arange(25, dtype=np.float32).reshape(1, 5, 5)
    done_indices: list[int] = []

    out, succeeded = engine._run_batch_tiled(
        idxs=[0],
        spatials=[_bbox()],
        temporal=None,
        sensor=None,
        embedder=emb,
        lock=lock,
        backend="gee",
        get_input_fn=lambda i: image,
        batch_size=16,
        continue_on_error=True,
        on_done=done_indices.append,
        use_lock=False,
        model_name="fake_tile",
    )

    assert succeeded
    assert out[0].status.value == "failed"
    assert "would create 4 tiles (> max_tiles_hard=1)" in str(out[0].error)
    assert done_indices == [0]
    assert emb.batch_calls == 0
    assert emb.batch_input_shapes == []


def test_run_batch_tiled_continue_on_error_skips_oversized_point():
    """A point exceeding max_tiles must not abort stitching for the valid points."""
    import threading

    emb = _FakeTileEmbedderWithBase()
    lock = threading.RLock()
    engine = _make_engine(tile_size=4, max_tiles=1, max_tiles_hard=1)

    # Index 1 (5x5 → 4 tiles) exceeds max_tiles_hard=1; indices 0 and 2 (4x4 → 1 tile) are valid.
    images = {
        0: np.arange(16, dtype=np.float32).reshape(1, 4, 4),
        1: np.arange(25, dtype=np.float32).reshape(1, 5, 5),
        2: np.arange(16, dtype=np.float32).reshape(1, 4, 4) * 2,
    }
    spatials = [
        BBox(minlon=float(i), minlat=0.0, maxlon=float(i + 1), maxlat=1.0) for i in range(3)
    ]
    done_indices: list[int] = []

    out, succeeded = engine._run_batch_tiled(
        idxs=[0, 1, 2],
        spatials=spatials,
        temporal=None,
        sensor=None,
        embedder=emb,
        lock=lock,
        backend="gee",
        get_input_fn=lambda i: images[i],
        batch_size=16,
        continue_on_error=True,
        on_done=done_indices.append,
        use_lock=False,
        model_name="fake_tile",
    )

    assert succeeded, "tiled batch should succeed despite one oversized point"
    assert set(out.keys()) == {0, 1, 2}
    assert out[0].status.value == "ok", f"point 0 failed: {out[0].error}"
    assert out[2].status.value == "ok", f"point 2 failed: {out[2].error}"
    assert out[1].status.value == "failed"
    assert "would create 4 tiles (> max_tiles_hard=1)" in str(out[1].error)
    assert sorted(done_indices) == [0, 1, 2]


def test_run_batch_tiled_falls_back_when_batch_lacks_model_config():
    """_run_batch_tiled should not silently drop model_config for tiled batch calls."""
    import threading

    class _BatchWithoutModelConfig(_FakeTileEmbedderWithBase):
        def __init__(self):
            super().__init__()
            self.batch_calls = 0

        def get_embedding(
            self,
            *,
            spatial,
            temporal=None,
            sensor=None,
            model_config=None,
            output=OutputSpec.pooled(),
            backend="gee",
            device="cpu",
            input_chw=None,
        ):
            return Embedding(
                data=np.asarray([float(model_config["value"])], dtype=np.float32),
                meta={},
            )

        def get_embeddings_batch_from_inputs(
            self,
            *,
            spatials,
            input_chws,
            temporal=None,
            sensor=None,
            output=OutputSpec.pooled(),
            backend="gee",
            device="cpu",
        ):
            self.batch_calls += 1
            return [
                Embedding(data=np.asarray([0.0], dtype=np.float32), meta={}) for _ in input_chws
            ]

    emb = _BatchWithoutModelConfig()
    lock = threading.RLock()
    engine = _make_engine(tile_size=4, max_tiles=16)
    fetched: list[int] = []

    out, succeeded = engine._run_batch_tiled(
        idxs=[0],
        spatials=[_bbox()],
        temporal=None,
        sensor=None,
        embedder=emb,
        lock=lock,
        backend="gee",
        get_input_fn=lambda i: fetched.append(i) or np.ones((1, 5, 5), dtype=np.float32),
        batch_size=16,
        continue_on_error=False,
        on_done=lambda i: None,
        use_lock=False,
        model_name="fake_tile",
        model_config={"value": 7.0},
    )

    assert not succeeded
    assert out == {}
    assert fetched == []
    assert emb.batch_calls == 0


def test_infer_chunk_tile_mode_uses_batch_on_gpu(monkeypatch):
    """infer_chunk with input_prep='tile' should reach _run_batch_tiled when GPU available."""
    import threading

    from rs_embed.pipelines import inference as inf_mod

    emb = _FakeTileEmbedderWithBase()
    lock = threading.RLock()

    # Force prefer_batch=True without a real GPU
    monkeypatch.setattr(inf_mod, "_device_has_gpu", lambda _: True)

    from rs_embed.core.specs import InputPrepSpec, OutputSpec
    from rs_embed.core.types import ExportConfig, ModelConfig
    from rs_embed.pipelines.inference import InferenceEngine

    cfg = ExportConfig(input_prep=InputPrepSpec.tile(tile_size=4, max_tiles=16))
    engine = InferenceEngine(device="cpu", output=OutputSpec.pooled("mean"), config=cfg)

    n = 2
    images = {i: np.ones((1, 6, 6), dtype=np.float32) * (i + 1) for i in range(n)}
    spatials = [
        BBox(minlon=float(i), minlat=0.0, maxlon=float(i + 1), maxlat=1.0) for i in range(n)
    ]

    tiled_called: list[bool] = []
    original_run_batch_tiled = engine._run_batch_tiled

    def _spy_tiled(**kwargs):
        tiled_called.append(True)
        return original_run_batch_tiled(**kwargs)

    engine._run_batch_tiled = _spy_tiled

    from rs_embed.core.specs import SensorSpec
    from rs_embed.tools.serialization import sensor_cache_key

    sensor = SensorSpec(collection="FAKE/S2", bands=("B2", "B3", "B4"), scale_m=10, fill_value=0.0)
    skey = sensor_cache_key(sensor)
    prefetch_cache = {(i, skey): images[i] for i in range(n)}

    # Patch resolve_model_context to return our fake embedder
    from rs_embed.pipelines.inference import _ModelContext

    monkeypatch.setattr(
        engine,
        "_resolve_model_context",
        lambda **kw: _ModelContext(
            embedder=emb,
            lock=lock,
            skey=skey,
            needs_provider_input=True,
        ),
    )

    mc = ModelConfig(name="fake_tile", backend="gee", sensor=sensor)
    out = engine.infer_chunk(
        idxs=list(range(n)),
        spatials=spatials,
        temporal=None,
        models=[mc],
        prefetch_cache=prefetch_cache,
        prefetch_errors={},
    )

    assert len(tiled_called) >= 1, "_run_batch_tiled was not invoked"
    for i in range(n):
        key = (i, mc.name)
        assert key in out, f"missing result for {key}"
        assert out[key].status.value == "ok"


def test_snap_axis_to_tile_unit():
    # Small overhang past a tile multiple -> snap down to the multiple.
    assert _snap_axis_to_tile(68, tile_size=64, snap_frac=0.25) == 64
    assert _snap_axis_to_tile(130, tile_size=64, snap_frac=0.25) == 128  # 2px over 128
    assert _snap_axis_to_tile(5, tile_size=4, snap_frac=0.25) == 4
    # Large overhang -> already small overlap, keep native (no fabricated pixels).
    assert _snap_axis_to_tile(96, tile_size=64, snap_frac=0.25) == 96
    assert _snap_axis_to_tile(126, tile_size=64, snap_frac=0.25) == 126
    # Exact multiple and sub-tile dims are untouched.
    assert _snap_axis_to_tile(128, tile_size=64, snap_frac=0.25) == 128
    assert _snap_axis_to_tile(40, tile_size=64, snap_frac=0.25) == 40
    # frac=0 disables snapping entirely.
    assert _snap_axis_to_tile(68, tile_size=64, snap_frac=0.0) == 68


def test_snap_disabled_keeps_native_overlap_tiling():
    """With snapping off, a 1px overhang still spawns the cover-shift overlap tiles."""
    emb = _FakeTileEmbedder()
    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        device="cpu",
        input_chw=np.ones((1, 5, 5), dtype=np.float32),
        input_prep=InputPrepSpec.tile(tile_size=4, max_tiles=16, tile_snap_frac=0.0),
    )
    assert out.meta["input_prep"]["resolved_mode"] == "tile"
    assert out.meta["input_prep"]["tile_count"] == 4


def test_snap_collapses_small_overhang_to_single_tile():
    """A 1px overhang that snaps to one tile is dispatched whole, unsnapped.

    The snap only exists to avoid near-duplicate shifted edge tiles; once the
    input fits one tile there is nothing to tile, so resampling it would only
    change its pixel spacing.
    """
    pytest.importorskip("torch")
    emb = _FakeTileEmbedder()
    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        device="cpu",
        input_chw=np.ones((1, 5, 5), dtype=np.float32),
        # snap_frac=0.25 -> round(0.25*4)=1px threshold catches the 1px overhang
        # (the default 0.1 rounds to a 0px threshold at this toy tile_size=4).
        input_prep=InputPrepSpec.tile(tile_size=4, max_tiles=16, tile_snap_frac=0.25),
    )
    arr = np.asarray(out.data, dtype=np.float32)
    # One plain call with the original 5x5 input; no snap, no overlap tiles.
    assert arr.shape[-2:] == (5, 5)
    assert emb.single_calls == 1
    assert emb.batch_calls == 0
    assert out.meta["input_prep"]["resolved_mode"] == "resize"


class _ConfigRecordingTileEmbedder(_FakeTileEmbedder):
    """Records the model_config and input shape of every call; adapts its config for tiles."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def tiled_dispatch_model_config(self, model_config, *, tile_size):
        return {**(model_config or {}), "_tiled": int(tile_size)}

    def get_embedding(self, *, input_chw=None, model_config=None, **kwargs):
        self.calls.append((tuple(np.asarray(input_chw).shape), model_config))
        return super().get_embedding(input_chw=input_chw, **kwargs)

    def get_embeddings_batch_from_inputs(
        self, *, spatials, input_chws, model_config=None, **kwargs
    ):
        self.batch_calls += 1
        return [
            self.get_embedding(input_chw=x, model_config=model_config, spatial=sp, **kwargs)
            for sp, x in zip(spatials, input_chws, strict=True)
        ]


def test_sub_tile_input_is_dispatched_whole_with_plain_model_config():
    """An input that fits one tile is a plain call: no tile config, no padding."""
    emb = _ConfigRecordingTileEmbedder()
    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        device="cpu",
        input_chw=np.ones((1, 3, 3), dtype=np.float32),
        input_prep=InputPrepSpec.tile(tile_size=4),
        model_config={"k": 1},
    )

    # The tile config used to leak into this call (forcing e.g. THOR into a
    # fixed resize of the whole sub-tile ROI to the tile size).
    assert emb.calls == [((1, 3, 3), {"k": 1})]
    assert np.asarray(out.data).shape[-2:] == (3, 3)
    assert out.meta["input_prep"]["resolved_mode"] == "resize"


class _FlexibleRecordingTileEmbedder(_ConfigRecordingTileEmbedder):
    """Flexible-size fake: consumes any input natively, tiles at 4 otherwise."""

    def resolve_input_image_size(self, model_config, *, input_hw=None):
        return 4 if input_hw is None else max(input_hw)


def test_sub_tile_input_runs_natively_on_a_flexible_model():
    """Same rule as the user-data path: the native size is injected, not the tile size."""
    emb = _FlexibleRecordingTileEmbedder()
    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        device="cpu",
        input_chw=np.ones((1, 3, 3), dtype=np.float32),
        input_prep=InputPrepSpec.tile(tile_size=4),
        model_config={"k": 1},
    )

    assert emb.calls == [((1, 3, 3), {"k": 1, "_tiled": 3})]
    assert out.meta["input_prep"]["resolved_mode"] == "native"


def test_multi_tile_input_still_gets_tiled_model_config():
    emb = _ConfigRecordingTileEmbedder()
    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        device="cpu",
        input_chw=np.ones((1, 8, 8), dtype=np.float32),
        input_prep=InputPrepSpec.tile(tile_size=4),
        model_config={"k": 1},
    )

    assert emb.calls == [((1, 4, 4), {"k": 1, "_tiled": 4})] * 4
    assert out.meta["input_prep"]["resolved_mode"] == "tile"


def test_plan_tiling_skips_the_snap_resize_for_whole_inputs(monkeypatch):
    from rs_embed.tools import tiling

    def _no_resize(*args, **kwargs):
        raise AssertionError("snap resize should not run for a whole-input dispatch")

    monkeypatch.setattr(tiling, "_resize_spatial_hw", _no_resize)
    x = np.ones((1, 5, 5), dtype=np.float32)
    assert tiling._plan_tiling(x, tile_size=4, stride=4, snap_frac=0.25) is None


def test_auto_plain_fallback_skips_the_snap_resize(monkeypatch):
    """Auto falls back to a plain call on the original input, so nothing is resized."""
    from rs_embed.tools import tiling

    def _no_resize(*args, **kwargs):
        raise AssertionError("snap resize should not run before a plain fallback")

    monkeypatch.setattr(tiling, "_resize_spatial_hw", _no_resize)
    emb = _FakeTileEmbedder()
    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.pooled(),
        backend="gee",
        device="cpu",
        # 9 px snaps to 8 (two tiles per axis), but pooled output under auto
        # falls back to one plain call.
        input_chw=np.ones((1, 9, 9), dtype=np.float32),
        input_prep=InputPrepSpec.auto(tile_size=4, tile_snap_frac=0.25),
    )

    assert emb.single_calls == 1
    assert out.meta["input_prep"]["resolved_mode"] == "resize"


def test_snap_reduces_tiles_and_records_meta_on_multitile_path():
    """When snapping still leaves >1 tile, the stitch meta records the snap."""
    pytest.importorskip("torch")
    emb = _FakeTileEmbedder()
    # H=5 (overhang 1 -> snap to 4), W=9 (overhang 1 -> snap to 8 -> two x-tiles).
    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        device="cpu",
        input_chw=np.ones((1, 5, 9), dtype=np.float32),
        input_prep=InputPrepSpec.tile(tile_size=4, max_tiles=16, tile_snap_frac=0.25),
    )
    prep = out.meta["input_prep"]
    assert prep["resolved_mode"] == "tile"
    assert prep["tile_count"] == 2
    assert prep["snapped_from_hw"] == (5, 9)
    assert prep["snapped_to_hw"] == (4, 8)
    assert np.asarray(out.data).shape[-2:] == (4, 8)


def test_batch_tiled_path_matches_single_snap_and_meta():
    """Batch tiled dispatch snaps and stamps meta identically to the single path.

    Regression: ``InferenceEngine._run_batch_tiled`` used to re-implement tiling
    without snap-to-tile or the resize-aware pad policy, so the same ROI stitched
    differently (and with a thinner ``input_prep`` block) under ``export_batch``
    than under ``get_embedding``. Both now route through the shared tiling
    helpers, so their stitched meta must be byte-identical.
    """
    pytest.importorskip("torch")
    import threading

    from rs_embed.pipelines.inference import InferenceEngine
    from rs_embed.tools.serialization import jsonable

    # H=5 (overhang 1 -> snap to 4), W=9 (overhang 1 -> snap to 8 -> two x-tiles).
    x = np.ones((1, 5, 9), dtype=np.float32)
    prep_spec = InputPrepSpec.tile(tile_size=4, max_tiles=16, tile_snap_frac=0.25)

    # Single-point reference.
    single = _call_embedder_get_embedding_with_input_prep(
        embedder=_FakeTileEmbedder(),
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        device="cpu",
        input_chw=x,
        input_prep=prep_spec,
    )
    single_prep = single.meta["input_prep"]

    # Batch path through the engine.
    engine = InferenceEngine(
        device="cpu",
        output=OutputSpec.grid(),
        config=ExportConfig(input_prep=prep_spec, max_retries=0),
    )
    done: list[int] = []
    out, ok = engine._run_batch_tiled(
        idxs=[0],
        spatials=[_bbox()],
        temporal=None,
        sensor=None,
        embedder=_FakeTileEmbedder(),
        lock=threading.Lock(),
        backend="gee",
        get_input_fn=lambda _i: x,
        batch_size=16,
        continue_on_error=False,
        on_done=done.append,
        use_lock=False,
        model_name="fake_tile",
    )

    assert ok is True
    assert done == [0]
    batch_prep = out[0].meta["input_prep"]

    # The drift fix in action: batch now snaps (2 tiles, not the 6 an un-snapped
    # cover-shift over 5x9 would spawn) and carries the full reproducibility block.
    assert batch_prep["tile_count"] == 2
    assert batch_prep["pad_policy"] == "edge_replicate"
    assert batch_prep["tile_snap_frac"] == 0.25
    assert tuple(batch_prep["snapped_from_hw"]) == (5, 9)
    assert tuple(batch_prep["snapped_to_hw"]) == (4, 8)

    # Parity: the two paths stamp an identical input_prep block (jsonable() has
    # already turned the batch path's tuples into lists, so normalize both).
    assert jsonable(single_prep) == batch_prep


class _FakeMetaEmbedder:
    """Records the fetch_meta each get_embedding call receives."""

    model_name = "fake_meta"

    def __init__(self):
        self.seen_fetch_meta = []

    def describe(self):
        return {"defaults": {"image_size": 4}}

    def get_embedding(
        self,
        *,
        spatial,
        temporal=None,
        sensor=None,
        output=OutputSpec.pooled(),
        backend="gee",
        device="cpu",
        input_chw=None,
        fetch_meta=None,
    ):
        self.seen_fetch_meta.append(dict(fetch_meta) if fetch_meta else None)
        x = np.asarray(input_chw, dtype=np.float32)
        return Embedding(data=np.asarray([float(x.mean())], dtype=np.float32), meta={})


@pytest.mark.parametrize(
    "output,input_hw",
    [
        (OutputSpec.pooled(), (8, 8)),  # auto + pooled always falls back
        (OutputSpec.grid(), (4, 4)),  # auto + grid, single tile -> fallback
    ],
)
def test_auto_mode_fallback_forwards_fetch_meta(output, input_hw):
    """The auto-mode fallback must not drop the fetch-square crop window.

    Regression: the auto fallback branch called the embedder without
    fetch_meta, so a rectangular ROI prefetched as an enlarged square was
    never cropped back - the pooled embedding silently covered imagery
    outside the requested bbox.
    """
    emb = _FakeMetaEmbedder()
    h, w = input_hw
    x = np.zeros((1, h, w), dtype=np.float32)
    roi = {"roi_window_geo": (0.25, 0.75, 0.0, 1.0)}

    _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=output,
        backend="gee",
        device="cpu",
        input_chw=x,
        input_prep=InputPrepSpec.auto(tile_size=4),
        fetch_meta=dict(roi),
    )

    assert emb.seen_fetch_meta == [roi]


def test_tiling_never_hands_models_rectangular_tiles():
    """Contract: every tile delivered to an embedder is tile_size-square.

    Regression: with the old skip-padding path, fixed-size models received
    rectangular edge tiles and center-padded them internally
    (shape.prepare_square) - geometry the stitcher could not see, so pad
    cells were kept and the valid region misplaced in the stitched grid.
    """
    seen_shapes: list = []

    class _CenterPadEmbedder(_FakeTileEmbedder):
        """Behaves like a real square-input embedder: center-pads rectangles."""

        def get_embedding(self, *, input_chw=None, output=OutputSpec.pooled(), **kwargs):
            x = np.asarray(input_chw, dtype=np.float32)
            seen_shapes.append(x.shape)
            h, w = int(x.shape[-2]), int(x.shape[-1])
            if h != w:
                from rs_embed.tools.shape import center_pad_to_square

                x = center_pad_to_square(x, pad_mode="edge")
            return super().get_embedding(input_chw=x, output=output, **kwargs)

    emb = _CenterPadEmbedder()
    x = np.arange(18, dtype=np.float32).reshape(1, 3, 6)  # wide/flat, tile 4

    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        device="cpu",
        input_chw=x,
        input_prep=InputPrepSpec.tile(tile_size=4, max_tiles=9, pad_edges=True),
    )

    assert all(s[-2] == s[-1] == 4 for s in seen_shapes), (
        f"embedder received non-square tiles: {seen_shapes}"
    )
    arr = np.asarray(out.data, dtype=np.float32)
    assert arr.shape == (1, 3, 6)
    np.testing.assert_allclose(arr, x)


class _FakeBlockMeanEmbedder:
    """Fixed 16x16 token grid over a 256px tile: each cell = its block's mean."""

    model_name = "fake_blockmean"

    def describe(self):
        return {"defaults": {"image_size": 256}}

    def get_embedding(
        self,
        *,
        spatial,
        temporal=None,
        sensor=None,
        output=OutputSpec.pooled(),
        backend="gee",
        device="cpu",
        input_chw=None,
    ):
        x = np.asarray(input_chw, dtype=np.float32)
        assert x.shape[-2] == x.shape[-1] == 256
        g = x.reshape(x.shape[0], 16, 16, 16, 16).mean(axis=(2, 4))
        return Embedding(
            data=g[:1],
            meta={"y_axis_direction": "north_to_south", "grid_hw": (16, 16)},
        )


def test_stitched_grid_has_no_duplicate_seam_cells():
    """Midpoint cuts snap to shared cell edges: no duplicated seam rows/cols.

    Regression: floor/ceil rounding in each tile's own feature space made
    both neighbors keep the cell straddling an unaligned midpoint cut -
    h=256, w=400, tile 256, 16-cell grids produced a 26-column stitch for
    400 px (ideal 25) with two columns covering the same input.
    """
    emb = _FakeBlockMeanEmbedder()
    # Values increase along x only, so output columns must strictly increase.
    x = np.tile(np.arange(400, dtype=np.float32), (1, 256, 1))

    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        device="cpu",
        input_chw=x,
        input_prep=InputPrepSpec.tile(tile_size=256, max_tiles=9, tile_snap_frac=0.0),
    )

    arr = np.asarray(out.data, dtype=np.float32)
    # 400 px at 16 px per cell -> exactly 25 columns (was 26 with a duplicate).
    assert arr.shape == (1, 16, 25)
    cols = arr[0, 0, :]
    assert np.all(np.diff(cols) > 0), f"duplicate/non-monotone seam columns: {cols}"


def test_tiled_pooled_mean_weights_by_owned_area_not_valid_area():
    """Overlap regions must not be double-counted in the pooled mean.

    Regression: weights were valid_h*valid_w per tile, so cover-shift edge
    tiles counted their overlap with the previous tile twice, biasing the
    pooled vector toward seam regions.
    """
    emb = _FakeTileEmbedder()  # pooled: returns mean of its input tile
    # w=7, tile 4 -> tiles [0,4) and [3,7), both full 4x4 (no padding),
    # midpoint cut at 3 -> owned widths 3 and 4.
    x = np.arange(28, dtype=np.float32).reshape(1, 4, 7)

    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.pooled(),
        backend="gee",
        device="cpu",
        input_chw=x,
        input_prep=InputPrepSpec.tile(tile_size=4, max_tiles=9, tile_snap_frac=0.0),
    )

    m0 = float(x[..., 0:4].mean())
    m1 = float(x[..., 3:7].mean())
    expected = (12.0 * m0 + 16.0 * m1) / 28.0  # owned areas 3*4 and 4*4
    got = float(np.asarray(out.data, dtype=np.float32).reshape(-1)[0])
    assert got == pytest.approx(expected, rel=1e-6)
    # And it differs from the old equal (valid-area) weighting.
    assert got != pytest.approx((m0 + m1) / 2.0, rel=1e-9)


def test_stitched_meta_drops_per_tile_diagnostics_and_updates_grid_keys():
    """Stitched meta must describe the stitched output, not tile 0."""

    class _MetaModel(_FakeTileEmbedder):
        def get_embedding(self, *, input_chw=None, output=OutputSpec.pooled(), **kwargs):
            emb = super().get_embedding(input_chw=input_chw, output=output, **kwargs)
            x = np.asarray(input_chw, dtype=np.float32)
            emb.meta.update(
                {
                    "grid_shape": (int(x.shape[-2]), int(x.shape[-1])),
                    "shape_prep": {"applied": "none", "orig_hw": tuple(x.shape[-2:])},
                }
            )
            return emb

    emb = _MetaModel()
    x = np.arange(36, dtype=np.float32).reshape(1, 6, 6)
    out = _call_embedder_get_embedding_with_input_prep(
        embedder=emb,
        spatial=_bbox(),
        temporal=None,
        sensor=None,
        output=OutputSpec.grid(),
        backend="gee",
        device="cpu",
        input_chw=x,
        input_prep=InputPrepSpec.tile(tile_size=4, max_tiles=9),
    )
    assert out.meta["grid_shape"] == (6, 6)  # stitched, not tile 0's (4, 4)
    assert "shape_prep" not in out.meta  # per-tile diagnostic dropped


def test_env_tile_snap_frac_rejects_out_of_range(monkeypatch):
    """The env override's error message promises [0, 0.5]; enforce it."""
    from rs_embed.tools.tiling import _resolve_input_prep_spec

    monkeypatch.setenv("RS_EMBED_TILE_SNAP_FRAC", "0.9")
    with pytest.raises(Exception, match=r"\[0, 0.5\]"):
        _resolve_input_prep_spec(None)


# ── fetch meta reaches every tile ───────────────────────────────────


class _SerialMetaEmbedder:
    """Single-call only: tiles go through get_embedding one by one."""

    model_name = "fake_meta_serial"

    def __init__(self):
        self.tile_metas = []

    def describe(self):
        return {"defaults": {"image_size": 4}}

    def get_embedding(
        self,
        *,
        spatial,
        temporal=None,
        sensor=None,
        output=OutputSpec.pooled(),
        backend="gee",
        device="cpu",
        input_chw=None,
        fetch_meta=None,
    ):
        self.tile_metas.append(fetch_meta)
        x = np.asarray(input_chw, dtype=np.float32)
        return Embedding(data=x[0, :1].copy(), meta={"grid_hw": tuple(x.shape[-2:])})


class _BatchMetaEmbedder(_SerialMetaEmbedder):
    """Batch-capable; ``fail_batch`` exercises the serial retry after a batch error."""

    def __init__(self, fail_batch=False):
        super().__init__()
        self.fail_batch = fail_batch
        self.batch_metas = None

    def get_embeddings_batch_from_inputs(
        self,
        *,
        spatials,
        input_chws,
        temporal=None,
        sensor=None,
        output=OutputSpec.pooled(),
        backend="gee",
        device="cpu",
        fetch_metas=None,
    ):
        if self.fail_batch:
            raise RuntimeError("batch failed")
        self.batch_metas = fetch_metas
        return [
            self.get_embedding(spatial=sp, output=output, input_chw=x, fetch_meta=m)
            for sp, x, m in zip(spatials, input_chws, fetch_metas, strict=True)
        ]


@pytest.mark.parametrize(
    "embedder",
    [_SerialMetaEmbedder(), _BatchMetaEmbedder(), _BatchMetaEmbedder(fail_batch=True)],
    ids=["serial", "batch", "batch-retry"],
)
def test_every_tile_gets_the_inputs_fetch_meta_without_the_roi_window(embedder):
    """Tiles keep all frames, so e.g. fetched frame dates hold for each tile; the ROI
    window is relative to the whole input and is cropped once on the stitched grid."""
    x = np.arange(2 * 8 * 8, dtype=np.float32).reshape(2, 8, 8)  # [T=2, H, W] single band
    fetch_meta = {
        "roi_window_geo": (0.0, 0.0, 1.0, 1.0),
        "frame_dates": ["2022-06-04", "2022-06-19"],
    }
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the batch-retry warning
        _call_embedder_get_embedding_with_input_prep(
            embedder=embedder,
            spatial=_bbox(),
            temporal=None,
            sensor=None,
            output=OutputSpec.grid(),
            backend="gee",
            device="cpu",
            input_chw=x,
            input_prep=InputPrepSpec.tile(tile_size=4, max_tiles=16),
            fetch_meta=fetch_meta,
        )
    assert len(embedder.tile_metas) == 4
    assert all(m == {"frame_dates": ["2022-06-04", "2022-06-19"]} for m in embedder.tile_metas)
    assert "roi_window_geo" in fetch_meta  # the caller's dict is not mutated
