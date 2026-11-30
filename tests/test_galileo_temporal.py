"""Window-adaptive temporal sampling for Galileo (mirrors OlmoEarth).

Galileo encodes month-of-year (0–11) and pretrains on ~monthly composites,
capped at 12 frames. These tests pin the frame-count policy: sub-month windows
collapse to a single frame, multi-month windows use ~30-day frames (≤12), and
windows beyond the 12-month capacity are equal-divided with a warning.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from rs_embed.core.embedding import Embedding
from rs_embed.core.errors import ModelError
from rs_embed.core.specs import OutputSpec, PointBuffer, TemporalSpec
from rs_embed.embedders import onthefly_galileo as gal
from rs_embed.tools.temporal import split_date_range


def _plan(start: str, end: str, cfg=None):
    plan = gal.GalileoEmbedder().plan_frames(TemporalSpec.range(start, end), cfg)
    return plan.n_frames, plan.meta


# ---------------------------------------------------------------------------
# Frame-count policy
# ---------------------------------------------------------------------------


def test_auto_short_window_collapses_to_single_frame():
    n, meta = _plan("2022-06-01", "2022-06-15")  # 14 days
    assert n == 1
    assert meta["temporal_mode"] == "single"
    assert meta["temporal_spacing_stretched"] is False


def test_auto_multi_month_window_uses_monthly_frames():
    n, meta = _plan("2022-06-01", "2022-09-01")  # ~3 months
    assert 3 <= n <= 4  # one frame per 30-day bin (the last may be a partial sliver)
    assert meta["temporal_mode"] == "multi"
    assert meta["temporal_sampling"] == "equal_divided"
    assert meta["temporal_spacing_stretched"] is False


def test_frames_are_an_equal_division_labelled_with_their_real_spacing():
    """The frame count follows 30-day bins; the frames themselves split the window equally."""
    plan = gal.GalileoEmbedder().plan_frames(TemporalSpec.range("2022-06-01", "2022-09-01"))
    assert plan.bins == split_date_range("2022-06-01", "2022-09-01", 4)  # 4 × 23 days
    assert plan.meta["effective_stride_days"] == 23


def test_one_year_window_stays_fixed_monthly_twelve_frames():
    n, meta = _plan("2022-01-01", "2023-01-01")  # 365d, drops only 5d (<30)
    assert n == 12
    assert meta["temporal_sampling"] == "equal_divided"
    assert meta["temporal_spacing_stretched"] is False
    assert meta["effective_stride_days"] == 30


def test_long_window_equal_divides_to_twelve_and_flags_stretched():
    n, meta = _plan("2022-01-01", "2025-01-01")  # 3 years
    assert n == 12
    assert meta["temporal_sampling"] == "equal_divided"
    assert meta["temporal_spacing_stretched"] is True
    assert meta["effective_stride_days"] > gal._FRAME_STRIDE_DAYS


# ---------------------------------------------------------------------------
# Mode resolution / overrides
# ---------------------------------------------------------------------------


def test_expand_auto_mode_picks_by_window():
    assert gal._expand_auto_mode("auto", TemporalSpec.range("2022-06-01", "2022-06-15")) == "single"
    assert gal._expand_auto_mode("auto", TemporalSpec.range("2022-06-01", "2022-09-01")) == "multi"
    # explicit modes pass through unchanged
    assert (
        gal._expand_auto_mode("single", TemporalSpec.range("2022-06-01", "2022-09-01")) == "single"
    )
    assert gal._expand_auto_mode("multi", TemporalSpec.range("2022-06-01", "2022-06-15")) == "multi"


def test_explicit_single_forces_one_frame_even_for_long_window():
    n, meta = _plan("2022-01-01", "2025-01-01", {"temporal_mode": "single"})
    assert n == 1
    assert meta["temporal_mode"] == "single"


def test_explicit_n_frames_override_bypasses_adaptive_policy():
    # model_config override
    n, meta = _plan("2022-01-01", "2025-01-01", {"n_frames": 5})
    assert n == 5
    assert meta["temporal_sampling"] == "manual"
    assert meta["temporal_spacing_stretched"] is False


def test_env_frames_override_is_honored(monkeypatch):
    monkeypatch.setenv("RS_EMBED_GALILEO_FRAMES", "7")
    n, meta = _plan("2022-01-01", "2023-06-01")
    assert n == 7
    assert meta["temporal_sampling"] == "manual"


def test_env_temporal_mode_single(monkeypatch):
    monkeypatch.setenv("RS_EMBED_GALILEO_TEMPORAL_MODE", "single")
    n, meta = _plan("2022-01-01", "2023-01-01")
    assert n == 1
    assert meta["temporal_mode"] == "single"


def test_normalize_temporal_mode_rejects_garbage():
    with pytest.raises(ModelError):
        gal._normalize_temporal_mode("sometimes")


# ---------------------------------------------------------------------------
# Warning behavior
# ---------------------------------------------------------------------------


def test_warn_fires_only_when_stretched():
    _n, stretched_meta = _plan("2022-01-01", "2025-01-01")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        gal._warn_stretched_sampling(stretched_meta)
    assert len(w) == 1
    assert issubclass(w[0].category, UserWarning)
    assert "Galileo" in str(w[0].message)

    _n2, fixed_meta = _plan("2022-01-01", "2023-01-01")
    with warnings.catch_warnings(record=True) as w2:
        warnings.simplefilter("always")
        gal._warn_stretched_sampling(fixed_meta)
    assert len(w2) == 0


# ---------------------------------------------------------------------------
# fetch_input override uses the adaptive frame count (prefetch/export path)
# ---------------------------------------------------------------------------


def test_fetch_input_override_uses_adaptive_frame_count(monkeypatch):
    emb = gal.GalileoEmbedder()
    seen = {}

    def _fake_fetch(provider, spatial, temporal, *, bins, **kw):
        seen["n_frames"] = len(bins)
        return np.full((len(bins), 10, 8, 8), 1000.0, dtype=np.float32)

    monkeypatch.setattr(gal, "_fetch_s2_10_raw_tchw", _fake_fetch)

    fr = emb.fetch_input(
        provider=object(),
        spatial=PointBuffer(lon=0.0, lat=0.0, buffer_m=256),
        temporal=TemporalSpec.range("2022-01-01", "2023-01-01"),
        sensor=emb._default_sensor(),
    )
    assert seen["n_frames"] == 12
    assert fr is not None
    assert fr.data.shape[0] == 12
    assert fr.meta["temporal_sampling"] == "equal_divided"


def test_fetch_input_override_single_for_short_window(monkeypatch):
    emb = gal.GalileoEmbedder()
    seen = {}

    def _fake_fetch(provider, spatial, temporal, *, bins, **kw):
        seen["n_frames"] = len(bins)
        return np.full((len(bins), 10, 8, 8), 1000.0, dtype=np.float32)

    monkeypatch.setattr(gal, "_fetch_s2_10_raw_tchw", _fake_fetch)
    emb.fetch_input(
        provider=object(),
        spatial=PointBuffer(lon=0.0, lat=0.0, buffer_m=256),
        temporal=TemporalSpec.range("2022-06-01", "2022-06-20"),
        sensor=emb._default_sensor(),
    )
    assert seen["n_frames"] == 1


# ---------------------------------------------------------------------------
# Batch path: adaptive frame count + model_config threading
# ---------------------------------------------------------------------------


def test_batch_uses_adaptive_frame_count_and_threads_model_config(monkeypatch):
    emb = gal.GalileoEmbedder()
    monkeypatch.setenv("RS_EMBED_GALILEO_FETCH_WORKERS", "1")
    monkeypatch.setattr(emb, "_get_provider", lambda _backend: object())

    fetched = {}

    def _fake_fetch(provider, spatial, temporal, *, bins, **kw):
        fetched["n_frames"] = len(bins)
        return np.full((len(bins), 10, 8, 8), 2222.0, dtype=np.float32)

    monkeypatch.setattr(gal, "_fetch_s2_10_raw_tchw", _fake_fetch)

    seen_cfg = []

    def _fake_get_embedding(**kw):
        seen_cfg.append(kw.get("model_config"))
        arr = kw["input_chw"]
        return Embedding(data=np.array([arr.shape[0]], dtype=np.float32), meta={})

    monkeypatch.setattr(emb, "get_embedding", _fake_get_embedding)

    out = emb.get_embeddings_batch(
        spatials=[PointBuffer(lon=1.0, lat=2.0, buffer_m=256)],
        temporal=TemporalSpec.range("2022-01-01", "2023-01-01"),
        model_config={"variant": "nano"},
        output=OutputSpec.pooled(),
        backend="gee",
    )

    assert len(out) == 1
    assert fetched["n_frames"] == 12  # adaptive, not the old fixed 8
    assert seen_cfg == [{"variant": "nano"}]  # model_config threaded to get_embedding


def test_batch_explicit_n_frames_override(monkeypatch):
    emb = gal.GalileoEmbedder()
    monkeypatch.setenv("RS_EMBED_GALILEO_FETCH_WORKERS", "1")
    monkeypatch.setattr(emb, "_get_provider", lambda _backend: object())

    fetched = {}

    def _fake_fetch(provider, spatial, temporal, *, bins, **kw):
        fetched["n_frames"] = len(bins)
        return np.full((len(bins), 10, 8, 8), 1.0, dtype=np.float32)

    monkeypatch.setattr(gal, "_fetch_s2_10_raw_tchw", _fake_fetch)
    monkeypatch.setattr(
        emb,
        "get_embedding",
        lambda **kw: Embedding(data=np.array([0.0], dtype=np.float32), meta={}),
    )

    emb.get_embeddings_batch(
        spatials=[PointBuffer(lon=1.0, lat=2.0, buffer_m=256)],
        temporal=TemporalSpec.range("2022-01-01", "2025-01-01"),
        model_config={"n_frames": 3},
        output=OutputSpec.pooled(),
        backend="gee",
    )
    assert fetched["n_frames"] == 3


# ---------------------------------------------------------------------------
# Meta for declared acquisition dates (TemporalSpec.at)
# ---------------------------------------------------------------------------

_POINT = PointBuffer(lon=-88.2, lat=40.1, buffer_m=320)


def _embed(monkeypatch, data, temporal, *, model_config=None):
    """Run get_embedding on *data* with the model stubbed; return (meta, months fed)."""
    seen: dict = {}

    def _prep(raw_tchw, *, months_seq, **_kw):
        seen["months"] = [int(m) for m in months_seq]
        return {}, {}

    monkeypatch.setattr(gal, "_load_galileo", lambda **_kw: (None, {}, None, "cpu"))
    monkeypatch.setattr(gal, "_prepare_galileo_encoder_inputs", _prep)
    monkeypatch.setattr(
        gal,
        "_galileo_forward",
        lambda *_a, **_kw: (np.zeros(4, np.float32), np.zeros((4, 2, 2), np.float32), {}),
    )
    emb = gal.GalileoEmbedder().get_embedding(
        spatial=_POINT,
        temporal=temporal,
        sensor=None,
        output=OutputSpec.pooled(),
        backend="auto",
        input_chw=data,
        model_config=model_config,
    )
    return emb.meta, seen["months"]


def _series(n: int) -> np.ndarray:
    return np.random.default_rng(0).uniform(500, 3000, (n, 10, 8, 8)).astype(np.float32)


def test_declared_dates_replace_the_window_sampling_plan_in_meta(monkeypatch):
    # three scenes within 17 days: the window plan alone would say "single"
    t = TemporalSpec.at("2022-04-03", "2022-04-13", "2022-04-20")
    meta, months = _embed(monkeypatch, _series(3), t)
    assert months == [3, 3, 3]
    assert meta["n_frames"] == 3
    assert (meta["temporal_mode"], meta["temporal_sampling"]) == ("multi", "acquisition")
    assert "temporal_spacing_stretched" not in meta
    assert meta["frame_dates_source"] == "acquisition"


def test_a_series_of_the_plans_frames_keeps_the_sampling_plan_in_meta(monkeypatch):
    window = TemporalSpec.range("2022-06-01", "2022-09-01")  # planned as 4 frames, 23 days apart
    meta, _ = _embed(monkeypatch, _series(4), window)
    assert (meta["temporal_mode"], meta["temporal_sampling"]) == ("multi", "equal_divided")
    assert meta["effective_stride_days"] == 23


@pytest.mark.parametrize("data", [_series(1)[0], _series(6)], ids=["image", "6-frame series"])
def test_provided_frames_of_another_count_do_not_report_the_window_plan(monkeypatch, data):
    meta, _ = _embed(monkeypatch, data, TemporalSpec.range("2022-06-01", "2022-09-01"))
    assert meta["temporal_mode"] == ("single" if data.ndim == 3 else "multi")
    assert "temporal_sampling" not in meta and "effective_stride_days" not in meta


def test_declared_dates_of_user_data_ignore_temporal_mode(monkeypatch):
    """temporal_mode only samples a window; it refused a declared series before."""
    t = TemporalSpec.at("2022-04-03", "2022-04-13", "2022-04-20")
    meta, months = _embed(monkeypatch, _series(3), t, model_config={"temporal_mode": "single"})
    assert months == [3, 3, 3]
    assert meta["temporal_sampling"] == "acquisition"


def test_month_override_is_recorded_next_to_the_declared_dates(monkeypatch):
    monkeypatch.setenv("RS_EMBED_GALILEO_MONTH", "7")
    meta, months = _embed(monkeypatch, _series(2), TemporalSpec.at("2022-01-05", "2022-03-10"))
    assert months == [6, 6]
    assert meta["month_override"] == 7
    assert meta["frame_dates"] == ["2022-01-05", "2022-03-10"]


def test_a_single_image_is_one_frame(monkeypatch):
    """Upstream Galileo feeds a single image as T=1; it is not repeated to a series."""
    image = _series(1)[0]  # CHW
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        meta, months = _embed(
            monkeypatch,
            image,
            TemporalSpec.at("2022-04-03"),
            model_config={"temporal_mode": "multi", "n_frames": 16},
        )
    assert meta["n_frames"] == 1 and months == [3]
    assert meta["temporal_mode"] == "single"
    # with only a window the image is still one frame, dated at the window midpoint
    meta, months = _embed(monkeypatch, image, TemporalSpec.range("2022-06-01", "2022-09-01"))
    assert meta["n_frames"] == 1 and meta["frame_dates"] == ["2022-07-17"]
