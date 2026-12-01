"""Shared per-frame dating of time-encoding models (``tools/temporal.py``)."""

import json
import warnings

import pytest

from rs_embed.core.errors import ModelError
from rs_embed.core.registry import get_embedder_cls
from rs_embed.core.specs import TemporalSpec
from rs_embed.embedders.base import EmbedderBase
from rs_embed.tools.temporal import (
    FrameTimeline,
    TemporalRegime,
    check_frame_timeline,
    declared_frame_plan,
    equal_frame_plan,
    max_frame_gap_days,
    resolve_frame_timeline,
    split_date_range,
    temporal_frame_midpoints,
)

MID = TemporalRegime(anchor="mid")
START = TemporalRegime(anchor="start")
WINDOW = TemporalSpec.range("2022-04-01", "2022-10-01")


# ── resolve_frame_timeline ─────────────────────────────────────────


def test_declared_dates_are_the_frame_dates():
    t = TemporalSpec.at("2022-04-03", "2022-04-13", "2022-07-22")
    tl = resolve_frame_timeline(t, n_frames=3, regime=START, bins=[("x", "y")] * 3)
    assert tl == FrameTimeline(("2022-04-03", "2022-04-13", "2022-07-22"), "acquisition")


def test_declared_dates_must_match_the_frame_count():
    t = TemporalSpec.at("2022-04-03", "2022-04-13")
    with pytest.raises(ModelError, match="2 acquisition date"):
        resolve_frame_timeline(t, n_frames=3, regime=MID)


@pytest.mark.parametrize("regime", [MID, START])
def test_single_frame_is_dated_at_the_window_midpoint(regime):
    tl = resolve_frame_timeline(WINDOW, n_frames=1, regime=regime)
    assert tl == FrameTimeline(("2022-07-01",), "window")


def test_year_mode_is_resolved_to_its_window():
    tl = resolve_frame_timeline(TemporalSpec.year(2022), n_frames=1, regime=MID)
    assert tl.dates == ("2022-07-02",)


def test_matching_bins_are_dated_by_the_anchor():
    bins = [("2022-04-01", "2022-05-01"), ("2022-05-01", "2022-05-31")]
    assert resolve_frame_timeline(WINDOW, n_frames=2, regime=START, bins=bins).dates == (
        "2022-04-01",
        "2022-05-01",
    )
    assert resolve_frame_timeline(WINDOW, n_frames=2, regime=MID, bins=bins).dates == (
        "2022-04-16",
        "2022-05-16",
    )


@pytest.mark.parametrize("regime, expected", [(START, "2022-06-20"), (MID, "2022-07-02")])
def test_a_single_matching_bin_is_dated_by_the_anchor(regime, expected):
    t = TemporalSpec.range("2022-06-20", "2022-07-15")
    tl = resolve_frame_timeline(t, n_frames=1, regime=regime, bins=[("2022-06-20", "2022-07-15")])
    assert tl == FrameTimeline((expected,), "window")


def test_bins_of_another_count_fall_back_to_equal_split():
    bins = [("2022-04-01", "2022-05-01")] * 7
    tl = resolve_frame_timeline(WINDOW, n_frames=2, regime=START, bins=bins)
    assert tl == FrameTimeline(("2022-04-01", "2022-07-01"), "window")


@pytest.mark.parametrize(
    "window, n",
    [
        (("2022-04-01", "2022-10-01"), 4),
        (("2022-01-01", "2023-01-01"), 7),
        (("2020-06-01", "2020-06-09"), 4),
        (("2022-06-01", "2022-06-03"), 5),  # shorter than the frame count
    ],
)
def test_equal_split_keeps_the_previous_midpoint_dates(window, n):
    """Window-derived dates of galileo/anysat/prithvi must not change."""
    t = TemporalSpec.range(*window)
    old = temporal_frame_midpoints(t, n)
    padded = tuple(old) + (old[-1],) * (n - len(old))
    assert resolve_frame_timeline(t, n_frames=n, regime=MID).dates == padded


def test_frame_count_must_be_positive():
    with pytest.raises(ModelError, match=">= 1"):
        resolve_frame_timeline(WINDOW, n_frames=0, regime=MID)


# ── FrameTimeline ──────────────────────────────────────────────────


def test_take_keeps_dates_aligned_with_frames():
    tl = FrameTimeline(("2022-01-01", "2022-02-01", "2022-03-01"), "acquisition")
    assert tl.take([0, 2]) == FrameTimeline(("2022-01-01", "2022-03-01"), "acquisition")


def test_meta_is_json_friendly():
    meta = FrameTimeline(("2022-01-01", "2022-02-01"), "acquisition").meta()
    assert json.loads(json.dumps(meta)) == {
        "frame_dates": ["2022-01-01", "2022-02-01"],
        "frame_dates_source": "acquisition",
    }


# ── check_frame_timeline ───────────────────────────────────────────


def test_gap_beyond_the_regime_warns_and_flags():
    regime = TemporalRegime(max_gap_days=100)
    tl = FrameTimeline(("2022-01-01", "2022-02-01", "2022-08-01"), "acquisition")
    with pytest.warns(UserWarning, match="181d exceeds the ~100d"):
        meta = check_frame_timeline(tl, regime, model="m")
    assert meta == {"max_frame_gap_days": 181, "temporal_spacing_out_of_range": True}


def test_gap_within_the_regime_is_reported_silently():
    regime = TemporalRegime(max_gap_days=100)
    tl = FrameTimeline(("2022-01-01", "2022-02-01"), "window")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_frame_timeline(tl, regime, model="m") == {"max_frame_gap_days": 31}


def test_frame_count_is_checked_for_declared_dates_only():
    regime = TemporalRegime(max_frames=2)
    dates = ("2022-01-01", "2022-02-01", "2022-03-01")
    with pytest.warns(UserWarning, match="3 acquisition dates but saw at most 2"):
        meta = check_frame_timeline(FrameTimeline(dates, "acquisition"), regime, model="m")
    assert meta == {"frame_count_out_of_range": True}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_frame_timeline(FrameTimeline(dates, "window"), regime, model="m") == {}


def test_max_frame_gap_days():
    assert max_frame_gap_days(["2022-01-01"]) == 0
    assert max_frame_gap_days(["2022-01-01", "2022-01-11", "2022-01-12"]) == 10


# ── frame plans (which frames a model fetches) ─────────────────────


def test_declared_frame_plan_fetches_each_declared_day():
    plan = declared_frame_plan(TemporalSpec.at("2022-04-03", "2022-12-31"))
    assert plan.bins == (("2022-04-03", "2022-04-04"), ("2022-12-31", "2023-01-01"))
    assert plan.meta == {"temporal_mode": "multi", "temporal_sampling": "acquisition"}
    assert declared_frame_plan(TemporalSpec.at("2022-04-03")).meta["temporal_mode"] == "single"


def test_equal_frame_plan_is_the_providers_equal_split():
    t = TemporalSpec.range("2022-06-01", "2022-09-01")
    assert equal_frame_plan(t, 4).bins == split_date_range("2022-06-01", "2022-09-01", 4)


def test_declared_dates_replace_every_models_own_sampling(monkeypatch):
    monkeypatch.setenv("RS_EMBED_ANYSAT_MAX_FRAMES", "3")
    t = TemporalSpec.at("2022-04-03", "2022-07-22")
    expected = (("2022-04-03", "2022-04-04"), ("2022-07-22", "2022-07-23"))
    for model, cfg in [("anysat", None), ("galileo", {"n_frames": 5}), ("prithvi", None)]:
        assert get_embedder_cls(model)().plan_frames(t, cfg).bins == expected
    # without declared dates the model's own sampling applies
    window = TemporalSpec.range("2022-04-03", "2022-07-23")
    assert get_embedder_cls("anysat")().plan_frames(window).n_frames == 3


def test_window_sampling_options_do_not_apply_to_declared_dates(monkeypatch):
    """Declared dates are the frames; temporal_mode and frame counts only sample windows."""
    t = TemporalSpec.at("2022-04-03", "2022-07-22")
    galileo = get_embedder_cls("galileo")()
    for cfg in ({"temporal_mode": "single"}, {"temporal_mode": "SINGLE"}, {"n_frames": 9}):
        assert galileo.plan_frames(t, cfg).n_frames == 2
    monkeypatch.setenv("RS_EMBED_GALILEO_TEMPORAL_MODE", "single")
    assert galileo.plan_frames(t).n_frames == 2


def test_window_sampling_options_are_still_validated_with_declared_dates():
    t = TemporalSpec.at("2022-04-03", "2022-07-22")
    for model, cfg in [("galileo", {"temporal_mode": "bogus"}), ("prithvi", {"max_frames": 0})]:
        with pytest.raises(ModelError):
            get_embedder_cls(model)().plan_frames(t, cfg)


def test_default_sampling_fetches_the_whole_window_once():
    plan = EmbedderBase().plan_frames(WINDOW)
    assert plan.bins == (("2022-04-01", "2022-10-01"),)


# ── dates of scenes a fetch picked ─────────────────────────────────


def test_fetched_scene_dates_are_the_frame_dates():
    tl = resolve_frame_timeline(
        WINDOW, n_frames=2, regime=MID, bins=[("x", "y")] * 2, dates=["2022-04-03", "2022-06-09"]
    )
    assert tl == FrameTimeline(("2022-04-03", "2022-06-09"), "selected")
    with pytest.raises(ModelError, match="picked 2 scene date"):
        resolve_frame_timeline(WINDOW, n_frames=3, regime=MID, dates=["2022-04-03", "2022-06-09"])
    # declared dates still come first
    declared = TemporalSpec.at("2022-04-05", "2022-06-01")
    assert (
        resolve_frame_timeline(
            declared, n_frames=2, regime=MID, dates=["2022-04-03", "2022-06-09"]
        ).source
        == "acquisition"
    )
