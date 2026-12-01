import numpy as np
import pytest

import rs_embed.providers.fetch as ru
from rs_embed.core.errors import ModelError, ProviderError
from rs_embed.core.specs import BBox, SensorSpec, TemporalSpec


def test_runtime_utils_fetch_sensor_patch_uses_shared_helper(monkeypatch):
    """runtime_utils.fetch_sensor_patch_chw delegates to provider.fetch_sensor_patch_chw."""
    calls = {"provider": 0}

    class _FakeProvider:
        def fetch_sensor_patch_chw(self, *, spatial, temporal, sensor, to_float_image=False):
            calls["provider"] += 1
            assert isinstance(spatial, BBox)
            assert sensor.collection == "FAKE/COLL"
            assert bool(to_float_image) is False
            return np.ones((1, 2, 2), dtype=np.float32)

    out = ru.fetch_sensor_patch_chw(
        _FakeProvider(),
        spatial=BBox(minlon=0.0, minlat=0.0, maxlon=1.0, maxlat=1.0),
        temporal=None,
        sensor=SensorSpec(collection="FAKE/COLL", bands=("B1",)),
        to_float_image=False,
    )

    assert out.shape == (1, 2, 2)
    assert calls["provider"] == 1


def test_runtime_utils_fetch_sensor_patch_to_float_uses_shared_helper(monkeypatch):
    """runtime_utils.fetch_sensor_patch_chw passes to_float_image through to provider."""
    calls = {"provider": 0}

    class _FakeProvider:
        def fetch_sensor_patch_chw(self, *, spatial, temporal, sensor, to_float_image=False):
            calls["provider"] += 1
            assert isinstance(spatial, BBox)
            assert bool(to_float_image) is True
            return np.ones((1, 2, 2), dtype=np.float32)

    out = ru.fetch_sensor_patch_chw(
        _FakeProvider(),
        spatial=BBox(minlon=0.0, minlat=0.0, maxlon=1.0, maxlat=1.0),
        temporal=None,
        sensor=SensorSpec(collection="FAKE/COLL", bands=("B1",)),
        to_float_image=True,
    )
    assert out.shape == (1, 2, 2)
    assert calls["provider"] == 1


def test_runtime_utils_fetch_s1_delegates_to_provider():
    calls = {"provider": 0}

    class _FakeProvider:
        def fetch_s1_vvvh_raw_chw(self, *, spatial, **kwargs):
            calls["provider"] += 1
            assert isinstance(spatial, BBox)
            return np.ones((2, 3, 4), dtype=np.float32)

    out = ru.fetch_s1_vvvh_raw_chw(
        _FakeProvider(),
        spatial=BBox(minlon=0.0, minlat=0.0, maxlon=1.0, maxlat=1.0),
        temporal=TemporalSpec.range("2024-01-01", "2024-02-01"),
    )
    assert out.shape == (2, 3, 4)
    assert calls["provider"] == 1


def test_runtime_utils_fetch_multiframe_delegates_to_provider():
    calls = {"provider": 0}

    class _FakeProvider:
        def fetch_multiframe_collection_raw_tchw(self, *, spatial, **kwargs):
            calls["provider"] += 1
            assert isinstance(spatial, BBox)
            return np.ones((4, 3, 2, 5), dtype=np.float32)

    out = ru.fetch_multiframe_patch_raw_tchw(
        _FakeProvider(),
        spatial=BBox(minlon=0.0, minlat=0.0, maxlon=1.0, maxlat=1.0),
        temporal=TemporalSpec.range("2024-01-01", "2024-02-01"),
        bands=("B4", "B3", "B2"),
        collection="COPERNICUS/S2_SR_HARMONIZED",
        n_frames=4,
    )
    assert out.shape == (4, 3, 2, 5)
    assert calls["provider"] == 1


def test_runtime_utils_fetch_all_bands_uses_provider_and_returns_names():
    class _FakeProvider:
        def fetch_collection_patch_all_bands_chw(self, **kwargs):
            return np.ones((3, 2, 2), dtype=np.float32), ("E1", "E2", "E3")

    arr, names = ru.fetch_collection_patch_all_bands_chw(
        _FakeProvider(),
        spatial=BBox(minlon=0.0, minlat=0.0, maxlon=1.0, maxlat=1.0),
        temporal=TemporalSpec.year(2024),
        collection="FAKE/COLL",
        scale_m=10,
        fill_value=0.0,
        composite="mosaic",
    )
    assert arr.shape == (3, 2, 2)
    assert names == ("E1", "E2", "E3")


def test_fetch_collection_binned_raw_tchw_stacks_and_flags_empty_bins():
    bins = [
        ("2022-01-01", "2022-01-31"),
        ("2022-01-31", "2022-03-02"),
        ("2022-03-02", "2022-04-01"),
    ]
    calls = {"n": 0}

    class _FakeProvider:
        def fetch_sensor_patch_chw(self, *, spatial, temporal, sensor, to_float_image=False):
            calls["n"] += 1
            if str(temporal.start) == "2022-01-31":  # second bin has no imagery
                from rs_embed.core.errors import ProviderError

                raise ProviderError("no images found")
            return np.full((3, 4, 4), float(calls["n"]), dtype=np.float32)

    arr, meta = ru.fetch_collection_binned_raw_tchw(
        _FakeProvider(),
        spatial=BBox(minlon=0.0, minlat=0.0, maxlon=1.0, maxlat=1.0),
        bins=bins,
        collection="FAKE/COLL",
        bands=("B1", "B2", "B3"),
    )
    assert arr.shape == (3, 3, 4, 4)
    assert not np.isnan(arr[0]).any()
    assert np.isnan(arr[1]).all()  # NaN sentinel for empty bin
    assert not np.isnan(arr[2]).any()
    assert [m["empty"] for m in meta["frames"]] == [False, True, False]
    assert meta["n_empty"] == 1
    assert meta["frames"][1]["start"] == "2022-01-31"


def test_fetch_collection_binned_raw_tchw_raises_when_all_bins_empty():
    import pytest

    from rs_embed.core.errors import ModelError, ProviderError

    class _FakeProvider:
        def fetch_sensor_patch_chw(self, **kwargs):
            raise ProviderError("no images found")

    with pytest.raises(ModelError, match="no imagery found in any"):
        ru.fetch_collection_binned_raw_tchw(
            _FakeProvider(),
            spatial=BBox(minlon=0.0, minlat=0.0, maxlon=1.0, maxlat=1.0),
            bins=[("2022-01-01", "2022-01-31"), ("2022-01-31", "2022-03-02")],
            collection="FAKE/COLL",
            bands=("B1",),
        )


def test_fetch_s1_vvvh_binned_raw_tchw_reuses_single_frame_path():
    bins = [("2022-01-01", "2022-01-31"), ("2022-01-31", "2022-03-02")]
    seen = []

    class _FakeProvider:
        def fetch_s1_vvvh_raw_chw_with_meta(self, *, spatial, temporal, **kwargs):
            seen.append((str(temporal.start), kwargs["require_iw"], kwargs["use_float_linear"]))
            if str(temporal.start) == "2022-01-31":
                from rs_embed.core.errors import ProviderError

                raise ProviderError("no S1 imagery")
            return np.full((2, 4, 4), -15.0, dtype=np.float32), {"iw_applied": True}

    arr, meta = ru.fetch_s1_vvvh_binned_raw_tchw(
        _FakeProvider(),
        spatial=BBox(minlon=0.0, minlat=0.0, maxlon=1.0, maxlat=1.0),
        bins=bins,
        use_float_linear=False,
        require_iw=True,
    )
    assert arr.shape == (2, 2, 4, 4)
    assert not np.isnan(arr[0]).any()
    assert np.isnan(arr[1]).all()
    assert meta["frames"][0]["fetch"] == {"iw_applied": True}
    assert meta["frames"][1]["empty"] is True
    # per-bin calls carry the S1-specific options through (bins run concurrently)
    assert sorted(seen) == [("2022-01-01", True, False), ("2022-01-31", True, False)]


def test_binned_fetch_keeps_bin_order_when_bins_finish_out_of_order():
    """Frames, meta and the reported last error follow bin order, not completion order."""
    import time

    import pytest

    from rs_embed.core.errors import ModelError, ProviderError

    bins = [(f"2022-0{m}-01", f"2022-0{m + 1}-01") for m in range(1, 6)]
    delay = {start: 0.01 * (5 - i) for i, (start, _) in enumerate(bins)}  # last bin first

    class _FakeProvider:
        def fetch_sensor_patch_chw(self, *, spatial, temporal, sensor, to_float_image=False):
            time.sleep(delay[str(temporal.start)])
            month = int(str(temporal.start)[5:7])
            if month in (2, 4):
                raise ProviderError(f"no images in month {month}")
            return np.full((1, 2, 2), float(month), dtype=np.float32)

    arr, meta = ru.fetch_collection_binned_raw_tchw(
        _FakeProvider(),
        spatial=BBox(minlon=0.0, minlat=0.0, maxlon=1.0, maxlat=1.0),
        bins=bins,
        collection="FAKE/COLL",
        bands=("B1",),
    )
    assert [m["start"] for m in meta["frames"]] == [s for s, _ in bins]
    assert [m["empty"] for m in meta["frames"]] == [False, True, False, True, False]
    assert arr[[0, 2, 4], 0, 0, 0].tolist() == [1.0, 3.0, 5.0]

    class _AllEmpty(_FakeProvider):
        def fetch_sensor_patch_chw(self, *, spatial, temporal, sensor, to_float_image=False):
            time.sleep(delay[str(temporal.start)])
            raise ProviderError(f"no images starting {temporal.start}")

    # sequentially the last bin's error is reported; it finishes first here
    with pytest.raises(ModelError, match="Last fetch error: .*starting 2022-05-01"):
        ru.fetch_collection_binned_raw_tchw(
            _AllEmpty(),
            spatial=BBox(minlon=0.0, minlat=0.0, maxlon=1.0, maxlat=1.0),
            bins=bins,
            collection="FAKE/COLL",
            bands=("B1",),
        )


def _bin_probe(delays, fail=()):
    """fetch_one for fetch_bins_concurrently: records starts and peak overlap."""
    import threading
    import time

    lock = threading.Lock()
    state = {"active": 0, "peak": 0, "started": []}

    def fetch_one(i):
        with lock:
            state["started"].append(i)
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        try:
            time.sleep(delays[i])
            if i in fail:
                raise ValueError(f"bin {i}")
            return i * 10
        finally:
            with lock:
                state["active"] -= 1

    return fetch_one, state


def test_fetch_bins_concurrently_overlaps_bins_in_bin_order():
    fetch_one, state = _bin_probe([0.05, 0.04, 0.03, 0.02])
    assert ru.fetch_bins_concurrently(4, fetch_one) == [0, 10, 20, 30]
    assert state["peak"] > 1


def test_fetch_bins_concurrently_reraises_lowest_bin_error_and_skips_unstarted_bins():
    import pytest

    # bin 3 fails first, bin 1 later: the error is bin 1's, as in a sequential loop
    fetch_one, _ = _bin_probe([0.0, 0.1, 0.0, 0.0], fail=(1, 3))
    with pytest.raises(ValueError, match="bin 1"):
        ru.fetch_bins_concurrently(4, fetch_one)

    # after bin 0 fails, bins nobody has started yet are cancelled
    fetch_one, state = _bin_probe([0.0] + [0.2] * 7, fail=(0,))
    with pytest.raises(ValueError, match="bin 0"):
        ru.fetch_bins_concurrently(8, fetch_one)
    assert len(state["started"]) < 8


def test_fetch_bins_concurrently_runs_in_the_caller_when_no_slot_is_free(monkeypatch):
    import threading

    # Every extra slot is taken (e.g. by other export workers): the call still
    # makes progress on its own thread, one bin at a time, as a sequential loop.
    monkeypatch.setattr(ru, "_BIN_FETCH_EXTRA_SLOTS", threading.BoundedSemaphore(1))
    ru._BIN_FETCH_EXTRA_SLOTS.acquire()
    fetch_one, state = _bin_probe([0.01] * 4)
    assert ru.fetch_bins_concurrently(4, fetch_one) == [0, 10, 20, 30]
    assert state["peak"] == 1


# ---------------------------------------------------------------------------
# Frame-diversity helpers (back-filled / duplicate multi-frame detection)
# ---------------------------------------------------------------------------


def test_count_distinct_frames_collapses_duplicates():
    f0 = np.arange(2 * 3 * 3, dtype=np.float32).reshape(2, 3, 3)
    f2 = (f0 + 1000.0).astype(np.float32)
    # frames 1 and 3 are exact back-filled copies of frame 0 -> 2 distinct
    x = np.stack([f0, f0.copy(), f2, f0.copy()], axis=0)
    assert ru.count_distinct_frames(x) == 2


def test_count_distinct_frames_all_distinct_and_edge_shapes():
    x = np.stack([np.full((2, 2, 2), float(i), dtype=np.float32) for i in range(3)], axis=0)
    assert ru.count_distinct_frames(x) == 3
    assert ru.count_distinct_frames(np.zeros((1, 2, 2, 2), dtype=np.float32)) == 1
    assert ru.count_distinct_frames(np.zeros((3, 4, 4), dtype=np.float32)) == 1  # non-4D -> 1


def test_frame_diversity_meta_keys():
    assert ru.frame_diversity_meta(n_requested=4, n_distinct=2) == {
        "n_frames_requested": 4,
        "n_distinct_frames": 2,
        "n_backfilled_frames": 2,
    }
    # all distinct -> nothing back-filled
    assert ru.frame_diversity_meta(n_requested=3, n_distinct=3)["n_backfilled_frames"] == 0


def test_multiframe_fetch_warns_on_backfilled_frames():
    import warnings

    f0 = np.arange(3 * 2 * 2, dtype=np.float32).reshape(3, 2, 2)
    f2 = (f0 + 5000.0).astype(np.float32)
    backfilled = np.stack([f0, f0.copy(), f2, f0.copy()], axis=0)  # 2 distinct of 4

    class _FakeProvider:
        def fetch_multiframe_collection_raw_tchw(self, **kwargs):
            return backfilled

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ru.fetch_multiframe_patch_raw_tchw(
            _FakeProvider(),
            spatial=BBox(minlon=0.0, minlat=0.0, maxlon=1.0, maxlat=1.0),
            temporal=TemporalSpec.range("2024-01-01", "2024-04-01"),
            bands=("B4", "B3", "B2"),
            collection="COPERNICUS/S2_SR_HARMONIZED",
            n_frames=4,
        )
    msgs = [str(m.message) for m in w if issubclass(m.category, UserWarning)]
    assert any("only 2 of 4 temporal sub-window" in m for m in msgs)


def test_multiframe_fetch_silent_when_all_frames_distinct():
    import warnings

    distinct = np.stack([np.full((3, 2, 2), float(i), dtype=np.float32) for i in range(4)], axis=0)

    class _FakeProvider:
        def fetch_multiframe_collection_raw_tchw(self, **kwargs):
            return distinct

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ru.fetch_multiframe_patch_raw_tchw(
            _FakeProvider(),
            spatial=BBox(minlon=0.0, minlat=0.0, maxlon=1.0, maxlat=1.0),
            temporal=TemporalSpec.range("2024-01-01", "2024-04-01"),
            bands=("B4", "B3", "B2"),
            collection="COPERNICUS/S2_SR_HARMONIZED",
            n_frames=4,
        )
    assert [m for m in w if "sub-window" in str(m.message)] == []


# ── declared acquisition dates (TemporalSpec.at) ───────────────────

_BOX = BBox(minlon=0.0, minlat=0.0, maxlon=1.0, maxlat=1.0)
_AT = TemporalSpec.at("2024-01-03", "2024-02-10")
_DAYS = (("2024-01-03", "2024-01-04"), ("2024-02-10", "2024-02-11"))


def test_declared_dates_fetch_their_days_without_cloud_filter_or_backfill():
    seen = {}

    class _FakeProvider:
        def fetch_multiframe_collection_raw_tchw(self, **kwargs):
            seen.update(kwargs)
            return np.ones((2, 3, 2, 2), dtype=np.float32)  # identical frames: no warning

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = ru.fetch_multiframe_patch_raw_tchw(
            _FakeProvider(),
            spatial=_BOX,
            temporal=_AT,
            bands=("B4", "B3", "B2"),
            collection="C",
            bins=_DAYS,
            cloudy_pct=30,
        )
    assert out.shape[0] == 2
    assert (seen["bins"], seen["cloudy_pct"], seen["backfill"]) == (_DAYS, None, False)
    with pytest.raises(ModelError, match="do not match the declared acquisition dates"):
        ru.fetch_multiframe_patch_raw_tchw(
            _FakeProvider(),
            spatial=_BOX,
            temporal=_AT,
            bands=("B4",),
            collection="C",
            bins=(("2024-01-01", "2024-02-01"), ("2024-02-01", "2024-03-01")),
        )


def test_a_window_fetch_keeps_the_providers_own_call():
    """An equal split goes to the provider as n_frames, so a provider without
    bins/backfill (a custom one) still serves windows; other bins are passed."""

    class _StrictProvider:  # the multi-frame signature before bins/backfill existed
        def __init__(self):
            self.calls = []

        def fetch_multiframe_collection_raw_tchw(
            self,
            *,
            spatial,
            temporal,
            collection,
            bands,
            n_frames,
            scale_m,
            cloudy_pct,
            composite,
            fill_value,
        ):
            self.calls.append((n_frames, cloudy_pct))
            return np.arange(n_frames * 3 * 4, dtype=np.float32).reshape(n_frames, 3, 2, 2)

    provider = _StrictProvider()
    window = TemporalSpec.range("2024-01-01", "2024-03-01")
    ru.fetch_multiframe_patch_raw_tchw(
        provider,
        spatial=_BOX,
        temporal=window,
        bands=("B4", "B3", "B2"),
        collection="C",
        bins=(("2024-01-01", "2024-01-31"), ("2024-01-31", "2024-03-01")),  # equal split
        cloudy_pct=30,
    )
    assert provider.calls == [(2, 30)]

    seen = {}

    class _Provider:
        def fetch_multiframe_collection_raw_tchw(self, **kwargs):
            seen.update(kwargs)
            return np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 2, 2)

    fixed = (("2024-01-01", "2024-02-01"), ("2024-02-01", "2024-03-01"))  # not an equal split
    ru.fetch_multiframe_patch_raw_tchw(
        _Provider(),
        spatial=_BOX,
        temporal=window,
        bands=("B4", "B3", "B2"),
        collection="C",
        bins=fixed,
    )
    assert seen["bins"] == fixed and "backfill" not in seen


def test_a_composite_takes_one_declared_date_unfiltered_and_names_it_on_failure():
    seen = {}

    class _FakeProvider:
        def fetch_sensor_patch_chw(self, *, spatial, temporal, sensor, to_float_image=False):
            seen["cloudy_pct"] = sensor.cloudy_pct
            raise ProviderError("No images found in collection C.")

    sensor = SensorSpec(collection="C", bands=("B1",), cloudy_pct=30)
    with pytest.raises(ModelError, match="Declared acquisition date 2024-01-03: No images"):
        ru.fetch_sensor_patch_chw(
            _FakeProvider(), spatial=_BOX, temporal=TemporalSpec.at("2024-01-03"), sensor=sensor
        )
    assert seen["cloudy_pct"] is None
    with pytest.raises(ModelError, match="declares 2 acquisition dates, but this fetch builds one"):
        ru.fetch_sensor_patch_chw(_FakeProvider(), spatial=_BOX, temporal=_AT, sensor=sensor)


def test_binned_fetch_of_declared_dates_raises_instead_of_an_empty_frame():
    asked = []

    class _FakeProvider:
        def fetch_sensor_patch_chw(self, *, spatial, temporal, sensor, to_float_image=False):
            asked.append((temporal.dates, sensor.cloudy_pct))
            if temporal.dates == ("2024-02-10",):
                raise ProviderError("No images found in collection C.")
            return np.ones((1, 2, 2), dtype=np.float32)

    with pytest.raises(ModelError, match="Declared acquisition date 2024-02-10"):
        ru.fetch_collection_binned_raw_tchw(
            _FakeProvider(),
            spatial=_BOX,
            bins=_DAYS,
            temporal=_AT,
            collection="C",
            bands=("B1",),
        )
    assert sorted(asked) == [(("2024-01-03",), None), (("2024-02-10",), None)]


def test_a_declared_date_is_fetched_as_its_day_whatever_window_the_spec_carries():
    seen = {}

    class _FakeProvider:
        def fetch_sensor_patch_chw(self, *, spatial, temporal, sensor, to_float_image=False):
            seen["window"] = (temporal.start, temporal.end)
            return np.ones((1, 2, 2), dtype=np.float32)

    wide = TemporalSpec(mode="range", start="2024-01-01", end="2025-01-01", dates=("2024-04-03",))
    ru.fetch_sensor_patch_chw(
        _FakeProvider(),
        spatial=_BOX,
        temporal=wide,
        sensor=SensorSpec(collection="C", bands=("B1",), cloudy_pct=30),
    )
    assert seen["window"] == ("2024-04-03", "2024-04-04")  # not a year without cloud filter


# ── one scene per bin ──────────────────────────────────────────────

_SUMMER = TemporalSpec.range("2022-06-01", "2022-07-01")
_THIRDS = (("2022-06-01", "2022-06-11"), ("2022-06-11", "2022-06-21"), ("2022-06-21", "2022-07-01"))


class _ListingProvider:
    def __init__(self, listed):
        self.listed = listed
        self.multi_calls = []

    def list_acquisitions(self, *, spatial, temporal, collection):
        return list(self.listed)

    def fetch_multiframe_collection_raw_tchw(self, **kwargs):
        self.multi_calls.append(kwargs)
        n = int(kwargs["n_frames"])
        return np.arange(n * 2 * 4, dtype=np.float32).reshape(n, 2, 2, 2)


def test_each_bin_gives_its_least_cloudy_day_and_an_empty_bin_none():
    listed = [
        ("2022-06-04", 80.0),
        ("2022-06-09", 12.0),
        ("2022-06-02", 12.0),  # same cloud as 06-09: the earlier day wins
        ("2022-06-24", None),  # unknown cloud ranks last
        ("2022-06-29", 95.0),  # very cloudy is still picked: cloud only ranks days
    ]
    with pytest.warns(
        UserWarning, match=r"1 of 3 frame bin\(s\) have no 'C' scene.*2022-06-11→2022-06-21"
    ):
        dates = ru.select_scene_dates(
            _ListingProvider(listed), spatial=_BOX, temporal=_SUMMER, bins=_THIRDS, collection="C"
        )
    assert dates == ("2022-06-02", "2022-06-29")  # nothing in 06-11..06-21


def test_a_day_covering_the_whole_roi_beats_a_less_cloudy_partial_one():
    listed = [
        ("2022-06-03", 1.0, 0.2),  # clear, but at the swath edge: 80% would be fill_value
        ("2022-06-08", 40.0, 1.0),
        ("2022-06-12", 5.0, 0.6),  # only partial days in this bin: the most covered wins
        ("2022-06-15", 2.0, 0.3),
        ("2022-06-19", 9.0, 0.0),  # touches the ROI's edge only: never a frame
        ("2022-06-23", 30.0, None),  # unknown coverage counts as whole
        ("2022-06-27", 10.0, 0.999),
    ]
    with pytest.warns(
        UserWarning, match=r"covers the whole ROI in 1 frame bin.*2022-06-12 \(60% covered\)"
    ):
        dates = ru.select_scene_dates(
            _ListingProvider(listed), spatial=_BOX, temporal=_SUMMER, bins=_THIRDS, collection="C"
        )
    assert dates == ("2022-06-08", "2022-06-12", "2022-06-27")


def test_a_window_without_any_scene_or_listing_raises():
    with pytest.raises(ModelError, match="No 'C' acquisition over the ROI between 2022-06-01"):
        ru.select_scene_dates(
            _ListingProvider([]), spatial=_BOX, temporal=_SUMMER, bins=_THIRDS, collection="C"
        )

    class _NoListing:
        def list_acquisitions(self, **kw):
            raise ProviderError("Provider 'x' does not list acquisitions.")

    for provider in (_NoListing(), object()):  # object(): not built on ProviderBase
        with pytest.raises(ModelError, match="does not list acquisitions"):
            ru.select_scene_dates(
                provider, spatial=_BOX, temporal=_SUMMER, bins=_THIRDS, collection="C"
            )


def test_a_scene_plan_fetches_the_picked_days_and_returns_them():
    from rs_embed.tools.temporal import FramePlan

    provider = _ListingProvider([("2022-06-09", 5.0), ("2022-06-14", 1.0), ("2022-06-24", 3.0)])
    raw, dates = ru.fetch_planned_frames(
        provider,
        spatial=_BOX,
        temporal=_SUMMER,
        plan=FramePlan(_THIRDS, frames="scene"),
        bands=("B1", "B2"),
        collection="C",
        cloudy_pct=30,
    )
    assert dates == ("2022-06-09", "2022-06-14", "2022-06-24")
    assert raw.shape[0] == 3
    (call,) = provider.multi_calls
    assert call["bins"] == (
        ("2022-06-09", "2022-06-10"),
        ("2022-06-14", "2022-06-15"),
        ("2022-06-24", "2022-06-25"),
    )
    assert (call["cloudy_pct"], call["backfill"]) == (None, False)  # the declared-date rules


def test_a_composite_plan_fetches_its_bins_without_dates():
    from rs_embed.tools.temporal import FramePlan

    provider = _ListingProvider([])
    raw, dates = ru.fetch_planned_frames(
        provider,
        spatial=_BOX,
        temporal=_SUMMER,
        plan=FramePlan(_THIRDS),
        bands=("B1", "B2"),
        collection="C",
    )
    assert dates is None and raw.shape[0] == 3
    assert "backfill" not in provider.multi_calls[0]
