"""Provider fetch helpers and satellite-data normalization."""

from __future__ import annotations

import dataclasses
import threading
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np

from ..core.errors import ModelError, ProviderError
from ..core.products import collection_for_product, product_for_collection
from ..core.specs import SensorSpec, SpatialSpec, TemporalSpec
from ..tools.temporal import FramePlan, declared_frame_plan, split_temporal_range
from .base import Acquisition, ProviderBase

# Per-time-bin fetches can run inside callers that are already concurrent (export
# prefetch workers). Each call always has its own thread, as a sequential loop did,
# and borrows up to _BIN_FETCH_WORKERS - 1 more only while the process-wide pool of
# extra slots has some free: concurrency never drops below the sequential loop's and
# never rises more than the pool's size above it. Kept small because Earth Engine
# refuses requests over a project's concurrency limit (429), and noncommercial
# projects in restricted mode have a low one.
_BIN_FETCH_WORKERS = 4
_BIN_FETCH_EXTRA_SLOTS = threading.BoundedSemaphore(8)


def fetch_bins_concurrently(n: int, fetch_one: Callable[[int], Any]) -> list[Any]:
    """Run ``fetch_one(i)`` for ``i in range(n)``, overlapping bins; results in bin order.

    Time bins are independent provider requests, so they overlap instead of
    queueing one round trip after another. Once a bin fails no further bin is
    started, and the exception of the lowest failed bin index is re-raised — the
    one a sequential loop would have hit first.
    """
    extra = 0
    while extra < min(n, _BIN_FETCH_WORKERS) - 1 and _BIN_FETCH_EXTRA_SLOTS.acquire(blocking=False):
        extra += 1
    try:
        if extra == 0:
            return [fetch_one(i) for i in range(n)]
        return _fetch_bins_on_threads(n, fetch_one, workers=1 + extra)
    finally:
        for _ in range(extra):
            _BIN_FETCH_EXTRA_SLOTS.release()


def _fetch_bins_on_threads(n: int, fetch_one: Callable[[int], Any], *, workers: int) -> list[Any]:
    results: list[Any] = [None] * n
    errors: dict[int, Exception] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_one, i): i for i in range(n)}
        for fut in as_completed(futs):
            if fut.cancelled():
                continue
            try:
                results[futs[fut]] = fut.result()
            except Exception as e:  # re-raised below, lowest bin index first
                errors[futs[fut]] = e
                for pending in futs:
                    pending.cancel()  # bins not started yet are skipped
    if errors:
        raise errors[min(errors)]
    return results


# ---------------------------------------------------------------------------
# Declared acquisition dates (TemporalSpec.at)
#
# A declared date names one scene the user chose, so every fetch helper treats
# it the same way: the frame covers that UTC day only, the scene-level
# ``cloudy_pct`` filter is skipped (the user picked the scene; the ROI may be
# clear even when the tile is not), and a day without imagery raises an error
# naming it instead of being back-filled from other dates.
# ---------------------------------------------------------------------------


def _declared_composite(
    temporal: TemporalSpec | None,
) -> tuple[TemporalSpec | None, str | None]:
    """``(temporal to fetch, declared date)`` of a single composite.

    A declared date is fetched as its own day, whatever window the spec
    carries; a window is fetched as given (date ``None``). A composite merges
    every scene of its window, so it cannot stand for several declared
    acquisitions.
    """
    if temporal is None or temporal.dates is None:
        return temporal, None
    if len(temporal.dates) > 1:
        raise ModelError(
            f"TemporalSpec.at declares {len(temporal.dates)} acquisition dates, but this "
            "fetch builds one composite image: a model that embeds a single image takes "
            "one date."
        )
    return TemporalSpec.at(temporal.dates[0]), temporal.dates[0]


def _declared_bins(
    temporal: TemporalSpec | None, bins: Sequence[tuple[str, str]] | None
) -> tuple[tuple[str, str], ...] | None:
    """One-day bins of the declared dates (checked against *bins*), or ``None``."""
    if temporal is None or temporal.dates is None:
        return None
    declared = declared_frame_plan(temporal).bins
    if bins is not None and tuple(tuple(b) for b in bins) != declared:
        raise ModelError(
            f"Frames {list(bins)} do not match the declared acquisition dates "
            f"{list(temporal.dates)}."
        )
    return declared


def _fetch_error(exc: ProviderError, declared_date: str | None) -> ModelError:
    if declared_date is None:
        return ModelError(str(exc))
    return ModelError(f"Declared acquisition date {declared_date}: {exc}")


def fetch_sensor_patch_chw(
    provider: ProviderBase,
    *,
    spatial: SpatialSpec,
    temporal: TemporalSpec | None,
    sensor: SensorSpec,
    to_float_image: bool = False,
) -> np.ndarray:
    """Fetch a CHW patch from a concrete SensorSpec, re-raising ProviderError as ModelError.

    A declared acquisition date (``TemporalSpec.at``) fetches that day without
    the scene-level ``cloudy_pct`` filter; several declared dates are refused.
    """
    temporal, declared_date = _declared_composite(temporal)
    if declared_date is not None:
        sensor = dataclasses.replace(sensor, cloudy_pct=None)  # type: ignore[arg-type]
    try:
        return provider.fetch_sensor_patch_chw(
            spatial=spatial,
            temporal=temporal,
            sensor=sensor,
            to_float_image=to_float_image,
        )
    except ProviderError as exc:
        raise _fetch_error(exc, declared_date) from exc


def fetch_collection_patch_chw(
    provider: ProviderBase,
    *,
    spatial: SpatialSpec,
    temporal: TemporalSpec | None,
    collection: str,
    bands: tuple[str, ...],
    scale_m: int = 10,
    cloudy_pct: int | None = 30,
    composite: str = "median",
    fill_value: float = 0.0,
) -> np.ndarray:
    """Fetch a provider patch as CHW float32 using shared SensorSpec logic."""
    sensor = SensorSpec(
        collection=str(collection),
        bands=tuple(str(b) for b in bands),
        scale_m=int(scale_m),
        cloudy_pct=(int(cloudy_pct) if cloudy_pct is not None else None),  # type: ignore[arg-type]
        fill_value=float(fill_value),
        composite=str(composite),
    )
    return fetch_sensor_patch_chw(
        provider,
        spatial=spatial,
        temporal=temporal,
        sensor=sensor,
    )


def fetch_collection_patch_all_bands_chw(
    provider: ProviderBase,
    *,
    spatial: SpatialSpec,
    temporal: TemporalSpec | None,
    collection: str,
    scale_m: int = 10,
    fill_value: float = 0.0,
    composite: str = "median",
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Fetch all bands for a collection as CHW float32."""
    temporal, declared_date = _declared_composite(temporal)
    try:
        arr, names = provider.fetch_collection_patch_all_bands_chw(
            spatial=spatial,
            temporal=temporal,
            collection=str(collection),
            scale_m=int(scale_m),
            fill_value=float(fill_value),
            composite=str(composite),
        )
        return np.asarray(arr, dtype=np.float32), tuple(str(b) for b in names)
    except ProviderError as exc:
        raise _fetch_error(exc, declared_date) from exc


def sensor_fetch_kwargs(sensor: SensorSpec) -> dict[str, Any]:
    """The fetch parameters of a resolved ``SensorSpec`` as keyword arguments.

    Pass ``**sensor_fetch_kwargs(sensor)`` to :func:`fetch_collection_patch_chw`
    or :func:`fetch_multiframe_patch_raw_tchw` so the collection and bands come
    from the sensor, never from a literal: the direct, batch and prefetch paths
    of an embedder then fetch the same data.
    """
    return {
        "collection": sensor.collection,
        "bands": tuple(sensor.bands),
        "scale_m": sensor.scale_m,
        "cloudy_pct": sensor.cloudy_pct,
        "composite": sensor.composite,
        "fill_value": sensor.fill_value,
    }


def s1_collection_id(use_float_linear: bool) -> str:
    """The Sentinel-1 GRD collection a provider fetches.

    ``use_float_linear`` picks linear-power floats over the dB collection; the
    S1 fetch helpers take this flag, not ``sensor.collection``.
    """
    return collection_for_product("s1_grd_float" if bool(use_float_linear) else "s1_grd")


def fetched_collection(sensor: SensorSpec) -> str:
    """The collection a provider fetches for ``sensor``.

    That is ``sensor.collection``, except for Sentinel-1, whose fetch picks
    the collection from ``use_float_linear`` (:func:`s1_collection_id`).
    """
    product = product_for_collection(sensor.collection)
    if product is not None and product.family == "s1":
        return s1_collection_id(sensor.use_float_linear)
    return sensor.collection


def _require_s1_support(provider: ProviderBase, method: str) -> None:
    if not hasattr(provider, method):
        raise ModelError(
            f"Provider '{getattr(provider, 'name', type(provider).__name__)}' does not support "
            "Sentinel-1 VV/VH fetch. Use fetch_sensor_patch_chw with an S1 SensorSpec instead."
        )


def fetch_s1_vvvh_raw_chw(
    provider: ProviderBase,
    *,
    spatial: SpatialSpec,
    temporal: TemporalSpec,
    scale_m: int = 10,
    orbit: str | None = None,
    use_float_linear: bool = True,
    composite: str = "median",
    fill_value: float = 0.0,
    require_iw: bool = True,
    relax_iw_on_empty: bool = True,
) -> np.ndarray:
    """Fetch Sentinel-1 VV/VH as raw float32 CHW."""
    _require_s1_support(provider, "fetch_s1_vvvh_raw_chw")
    temporal, declared_date = _declared_composite(temporal)
    try:
        arr = provider.fetch_s1_vvvh_raw_chw(  # type: ignore[attr-defined]
            spatial=spatial,
            temporal=temporal,
            scale_m=int(scale_m),
            orbit=orbit,
            use_float_linear=bool(use_float_linear),
            composite=str(composite),
            fill_value=float(fill_value),
            require_iw=bool(require_iw),
            relax_iw_on_empty=bool(relax_iw_on_empty),
        )
    except ProviderError as exc:
        raise _fetch_error(exc, declared_date) from exc
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 3 or int(arr.shape[0]) != 2:
        raise ModelError(f"Expected S1 VV/VH CHW with C=2, got shape={getattr(arr, 'shape', None)}")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def fetch_s1_vvvh_raw_chw_with_meta(
    provider: ProviderBase,
    *,
    spatial: SpatialSpec,
    temporal: TemporalSpec,
    scale_m: int = 10,
    orbit: str | None = None,
    use_float_linear: bool = True,
    composite: str = "median",
    fill_value: float = 0.0,
    require_iw: bool = True,
    relax_iw_on_empty: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fetch Sentinel-1 VV/VH as raw float32 CHW together with fetch metadata."""
    _require_s1_support(provider, "fetch_s1_vvvh_raw_chw_with_meta")
    temporal, declared_date = _declared_composite(temporal)
    try:
        arr, meta = provider.fetch_s1_vvvh_raw_chw_with_meta(  # type: ignore[attr-defined]
            spatial=spatial,
            temporal=temporal,
            scale_m=int(scale_m),
            orbit=orbit,
            use_float_linear=bool(use_float_linear),
            composite=str(composite),
            fill_value=float(fill_value),
            require_iw=bool(require_iw),
            relax_iw_on_empty=bool(relax_iw_on_empty),
        )
    except ProviderError as exc:
        raise _fetch_error(exc, declared_date) from exc
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 3 or int(arr.shape[0]) != 2:
        raise ModelError(f"Expected S1 VV/VH CHW with C=2, got shape={getattr(arr, 'shape', None)}")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), dict(meta or {})


def count_distinct_frames(x_tchw: np.ndarray) -> int:
    """Number of bit-distinct frames in a ``[T, C, H, W]`` stack.

    The multi-frame fetch back-fills empty sub-windows with the whole-window
    composite and pads short series by repeating the last frame; both produce
    *exact* duplicate frames. Counting distinct frames recovers how many time
    steps carried genuinely different imagery. Returns ``arr.shape[0]`` (or 1)
    for non-multi input.
    """
    arr = np.asarray(x_tchw)
    if arr.ndim != 4:
        return 1
    if arr.shape[0] <= 1:
        return int(arr.shape[0])
    seen: list[np.ndarray] = []
    for i in range(int(arr.shape[0])):
        frame = arr[i]
        if not any(np.array_equal(frame, s) for s in seen):
            seen.append(frame)
    return len(seen)


def frame_diversity_meta(*, n_requested: int, n_distinct: int) -> dict[str, Any]:
    """Meta describing back-filled / duplicate frames in a multi-frame fetch."""
    n_requested = int(n_requested)
    n_distinct = int(n_distinct)
    return {
        "n_frames_requested": n_requested,
        "n_distinct_frames": n_distinct,
        "n_backfilled_frames": max(0, n_requested - n_distinct),
    }


def _warn_if_backfilled_frames(arr: np.ndarray, *, collection: str) -> None:
    """Warn when fewer sub-windows than requested carried distinct imagery.

    Surfaces the data-availability gap that the back-filling fetch would
    otherwise hide. Fires from the shared fetch helper so every temporal model
    (and both the single and batch/prefetch paths) gets it uniformly.
    """
    if arr.ndim != 4 or arr.shape[0] <= 1:
        return
    n_requested = int(arr.shape[0])
    n_distinct = count_distinct_frames(arr)
    n_back = n_requested - n_distinct
    if n_back <= 0:
        return
    warnings.warn(
        f"Multi-frame fetch from {collection}: only {n_distinct} of {n_requested} temporal "
        f"sub-window(s) had a clear scene; the other {n_back} were back-filled with the "
        "whole-window composite (duplicate frames). Narrow/shift the temporal window, raise "
        "cloudy_pct, or lower the frame count to keep the series in-distribution.",
        UserWarning,
        stacklevel=3,
    )


def fetch_multiframe_patch_raw_tchw(
    provider: ProviderBase,
    *,
    spatial: SpatialSpec,
    temporal: TemporalSpec,
    bands: Sequence[str],
    collection: str,
    n_frames: int = 8,
    bins: Sequence[tuple[str, str]] | None = None,
    scale_m: int = 10,
    cloudy_pct: int | None = 30,
    composite: str = "median",
    fill_value: float = 0.0,
) -> np.ndarray:
    """Fetch a collection time series as raw float32 [T,C,H,W] in native units.

    One frame per bin of *bins* (a model's ``FramePlan``), or per equal
    sub-window of *temporal* (``n_frames`` of them) when *bins* is not given.
    Empty sub-windows are back-filled with the whole-window composite; a
    ``UserWarning`` is emitted (and the count is recoverable via
    :func:`count_distinct_frames`) so the data-availability gap is not silent.
    Declared acquisition dates (``TemporalSpec.at``) fetch one day each, skip
    the scene-level ``cloudy_pct`` filter and are never back-filled: a date
    without imagery raises.
    """
    declared = _declared_bins(temporal, bins)
    if declared is not None:
        bins, cloudy_pct = declared, None
    if bins is not None:
        bins = tuple((str(a), str(b)) for a, b in bins)
        n_frames = len(bins)
    # A provider splits the window equally by itself; bins and backfill go to it
    # only when they change that, so a provider without them still serves windows.
    extra: dict[str, Any] = {}
    if bins is not None and bins != split_temporal_range(temporal, n_frames):
        extra["bins"] = bins
    if declared is not None:
        extra["backfill"] = False
    try:
        arr = provider.fetch_multiframe_collection_raw_tchw(
            spatial=spatial,
            temporal=temporal,
            collection=str(collection),
            bands=tuple(str(b) for b in bands),
            n_frames=int(n_frames),
            scale_m=int(scale_m),
            cloudy_pct=(int(cloudy_pct) if cloudy_pct is not None else None),
            composite=str(composite),
            fill_value=float(fill_value),
            **extra,
        )
    except ProviderError as exc:
        raise ModelError(str(exc)) from exc
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 4:
        raise ModelError(f"Expected TCHW array, got shape={getattr(arr, 'shape', None)}")
    if int(arr.shape[1]) != len(tuple(bands)):
        raise ModelError(
            f"Time series channel mismatch: got C={int(arr.shape[1])}, expected C={len(tuple(bands))}"
        )
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if declared is None:
        _warn_if_backfilled_frames(arr, collection=str(collection))
    return arr


# A day whose footprints cover at least this fraction of the ROI covers it whole
# (footprint polygons are not pixel-exact).
_WHOLE_ROI = 0.99


def _scene_rank(a: Acquisition) -> tuple:
    """Days covering the whole ROI first (else the most covered), then the least
    scene cloud (unknown last), then the earliest."""
    whole = a.coverage is None or a.coverage >= _WHOLE_ROI
    return (
        not whole,
        0.0 if whole else -float(a.coverage),
        a.cloud_pct is None,
        a.cloud_pct or 0.0,
        a.date,
    )


def select_scene_dates(
    provider: ProviderBase,
    *,
    spatial: SpatialSpec,
    temporal: TemporalSpec,
    bins: Sequence[tuple[str, str]],
    collection: str,
) -> tuple[str, ...]:
    """One acquisition date per bin: the bin's best day for a frame.

    A day whose footprints cover the whole ROI beats one covering part of it
    (the rest of its frame would be ``fill_value``); among those, the least
    scene cloud wins. Cloud cover only ranks the days of a bin, it never rules
    one out (models that take scenes were trained on cloudy ones too). Ties go
    to the earliest day. A bin without any acquisition yields no date, with a
    warning; so does a bin whose best day covers only part of the ROI. A
    window without any acquisition raises.
    """
    list_acquisitions = getattr(provider, "list_acquisitions", None)
    if list_acquisitions is None:  # a provider not built on ProviderBase
        raise ModelError(f"Provider {type(provider).__name__} does not list acquisitions.")
    try:
        listed = list_acquisitions(spatial=spatial, temporal=temporal, collection=str(collection))
    except ProviderError as exc:
        raise ModelError(str(exc)) from exc
    days = [Acquisition(*row) for row in listed]
    days = [a for a in days if a.coverage is None or a.coverage > 0.0]
    picked: list[Acquisition] = []
    empty: list[tuple[str, str]] = []
    for start, end in bins:
        taken = {a.date for a in picked}
        in_bin = [a for a in days if str(start) <= a.date < str(end) and a.date not in taken]
        if in_bin:
            picked.append(min(in_bin, key=_scene_rank))
        else:
            empty.append((str(start), str(end)))
    if not picked:
        raise ModelError(
            f"No {str(collection)!r} acquisition over the ROI between "
            f"{temporal.start} and {temporal.end}."
        )
    if empty:
        warnings.warn(
            f"{len(empty)} of {len(bins)} frame bin(s) have no {str(collection)!r} scene "
            f"over the ROI and give no frame: {', '.join(f'{a}→{b}' for a, b in empty)}.",
            UserWarning,
            stacklevel=2,
        )
    partial = [a for a in picked if a.coverage is not None and a.coverage < _WHOLE_ROI]
    if partial:
        warnings.warn(
            f"No {str(collection)!r} scene covers the whole ROI in {len(partial)} frame "
            "bin(s); their frames are partly fill_value: "
            f"{', '.join(f'{a.date} ({a.coverage:.0%} covered)' for a in partial)}.",
            UserWarning,
            stacklevel=2,
        )
    return tuple(sorted(a.date for a in picked))


def fetch_planned_frames(
    provider: ProviderBase,
    *,
    spatial: SpatialSpec,
    temporal: TemporalSpec,
    plan: FramePlan,
    bands: Sequence[str],
    collection: str,
    scale_m: int = 10,
    cloudy_pct: int | None = 30,
    composite: str = "median",
    fill_value: float = 0.0,
) -> tuple[np.ndarray, tuple[str, ...] | None]:
    """Fetch the frames of *plan* as raw ``[T,C,H,W]``, with their dates when known.

    Declared dates (``TemporalSpec.at``) and the scenes a ``"scene"`` plan
    picks (:func:`select_scene_dates`) are fetched one day per frame under the
    declared-date rules (no scene cloud filter, no back-fill) and returned with
    the array; the caller hands them on as ``frame_dates``. A ``"composite"``
    plan composites each bin and returns ``None`` for the dates.
    """
    kwargs: dict[str, Any] = dict(
        spatial=spatial,
        bands=bands,
        collection=collection,
        scale_m=scale_m,
        cloudy_pct=cloudy_pct,
        composite=composite,
        fill_value=fill_value,
    )
    if temporal.dates is not None:
        raw = fetch_multiframe_patch_raw_tchw(provider, temporal=temporal, bins=plan.bins, **kwargs)
        return raw, tuple(temporal.dates)
    if plan.frames == "scene":
        dates = select_scene_dates(
            provider, spatial=spatial, temporal=temporal, bins=plan.bins, collection=collection
        )
        raw = fetch_multiframe_patch_raw_tchw(provider, temporal=TemporalSpec.at(*dates), **kwargs)
        return raw, dates
    raw = fetch_multiframe_patch_raw_tchw(provider, temporal=temporal, bins=plan.bins, **kwargs)
    return raw, None


def _stack_binned_frames(
    frames: list[np.ndarray | None],
    bins: Sequence[tuple[str, str]],
    *,
    expected_channels: int | None,
    context: str,
    last_error: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Stack per-bin frames into [T,C,H,W]; empty bins become all-NaN sentinel frames.

    The NaN sentinel keeps ``T == len(bins)`` so frame/bin alignment survives
    array-only transport (e.g. through ``input_chw`` pipelines); consumers
    detect empty frames via ``np.isnan(frame).all()`` or the returned meta.
    """
    shapes = {f.shape for f in frames if f is not None}
    if not shapes:
        detail = f" Last fetch error: {last_error}" if last_error else ""
        raise ModelError(
            f"{context}: no imagery found in any of the {len(bins)} time bins.{detail}"
        )
    if len(shapes) > 1:
        raise ModelError(
            f"{context}: inconsistent frame shapes across time bins: {sorted(shapes)}."
        )
    shape = shapes.pop()
    if expected_channels is not None and int(shape[0]) != int(expected_channels):
        raise ModelError(f"{context}: expected C={expected_channels} per frame, got shape={shape}.")

    out: list[np.ndarray] = []
    frame_meta: list[dict[str, Any]] = []
    for (start, end), f in zip(bins, frames, strict=True):
        empty = f is None
        out.append(np.full(shape, np.nan, dtype=np.float32) if empty else f.astype(np.float32))
        frame_meta.append({"start": start, "end": end, "empty": empty})
    arr = np.stack(out, axis=0)
    meta: dict[str, Any] = {
        "frames": frame_meta,
        "n_empty": int(sum(1 for m in frame_meta if m["empty"])),
    }
    return arr, meta


def fetch_collection_binned_raw_tchw(
    provider: ProviderBase,
    *,
    spatial: SpatialSpec,
    bins: Sequence[tuple[str, str]],
    temporal: TemporalSpec | None = None,
    collection: str,
    bands: Sequence[str],
    scale_m: int = 10,
    cloudy_pct: int | None = 30,
    composite: str = "median",
    fill_value: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fetch one composite per explicit time bin as raw float32 [T,C,H,W].

    Unlike :func:`fetch_multiframe_patch_raw_tchw` (equal division of one window),
    the caller supplies the exact ``(start, end)`` date bins. Bins with no
    imagery yield all-NaN sentinel frames flagged in the returned meta instead
    of failing or duplicating neighbours; at least one bin must have data.
    When *temporal* declares acquisition dates (``TemporalSpec.at``), *bins*
    must be their one-day bins and each is fetched as that declared date: a
    date without imagery raises instead of becoming an empty frame.
    """
    if not bins:
        raise ModelError("fetch_collection_binned_raw_tchw requires at least one time bin.")
    declared = _declared_bins(temporal, bins) is not None

    def _one(i: int) -> tuple[np.ndarray | None, str | None]:
        start, end = bins[i]
        try:
            arr = fetch_collection_patch_chw(
                provider,
                spatial=spatial,
                temporal=TemporalSpec.at(start) if declared else TemporalSpec.range(start, end),
                collection=str(collection),
                bands=tuple(str(b) for b in bands),
                scale_m=int(scale_m),
                cloudy_pct=cloudy_pct,
                composite=str(composite),
                fill_value=float(fill_value),
            )
        except ModelError as exc:
            if declared:
                raise
            return None, str(exc)
        return arr, None

    results = fetch_bins_concurrently(len(bins), _one)
    frames = [arr for arr, _ in results]
    errors = [err for _, err in results if err is not None]
    last_error = errors[-1] if errors else None
    return _stack_binned_frames(
        frames,
        bins,
        expected_channels=len(tuple(bands)),
        context=f"binned fetch of {collection}",
        last_error=last_error,
    )


def fetch_s1_vvvh_binned_raw_tchw(
    provider: ProviderBase,
    *,
    spatial: SpatialSpec,
    bins: Sequence[tuple[str, str]],
    temporal: TemporalSpec | None = None,
    scale_m: int = 10,
    orbit: str | None = None,
    use_float_linear: bool = True,
    composite: str = "median",
    fill_value: float = 0.0,
    require_iw: bool = True,
    relax_iw_on_empty: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fetch one S1 VV/VH composite per explicit time bin as raw float32 [T,2,H,W].

    Reuses the single-frame S1 path per bin, so IW filtering, dual-pol
    selection, and the relaxed retry all apply within each bin. Bins with no
    S1 coverage yield all-NaN sentinel frames flagged in the returned meta;
    at least one bin must have data. Declared acquisition dates in *temporal*
    are fetched as such, as in :func:`fetch_collection_binned_raw_tchw`.
    """
    if not bins:
        raise ModelError("fetch_s1_vvvh_binned_raw_tchw requires at least one time bin.")
    _require_s1_support(provider, "fetch_s1_vvvh_raw_chw_with_meta")
    declared = _declared_bins(temporal, bins) is not None

    def _one(i: int) -> tuple[np.ndarray | None, dict[str, Any] | None, str | None]:
        start, end = bins[i]
        try:
            arr, fmeta = fetch_s1_vvvh_raw_chw_with_meta(
                provider,
                spatial=spatial,
                temporal=TemporalSpec.at(start) if declared else TemporalSpec.range(start, end),
                scale_m=int(scale_m),
                orbit=orbit,
                use_float_linear=bool(use_float_linear),
                composite=str(composite),
                fill_value=float(fill_value),
                require_iw=bool(require_iw),
                relax_iw_on_empty=bool(relax_iw_on_empty),
            )
        except ModelError as exc:
            if declared:
                raise
            return None, None, str(exc)
        return arr, fmeta, None

    results = fetch_bins_concurrently(len(bins), _one)
    frames = [arr for arr, _, _ in results]
    frame_fetch_meta = [fmeta for _, fmeta, _ in results]
    errors = [err for _, _, err in results if err is not None]
    last_error = errors[-1] if errors else None
    arr, meta = _stack_binned_frames(
        frames,
        bins,
        expected_channels=2,
        context="binned S1 VV/VH fetch",
        last_error=last_error,
    )
    for m, fm in zip(meta["frames"], frame_fetch_meta, strict=True):
        if fm:
            m["fetch"] = fm
    return arr, meta


def normalize_s1_vvvh_chw(raw_chw: np.ndarray) -> np.ndarray:
    """Convert raw **linear-scale** S1 VV/VH to numerically stable [0,1] CHW.

    dB-scale input (``use_float_linear=False`` fetches) is rejected: its
    mostly-negative values would be zeroed by the ``max(x, 0)`` step and the
    output would be a constant-zero image with no warning.
    """
    arr = np.asarray(raw_chw, dtype=np.float32)
    if arr.ndim != 3 or int(arr.shape[0]) != 2:
        raise ModelError(
            f"Expected raw S1 VV/VH CHW with C=2, got shape={getattr(arr, 'shape', None)}"
        )
    finite_nonzero = arr[np.isfinite(arr) & (arr != 0.0)]
    if finite_nonzero.size and float(np.mean(finite_nonzero < 0)) > 0.5:
        raise ModelError(
            "normalize_s1_vvvh_chw expects linear-scale S1 backscatter but the input "
            "looks dB-scaled (mostly negative values). Fetch with use_float_linear=True "
            "(COPERNICUS/S1_GRD_FLOAT) or convert dB to linear (10**(x/10)) first."
        )
    x = np.log1p(np.maximum(arr, 0.0))
    denom = np.percentile(x, 99) if np.isfinite(x).all() else 1.0
    denom = float(denom) if float(denom) > 0 else 1.0
    return np.clip(x / denom, 0.0, 1.0).astype(np.float32)


def inspect_fetch_result(
    x_chw: np.ndarray,
    *,
    sensor: SensorSpec,
    name: str,
) -> dict[str, Any]:
    """Inspect a prefetched CHW (or TCHW) array and return a structured quality report."""
    from ..tools.inspection import inspect_chw
    from ..tools.normalization import normalize_input_array
    from ..tools.serialization import jsonable as _jsonable

    x = normalize_input_array(x_chw, expected_channels=len(sensor.bands), name=name)
    inspected_frame: int | None = None
    if x.ndim == 4:
        # Multi-frame (TCHW): empty temporal bins are NaN-sentinel frames that the
        # embedder drops downstream. Inspect the first frame that carries any finite
        # data instead of a blind x[0], so an all-NaN sentinel doesn't trigger
        # spurious "All-NaN slice" / "Mean of empty slice" warnings in inspect_chw.
        inspected_frame = next(
            (i for i in range(int(x.shape[0])) if np.isfinite(x[i]).any()),
            0,  # all frames empty -> fall back to frame 0 so inspect_chw flags it
        )
        x_inspect = x[inspected_frame]
    else:
        x_inspect = x
    rep = inspect_chw(
        x_inspect,
        name=name,
        expected_channels=len(sensor.bands),
        value_range=None,
        fill_value=float(sensor.fill_value),
    )
    return {
        "ok": bool(rep.get("ok", False)),
        "report": rep,
        "sensor": _jsonable(sensor),
        "input_ndim": int(x.ndim),
        "n_frames": (int(x.shape[0]) if x.ndim == 4 else None),
        "inspected_frame": inspected_frame,
    }
