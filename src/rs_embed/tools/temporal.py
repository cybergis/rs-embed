from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Literal

from ..core.errors import ModelError, SpecError
from ..core.specs import TemporalSpec


def temporal_to_start_end(temporal: TemporalSpec) -> tuple[str, str]:
    temporal.validate()
    if temporal.mode == "range":
        if temporal.start is None or temporal.end is None:
            raise SpecError("TemporalSpec.range requires start and end.")
        return str(temporal.start), str(temporal.end)
    if temporal.mode == "year":
        if temporal.year is None:
            raise SpecError("TemporalSpec.year requires year.")
        y = int(temporal.year)
        return f"{y}-01-01", f"{y + 1}-01-01"
    raise SpecError(f"Unknown TemporalSpec mode: {temporal.mode}")


def split_date_range(start: str, end: str, n_parts: int) -> tuple[tuple[str, str], ...]:
    """Split [start, end) into n non-empty date bins using end-exclusive semantics."""
    s = date.fromisoformat(str(start))
    e = date.fromisoformat(str(end))
    if e <= s:
        raise SpecError(f"Invalid date range: start={start}, end={end}")

    total_days = max(1, (e - s).days)
    n = max(1, int(n_parts))
    bounds = [s + timedelta(days=(total_days * i) // n) for i in range(n + 1)]
    bounds[-1] = e

    out = []
    for i in range(n):
        a = bounds[i]
        b = bounds[i + 1]
        if b <= a:
            b = min(e, a + timedelta(days=1))
        if b <= a:
            continue
        out.append((a.isoformat(), b.isoformat()))
    if not out:
        out.append((str(start), str(end)))
    return tuple(out)


def split_temporal_range(temporal: TemporalSpec, n_parts: int) -> tuple[tuple[str, str], ...]:
    start, end = temporal_to_start_end(temporal)
    return split_date_range(start, end, n_parts)


def split_date_range_fixed_days(
    start: str,
    end: str,
    *,
    stride_days: int = 30,
    max_bins: int | None = None,
) -> tuple[tuple[str, str], ...]:
    """Split [start, end) into consecutive fixed-length bins anchored at *start*.

    Unlike :func:`split_date_range` (equal division into *n* parts), every bin
    here is exactly *stride_days* long except the last, which is truncated at
    *end*. This mirrors temporal binning schemes that use a fixed stride from
    an arbitrary anchor date (e.g. OlmoEarth's 30-day pretraining frames).

    When *max_bins* is set and the range produces more bins, the trailing bins
    are dropped (the caller is responsible for surfacing the truncation).
    """
    s = date.fromisoformat(str(start))
    e = date.fromisoformat(str(end))
    if e <= s:
        raise SpecError(f"Invalid date range: start={start}, end={end}")
    if int(stride_days) < 1:
        raise SpecError(f"stride_days must be >= 1, got {stride_days}")

    out: list[tuple[str, str]] = []
    cur = s
    while cur < e:
        if max_bins is not None and len(out) >= int(max_bins):
            break
        nxt = min(e, cur + timedelta(days=int(stride_days)))
        out.append((cur.isoformat(), nxt.isoformat()))
        cur = nxt
    return tuple(out)


def fixed_or_equal_bins(
    start: str,
    end: str,
    *,
    stride_days: int,
    max_bins: int,
) -> tuple[tuple[tuple[str, str], ...], bool]:
    """Fixed-stride bins, falling back to equal division when the window is too long.

    For windows that fit within ``max_bins`` fixed ``stride_days``-long bins, returns
    those bins unchanged (:func:`split_date_range_fixed_days`). For longer windows —
    which would otherwise drop the trailing time — the window is instead split into
    ``max_bins`` *equal* bins (:func:`split_date_range`) so the **whole** period stays
    covered, at the cost of a wider-than-``stride_days`` cadence.

    Returns ``(bins, stretched)`` where ``stretched`` is True iff equal division was
    used (i.e. the cadence left the fixed-stride regime); callers should surface that
    to the user. Combines the two existing splitters so the policy lives in one place.

    The switch fires only when capping the fixed-stride bins would drop **at least one
    full ``stride_days``** of trailing time. A window that merely overshoots by a
    partial bin (e.g. 365 days vs. 12×30) keeps the fixed monthly cadence — the ~5-day
    remainder is negligible and not worth leaving the in-distribution regime.
    """
    fixed = split_date_range_fixed_days(start, end, stride_days=stride_days, max_bins=int(max_bins))
    dropped_days = (date.fromisoformat(str(end)) - date.fromisoformat(fixed[-1][1])).days
    if dropped_days < int(stride_days):
        return fixed, False
    return split_date_range(start, end, int(max_bins)), True


def midpoint_date(start: str, end: str) -> str:
    start_dt = datetime.fromisoformat(str(start))
    end_dt = datetime.fromisoformat(str(end))
    if end_dt <= start_dt:
        raise SpecError(f"Invalid date range for midpoint: start={start}, end={end}")
    mid_dt = start_dt + (end_dt - start_dt) / 2
    return mid_dt.date().isoformat()


def temporal_frame_midpoints(temporal: TemporalSpec, n_frames: int) -> tuple[str, ...]:
    bins = split_temporal_range(temporal, n_frames)
    return tuple(midpoint_date(a, b) for a, b in bins)


# ---------------------------------------------------------------------------
# Which frames a model fetches
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FramePlan:
    """The sub-windows a model fetches, one per frame, in time order.

    Built once per request by ``EmbedderBase.plan_frames``; the provider fetch,
    every prefetch path and the frame dates all read the same plan. ``meta``
    describes how the frames were chosen (``temporal_mode``,
    ``temporal_sampling``, ...) for the embedding meta. ``frames`` says what
    fills a bin: a ``"composite"`` of its scenes, or one ``"scene"`` picked
    from it (dated by its acquisition; a bin without a scene yields no frame).
    """

    bins: tuple[tuple[str, str], ...]
    meta: dict[str, Any] = field(default_factory=dict)
    frames: Literal["composite", "scene"] = "composite"

    @property
    def n_frames(self) -> int:
        return len(self.bins)


def declared_frame_plan(temporal: TemporalSpec) -> FramePlan:
    """One one-day bin ``[d, d+1)`` per declared acquisition date (``TemporalSpec.at``)."""
    if temporal.dates is None:
        raise ModelError("declared_frame_plan needs TemporalSpec.at(...) dates.")
    bins = tuple(
        (d, (date.fromisoformat(d) + timedelta(days=1)).isoformat()) for d in temporal.dates
    )
    mode = "multi" if len(bins) > 1 else "single"
    return FramePlan(bins, {"temporal_mode": mode, "temporal_sampling": "acquisition"})


def equal_frame_plan(
    temporal: TemporalSpec, n_frames: int, meta: dict[str, Any] | None = None
) -> FramePlan:
    """*temporal*'s window split into *n_frames* equal bins (:func:`split_date_range`)."""
    start, end = temporal_to_start_end(temporal)
    return FramePlan(split_date_range(start, end, n_frames), dict(meta or {}))


def scene_frame_plan(
    temporal: TemporalSpec, *, max_frames: int, cadence_days: int = 5
) -> FramePlan:
    """One picked scene per bin: the window in ``days // cadence_days`` equal bins.

    The bin count is clamped to ``1..max_frames``, so a bin is never shorter
    than *cadence_days* (a model's nominal revisit) and a long window gets
    longer bins rather than more frames.
    """
    start, end = temporal_to_start_end(temporal)
    days = (date.fromisoformat(end) - date.fromisoformat(start)).days
    n = max(1, min(int(max_frames), days // int(cadence_days)))
    meta = {
        "temporal_mode": "multi",
        "temporal_sampling": "scene_per_bin",
        "n_bins": n,
        "max_frames": int(max_frames),
        "cadence_days": int(cadence_days),
    }
    return FramePlan(split_date_range(start, end, n), meta, frames="scene")


# ---------------------------------------------------------------------------
# Per-frame dates of time-encoding models
# ---------------------------------------------------------------------------

FrameDateSource = Literal["acquisition", "selected", "window"]


@dataclass(frozen=True)
class TemporalRegime:
    """How a model's pretraining dated its frames.

    Declared on time-encoding embedders as ``EmbedderBase._temporal_regime``;
    :func:`resolve_frame_timeline` and :func:`check_frame_timeline` read it.

    Attributes
    ----------
    anchor : {"mid", "start"}
        Which date of a frame's time bin represents the frame when dates are
        derived from a window (pretraining composites dated by bin midpoint or
        bin start).
    max_frames : int or None
        Most frames seen in pretraining; more declared acquisitions warn.
    max_gap_days : int or None
        Largest gap between consecutive frames seen in pretraining; wider
        spacing warns.
    """

    anchor: Literal["mid", "start"] = "mid"
    max_frames: int | None = None
    max_gap_days: int | None = None


@dataclass(frozen=True)
class FrameTimeline:
    """The date of each frame a time-encoding model receives, in frame order.

    Built only by :func:`resolve_frame_timeline`; models turn ``dates`` into
    their own time encoding and never derive dates themselves.

    Attributes
    ----------
    dates : tuple[str, ...]
        One ISO date per frame.
    source : {"acquisition", "selected", "window"}
        ``"acquisition"``: declared with ``TemporalSpec.at``. ``"selected"``:
        acquisition dates of the scenes a fetch picked from the window.
        ``"window"``: derived from the temporal window (frame bins or the
        window midpoint).
    """

    dates: tuple[str, ...]
    source: FrameDateSource

    def take(self, indices: Sequence[int]) -> FrameTimeline:
        """Timeline of the frames kept at *indices* (frames dropped together with their dates)."""
        return FrameTimeline(tuple(self.dates[int(i)] for i in indices), self.source)

    def meta(self) -> dict[str, Any]:
        """JSON-friendly embedding meta: ``frame_dates`` and ``frame_dates_source``."""
        return {"frame_dates": list(self.dates), "frame_dates_source": self.source}


def _bin_date(start: str, end: str, anchor: str) -> str:
    return str(start) if anchor == "start" else midpoint_date(start, end)


def known_frame_timeline(
    temporal: TemporalSpec, *, n_frames: int, dates: Sequence[str] | None = None
) -> FrameTimeline | None:
    """The frames' acquisition dates when they are known, else ``None``.

    Rules 1 and 2 of :func:`resolve_frame_timeline`: declared dates
    (``TemporalSpec.at``), then the dates of the scenes the fetch picked
    (*dates*); either must count exactly *n_frames*. Models that do not encode
    time record these as provenance without deriving dates from the window.
    """
    n = int(n_frames)
    if temporal.dates is not None:
        if len(temporal.dates) != n:
            raise ModelError(
                f"TemporalSpec.at declares {len(temporal.dates)} acquisition date(s) but "
                f"the model received {n} frame(s); give one date per frame."
            )
        return FrameTimeline(tuple(temporal.dates), "acquisition")
    if dates is not None:
        if len(dates) != n:
            raise ModelError(
                f"The fetch picked {len(dates)} scene date(s) for {n} frame(s); "
                "the frames and their dates must come from the same fetch."
            )
        return FrameTimeline(tuple(str(d) for d in dates), "selected")
    return None


def resolve_frame_timeline(
    temporal: TemporalSpec,
    *,
    n_frames: int,
    regime: TemporalRegime,
    bins: Sequence[tuple[str, str]] | None = None,
    dates: Sequence[str] | None = None,
) -> FrameTimeline:
    """Date each of *n_frames* frames, the single source of per-frame dates.

    Rules, in order:

    1. ``temporal.dates`` (``TemporalSpec.at``) are the acquisition dates and
       must count exactly *n_frames*.
    2. *dates* are the acquisition dates of scenes the fetch picked
       (``frame_dates`` in the fetch meta, source ``"selected"``) and must
       count exactly *n_frames*.
    3. *bins* (the time bins the frames were fetched with) are used when they
       count exactly *n_frames*, each dated by ``regime.anchor`` -- also for a
       single bin.
    4. A single frame is a composite of the whole window, dated at its midpoint.
    5. Otherwise the window is split into *n_frames* equal bins, dated by
       ``regime.anchor``; a window too short to split that far repeats its
       last date.
    """
    n = int(n_frames)
    if n < 1:
        raise ModelError(f"n_frames must be >= 1, got {n_frames}.")
    known = known_frame_timeline(temporal, n_frames=n, dates=dates)
    if known is not None:
        return known
    start, end = temporal_to_start_end(temporal)
    if bins is not None and len(bins) == n:
        return FrameTimeline(tuple(_bin_date(a, b, regime.anchor) for a, b in bins), "window")
    if n == 1:
        return FrameTimeline((midpoint_date(start, end),), "window")
    dates = [_bin_date(a, b, regime.anchor) for a, b in split_date_range(start, end, n)]
    dates += [dates[-1]] * (n - len(dates))
    return FrameTimeline(tuple(dates), "window")


def max_frame_gap_days(dates: Sequence[str]) -> int:
    """Largest gap in days between consecutive frame dates; 0 for fewer than 2 frames."""
    if len(dates) < 2:
        return 0
    ds = sorted(date.fromisoformat(str(d)) for d in dates)
    return max((b - a).days for a, b in zip(ds, ds[1:], strict=False))


def check_frame_timeline(
    timeline: FrameTimeline,
    regime: TemporalRegime,
    *,
    model: str,
    label: str = "",
) -> dict[str, Any]:
    """Compare a timeline with the model's pretraining regime; warn and return meta.

    Reports, never refuses: frame spacing beyond ``regime.max_gap_days``
    (``max_frame_gap_days`` / ``temporal_spacing_out_of_range``) and more
    declared acquisitions than ``regime.max_frames``
    (``frame_count_out_of_range``). Window-derived frame counts are already
    bounded by each model's sampling policy, so only declared dates are
    counted.
    """
    where = f" for {label}" if label else ""
    meta: dict[str, Any] = {}
    if regime.max_gap_days is not None:
        gap = max_frame_gap_days(timeline.dates)
        meta["max_frame_gap_days"] = int(gap)
        if gap > int(regime.max_gap_days):
            meta["temporal_spacing_out_of_range"] = True
            advice = (
                "Choose acquisitions closer together"
                if timeline.source == "acquisition"
                else "Shorten the temporal window"
            )
            warnings.warn(
                f"{model} frame spacing {gap}d exceeds the ~{int(regime.max_gap_days)}d "
                f"maximum interval seen in pretraining{where}; embeddings may be "
                f"extrapolated. {advice} to bring frame spacing back into range.",
                UserWarning,
                stacklevel=2,
            )
    n = len(timeline.dates)
    if timeline.source == "acquisition" and regime.max_frames is not None:
        if n > int(regime.max_frames):
            meta["frame_count_out_of_range"] = True
            warnings.warn(
                f"{model} received {n} acquisition dates but saw at most "
                f"{int(regime.max_frames)} frames in pretraining{where}; embeddings may "
                "be extrapolated.",
                UserWarning,
                stacklevel=2,
            )
    return meta


def frame_sampling_meta(timeline: FrameTimeline, window_plan: dict[str, Any]) -> dict[str, Any]:
    """Meta on how the frames were chosen.

    *window_plan* is the model's sampling meta for frames taken from the
    window. Declared acquisitions (``TemporalSpec.at``) were not sampled from
    the window, so they replace that plan with ``temporal_sampling='acquisition'``.
    """
    if timeline.source == "acquisition":
        return {"temporal_sampling": "acquisition"}
    return dict(window_plan)


def dropped_frames_meta(
    model: str, dropped_dates: Sequence[str], *, n_frames: int, reason: str
) -> dict[str, Any]:
    """Warn that frames were left out of the encoded series; return their dates as meta.

    *n_frames* is the series length before dropping, *reason* why the frames
    were dropped. Returns ``{"dropped_frame_dates": [...]}``, or ``{}`` when
    nothing was dropped.
    """
    if not dropped_dates:
        return {}
    warnings.warn(
        f"{model} dropped {len(dropped_dates)} of {int(n_frames)} frame(s) ({reason}): "
        f"{', '.join(dropped_dates)}. Those dates are not encoded.",
        UserWarning,
        stacklevel=3,
    )
    return {"dropped_frame_dates": list(dropped_dates)}
