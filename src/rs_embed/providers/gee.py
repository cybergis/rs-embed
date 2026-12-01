from __future__ import annotations

import os
import sys
import threading
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np

from ..core.errors import ModelError, ProviderError, SpecError
from ..core.specs import SensorSpec, SpatialSpec, TemporalSpec
from ..tools.projection import COMMON_CRS, common_grid, web_mercator_bounds
from .base import Acquisition, ProviderBase
from .fetch import fetch_bins_concurrently, s1_collection_id
from .gee_utils import (
    _bbox_recursive_fallback,
    _build_s1_dualpol_collection,
    _cloud_property_for_collection,
    _collection_size_or_none,
    _compute_pixels_chw,
    _fetch_with_bbox_fallback,
    _filter_clouds,
    _format_s1_empty_collection_message,
    _gee_error_message,
    _gee_init_kwargs,
    _no_images_found_message,
    _order_collection_for_mosaic,
    _raise_if_empty_collection,
    _resolve_band_aliases,
    _sample_image_bands_raw_chw,
    _split_date_range,
    _stitch_bbox_split_arrays,
    fetch_provider_patch_raw,
)

# ee.Initialize is process-wide and not idempotent: each call re-fetches the API
# discovery documents and swaps module globals without a lock. Initialization is
# therefore done once and remembered as (ee module, project); a different project
# — or a replaced ee module — initializes again.
_EE_INIT_LOCK = threading.Lock()
_EE_INIT_STATE: dict[str, Any] = {}


def _ee_initialized_for(project: str | None) -> bool:
    ee = sys.modules.get("ee")
    if ee is None or _EE_INIT_STATE.get("ee") is not ee:
        return False
    if _EE_INIT_STATE.get("project") != project:
        return False
    # ee.Reset() ends the session without rs-embed noticing; ask ee when it can tell.
    is_initialized = getattr(getattr(ee, "data", None), "is_initialized", None)
    return is_initialized is None or bool(is_initialized())


def _describe_bin(start: str, end: str) -> str:
    """``start`` for a one-day bin (a declared acquisition date), else ``start..end``."""
    if date.fromisoformat(end) - date.fromisoformat(start) == timedelta(days=1):
        return start
    return f"{start}..{end}"


def _acquisitions_by_day(
    times_ms: Sequence[Any],
    clouds: Sequence[Any] | None,
    coverage_by_day: dict[str, Any] | None = None,
) -> list[Acquisition]:
    """One :class:`Acquisition` per UTC day, in date order.

    Granules of one day (an ROI on tile edges, overlapping orbits) are one
    acquisition; their cloud covers are averaged. Clouds are unknown (``None``)
    when they are missing or do not line up with the times. *coverage_by_day*
    maps a day to the fraction of the ROI its footprints cover.
    """
    if clouds is None or len(clouds) != len(times_ms):
        clouds = [None] * len(times_ms)
    coverage_by_day = coverage_by_day or {}
    by_day: dict[str, list[float]] = {}
    for t, c in zip(times_ms, clouds, strict=True):
        day = datetime.fromtimestamp(float(t) / 1000.0, tz=UTC).date().isoformat()
        by_day.setdefault(day, [])
        if c is not None:
            by_day[day].append(float(c))
    out = []
    for day, cs in sorted(by_day.items()):
        cov = coverage_by_day.get(day)
        out.append(
            Acquisition(
                day,
                sum(cs) / len(cs) if cs else None,
                None if cov is None else min(1.0, max(0.0, float(cov))),
            )
        )
    return out


def _coverage_by_day(ee: Any, col: Any, region: Any) -> Any:
    """Server-side ``{UTC day: fraction of region}`` covered by each day's footprints.

    A day's granules are unioned first, so an ROI across two granules of one
    pass counts as covered.
    """
    area = region.area(1)
    days = (
        col.aggregate_array("system:time_start")
        .map(lambda t: ee.Date(t).format("YYYY-MM-dd", "UTC"))
        .distinct()
    )

    def _covered(day: Any) -> Any:
        start = ee.Date.parse("YYYY-MM-dd", day, "UTC")
        footprint = col.filterDate(start, start.advance(1, "day")).geometry(1)
        return footprint.intersection(region, 1).area(1).divide(area)

    return ee.Dictionary.fromLists(days, days.map(_covered))


class GEEProvider(ProviderBase):
    name = "gee"

    def __init__(self, auto_auth: bool = True, project: str | None = None):
        self.auto_auth = auto_auth
        self.project = (
            project or os.environ.get("EE_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT")
        )

    def ensure_ready(self) -> None:
        if _ee_initialized_for(self.project):
            return
        with _EE_INIT_LOCK:
            if _ee_initialized_for(self.project):
                return
            self._initialize_ee()
            _EE_INIT_STATE.update(ee=sys.modules.get("ee"), project=self.project)

    def _initialize_ee(self) -> None:
        try:
            import ee

            ee.Initialize(**_gee_init_kwargs(self.project))
            return
        except Exception as e:
            if not self.auto_auth:
                raise ProviderError(_gee_error_message(e)) from None
            try:
                import geemap

                geemap.ee_initialize(**_gee_init_kwargs(self.project))
            except Exception as geemap_exc:
                raise ProviderError(_gee_error_message(geemap_exc)) from geemap_exc

    def _to_ee_region_3857(self, spatial: SpatialSpec):
        import ee

        try:
            minx, miny, maxx, maxy = web_mercator_bounds(spatial)
        except SpecError as e:
            raise ProviderError(str(e)) from e
        return ee.Geometry.Rectangle([minx, miny, maxx, maxy], proj=COMMON_CRS, geodesic=False)

    def get_region_3857(self, spatial: SpatialSpec):
        self.ensure_ready()
        return self._to_ee_region_3857(spatial)

    def get_region(self, spatial: SpatialSpec):
        return self.get_region_3857(spatial)

    def build_image(
        self,
        *,
        sensor: SensorSpec,
        temporal: TemporalSpec | None,
        region: Any | None = None,
    ) -> Any:
        """Build an ee.Image from SensorSpec and TemporalSpec."""
        import ee

        temporal_range: tuple[str, str] | None = None
        if temporal is not None:
            temporal.validate()
            if temporal.mode == "range":
                temporal_range = (temporal.start, temporal.end)
            elif temporal.mode == "year":
                y = int(temporal.year)
                temporal_range = (f"{y}-01-01", f"{y + 1}-01-01")
            else:
                raise ProviderError(f"Unknown TemporalSpec mode: {temporal.mode}")

        # No ee.Image(collection) fallback here: EE errors are lazy, so the old
        # except-Exception fallback could never fire for its intended case
        # (single-image assets) and only served to swallow real client-side
        # errors while silently dropping the temporal/cloud filters.
        ic = ee.ImageCollection(sensor.collection)
        if region is not None:
            ic = ic.filterBounds(region)
        if temporal_range is not None:
            ic = ic.filterDate(temporal_range[0], temporal_range[1])
        ic = _filter_clouds(ic, collection=str(sensor.collection), cloudy_pct=sensor.cloudy_pct)
        _raise_if_empty_collection(ic, collection=str(sensor.collection))

        if sensor.composite == "mosaic":
            return _order_collection_for_mosaic(ic).mosaic()
        return ic.median()

    def fetch_array_chw(
        self,
        *,
        image: Any,
        bands: tuple[str, ...],
        spatial: SpatialSpec,
        scale_m: int,
        fill_value: float,
        collection: str | None = None,
    ) -> np.ndarray:
        """Download *spatial*'s common-grid patch as **north-up** CHW float32.

        Resolves band aliases (BLUE/GREEN/RED → B2/B3/B4 for S2, etc.),
        reprojects onto the EPSG:3857 lattice at *scale_m* and clips to the ROI
        region; pixels outside it are filled with ``fill_value``. The download
        itself is :func:`_compute_pixels_chw`, whose grid fixes the row order.
        """
        import ee

        resolved = self.normalize_bands(
            collection=(collection or ""),
            bands=bands,
        )
        proj = ee.Projection(COMMON_CRS).atScale(int(scale_m))
        img = image.select(list(resolved)).reproject(proj).clip(self.get_region(spatial))
        return _compute_pixels_chw(
            img,
            spatial=spatial,
            bands=resolved,
            scale_m=int(scale_m),
            fill_value=float(fill_value),
            collection=collection,
        )

    def normalize_bands(
        self,
        *,
        collection: str,
        bands: tuple[str, ...],
    ) -> tuple[str, ...]:
        return _resolve_band_aliases(collection, tuple(str(b) for b in bands))

    def fetch_sensor_patch_chw(
        self,
        *,
        spatial: SpatialSpec,
        temporal: TemporalSpec | None,
        sensor: SensorSpec,
        to_float_image: bool = False,
    ) -> np.ndarray:
        return fetch_provider_patch_raw(
            self,
            spatial=spatial,
            temporal=temporal,
            sensor=sensor,
            to_float_image=bool(to_float_image),
        )

    def fetch_s1_vvvh_raw_chw(
        self,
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
        arr, _ = self.fetch_s1_vvvh_raw_chw_with_meta(
            spatial=spatial,
            temporal=temporal,
            scale_m=scale_m,
            orbit=orbit,
            use_float_linear=use_float_linear,
            composite=composite,
            fill_value=fill_value,
            require_iw=require_iw,
            relax_iw_on_empty=relax_iw_on_empty,
        )
        return arr

    def fetch_s1_vvvh_raw_chw_with_meta(
        self,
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
        def _fetch(sp: SpatialSpec) -> tuple[np.ndarray, dict[str, Any]]:
            return self._fetch_s1_impl(
                spatial=sp,
                temporal=temporal,
                scale_m=scale_m,
                orbit=orbit,
                use_float_linear=use_float_linear,
                composite=composite,
                fill_value=fill_value,
                require_iw=require_iw,
                relax_iw_on_empty=relax_iw_on_empty,
            )

        def _stitch(res_a: Any, res_b: Any, axis: str) -> tuple[np.ndarray, dict[str, Any]]:
            arr_a, meta_a = res_a
            arr_b, meta_b = res_b
            # Merge tile metas: if either half relaxed the IW filter, the
            # stitched result did too (keeping only tile A's meta hid that).
            meta = dict(meta_a)
            meta["s1_iw_applied"] = bool(meta_a.get("s1_iw_applied", True)) and bool(
                meta_b.get("s1_iw_applied", True)
            )
            meta["s1_iw_relaxed_on_empty"] = bool(
                meta_a.get("s1_iw_relaxed_on_empty", False)
            ) or bool(meta_b.get("s1_iw_relaxed_on_empty", False))
            return _stitch_bbox_split_arrays(arr_a, arr_b, axis), meta

        return _bbox_recursive_fallback(
            spatial=spatial,
            scale_m=scale_m,
            fetch_fn=_fetch,
            stitch_fn=_stitch,
            n_bands=2,
        )

    def _fetch_s1_impl(
        self,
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
        import ee

        temporal.validate()

        region = self.get_region(spatial)
        collection_id = s1_collection_id(use_float_linear)
        base = (
            ee.ImageCollection(collection_id)
            .filterDate(temporal.start, temporal.end)
            .filterBounds(region)
        )
        # Orbit is an explicit user constraint: apply it to the base collection
        # so the IW-relax fallback and the empty-collection diagnostics below
        # respect it too. The default (None) stays unfiltered — mixed passes.
        orbit_n = str(orbit).strip().upper() if orbit is not None else None
        if orbit_n is not None:
            if orbit_n not in ("ASCENDING", "DESCENDING"):
                raise ProviderError(f"Unknown S1 orbit={orbit!r}. Use 'ASCENDING' or 'DESCENDING'.")
            base = base.filter(ee.Filter.eq("orbitProperties_pass", orbit_n))
        col = _build_s1_dualpol_collection(base, require_iw=bool(require_iw))
        iw_relaxed = False
        iw_applied = bool(require_iw)
        n = _collection_size_or_none(col)
        fallback_n: int | None = None
        if n == 0 and bool(require_iw) and bool(relax_iw_on_empty):
            relaxed_col = _build_s1_dualpol_collection(base, require_iw=False)
            fallback_n = _collection_size_or_none(relaxed_col)
            if fallback_n is not None and fallback_n > 0:
                col = relaxed_col
                n = fallback_n
                iw_relaxed = True
                iw_applied = False
        if n == 0:
            counts = {
                "base": _collection_size_or_none(base),
                "iw": _collection_size_or_none(base.filter(ee.Filter.eq("instrumentMode", "IW"))),
                "vv": _collection_size_or_none(
                    base.filter(ee.Filter.eq("instrumentMode", "IW")).filter(
                        ee.Filter.listContains("transmitterReceiverPolarisation", "VV")
                    )
                ),
                "vh": _collection_size_or_none(
                    base.filter(ee.Filter.eq("instrumentMode", "IW"))
                    .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
                    .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
                ),
            }
            if fallback_n is not None:
                counts["vh_no_iw"] = fallback_n
            raise ProviderError(
                _format_s1_empty_collection_message(
                    collection_id=collection_id,
                    temporal=temporal,
                    counts=counts,
                    require_iw=bool(require_iw),
                    relax_iw_on_empty=bool(relax_iw_on_empty),
                )
            )

        comp = str(composite).lower().strip()
        if comp == "median":
            img = col.median()
        elif comp == "mosaic":
            img = _order_collection_for_mosaic(col).mosaic()
        else:
            raise ProviderError(f"Unknown composite='{composite}'. Use 'median' or 'mosaic'.")

        img = img.select(["VV", "VH"]).reproject(crs=COMMON_CRS, scale=int(scale_m))
        arr = _compute_pixels_chw(
            img,
            spatial=spatial,
            bands=("VV", "VH"),
            scale_m=int(scale_m),
            fill_value=float(fill_value),
            collection=collection_id,
        )
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if arr.ndim != 3 or int(arr.shape[0]) != 2:
            raise ProviderError(
                f"Expected S1 VV/VH CHW with C=2, got shape={getattr(arr, 'shape', None)}"
            )
        meta = {
            "s1_iw_requested": bool(require_iw),
            "s1_iw_applied": bool(iw_applied),
            "s1_iw_relaxed_on_empty": bool(iw_relaxed),
            "s1_relax_iw_on_empty": bool(relax_iw_on_empty),
            "s1_orbit_requested": orbit,
            "s1_orbit_applied": orbit_n,
            "s1_collection_used": collection_id,
        }
        return arr, meta

    def fetch_multiframe_collection_raw_tchw(
        self,
        *,
        spatial: SpatialSpec,
        temporal: TemporalSpec,
        collection: str,
        bands: Sequence[str],
        n_frames: int = 8,
        scale_m: int = 10,
        cloudy_pct: int | None = 30,
        composite: str = "median",
        fill_value: float = 0.0,
        bins: Sequence[tuple[str, str]] | None = None,
        backfill: bool = True,
    ) -> np.ndarray:
        if not backfill:
            # Checked once over the whole ROI, before a large ROI is split: a piece
            # may miss a scene that covers the rest of the ROI.
            self._require_images_in_bins(
                spatial=spatial,
                temporal=temporal,
                collection=collection,
                cloudy_pct=cloudy_pct,
                bins=bins
                if bins is not None
                else _split_date_range(temporal.start, temporal.end, max(1, int(n_frames))),
            )

        def _do(sp: SpatialSpec) -> np.ndarray:
            return self._fetch_multiframe_impl(
                spatial=sp,
                temporal=temporal,
                collection=collection,
                bands=bands,
                n_frames=n_frames,
                scale_m=scale_m,
                cloudy_pct=cloudy_pct,
                composite=composite,
                fill_value=fill_value,
                bins=bins,
                backfill=backfill,
            )

        return _fetch_with_bbox_fallback(
            spatial=spatial,
            scale_m=int(scale_m),
            fetch_fn=_do,
            n_bands=len(tuple(bands)),
        )

    def list_acquisitions(
        self,
        *,
        spatial: SpatialSpec,
        temporal: TemporalSpec,
        collection: str,
    ) -> list[Acquisition]:
        import ee

        temporal.validate()
        region = self.get_region(spatial)
        col = (
            ee.ImageCollection(str(collection))
            .filterDate(temporal.start, temporal.end)
            .filterBounds(region)
        )
        cloud_prop = _cloud_property_for_collection(str(collection))
        arrays = [col.aggregate_array("system:time_start"), _coverage_by_day(ee, col, region)]
        if cloud_prop is not None:
            arrays.append(col.aggregate_array(cloud_prop))
        try:
            values = ee.List(arrays).getInfo()
        except Exception as e:
            raise ProviderError(
                f"Failed to list {str(collection)!r} acquisitions over the ROI: {e}"
            ) from e
        clouds = values[2] if cloud_prop is not None else None
        return _acquisitions_by_day(values[0], clouds, values[1])

    def _require_images_in_bins(
        self,
        *,
        spatial: SpatialSpec,
        temporal: TemporalSpec,
        collection: str,
        cloudy_pct: int | None,
        bins: Sequence[tuple[str, str]],
    ) -> None:
        """Raise naming every bin without an image of *collection* over the ROI."""
        import ee

        self.ensure_ready()
        region = self.get_region(spatial)
        col = (
            ee.ImageCollection(str(collection))
            .filterDate(temporal.start, temporal.end)
            .filterBounds(region)
        )
        col = _filter_clouds(col, collection=str(collection), cloudy_pct=cloudy_pct)
        try:
            counts = [
                int(n) for n in ee.List([col.filterDate(a, b).size() for a, b in bins]).getInfo()
            ]
        except Exception as e:
            raise ProviderError(
                f"Failed to query image count for {str(collection)!r} "
                f"over {len(bins)} time bin(s): {e}"
            ) from e
        empty = [b for b, n in zip(bins, counts, strict=True) if n == 0]
        if empty:
            raise ProviderError(
                f"No {str(collection)!r} image over the ROI in {len(empty)} of {len(bins)} "
                f"time bin(s): {', '.join(_describe_bin(a, b) for a, b in empty)}. "
                "These frames are not back-filled from other dates."
            )

    def _fetch_multiframe_impl(
        self,
        *,
        spatial: SpatialSpec,
        temporal: TemporalSpec,
        collection: str,
        bands: Sequence[str],
        n_frames: int = 8,
        scale_m: int = 10,
        cloudy_pct: int | None = 30,
        composite: str = "median",
        fill_value: float = 0.0,
        bins: Sequence[tuple[str, str]] | None = None,
        backfill: bool = True,
    ) -> np.ndarray:
        import ee

        temporal.validate()

        region = self.get_region(spatial)
        resolved_bands = self.normalize_bands(
            collection=str(collection),
            bands=tuple(str(b) for b in bands),
        )
        col_all = (
            ee.ImageCollection(str(collection))
            .filterDate(temporal.start, temporal.end)
            .filterBounds(region)
        )
        col_all = _filter_clouds(col_all, collection=str(collection), cloudy_pct=cloudy_pct)

        # One entry per bin (None = no imagery in that bin) so frame i always
        # corresponds to bin i — consumers (e.g. prithvi's midpoint dates)
        # rely on that alignment. Bin collections are built here, in order.
        if bins is None:
            bins = _split_date_range(temporal.start, temporal.end, max(1, int(n_frames)))
        else:
            bins = tuple((str(a), str(b)) for a, b in bins)
            n_frames = len(bins)
        bin_cols = [col_all.filterDate(start_i, end_i) for start_i, end_i in bins]
        # Whole-window and per-bin image counts in one round trip.
        try:
            counts = [
                int(n) for n in ee.List([col_all.size(), *(c.size() for c in bin_cols)]).getInfo()
            ]
        except Exception as e:
            # A failed count is not an empty bin: substituting the
            # whole-window composite for it would silently change the data.
            raise ProviderError(
                f"Failed to query image count for {str(collection)!r} "
                f"over {len(bins)} time bin(s): {e}"
            ) from e
        if counts[0] == 0 and backfill:
            raise ProviderError(_no_images_found_message(collection=str(collection)))
        bin_has_data = [n > 0 for n in counts[1:]]

        comp = str(composite).lower().strip()
        if comp not in {"median", "mosaic"}:
            raise ProviderError(f"Unknown composite='{composite}'. Use 'median' or 'mosaic'.")

        def _reduce(c: Any) -> Any:
            return c.median() if comp == "median" else _order_collection_for_mosaic(c).mosaic()

        # Clip to the collection's valid data range only when it is known;
        # Landsat SR / signed products keep their native values.
        value_range = (0.0, 10000.0) if "COPERNICUS/S2" in str(collection).upper() else None

        def _sample(col: Any) -> np.ndarray:
            return _sample_image_bands_raw_chw(
                _reduce(col),
                spatial=spatial,
                bands=resolved_bands,
                scale_m=scale_m,
                fill_value=fill_value,
                value_range=value_range,
            )

        # Non-empty bins are sampled concurrently.
        filled_idx = [i for i, has_data in enumerate(bin_has_data) if has_data]
        sampled = fetch_bins_concurrently(
            len(filled_idx), lambda k: _sample(bin_cols[filled_idx[k]])
        )
        binned: list[np.ndarray | None] = [None] * len(bins)
        for i, frame in zip(filled_idx, sampled, strict=True):
            binned[i] = frame

        if not backfill:
            # Frames that must not borrow other dates (declared acquisitions). The
            # ROI as a whole has imagery in every bin (_require_images_in_bins); a
            # piece of a split ROI without that day's scene keeps no-data pixels,
            # as a composite does outside its scene footprint.
            shape = next((f.shape for f in binned if f is not None), None)
            if shape is None:
                h, w = common_grid(spatial, scale_m=float(scale_m)).shape
                shape = (len(tuple(resolved_bands)), h, w)
            nodata = np.full(shape, float(fill_value), dtype=np.float32)
            return np.stack([f if f is not None else nodata for f in binned], axis=0)

        # The whole-window composite only stands in for empty bins, so it is sampled
        # only when one is empty — on its own, after the bins, so it never competes
        # with them for the project's request concurrency. If it fails, empty bins
        # back-fill from the nearest non-empty bin below instead.
        fallback_frame = None
        if len(filled_idx) < len(bins):
            try:
                fallback_frame = _sample(col_all)
            except Exception:
                fallback_frame = None

        filled = [f is not None for f in binned]
        if not any(filled):
            if fallback_frame is None:
                raise ProviderError(_no_images_found_message(collection=str(collection)))
            frames = [fallback_frame.copy() for _ in binned]
        else:
            frames = []
            for i, f in enumerate(binned):
                if f is not None:
                    frames.append(f)
                elif fallback_frame is not None:
                    frames.append(fallback_frame.copy())
                else:
                    # No whole-window fallback available: back-fill from the
                    # nearest non-empty bin to keep bin alignment.
                    j = min(
                        (k for k, ok in enumerate(filled) if ok),
                        key=lambda k: abs(k - i),
                    )
                    frames.append(np.copy(binned[j]))  # type: ignore[arg-type]

        t = max(1, int(n_frames))
        if len(frames) < t:
            frames.extend([frames[-1].copy() for _ in range(t - len(frames))])
        elif len(frames) > t:
            frames = frames[:t]

        arr = np.stack(frames, axis=0).astype(np.float32)
        if arr.ndim != 4:
            raise ProviderError(f"Expected TCHW array, got shape={getattr(arr, 'shape', None)}")
        if int(arr.shape[1]) != len(tuple(resolved_bands)):
            raise ProviderError(
                f"Time series channel mismatch: got C={int(arr.shape[1])}, expected C={len(tuple(resolved_bands))}"
            )
        return arr

    def fetch_collection_patch_all_bands_chw(
        self,
        *,
        spatial: SpatialSpec,
        temporal: TemporalSpec | None,
        collection: str,
        scale_m: int = 10,
        fill_value: float = 0.0,
        composite: str = "median",
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        def _fetch(sp: SpatialSpec) -> tuple[np.ndarray, tuple[str, ...]]:
            return self._fetch_all_bands_impl(
                spatial=sp,
                temporal=temporal,
                collection=collection,
                scale_m=scale_m,
                fill_value=fill_value,
                composite=composite,
            )

        def _stitch(res_a: Any, res_b: Any, axis: str) -> tuple[np.ndarray, tuple[str, ...]]:
            arr_a, names_a = res_a
            arr_b, names_b = res_b
            if tuple(names_a) != tuple(names_b):
                raise ModelError("Band names mismatch while stitching all-band bbox tiles.")
            return _stitch_bbox_split_arrays(arr_a, arr_b, axis), tuple(names_a)

        return _bbox_recursive_fallback(
            spatial=spatial,
            scale_m=scale_m,
            fetch_fn=_fetch,
            stitch_fn=_stitch,
        )

    def _fetch_all_bands_impl(
        self,
        *,
        spatial: SpatialSpec,
        temporal: TemporalSpec | None,
        collection: str,
        scale_m: int = 10,
        fill_value: float = 0.0,
        composite: str = "median",
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        import ee

        region = self.get_region(spatial)

        temporal_range: tuple[str, str] | None = None
        if temporal is not None:
            temporal.validate()
            if temporal.mode == "range":
                temporal_range = (temporal.start, temporal.end)
            elif temporal.mode == "year":
                y = int(temporal.year)
                temporal_range = (f"{y}-01-01", f"{y + 1}-01-01")
            else:
                raise ProviderError(f"Unknown TemporalSpec mode: {temporal.mode}")

        col = ee.ImageCollection(str(collection))
        col = col.filterBounds(region)
        if temporal_range is not None:
            col = col.filterDate(temporal_range[0], temporal_range[1])
        _raise_if_empty_collection(col, collection=str(collection))

        comp = str(composite).lower().strip()
        if comp == "median":
            img = col.median()
        elif comp == "mosaic":
            img = _order_collection_for_mosaic(col).mosaic()
        else:
            raise ProviderError(f"Unknown composite='{composite}'. Use 'median' or 'mosaic'.")

        img = img.reproject(crs=COMMON_CRS, scale=int(scale_m)).clip(region)
        band_names_raw = img.bandNames().getInfo()
        band_names = tuple(str(b) for b in (band_names_raw or []))
        if not band_names:
            raise ProviderError(f"No bands found for collection={collection!r}.")

        arr = _compute_pixels_chw(
            img,
            spatial=spatial,
            bands=band_names,
            scale_m=int(scale_m),
            fill_value=float(fill_value),
            collection=str(collection),
        )
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return arr, band_names
