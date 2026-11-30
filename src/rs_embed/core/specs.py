from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal

from .errors import SpecError
from .products import PRODUCTS, collection_for_product, get_product, product_for_collection


@dataclass(frozen=True)
class BBox:
    """Axis-aligned geographic bounding box in EPSG:4326.

    Attributes
    ----------
    minlon : float
        Western longitude bound.
    minlat : float
        Southern latitude bound.
    maxlon : float
        Eastern longitude bound.
    maxlat : float
        Northern latitude bound.
    crs : str
        Coordinate reference system. Must currently be ``"EPSG:4326"``.
    """

    minlon: float
    minlat: float
    maxlon: float
    maxlat: float
    crs: str = "EPSG:4326"

    def validate(self) -> None:
        """Validate bbox bounds and CRS.

        Raises
        ------
        SpecError
            If CRS is unsupported or bounds are not strictly increasing.
        """
        if self.crs != "EPSG:4326":
            raise SpecError("BBox currently must be EPSG:4326 (v0.1).")
        if not (-180.0 <= self.minlon < self.maxlon <= 180.0):
            raise SpecError(
                "Invalid bbox bounds: longitudes must be in [-180, 180] with minlon < maxlon; "
                f"got minlon={self.minlon}, maxlon={self.maxlon}."
            )
        if not (-90.0 <= self.minlat < self.maxlat <= 90.0):
            raise SpecError(
                "Invalid bbox bounds: latitudes must be in [-90, 90] with minlat < maxlat; "
                f"got minlat={self.minlat}, maxlat={self.maxlat}."
            )


@dataclass(frozen=True)
class PointBuffer:
    """Point-centered spatial request with radius in meters.

    Attributes
    ----------
    lon : float
        Center longitude.
    lat : float
        Center latitude.
    buffer_m : float
        Buffer radius in meters.
    crs : str
        Coordinate reference system. Must currently be ``"EPSG:4326"``.
    """

    lon: float
    lat: float
    buffer_m: float
    crs: str = "EPSG:4326"

    def validate(self) -> None:
        """Validate point-buffer parameters.

        Raises
        ------
        SpecError
            If CRS is unsupported or ``buffer_m`` is not positive.
        """
        if self.crs != "EPSG:4326":
            raise SpecError("PointBuffer currently must be EPSG:4326 (v0.1).")
        if self.buffer_m <= 0:
            raise SpecError("buffer_m must be positive.")


SpatialSpec = BBox | PointBuffer


@dataclass(frozen=True)
class TemporalSpec:
    """Temporal request for annual or date-range model inputs.

    Attributes
    ----------
    mode : {"year", "range"}
        Interpretation mode for the remaining fields.
    year : int or None
        Year value used when ``mode="year"``.
    start : str or None
        ISO date string (``YYYY-MM-DD``) for range start.
    end : str or None
        ISO date string (``YYYY-MM-DD``) for range end.
    dates : tuple[str, ...] or None
        Per-frame acquisition dates (ISO, strictly increasing, inside
        ``[start, end)``), one per frame of a time series in frame order.
        Only valid with ``mode="range"``; build it with :meth:`at`.
    """

    mode: Literal["year", "range"]
    year: int | None = None
    start: str | None = None
    end: str | None = None
    dates: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        # One canonical form however the dates are given: a hashable tuple
        # (batches group items by TemporalSpec) of 'YYYY-MM-DD' strings, the
        # form every model's time encoding parses.
        if self.dates is not None:
            object.__setattr__(self, "dates", _normalize_frame_dates(self.dates))

    if TYPE_CHECKING:
        # Runtime constructor is ``_year_spec``, attached below the class: a
        # method defined here would become the ``year`` field's default.
        @staticmethod
        def year(y: int) -> TemporalSpec: ...

    @staticmethod
    def range(start: str, end: str) -> TemporalSpec:
        """Build a range-mode temporal spec.

        Parameters
        ----------
        start : str
            Start date (``YYYY-MM-DD``).
        end : str
            End date (``YYYY-MM-DD``).

        Returns
        -------
        TemporalSpec
            Temporal spec with ``mode="range"``.
        """
        return TemporalSpec(mode="range", start=start, end=end)

    @staticmethod
    def at(*dates: str | date) -> TemporalSpec:
        """Build a range spec from per-frame acquisition dates.

        Declares *when each frame was acquired*, for imagery whose frames are
        individual acquisitions (e.g. a stack of cloud-free scenes). Models
        that encode time then use these dates instead of dates inferred from
        a window. The window is ``[first date, last date + 1 day)``.

        Parameters
        ----------
        *dates : str or datetime.date
            One date per frame, in frame order, strictly increasing. ISO
            strings (``YYYY-MM-DD``), ``date``/``datetime`` objects, or a
            single list/tuple of them.

        Returns
        -------
        TemporalSpec
            Temporal spec with ``mode="range"`` and ``dates`` set.

        Raises
        ------
        SpecError
            If no date is given, a date is not ISO, or dates do not strictly
            increase.

        Examples
        --------
        >>> TemporalSpec.at("2022-04-03", "2022-04-13", "2022-07-22")
        """
        if len(dates) == 1 and isinstance(dates[0], (list, tuple)):
            dates = tuple(dates[0])
        if not dates:
            raise SpecError("TemporalSpec.at requires at least one date.")
        iso = _normalize_frame_dates(dates)
        first = date.fromisoformat(iso[0])
        end = date.fromisoformat(iso[-1]) + timedelta(days=1)
        _validate_frame_dates(iso, first, end)
        return TemporalSpec(mode="range", start=iso[0], end=end.isoformat(), dates=iso)

    def validate(self) -> None:
        """Validate temporal fields according to ``mode``.

        Raises
        ------
        SpecError
            If required fields are missing or date/year values are invalid.
        """
        if self.dates is not None and self.mode != "range":
            raise SpecError(
                "TemporalSpec.dates requires mode='range'; build it with TemporalSpec.at(...)."
            )
        if self.mode == "year":
            if self.year is None:
                raise SpecError("TemporalSpec.year requires year.")
            try:
                y = int(self.year)
            except Exception as e:
                raise SpecError("TemporalSpec.year requires an integer year.") from e
            if y < 1 or y > 9999:
                raise SpecError("TemporalSpec.year must be in [1, 9999].")
        elif self.mode == "range":
            if not self.start or not self.end:
                raise SpecError("TemporalSpec.range requires start and end.")
            try:
                start_d = date.fromisoformat(str(self.start))
                end_d = date.fromisoformat(str(self.end))
            except Exception as e:
                raise SpecError("TemporalSpec.range expects ISO dates 'YYYY-MM-DD'.") from e
            if start_d >= end_d:
                raise SpecError("TemporalSpec.range requires start < end.")
            if self.dates is not None:
                _validate_frame_dates(self.dates, start_d, end_d)
        else:
            raise SpecError(f"Unknown TemporalSpec mode: {self.mode}")


def _parse_frame_date(value: str | date) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    try:
        return date.fromisoformat(text)
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(text).date()
    except ValueError as e:
        raise SpecError(f"TemporalSpec dates must be ISO dates 'YYYY-MM-DD', got {value!r}.") from e


def _normalize_frame_dates(dates: Any) -> tuple[str, ...]:
    if isinstance(dates, (str, bytes, date)):
        raise SpecError(
            f"TemporalSpec.dates must be a sequence of dates, one per frame, got {dates!r}; "
            "build it with TemporalSpec.at(...)."
        )
    try:
        items = tuple(dates)
    except TypeError as e:
        raise SpecError(
            f"TemporalSpec.dates must be a sequence of dates, one per frame, got {dates!r}."
        ) from e
    return tuple(_parse_frame_date(d).isoformat() for d in items)


def _validate_frame_dates(dates: tuple[str, ...], start: date, end: date) -> None:
    if len(dates) == 0:
        raise SpecError("TemporalSpec.dates must not be empty.")
    parsed = [_parse_frame_date(d) for d in dates]
    for prev, cur in zip(parsed, parsed[1:], strict=False):
        if cur <= prev:
            raise SpecError(
                "TemporalSpec dates must strictly increase (one date per frame, in "
                f"frame order); got {prev.isoformat()} then {cur.isoformat()}."
            )
    if parsed[0] < start or parsed[-1] >= end:
        raise SpecError(
            f"TemporalSpec.dates must lie inside [start, end) = [{start}, {end}); "
            f"got {parsed[0].isoformat()}..{parsed[-1].isoformat()}."
        )


def _year_spec(y: int) -> TemporalSpec:
    """Build a year-mode temporal spec.

    Parameters
    ----------
    y : int
        Calendar year.

    Returns
    -------
    TemporalSpec
        Temporal spec with ``mode="year"``.
    """
    return TemporalSpec(mode="year", year=y)


_year_spec.__name__ = "year"
_year_spec.__qualname__ = "TemporalSpec.year"
TemporalSpec.year = staticmethod(_year_spec)  # type: ignore[assignment,method-assign]


@dataclass(frozen=True)
class SensorSpec:
    """Sensor/source definition for on-the-fly provider fetching.

    Attributes
    ----------
    collection : str
        Provider collection identifier.
    bands : tuple[str, ...]
        Band names and order expected by the model.
    scale_m : int
        Pixel scale in meters.
    cloudy_pct : int
        Cloud threshold used by cloud-aware providers.
    fill_value : float
        Fill value used for missing data.
    composite : {"median", "mosaic"}
        Compositing strategy for multi-image windows.
    modality : str or None
        Optional model-facing modality selector (for example ``"s1"`` or
        ``"s2"``) when a model exposes multiple input branches.
    orbit : str or None
        Optional orbit/pass filter for sensors that support it.
    use_float_linear : bool
        Whether the provider path should use linear-scale floating-point
        values when a sensor family offers both linear and dB products.
    s1_require_iw : bool
        Whether Sentinel-1 provider fetch should prefer IW scenes only.
    s1_relax_iw_on_empty : bool
        When ``s1_require_iw`` is enabled and no S1 imagery is found, allow a
        fallback fetch without the IW filter.
    check_input : bool
        If ``True``, run input diagnostics.
    check_raise : bool
        If ``True``, raise on failed diagnostics.
    check_save_dir : str or None
        Optional directory to persist diagnostics artifacts.
    """

    collection: str
    bands: tuple[str, ...]
    scale_m: int = 10
    cloudy_pct: int = 30
    fill_value: float = 0.0
    composite: Literal["median", "mosaic"] = "median"
    modality: str | None = None
    orbit: str | None = None
    use_float_linear: bool = True
    s1_require_iw: bool = True
    s1_relax_iw_on_empty: bool = True

    # Optional: on-the-fly input inspection for GEE downloads.
    # If enabled, embedders can attach a compact stats report into Embedding.meta
    # (and optionally raise if issues are detected).
    check_input: bool = False
    check_raise: bool = True
    check_save_dir: str | None = None


@dataclass(frozen=True)
class FetchSpec:
    """Lightweight fetch-policy override for model-default sensors.

    Attributes
    ----------
    scale_m : int or None
        Optional pixel scale override in meters.
    cloudy_pct : int or None
        Optional cloud threshold override.
    fill_value : float or None
        Optional fill-value override for missing data.
    composite : {"median", "mosaic"} or None
        Optional compositing strategy override.
    product : str or None
        Optional product to fetch instead of the model's own (e.g.
        ``"s2_l2a"``, ``"s2_l1c"``; see :mod:`rs_embed.core.products`). The
        model's bands are kept; a product of another sensor family is refused.
    """

    scale_m: int | None = None
    cloudy_pct: int | None = None
    fill_value: float | None = None
    composite: Literal["median", "mosaic"] | None = None
    product: str | None = None


# ── Model input contract ──────────────────────────────────────────


@dataclass(frozen=True)
class ModelInputSpec:
    """Declarative input contract for on-the-fly embedder models.

    When set as a class attribute on an ``EmbedderBase`` subclass, the base
    class ``fetch_input()`` implementation reads this spec and performs
    generic provider fetching automatically.  Models with custom fetch logic
    (fallback chains, multi-sensor routing) can still override
    ``fetch_input()`` directly.

    ``fetch_input()`` always returns raw provider values (DN / native units).
    Normalization to model input range is the embedder's responsibility and
    must be applied in ``get_embedding()``.

    Declare a spec with :meth:`from_product` (``ModelInputSpec.from_product(
    "s2_l2a", bands=...)``) so the collection comes from the product registry
    (:mod:`rs_embed.core.products`); :attr:`product` reads it back.

    Attributes
    ----------
    collection : str
        Provider collection identifier (e.g. ``"COPERNICUS/S2_SR_HARMONIZED"``).
    bands : tuple[str, ...]
        Band names in the order the model expects.
    scale_m : int
        Pixel scale in meters.
    cloudy_pct : int
        Cloud threshold for cloud-aware providers.
    composite : {"median", "mosaic"}
        Temporal compositing strategy.
    fill_value : float
        Fill value for missing data.
    temporal_mode : {"single", "multi"}
        Whether the model expects a single composite or a multi-frame time
        series.
    n_frames : int or None
        Number of temporal frames when ``temporal_mode="multi"``.
    image_size : int or None
        Target spatial size for resize (``None`` = no resize at this layer).
    expected_channels : int or None
        Expected channel count for validation (``None`` = skip check).
    accepts : tuple[str, ...]
        Other products of the same sensor family the model also takes, with a
        :class:`~rs_embed.core.products.ProductShiftWarning` (e.g. L2A input
        for a model trained on L1C). Needs a registered :attr:`product`.
    """

    collection: str
    bands: tuple[str, ...]
    scale_m: int = 10
    cloudy_pct: int = 30
    composite: Literal["median", "mosaic"] = "median"
    fill_value: float = 0.0
    temporal_mode: Literal["single", "multi"] = "single"
    n_frames: int | None = None
    image_size: int | None = None
    expected_channels: int | None = None
    accepts: tuple[str, ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        names = (self.accepts,) if isinstance(self.accepts, str) else tuple(self.accepts)
        if not names:
            object.__setattr__(self, "accepts", ())
            return
        own = product_for_collection(self.collection)
        if own is None:
            raise SpecError(
                f"ModelInputSpec.accepts needs a registered product, but collection "
                f"{self.collection!r} is not one."
            )
        accepts = tuple(dict.fromkeys(get_product(name).id for name in names))
        other = [a for a in accepts if PRODUCTS[a].family != own.family]
        if other:
            raise SpecError(
                f"ModelInputSpec.accepts lists {other}, which are not in the {own.family} "
                f"family of {own.id!r}."
            )
        object.__setattr__(self, "accepts", accepts)

    @property
    def product(self) -> str | None:
        """The registered product the model takes as input (e.g. ``"s2_l2a"``).

        Derived from :attr:`collection`; ``None`` for a collection the product
        registry does not know.
        """
        found = product_for_collection(self.collection)
        return found.id if found is not None else None

    @classmethod
    def from_product(cls, product: str, *, bands: tuple[str, ...], **kwargs: Any) -> ModelInputSpec:
        """Build a spec for a registered product; its collection comes from the registry."""
        return cls(collection=collection_for_product(product), bands=tuple(bands), **kwargs)

    def describe_inputs(self) -> dict[str, Any]:
        """The product, accepted products, collection and bands, for ``describe()``."""
        return {
            "product": self.product,
            "accepts": list(self.accepts),
            "collection": self.collection,
            "bands": list(self.bands),
        }

    def to_sensor_spec(self) -> SensorSpec:
        """Derive a ``SensorSpec`` from this input contract.

        Returns
        -------
        SensorSpec
            Sensor specification with fields populated from this spec.
        """
        return SensorSpec(
            collection=self.collection,
            bands=self.bands,
            scale_m=self.scale_m,
            cloudy_pct=self.cloudy_pct,
            composite=self.composite,
            fill_value=self.fill_value,
        )


@dataclass(frozen=True)
class OutputSpec:
    """Embedding output layout and post-processing policy.

    Attributes
    ----------
    mode : {"grid", "pooled"}
        Output representation mode.
    pooling : {"mean", "max"}
        Pooling reducer for pooled output mode.
    grid_orientation : {"north_up", "native"}
        Orientation policy for grid outputs.
    """

    mode: Literal["grid", "pooled"]
    pooling: Literal["mean", "max"] = "mean"
    # Grid orientation policy:
    # - north_up: normalize y-axis to north->south when metadata permits.
    # - native: keep model/provider native orientation.
    grid_orientation: Literal["north_up", "native"] = "north_up"

    def __post_init__(self) -> None:
        # Validate at construction so an invalid mode/pooling can never reach
        # an embedder: several pooling implementations dispatch with a plain
        # if/else, where an unvalidated typo would silently produce a wrong
        # (mean-pooled) result instead of an error.
        if self.mode not in ("grid", "pooled"):
            raise SpecError(f"Unknown output mode: {self.mode!r} (expected 'grid' or 'pooled').")
        if self.pooling not in ("mean", "max"):
            raise SpecError(f"Unknown pooling: {self.pooling!r} (expected 'mean' or 'max').")
        if self.grid_orientation not in ("north_up", "native"):
            raise SpecError(
                f"Unknown grid_orientation: {self.grid_orientation!r} "
                "(expected 'north_up' or 'native')."
            )

    @staticmethod
    def grid(
        *,
        grid_orientation: Literal["north_up", "native"] = "north_up",
        **kwargs: object,
    ) -> OutputSpec:
        """Build a grid-output specification.

        Parameters
        ----------
        grid_orientation : {"north_up", "native"}
            Orientation policy for returned grid embeddings.

        Returns
        -------
        OutputSpec
            Output specification with ``mode="grid"``.
        """
        if "scale_m" in kwargs:
            raise SpecError(
                "OutputSpec.scale_m is no longer supported. "
                "Use fetch=FetchSpec(scale_m=...) to control sampling resolution."
            )
        if kwargs:
            bad = ", ".join(sorted(str(k) for k in kwargs))
            raise SpecError(f"Unexpected OutputSpec.grid() keyword(s): {bad}")
        return OutputSpec(mode="grid", grid_orientation=grid_orientation)

    @staticmethod
    def pooled(
        pooling: Literal["mean", "max"] = "mean",
        **kwargs: object,
    ) -> OutputSpec:
        """Build a pooled-output specification.

        Parameters
        ----------
        pooling : {"mean", "max"}
            Pooling reducer.

        Returns
        -------
        OutputSpec
            Output specification with ``mode="pooled"``.
        """
        if "scale_m" in kwargs:
            raise SpecError(
                "OutputSpec.scale_m is no longer supported. "
                "Use fetch=FetchSpec(scale_m=...) to control sampling resolution."
            )
        if kwargs:
            bad = ", ".join(sorted(str(k) for k in kwargs))
            raise SpecError(f"Unexpected OutputSpec.pooled() keyword(s): {bad}")
        return OutputSpec(mode="pooled", pooling=pooling, grid_orientation="north_up")


@dataclass(frozen=True)
class InputPrepSpec:
    """Policy controlling API-side preprocessing for large on-the-fly inputs.

    Attributes
    ----------
    mode : {"auto", "resize", "tile"}
        Preprocessing strategy. Defaults to ``"tile"`` — the same default the
        package applies when ``input_prep`` is unset — so
        ``InputPrepSpec(tile_size=...)`` configures tiling as written instead
        of silently resolving to a different mode.
    tile_size : int or None
        Tile edge length for tile-based modes. An input that fits one tile
        (after snapping) is not tiled: it is passed to the model whole, as in
        ``"resize"`` mode, so ``tile_size`` does not set its working size.
    tile_stride : int or None
        Tile stride for tile-based modes.
    max_tiles : int
        Soft tile-count threshold. In ``tile`` mode, requests above this still
        run but emit a warning (the request may be slow / memory-heavy). In
        ``auto`` mode this is the switch above which tiling is skipped in favor
        of a plain resize. Defaults to 64 (an 8x8 grid).
    max_tiles_hard : int
        Hard safety ceiling for ``tile`` mode. Requests producing more than this
        many tiles raise instead of running, guarding against runaway-area
        mistakes. Clamped to be ``>= max_tiles``. Defaults to 1024.
    pad_edges : bool
        If ``True``, pad boundary tiles to preserve shape.
    tile_snap_frac : float
        Snap-to-tile threshold in ``[0, 0.5]``. When a tiled axis exceeds a
        multiple of ``tile_size`` by no more than ``tile_snap_frac * tile_size``
        pixels, that small overhang is dropped by downscaling the axis to the
        multiple, so the axis tiles cleanly instead of spawning a near-fully
        overlapping shifted edge tile (which duplicates cells in the stitched
        grid). ``0`` disables snapping. Defaults to ``0.1`` — only the most
        degenerate cases (avoided overlap >= 90%) snap, capping the worst-case
        axis squeeze at ~9%. The snap only applies when the input still needs
        more than one tile afterwards; an input it would reduce to a single
        tile is passed whole and unsnapped.
    """

    mode: Literal["auto", "resize", "tile"] = "tile"
    tile_size: int | None = None
    tile_stride: int | None = None
    max_tiles: int = 64
    max_tiles_hard: int = 1024
    pad_edges: bool = True
    tile_snap_frac: float = 0.1

    @staticmethod
    def auto(
        *,
        tile_size: int | None = None,
        tile_stride: int | None = None,
        max_tiles: int = 64,
        max_tiles_hard: int = 1024,
        pad_edges: bool = True,
        tile_snap_frac: float = 0.1,
    ) -> InputPrepSpec:
        """Build an adaptive preprocessing policy.

        Parameters
        ----------
        tile_size : int or None
            Optional tile edge length.
        tile_stride : int or None
            Optional tile stride.
        max_tiles : int
            Soft tile-count threshold above which auto skips tiling.
        max_tiles_hard : int
            Hard ceiling carried through to ``tile`` mode.
        pad_edges : bool
            If ``True``, pad edge tiles.

        Returns
        -------
        InputPrepSpec
            Spec with ``mode="auto"``.
        """
        return InputPrepSpec(
            mode="auto",
            tile_size=tile_size,
            tile_stride=tile_stride,
            max_tiles=max_tiles,
            max_tiles_hard=max_tiles_hard,
            pad_edges=pad_edges,
            tile_snap_frac=tile_snap_frac,
        )

    @staticmethod
    def resize() -> InputPrepSpec:
        """Build a resize-only preprocessing policy.

        Returns
        -------
        InputPrepSpec
            Spec with ``mode="resize"``.
        """
        return InputPrepSpec(mode="resize")

    @staticmethod
    def tile(
        *,
        tile_size: int | None = None,
        tile_stride: int | None = None,
        max_tiles: int = 64,
        max_tiles_hard: int = 1024,
        pad_edges: bool = True,
        tile_snap_frac: float = 0.1,
    ) -> InputPrepSpec:
        """Build a tile-based preprocessing policy.

        Parameters
        ----------
        tile_size : int or None
            Optional tile edge length.
        tile_stride : int or None
            Optional tile stride.
        max_tiles : int
            Soft tile-count threshold; requests above it still run but warn.
        max_tiles_hard : int
            Hard ceiling; requests above it raise instead of running.
        pad_edges : bool
            If ``True``, pad edge tiles.

        Returns
        -------
        InputPrepSpec
            Spec with ``mode="tile"``.
        """
        return InputPrepSpec(
            mode="tile",
            tile_size=tile_size,
            tile_stride=tile_stride,
            max_tiles=max_tiles,
            max_tiles_hard=max_tiles_hard,
            pad_edges=pad_edges,
            tile_snap_frac=tile_snap_frac,
        )
