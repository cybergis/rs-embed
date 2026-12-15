"""STAC provider: cloud-optimised imagery via ``pystac-client`` + ``odc-stac``.

An alternative to :mod:`rs_embed.providers.gee` that needs no Earth Engine
account. It searches a STAC API, loads the matching COGs with
:func:`odc.stac.load` straight onto the package's common grid (EPSG:3857 at
``scale_m``, see :mod:`rs_embed.tools.projection`) and reduces them to the
``(C, H, W)`` / ``(T, C, H, W)`` arrays the embedders expect.

Built-in sources
----------------
``sentinel-2-l2a`` / ``sentinel-2-l1c``
    Element 84 Earth Search (``https://earth-search.aws.element84.com/v1``),
    COGs in the public ``sentinel-cogs`` bucket (anonymous read).
``HLSS30_2.0`` / ``HLSL30_2.0``
    NASA CMR-STAC ``LPCLOUD`` (``https://cmr.earthdata.nasa.gov/stac/LPCLOUD``).
    Data sit behind Earthdata Login: configure ``~/.netrc`` (``urs.earthdata.nasa.gov``).

The model default collection ids (``COPERNICUS/S2_SR_HARMONIZED`` ...) are mapped to the
equivalent STAC source, so ``backend="stac"`` works for every model that fetches Sentinel-2.

Radiometric parity with GEE
---------------------------
GEE's ``*_HARMONIZED`` collections subtract 1000 DN from products processed with baseline
>= 04.00 so all years share one scale. Earth Search v1 items already carry that shift in the
stored COGs and say so with ``earthsearch:boa_offset_applied: true``. This holds even though the
asset's ``raster:bands`` still lists ``offset: -0.1``, which must NOT be applied again (checked
on water pixels: NIR median ~120 DN for baseline 03.00 and 05.00 alike). The provider subtracts
1000 DN (clamped at 0) only from items of baseline >= 04.00 that are not flagged as already
shifted, as other catalogues (for example Planetary Computer) store the raw ESA values.
Scene-level cloud filtering uses ``eo:cloud_cover`` like ``CLOUDY_PIXEL_PERCENTAGE``; no
pixel mask is applied, as on the GEE path.

Optional dependencies: ``pip install rs-embed[stac]``.
"""

from __future__ import annotations

import os
import warnings
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np

from ..core.errors import ProviderError, SpecError
from ..core.specs import SensorSpec, SpatialSpec, TemporalSpec
from ..tools.projection import COMMON_CRS, CommonGrid, common_grid, web_mercator_bounds
from ..tools.temporal import split_date_range
from .base import Acquisition, ProviderBase
from .gee_utils import resolve_band_aliases

EARTH_SEARCH_URL = "https://earth-search.aws.element84.com/v1"
CMR_STAC_LPCLOUD_URL = "https://cmr.earthdata.nasa.gov/stac/LPCLOUD"

# The GEE collection every Sentinel-2 alias table is keyed on; band aliases
# (BLUE, B02, ...) resolve to canonical ``B2`` style names through it.
_S2_ALIAS_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"

_S2_ASSETS: Mapping[str, str] = {
    "B1": "coastal",
    "B2": "blue",
    "B3": "green",
    "B4": "red",
    "B5": "rededge1",
    "B6": "rededge2",
    "B7": "rededge3",
    "B8": "nir",
    "B8A": "nir08",
    "B9": "nir09",
    "B10": "cirrus",
    "B11": "swir16",
    "B12": "swir22",
}
_S2_L2A_ASSETS = {k: v for k, v in _S2_ASSETS.items() if k != "B10"}

# HLS S30 shares Sentinel-2 band numbering with zero-padded asset keys.
_HLS_S30_ASSETS: Mapping[str, str] = {
    **{f"B{i}": f"B{i:02d}" for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)},
    "B8A": "B8A",
}


@dataclass(frozen=True)
class StacSource:
    """How one STAC collection maps onto the package's band and unit conventions.

    Attributes
    ----------
    collection : str
        STAC collection id.
    catalog_url : str
        STAC API root serving the collection.
    assets : Mapping[str, str]
        Canonical (GEE-style) band name -> STAC asset key. A band not listed is
        used as an asset key as given.
    nodata : float or None
        Raw value marking missing pixels.
    dtype : str
        Raw pixel dtype.
    cloud_property : str or None
        Item property holding scene cloud cover in percent.
    harmonize_s2_boa : bool
        Subtract the processing-baseline >= 04.00 offset (1000 DN) from items that
        still carry it, reproducing the ``*_HARMONIZED`` GEE collections.
    value_range : tuple[float, float] or None
        Valid range clipped to on multi-frame fetches (as on the GEE path).
    earthdata : bool
        Reading needs Earthdata Login (netrc) credentials.
    requester_pays : bool
        The bucket is requester-pays: reading needs AWS credentials and bills the reader.
    """

    collection: str
    catalog_url: str
    assets: Mapping[str, str]
    nodata: float | None = 0.0
    dtype: str = "uint16"
    cloud_property: str | None = "eo:cloud_cover"
    harmonize_s2_boa: bool = False
    value_range: tuple[float, float] | None = None
    earthdata: bool = False
    requester_pays: bool = False
    default_bands: tuple[str, ...] = field(default=())

    def asset_for(self, band: str) -> str:
        return self.assets.get(band, band)


_SOURCES: dict[str, StacSource] = {
    s.collection.lower(): s
    for s in (
        StacSource(
            "sentinel-2-l2a",
            EARTH_SEARCH_URL,
            _S2_L2A_ASSETS,
            harmonize_s2_boa=True,
            value_range=(0.0, 10000.0),
            default_bands=tuple(_S2_L2A_ASSETS),
        ),
        StacSource(
            "sentinel-2-l1c",
            EARTH_SEARCH_URL,
            _S2_ASSETS,
            harmonize_s2_boa=True,
            value_range=(0.0, 10000.0),
            requester_pays=True,  # JP2 in s3://sentinel-s2-l1c
            default_bands=tuple(_S2_ASSETS),
        ),
        StacSource(
            "HLSS30_2.0",
            CMR_STAC_LPCLOUD_URL,
            _HLS_S30_ASSETS,
            nodata=-9999.0,
            dtype="int16",
            value_range=(0.0, 10000.0),
            earthdata=True,
            default_bands=tuple(_HLS_S30_ASSETS),
        ),
        StacSource(
            "HLSL30_2.0",
            CMR_STAC_LPCLOUD_URL,
            {},
            nodata=-9999.0,
            dtype="int16",
            value_range=(0.0, 10000.0),
            earthdata=True,
        ),
    )
}

# GEE collection ids (the models' defaults) -> the STAC source serving the same product.
_GEE_TO_STAC: Mapping[str, str] = {
    "COPERNICUS/S2_SR_HARMONIZED": "sentinel-2-l2a",
    "COPERNICUS/S2_HARMONIZED": "sentinel-2-l1c",
}


def _have_aws_credentials() -> bool:
    if os.environ.get("AWS_ACCESS_KEY_ID") or os.environ.get("AWS_WEB_IDENTITY_TOKEN_FILE"):
        return True
    try:
        import boto3

        return boto3.Session().get_credentials() is not None
    except Exception:
        return False


def list_sources() -> tuple[str, ...]:
    """STAC collection ids this provider knows how to read."""
    return tuple(sorted(s.collection for s in _SOURCES.values()))


def resolve_source(collection: str) -> StacSource:
    """The :class:`StacSource` for a STAC or GEE collection id.

    Raises
    ------
    ProviderError
        If the collection is not served by this provider.
    """
    key = str(collection or "").strip()
    mapped = _GEE_TO_STAC.get(key.upper(), key)
    src = _SOURCES.get(mapped.lower())
    if src is None:
        raise ProviderError(
            f"STAC provider has no source for collection {collection!r}. "
            f"Supported: {', '.join(list_sources())} "
            f"(and GEE ids {', '.join(sorted(_GEE_TO_STAC))}). "
            "Sentinel-1 and Landsat need requester-pays buckets and are not supported yet."
        )
    return src


@dataclass
class _StacImage:
    """What :meth:`StacProvider.build_image` returns: the items to composite, not pixels."""

    source: StacSource
    items: list[Any]
    composite: str = "median"


def _item_datetime(item: Any) -> datetime:
    dt = item.datetime
    if dt is None:
        props = item.properties
        raw = props.get("start_datetime") or props.get("datetime")
        if not raw:
            raise ProviderError(f"STAC item {item.id!r} has no datetime.")
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def _temporal_window(temporal: TemporalSpec | None) -> tuple[str, str] | None:
    if temporal is None:
        return None
    temporal.validate()
    if temporal.mode == "range":
        return str(temporal.start), str(temporal.end)
    if temporal.mode == "year":
        y = int(temporal.year)  # type: ignore[arg-type]
        return f"{y}-01-01", f"{y + 1}-01-01"
    raise ProviderError(f"Unknown TemporalSpec mode: {temporal.mode}")


def _bbox_4326(spatial: SpatialSpec, scale_m: float) -> tuple[float, float, float, float]:
    try:
        b = common_grid(spatial, scale_m=float(scale_m)).bounds_4326()
    except SpecError as e:
        raise ProviderError(str(e)) from e
    return (b.minlon, b.minlat, b.maxlon, b.maxlat)


_S2_BOA_OFFSET_DN = -1000.0


def _s2_boa_shift_dn(item: Any) -> float:
    """DN shift that harmonizes *item* to the pre-baseline-04.00 scale (``-1000`` or ``0``).

    Zero when the item's COGs already carry the shift (``earthsearch:boa_offset_applied``)
    or predate baseline 04.00; ``raster:bands`` offsets are deliberately not consulted
    (see the module docstring).
    """
    props = item.properties
    if props.get("earthsearch:boa_offset_applied") is True:
        return 0.0
    raw = props.get("s2:processing_baseline")
    try:
        baseline = float(str(raw))
    except (TypeError, ValueError):
        return 0.0
    return _S2_BOA_OFFSET_DN if baseline >= 4.0 else 0.0


def _roi_mask(grid: CommonGrid, spatial: SpatialSpec) -> np.ndarray:
    """``[H, W]`` bool, True where the pixel centre lies inside the ROI rectangle."""
    minx, miny, maxx, maxy = web_mercator_bounds(spatial)
    t = grid.transform
    xs = t.c + (np.arange(grid.width) + 0.5) * t.a
    ys = t.f + (np.arange(grid.height) + 0.5) * t.e
    inx = (xs >= minx) & (xs <= maxx)
    iny = (ys >= miny) & (ys <= maxy)
    return iny[:, None] & inx[None, :]


def reduce_stack(
    stack: np.ndarray,
    *,
    composite: str,
) -> np.ndarray:
    """Reduce ``[T, C, H, W]`` (NaN = no data, time-ordered) to ``[C, H, W]``.

    ``median`` ignores NaN; ``mosaic`` lets the later (more recent) scene win, as
    ``ImageCollection.mosaic()`` does on a chronologically sorted collection.
    Pixels with no valid value stay NaN.
    """
    comp = str(composite).lower().strip()
    if comp == "median":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            return np.nanmedian(stack, axis=0).astype(np.float32)
    if comp == "mosaic":
        out = np.full(stack.shape[1:], np.nan, dtype=np.float32)
        for frame in stack:  # oldest first; each later valid pixel overwrites
            valid = np.isfinite(frame)
            out[valid] = frame[valid]
        return out
    raise ProviderError(f"Unknown composite='{composite}'. Use 'median' or 'mosaic'.")


class StacProvider(ProviderBase):
    """Read imagery from a STAC API with ``odc-stac`` (no Earth Engine needed).

    Parameters
    ----------
    catalog_url : str or None
        Override the STAC API root for every source (for example Planetary Computer or
        a private catalogue). Default: each source's own catalogue; ``RS_EMBED_STAC_URL``
        sets the override from the environment.
    chunks : dict or None
        Dask chunks passed to :func:`odc.stac.load`; when set, loading is lazy and
        computed on the active Dask scheduler/client. ``None`` loads eagerly.
    anonymous_s3 : bool
        Read ``s3://`` and public bucket URLs without signing (``AWS_NO_SIGN_REQUEST``).
    sources : Mapping[str, StacSource] or None
        Extra or replacement sources, keyed by collection id.
    max_items : int
        Safety cap on scenes loaded for one request.
    """

    name = "stac"

    def __init__(
        self,
        catalog_url: str | None = None,
        *,
        chunks: Mapping[str, Any] | None = None,
        anonymous_s3: bool = True,
        sources: Mapping[str, StacSource] | None = None,
        max_items: int = 500,
    ):
        self.catalog_url = catalog_url or os.environ.get("RS_EMBED_STAC_URL") or None
        self.chunks = dict(chunks) if chunks else None
        self.anonymous_s3 = bool(anonymous_s3)
        self.max_items = int(max_items)
        self._sources = dict(_SOURCES)
        for k, v in (sources or {}).items():
            self._sources[str(k).lower()] = v
        self._clients: dict[str, Any] = {}

    # ── lifecycle ────────────────────────────────────────────────────────

    def ensure_ready(self) -> None:
        try:
            import odc.stac  # noqa: F401
            import pystac_client  # noqa: F401
        except Exception as e:
            raise ProviderError(
                "The 'stac' provider needs optional dependencies: "
                f"pip install 'rs-embed[stac]' ({type(e).__name__}: {e})"
            ) from e

    def _source(self, collection: str) -> StacSource:
        key = str(collection or "").strip()
        mapped = _GEE_TO_STAC.get(key.upper(), key)
        src = self._sources.get(mapped.lower())
        if src is None:
            return resolve_source(collection)
        return src

    def _client(self, source: StacSource) -> Any:
        url = self.catalog_url or source.catalog_url
        client = self._clients.get(url)
        if client is None:
            from pystac_client import Client

            try:
                client = Client.open(url)
            except Exception as e:
                raise ProviderError(f"Cannot open STAC catalogue {url!r}: {e}") from e
            self._clients[url] = client
        return client

    def _gdal_env(self, source: StacSource) -> dict[str, Any]:
        env: dict[str, Any] = {
            "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            "GDAL_HTTP_MAX_RETRY": "5",
            "GDAL_HTTP_RETRY_DELAY": "1",
            "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff,.jp2",
            "GDAL_INGESTED_BYTES_AT_OPEN": "65536",  # one request for the COG header
            "GDAL_HTTP_MULTIPLEX": "YES",
            "VSI_CACHE": "TRUE",
        }
        if source.earthdata:
            cookie = os.path.join(os.path.expanduser("~"), ".rs_embed_edl_cookies.txt")
            env.update(
                GDAL_HTTP_COOKIEFILE=cookie,
                GDAL_HTTP_COOKIEJAR=cookie,
                GDAL_HTTP_NETRC="YES",
                GDAL_HTTP_UNSAFESSL="NO",
            )
        return env

    # ── ProviderBase API ─────────────────────────────────────────────────

    def get_region(self, spatial: SpatialSpec) -> Any:
        """The ROI rectangle ``(minx, miny, maxx, maxy)`` in EPSG:3857."""
        try:
            return web_mercator_bounds(spatial)
        except SpecError as e:
            raise ProviderError(str(e)) from e

    def get_region_3857(self, spatial: SpatialSpec) -> Any:
        return self.get_region(spatial)

    def normalize_bands(self, *, collection: str, bands: tuple[str, ...]) -> tuple[str, ...]:
        src = self._source(collection)
        out = resolve_band_aliases(_S2_ALIAS_COLLECTION, tuple(str(b) for b in bands))
        if src.collection.startswith("sentinel-2") or src.collection.startswith("HLSS30"):
            return out
        return tuple(str(b) for b in bands)

    def _search(
        self,
        source: StacSource,
        *,
        spatial: SpatialSpec,
        window: tuple[str, str] | None,
        cloudy_pct: int | None,
        scale_m: float,
    ) -> list[Any]:
        client = self._client(source)
        kwargs: dict[str, Any] = {
            "collections": [source.collection],
            "bbox": _bbox_4326(spatial, scale_m),
        }
        if window is not None:
            kwargs["datetime"] = f"{window[0]}T00:00:00Z/{window[1]}T00:00:00Z"
        try:
            items = list(client.search(max_items=self.max_items + 1, **kwargs).items())
        except Exception as e:
            raise ProviderError(
                f"STAC search failed on {self.catalog_url or source.catalog_url} "
                f"for {source.collection!r}: {e}"
            ) from e
        if len(items) > self.max_items:
            raise ProviderError(
                f"STAC search for {source.collection!r} matched more than max_items="
                f"{self.max_items} scenes; narrow the window or raise max_items."
            )
        if window is not None:  # the API interval is inclusive; the window is [start, end)
            end = datetime.fromisoformat(window[1]).replace(tzinfo=UTC)
            items = [i for i in items if _item_datetime(i) < end]
        if cloudy_pct is not None and source.cloud_property:
            items = [
                i
                for i in items
                if i.properties.get(source.cloud_property) is None
                or float(i.properties[source.cloud_property]) <= float(cloudy_pct)
            ]
        items.sort(key=_item_datetime)
        return items

    def build_image(
        self,
        *,
        sensor: SensorSpec,
        temporal: TemporalSpec | None,
        region: Any | None = None,
    ) -> Any:
        raise ProviderError(
            "StacProvider.build_image needs the spatial request; "
            "use fetch_sensor_patch_chw (or build_image_for)."
        )

    def build_image_for(
        self,
        *,
        sensor: SensorSpec,
        temporal: TemporalSpec | None,
        spatial: SpatialSpec,
    ) -> _StacImage:
        """Search the catalogue and return the scenes to composite (no pixels read)."""
        src = self._source(sensor.collection)
        items = self._search(
            src,
            spatial=spatial,
            window=_temporal_window(temporal),
            cloudy_pct=sensor.cloudy_pct,
            scale_m=sensor.scale_m,
        )
        if not items:
            raise ProviderError(
                f"No images found for collection={sensor.collection!r} "
                f"(STAC {src.collection!r}) over the ROI and time window."
            )
        return _StacImage(src, items, str(sensor.composite))

    # ── pixel loading ────────────────────────────────────────────────────

    def _load_stack(
        self,
        *,
        source: StacSource,
        items: Sequence[Any],
        bands: Sequence[str],
        spatial: SpatialSpec,
        scale_m: int,
    ) -> np.ndarray:
        """Load *items* on the common grid as ``[T, C, H, W]`` float32.

        NaN marks no-data; the per-item baseline harmonization is already applied.
        """
        import odc.stac
        from odc.geo.geobox import GeoBox

        grid = common_grid(spatial, scale_m=float(scale_m))
        geobox = GeoBox((grid.height, grid.width), grid.transform, COMMON_CRS)
        assets = [source.asset_for(b) for b in bands]
        env = self._gdal_env(source)
        if source.requester_pays:
            if not _have_aws_credentials():
                raise ProviderError(
                    f"{source.collection!r} is stored in a requester-pays bucket and needs AWS "
                    "credentials (they are billed for the transfer). Configure credentials, or fetch "
                    "the open L2A product instead: FetchSpec(product='s2_l2a')."
                )
            env["AWS_REQUEST_PAYER"] = "requester"
            env["AWS_REGION"] = os.environ.get("AWS_REGION") or "us-west-2"
        elif self.anonymous_s3:
            env["AWS_NO_SIGN_REQUEST"] = "YES"
        try:
            # odc-stac reads on worker threads, where a rasterio.Env of this thread is not
            # seen; its process-wide default config (with a boto3-backed AWS session for
            # signed requests) is what those threads use.
            odc.stac.configure_rio(
                cloud_defaults=True,
                aws={"region_name": env["AWS_REGION"]} if source.requester_pays else None,
                **env,
            )
            ds = odc.stac.load(
                list(items),
                bands=assets,
                geobox=geobox,
                groupby="id",
                resampling="nearest",
                chunks=self.chunks,
                dtype=source.dtype,
                nodata=source.nodata,
            )
            if self.chunks:
                ds = ds.compute()
        except Exception as e:
            raise ProviderError(
                f"odc.stac.load failed for {source.collection!r}: {type(e).__name__}: {e}"
            ) from e

        by_id = {i.id: i for i in items}
        ids = [str(v) for v in ds["id"].values] if "id" in ds.coords else None
        order = ids if ids is not None else [i.id for i in items]
        t = len(order)
        out = np.full((t, len(assets), grid.height, grid.width), np.nan, dtype=np.float32)
        for ci, asset in enumerate(assets):
            raw = ds[asset].values.astype(np.float32)  # [T, H, W]
            if source.nodata is not None:
                raw[raw == np.float32(source.nodata)] = np.nan
            if source.harmonize_s2_boa:
                for ti, iid in enumerate(order):
                    shift = _s2_boa_shift_dn(by_id[iid])
                    if shift:
                        raw[ti] = np.maximum(raw[ti] + np.float32(shift), 0.0)
            out[:, ci] = raw
        # Chronological order, whatever order odc-stac returned.
        when = [_item_datetime(by_id[i]) for i in order]
        return out[np.argsort(np.asarray([w.timestamp() for w in when]), kind="stable")]

    def _finish(
        self,
        x_chw: np.ndarray,
        *,
        spatial: SpatialSpec,
        scale_m: int,
        fill_value: float,
        value_range: tuple[float, float] | None = None,
    ) -> np.ndarray:
        grid = common_grid(spatial, scale_m=float(scale_m))
        x = x_chw.astype(np.float32, copy=True)
        if value_range is not None:
            x = np.clip(x, value_range[0], value_range[1])
        x[:, ~_roi_mask(grid, spatial)] = np.nan
        return np.nan_to_num(
            x, nan=float(fill_value), posinf=float(fill_value), neginf=float(fill_value)
        )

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
        if not isinstance(image, _StacImage):
            raise ProviderError(
                "StacProvider.fetch_array_chw expects the result of build_image_for."
            )
        resolved = self.normalize_bands(
            collection=collection or image.source.collection, bands=bands
        )
        stack = self._load_stack(
            source=image.source,
            items=image.items,
            bands=resolved,
            spatial=spatial,
            scale_m=int(scale_m),
        )
        return self._finish(
            reduce_stack(stack, composite=image.composite),
            spatial=spatial,
            scale_m=int(scale_m),
            fill_value=fill_value,
        )

    def fetch_sensor_patch_chw(
        self,
        *,
        spatial: SpatialSpec,
        temporal: TemporalSpec | None,
        sensor: SensorSpec,
        to_float_image: bool = False,
    ) -> np.ndarray:
        image = self.build_image_for(sensor=sensor, temporal=temporal, spatial=spatial)
        return self.fetch_array_chw(
            image=image,
            bands=tuple(sensor.bands),
            spatial=spatial,
            scale_m=int(sensor.scale_m),
            fill_value=float(sensor.fill_value),
            collection=sensor.collection,
        )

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
        src = self._source(collection)
        if not src.default_bands:
            raise ProviderError(
                f"{src.collection!r} has no default band list; pass explicit bands via a SensorSpec."
            )
        sensor = SensorSpec(
            collection=collection,
            bands=src.default_bands,
            scale_m=int(scale_m),
            cloudy_pct=None,  # type: ignore[arg-type]
            fill_value=float(fill_value),
            composite=composite,  # type: ignore[arg-type]
        )
        arr = self.fetch_sensor_patch_chw(spatial=spatial, temporal=temporal, sensor=sensor)
        return arr, tuple(src.default_bands)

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
        temporal.validate()
        src = self._source(collection)
        comp = str(composite).lower().strip()
        if comp not in {"median", "mosaic"}:
            raise ProviderError(f"Unknown composite='{composite}'. Use 'median' or 'mosaic'.")
        if bins is None:
            bins = split_date_range(temporal.start, temporal.end, max(1, int(n_frames)))  # type: ignore[arg-type]
        else:
            bins = tuple((str(a), str(b)) for a, b in bins)
            n_frames = len(bins)
        n_frames = max(1, int(n_frames))

        items = self._search(
            src,
            spatial=spatial,
            window=(str(temporal.start), str(temporal.end)),
            cloudy_pct=cloudy_pct,
            scale_m=scale_m,
        )
        days = [_item_datetime(i).date() for i in items]
        members: list[list[int]] = []
        for a, b in bins:
            lo, hi = date.fromisoformat(a), date.fromisoformat(b)
            members.append([k for k, d in enumerate(days) if lo <= d < hi])
        empty = [b for b, m in zip(bins, members, strict=True) if not m]

        if not backfill and empty:
            desc = ", ".join(
                a
                if date.fromisoformat(b) - date.fromisoformat(a) == timedelta(days=1)
                else f"{a}..{b}"
                for a, b in empty
            )
            raise ProviderError(
                f"No {str(collection)!r} image over the ROI in {len(empty)} of {len(bins)} "
                f"time bin(s): {desc}. These frames are not back-filled from other dates."
            )
        if not items and backfill:
            raise ProviderError(
                f"No images found for collection={collection!r} (STAC {src.collection!r}) "
                "over the ROI and time window."
            )

        resolved = self.normalize_bands(
            collection=str(collection), bands=tuple(str(b) for b in bands)
        )
        used = sorted(
            {k for m in members for k in m}
            | (set(range(len(items))) if empty and backfill else set())
        )
        stack = (
            self._load_stack(
                source=src,
                items=[items[k] for k in used],
                bands=resolved,
                spatial=spatial,
                scale_m=int(scale_m),
            )
            if used
            else None
        )
        pos = {k: p for p, k in enumerate(used)}  # `used` is chronological, as is the stack

        def _frame(idx: Sequence[int]) -> np.ndarray:
            assert stack is not None
            red = reduce_stack(stack[[pos[k] for k in idx]], composite=comp)
            return self._finish(
                red,
                spatial=spatial,
                scale_m=int(scale_m),
                fill_value=float(fill_value),
                value_range=src.value_range,
            )

        binned: list[np.ndarray | None] = [_frame(m) if m else None for m in members]
        if not backfill:
            h, w = common_grid(spatial, scale_m=float(scale_m)).shape
            blank = np.full((len(resolved), h, w), float(fill_value), dtype=np.float32)
            return np.stack([f if f is not None else blank for f in binned], axis=0)

        fallback = _frame(range(len(items))) if empty and items else None
        filled = [f is not None for f in binned]
        frames: list[np.ndarray] = []
        for i, f in enumerate(binned):
            if f is not None:
                frames.append(f)
            elif fallback is not None:
                frames.append(fallback.copy())
            else:
                j = min((k for k, ok in enumerate(filled) if ok), key=lambda k: abs(k - i))
                frames.append(np.copy(binned[j]))  # type: ignore[arg-type]
        if len(frames) < n_frames:
            frames.extend(frames[-1].copy() for _ in range(n_frames - len(frames)))
        return np.stack(frames[:n_frames], axis=0).astype(np.float32)

    def list_acquisitions(
        self,
        *,
        spatial: SpatialSpec,
        temporal: TemporalSpec,
        collection: str,
    ) -> list[Acquisition]:
        temporal.validate()
        src = self._source(collection)
        items = self._search(
            src,
            spatial=spatial,
            window=(str(temporal.start), str(temporal.end)),
            cloudy_pct=None,
            scale_m=10,
        )
        roi = _roi_polygon(spatial)
        by_day: dict[str, list[Any]] = defaultdict(list)
        for it in items:
            by_day[_item_datetime(it).date().isoformat()].append(it)
        out: list[Acquisition] = []
        for day in sorted(by_day):
            group = by_day[day]
            clouds = [
                float(i.properties[src.cloud_property])
                for i in group
                if src.cloud_property and i.properties.get(src.cloud_property) is not None
            ]
            out.append(
                Acquisition(
                    day,
                    sum(clouds) / len(clouds) if clouds else None,
                    _coverage(group, roi),
                )
            )
        return out


def _roi_polygon(spatial: SpatialSpec) -> Any | None:
    try:
        from shapely.geometry import box
    except Exception:
        return None
    b = _bbox_4326(spatial, 10.0)
    return box(*b)


def _coverage(items: Sequence[Any], roi: Any | None) -> float | None:
    """Fraction (0..1) of *roi* the union of the items' footprints covers."""
    if roi is None or roi.area <= 0:
        return None
    try:
        from shapely.geometry import shape
        from shapely.ops import unary_union

        foot = unary_union([shape(i.geometry) for i in items if i.geometry])
        return float(min(1.0, max(0.0, foot.intersection(roi).area / roi.area)))
    except Exception:
        return None
