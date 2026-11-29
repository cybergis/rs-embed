"""Match user-provided imagery declarations against model input sensors.

The bring-your-own-data entrypoints let callers compute embeddings from
arrays they already have instead of provider-fetched imagery. The caller
declares what the array is (:class:`~rs_embed.core.types.UserData`:
collection + band names, raw provider units); this module decides whether
that declaration satisfies a model's resolved :class:`SensorSpec` and, when
it does, which user channels to feed the model in which order.

Policy: the declared product must be the model's own (exact) or one the
model accepts (accepted, with a
:class:`~rs_embed.core.products.ProductShiftWarning` from the caller); the
model's required bands must be a subset of the declared bands (superset data
is sliced and reordered automatically). Any other product or a missing band
refuses the request with a :class:`ModelError` naming what is wrong. Band vocabulary is shared with provider fetches via
:func:`~rs_embed.providers.gee_utils.resolve_band_aliases`.

Georeferenced declarations (``crs`` + ``transform``) are also put on the
package's common grid here (:func:`align_to_common_grid`), so a user raster
reaches the model on the same EPSG:3857 lattice a provider fetch would have
produced.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from ..core.errors import ModelError, SpecError
from ..core.products import (
    ProductMatch,
    classify_product_match,
    collection_for_product,
    find_product,
)
from ..core.specs import SensorSpec, SpatialSpec
from ..core.types import UserData
from ..providers.gee_utils import resolve_band_aliases
from .projection import (
    common_grid,
    crs_label,
    raster_bounds_4326,
    resample_to_common_grid,
    warn_if_utm_boundary,
)


def normalize_collection_id(collection: str) -> str:
    """Resolve a product name or alias (``"s2"``, ``"s2_l1c"``) to its collection id.

    Collection ids, registered or not, pass through unchanged.
    """
    raw = str(collection or "").strip()
    product = find_product(raw)
    if product is None or raw.upper() in (c.upper() for c in product.collections.values()):
        return raw
    return collection_for_product(product.id)


def canonical_band_names(collection_id: str, bands: tuple[str, ...]) -> tuple[str, ...]:
    """Alias-resolve band names and fold case for comparison."""
    resolved = resolve_band_aliases(collection_id, tuple(str(b) for b in bands))
    return tuple(b.upper() for b in resolved)


def resolve_declared_bands(data: UserData) -> tuple[str, ...]:
    """Return the band names a declaration covers, defaulting when omitted.

    A ``bands=None`` declaration means "the product's canonical full band
    order" (:attr:`~rs_embed.core.products.Product.canonical_bands`); that
    default only exists for registered products that have one, and only when
    the array's channel count matches exactly — anything else must name its
    bands, because guessing band identity from channel count is precisely the
    silent-wrongness this layer exists to refuse.

    Raises
    ------
    SpecError
        If ``bands`` is omitted and the collection has no canonical order,
        or the channel count does not match that order.
    """
    if data.bands is not None:
        return tuple(data.bands)
    collection_id = normalize_collection_id(data.collection)
    product = find_product(collection_id)
    default = product.canonical_bands if product is not None else ()
    if not default:
        raise SpecError(
            f"UserData.bands was omitted, but collection '{data.collection}' "
            "has no canonical band order to default to; declare one band "
            "name per channel."
        )
    channels = int(np.asarray(data.data).shape[-3])
    if channels != len(default):
        raise SpecError(
            f"UserData.bands was omitted; the canonical order for "
            f"'{collection_id}' has {len(default)} bands {list(default)}, but "
            f"the array has {channels} channels. Declare bands explicitly."
        )
    return default


def user_data_product(data: UserData) -> str | None:
    """The registered product a declaration names, or ``None``."""
    found = find_product(normalize_collection_id(data.collection))
    return found.id if found is not None else None


def user_data_product_match(
    data: UserData, sensor: SensorSpec, *, accepts: tuple[str, ...] = ()
) -> ProductMatch:
    """How the declared product serves a model with *sensor* that also *accepts* others."""
    return classify_product_match(
        normalize_collection_id(data.collection),
        normalize_collection_id(sensor.collection),
        accepts,
    )


def match_user_data_to_sensor(
    data: UserData,
    sensor: SensorSpec,
    *,
    model_name: str,
    accepts: tuple[str, ...] = (),
) -> tuple[int, ...]:
    """Match a user-data declaration against a model's input sensor.

    Parameters
    ----------
    data : UserData
        User declaration (collection, bands, array). Must already be
        validated via :meth:`UserData.validate`.
    sensor : SensorSpec
        The model's resolved input sensor to satisfy.
    model_name : str
        Model name used in refusal messages.
    accepts : tuple[str, ...]
        Products the model takes besides its sensor's own.

    Returns
    -------
    tuple[int, ...]
        Channel indices into the user array's band axis, in the model's band
        order, suitable for
        :func:`~rs_embed.providers.prefetch_plan.select_prefetched_channels`.

    Raises
    ------
    ModelError
        If the declared product is neither the model's nor one it accepts,
        the declaration repeats a band name, or a required band is missing.
    SpecError
        If ``bands`` was omitted and no canonical default applies (see
        :func:`resolve_declared_bands`).
    """
    user_collection = normalize_collection_id(data.collection)
    model_collection = normalize_collection_id(sensor.collection)
    if user_data_product_match(data, sensor, accepts=accepts) == "incompatible":
        model_product = find_product(model_collection)
        takes = f"'{sensor.collection}'" + (
            f" ({model_product.id})" if model_product is not None else ""
        )
        if accepts:
            takes += f" and also accepts {', '.join(accepts)}"
        raise ModelError(
            f"Model '{model_name}' expects imagery from collection {takes}, but the "
            f"provided data is declared as '{data.collection}'. Raw units differ across "
            "products, so this data cannot serve the model."
        )

    user_bands = canonical_band_names(user_collection, resolve_declared_bands(data))
    if len(set(user_bands)) != len(user_bands):
        dupes = sorted({b for b in user_bands if user_bands.count(b) > 1})
        raise ModelError(
            f"UserData.bands declares duplicate band name(s) {dupes}; "
            "channel selection would be ambiguous."
        )
    model_bands = canonical_band_names(model_collection, tuple(sensor.bands))

    missing = [b for b in model_bands if b not in user_bands]
    if missing:
        raise ModelError(
            f"Model '{model_name}' needs bands {list(model_bands)} from "
            f"'{sensor.collection}', but the provided data lacks {missing} "
            f"(declared bands: {list(user_bands)})."
        )
    return tuple(user_bands.index(b) for b in model_bands)


def warn_on_suspicious_value_range(data: UserData) -> None:
    """Warn when values look already normalized for a registered raw-DN product.

    The user-data contract expects raw provider units; reflectance already
    scaled to ``0..1`` fed into a DN-normalizing embedder produces silently
    wrong embeddings, which this best-effort check surfaces early.
    """
    product = find_product(normalize_collection_id(data.collection))
    if product is None or product.value_range != (0.0, 10000.0):
        return
    arr = np.asarray(data.data)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return
    max_value = float(finite.max())
    if 0.0 < max_value <= 1.5:
        warnings.warn(
            f"UserData declared as '{data.collection}' has max value "
            f"{max_value:.3g}; raw reflectance DN (0..10000) is "
            "expected. If your data is scaled reflectance, multiply by 10000 "
            "before embedding.",
            UserWarning,
            stacklevel=3,
        )


def resolve_user_data_spatial(data: UserData) -> SpatialSpec | None:
    """Where the declaration is: ``spatial`` if given, else the raster footprint.

    A georeferenced declaration (``crs`` + ``transform``) carries its own
    location, so ``spatial`` need not be repeated; an explicit ``spatial``
    still wins when both are present.
    """
    if data.spatial is not None or data.crs is None:
        return data.spatial
    return raster_bounds_4326(data.crs, data.transform, np.asarray(data.data).shape[-2:])


def align_to_common_grid(
    array: np.ndarray,
    data: UserData,
    *,
    scale_m: float,
    fill_value: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Resample a georeferenced user array onto the common grid at *scale_m*.

    Provider fetches return pixels on the common EPSG:3857 lattice at the
    model's scale; a raster declared with ``crs``/``transform`` is put on that
    same grid (nearest neighbour, *fill_value* outside the raster) so the model
    sees what a fetch would have produced. Declarations without georeferencing
    pass through untouched. Returns the array and provenance for
    ``meta['user_input']['projection']``.
    """
    if data.crs is None:
        return array, {"crs": None, "aligned": False}
    src_label = crs_label(data.crs)
    footprint = raster_bounds_4326(data.crs, data.transform, np.asarray(array).shape[-2:])
    warn_if_utm_boundary(crss=[src_label], footprint=footprint, context=f"user data in {src_label}")
    grid = common_grid(footprint, scale_m=scale_m)
    out = resample_to_common_grid(
        array,
        src_crs=data.crs,
        src_transform=data.transform,
        grid=grid,
        fill_value=fill_value,
    )
    return out, {
        "crs": src_label,
        "input_transform": data.transform,
        "input_hw": tuple(int(v) for v in np.asarray(array).shape[-2:]),
        "aligned": True,
        "resampling": "nearest",
        **grid.meta(),
    }
