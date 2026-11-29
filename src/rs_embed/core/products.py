"""Imagery products: what a collection holds, independent of where it is fetched.

A provider collection id names a sensor, a processing level and a unit at
once. A :class:`Product` separates the three, so a model can declare the
product it was trained on (``ModelInputSpec.product``) and user data can be
declared by product name (``"s2_l1c"``) as well as by collection id.

This module is the single place that maps product names and aliases to
provider collection ids; everything else looks them up here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

from .errors import SpecError

_S2_L1C_BANDS = (
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "B7",
    "B8",
    "B8A",
    "B9",
    "B10",
    "B11",
    "B12",
)
# L2A drops B10 (cirrus), which atmospheric correction consumes.
_S2_L2A_BANDS = tuple(b for b in _S2_L1C_BANDS if b != "B10")


@dataclass(frozen=True)
class Product:
    """One imagery product.

    Attributes
    ----------
    id : str
        Canonical product name, e.g. ``"s2_l2a"``.
    family : str
        Sensor family; products of one family share band names.
    level : str
        Processing level, e.g. ``"l1c"`` (top of atmosphere) or ``"l2a"``
        (surface reflectance).
    units : str
        What a raw pixel value means.
    value_range : tuple[float, float] or None
        Nominal range of raw values, when the product has one.
    canonical_bands : tuple[str, ...]
        Full band order assumed when user data omits its band names; empty
        when the product has no single order.
    collections : Mapping[str, str]
        Collection id per provider (read-only).
    aliases : tuple[str, ...]
        Other names users may give for the product.
    """

    id: str
    family: str
    level: str
    units: str
    value_range: tuple[float, float] | None
    canonical_bands: tuple[str, ...]
    collections: Mapping[str, str] = field(hash=False)
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "collections", MappingProxyType(dict(self.collections)))


PRODUCTS: Mapping[str, Product] = MappingProxyType(
    {
        p.id: p
        for p in (
            Product(
                id="s2_l1c",
                family="s2",
                level="l1c",
                units="toa_reflectance_x10000",
                value_range=(0.0, 10000.0),
                canonical_bands=_S2_L1C_BANDS,
                collections={"gee": "COPERNICUS/S2_HARMONIZED"},
                aliases=("s2l1c", "s2_toa", "sentinel2_l1c", "sentinel_2_l1c"),
            ),
            Product(
                id="s2_l2a",
                family="s2",
                level="l2a",
                units="surface_reflectance_x10000",
                value_range=(0.0, 10000.0),
                canonical_bands=_S2_L2A_BANDS,
                collections={"gee": "COPERNICUS/S2_SR_HARMONIZED"},
                # Plain "s2" has always meant L2A.
                aliases=(
                    "s2",
                    "s2_sr",
                    "s2l2a",
                    "sentinel2",
                    "sentinel_2",
                    "sentinel2_l2a",
                    "sentinel_2_l2a",
                ),
            ),
            Product(
                id="s1_grd",
                family="s1",
                level="grd",
                units="sigma0_db",
                value_range=None,
                canonical_bands=(),
                collections={"gee": "COPERNICUS/S1_GRD"},
                aliases=("s1", "sentinel1", "sentinel_1"),
            ),
            Product(
                id="s1_grd_float",
                family="s1",
                level="grd",
                units="sigma0_linear",
                value_range=None,
                canonical_bands=(),
                collections={"gee": "COPERNICUS/S1_GRD_FLOAT"},
            ),
        )
    }
)


def _key(name: str) -> str:
    return str(name or "").strip().lower().replace("-", "_").replace(" ", "_")


_BY_NAME: dict[str, Product] = {
    _key(name): p for p in PRODUCTS.values() for name in (p.id, *p.aliases)
}
_BY_COLLECTION: dict[str, Product] = {
    c.upper(): p for p in PRODUCTS.values() for c in p.collections.values()
}


def product_for_collection(collection: str) -> Product | None:
    """The product a collection id holds, if the collection is registered."""
    return _BY_COLLECTION.get(str(collection or "").strip().upper())


def find_product(name: str) -> Product | None:
    """The product a product name, alias or collection id refers to, if any."""
    return _BY_NAME.get(_key(name)) or product_for_collection(name)


def get_product(name: str) -> Product:
    """The product a product name or alias refers to.

    Raises
    ------
    SpecError
        If *name* is not a registered product name or alias.
    """
    product = _BY_NAME.get(_key(name))
    if product is None:
        raise SpecError(f"Unknown product {name!r}; known products: {sorted(PRODUCTS)}.")
    return product


def collection_for_product(name: str, provider: str = "gee") -> str:
    """The collection id *provider* serves product *name* from.

    Raises
    ------
    SpecError
        If the product is unknown or *provider* does not serve it.
    """
    product = get_product(name)
    try:
        return product.collections[provider]
    except KeyError:
        raise SpecError(f"Provider {provider!r} does not serve product {product.id!r}.") from None


class ProductShiftWarning(UserWarning):
    """A model gets input of another product than the one it takes."""


ProductMatch = Literal["exact", "accepted", "incompatible"]


def classify_product_match(given: str, native: str, accepts: Iterable[str] = ()) -> ProductMatch:
    """How input of product *given* serves a model that takes *native*.

    ``"exact"`` when they are the same product, ``"accepted"`` when *given* is
    one of the products in *accepts*, ``"incompatible"`` otherwise. Each may be
    a product name, an alias or a collection id; when either is not a
    registered product, the two are compared as collection ids.
    """
    g, n = find_product(given), find_product(native)
    if g is None or n is None:
        same = str(given or "").strip().upper() == str(native or "").strip().upper()
        return "exact" if same else "incompatible"
    if g is n:
        return "exact"
    if any(_require_product(a) is g for a in accepts):
        return "accepted"
    return "incompatible"


def _require_product(name: str) -> Product:
    found = find_product(name)
    if found is None:
        raise SpecError(f"Unknown product {name!r}; known products: {sorted(PRODUCTS)}.")
    return found
