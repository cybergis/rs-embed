"""The product registry and the product an embedder declares for its input."""

import dataclasses

import pytest

from rs_embed.core.errors import SpecError
from rs_embed.core.products import (
    PRODUCTS,
    _key,
    collection_for_product,
    find_product,
    get_product,
)
from rs_embed.core.registry import get_embedder_cls
from rs_embed.core.specs import ModelInputSpec
from rs_embed.embedders.catalog import MODEL_SPECS
from rs_embed.embedders.onthefly_satmaepp_s2 import SatMAEPPSentinel10Embedder
from rs_embed.providers.gee_utils import resolve_band_aliases

_L2A = "COPERNICUS/S2_SR_HARMONIZED"


def test_every_name_and_collection_belongs_to_one_product():
    # Compared the way lookups normalize them.
    names = [_key(n) for p in PRODUCTS.values() for n in (p.id, *p.aliases)]
    assert len(names) == len(set(names))
    collections = [c.upper() for p in PRODUCTS.values() for c in p.collections.values()]
    assert len(collections) == len(set(collections))
    assert len(set(PRODUCTS.values())) == len(PRODUCTS)  # products are hashable


@pytest.mark.parametrize("pid", sorted(PRODUCTS))
def test_product_resolves_from_its_id_aliases_and_collections(pid):
    product = PRODUCTS[pid]
    for name in (product.id, *product.aliases):
        assert find_product(name) is product
        assert find_product(name.upper().replace("_", "-")) is product
        assert get_product(name) is product
    for collection in product.collections.values():
        assert find_product(collection) is product
        assert find_product(collection.lower()) is product


@pytest.mark.parametrize("pid", sorted(PRODUCTS))
def test_canonical_bands_are_provider_band_names(pid):
    product = PRODUCTS[pid]
    collection = collection_for_product(pid)
    assert resolve_band_aliases(collection, product.canonical_bands) == product.canonical_bands


def test_unknown_product_or_provider_is_refused():
    assert find_product("SOME/OTHER/COLLECTION") is None
    with pytest.raises(SpecError, match="Unknown product"):
        get_product("s3_olci")
    with pytest.raises(SpecError, match="does not serve"):
        collection_for_product("s2_l2a", provider="nowhere")
    # A collection id is not a product name.
    with pytest.raises(SpecError, match="Unknown product"):
        get_product(_L2A)


def test_input_spec_from_product_takes_the_registry_collection():
    spec = ModelInputSpec.from_product("s2", bands=("B4", "B3", "B2"), scale_m=20)
    assert (spec.product, spec.collection, spec.scale_m) == ("s2_l2a", _L2A, 20)
    assert spec.describe_inputs() == {
        "product": "s2_l2a",
        "collection": _L2A,
        "bands": ["B4", "B3", "B2"],
    }


def test_input_spec_product_follows_its_collection():
    assert ModelInputSpec(collection=_L2A, bands=("B2",)).product == "s2_l2a"
    assert ModelInputSpec(collection="MODIS/061/MOD09GA", bands=("b01",)).product is None
    spec = ModelInputSpec.from_product("s2_l2a", bands=("B2",))
    other = dataclasses.replace(spec, collection=collection_for_product("s2_l1c"))
    assert other.product == "s2_l1c"


# satvision picks among MODIS products with fallbacks of its own.
_PRODUCT_MODELS = sorted(
    m
    for m in MODEL_SPECS
    if not getattr(get_embedder_cls(m), "_is_precomputed", False) and m != "satvision"
)


@pytest.mark.parametrize(
    "cls",
    [get_embedder_cls(m) for m in _PRODUCT_MODELS] + [SatMAEPPSentinel10Embedder],
    ids=lambda c: c.__name__,
)
def test_onthefly_input_specs_name_a_registered_product(cls):
    spec = cls.input_spec
    assert spec.product in PRODUCTS
    assert spec.collection == collection_for_product(spec.product)
