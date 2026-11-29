"""Which product a request fetches, and the warning when it is not the model's own."""

import dataclasses
import warnings

import pytest

from rs_embed.core import registry
from rs_embed.core.errors import ModelError, SpecError
from rs_embed.core.products import ProductShiftWarning, collection_for_product
from rs_embed.core.specs import FetchSpec, ModelInputSpec, SensorSpec
from rs_embed.embedders.base import EmbedderBase
from rs_embed.tools.model_defaults import (
    apply_fetch_to_sensor,
    default_sensor_for_model,
    product_policy_for_model,
    resolve_sensor_for_model,
)

_L2A = collection_for_product("s2_l2a")
_L1C = collection_for_product("s2_l1c")


class _MockL1CAcceptsL2A(EmbedderBase):
    model_name = "mock_product_policy"
    input_spec = ModelInputSpec.from_product(
        "s2_l1c", bands=("B4", "B3", "B2"), accepts=("s2_l2a",)
    )

    def describe(self):
        return {
            "type": "on_the_fly",
            "output": ["pooled"],
            "inputs": self.input_spec.describe_inputs(),
        }


@pytest.fixture(autouse=True)
def _register_mock():
    registry.register("mock_product_policy")(_MockL1CAcceptsL2A)


def _no_product_warning():
    ctx = warnings.catch_warnings()
    ctx.__enter__()
    warnings.simplefilter("error", ProductShiftWarning)
    return ctx


def test_fetch_product_swaps_the_collection_and_keeps_the_bands():
    with pytest.warns(
        ProductShiftWarning, match="takes s2_l2a input, but this request fetches s2_l1c"
    ):
        out = resolve_sensor_for_model("agrifm", sensor=None, fetch=FetchSpec(product="s2_l1c"))
    default = default_sensor_for_model("agrifm")
    assert out.collection == _L1C
    assert out.bands == default.bands


def test_fetching_the_model_own_product_does_not_warn():
    ctx = _no_product_warning()
    try:
        out = resolve_sensor_for_model("agrifm", sensor=None, fetch=FetchSpec(product="s2"))
        explicit = default_sensor_for_model("agrifm")
        resolve_sensor_for_model("agrifm", sensor=explicit)
        l1c = resolve_sensor_for_model("galileo", sensor=None, fetch=FetchSpec(product="s2_l1c"))
    finally:
        ctx.__exit__(None, None, None)
    assert (out.collection, l1c.collection) == (_L2A, _L1C)


@pytest.mark.parametrize(
    ("model", "modality"),
    [("galileo", None), ("satmaepp", "s2_10b"), ("dofa", None), ("wildsat", None)],
)
def test_l1c_models_fetch_l1c_and_accept_l2a(model, modality):
    default = default_sensor_for_model(model, modality=modality)
    assert default.collection == _L1C
    assert product_policy_for_model(model, default) == ("s2_l1c", ("s2_l2a",))
    with pytest.warns(ProductShiftWarning, match="fetches s2_l2a, which it also accepts"):
        out = resolve_sensor_for_model(
            model, sensor=None, fetch=FetchSpec(product="s2_l2a"), modality=modality
        )
    assert (out.collection, out.bands) == (_L2A, default.bands)


def test_an_accepted_product_warns_that_it_is_accepted():
    with pytest.warns(ProductShiftWarning, match="which it also accepts"):
        out = resolve_sensor_for_model(
            "mock_product_policy", sensor=None, fetch=FetchSpec(product="s2_l2a")
        )
    assert out.collection == _L2A


def test_an_explicit_sensor_of_another_product_warns():
    sensor = SensorSpec(collection=_L1C, bands=("B4", "B3", "B2"))
    with pytest.warns(ProductShiftWarning, match="fetches s2_l1c"):
        resolve_sensor_for_model("satmae", sensor=sensor)


def test_an_s1_sensor_warns_about_the_collection_it_fetches():
    # The S1 fetch picks its collection from use_float_linear, not sensor.collection.
    db_label = SensorSpec(
        collection=collection_for_product("s1_grd"), bands=("VV", "VH"), modality="s1"
    )
    ctx = _no_product_warning()
    try:
        resolve_sensor_for_model("terrafm", sensor=db_label, modality="s1")
    finally:
        ctx.__exit__(None, None, None)
    with pytest.warns(ProductShiftWarning, match="fetches s1_grd,"):
        resolve_sensor_for_model(
            "terrafm",
            sensor=dataclasses.replace(db_label, use_float_linear=False),
            modality="s1",
        )


def test_fetch_product_of_another_family_or_collection_is_refused():
    with pytest.raises(ModelError, match="not in the s2 family"):
        resolve_sensor_for_model("galileo", sensor=None, fetch=FetchSpec(product="s1_grd"))
    with pytest.raises(ModelError, match="not a registered product"):
        resolve_sensor_for_model("satvision", sensor=None, fetch=FetchSpec(product="s2_l2a"))
    with pytest.raises(SpecError, match="Unknown product"):
        resolve_sensor_for_model("galileo", sensor=None, fetch=FetchSpec(product="s2_l3"))


def test_fetch_product_refuses_bands_the_product_lacks():
    l1c = SensorSpec(collection=_L1C, bands=("B2", "B10"))
    with pytest.raises(ModelError, match=r"s2_l2a has no band\(s\) \['B10'\]"):
        apply_fetch_to_sensor(l1c, FetchSpec(product="s2_l2a"))
    assert apply_fetch_to_sensor(l1c, FetchSpec(product="s2_l1c")).bands == ("B2", "B10")


def test_fetch_product_picks_the_s1_float_or_db_collection():
    s1 = SensorSpec(
        collection=collection_for_product("s1_grd_float"), bands=("VV", "VH"), modality="s1"
    )
    db = apply_fetch_to_sensor(s1, FetchSpec(product="s1_grd"))
    assert (db.collection, db.use_float_linear, db.bands) == (
        collection_for_product("s1_grd"),
        False,
        ("VV", "VH"),
    )
    linear = apply_fetch_to_sensor(db, FetchSpec(product="s1_grd_float"))
    assert (linear.collection, linear.use_float_linear) == (s1.collection, True)


def test_product_policy_reads_the_spec_of_the_sensor():
    default = default_sensor_for_model("mock_product_policy")
    assert product_policy_for_model("mock_product_policy", default) == ("s2_l1c", ("s2_l2a",))
    # A sensor of another product than the spec's does not inherit its accepts.
    other = SensorSpec(collection=_L2A, bands=default.bands)
    assert product_policy_for_model("mock_product_policy", other) == ("s2_l2a", ())
    unregistered = SensorSpec(collection="LANDSAT/X", bands=("B1",))
    assert product_policy_for_model("galileo", unregistered) == (None, ())
