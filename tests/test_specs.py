import pytest

from rs_embed.core.errors import SpecError
from rs_embed.core.specs import (
    BBox,
    InputPrepSpec,
    OutputSpec,
    PointBuffer,
    SensorSpec,
    TemporalSpec,
)

# ══════════════════════════════════════════════════════════════════════
# BBox
# ══════════════════════════════════════════════════════════════════════


def test_bbox_validate_ok():
    bbox = BBox(minlon=0.0, minlat=0.0, maxlon=1.0, maxlat=1.0)
    bbox.validate()


def test_bbox_validate_invalid_bounds():
    bbox = BBox(minlon=1.0, minlat=0.0, maxlon=0.0, maxlat=1.0)
    with pytest.raises(SpecError, match="Invalid bbox bounds"):
        bbox.validate()


def test_bbox_validate_equal_lon():
    bbox = BBox(minlon=1.0, minlat=0.0, maxlon=1.0, maxlat=1.0)
    with pytest.raises(SpecError, match="Invalid bbox bounds"):
        bbox.validate()


def test_bbox_validate_equal_lat():
    bbox = BBox(minlon=0.0, minlat=1.0, maxlon=1.0, maxlat=1.0)
    with pytest.raises(SpecError, match="Invalid bbox bounds"):
        bbox.validate()


def test_bbox_validate_non_4326_crs():
    bbox = BBox(minlon=0.0, minlat=0.0, maxlon=1.0, maxlat=1.0, crs="EPSG:3857")
    with pytest.raises(SpecError, match="EPSG:4326"):
        bbox.validate()


@pytest.mark.parametrize(
    "obj, attr",
    [
        (BBox(minlon=0.0, minlat=0.0, maxlon=1.0, maxlat=1.0), "minlon"),
        (PointBuffer(lon=1.0, lat=2.0, buffer_m=100.0), "lon"),
        (TemporalSpec.year(2024), "year"),
        (OutputSpec.pooled(), "mode"),
        (SensorSpec(collection="C", bands=("B1",)), "collection"),
        (InputPrepSpec.resize(), "mode"),
    ],
)
def test_specs_are_frozen(obj, attr):
    with pytest.raises(AttributeError):
        setattr(obj, attr, "x")


# ══════════════════════════════════════════════════════════════════════
# PointBuffer
# ══════════════════════════════════════════════════════════════════════


def test_pointbuffer_validate_ok():
    pb = PointBuffer(lon=1.0, lat=2.0, buffer_m=100.0)
    pb.validate()


def test_pointbuffer_validate_zero_buffer():
    pb = PointBuffer(lon=1.0, lat=2.0, buffer_m=0.0)
    with pytest.raises(SpecError, match="buffer_m must be positive"):
        pb.validate()


def test_pointbuffer_validate_negative_buffer():
    pb = PointBuffer(lon=1.0, lat=2.0, buffer_m=-50.0)
    with pytest.raises(SpecError, match="buffer_m must be positive"):
        pb.validate()


def test_pointbuffer_validate_non_4326_crs():
    pb = PointBuffer(lon=1.0, lat=2.0, buffer_m=100.0, crs="EPSG:3857")
    with pytest.raises(SpecError, match="EPSG:4326"):
        pb.validate()


# ══════════════════════════════════════════════════════════════════════
# TemporalSpec
# ══════════════════════════════════════════════════════════════════════


def test_temporal_spec_year():
    ts = TemporalSpec.year(2024)
    ts.validate()
    assert ts.mode == "year"
    assert ts.year == 2024


def test_temporal_spec_range():
    ts = TemporalSpec.range("2022-01-01", "2022-06-01")
    ts.validate()
    assert ts.mode == "range"
    assert ts.start == "2022-01-01"
    assert ts.end == "2022-06-01"


def test_temporal_spec_range_has_no_year_value():
    """The ``year`` constructor must not leak in as the field's default value."""
    ts = TemporalSpec.range("2022-01-01", "2022-06-01")
    assert ts.year is None
    assert TemporalSpec(mode="range", start="2022-01-01", end="2022-06-01").year is None
    assert TemporalSpec.year(2024) == TemporalSpec(mode="year", year=2024)


def test_temporal_spec_at_builds_a_range_around_the_frame_dates():
    ts = TemporalSpec.at("2022-04-03", "2022-04-13", "2022-09-30")
    ts.validate()
    assert ts.mode == "range"
    assert (ts.start, ts.end) == ("2022-04-03", "2022-10-01")  # end-exclusive
    assert ts.dates == ("2022-04-03", "2022-04-13", "2022-09-30")


def test_temporal_spec_at_accepts_a_list_and_date_objects():
    from datetime import date, datetime

    ts = TemporalSpec.at([date(2022, 4, 3), datetime(2022, 4, 13, 10, 30), "2022-05-01T00:00:00"])
    assert ts.dates == ("2022-04-03", "2022-04-13", "2022-05-01")
    assert TemporalSpec.at("2022-04-03").dates == ("2022-04-03",)


@pytest.mark.parametrize(
    "dates, match",
    [
        ((), "at least one date"),
        (("2022-04-13", "2022-04-03"), "strictly increase"),
        (("2022-04-03", "2022-04-03"), "strictly increase"),
        (("2022/04/03",), "ISO dates"),
    ],
)
def test_temporal_spec_at_rejects_bad_dates(dates, match):
    with pytest.raises(SpecError, match=match):
        TemporalSpec.at(*dates)


def test_temporal_spec_dates_must_lie_inside_the_window():
    ts = TemporalSpec(mode="range", start="2022-01-01", end="2022-02-01", dates=("2022-02-01",))
    with pytest.raises(SpecError, match=r"inside \[start, end\)"):
        ts.validate()


def test_temporal_spec_dates_require_range_mode():
    ts = TemporalSpec(mode="year", year=2022, dates=("2022-03-01",))
    with pytest.raises(SpecError, match="mode='range'"):
        ts.validate()


def test_temporal_spec_dates_list_is_stored_as_a_hashable_tuple():
    ts = TemporalSpec(mode="range", start="2022-01-01", end="2022-02-01", dates=["2022-01-05"])
    assert ts.dates == ("2022-01-05",)
    assert {ts: 1}[TemporalSpec(**{**ts.__dict__, "dates": ["2022-01-05"]})] == 1
    # same window, with vs without frame dates -> different specs
    assert TemporalSpec.at("2022-01-05", "2022-01-20") != TemporalSpec.range(
        "2022-01-05", "2022-01-21"
    )


def test_temporal_spec_constructor_normalizes_dates_like_at():
    from datetime import date, datetime

    ts = TemporalSpec(
        mode="range",
        start="2022-01-01",
        end="2022-02-01",
        dates=(date(2022, 1, 5), datetime(2022, 1, 9, 10, 30), "2022-01-12T08:00:00"),
    )
    assert ts.dates == ("2022-01-05", "2022-01-09", "2022-01-12")
    assert ts == TemporalSpec(
        mode="range",
        start="2022-01-01",
        end="2022-02-01",
        dates=("2022-01-05", "2022-01-09", "2022-01-12"),
    )


@pytest.mark.parametrize(
    "dates, match",
    [
        ("2022-01-05", "sequence of dates"),
        (5, "sequence of dates"),
        (("2022/01/05",), "ISO dates"),
    ],
)
def test_temporal_spec_constructor_rejects_malformed_dates(dates, match):
    with pytest.raises(SpecError, match=match):
        TemporalSpec(mode="range", start="2022-01-01", end="2022-02-01", dates=dates)


def test_temporal_spec_year_missing():
    ts = TemporalSpec(mode="year", year=None)
    with pytest.raises(SpecError, match="requires year"):
        ts.validate()


def test_temporal_spec_range_missing_start():
    ts = TemporalSpec(mode="range", start=None, end="2022-06-01")
    with pytest.raises(SpecError, match="requires start and end"):
        ts.validate()


def test_temporal_spec_range_missing_end():
    ts = TemporalSpec(mode="range", start="2022-01-01", end=None)
    with pytest.raises(SpecError, match="requires start and end"):
        ts.validate()


def test_temporal_spec_invalid_mode():
    ts = TemporalSpec(mode="oops")
    with pytest.raises(SpecError, match="Unknown TemporalSpec mode"):
        ts.validate()


def test_temporal_spec_range_bad_date_format():
    ts = TemporalSpec.range("2022/01/01", "2022-06-01")
    with pytest.raises(SpecError, match="ISO dates"):
        ts.validate()


def test_temporal_spec_range_start_must_be_before_end():
    ts = TemporalSpec.range("2022-06-01", "2022-06-01")
    with pytest.raises(SpecError, match="start < end"):
        ts.validate()


def test_temporal_spec_year_out_of_range():
    ts = TemporalSpec.year(0)
    with pytest.raises(SpecError, match="\\[1, 9999\\]"):
        ts.validate()


# ══════════════════════════════════════════════════════════════════════
# OutputSpec
# ══════════════════════════════════════════════════════════════════════


def test_output_spec_grid():
    grid = OutputSpec.grid()
    assert grid.mode == "grid"
    assert grid.grid_orientation == "north_up"


def test_output_spec_pooled_mean():
    pooled = OutputSpec.pooled()
    assert pooled.mode == "pooled"
    assert pooled.pooling == "mean"


def test_output_spec_pooled_max():
    pooled = OutputSpec.pooled(pooling="max")
    assert pooled.pooling == "max"


def test_output_spec_grid_default_scale():
    grid = OutputSpec.grid(grid_orientation="native")
    assert grid.grid_orientation == "native"


def test_output_spec_grid_rejects_scale_m():
    with pytest.raises(SpecError, match="OutputSpec.scale_m is no longer supported"):
        OutputSpec.grid(scale_m=20)


def test_output_spec_pooled_rejects_scale_m():
    with pytest.raises(SpecError, match="OutputSpec.scale_m is no longer supported"):
        OutputSpec.pooled(scale_m=20)


# ══════════════════════════════════════════════════════════════════════
# SensorSpec
# ══════════════════════════════════════════════════════════════════════


def test_sensor_spec_defaults():
    s = SensorSpec(collection="COPERNICUS/S2_SR_HARMONIZED", bands=("B4", "B3", "B2"))
    assert s.scale_m == 10
    assert s.cloudy_pct == 30
    assert s.fill_value == 0.0
    assert s.composite == "median"
    assert s.s1_require_iw is True
    assert s.s1_relax_iw_on_empty is True
    assert s.check_input is False
    assert s.check_raise is True
    assert s.check_save_dir is None


def test_sensor_spec_custom():
    s = SensorSpec(
        collection="C",
        bands=("B1",),
        scale_m=20,
        cloudy_pct=10,
        fill_value=-9999.0,
        composite="mosaic",
        s1_require_iw=False,
        s1_relax_iw_on_empty=False,
        check_input=True,
        check_raise=False,
        check_save_dir="/tmp/out",
    )
    assert s.scale_m == 20
    assert s.fill_value == -9999.0
    assert s.s1_require_iw is False
    assert s.s1_relax_iw_on_empty is False
    assert s.check_input is True
    assert s.check_raise is False
    assert s.check_save_dir == "/tmp/out"


# ══════════════════════════════════════════════════════════════════════
# InputPrepSpec
# ══════════════════════════════════════════════════════════════════════


def test_input_prep_spec_resize_defaults():
    s = InputPrepSpec.resize()
    assert s.mode == "resize"
    assert s.tile_size is None
    assert s.tile_stride is None
    assert s.max_tiles == 64
    assert s.max_tiles_hard == 1024
    assert s.pad_edges is True


def test_input_prep_spec_tile_defaults():
    s = InputPrepSpec.tile(tile_size=224)
    assert s.mode == "tile"
    assert s.tile_size == 224
    assert s.tile_stride is None
    assert s.max_tiles == 64
    assert s.max_tiles_hard == 1024
    assert s.pad_edges is True


def test_input_prep_spec_tile_custom():
    s = InputPrepSpec.tile(
        tile_size=128, tile_stride=64, max_tiles=4, max_tiles_hard=16, pad_edges=False
    )
    assert s.tile_size == 128
    assert s.tile_stride == 64
    assert s.max_tiles == 4
    assert s.max_tiles_hard == 16
    assert s.pad_edges is False


def test_input_prep_spec_auto_defaults():
    s = InputPrepSpec.auto()
    assert s.mode == "auto"
    assert s.tile_size is None
    assert s.tile_stride is None
    assert s.max_tiles == 64
    assert s.max_tiles_hard == 1024
    assert s.pad_edges is True


def test_input_prep_spec_auto_custom():
    s = InputPrepSpec.auto(tile_size=256, max_tiles=16, pad_edges=False)
    assert s.tile_size == 256
    assert s.max_tiles == 16
    assert s.pad_edges is False
