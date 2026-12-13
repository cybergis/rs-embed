"""Live Earth Search checks for the STAC provider (opt-in, needs network).

Run with::

    RS_EMBED_LIVE_STAC=1 pytest tests/test_stac_provider_live.py

Reads anonymous public COGs from ``s3://sentinel-cogs`` (us-west-2); a small ROI
keeps it to a few MB.
"""

import os

import numpy as np
import pytest

from rs_embed.core.specs import BBox, SensorSpec, TemporalSpec
from rs_embed.providers.stac import StacProvider
from rs_embed.tools.projection import common_grid

_LIVE = pytest.mark.skipif(
    os.environ.get("RS_EMBED_LIVE_STAC") != "1",
    reason="live STAC test; set RS_EMBED_LIVE_STAC=1",
)

# Lake Burley Griffin, Canberra: water + vegetation.
ROI = BBox(149.085, -35.298, 149.105, -35.288)
WINDOW = TemporalSpec.range("2024-01-15", "2024-02-05")


@_LIVE
def test_s2_patch_matches_common_grid_and_harmonized_scale():
    pytest.importorskip("odc.stac")
    p = StacProvider()
    p.ensure_ready()
    sensor = SensorSpec("COPERNICUS/S2_SR_HARMONIZED", ("B3", "B8"), cloudy_pct=20)
    x = p.fetch_sensor_patch_chw(spatial=ROI, temporal=WINDOW, sensor=sensor)
    g = common_grid(ROI, scale_m=10)
    assert x.shape == (2, g.height, g.width)
    assert np.isfinite(x).all() and x.max() <= 10000.0
    # Lake pixels are dark in NIR on the harmonized scale (DN ~ 0-300, not ~1000+).
    assert np.percentile(x[1][x[1] > 0], 5) < 500.0


@_LIVE
def test_list_acquisitions():
    pytest.importorskip("odc.stac")
    acq = StacProvider().list_acquisitions(
        spatial=ROI, temporal=WINDOW, collection="sentinel-2-l2a"
    )
    assert acq and all(a.date >= "2024-01-15" and a.date < "2024-02-05" for a in acq)


@_LIVE
@pytest.mark.skipif(
    os.environ.get("RS_EMBED_LIVE_STAC_REQUESTER_PAYS") != "1",
    reason="needs AWS credentials and bills the reader; set RS_EMBED_LIVE_STAC_REQUESTER_PAYS=1",
)
def test_s2_l1c_requester_pays_patch():
    pytest.importorskip("odc.stac")
    sensor = SensorSpec("COPERNICUS/S2_HARMONIZED", ("B2", "B8"), cloudy_pct=20)
    x = StacProvider().fetch_sensor_patch_chw(spatial=ROI, temporal=WINDOW, sensor=sensor)
    assert x.shape[0] == 2 and np.isfinite(x).all() and x.max() > 0
