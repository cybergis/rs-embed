import numpy as np

from rs_embed.core.types import UserData
from rs_embed.embedders import onthefly_agrifm as af
from rs_embed.tools.user_data import match_user_data_to_sensor

_CANONICAL_S2 = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")


def test_agrifm_uses_ten_metre_bands_first():
    assert af._S2_10_BANDS == ["B2", "B3", "B4", "B8", "B5", "B6", "B7", "B8A", "B11", "B12"]
    sensor = af.AgriFMEmbedder._default_sensor()
    assert tuple(sensor.bands) == tuple(af._S2_10_BANDS)


def test_agrifm_nir_stats_sit_on_b8():
    # The config stats are in AgriFM's channel order: B8 (NIR) has the highest mean
    # of the 10 m bands, and B5 (red edge 1) is darker than B6/B7.
    i = {b: k for k, b in enumerate(af._S2_10_BANDS)}
    mean = af._AGRIFM_S2_MEAN
    assert mean[i["B8"]] > max(mean[i["B2"]], mean[i["B3"]], mean[i["B4"]])
    assert mean[i["B5"]] < mean[i["B6"]] < mean[i["B7"]]


def test_user_data_in_canonical_order_is_reordered_for_agrifm():
    data = UserData(
        data=np.zeros((10, 8, 8), dtype=np.float32) + 1000.0,
        collection="s2",
        bands=_CANONICAL_S2,
    )
    idx = match_user_data_to_sensor(data, af.AgriFMEmbedder._default_sensor(), model_name="agrifm")
    assert [_CANONICAL_S2[k] for k in idx] == af._S2_10_BANDS
