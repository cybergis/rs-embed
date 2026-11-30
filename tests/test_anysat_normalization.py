import numpy as np
import pytest

from rs_embed.core.errors import ModelError
from rs_embed.embedders import onthefly_anysat as an

# Clay v1.5 metadata.yaml sentinel-2-l2a statistics, B2..B12 order.
_GLOBAL_L2A_MEAN = [1105.0, 1355.0, 1552.0, 1887.0, 2422.0, 2630.0, 2743.0, 2785.0, 2388.0, 1835.0]
_GLOBAL_L2A_STD = [1809.0, 1757.0, 1888.0, 1870.0, 1732.0, 1697.0, 1742.0, 1648.0, 1470.0, 1379.0]

# TreeSatAI-TS S2 statistics published in upstream AnySat demo.ipynb.
_TS_MEAN = [
    4304.33,
    4159.27,
    4057.78,
    4328.95,
    4571.22,
    4644.87,
    4837.25,
    4700.26,
    2823.26,
    2319.97,
]
_TS_STD = [3538.0, 3324.23, 3270.07, 3250.53, 2897.39, 2754.5, 2821.52, 2625.95, 1731.56, 1549.30]

_FIXED_STATS = {
    "global_l2a_stats": (_GLOBAL_L2A_MEAN, _GLOBAL_L2A_STD),
    "treesatai_stats": (_TS_MEAN, _TS_STD),
}


def test_default_normalization_is_global_l2a_stats(monkeypatch):
    monkeypatch.delenv("RS_EMBED_ANYSAT_NORM", raising=False)
    cfg = an._resolve_anysat_runtime_config(model_config=None)
    assert cfg["norm_mode"] == "global_l2a_stats"
    assert an.AnySatEmbedder().describe()["defaults"]["normalization"] == "global_l2a_stats"


@pytest.mark.parametrize("mode", sorted(_FIXED_STATS))
def test_fixed_stats_mode_is_a_per_band_zscore(mode):
    mean, std = (np.array(v) for v in _FIXED_STATS[mode])
    k = np.linspace(-1.0, 1.0, 10)
    x = np.broadcast_to((mean + k * std)[None, :, None, None], (2, 10, 3, 3)).astype(np.float32)
    out = an._normalize_series(x, mode=mode)
    np.testing.assert_allclose(out[0, :, 0, 0], k, atol=1e-4)


@pytest.mark.parametrize("mode", sorted(_FIXED_STATS))
def test_fixed_stats_keep_absolute_level_across_tiles(mode):
    # A per-tile z-score maps a dark and a bright tile to the same values; fixed
    # dataset statistics keep them apart.
    dark = np.full((1, 10, 4, 4), 500.0, dtype=np.float32)
    dark[..., 0, 0] = 700.0
    bright = dark * 4.0
    fixed = [an._normalize_series(t, mode=mode) for t in (dark, bright)]
    tile = [an._normalize_series(t, mode="per_tile_zscore") for t in (dark, bright)]
    np.testing.assert_allclose(tile[0], tile[1], atol=1e-5)
    assert np.abs(fixed[0] - fixed[1]).min() > 0.1


def test_fixed_stats_reject_wrong_channel_count():
    with pytest.raises(ModelError, match="C=10"):
        an._normalize_series(np.zeros((1, 6, 4, 4), dtype=np.float32), mode="global_l2a_stats")


def test_unknown_mode_lists_choices():
    with pytest.raises(ModelError, match="global_l2a_stats, treesatai_stats"):
        an._normalize_series(np.zeros((1, 10, 4, 4), dtype=np.float32), mode="dataset_stats")


def test_a_single_image_is_one_frame_and_a_series_keeps_its_length():
    """Shared by galileo/anysat/agrifm: frames are never repeated or truncated."""
    from rs_embed.tools.normalization import coerce_input_to_tchw

    chw = np.full((10, 4, 4), 20000.0, dtype=np.float32)
    out = coerce_input_to_tchw(chw, expected_channels=10, model_name="m")
    assert out.shape == (1, 10, 4, 4) and float(out.max()) == 10000.0  # clipped
    series = np.ones((5, 10, 4, 4), dtype=np.float32)
    assert coerce_input_to_tchw(series, expected_channels=10, model_name="m").shape[0] == 5
    with pytest.raises(ModelError, match="C=10"):
        coerce_input_to_tchw(np.ones((3, 4, 4)), expected_channels=10, model_name="m")
