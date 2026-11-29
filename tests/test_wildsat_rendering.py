"""WildSAT sees S2 RGB the way SatlasPretrain stored it: ESA's 8-bit L1C TCI."""

import numpy as np
import pytest

from rs_embed.core.errors import ModelError
from rs_embed.embedders import onthefly_wildsat as ws


def _red(raw_2x2, mode):
    """Render a [3,2,2] patch with equal bands at its own size (no resize); red channel."""
    x = np.repeat(np.asarray(raw_2x2, dtype=np.float32)[None], 3, axis=0)
    return ws._raw_chw_to_rgb_u8(x, image_size=2, norm_mode=mode)[..., 0].tolist()


def test_tci_is_the_default_rendering():
    assert ws._WILDSAT_DEFAULT_NORM == "tci"
    assert ws.WildSATEmbedder().describe()["defaults"]["normalization"] == "tci"


def test_tci_maps_l1c_dn_3558_to_255_and_clips():
    assert _red([[-10.0, 1779.0], [3558.0, 9000.0]], "tci") == [[0, 127], [255, 255]]
    assert _red([[np.nan, np.inf], [0.0, 3558.0]], "tci") == [[0, 0], [0, 255]]


def test_tci_subtracts_the_image_minimum_like_wildsat():
    # WildSAT's loaders remove each image's minimum (and divide by
    # max(max, 1), which is 1 on a 0..1 image): TCI 35 and 71 become 0 and 36.
    assert _red([[500.0, 1000.0], [500.0, 1000.0]], "tci") == [[0, 36], [0, 36]]


def test_tci_keeps_a_fixed_gain_where_minmax_stretches_each_tile():
    # A brighter pixel elsewhere in the tile leaves the TCI rendering of the
    # others alone; the previous minmax default rescaled them.
    dim = [[500.0, 1000.0], [500.0, 1000.0]]
    bright = [[500.0, 1000.0], [500.0, 3000.0]]
    assert _red(dim, "tci")[0] == _red(bright, "tci")[0] == [0, 36]
    assert _red(dim, "minmax")[0] != _red(bright, "minmax")[0]


def test_tci_resizes_without_dipping_below_the_darkest_pixel():
    # A dark/bright step (TCI 35 | 255) downsampled 9 -> 4 px: bilinear, as
    # WildSAT's Resize, keeps the minimum at 35, so the bright side lands at
    # 255 - 35. Bicubic would undershoot to 28 and subtract too little.
    x = np.full((3, 9, 9), 500.0, dtype=np.float32)
    x[:, :, 5:] = 3558.0
    out = ws._raw_chw_to_rgb_u8(x, image_size=4, norm_mode="tci")
    assert (int(out.min()), int(out.max())) == (0, 220)


def test_tci_refuses_reflectance_input():
    # A fixed gain would render 0..1 reflectance as a black image.
    with pytest.raises(ModelError, match="already normalized"):
        _red([[0.05, 0.2], [0.3, 0.1]], "tci")


def test_unknown_rendering_is_refused():
    with pytest.raises(ModelError, match="tci, minmax, unit_scale, none"):
        _red([[1.0, 1.0], [1.0, 1.0]], "gamma")
