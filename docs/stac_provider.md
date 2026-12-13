# STAC provider (no Earth Engine)

`backend="stac"` reads imagery from a STAC API with `pystac-client` and `odc-stac`, so no Earth Engine
account or project is needed. Data are cloud-optimised GeoTIFFs read anonymously from AWS Open Data.

```bash
pip install "rs-embed[stac]"
```

```python
from rs_embed import get_embedding, BBox, TemporalSpec, OutputSpec

emb = get_embedding(
    "olmoearth",
    spatial=BBox(minlon=149.05, minlat=-35.35, maxlon=149.10, maxlat=-35.30),
    temporal=TemporalSpec.range("2024-01-01", "2024-03-01"),
    output=OutputSpec.pooled(),
    backend="stac",
)
```

Set `RS_EMBED_DEFAULT_PROVIDER=stac` to make it the default for `backend="auto"`.

## Sources

| STAC collection | Catalogue | Access |
|---|---|---|
| `sentinel-2-l2a` | Element 84 Earth Search `https://earth-search.aws.element84.com/v1` | anonymous (`s3://sentinel-cogs`) |
| `sentinel-2-l1c` | same catalogue | requester-pays (`s3://sentinel-s2-l1c`); needs AWS credentials |
| `HLSS30_2.0` | NASA CMR-STAC `https://cmr.earthdata.nasa.gov/stac/LPCLOUD` | Earthdata Login in `~/.netrc` |

Models keep asking for their default collection (`COPERNICUS/S2_SR_HARMONIZED`, ...); the provider maps it
to the STAC collection above. Use `RS_EMBED_STAC_URL` or `StacProvider(catalog_url=...)` to point every
source at another catalogue (a private STAC, for example). Models whose default is L1C (`dofa`, `galileo`, `satmaepp`) need AWS credentials, or `fetch=FetchSpec(product="s2_l2a")`, which runs with a `ProductShiftWarning`. Sentinel-1 and Landsat are not supported yet:
their public copies are requester-pays.

## Behaviour that matches the GEE path

- Pixels land on the same EPSG:3857 grid at `scale_m`, resampled with nearest neighbour, and pixels outside the ROI are `fill_value`.
- Scene cloud filtering uses `eo:cloud_cover`; there is no pixel mask. `median` ignores no-data; `mosaic` lets the most recent scene win.
- Sentinel-2 values are harmonized like `*_HARMONIZED`: items of processing baseline 04.00 or later that still carry the +1000 offset have 1000 subtracted (clamped at 0).
  Earth Search v1 items are already shifted (`earthsearch:boa_offset_applied: true`), and their `raster:bands` `offset: -0.1` must not be applied again.
- Multi-frame fetches bin scenes by acquisition date as the GEE provider does, including back-filling and declared dates.

## Options

```python
from rs_embed.providers import get_provider

provider = get_provider("stac", chunks={"x": 1024, "y": 1024}, max_items=200)
```

`chunks` makes `odc.stac.load` lazy and computes on the active Dask scheduler or client.
`max_items` stops a request that would load more scenes than expected.

## Tests

```bash
pytest tests/test_stac_provider.py                              # offline
RS_EMBED_LIVE_STAC=1 pytest tests/test_stac_provider_live.py    # reads public COGs
```
