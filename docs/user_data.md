# API: User-Provided Data

You already have imagery — patches from your own dataset, exported GeoTIFFs, a training cube on disk. This page covers the bring-your-own-data API: computing embeddings from that imagery directly, with no provider fetch and no provider auth.

Related pages: [API: Embedding](api_embedding.md), [API: Specs and Data Structures](api_specs.md), [Spatial ROI Handling](spatial_roi.md).

!!! abstract "The one idea"
    You **register** each piece of imagery once as a `UserData` — the pixels plus everything that describes them: which collection they came from, one band name per channel, and where/when they were acquired. From then on, embedding takes only a model name. The declaration, not the array shape, is the contract: a model whose bands your declaration covers gets its channels sliced out automatically; a model it cannot satisfy is **refused with the exact reason**, never served silently wrong data.

---

## The two-step flow

```mermaid
flowchart LR
    REG["1. Register\nUserData(pixels, collection,\nbands, spatial, temporal)"] --> MATCH["2. Match\ndeclaration vs the model's\ninput sensor"]
    MATCH -->|covers all bands| SLICE["slice + reorder\nchannels to model order"] --> EMB["Embedding"]
    MATCH -->|"missing band /\nwrong collection"| REFUSE["ModelError\nnaming what is missing"]
```

Every on-the-fly model declares an input sensor (a collection plus an ordered band list), and your declaration is matched against it per request.

**Superset data is accepted.** If your declaration covers all bands the model needs, the needed channels are sliced out and reordered automatically. One 12-band Sentinel-2 L2A cube serves models that need 3, 6, or 10 of those bands — `agrifm` takes its 10, an RGB model takes `B4/B3/B2`, all from the same declaration. Band aliases resolve the same way provider fetches resolve them (`"RED"` → `"B4"`, `"NIR_NARROW"` → `"B8A"`, …).

**Insufficient data is refused.** A collection mismatch (e.g. S2 data offered to a MODIS model) or a missing band raises `ModelError` naming exactly what is missing. Precomputed models (`tessera`, `gse`, `copernicus`) are always refused — they have no imagery input. Call [`list_models_for_data`](#list_models_for_data) to see the verdict for every catalog model up front.

!!! warning "Values must be raw provider units"
    Pass exactly what a provider fetch would return — for Sentinel-2 L2A that is surface-reflectance DN in `0..10000`, **not** reflectance rescaled to `0..1`. Per-model normalization stays inside each embedder, so you never need to know a model's normalization; but data that looks already normalized (max ≤ 1.5 on an S2 declaration) triggers a `UserWarning`, because it would otherwise produce silently wrong embeddings.

---

## UserData

```python
from rs_embed import UserData

UserData(
    data: np.ndarray,                      # [C,H,W] or [T,C,H,W], raw provider values
    collection: str,                       # product name ("s2_l2a", "s2") or collection id
    spatial: SpatialSpec | None = None,    # where the imagery is (PointBuffer / BBox)
    bands: tuple[str, ...] | None = None,  # one band name per channel; None = canonical order
    temporal: TemporalSpec | None = None,  # when the imagery was acquired
    scale_m: int | None = None,            # optional nominal pixel size, provenance only
    crs: str | None = None,                # CRS of the pixel grid, e.g. "EPSG:32616" (with transform)
    transform: Affine | None = None,       # pixel -> CRS affine (rasterio convention)
)

UserData.from_raster(path, *, collection, bands=None, temporal=None)  # reads pixels + crs + transform
```

**`collection` names the sensor product — and thereby the units.** Product names and their aliases resolve to collection ids: `"s2_l2a"` / `"s2"` / `"sentinel-2"` → `COPERNICUS/S2_SR_HARMONIZED`; `"s2_l1c"` / `"s2_toa"` → `COPERNICUS/S2_HARMONIZED`; `"s1"` / `"sentinel-1"` → `COPERNICUS/S1_GRD`. Full collection ids pass through unchanged. The registry of products and aliases is `rs_embed.core.products`. `galileo`, `dofa`, `wildsat` and `satmaepp` (`modality="s2_10b"`) take S2 L1C and accept L2A; the other S2 models take L2A and refuse L1C (see [Products](#products)).

**`bands` may be omitted only for the canonical case.** An S2 L2A declaration with exactly 12 channels defaults to the canonical order `B1, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B11, B12`, and an S2 L1C declaration with exactly 13 channels to the same order with `B10` after `B9`. Any other channel count, order, or collection must name its bands — band identity is never guessed from channel count.

**`spatial` and `temporal` travel with the data**, because they describe *this imagery* (where it is, when it was acquired), not the API call. Both are optional, but supply them whenever you have them: models that condition on time read `temporal`, and models whose forward pass conditions on geometry (lat/lon or GSD encodings: `clay`, `prithvi`) **refuse** declarations without a location — coordinates are never fabricated. Everything else accepts ungeoreferenced data and merely loses location provenance in the metadata.

**`crs` + `transform` make the declaration georeferenced.** Provider fetches hand every model pixels on one common grid — EPSG:3857 at the model's `scale_m` (see [Spatial ROI Handling](spatial_roi.md)). A raster declared with its CRS and affine is put on that same grid before embedding (nearest-neighbour, so values stay exact), and its footprint stands in for `spatial` when none is given. `UserData.from_raster(...)` reads all three from a GeoTIFF with `rasterio` (an optional dependency), so the projection is detected rather than declared by hand. Without `crs`, the array is fed as-is and assumed to already be on the common grid. A UTM raster whose footprint spills into a neighbouring zone triggers a `UserWarning` (distortion grows past the zone edge). `meta["user_input"]["projection"]` records what happened (`crs`, `output_crs`, `grid_hw`, `transform`, ...).

!!! note "Multi-frame arrays"
    A `[T,C,H,W]` array is only meaningful for time-series models (`galileo`, `prithvi`, `olmoearth`, `anysat`, `agrifm`); single-frame models reject it.

!!! tip "Declare when each frame was acquired"
    Pass `temporal=TemporalSpec.at("2022-04-03", "2022-04-13", ...)` with one date per frame, in frame order (a `[C,H,W]` image takes one date). Models that encode acquisition time (`galileo`, `prithvi`, `olmoearth`, `anysat`, `clay`) then encode those dates; `meta["frame_dates"]` records what they used and `meta["frame_dates_source"]` is `"acquisition"`. With only a window, a multi-frame array's dates are derived from the window (`"window"`; see [Frame dates](temporal_sampling.md#frame-dates)), and a `UserWarning` says so — a stack of individual scenes is rarely evenly spaced.

---

## Functions

### get_embedding_from_data

A complete example, starting from a file on disk. Say you have a Sentinel-2 L2A patch saved as a GeoTIFF — 12 bands in the canonical order, raw surface-reflectance DN:

```python
from rs_embed import UserData, get_embedding_from_data
from rs_embed.core.specs import TemporalSpec

# 1+2. Register the file: pixels, CRS and affine are read from it (needs rasterio),
#      so the footprint is detected and the raster is aligned to the common grid.
data = UserData.from_raster(
    "maize_field_2022.tif",
    collection="s2",
    temporal=TemporalSpec.range("2022-06-01", "2022-09-01"),
)

# 3. Embed — just name the model.
emb = get_embedding_from_data("olmoearth", data)

print(emb.data.shape)                # pooled feature vector, shape [D]
print(emb.meta["user_input"])        # which bands/channels were actually used
```

If your data is already a numpy array (e.g. one sample from a training dataset), build `UserData(data=pixels, collection="s2", spatial=..., temporal=...)` directly — anything `[C,H,W]` in raw provider units works as `data=`; add `crs=` and `transform=` when you know them so the array is aligned to the common grid like a fetch would be.

Returns one `Embedding`. `meta["user_input"]` records the declaration and the channel selection actually fed to the model (`declared_bands`, `bands_used`, `channel_indices`), and `meta["input_prep"]` records how the array was sized (see [Input size handling](#input-size-handling)).

### get_embeddings_batch_from_data

Continuing the example above — a whole directory of patches into one feature matrix:

```python
from pathlib import Path

import numpy as np

from rs_embed import get_embeddings_batch_from_data

datas = [
    UserData.from_raster(
        str(path),
        collection="s2",
        temporal=TemporalSpec.range("2022-06-01", "2022-09-01"),
    )
    for path in sorted(Path("patches/").glob("*.tif"))
]

embs = get_embeddings_batch_from_data("olmoearth", datas, batch_size=16)

X = np.stack([e.data for e in embs])   # [N, D] — ready for sklearn, clustering, ...
```

Each item is matched independently and carries its own `spatial` / `temporal`, so one batch can mix locations, dates, and even band orders. Items sharing a temporal (window and declared frame dates) are dispatched together (models with true batching benefit); results always come back in input order.

!!! tip "Fitting your GPU with `batch_size`"
    `batch_size` caps how many items reach one model forward batch — set a small value for a small GPU. Models keep their own per-device internal default (e.g. `clay` 32 on CUDA / 4 on CPU) as a further cap, so `batch_size` lowers but does not raise a model's forward batch; to raise it, use the model's `RS_EMBED_<MODEL>_BATCH_SIZE` environment variable.

### list_models_for_data

```python
from rs_embed import list_models_for_data

report = list_models_for_data(data)
[r["model"] for r in report if r["compatible"]]
```

Runs the same matching against every catalog model without loading weights. Each entry has `model`, `modality` (the `modality=` to pass, `None` for the default; a model with several modalities is reported under the one that serves the data best), `compatible` (every check passes), `match` (how the declared product matches the model's, `"exact"`, `"accepted"` or `"incompatible"`, see [Products](#products), whether or not the other checks pass), `warning` (set for an accepted substitute), `bands_used`, and `reason` (why the model is incompatible).

---

## Products

`collection` names a product (see `rs_embed.core.products`): S2 L1C (`s2_l1c`, top-of-atmosphere reflectance), S2 L2A (`s2_l2a`, surface reflectance), S1 GRD in dB (`s1_grd`) or linear power (`s1_grd_float`). Each model takes one product per modality, and may also accept others of the same sensor family. A declaration matches a model in one of three ways:

| Match | When | Result |
| ----- | ---- | ------ |
| `exact` | The data is the model's own product | Runs |
| `accepted` | The model also accepts the data's product | Runs with a `ProductShiftWarning`: the model was built for its own product, so embeddings may differ |
| `incompatible` | Any other product | `ModelError` naming the model's product and the ones it accepts |

`meta["user_input"]` records `product` (the data's), `model_product` (the model's) and `product_match`; `meta["source"]` and `meta["product"]` describe the data that was embedded.

---

## Input size handling

User data follows the package-wide `input_prep` policy, defaulting to **`"tile"`** — the same fairness semantics as the provider-fetch path (see [Spatial ROI Handling](spatial_roi.md) and the *Input size* column in [Models Overview](models.md)).

**Larger than the model's input size — tiled, not squashed.** The array is cut into model-native tiles at its own resolution, each tile embedded, and the outputs stitched. Every model sees the full detail regardless of its input size: a 256×256 patch reaches `clay` as one 256-px pass and `galileo` as a 4×4 grid of 64-px tiles, instead of `galileo` silently losing 15/16 of the pixels to a resize. Pass `input_prep="resize"` for one-step downsampling instead (faster, lossy); `meta["input_prep"]` records which path ran.

**At or below the model's input size — straight through.** There is nothing to tile: the array goes to the embedder, which resizes up if needed (`prithvi` can pad instead via `RS_EMBED_PRITHVI_PREP=pad`). Very small arrays run fine but carry only the information your pixels have — expect weak embeddings below roughly half the model's input size.

**Non-square — tiling handles it cleanly.** Edge tiles are padded and the outputs cropped back. Under `"resize"`, a plain resize distorts the aspect ratio — another reason to keep the tile default for non-square patches.

!!! note "Flexible-size models run your data natively"
    `olmoearth` (FlexiViT) accepts any patch-divisible input size, so your data is consumed **natively by default** — a 512×512 patch runs as one seamless pass instead of a 2×2 tile mosaic, with no configuration needed (the side length is snapped up to a patch multiple). Passing an explicit `image_size` in model kwargs restores fixed-size behavior (larger inputs tile at it).

!!! warning "Very large native passes"
    A flexible-size native pass beyond **512 px** emits a warning: attention cost grows quadratically with token count, so very large patches can be slow or exhaust GPU memory. Tile them via `input_prep=InputPrepSpec(mode="tile", tile_size=...)` or downsample via `"resize"`.

---

## Refusal semantics

| Situation | Result |
| --------- | ------ |
| Declaration covers all model bands | Accepted; channels sliced/reordered |
| Missing band(s) | `ModelError` listing the missing band names |
| Data of a product the model accepts as a substitute | Runs with a `ProductShiftWarning` |
| Data of any other product | `ModelError` naming the model's product and the products it accepts |
| Precomputed model | `ModelError` (no imagery input) |
| Channel count ≠ declared bands | `SpecError` from `UserData.validate()` |
| `bands=None` outside the canonical case | `SpecError` (declare bands explicitly) |
| Missing `spatial` (and no `crs`/`transform`) on a georef-conditioned model (`clay`, `prithvi`) | `ModelError` (coordinates are never fabricated) |
| `crs` without `transform` (or vice versa), or a non-affine `transform` | `SpecError` |
| S2 values look normalized (max ≤ 1.5) | `UserWarning`, request still runs |
