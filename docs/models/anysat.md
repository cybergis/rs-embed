# AnySat (`anysat`)


## Quick Facts

| Field                | Value                                                               |
| -------------------- | ------------------------------------------------------------------- |
| Model ID             | `anysat`                                                            |
| Family / Backbone    | AnySat (vendored local runtime)                                     |
| Adapter type         | `on-the-fly`                                                        |
| Model config keys    | `variant` (default: `base`; choices: `base`), `max_frames` (default: `16`), `patch_size` (default: `1`), `grid_feature_mode`, `pooled_source` |
| Training alignment   | Medium (depends on frame count, normalization mode, and image size) |

!!! success "AnySat In 30 Seconds"
    AnySat is a JEPA-style foundation model designed to absorb *any* spatial resolution and *any* sensor modality, and in `rs-embed` it runs as a Sentinel-2 multi-frame path: each frame is one real scene, and its `s2_dates` day-of-year side input is each scene's acquisition date — so you are running real temporal sequence modeling, not a single composite.

    In `rs-embed`, its most important characteristics are:

    - one scene per 5 days of the window (at most `max_frames`, default 16), dated by its acquisition day: see [Input Contract](#input-contract)
    - dense sub-patch grid as the default `grid` path, denser than the usual ViT patch grid: see [Output Semantics](#output-semantics)
    - adjustable `patch_size` (pixels per patch side, AnySat's own `patch_size` = 10 m × it) that sets the patch-token grid: see [Patch size](#patch-size)

---

## Input Contract

| Field                 | Value                                                                              |
| --------------------- | ---------------------------------------------------------------------------------- |
| Backend               | provider (`auto` recommended in public API)                                        |
| `TemporalSpec`        | `range` recommended — one scene per 5-day bin of the window, at most `max_frames`  |
| Default collection    | `COPERNICUS/S2_SR_HARMONIZED`                                                      |
| Default bands (order) | `B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12` (10-band)                              |
| Default fetch         | `scale_m=10`, one UTC day per frame (no scene cloud filter), `fill_value=0.0` |
| `input_chw`           | `CHW` (`C=10`, one frame with one date, `T=1`) **or** `TCHW` (`C=10`, its own `T`); raw SR `0..10000` |
| Side inputs           | **required** `s2_dates` `[1,T]` — the DOY of each frame's scene                     |

The window is split into `clamp(window_days // 5, 1, max_frames)` equal bins (`max_frames` default `16`, set with `max_frames=` or `RS_EMBED_ANYSAT_MAX_FRAMES`), and each bin takes, among its days that cover the whole ROI, the least cloudy scene by scene-wide cloud cover, cloudy or not, as AnySat's pretraining series include cloudy scenes. A bin without a scene gives no frame, so `T` can be smaller; `meta["frame_dates"]` lists the scenes taken (see [Temporal Sampling](../temporal_sampling.md)). AnySat's S2 branch assumes 10 m pixels: at another `scale_m` it reads the input at the wrong pixel spacing, and nothing warns about it.

---

## Preprocessing Pipeline

!!! tip "Tiling is the default — resize is also available"
    `input_prep=None`/`"auto"` tiles large ROIs by default to preserve spatial detail; pass `input_prep="resize"` to downsample the whole ROI to the model's input size in a single forward pass instead. See [Choosing Settings](../choosing_settings.md#input-preparation-resize-vs-tile).

```mermaid
flowchart LR
    INPUT["S2 10-band TCHW"] --> PREP["Resize 24×24 → normalize\n→ build side inputs (s2_dates)"]
    PREP --> FWD{AnySat forward}
    FWD -- grid --> DENSE["dense sub-patch\nfeatures (D,H,W)"]
    FWD -- pooled --> POOL["spatial mean/max"]
```

!!! warning "Important constraint"
    The resize target (`RS_EMBED_ANYSAT_IMG`, default `24`) must be divisible by `patch_size`; otherwise the call raises a `ModelError`.

### Normalization

AnySat standardizes every dataset, in pretraining and downstream alike, with fixed per-band mean/std computed once on that dataset's raw DN (upstream `compute_norm_vals`), not per sample. `rs-embed` feeds it global GEE S2 L2A scenes, so by default it uses fixed global L2A statistics. Pick another mode with `RS_EMBED_ANYSAT_NORM`:

| Mode | What it does |
| ---- | ------------ |
| `global_l2a_stats` (default) | `(DN − mean) / std` per band, with Clay v1.5's published global S2 L2A statistics |
| `treesatai_stats` | `(DN − mean) / std` per band, with the TreeSatAI-TS statistics upstream publishes (German forests, 2020, cloudy scenes included) |
| `per_tile_zscore` | z-score per band over each tile's own pixels and frames (the previous default); it removes brightness and spectral differences between tiles |
| `unit_scale` | `clip(DN / 10000, 0, 1)` |
| `none` | raw DN |

On 997 EuroSAT locations fetched as four-frame 2019 summer L2A median-composite series through rs-embed's own GEE path, kNN / linear-probe accuracy (5-fold) was 0.809 / 0.871 for `global_l2a_stats`, 0.766 / 0.851 for `treesatai_stats`, 0.679 / 0.855 for `unit_scale`, and 0.593 / 0.780 for `per_tile_zscore`.

---

## Architecture Concept

```mermaid
flowchart LR
    subgraph "Input (T frames)"
        F["S2 10-band\n× T frames"] --> DOY["Per-frame DOY\n(day-of-year)"]
    end
    subgraph "JEPA Encoder"
        DOY --> FWD["JEPA forward\nwith s2_dates"]
    end
    subgraph "Output Mode"
        FWD --> D["dense (default for grid)\nsub-patch resolution"]
        FWD --> P["patch (default for pooled)\none token per patch"]
        D --> GRID["grid: (D,H,W)\nfiner than patch grid"]
        P --> POOL["pooled:\nspatial mean/max"]
    end
```

---

## Environment Variables / Tuning Knobs

| Env var                          | Default                    | Effect                                                              |
| -------------------------------- | -------------------------- | ------------------------------------------------------------------- |
| `RS_EMBED_ANYSAT_MAX_FRAMES`     | `16`                       | Most frames per window (`max_frames=` wins); the old `RS_EMBED_ANYSAT_FRAMES` is read with a `FutureWarning` |
| `RS_EMBED_ANYSAT_IMG`            | `24`                       | Per-frame resize target (square)                                    |
| `RS_EMBED_ANYSAT_PATCH_SIZE`     | `1`                        | Patch side in pixels (`model_config["patch_size"]` wins)            |
| `RS_EMBED_ANYSAT_NORM`           | `global_l2a_stats`         | Series normalization mode: see [Normalization](#normalization)      |
| `RS_EMBED_ANYSAT_MODEL_SIZE`     | `base`                     | AnySat model size                                                   |
| `RS_EMBED_ANYSAT_GRID_MODE`      | `dense`                    | Grid path native AnySat spatial output (`dense` or `patch`)         |
| `RS_EMBED_ANYSAT_POOLED_SOURCE`  | `patch`                    | Pooled path source (`patch` compatibility pooling or native `tile`) |
| `RS_EMBED_ANYSAT_FLASH_ATTN`     | `0`                        | Enable flash attention path if supported                            |
| `RS_EMBED_ANYSAT_PRETRAINED`     | `1`                        | Load pretrained checkpoint weights                                  |
| `RS_EMBED_ANYSAT_CKPT`           | unset                      | Local checkpoint override                                           |
| `RS_EMBED_ANYSAT_HF_REPO`        | `g-astruc/AnySat`          | Hugging Face repo used for checkpoint download                      |
| `RS_EMBED_ANYSAT_HF_FILE`        | `models/AnySat.pth`        | Checkpoint file inside the Hugging Face repo                        |
| `RS_EMBED_ANYSAT_CACHE_DIR`      | `~/.cache/rs_embed/anysat` | Checkpoint cache dir                                                |
| `RS_EMBED_ANYSAT_CKPT_MIN_BYTES` | adapter threshold          | Download size sanity check                                          |
| `RS_EMBED_ANYSAT_FETCH_WORKERS`  | `8`                        | Provider prefetch workers for batch APIs                            |

!!! note "A sub-window without a scene gives no frame"
    Nothing is back-filled: `T` is the number of bins with a scene over the ROI, `meta["n_bins"]` the number of bins, and `meta["frame_dates"]` the scenes taken. Empty bins, and bins whose best scene covers only part of the ROI (the rest is `fill_value`), emit a `UserWarning`. A window without any scene raises an error. See [Temporal Sampling → Data availability](../temporal_sampling.md#data-availability-empty-sub-windows-are-never-silent).

## Output Semantics

**`pooled`**: defaults to spatial pooling over AnySat's `patch` grid; pass `pooled_source="tile"` (or `RS_EMBED_ANYSAT_POOLED_SOURCE=tile`) to use the native AnySat tile embedding instead. For a rectangular ROI the tile mode mean-pools the ROI's patch tokens from the same forward (see [Pooled output for an ROI sub-window](../spatial_roi.md#pooled-output-for-an-roi-sub-window)).

**`grid`**: defaults to AnySat `dense` sub-patch features `(D,H,W)`; pass `grid_feature_mode="patch"` (or `RS_EMBED_ANYSAT_GRID_MODE=patch`) to recover the older patch-grid behavior.

### Patch size

AnySat is trained across patch sizes, so the patch is a free knob, like `patch_size` on `olmoearth` and `RS_EMBED_THOR_PATCH_SIZE` on `thor`. In `rs-embed` it is given in pixels per patch side: `model_config={"patch_size": 2}` (or `RS_EMBED_ANYSAT_PATCH_SIZE=2`) calls AnySat with its own `patch_size=20` (meters at its nominal 10 m S2 resolution). It does not follow `sensor.scale_m`, which only sets the fetch resolution.

At the default `image_size=24`:

| `patch_size` | AnySat `patch_size` | `patch` grid | `dense` grid | `tile` |
| ------------ | ------------------- | ------------ | ------------ | ------ |
| `1` (default) | `10`               | `24×24`      | `24×24`      | `(768,)` |
| `2`          | `20`                | `12×12`      | `24×24`      | `(768,)` |
| `3`          | `30`                | `8×8`        | `24×24`      | `(768,)` |
| `4`          | `40`                | `6×6`        | `24×24`      | `(768,)` |

Larger patches mean fewer tokens and coarser patch-grid / patch-pooled output. The `dense` grid stays at pixel resolution: each pixel carries its patch token next to its own sub-patch feature. `meta` records both `patch_size` (pixels) and `patch_size_m` (the value passed to AnySat).

---

## Examples

### Minimal example

```python
from rs_embed import get_embedding, PointBuffer, TemporalSpec, OutputSpec

emb = get_embedding(
    "anysat",
    spatial=PointBuffer(lon=121.5, lat=31.2, buffer_m=2048),
    temporal=TemporalSpec.range("2022-01-01", "2023-01-01"),
    output=OutputSpec.pooled(),
    backend="auto",
)
```

### Example with temporal/frame tuning (env-controlled)

```python
# Example (shell):
export RS_EMBED_ANYSAT_MAX_FRAMES=16
export RS_EMBED_ANYSAT_NORM=global_l2a_stats
export RS_EMBED_ANYSAT_IMG=24
```

---

## Paper & Links

- **Publication**: [CVPR 2025](https://arxiv.org/abs/2412.14123)
- **Code**: [gastruc/AnySat](https://github.com/gastruc/AnySat)

---

## Reference

- `patch_size` is in pixels; the resize target must be divisible by it — otherwise the call raises immediately.
- The default grid output uses `dense` (sub-patch resolution), which differs from most other models' patch-level grids.
- Single-frame `CHW` input is embedded as one frame (`T=1`), as upstream AnySat embeds single-date S2; it carries no temporal signal.
