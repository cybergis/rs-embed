# AgriFM (`agrifm`)

## Quick Facts

| Field                | Value                                                                 |
| -------------------- | --------------------------------------------------------------------- |
| Model ID             | `agrifm`                                                              |
| Family / Backbone    | AgriFM (vendored Video Swin runtime + checkpoint loader)              |
| Adapter type         | `on-the-fly`                                                          |
| Model config keys    | `max_frames` (default: `16`)                                          |
| Training alignment   | High when `max_frames`, normalization, and checkpoint version are fixed |

!!! success "AgriFM In 30 Seconds"
    AgriFM is a Video-Swin-style temporal backbone trained on Sentinel-2 time series for agricultural/crop targets, and in `rs-embed` it fits best when you want a multi-frame S2 stack turned into a pooled vector or a model feature-map grid.

    In `rs-embed`, its most important characteristics are:

    - provider fetches take one real scene per 5 days of the window, at most `max_frames` (default 16); your own `TCHW` keeps its `T` and a `CHW` image is one frame: see [Input Contract](#input-contract)
    - crop-oriented AgriFM S2 normalization statistics (`agrifm_stats`) as the default path: see [Environment Variables / Tuning Knobs](#environment-variables-tuning-knobs)
    - model feature-grid output `(D,H,W)` rather than a ViT patch-token reshape: see [Output Semantics](#output-semantics)

---

## Input Contract

| Field                 | Value                                                                              |
| --------------------- | ---------------------------------------------------------------------------------- |
| Backend               | provider only (`gee` / `auto`)                                                     |
| `TemporalSpec`        | `range` recommended — one scene per 5-day bin of the window, at most `max_frames`  |
| Default collection    | `COPERNICUS/S2_SR_HARMONIZED`                                                      |
| Default bands (order) | `B2, B3, B4, B8, B5, B6, B7, B8A, B11, B12` (10-band; 10 m bands first, AgriFM's own order) |
| Default fetch         | `scale_m=10`, one UTC day per frame (no scene cloud filter), `fill_value=0.0`      |
| `input_chw`           | `CHW` (`C=10`, one frame, `T=1`) **or** `TCHW` (`C=10`, its own `T`); raw SR `0..10000`, channels in the band order above |
| Side inputs           | none (adapter builds the `T`-frame stack from provider fetch)                      |

The window is split into `clamp(window_days // 5, 1, max_frames)` equal bins (`max_frames` default `16`, set with `max_frames=` or `RS_EMBED_AGRIFM_MAX_FRAMES`), and each bin takes, among its days that cover the whole ROI, the least cloudy scene by scene-wide cloud cover, cloudy or not. A bin without a scene gives no frame, so `T` can be smaller. AgriFM takes no dates; `meta["frame_dates"]` records the scenes taken (see [Temporal Sampling](../temporal_sampling.md)). Values are clipped to raw S2 SR range `0..10000` before normalization.

---

## Preprocessing Pipeline

!!! tip "Tiling is the default — resize is also available"
    `input_prep=None`/`"auto"` tiles large ROIs by default to preserve spatial detail; pass `input_prep="resize"` to downsample the whole ROI to the model's input size in a single forward pass instead. See [Choosing Settings](../choosing_settings.md#input-preparation-resize-vs-tile).

```mermaid
flowchart LR
    INPUT["S2 10-band TCHW\n(coerce to T frames)"] --> PREP["Normalize → resize\nall frames 224×224"]
    PREP --> FWD["Video-Swin forward\n→ feature grid"]
    FWD --> POOL["pooled: spatial mean/max"]
    FWD --> GRID["grid: (D,H,W)"]
```

---

## Architecture Concept

```mermaid
flowchart LR
    subgraph Input
        F["S2 10-band"] --> T{Temporal?}
        T -- "multi-frame TCHW" --> USE["Use as-is\n(its own T)"]
        T -- "single-frame CHW" --> REP["One frame\n(T=1)"]
    end
    subgraph "Video-Swin Backbone"
        USE --> VS["Video-Swin\nencoder"]
        REP --> VS
    end
    subgraph "Output (feature-map, not patch tokens)"
        VS --> POOL["pooled:\nspatial mean/max"]
        VS --> GRID["grid: (D,H,W)\nfeature-map"]
    end
```

---

## Environment Variables / Tuning Knobs

### Temporal / preprocessing

| Env var                         | Default        | Effect                                   |
| ------------------------------- | -------------- | ---------------------------------------- |
| `RS_EMBED_AGRIFM_MAX_FRAMES`    | `16`           | Most frames per window (`max_frames=` wins); the old `RS_EMBED_AGRIFM_FRAMES` is read with a `FutureWarning` |
| `RS_EMBED_AGRIFM_IMG`           | `224`          | Resize target image size                 |
| `RS_EMBED_AGRIFM_NORM`          | `agrifm_stats` | `agrifm_stats`, `unit_scale`, or `none`  |
| `RS_EMBED_AGRIFM_FETCH_WORKERS` | `8`            | Provider prefetch workers for batch APIs |

### Checkpoint loading

| Env var                          | Default                    | Effect                         |
| -------------------------------- | -------------------------- | ------------------------------ |
| `RS_EMBED_AGRIFM_CKPT`           | unset                      | Local checkpoint path          |
| `RS_EMBED_AGRIFM_AUTO_DOWNLOAD`  | `1`                        | Allow checkpoint auto-download |
| `RS_EMBED_AGRIFM_CACHE_DIR`      | `~/.cache/rs_embed/agrifm` | Checkpoint cache dir           |
| `RS_EMBED_AGRIFM_CKPT_FILE`      | `AgriFM.pth`               | Cached checkpoint filename     |
| `RS_EMBED_AGRIFM_CKPT_URL`       | project default URL        | Checkpoint download URL        |
| `RS_EMBED_AGRIFM_CKPT_MIN_BYTES` | large-size threshold       | Download validation threshold  |

!!! note "A sub-window without a scene gives no frame"
    Nothing is back-filled: `T` is the number of bins with a scene over the ROI, `meta["n_bins"]` the number of bins, and `meta["frame_dates"]` the scenes taken. Empty bins, and bins whose best scene covers only part of the ROI (the rest is `fill_value`), emit a `UserWarning`. A window without any scene raises an error. See [Temporal Sampling → Data availability](../temporal_sampling.md#data-availability-empty-sub-windows-are-never-silent).

## Output Semantics

**`pooled`**: spatial mean/max pooling over the AgriFM feature grid; metadata records frame count and normalization settings.

**`grid`**: `(D,H,W)` feature-map output from the Video-Swin encoder, not a ViT patch-token reshape.

---

## Examples

### Minimal provider-backed example

```python
from rs_embed import get_embedding, PointBuffer, TemporalSpec, OutputSpec

emb = get_embedding(
    "agrifm",
    spatial=PointBuffer(lon=121.5, lat=31.2, buffer_m=2048),
    temporal=TemporalSpec.range("2022-01-01", "2022-12-31"),
    output=OutputSpec.pooled(),
    backend="gee",
)
```

### Example temporal packaging and normalization tuning

```python
# Example (shell):
export RS_EMBED_AGRIFM_MAX_FRAMES=16
export RS_EMBED_AGRIFM_IMG=224
export RS_EMBED_AGRIFM_NORM=agrifm_stats
```

---

## Paper & Links

- **Publication**: [RSE 2026](https://www.sciencedirect.com/science/article/pii/S0034425726000040)
- **Code**: [flyakon/AgriFM](https://github.com/flyakon/AgriFM)

---

## Reference

- Single-frame `CHW` input is embedded as one frame (`T=1`), as upstream AgriFM takes single-date data; its patch embedding zero-pads time to a multiple of 4, and pretraining used 3–32 frames, so prefer real `TCHW` input.
- Output is a Video-Swin feature-map grid, not ViT patch tokens — the spatial dimensions are backbone-dependent, not `image_size / patch_size`.
- The default normalization (`agrifm_stats`) uses crop-oriented statistics; `unit_scale` may be more appropriate for non-agricultural scenes.
