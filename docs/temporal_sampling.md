# Temporal Sampling

Several on-the-fly models are **multi-temporal**: they were pretrained on a *series* of images over time, not a single scene. In `rs-embed` you only ever pass a `TemporalSpec.range(start, end)` — the adapter decides how many frames `T` to sample from that window and how to space them. This page explains how that decision is made, model by model.

!!! abstract "The one idea"
    A `TemporalSpec.range` is a **window**, not a single date. For multi-temporal models the window is turned into `T` frames whose count and spacing are chosen to match how each model was trained. Wider window → more frames (up to a model-specific cap); a sub-month window collapses to a single composite (`T=1`).

---

## Why the frame count is derived from the window
The temporal models choose `T` from the **window length**, matched to their training cadence, and fall back gracefully when the window is too short (collapse to `T=1`) or too long (cover the whole window but flag it as out-of-distribution). Monthly-cadence models (`olmoearth`, `galileo`) share a single policy helper, `rs_embed.tools.temporal.fixed_or_equal_bins`.

---

## `temporal_mode`: `auto` / `single` / `multi`

Models that support adaptive sampling expose a `temporal_mode` knob (default `auto`):

| `temporal_mode` | Meaning |
| --------------- | ------- |
| `auto` (default) | Pick from the window: `single` when the window is too short to yield ≥2 frames, else `multi`. |
| `single` | One composite over the whole range (`T=1`) — cheapest; ignores temporal structure. |
| `multi` | Force the multi-frame series even for a short window. |

Set it as a keyword argument (`get_embedding(..., temporal_mode="single")`) or via the model's environment variable.

---

## Decision table

How each model turns `TemporalSpec.range(start, end)` (length = `window_days`) into frames:

| Model | Per-frame time encoding | Training cadence | `auto` → `single` when | `multi` frame count | Max frames | Out-of-distribution (too-wide) handling |
| ----- | ----------------------- | ---------------- | ---------------------- | ------------------- | ---------- | --------------------------------------- |
| [`olmoearth`](models/olmoearth.md) | sequence position + month (0–11) | ~monthly | `window_days` ≤ ~30 (one 30-day bin) | fixed 30-day bins anchored at `start` | **12** | `window_days` > ~390 → equal-divide into 12 frames; `temporal_spacing_stretched=True` + `UserWarning` |
| [`galileo`](models/galileo.md) | month-of-year (0–11) | ~monthly | `window_days` ≤ ~30 (one 30-day frame) | one frame per ~30-day bin, as equal sub-windows of the range | **12** | `window_days` > ~390 → equal-divide into 12 frames; `temporal_spacing_stretched=True` + `UserWarning` |
| [`prithvi`](models/prithvi.md) | (year, day-of-year) | 1–6 month gaps (≈28–184 days) | `window_days` < ~56 (i.e. `window_days // 28 < 2`) | `T = clamp(window_days // 28, 1, 4)`, equal bins | **4** | window beyond ~2 yr → frame gap > 184 days; `temporal_spacing_out_of_range=True` + `UserWarning` |
| [`anysat`](models/anysat.md) | day-of-year (0–364) of the scene | single scenes at the S2 revisit | — (no `auto`; always multi) | one scene per bin, `clamp(window_days // 5, 1, max_frames)` equal bins | **16** (`max_frames`) | none — a longer window gets longer bins, not more frames |
| [`agrifm`](models/agrifm.md) | none (frame order only) | single scenes, 5-day data | — (no `auto`; always multi) | one scene per bin, `clamp(window_days // 5, 1, max_frames)` equal bins | **16** (`max_frames`) | none — a longer window gets longer bins, not more frames |

!!! note "Why `anysat` and `agrifm` take one scene per frame"
    Both were pretrained on series of single acquisitions, cloudy ones included, not on composites: AnySat on 8–114 scenes per series dated by day of year, AgriFM on 3–32 scenes of 5-day data. So each of their bins is filled with **one real scene**: among the bin's days whose footprints cover the whole ROI, the least cloudy by scene-wide cloud cover (cloud cover only ranks the scenes, it never excludes one, and an explicit `cloudy_pct` warns that it is not applied). Each frame is dated by that scene's acquisition day. The cap is 16 frames by default; raise it with `max_frames=` (or `RS_EMBED_ANYSAT_MAX_FRAMES` / `RS_EMBED_AGRIFM_MAX_FRAMES`). Your own `TCHW` input keeps its `T`.

---

## Worked examples

Using `olmoearth` (monthly, cap 12):

| `TemporalSpec.range` | `window_days` | `auto` resolves to | Frames (`T`) | Notes |
| -------------------- | ------------- | ------------------ | ------------ | ----- |
| `2022-06-01 → 2022-06-20` | 19 | `single` | 1 | < 30 days → one composite |
| `2022-06-01 → 2022-09-01` | 92 | `multi` | 3–4 | fixed 30-day bins |
| `2022-01-01 → 2023-01-01` | 365 | `multi` | 12 | full monthly year (in-distribution) |
| `2022-01-01 → 2025-01-01` | 1096 | `multi` | 12 (equal-divided) | > ~390 days → **stretched**, ~91-day spacing, `UserWarning` |

`galileo` behaves the same way (monthly, cap 12). `prithvi` uses the same idea with a ~28-day stride and a cap of 4, so its single/multi switch is at ~56 days and it saturates at 4 frames.

---

## Out-of-distribution windows

When a window is wider than a model's frame budget can cover at its training cadence, `rs-embed` **does not silently drop the trailing time**. Instead it covers the whole window with the available frames (spaced wider than training) and records that the result is extrapolated:

- **`olmoearth` / `galileo`**: `meta["temporal_sampling"]="equal_divided"`, `meta["temporal_spacing_stretched"]=True`, `meta["effective_stride_days"]`, plus a `UserWarning`.
- **`prithvi`**: `meta["temporal_spacing_out_of_range"]=True`, `meta["max_frame_gap_days"]`, plus a `UserWarning`.

To stay in-distribution, **narrow the temporal window** so the frames land near the model's training cadence.

---

## Data availability: empty sub-windows are never silent

Choosing `T` frames assumes each frame's sub-window actually contains a clear scene. When some don't (clouds, gaps in coverage, a tiny trailing bin), `rs-embed` makes the gap explicit instead of pretending the series is full. Two mechanisms, by model family:

- **`olmoearth`** (drops empty bins): the empty bins are removed from the sequence, so `T` shrinks. Recorded as `meta["n_bins"]` (bins the window produced), `meta["n_frames"]` (frames encoded), and `meta["dropped_bins"]` (the dropped `[start, end]` ranges), with a `UserWarning`.
- **`anysat` / `agrifm`** (scenes): a sub-window without any scene over the ROI gives no frame, so `T` is the number of sub-windows that have one; `meta["n_bins"]` is how many the window produced and `meta["frame_dates"]` lists the scenes taken. A sub-window whose scenes all cover only part of the ROI takes the most covered one, and the rest of that frame is `fill_value`. Both cases emit a `UserWarning` naming the sub-windows or days. Nothing is back-filled; a window without any scene raises an error.
- **`prithvi` / `galileo`** (back-fill): the multi-frame provider fetch keeps `T` fixed by **back-filling empty sub-windows with the whole-window composite** (and padding short series by repeating the last frame) — i.e. duplicate frames. `rs-embed` records `meta["n_frames_requested"]`, `meta["n_distinct_frames"]`, and `meta["n_backfilled_frames"]`, and emits a `UserWarning` naming how many of the `T` sub-windows actually had distinct imagery. `prithvi` additionally **collapses** the duplicate frames (so its encoded `T` shrinks — see also `meta["requested_frames"]` vs `meta["num_frames"]`); the others feed the duplicate timesteps to the encoder.

So `n_distinct_frames < n_frames_requested` (or `n_frames < n_bins` for `olmoearth`) means the window was sparser than the requested frame count — **narrow/shift the window, raise `cloudy_pct`, or lower the frame count** to recover genuine temporal diversity. The warning fires from the shared fetch helper, so it covers the single, tiled, batch, and export paths uniformly.

---

## Frame order

Frames are always arranged **earliest-first** (chronological): `T=0` is the oldest sub-window, `T=N-1` the newest. The provider sorts imagery by acquisition time and the window splitter emits bins in ascending order, so you never sort the series yourself.

Every multi-temporal model is **order-sensitive** — the per-frame time encoding in the [decision table](#decision-table) means reordering the frames changes the embedding. This holds even for `agrifm`, which carries no calendar date and encodes only the frame *position*.

One case puts ordering in your hands: if you bypass fetching and pass your own array via `input_chw`, a `(T, C, H, W)` stack is consumed exactly as given (never reordered), so it **must be earliest-first** to match the fetched convention.

---

## Frame dates

Each time-encoding model stamps every frame with a date (the "Per-frame time encoding" column above). They all take it from one place, `rs_embed.tools.temporal.resolve_frame_timeline`, and record it as `meta["frame_dates"]` with `meta["frame_dates_source"]`:

- `"window"`: derived from the window. Each frame is dated at the midpoint of its sub-window (`olmoearth`: at its start, as in OlmoEarth pretraining); a single composite is dated at the window midpoint.
- `"selected"`: the acquisition days of the scenes the fetch picked (`anysat`, `agrifm`). They travel with the fetched input, so tiles, batches and exports encode the same dates. `agrifm` does not encode dates and records them as provenance only.
- `"acquisition"`: the dates declared with `TemporalSpec.at(...)`, for your own imagery (see [Bring Your Own Data](user_data.md)) or for a provider fetch.

### Fetching declared dates

With `TemporalSpec.at(...)`, a provider fetch takes the declared dates as the frames, whatever the model's own sampling: window sampling options (`temporal_mode`, `n_frames`, `max_frames` and their environment variables) do not apply to them, though invalid values still raise:

- each date is fetched as its own **UTC day** `[d, d+1)` (GEE filters on `system:time_start`, so this is the date in Sentinel-2 product names); scenes of that day are composited with `SensorSpec.composite`;
- the scene-level `cloudy_pct` filter is **skipped**, since you chose the scene and its tile-wide cloud cover says little about your ROI. rs-embed applies **no cloud mask**, so a cloudy scene goes to the model as it is;
- a date without imagery over the ROI raises an error naming it; it is never back-filled from other dates. Where that day's scene covers only part of the ROI, the rest is `fill_value`, as in any composite;
- a model that embeds one image (`clay`, `dofa`, `remoteclip`, ...) takes exactly one date;
- precomputed models (`tessera`, `gse`, `copernicus`) look embeddings up by year and refuse declared dates.

Declared dates are compared with the model's pretraining regime: more frames than it saw (`meta["frame_count_out_of_range"]`) or, for `prithvi`, frames further apart than 184 days (`meta["temporal_spacing_out_of_range"]`) emit a `UserWarning` but are not refused. Their meta reports `temporal_sampling: "acquisition"` instead of the window's sampling plan, and a declared frame a model leaves out (`prithvi`: identical to an earlier frame; `olmoearth`: no valid pixels) is listed in `meta["dropped_frame_dates"]` with a `UserWarning`.

---

## Cost

`multi` fetches **one composite per frame** from the provider (e.g. GEE), so a multi-month/-year window costs up to `T`× the fetches/time of a single composite — up to **12×** for `olmoearth`/`galileo`, **4×** for `prithvi`. `anysat` and `agrifm` first list the window's scenes (one metadata query), then fetch one day per frame, up to `max_frames` (16). This matters most for large `export_batch` runs over many points. To control it:

- pass `temporal_mode="single"` to force one composite regardless of window length;
- or narrow the window so `auto` resolves to fewer frames.

Sub-month windows are *cheaper* than the old fixed-count behavior, since `auto` collapses them to `T=1`.

---

## See also

- [Models Overview](models.md) — the on-the-fly model table (Temporal style column).
- [Advanced Reference](models_reference.md) — per-model temporal packaging and side inputs.
- Per-model temporal sections: [olmoearth](models/olmoearth.md#temporal_mode), [galileo](models/galileo.md#temporal-sampling), [prithvi](models/prithvi.md#temporal-mode-temporal_mode).
