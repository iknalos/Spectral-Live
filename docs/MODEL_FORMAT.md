# Spectral Live model package (format version 1)

A model package is one `.zip` file that the phone app loads with **Load model**. It holds the trained
classifier as ONNX plus everything the app needs to turn a camera frame into the rows the model
learned from, and to run the same checks as the PC live app (glass found, light, curve match, lock).

The PC side makes packages with `tools/export_model.py`. The phone refuses a package whose
`selftest.json` does not reproduce on the phone (same rows, same probabilities).

```
my_model.zip
├── model.json        required, UTF-8 JSON (below)
├── model.onnx        required, the classifier
├── selftest.json     required, test vectors
└── refs/*.npy        optional, reference tiles and curves (NumPy .npy, little-endian float32 or bool/uint8)
```

## The ONNX graph

* exactly one input, named **`X`**, `float32`, shape `[N, F]` with N dynamic (F = 81 for 9x9 tiles)
* first output named **`probabilities`**, `float32`, shape `[N, C]`, plain tensor (no ZipMap, no
  sequence of maps); column j is the probability of `classes[j]`; rows sum to 1
* default domain opset <= 17, `ai.onnx.ml` opset <= 3, IR version <= 9 (ONNX Runtime 1.20 on Android)
* the exporter checks it with onnxruntime against the original model's `predict_proba` on real rows

## Tiles (same as `two_oils_1117/twooil.py`)

The sensor frame is 12-bit counts (0..4095). The filter mosaic repeats every `tile` = 9 pixels, with a
tile corner at sensor pixel (`origin[0]` = y, `origin[1]` = x). A box `[y0, y1, x0, x1]` uses the whole
tiles inside it:

```
a0 = ceil((y0 - oy) / 9)   b0 = floor((y1 - oy) / 9)
c0 = ceil((x0 - ox) / 9)   d0 = floor((x1 - ox) / 9)
tile rows a0..b0-1, tile columns c0..d0-1, row-major (tile row outer, tile column inner)
row of tile (i, j) = the 81 pixel values of rows oy+9i .. oy+9i+8, columns ox+9j .. ox+9j+8,
                     in row-major order inside the tile (index 9*dy + dx)
usable = every one of its 81 pixels < saturation (4095)
```

## Input kinds (`input.kind`), exactly `twooil.rows`

`t` = live box tiles (N x 81), `dark` = dark box tiles (N x 81), `e` / `g` = live exposure (µs) / gain (dB),
`E0` / `G0` = `camera.exposure_us` / `camera.gain_db` (what the model learned at),
`gf(g) = 10 ** ((g - G0) / 20)`.

| kind | row | usable |
|---|---|---|
| `raw` | `k = (E0 / e) / gf(g)`; `X = t` if k == 1 else `dark + (t - dark) * k` | `ok` |
| `ratio_ref` | `X = (t - dark) / sig`, `sig = (ref - dark_ref) * (e / e_ref) * gf(g) / gf(g_ref)` | `ok & sig_ok`, `sig_ok = ref_ok & all(sig > 0)` |
| `bg_shape` | `X = (t - dark) / beside` per filter, then each row / its own mean | `ok & mean > 0 & all finite` |

`beside` (81 values) = per filter, median over the usable tiles of the `geometry.bg` box of
`(bg tiles - dark_bg)`, where `dark_bg` = `references.dark_bg`; NaN if fewer than 20 usable tiles
(then no rows are usable). `dark` for the live frame = the dark reference picked for the live exposure
and gain (taken on the phone, else the package's set nearest in exposure).

## model.json

```jsonc
{
  "format": "spectral-live-model",
  "format_version": 1,
  "name": "T vs G · 17 Nov black+white · bg shape · XGBoost",   // shown in the app
  "created": "2026-12-19T10:00:00",
  "source": "two_oils_1117/models/both__bg_shape__xgb.joblib",
  "classes": ["G", "T"],                       // ONNX probability column order
  "display_names": {"G": "G", "T": "T", "P": "Paraffin glass"},  // optional, any key
  "estimator": {"kind": "xgb", "name": "XGBoost"},
  "onnx": {"file": "model.onnx", "input": "X", "output": "probabilities", "n_features": 81},
  "input": {"kind": "bg_shape", "name": "÷ background beside the glass (shape)",
            "reference_name": "paraffin"},     // what the reference sample is called (button "Take paraffin")
  "camera": {"pixel_format": "Mono12", "bits": 12, "saturation": 4095,
             "exposure_us": 18000.0,           // E0; the app pre-fills this exposure
             "gain_db": 1.0,                   // G0, gain of the training pictures in dB
             "black_level": null},             // number = the app sets BlackLevel to it; null = leave it
  "geometry": {"tile": 9, "origin": [367, 309],
               "region": [364, 1705, 301, 2005],   // filter area y0,y1,x0,x1 (display crop)
               "box": [1249, 1654, 1065, 1947],    // the model's tiles
               "bg": [500, 1500, 450, 900],        // light box beside the glass, or null
               "surface_x": [1150, 1850], "surface_y": [950, 1450]},  // glass finder, or null
  "checks": {"min_step": 0.08, "min_light": 0.30, "match_ok": 0.04, "shape_ok": 0.05,
             "agree_n": 5, "lock_conf": 0.80, "moved": 0.03, "min_tiles": 100,
             "reading_interval_s": 0.4},       // any of the first four may be null = check off
  "references": {                              // optional block
    "dark_bg": "refs/dark_bg.npy",             // (81,) float32
    "light_min": 1553.0,                       // min over sets of light18k
    "reference_key": "P",                      // curve key that means "this is the reference sample"
    "sets": [
      {"name": "black", "label": "black background", "exposure_us": 18000.0, "gain_db": 1.0,
       "light18k": 1553.0,                     // median light in the bg box scaled to E0 and G0
       "dark": "refs/black_dark.npy",          // (N, 81) float32 box tiles, averaged dark pictures
       "ref": "refs/black_ref.npy",            // (N, 81) float32 box tiles, averaged reference pictures
       "ref_ok": "refs/black_ref_ok.npy",      // (N,) bool or uint8
       "curves": {"T": [81 floats], "G": [81 floats], "P": [81 floats]}}   // box ÷ beside, per filter
    ]
  },
  "validation": {"how": "halves", "accuracy": 0.999, "confidence": 0.999},  // optional, shown as is
  "selftest": "selftest.json"
}
```

## selftest.json

```jsonc
{
  "model": {"rows": [[81 floats], ...],            // 64 real model rows
            "probabilities": [[C floats], ...],    // original model predict_proba
            "atol": 1e-4},
  "features": {"kind": "bg_shape", "exposure_us": 18000.0, "gain_db": 1.0,
               "tiles": [[81], ...], "ok": [true, ...],       // 32 real live-style tiles
               "dark": [[81], ...],
               "sig": [[81], ...] | null, "sig_ok": [...] | null,   // ratio_ref only
               "beside": [81] | null,                              // bg_shape only
               "rows": [[81], ...],                // twooil.rows output, NaN written as null
               "rows_ok": [true, ...],
               "rtol": 1e-5}
}
```
