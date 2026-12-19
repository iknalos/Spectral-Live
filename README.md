# Spectral Live

Live identification on an Android phone with a USB3 Vision spectral camera (Basler dart with a
9 × 9 filter mosaic), the phone version of the PC live pages for the oil and wine experiments.
Plug the camera into the phone's USB-C port, type the exposure, load a model, and the app reads
the sample continuously: answer, confidence, the same checks as the PC (dark, no glass, saturated,
curve match against the pictures the model learned), and the same lock rule (several readings in a
row that agree with high confidence).

The app talks to the camera itself over USB (its own USB3 Vision + GenICam driver in Kotlin), so
no pylon or other SDK is needed on the phone. Models run on the phone with ONNX Runtime.

## Camera set-up (applied when the camera connects)

| setting | value |
|---|---|
| Exposure | typed by you (exposure auto **Off**) |
| Gain | **×1 = 0 dB** (gain auto **Off**, gain selector All) |
| Pixel format | **Mono12** (12-bit; Mono12p if a camera has no Mono12) |
| Binning | horizontal and vertical mode **Average**, factor 1 (the 9 × 9 mosaic must stay pixel for pixel) |
| Image | full sensor (offsets 0, width/height max), continuous acquisition |
| Everything else | left as it is on the camera |

The camera card shows what the camera reports back, and lists any setting it refused.

Note on gain: pylon's "Gain 1" on the dart is 1 dB (×1.122). The 17 Nov training pictures were
taken at 1 dB; the app runs at 0 dB as asked. Models on raw counts are scaled by ×1.122 to match;
ratio and background-shape models cancel the gain.

## Install

Download `SpectralLive.apk` from the [latest release](https://github.com/iknalos/Spectral-Live/releases/latest)
on the phone and open it (allow installs from the browser once). Installed copies update
themselves: the app shows "Build N is available" when a newer build is released.

Needs Android 9 or newer, a USB-C port with USB host (OTG) support, and a USB 3 cable
(micro-B 3.0 to USB-C). The dart draws about 1.3 W from the phone.

## Use

1. Plug in the camera. Android asks to open Spectral Live / allow access: allow it.
2. Type the exposure in µs (the dialog offers the model's training exposure). The status chip
   turns **green** and the live picture appears.
3. **Load model**: pick a model package `.zip` (or open the zip from the Files app).
   The app runs the package's self-test: the phone must give the PC's probabilities.
4. Set the exposure so the line under the picture says the **model box** has no saturated pixels
   (reflections outside the box don't matter).
5. **Take dark** (cover the lens) for exact readings; ratio models also need **Take paraffin**.
6. Read the answer. **Save picture** writes a 16-bit TIFF like pylon (12-bit counts ×16) to
   Pictures/SpectralLive with exposure and gain inside; **Save CSV** writes every reading to
   Download/SpectralLive.

Without a camera: **⋮ → Test a saved picture** runs the model on a TIFF (pylon's or the app's).

If the camera misbehaves: **⋮ → Diagnostics → Save** writes the settings, the log and the camera's
own description file to Download/SpectralLive.

The only percentages shown are confidence (the model's probability for its answer) and, for a
model, its training accuracy (tiles named right). Other values are counts or multipliers
(×1.000 = identical).

## Models

A model package is a zip with `model.json`, `model.onnx`, `selftest.json` and reference tiles; the
format is in [docs/MODEL_FORMAT.md](docs/MODEL_FORMAT.md). `tools/export_model.py` converts the
trained PC models (scikit-learn / XGBoost) and refuses any model whose ONNX output differs from the
original by more than 1e-4. See [tools/README.md](tools/README.md).

Model packages contain real measurements and are not in this repository.

## Tests

- `gradle testDebugUnitTest`: a fake USB3 Vision camera (from the standard's register map) runs
  the whole driver: bootstrap, zipped GenICam XML, feature registers, the exact camera set-up,
  streaming with several transfers per frame, live exposure changes. Plus GenICam formulas and
  node types, pixel formats, TIFF, and the reader's decisions on synthetic pictures.
- `SPECTRAL_MODELS=<folder> gradle testDebugUnitTest`: every exported package through the app's
  own code (self-test + a full-size frame); add `SPECTRAL_PICTURES=<folder>` to read real pictures.
- CI emulator: ONNX Runtime for Android with synthetic packages, app start, update in place.

Not yet tried on the real camera: the driver follows the USB3 Vision standard and is tested
against a fake camera, so the first real connection may need a fix (Diagnostics saves what's needed).
