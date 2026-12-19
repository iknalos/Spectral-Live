# Model exporter (PC side)

`export_model.py` turns a trained live model (`two_oils_1117/models/*.joblib`) into a Spectral Live
model package (`.zip`: `model.json`, `model.onnx`, `selftest.json`, `refs/*.npy`), the format in
[`docs/MODEL_FORMAT.md`](../docs/MODEL_FORMAT.md). Load the zip in the app with **Load model**.

## One-time setup: the export venv

The pickles only load with the exact library versions they were trained with, so the exporter has
its own venv (Python 3.11):

```powershell
C:\ProgramData\Miniconda3\envs\ai311\python.exe -m venv C:\Users\test\.venvs\spectral-export
C:\Users\test\.venvs\spectral-export\Scripts\python.exe -m pip install scikit-learn==1.9.1 numpy==2.4.6 scipy==1.17.1 xgboost==3.2.0 joblib==1.6.0 tifffile onnx onnxruntime==1.20.1
```

(onnxruntime 1.20.x = the same series as the phone app's onnxruntime-android 1.20.0. The app's own tests re-check
every package with the 1.20.0 Java runtime: `RealPackagesTest`, run with `SPECTRAL_MODELS=<folder>`.)

Synthetic packages for the on-device CI test (random numbers, no real data): `tools/make_test_models.py`.

## Export

```powershell
$py = 'C:\Users\test\.venvs\spectral-export\Scripts\python.exe'
$live = 'C:\Users\test\Projects\Image-Classifier\two_oils_1117'

# one model
& $py tools\export_model.py --live-dir $live --joblib "$live\models\both__bg_shape__xgb.joblib" --out exported_models\both__bg_shape__xgb.zip

# every model in models\index.json (zips + exported_models\README.txt; models that cannot be exported are listed)
& $py tools\export_model.py --live-dir $live --all --out-dir exported_models
```

Options: `--name "..."` sets the name shown in the app; `--only lda,xgb` limits `--all` to some
model kinds.

The exporter reads the training pictures (`twooil.DATA`), builds real model rows with
`twooil.rows`, runs the ONNX in onnxruntime and compares it with the model's own `predict_proba`
(3,000 real rows + 500 noisy rows, max |diff| <= 1e-4). It does not write a package that fails.

`exported_models/` holds real models and reference tiles: it is in `.gitignore`, keep it out of git.

## Files

* `export_model.py`: CLI, rows / references / selftest / zip
* `onnx_convert.py`: the ONNX graphs (LDA, logistic regression, PLS-DA, Nyström SVM, MLP, random
  forest, extra trees, XGBoost, histogram gradient boosting, soft vote, stacking, kNN)
