# Exporter progress notes (model export to ONNX packages)

- 2026-12-19 start. Spec: docs/MODEL_FORMAT.md. Source: Image-Classifier/two_oils_1117 (60 models in models/index.json:
  24 black-only (ratio_ref, raw), 36 both (ratio_ref, raw, bg_shape) x 12 kinds).
- venv: C:\Users\test\.venvs\spectral-export (ai311 base, pins sklearn 1.9.1, numpy 2.4.6, scipy 1.17.1, xgboost 3.2.0, joblib 1.6.0).
- Plan: hand-built onnx.helper graphs (no skl2onnx). Linear/MLP/Nystroem/PLS computed in double inside the graph
  (Cast X -> double, Cast result -> float). Trees -> ai.onnx.ml TreeEnsembleRegressor with float thresholds
  rounded DOWN to float32 (x <= t64 <=> x <= rounddown32(t64) for float32 x), BRANCH_LEQ (sklearn) / BRANCH_LT (xgboost),
  then post-processing (sigmoid/softmax/average) in standard ops. Vote/stack composed from sub-graphs.
- tools/onnx_convert.py + tools/export_model.py written. onnxruntime pinned 1.20.1 in the venv (= phone).
- Test (scratchpad) both__bg_shape: logreg 1.2e-7, plsda 3e-8, mlp 3e-7, svm 1.5e-6 (70 ms/4410), xgb 6.6e-7 (18 ms),
  hgb 3e-8, rf 4e-8 (3.9 MB), vote 2e-7, stack 6.7e-7, et 3.6e-8 (23.7 MB onnx, 65 ms). ratio_ref__lda 6e-8. All PASS.
- Next: kNN (sklearn 1.9 predict_proba = ArgKminClassMode: weights 1/squared-distance?, NaN on exact training match).
- NOTE: final tree method differs from the plan above: TreeEnsembleRegressor on DOUBLE input with double thresholds /
  leaf weights (nodes_values_as_tensor, target_weights_as_tensor, base_values_as_tensor; ml opset 3) -> exact sklearn /
  xgboost comparisons, double accumulation. Binary RF/ET store only P(class 1) per leaf (half the leaf entries).
- kNN: sklearn takes the kneighbors path here (ArgKminClassMode not usable) -> weights 1/distance, zero distance -> one-hot.
  Graph: Scan over 128-row chunks, float32 Gemm ranks all training rows, top k+24 re-ranked with exact double distances.
  ratio_ref__knn 8.9 MB / 368 ms per 4410; both__bg_shape__knn 17.8 MB / 664 ms (was 0.87 s / 1.8 s all-double). PASS.
- .gitignore already had exported_models/ and *.joblib (main agent); appended __pycache__/ and *.pyc.
- tools/README.md written. Full --all run started -> exported_models/ (log in scratchpad export_all.log).
- First full run: 58 exported, 2 refused: both__ratio_ref__svm (1.2e-4), both__raw__svm (2.4e-3). Cause: sklearn's Nystroem
  K @ normalization.T runs as float32 sgemm with heavy cancellation (emb <= 0.27, sgemm error up to 2.4e-3), so python's own
  float32 vs float64 predict_proba differ by 2.4e-3; ONNX vs python-float64 = 6.9e-6. Not reproducible -> refused per rule.
- Independent check (scratchpad check_zips.py, spec formulas only): all 58 OK (selftest model <= 6e-7, feature rows exact).
- Removed non-spec keys features.picture/set from selftest.json; final full re-run started.
- DONE (final run): 58 zips in exported_models/ (164 MB total) + README.txt; same 2 SVMs refused. check_zips.py: bad 0.
