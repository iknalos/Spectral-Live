"""Synthetic model packages for the app's on-device test (CI emulator).

Random numbers only (seeded), no real data: three tiny classifiers (LDA, random forest, XGBoost)
on 81 made-up features, converted with the same onnx_convert.py the real exporter uses, so the
emulator proves ONNX Runtime on Android runs these graphs (double kernels, ai.onnx.ml trees)
with the PC's probabilities.

    C:\\Users\\test\\.venvs\\spectral-export\\Scripts\\python.exe tools\\make_test_models.py
writes app/src/androidTest/assets/synthetic_{lda,rf,xgb}.zip
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import onnx_convert  # noqa: E402

OUT = HERE.parent / 'app' / 'src' / 'androidTest' / 'assets'
F = 81


def data(seed=7, n=400):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    base = np.linspace(800, 1600, F)
    X = base + rng.normal(0, 40, (n, F)) + y[:, None] * np.sin(np.arange(F) / 9.0) * 60
    return X.astype(np.float32), y


def package(name, est, X):
    import onnxruntime as ort
    m, C, trees = onnx_convert.to_onnx(est, F, check_rows=X[:64].astype(np.float64), name=name)
    onnx_bytes = m.SerializeToString()
    rows = X[:64].astype(np.float32)
    sess = ort.InferenceSession(onnx_bytes, providers=['CPUExecutionProvider'])
    p_ort = sess.run(['probabilities'], {'X': rows})[0]
    p_py = est.predict_proba(rows.astype(np.float64))
    worst = float(np.abs(p_ort - p_py).max())
    assert worst < 1e-4, f'{name}: onnx differs from python by {worst}'
    model = {
        'format': 'spectral-live-model', 'format_version': 1, 'name': f'synthetic {name} (test only)',
        'created': '2026-12-19', 'source': 'tools/make_test_models.py (random numbers)',
        'classes': ['A', 'B'], 'display_names': {'A': 'Synthetic A', 'B': 'Synthetic B'},
        'estimator': {'kind': name, 'name': type(est).__name__},
        'onnx': {'file': 'model.onnx', 'input': 'X', 'output': 'probabilities', 'n_features': F},
        'input': {'kind': 'raw', 'name': 'raw counts', 'reference_name': 'reference'},
        'camera': {'pixel_format': 'Mono12', 'bits': 12, 'saturation': 4095, 'exposure_us': 18000.0, 'gain_db': 0.0,
                   'black_level': None},
        'geometry': {'tile': 9, 'origin': [0, 0], 'region': [0, 360, 0, 360], 'box': [180, 360, 90, 270],
                     'bg': [0, 90, 0, 360], 'surface_x': [90, 270], 'surface_y': [100, 260]},
        'checks': {'min_step': 0.08, 'min_light': 0.3, 'match_ok': None, 'shape_ok': None, 'agree_n': 3,
                   'lock_conf': 0.8, 'moved': 0.03, 'min_tiles': 10, 'reading_interval_s': 0.4},
        'references': {'light_min': 1000.0, 'reference_key': 'R', 'sets': []},
        'selftest': 'selftest.json',
    }
    selftest = {'model': {'rows': rows.astype(np.float64).tolist(), 'probabilities': p_ort.astype(np.float64).tolist(),
                          'atol': 1e-4}}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('model.json', json.dumps(model, indent=1))
        z.writestr('model.onnx', onnx_bytes)
        z.writestr('selftest.json', json.dumps(selftest))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f'synthetic_{name}.zip'
    out.write_bytes(buf.getvalue())
    print(f'{out.name}: {len(buf.getvalue()) / 1024:.0f} KB, onnx vs python {worst:.1e}, trees={trees}')


def main():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    X, y = data()
    package('lda', LinearDiscriminantAnalysis().fit(X, y), X)
    package('rf', RandomForestClassifier(n_estimators=8, max_depth=6, random_state=0, n_jobs=1).fit(X, y), X)
    package('xgb', XGBClassifier(n_estimators=12, max_depth=3, learning_rate=0.3, n_jobs=1, random_state=0).fit(X, y), X)


if __name__ == '__main__':
    main()
