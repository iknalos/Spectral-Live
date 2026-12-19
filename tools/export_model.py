"""Export a two_oils_1117 live model (.joblib) as a Spectral Live model package (.zip):
model.json + model.onnx + selftest.json + refs/*.npy  (format: docs/MODEL_FORMAT.md).

    python tools/export_model.py --live-dir <two_oils_1117 folder> --joblib <file> --out <zip> [--name "..."]
    python tools/export_model.py --live-dir <two_oils_1117 folder> --all --out-dir <dir>

The ONNX is checked with onnxruntime against the model's own predict_proba on real rows made with
twooil.rows from the training pictures (plus noisy rows); a package that fails is not written.
Needs the export venv (exact scikit-learn / numpy / xgboost of the training venv), see tools/README.md.
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')

import argparse  # noqa: E402
import importlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import zipfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import onnx_convert as oc  # noqa: E402

FORMAT_VERSION = 1
N_REAL, N_NOISE, N_SELF_MODEL, N_SELF_TILES, N_SELF_BAD = 3000, 500, 64, 32, 8
ATOL, TIE_GAP = 1e-4, 1e-3
THREADS = 2
# the live app's constants (live_two_oils.py); read from the file when it is there
CHECKS = {'min_step': 0.08, 'min_light': 0.30, 'match_ok': 0.04, 'shape_ok': 0.05, 'agree_n': 5, 'lock_conf': 0.80,
          'moved': 0.03, 'min_tiles': 100, 'reading_interval_s': 0.4}
CHECK_CONSTS = {'min_step': 'MIN_STEP', 'min_light': 'MIN_LIGHT', 'match_ok': 'MATCH_OK', 'shape_ok': 'SHAPE_OK',
                'agree_n': 'AGREE_N', 'lock_conf': 'LOCK_CONF', 'moved': 'MOVED'}
SHORT_INPUT = {'raw': 'raw counts', 'ratio_ref': '÷ paraffin', 'bg_shape': 'bg shape'}
MONTHS = 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split()


# ------------------------------------------------------------------ the live folder
class Live:
    """twooil + the 17 Nov reference + the training pictures (read once, cached per picture)"""

    def __init__(self, live_dir):
        self.dir = Path(live_dir).resolve()
        if not (self.dir / 'twooil.py').is_file():
            sys.exit(f'No twooil.py in {self.dir}')
        for p in (self.dir.parent / 'camera_lights', self.dir):          # oilmodel: needed to unpickle
            if p.is_dir() and str(p) not in sys.path:
                sys.path.insert(0, str(p))
        self.tw = importlib.import_module('twooil')
        try:
            om = importlib.import_module('oilmodel')
            om.THREADS = THREADS
        except ImportError:
            pass
        self.checks = self._checks()
        self.names = self._names()
        self._load_reference()
        self.pics = {}
        self.pools = {}

    def _checks(self):
        d = dict(CHECKS)
        p = self.dir / 'live_two_oils.py'
        if p.is_file():
            src = p.read_text(encoding='utf-8')
            for key, c in CHECK_CONSTS.items():
                m = re.search(rf'^{c}\s*=\s*([-+0-9.eE]+)', src, re.M)
                if m:
                    d[key] = int(m.group(1)) if re.fullmatch(r'[-+]?\d+', m.group(1)) else float(m.group(1))
        return d

    def _names(self):
        try:
            d = json.loads((self.dir / 'names.json').read_text(encoding='utf-8'))
        except Exception:  # noqa: BLE001
            d = {}
        return {**{k: str(v) for k, v in d.items()}, 'T': d.get('T', 'T'), 'G': d.get('G', 'G'),
                'P': d.get('P', 'Paraffin glass')}

    def _load_reference(self):
        """as live_two_oils.load_reference(): per set dark / paraffin tiles, dark_bg, light18k, curves;
        dark_bg = the first set's, light_min = min light18k over the sets"""
        files = sorted(self.dir.glob('reference_*.npz'))
        if len(files) != 1:
            sys.exit(f'Expected one reference_*.npz in {self.dir}, found {len(files)}')
        self.ref_file = files[0]
        z = np.load(files[0])
        self.sets = {}
        for s in [str(x) for x in z['sets']]:
            self.sets[s] = {'exp': float(z[f'{s}_exp']), 'dark': z[f'{s}_dark'].astype(np.float32),
                            'dark_bg': z[f'{s}_dark_bg'].astype(np.float32), 'par': z[f'{s}_par'].astype(np.float32),
                            'par_ok': z[f'{s}_par_ok'].astype(bool), 'light18k': float(z[f'{s}_light18k']),
                            'curves': {c: z[f'curve_{s}_{c}'].astype(np.float32)
                                       for c in ('T', 'G', 'P') if f'curve_{s}_{c}' in z.files}}
        first = next(iter(self.sets.values()))
        self.dark_bg = first['dark_bg']
        self.light_min = min(v['light18k'] for v in self.sets.values())

    def picture(self, s, name):
        key = (s, name)
        if key not in self.pics:
            tw = self.tw
            f = tw.read12(tw.DATA / f'{name}.tiff')
            t, ok = tw.tiles(f)
            self.pics[key] = {'t': t, 'ok': ok,
                              'bes_own': tw.beside_curve(f, self.sets[s]['dark_bg']),   # as train_live.load_set
                              'bes_pkg': tw.beside_curve(f, self.dark_bg)}             # as the live app
            del f
        return self.pics[key]

    def sig(self, s):
        S = self.sets[s]
        sig = S['par'] - S['dark']
        return sig, S['par_ok'] & (sig > 0).all(axis=1)

    def rows(self, s, name, kind, beside='own'):
        S, p = self.sets[s], self.picture(s, name)
        sig, sig_ok = self.sig(s)
        return self.tw.rows(kind, p['t'], p['ok'], S['exp'], self.tw.GAIN0, S['dark'], sig, sig_ok,
                            p['bes_own'] if beside == 'own' else p['bes_pkg'])

    def pictures_of(self, sets, classes):
        return [(s, c, n) for s in sets for c in classes for n in self.tw.SETS[s].get(c, [])]

    def pool(self, sets, classes, kind):
        """every usable training row of the sets (exactly as train_live built them)"""
        key = (tuple(sets), tuple(classes), kind)
        if key not in self.pools:
            X, y = [], []
            for s, c, n in self.pictures_of(sets, classes):
                R, m = self.rows(s, n, kind)
                X.append(R[m]); y += [c] * int(m.sum())
            if not X:
                raise ValueError('no training pictures for these sets / classes')
            self.pools[key] = (np.concatenate(X).astype(np.float32), np.array(y))
        return self.pools[key]


# ------------------------------------------------------------------ helpers
def f32list(a):
    """float32 values -> JSON floats (shortest repr that reads back to the same float32); NaN/inf -> None"""
    a = np.asarray(a, np.float32)
    if a.ndim > 1:
        return [f32list(r) for r in a]
    return [float(str(v)) if np.isfinite(v) else None for v in a]


def f64list(a):
    a = np.asarray(a, np.float64)
    if a.ndim > 1:
        return [f64list(r) for r in a]
    return [float(v) if np.isfinite(v) else None for v in a]


def npy_bytes(a):
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(a), allow_pickle=False)
    return buf.getvalue()


def limit_threads(est, seen=None):
    """predict with THREADS threads (in memory only, the .joblib is not changed)"""
    seen = set() if seen is None else seen
    if est is None or id(est) in seen or isinstance(est, (str, int, float)):
        return
    seen.add(id(est))
    if type(est).__name__ == 'XGBClassifier':
        try:
            est.set_params(n_jobs=THREADS)
            est.get_booster().set_param({'nthread': THREADS})
        except Exception:  # noqa: BLE001
            pass
    elif hasattr(est, 'n_jobs'):
        try:
            est.n_jobs = THREADS
        except Exception:  # noqa: BLE001
            pass
    for attr in ('m_', 'final_estimator_'):
        limit_threads(getattr(est, attr, None), seen)
    for attr in ('steps',):
        for _, s in getattr(est, attr, []) or []:
            limit_threads(s, seen)
    for e in getattr(est, 'estimators_', []) or []:
        if type(est).__name__ not in ('RandomForestClassifier', 'ExtraTreesClassifier'):
            limit_threads(e, seen)


def ort_session(model_bytes):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = THREADS
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    return ort.InferenceSession(model_bytes, so, providers=['CPUExecutionProvider'])


def run_ort(sess, X):
    return sess.run(['probabilities'], {'X': np.ascontiguousarray(X, np.float32)})[0]


def compare(p_py, p_ox, trees):
    """max |diff| (rows exempt for trees: python top-2 within TIE_GAP), argmax agreement, failures"""
    p_py = np.asarray(p_py, np.float64)
    p_ox = np.asarray(p_ox, np.float64)
    if p_py.shape != p_ox.shape:
        return {'ok': False, 'why': f'shape {p_ox.shape} vs python {p_py.shape}'}
    fin = np.isfinite(p_py).all(axis=1)
    diff = np.where(np.isfinite(p_ox), np.abs(p_ox - p_py), np.inf).max(axis=1)
    srt = np.sort(np.where(np.isfinite(p_py), p_py, 0), axis=1)
    gap = srt[:, -1] - srt[:, -2] if p_py.shape[1] > 1 else np.ones(len(p_py))
    agree = np.argmax(p_py, axis=1) == np.argmax(np.nan_to_num(p_ox, nan=-1), axis=1)
    exempt = (gap < TIE_GAP) if trees else np.zeros(len(p_py), bool)
    bad = fin & ~exempt & ((diff > ATOL) | ~agree)
    chk = fin & ~exempt
    return {'ok': bool(not bad.any()) and bool(fin.any()), 'max_diff': float(diff[chk].max()) if chk.any() else None,
            'max_diff_all': float(diff[fin].max()) if fin.any() else None,
            'agree': float(agree[fin].mean()) if fin.any() else None, 'n': int(fin.sum()),
            'python_nan_rows': int((~fin).sum()), 'exempt_rows': int((exempt & fin).sum()),
            'exempt_over_atol': int((exempt & fin & (diff > ATOL)).sum()),
            'exempt_disagree': int((exempt & fin & ~agree).sum()), 'bad_rows': int(bad.sum())}


def time_ort(sess, X, reps=5):
    X = np.ascontiguousarray(np.resize(X, (4410, X.shape[1])), np.float32)
    run_ort(sess, X)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        run_ort(sess, X)
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def date_text(live_dir):
    m = re.search(r'(\d{2})(\d{2})$', live_dir.name)
    if m and 1 <= int(m.group(1)) <= 12:
        return f'{int(m.group(2))} {MONTHS[int(m.group(1)) - 1]}'
    return live_dir.name


# ------------------------------------------------------------------ one model
def export_one(live, joblib_path, out_zip, name=None, log=print):
    import joblib
    tw = live.tw
    joblib_path = Path(joblib_path)
    d = joblib.load(joblib_path)
    est, meta = d['model'], dict(d.get('meta') or {})
    limit_threads(est)
    kind = meta.get('input')
    if kind not in ('raw', 'ratio_ref', 'bg_shape'):
        raise ValueError(f'unknown input kind {kind!r}')
    classes = [str(c) for c in est.classes_]
    sets = meta.get('sets') or list(live.sets)
    for s in sets:
        if s not in live.sets or s not in tw.SETS:
            raise ValueError(f'set {s!r} not in the reference / twooil.SETS')
    mkind = meta.get('model') or type(est).__name__

    # real rows (training rows of the model's sets) + noisy rows
    pool, _ = live.pool(sets, classes, kind)
    if len(pool) < 2000:
        raise ValueError(f'only {len(pool)} real rows')
    real = pool[np.unique(np.linspace(0, len(pool) - 1, min(N_REAL, len(pool))).round().astype(int))]
    rng = np.random.default_rng(0)
    base = pool[rng.choice(len(pool), N_NOISE, replace=False)]
    sd = pool.std(axis=0)
    scale = np.exp(rng.uniform(np.log(0.03), np.log(1.0), (N_NOISE, 1)))
    noisy = (base + rng.normal(size=base.shape) * sd * scale).astype(np.float32)

    # ONNX
    t0 = time.time()
    model, C, trees = oc.to_onnx(est, real.shape[1], check_rows=pool, name=joblib_path.stem)
    if C != len(classes):
        raise ValueError(f'ONNX has {C} columns, the model {len(classes)} classes')
    mbytes = model.SerializeToString()
    conv_s = time.time() - t0
    sess = ort_session(mbytes)

    # verification
    res = {}
    for label, X in (('real', real), ('noisy', noisy)):
        p_py = est.predict_proba(X)
        p_ox = run_ort(sess, X)
        res[label] = compare(p_py, p_ox, trees)
    ms = time_ort(sess, real)
    ok = res['real']['ok'] and res['noisy']['ok'] and res['real']['n'] >= 2000 and res['noisy']['n'] >= 400

    # selftest: model rows (real rows) + one picture's features
    self_idx = np.unique(np.linspace(0, len(real) - 1, N_SELF_MODEL).round().astype(int))
    self_rows = real[self_idx]
    self_p = np.asarray(est.predict_proba(self_rows), np.float64)
    st_chk = compare(self_p, run_ort(sess, self_rows), trees)
    if not (np.isfinite(self_p).all() and st_chk['ok'] and st_chk['max_diff_all'] <= ATOL):
        ok = False
        res['selftest'] = st_chk
    feats = features_selftest(live, sets, classes, kind)

    def fmt(v, f):
        return 'n/a' if v is None else format(v, f)
    line = (f'{joblib_path.name:34s} {mkind:6s} {kind:9s} max|diff| real {fmt(res["real"].get("max_diff"), ".2e")} '
            f'noisy {fmt(res["noisy"].get("max_diff"), ".2e")}  argmax {fmt((res["real"].get("agree") or 0) * 100, ".2f")}% / '
            f'{fmt((res["noisy"].get("agree") or 0) * 100, ".2f")}%  onnx {len(mbytes) / 1e6:6.2f} MB  ort {ms:7.1f} ms/4410'
            + (f'  ties exempt {res["real"].get("exempt_rows")}+{res["noisy"].get("exempt_rows")}'
               f' (over atol {res["real"].get("exempt_over_atol")}+{res["noisy"].get("exempt_over_atol")})' if trees else '')
            + ('' if ok else '  FAILED'))
    log(line)
    if not ok:
        why = (f'max |p_onnx - p_python| {fmt(res["real"].get("max_diff_all"), ".1e")} real / '
               f'{fmt(res["noisy"].get("max_diff_all"), ".1e")} noisy rows > {ATOL:g}')
        if 'selftest' in res:
            why += ' (selftest rows failed)'
        try:      # is it python's own float32 rounding? (predict_proba on the same rows as float64)
            p64 = np.asarray(est.predict_proba(real.astype(np.float64)), np.float64)
            why += (f'; python float32 vs float64 rows differ by {np.abs(est.predict_proba(real) - p64).max():.1e}, '
                    f'ONNX vs python float64 rows {np.abs(run_ort(sess, real) - p64).max():.1e}')
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(f'verification failed: {why}')

    # model.json
    oils = [c for c in getattr(tw, 'OILS', {}) if c in classes] + [c for c in classes if c not in getattr(tw, 'OILS', {})]
    mname = re.sub(r'\s*\(.*\)\s*$', '', meta.get('model_name') or mkind)
    if not name:
        name = f'{" vs ".join(oils)} · {date_text(live.dir)} {"+".join(sets)} · {SHORT_INPUT[kind]} · {mname}'
    inputs3 = getattr(tw, 'INPUTS3', {})
    mj = {
        'format': 'spectral-live-model', 'format_version': FORMAT_VERSION, 'name': name,
        'created': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'source': f'{live.dir.name}/models/{joblib_path.name}',
        'classes': classes,
        'display_names': live.names,
        'estimator': {'kind': mkind, 'name': meta.get('model_name') or mkind},
        'onnx': {'file': 'model.onnx', 'input': 'X', 'output': 'probabilities', 'n_features': int(real.shape[1])},
        'input': {'kind': kind, 'name': meta.get('input_name') or inputs3.get(kind, kind), 'reference_name': 'paraffin'},
        'camera': {'pixel_format': 'Mono12', 'bits': 12, 'saturation': int(tw.SAT), 'exposure_us': float(tw.EXP0),
                   'gain_db': float(tw.GAIN0), 'black_level': None},
        'geometry': {'tile': 9, 'origin': [int(tw.TY), int(tw.TX)], 'region': [int(v) for v in tw.REGION],
                     'box': [int(v) for v in tw.box_px()], 'bg': [int(v) for v in tw.BG],
                     'surface_x': [int(v) for v in tw.SURF_X], 'surface_y': [int(v) for v in tw.SURF_Y]},
        'checks': dict(live.checks),
        'references': {'dark_bg': 'refs/dark_bg.npy', 'light_min': float(live.light_min), 'reference_key': 'P',
                       'sets': []},
    }
    files = {'refs/dark_bg.npy': npy_bytes(live.dark_bg.astype('<f4'))}
    for s in sets:
        S = live.sets[s]
        files[f'refs/{s}_dark.npy'] = npy_bytes(S['dark'].astype('<f4'))
        files[f'refs/{s}_ref.npy'] = npy_bytes(S['par'].astype('<f4'))
        files[f'refs/{s}_ref_ok.npy'] = npy_bytes(S['par_ok'].astype(np.uint8))
        mj['references']['sets'].append({
            'name': s, 'label': f'{s} background', 'exposure_us': S['exp'], 'gain_db': float(tw.GAIN0),
            'light18k': S['light18k'], 'dark': f'refs/{s}_dark.npy', 'ref': f'refs/{s}_ref.npy',
            'ref_ok': f'refs/{s}_ref_ok.npy', 'curves': {c: f32list(v) for c, v in S['curves'].items()}})
    chk = (meta.get('check') or {}).get('halves')
    if chk:
        mj['validation'] = {'how': 'halves', 'accuracy': float(chk['tiles_right']), 'confidence': float(chk['conf_true'])}
    mj['selftest'] = 'selftest.json'
    selftest = {'model': {'rows': f32list(self_rows), 'probabilities': f64list(self_p), 'atol': ATOL},
                'features': feats}

    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_zip.with_suffix('.zip.part')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr('model.json', json.dumps(mj, indent=1, ensure_ascii=False))
        z.writestr('model.onnx', mbytes)
        z.writestr('selftest.json', json.dumps(selftest, separators=(',', ':')))
        for k, v in files.items():
            z.writestr(k, v)
    tmp.replace(out_zip)
    return {'file': joblib_path.name, 'zip': out_zip.name, 'kind': mkind, 'input': kind, 'classes': classes,
            'onnx_mb': len(mbytes) / 1e6, 'zip_mb': out_zip.stat().st_size / 1e6, 'ort_ms_4410': ms,
            'convert_s': conv_s, 'real': res['real'], 'noisy': res['noisy'], 'name': name, 'trees': trees,
            'sets': sets}


def features_selftest(live, sets, classes, kind):
    """32 real tiles of one training picture (usable and unusable ones if the picture has both),
    their dark tiles, sig / sig_ok (ratio_ref) or beside (bg_shape), and twooil.rows of them.
    Picture: the one with the most unusable tiles (up to 8 used), last set searched first; raw models
    use a set at another exposure than E0 when there is one (black + white: white, 1,800 us, so the
    scaling 18,000 / exposure is in the test). beside uses references.dark_bg like the live app."""
    tw = live.tw
    best = None
    order = list(reversed(sets))
    if kind == 'raw':          # a set at another exposure first: the rows then use k = E0 / e != 1
        order = [s for s in order if live.sets[s]['exp'] != tw.EXP0] or order
    for s in order:
        for _, c, n in live.pictures_of([s], classes):
            R, m = live.rows(s, n, kind, beside='pkg')
            good, bad = int(m.sum()), int((~m).sum())
            if good < N_SELF_TILES - N_SELF_BAD:
                continue
            score = min(bad, N_SELF_BAD)
            if best is None or score > best[0]:
                best = (score, s, n, R, m)
            if score >= N_SELF_BAD:
                break
        if best is not None and best[0] >= N_SELF_BAD:
            break
    if best is None:
        raise ValueError('no training picture with enough usable rows for the selftest')
    _, s, n, R, m = best
    bad_i = np.flatnonzero(~m)
    bad_i = bad_i[np.unique(np.linspace(0, len(bad_i) - 1, min(N_SELF_BAD, len(bad_i))).round().astype(int))] if len(bad_i) else bad_i
    good_i = np.flatnonzero(m)
    good_i = good_i[np.unique(np.linspace(0, len(good_i) - 1, N_SELF_TILES - len(bad_i)).round().astype(int))]
    idx = np.sort(np.concatenate([bad_i, good_i]))
    S, p = live.sets[s], live.picture(s, n)
    sig, sig_ok = live.sig(s)
    t, ok, dark = p['t'][idx], p['ok'][idx], S['dark'][idx]
    bes = p['bes_pkg']
    X, mm = tw.rows(kind, t, ok, S['exp'], tw.GAIN0, dark, sig[idx], sig_ok[idx], bes)
    if not (np.array_equal(np.nan_to_num(X, nan=-7.5, posinf=7.5, neginf=-7.5),
                           np.nan_to_num(R[idx], nan=-7.5, posinf=7.5, neginf=-7.5)) and np.array_equal(mm, m[idx])):
        raise RuntimeError('selftest rows differ between the whole box and the 32 tiles')
    return {'kind': kind, 'exposure_us': S['exp'], 'gain_db': float(tw.GAIN0),
            'tiles': f32list(t), 'ok': [bool(v) for v in ok], 'dark': f32list(dark),
            'sig': f32list(sig[idx]) if kind == 'ratio_ref' else None,
            'sig_ok': [bool(v) for v in sig_ok[idx]] if kind == 'ratio_ref' else None,
            'beside': f32list(bes) if kind == 'bg_shape' else None,
            'rows': f32list(X), 'rows_ok': [bool(v) for v in mm], 'rtol': 1e-5}


# ------------------------------------------------------------------ CLI
def write_readme(out_dir, done, skipped, live):
    L = ['Spectral Live model packages (made by tools/export_model.py). NOT for git: real models + reference tiles.',
         f'Source: {live.dir}  ({time.strftime("%Y-%m-%d %H:%M")})',
         f'Verification (onnxruntime {ort_version()}, {THREADS} threads): ONNX vs the model\'s own predict_proba on '
         f'{N_REAL} real training rows (twooil.rows) + {N_NOISE} noisy rows; pass = max |diff| <= {ATOL:g} and the same '
         f'argmax (tree and kNN models: rows whose python top-2 probabilities are within {TIE_GAP:g} exempt; '
         'none of the exempt rows was over the limit either). "ort ms" = onnxruntime time for 4410 rows (one frame\'s box) '
         'on this PC.', '',
         f'{"zip":34s} {"kind":6s} {"input":9s} {"sets":11s} {"onnx MB":>7s} {"zip MB":>7s} {"ort ms":>7s}  verification']
    for r in done:
        L.append(f'{r["zip"]:34s} {r["kind"]:6s} {r["input"]:9s} {"+".join(r["sets"]):11s} {r["onnx_mb"]:7.2f} '
                 f'{r["zip_mb"]:7.2f} {r["ort_ms_4410"]:7.1f}  PASS max|diff| real {r["real"]["max_diff"]:.1e} noisy '
                 f'{r["noisy"]["max_diff"]:.1e}, argmax {r["real"]["agree"] * 100:.2f}% / {r["noisy"]["agree"] * 100:.2f}%'
                 + (f', tie rows {r["real"]["exempt_rows"]}+{r["noisy"]["exempt_rows"]}' if r['trees'] else ''))
    if any(r['kind'] == 'knn' for r in done):
        L += ['', 'kNN packages carry every training row (9-18 MB) and take ~0.4-0.7 s per frame on this PC (several '
                  'seconds on a phone): fine for a test, slow for live readings every 0.4 s.']
    if skipped:
        L += ['', 'Not exported:']
        L += [f'  {f}: {why}' for f, why in skipped]
        if any('float32 vs float64' in why for _, why in skipped):
            L += ['  (Nystroem SVM: sklearn computes the kernel features in float32 with heavy cancellation, so its own '
                  'probabilities carry float32 noise larger than 1e-4; the ONNX follows the float64 computation.)']
    (Path(out_dir) / 'README.txt').write_text('\n'.join(L) + '\n', encoding='utf-8')


def ort_version():
    import onnxruntime
    return onnxruntime.__version__


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--live-dir', required=True, help='the two_oils_1117 folder (twooil.py, models/, reference_*.npz)')
    ap.add_argument('--joblib', help='one model file (.joblib)')
    ap.add_argument('--out', help='package to write (.zip)')
    ap.add_argument('--name', help='name shown in the app (default: made from the model meta)')
    ap.add_argument('--all', action='store_true', help='every model in models/index.json')
    ap.add_argument('--out-dir', help='folder for --all (one zip per model: <joblib stem>.zip)')
    ap.add_argument('--only', help='with --all: comma-separated model kinds (e.g. lda,xgb)')
    a = ap.parse_args()
    live = Live(a.live_dir)
    if a.all:
        if not a.out_dir:
            ap.error('--all needs --out-dir')
        idx = json.loads((live.dir / 'models' / 'index.json').read_text(encoding='utf-8'))
        only = set(a.only.split(',')) if a.only else None
        done, skipped = [], []
        for e in idx:
            if only and e.get('model') not in only:
                continue
            f = live.dir / 'models' / e['file']
            try:
                done.append(export_one(live, f, Path(a.out_dir) / f'{f.stem}.zip'))
            except (oc.Unsupported, RuntimeError, ValueError) as ex:
                why = str(ex).splitlines()[0][:300]
                print(f'{e["file"]:34s} SKIPPED: {why}', flush=True)
                skipped.append((e['file'], why))
            except Exception as ex:  # noqa: BLE001
                traceback.print_exc()
                skipped.append((e['file'], f'{type(ex).__name__}: {str(ex).splitlines()[0][:300] if str(ex) else ""}'))
            sys.stdout.flush()
        write_readme(a.out_dir, done, skipped, live)
        print(f'\n{len(done)} exported, {len(skipped)} skipped -> {a.out_dir}')
        for f, why in skipped:
            print(f'  skipped {f}: {why}')
        return 0 if done else 1
    if not (a.joblib and a.out):
        ap.error('give --joblib and --out (or --all --out-dir)')
    try:
        r = export_one(live, a.joblib, a.out, a.name)
    except (oc.Unsupported, RuntimeError, ValueError) as ex:
        print(f'NOT EXPORTED: {ex}')
        return 1
    print(f'wrote {a.out} ({r["zip_mb"]:.2f} MB)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
