"""Hand-built ONNX graphs for the two_oils_1117 classifiers (scikit-learn 1.9.1, xgboost 3.2.0,
camera_lights/oilmodel.py wrappers).

Graph contract (docs/MODEL_FORMAT.md): one input "X" float32 [N, F], first output "probabilities"
float32 [N, C], default opset 17, ai.onnx.ml opset 3, IR version 8.

How each kind is computed (python reference in brackets):
  * X is cast to double once. Every python step that rounds to float32 is rounded the same way in the
    graph (Cast to float and back), every python step done in float64 is done in double, so the graph
    reproduces predict_proba to ~1e-12 for the linear models.
  * StandardScaler [mean_/scale_ cast to the input dtype float32, in-place float32 ops]:
    double ops on the float32 values, rounded to float32 after each op (identical results).
  * LDA / LogisticRegression [binary: expit(decision) -> [1-p, p]; else softmax].
  * MLP [float32 coefs]: computed in double from the float32 weights.
  * NystroemSVM [StandardScaler -> Nystroem(rbf) -> LinearSVC, probs softmax(2 * [-d, d])]:
    squared distances in double (sklearn upcasts float32 chunks to float64), stored float32, kernel
    exp rounded to float32, then double. sklearn does K @ normalization_.T as a float32 GEMM; where
    that product cancels heavily its result carries float32 noise the graph cannot reproduce (the
    exporter then refuses the model; the graph follows the float64 computation).
  * PLS-DA [X -= x_mean (float32 result); X @ coef_.T + intercept_ in float64; clip(.,0)+1e-6, normalise].
  * Trees: ai.onnx.ml TreeEnsembleRegressor on the double input with double thresholds and leaf
    weights (*_as_tensor attributes). sklearn compares float32 x <= float64 threshold (BRANCH_LEQ),
    HistGradientBoosting float64 x <= float64 threshold (BRANCH_LEQ), xgboost float32 x < float32
    split (BRANCH_LT): the same comparisons in double. Post-processing (average / sigmoid / softmax)
    in standard double ops.
  * VotingClassifier soft (mean of the members), StackingClassifier (predict_proba of the members,
    first column dropped for binary, then the final LogisticRegression): composed from the members.
  * kNN (StandardScaler -> KNeighborsClassifier, brute force): see knn() below.
"""
import json

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F32, F64, I64, BOOL = TensorProto.FLOAT, TensorProto.DOUBLE, TensorProto.INT64, TensorProto.BOOL
OPSET, ML_OPSET, IR_VERSION = 17, 3, 8


class Unsupported(Exception):
    pass


class Graph:
    """Small helper around onnx.helper: unique names, constants, nodes."""

    def __init__(self, n_features, name='spectral_live_model'):
        self.nodes, self.inits, self.k, self.uses_ml = [], [], 0, False
        self.nf, self.name = int(n_features), name
        self.trees = False                     # any tree ensemble inside (for the verification rule)

    def uid(self, p):
        self.k += 1
        return f'{p}_{self.k}'

    def const(self, a, dtype, p='c'):
        a = np.ascontiguousarray(np.asarray(a, dtype=dtype))
        n = self.uid(p)
        self.inits.append(numpy_helper.from_array(a, n))
        return n

    def i64(self, v, p='i'):
        return self.const(np.asarray(v, np.int64), np.int64, p)

    def d(self, v, p='d'):
        return self.const(np.asarray(v, np.float64), np.float64, p)

    def op(self, t, ins, p=None, domain='', outs=1, **attrs):
        names = [self.uid(p or t.lower()) for _ in range(outs)]
        self.nodes.append(helper.make_node(t, list(ins), names, domain=domain or None, **attrs))
        if domain == 'ai.onnx.ml':
            self.uses_ml = True
        return names[0] if outs == 1 else names

    def cast(self, x, to):
        return self.op('Cast', [x], to=to)

    def round32(self, x):
        """double tensor -> the same values rounded to float32, kept as double"""
        return self.cast(self.cast(x, F32), F64)

    def model(self, probs_d, n_classes):
        out = self.op('Cast', [probs_d], p='probs32', to=F32)
        self.nodes.append(helper.make_node('Identity', [out], ['probabilities']))
        g = helper.make_graph(self.nodes, self.name,
                              [helper.make_tensor_value_info('X', F32, ['N', self.nf])],
                              [helper.make_tensor_value_info('probabilities', F32, ['N', int(n_classes)])],
                              initializer=self.inits)
        ops = [helper.make_opsetid('', OPSET)]
        if self.uses_ml:
            ops.append(helper.make_opsetid('ai.onnx.ml', ML_OPSET))
        m = helper.make_model(g, opset_imports=ops, producer_name='spectral-live-export', producer_version='1')
        m.ir_version = IR_VERSION
        onnx.checker.check_model(m, full_check=True)
        return m


# ------------------------------------------------------------------ small pieces
def scaler32(g, x, sc):
    """StandardScaler.transform on float32 data (sklearn 1.9: X -= float32(mean_); X /= float32(scale_))"""
    if getattr(sc, 'with_mean', True) and sc.mean_ is not None:
        x = g.round32(g.op('Sub', [x, g.d(np.asarray(sc.mean_).astype(np.float32).astype(np.float64), 'mean')]))
    if getattr(sc, 'with_std', True) and sc.scale_ is not None:
        x = g.round32(g.op('Div', [x, g.d(np.asarray(sc.scale_).astype(np.float32).astype(np.float64), 'scale')]))
    return x


def linear(g, x, coef, intercept):
    """x @ coef.T + intercept in double; coef (K, F) -> (N, K)"""
    coef = np.atleast_2d(np.asarray(coef, np.float64))
    y = g.op('MatMul', [x, g.d(coef.T, 'coefT')])
    return g.op('Add', [y, g.d(np.asarray(intercept, np.float64).reshape(-1), 'icpt')])


def expit(g, s):
    """1 / (1 + exp(-s)) in double (scipy.special.expit)"""
    e = g.op('Exp', [g.op('Neg', [s])])
    return g.op('Div', [g.d(1.0, 'one'), g.op('Add', [g.d(1.0, 'one'), e])])


def binary_from_p1(g, p1):
    """(N, 1) probability of classes_[1] -> (N, 2) [1 - p, p]"""
    return g.op('Concat', [g.op('Sub', [g.d(1.0, 'one'), p1]), p1], axis=1)


def scores_to_proba(g, s, n_classes):
    """sklearn rule for LDA / LogisticRegression: binary expit, else softmax"""
    if n_classes == 2:
        return binary_from_p1(g, expit(g, s))
    return g.op('Softmax', [s], axis=1)


def col(g, x, j):
    return g.op('Slice', [x, g.i64([j]), g.i64([j + 1]), g.i64([1])])


# ------------------------------------------------------------------ estimators
def conv(g, est, x):
    """est: fitted estimator; x: double tensor holding the (float32-valued) rows python would see.
    Returns (double probabilities tensor (N, C), C)."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
                                  StackingClassifier, VotingClassifier)
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    cname = type(est).__name__

    if isinstance(est, Pipeline):
        steps = [s for _, s in est.steps if s is not None and s != 'passthrough']
        for s in steps[:-1]:
            if isinstance(s, StandardScaler):
                x = scaler32(g, x, s)
            else:
                raise Unsupported(f'pipeline step {type(s).__name__}')
        return conv(g, steps[-1], x)
    if isinstance(est, LinearDiscriminantAnalysis) or isinstance(est, LogisticRegression):
        C = len(est.classes_)
        return scores_to_proba(g, linear(g, x, est.coef_, est.intercept_), C), C
    if isinstance(est, MLPClassifier):
        return mlp(g, est, x)
    if cname == 'NystroemSVM':
        return nystroem_svm(g, est, x)
    if cname == 'PLSDA':
        return plsda(g, est, x)
    if cname == 'XGB':
        return xgb(g, est.m_, x, len(est.classes_))
    if cname == 'XGBClassifier':
        return xgb(g, est, x, len(est.classes_))
    if isinstance(est, (RandomForestClassifier, ExtraTreesClassifier)):
        return forest(g, est, x)
    if isinstance(est, HistGradientBoostingClassifier):
        return hgb(g, est, x)
    if isinstance(est, VotingClassifier):
        return vote(g, est, x)
    if isinstance(est, StackingClassifier):
        return stack(g, est, x)
    if isinstance(est, KNeighborsClassifier):
        return knn(g, est, x)
    raise Unsupported(f'estimator {cname}')


def mlp(g, est, x):
    act = {'relu': 'Relu', 'tanh': 'Tanh', 'logistic': 'Sigmoid', 'identity': None}
    h = x
    n = len(est.coefs_)
    for i, (W, b) in enumerate(zip(est.coefs_, est.intercepts_)):
        h = g.op('Add', [g.op('MatMul', [h, g.d(np.asarray(W, np.float64), 'W')]), g.d(np.asarray(b, np.float64), 'b')])
        if i < n - 1:
            a = act[est.activation]
            if a == 'Sigmoid':
                h = expit(g, h)
            elif a:
                h = g.op(a, [h])
    C = len(est.classes_)
    if est.out_activation_ == 'logistic':
        if C != 2:
            raise Unsupported('multi-label MLP')
        return binary_from_p1(g, expit(g, h)), C
    if est.out_activation_ == 'softmax':
        return g.op('Softmax', [h], axis=1), C
    raise Unsupported(f'MLP output {est.out_activation_}')


def nystroem_svm(g, est, x):
    from sklearn.kernel_approximation import Nystroem
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    steps = [s for _, s in est.m_.steps]
    if not (len(steps) == 3 and isinstance(steps[0], StandardScaler) and isinstance(steps[1], Nystroem)
            and isinstance(steps[2], LinearSVC)):
        raise Unsupported('NystroemSVM layout')
    sc, ny, svc = steps
    if ny.kernel != 'rbf':
        raise Unsupported(f'Nystroem kernel {ny.kernel}')
    gamma = ny.gamma if ny.gamma is not None else 1.0 / g.nf
    xs = scaler32(g, x, sc)                                       # float32 values (double tensor)
    Cm = np.asarray(ny.components_, np.float64)                   # float32 landmarks
    if np.asarray(ny.components_).dtype != np.float32:
        raise Unsupported('Nystroem components not float32')
    # sklearn: euclidean_distances on float32 -> float64 chunks: -2 x.c + |x|^2 + |c|^2, stored float32
    xx = g.op('ReduceSum', [g.op('Mul', [xs, xs]), g.i64([1])], keepdims=1)
    cc = g.d((Cm * Cm).sum(axis=1)[None, :], 'cc')
    d2 = g.op('Add', [g.op('Add', [g.op('Mul', [g.op('MatMul', [xs, g.d(Cm.T, 'compT')]), g.d(-2.0)]), xx]), cc])
    d2 = g.round32(d2)
    d2 = g.op('Max', [d2, g.d(0.0, 'zero')])
    # K *= -gamma (float32 * float32(gamma)); exp in float32
    k = g.round32(g.op('Mul', [d2, g.d(float(np.float32(-gamma)), 'mgamma')]))
    k = g.round32(g.op('Exp', [k]))
    emb = g.op('MatMul', [k, g.d(np.asarray(ny.normalization_, np.float64).T, 'normT')])
    if np.asarray(ny.normalization_).dtype == np.float32:
        emb = g.round32(emb)
    dec = linear(g, emb, svc.coef_, svc.intercept_)              # (N, 1) binary, (N, C) else
    C = len(est.classes_)
    if svc.coef_.shape[0] == 1:
        dec = g.op('Concat', [g.op('Neg', [dec]), dec], axis=1)
    return g.op('Softmax', [g.op('Mul', [dec, g.d(2.0)])], axis=1), C


def plsda(g, est, x):
    p = est.pls_
    if getattr(p, '_predict_1d', False):
        raise Unsupported('PLS with one target')
    xc = g.round32(g.op('Sub', [x, g.d(np.asarray(p._x_mean, np.float64), 'xmean')]))
    pred = linear(g, xc, p.coef_, p.intercept_)
    s = g.op('Add', [g.op('Max', [pred, g.d(0.0, 'zero')]), g.d(1e-6)])
    tot = g.op('ReduceSum', [s, g.i64([1])], keepdims=1)
    return g.op('Div', [s, tot]), len(est.classes_)


# ------------------------------------------------------------------ trees
def tree_ensemble(g, x, trees, n_targets, mode, base_values):
    """trees: list of dicts with left, right (-1 = leaf), feature, threshold (float64), and
    leaf_w (n_nodes, n_targets) float64 (used at leaves). Returns float (N, n_targets) raw sums."""
    g.trees = True
    tid, nid, feat, thr, modes, tn, fn = [], [], [], [], [], [], []
    t_tid, t_nid, t_ids, t_w = [], [], [], []
    for ti, t in enumerate(trees):
        left, right = np.asarray(t['left']), np.asarray(t['right'])
        n = len(left)
        leaf = left < 0
        ids = np.arange(n)
        tid.append(np.full(n, ti, np.int64)); nid.append(ids)
        feat.append(np.where(leaf, 0, t['feature']).astype(np.int64))
        thr.append(np.where(leaf, 0.0, t['threshold']).astype(np.float64))
        modes.append(np.where(leaf, 'LEAF', mode))
        tn.append(np.where(leaf, 0, left).astype(np.int64)); fn.append(np.where(leaf, 0, right).astype(np.int64))
        li = ids[leaf]
        w = np.asarray(t['leaf_w'], np.float64)[leaf]                 # (n_leaves, n_targets)
        for k in range(n_targets):
            t_tid.append(np.full(len(li), ti, np.int64)); t_nid.append(li)
            t_ids.append(np.full(len(li), k, np.int64)); t_w.append(w[:, k])
    cat = np.concatenate
    attrs = dict(
        n_targets=int(n_targets), aggregate_function='SUM', post_transform='NONE',
        nodes_treeids=cat(tid).tolist(), nodes_nodeids=cat(nid).tolist(), nodes_featureids=cat(feat).tolist(),
        nodes_modes=cat(modes).tolist(), nodes_truenodeids=cat(tn).tolist(), nodes_falsenodeids=cat(fn).tolist(),
        nodes_values_as_tensor=numpy_helper.from_array(cat(thr), 'nodes_values_as_tensor'),
        target_treeids=cat(t_tid).tolist(), target_nodeids=cat(t_nid).tolist(), target_ids=cat(t_ids).tolist(),
        target_weights_as_tensor=numpy_helper.from_array(cat(t_w), 'target_weights_as_tensor'),
        base_values_as_tensor=numpy_helper.from_array(np.asarray(base_values, np.float64).reshape(-1),
                                                      'base_values_as_tensor'))
    return g.op('TreeEnsembleRegressor', [x], domain='ai.onnx.ml', p='trees', **attrs)


def forest(g, est, x):
    C = len(est.classes_)
    trees = []
    nt = len(est.estimators_)
    for e in est.estimators_:
        tr = e.tree_
        v = np.asarray(tr.value[:, 0, :C], np.float64)
        s = v.sum(axis=1, keepdims=True)
        if not np.allclose(s[tr.children_left < 0], 1.0, atol=1e-12):
            v = v / np.where(s > 0, s, 1.0)
        w = v[:, 1:2] / nt if C == 2 else v / nt                     # binary: P(classes_[1]) only
        trees.append({'left': tr.children_left, 'right': tr.children_right, 'feature': tr.feature,
                      'threshold': tr.threshold, 'leaf_w': w})
    raw = tree_ensemble(g, x, trees, 1 if C == 2 else C, 'BRANCH_LEQ', np.zeros(1 if C == 2 else C))
    raw = g.cast(raw, F64)
    return (binary_from_p1(g, raw) if C == 2 else raw), C


def hgb(g, est, x):
    C = len(est.classes_)
    K = est.n_trees_per_iteration_
    trees = []
    for it in est._predictors:
        for k, pr in enumerate(it):
            nd = pr.nodes
            if nd['is_categorical'].any():
                raise Unsupported('categorical HGB splits')
            leaf = nd['is_leaf'].astype(bool)
            w = np.zeros((len(nd), K))
            w[:, k] = nd['value']
            trees.append({'left': np.where(leaf, -1, nd['left'].astype(np.int64)),
                          'right': np.where(leaf, -1, nd['right'].astype(np.int64)),
                          'feature': nd['feature_idx'], 'threshold': nd['num_threshold'], 'leaf_w': w})
    base = np.asarray(est._baseline_prediction, np.float64).reshape(-1)
    raw = g.cast(tree_ensemble(g, x, trees, K, 'BRANCH_LEQ', base), F64)
    if C == 2 and K == 1:
        return binary_from_p1(g, expit(g, raw)), C
    return g.op('Softmax', [raw], axis=1), C


def xgb_trees(booster):
    """xgboost JSON model -> (trees with class group, base margin offset unknown, objective)"""
    js = json.loads(booster.save_raw('json'))
    gb = js['learner']['gradient_booster']
    if gb.get('name') != 'gbtree':
        raise Unsupported(f'xgboost booster {gb.get("name")}')
    model = gb['model']
    out = []
    for t, grp in zip(model['trees'], model['tree_info']):
        if int(t['tree_param'].get('num_deleted', '0')) != 0:
            raise Unsupported('xgboost tree with deleted nodes')
        if any(int(s) != 0 for s in t.get('split_type', [])):
            raise Unsupported('xgboost categorical split')
        left = np.asarray(t['left_children'], np.int64)
        cond = np.asarray(t['split_conditions'], np.float64).astype(np.float32).astype(np.float64)
        out.append({'left': left, 'right': np.asarray(t['right_children'], np.int64),
                    'feature': np.asarray(t['split_indices'], np.int64), 'threshold': cond, 'leaf': cond,
                    'group': int(grp)})
    return out, js['learner']['objective']['name']


def xgb_margin_numpy(trees, X, n_groups):
    """reference tree sums in numpy (to find the base margin and to check the parsing)"""
    X = np.asarray(X, np.float32)
    out = np.zeros((len(X), n_groups))
    rows = np.arange(len(X))
    for t in trees:
        node = np.zeros(len(X), np.int64)
        for _ in range(64):
            lf = t['left'][node] < 0
            if lf.all():
                break
            f = t['feature'][node]
            go_left = X[rows, f] < t['threshold'][node].astype(np.float32)
            nxt = np.where(go_left, t['left'][node], t['right'][node])
            node = np.where(lf, node, nxt)
        out[:, t['group']] += t['leaf'][node]
    return out


def xgb(g, clf, x, n_classes, X_check=None):
    import xgboost
    booster = clf.get_booster()
    trees, obj = xgb_trees(booster)
    n_groups = 1 if obj in ('binary:logistic', 'reg:logistic') else n_classes
    if obj not in ('binary:logistic', 'multi:softprob', 'multi:softmax'):
        raise Unsupported(f'xgboost objective {obj}')
    # base margin: xgboost margin minus our tree sums on some rows (constant per group)
    if X_check is None:
        X_check = XGB_CHECK_ROWS.get('X')
    if X_check is None:
        raise Unsupported('xgboost needs check rows to find the base margin')
    Xc = np.asarray(X_check[:2000], np.float32)
    margin = np.asarray(booster.predict(xgboost.DMatrix(Xc), output_margin=True), np.float64).reshape(len(Xc), -1)
    mine = xgb_margin_numpy(trees, Xc, n_groups)
    off = margin - mine
    base = np.median(off, axis=0)
    if np.abs(off - base).max() > 1e-4:
        raise Unsupported(f'xgboost tree parsing mismatch ({np.abs(off - base).max():.2e})')
    ens = [{'left': t['left'], 'right': t['right'], 'feature': t['feature'], 'threshold': t['threshold'],
            'leaf_w': np.eye(n_groups)[t['group']][None, :] * t['leaf'][:, None]} for t in trees]
    raw = g.cast(tree_ensemble(g, x, ens, n_groups, 'BRANCH_LT', base), F64)
    if n_groups == 1:
        return binary_from_p1(g, expit(g, raw)), 2
    return g.op('Softmax', [raw], axis=1), n_classes


XGB_CHECK_ROWS = {}            # set by the exporter: real rows used to read xgboost's base margin


# ------------------------------------------------------------------ ensembles
def vote(g, est, x):
    if est.voting != 'soft':
        raise Unsupported('hard voting')
    members = [e for e in est.estimators_ if e is not None and e != 'drop']
    w = est._weights_not_none
    ps, C = [], len(est.classes_)
    for e in members:
        p, c = conv(g, e, x)
        if c != C:
            raise Unsupported('vote member classes')
        ps.append(p)
    if w is None:
        s = g.op('Sum', ps) if len(ps) > 1 else ps[0]
        return g.op('Div', [s, g.d(float(len(ps)))]), C
    w = np.asarray(w, np.float64)
    s = g.op('Sum', [g.op('Mul', [p, g.d(wi)]) for p, wi in zip(ps, w)])
    return g.op('Div', [s, g.d(float(w.sum()))]), C


def stack(g, est, x):
    from sklearn.linear_model import LogisticRegression
    if est.passthrough:
        raise Unsupported('stacking passthrough')
    C = len(est.classes_)
    feats = []
    for e, meth in zip(est.estimators_, est.stack_method_):
        if e == 'drop':
            continue
        if meth != 'predict_proba':
            raise Unsupported(f'stack method {meth}')
        p, c = conv(g, e, x)
        feats.append(col(g, p, 1) if C == 2 else p)
    xm = g.op('Concat', feats, axis=1)
    fe = est.final_estimator_
    if not isinstance(fe, LogisticRegression):
        raise Unsupported(f'stacking final {type(fe).__name__}')
    return scores_to_proba(g, linear(g, xm, fe.coef_, fe.intercept_), C), C


# ------------------------------------------------------------------ kNN
KNN_CHUNK = 128          # rows per Scan step: the (chunk, M) float32 score matrix stays ~27 MB for M = 53k
KNN_EXTRA = 24           # candidates kept from the float32 pass beyond k, re-ranked in double


def knn(g, est, x):
    """KNeighborsClassifier, brute force, euclidean. For these pipelines sklearn 1.9 predict_proba
    takes the kneighbors path (ArgKminClassMode.is_usable_for is False): squared distances
    -2 x.y + |y|^2 + |x|^2 from the float32 data upcast to float64, the k smallest, distance = sqrt,
    weights 1 / distance (a row with a zero distance -> only its zero-distance neighbours count, weight
    1), class sums normalised.
    Graph: rows in chunks of KNN_CHUNK (Scan). Per chunk a float32 Gemm ranks all training rows
    (|y|^2 - 2 x.y), the k + KNN_EXTRA best are kept, their squared distances are recomputed exactly
    in double (sum of squared differences) and the k smallest of those are the neighbours. The
    neighbour choice is discrete (like a tree split), so the exporter applies the tree tie rule."""
    g.trees = True
    if est.metric not in ('minkowski', 'euclidean') or (est.metric == 'minkowski' and est.p != 2):
        raise Unsupported(f'kNN metric {est.metric}')
    if est.weights not in ('uniform', 'distance'):
        raise Unsupported(f'kNN weights {est.weights}')
    if getattr(est, 'outputs_2d_', False):
        raise Unsupported('kNN multi-output')
    Y = np.asarray(est._fit_X)
    if Y.dtype != np.float32:
        raise Unsupported('kNN fit data not float32')
    k, C, F = int(est.n_neighbors), len(est.classes_), Y.shape[1]
    M = len(Y)
    kc = min(M, k + KNN_EXTRA)
    Y32 = g.const(Y, np.float32, 'knnY')                                   # (M, F) the only copy in the file
    yy = g.const((Y.astype(np.float64) ** 2).sum(axis=1).astype(np.float32)[None, :], np.float32, 'knnYY')
    lab = g.cast(g.const(np.asarray(est._y, np.int64), np.int64, 'knnLab'), I64)
    onehot = g.d(np.eye(C), 'knnEye')
    B = KNN_CHUNK
    n = g.op('Shape', [x], start=0, end=1)
    pad = g.op('Mod', [g.op('Sub', [g.i64([B]), g.op('Mod', [n, g.i64([B])])]), g.i64([B])])
    pads = g.op('Concat', [g.i64([0, 0]), pad, g.i64([0])], axis=0)
    xp = g.op('Pad', [x, pads, g.d(0.0)], mode='constant')
    xr = g.op('Reshape', [xp, g.i64([-1, B, F])])
    b = Graph(F, 'knn_chunk')
    b.k = g.k + 100000
    xc = 'chunk_in'                                                        # (B, F) double, float32 values
    x32 = b.cast(xc, F32)
    r = b.op('Gemm', [x32, Y32, yy], alpha=-2.0, beta=1.0, transB=1)      # (B, M) |y|^2 - 2 x.y, float32
    _, cand = b.op('TopK', [r, b.i64([kc])], outs=2, axis=1, largest=0, sorted=1)
    yc = b.cast(b.op('Gather', [Y32, cand], axis=0), F64)                 # (B, kc, F)
    diff = b.op('Sub', [yc, b.op('Unsqueeze', [xc, b.i64([1])])])
    d2 = b.op('ReduceSum', [b.op('Mul', [diff, diff]), b.i64([2])], keepdims=0)   # (B, kc) exact
    vals, pos = b.op('TopK', [d2, b.i64([k])], outs=2, axis=1, largest=0, sorted=1)
    idx = b.op('GatherElements', [cand, pos], axis=1)                     # (B, k) training row index
    if est.weights == 'distance':
        w = b.op('Div', [b.d(1.0), b.op('Sqrt', [vals])])
        inf = b.cast(b.op('IsInf', [w]), F64)
        row = b.op('Greater', [b.op('ReduceMax', [inf], axes=[1], keepdims=1), b.d(0.0)])
        w = b.op('Where', [row, inf, w])
    else:
        w = b.op('Add', [b.op('Mul', [vals, b.d(0.0)]), b.d(1.0)])
    lb = b.op('Gather', [onehot, b.op('Gather', [lab, idx], axis=0)], axis=0)    # (B, k, C)
    sc = b.op('ReduceSum', [b.op('Mul', [lb, b.op('Unsqueeze', [w, b.i64([2])])]), b.i64([1])], keepdims=0)
    tot = b.op('ReduceSum', [sc, b.i64([1])], keepdims=1)
    b.nodes.append(helper.make_node('Div', [sc, tot], ['chunk_out']))
    body = helper.make_graph(b.nodes, 'knn_chunk',
                             [helper.make_tensor_value_info('chunk_in', F64, [B, F])],
                             [helper.make_tensor_value_info('chunk_out', F64, [B, C])],
                             initializer=b.inits)
    g.k = b.k + 1
    sc_out = g.op('Scan', [xr], body=body, num_scan_inputs=1)
    flat = g.op('Reshape', [sc_out, g.i64([-1, C])])
    return g.op('Slice', [flat, g.i64([0]), n, g.i64([0])]), C


# ------------------------------------------------------------------ entry point
def to_onnx(est, n_features, check_rows=None, name='spectral_live_model'):
    """returns (onnx.ModelProto, n_classes, has_trees)"""
    XGB_CHECK_ROWS['X'] = check_rows
    g = Graph(n_features, name)
    xd = g.cast('X', F64)
    probs, C = conv(g, est, xd)
    m = g.model(probs, C)
    return m, C, g.trees
