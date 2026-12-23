"""Model-independent multiclass accuracy, Brier score, and ECE."""
from __future__ import annotations

import numpy as np


def compute_metrics(probabilities, targets, n_bins: int = 15):
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(targets, dtype=int)
    if p.ndim != 2 or p.shape[0] == 0:
        raise ValueError("Expected non-empty probability array of shape [N, C]")
    if len(y) != len(p) or np.any((y < 0) | (y >= p.shape[1])):
        raise ValueError("Invalid target labels")
    if not np.all(np.isfinite(p)) or np.any(p < -1e-6):
        raise ValueError("Non-finite or negative probabilities")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Each probability vector must sum to 1")
    if n_bins < 1:
        raise ValueError("n_bins must be positive")

    predictions = p.argmax(axis=1)
    correct = predictions == y
    confidence = p.max(axis=1)
    y_onehot = np.eye(p.shape[1], dtype=np.float64)[y]
    brier = ((p - y_onehot) ** 2).sum(axis=1).mean()
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    bin_data = []
    for b in range(n_bins):
        idx = bins == b
        if not np.any(idx):
            continue
        acc_b = float(correct[idx].mean())
        conf_b = float(confidence[idx].mean())
        ece += float(idx.mean()) * abs(acc_b - conf_b)
        bin_data.append({"bin": b, "count": int(idx.sum()), "accuracy": acc_b, "confidence": conf_b})
    return {
        "n": int(len(p)),
        "accuracy": float(correct.mean()),
        "ece": float(ece),
        "brier": float(brier),
        "n_bins": n_bins,
        "bins": bin_data,
    }


def mcnemar_exact(correct_a, correct_b):
    """Exact two-sided McNemar test on paired per-question correctness.

    Returns (only_a, only_b, p): questions right only under A, only under B, and the p-value.
    """
    import math
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("Paired correctness arrays must have the same shape")
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return only_a, only_b, min(1.0, 2 * tail)


# ---- Post-hoc temperature scaling (Guo et al., 2017) ----

def _log_probs(probabilities):
    return np.log(np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, None))


def apply_temperature(probabilities, temperature):
    """Rescale saved probabilities as softmax(logits / T).

    log(p) equals the model's four-option logits up to a per-row constant, which
    softmax ignores, so this needs only the saved probabilities. T > 1 softens
    (less confident), T < 1 sharpens; the argmax, and so accuracy, never changes.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    z = _log_probs(probabilities) / temperature
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(probabilities, targets):
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(targets, dtype=int)
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean())


def fit_temperature(probabilities, targets, t_min=0.05, t_max=20.0, iters=100):
    """Temperature minimizing NLL on held-out data (fit on validation, report on other data).

    NLL is convex in 1/T, so a golden-section search over 1/T finds the optimum.
    """
    lo, hi = 1.0 / t_max, 1.0 / t_min
    f = lambda beta: nll(apply_temperature(probabilities, 1.0 / beta), targets)
    g = (np.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = f(a), f(b)
    for _ in range(iters):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = f(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = f(b)
    return float(1.0 / ((lo + hi) / 2))


# ---- Training-free debiasing of the answer letters ----

def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def estimate_prior(probabilities):
    """Average predicted distribution over A-D. Needs no labels: the model's built-in letter preference."""
    return np.asarray(probabilities, dtype=np.float64).mean(axis=0)


def apply_prior_correction(probabilities, prior):
    """Divide out a letter preference and renormalize: p(c) / prior(c). Changes the argmax (and so accuracy)."""
    p = np.asarray(probabilities, dtype=np.float64) / np.asarray(prior, dtype=np.float64)
    return p / p.sum(axis=1, keepdims=True)


def apply_bias_temperature(probabilities, temperature, bias):
    """softmax(logits / T + b): a temperature plus one offset per letter."""
    return _softmax(_log_probs(probabilities) / temperature + np.asarray(bias, dtype=np.float64))


def fit_bias_temperature(probabilities, targets, iters=100):
    """Fit T and per-letter offsets b by minimizing NLL (needs labels; fit on held-out data).

    With a = 1/T this is a multinomial logistic regression on the fixed log-probabilities, convex in
    (a, b); solved with damped Newton steps. Offsets are centered (only their differences matter).
    """
    z0 = _log_probs(probabilities)
    n, k = z0.shape
    y = np.eye(k)[np.asarray(targets, dtype=int)]
    X = np.concatenate([z0[:, :, None], np.broadcast_to(np.eye(k), (n, k, k))], axis=2)  # (n, k, 1+k)
    theta = np.zeros(1 + k); theta[0] = 1.0
    loss = lambda th: -np.sum(y * np.log(np.clip(_softmax(X @ th), 1e-300, None))) / n
    cur = loss(theta)
    for _ in range(iters):
        p = _softmax(X @ theta)
        grad = np.einsum("nc,ncd->d", p - y, X) / n
        mean_x = np.einsum("nc,ncd->nd", p, X)
        H = (np.einsum("nc,ncd,nce->de", p, X, X) - mean_x.T @ mean_x) / n + 1e-8 * np.eye(1 + k)
        step = np.linalg.solve(H, grad)
        t = 1.0
        while t > 1e-6 and loss(theta - t * step) > cur:
            t /= 2
        new = loss(theta - t * step)
        if new > cur:
            break
        theta, done = theta - t * step, cur - new < 1e-12
        cur = new
        if done:
            break
    if theta[0] <= 0:
        raise ValueError("Fitted inverse temperature is not positive")
    b = theta[1:]
    return float(1.0 / theta[0]), b - b.mean()


# ---- Other post-hoc calibration maps (Guo et al., 2017; Zadrozny & Elkan, 2001/2002) ----
# Each fit_* takes held-out (probabilities, targets) and returns a function mapping new probabilities
# to calibrated probabilities. Vector/matrix scaling and the per-class binning methods can change the
# argmax (and so accuracy); temperature scaling cannot.

def _fit_linear_softmax(X, targets, theta0, l2=0.0, iters=100):
    """Minimize mean NLL of softmax(X @ theta) + l2/2 * |theta - theta0|^2 by damped Newton.

    X has shape (n, k, d): the logit of class c for row i is X[i, c] @ theta. Convex in theta.
    """
    n, k, d = X.shape
    y = np.eye(k)[np.asarray(targets, dtype=int)]
    theta = np.asarray(theta0, dtype=np.float64).copy()
    th0 = theta.copy()
    loss = lambda th: (-np.sum(y * np.log(np.clip(_softmax(X @ th), 1e-300, None))) / n
                       + 0.5 * l2 * np.sum((th - th0) ** 2))
    cur = loss(theta)
    for _ in range(iters):
        p = _softmax(X @ theta)
        grad = np.einsum("nc,ncd->d", p - y, X) / n + l2 * (theta - th0)
        mean_x = np.einsum("nc,ncd->nd", p, X)
        H = ((np.einsum("nc,ncd,nce->de", p, X, X) - mean_x.T @ mean_x) / n
             + (l2 + 1e-8) * np.eye(d))
        step = np.linalg.solve(H, grad)
        t = 1.0
        while t > 1e-6 and loss(theta - t * step) > cur:
            t /= 2
        new = loss(theta - t * step)
        if new > cur:
            break
        theta, done = theta - t * step, cur - new < 1e-12
        cur = new
        if done:
            break
    return theta


def fit_vector_scaling(probabilities, targets, l2=0.0):
    """softmax(w * logits + b): one scale and one offset per letter (2k parameters)."""
    z = _log_probs(probabilities)
    n, k = z.shape
    eye = np.broadcast_to(np.eye(k), (n, k, k))
    X = np.concatenate([eye * z[:, :, None], eye], axis=2)          # (n, k, 2k)
    theta = _fit_linear_softmax(X, targets, np.r_[np.ones(k), np.zeros(k)], l2)
    w, b = theta[:k], theta[k:]
    return lambda Q: _softmax(_log_probs(Q) * w + b)


def fit_matrix_scaling(probabilities, targets, l2=1e-3):
    """softmax(W @ logits + b): a full k x k matrix plus offsets (k^2 + k parameters).

    A small ridge toward (W = I, b = 0) keeps it stable; it is the most flexible scaling method
    and the one most prone to overfitting on small fitting sets.
    """
    z = _log_probs(probabilities)
    n, k = z.shape
    X = np.zeros((n, k, k * k + k))
    for c in range(k):
        X[:, c, c * k:(c + 1) * k] = z                               # row c of W
        X[:, c, k * k + c] = 1.0                                     # offset b_c
    theta0 = np.r_[np.eye(k).ravel(), np.zeros(k)]
    theta = _fit_linear_softmax(X, targets, theta0, l2)
    W, b = theta[:k * k].reshape(k, k), theta[k * k:]
    return lambda Q: _softmax(_log_probs(Q) @ W.T + b)


def _renormalize(q, floor=1e-6):
    q = np.clip(q, floor, None)
    return q / q.sum(axis=1, keepdims=True)


def fit_histogram_binning(probabilities, targets, n_bins=15):
    """One-vs-rest histogram binning: each letter's probability is replaced by the fraction of
    fitting questions in its equal-width bin whose answer is that letter; then renormalized.
    Empty bins keep the bin midpoint."""
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(targets, dtype=int)
    k = p.shape[1]
    edges = np.linspace(0, 1, n_bins + 1)
    mids = (edges[:-1] + edges[1:]) / 2
    tables = []
    for c in range(k):
        b = np.minimum((p[:, c] * n_bins).astype(int), n_bins - 1)
        hit = (y == c).astype(float)
        cnt = np.bincount(b, minlength=n_bins)
        pos = np.bincount(b, weights=hit, minlength=n_bins)
        tables.append(np.where(cnt > 0, pos / np.maximum(cnt, 1), mids))

    def transform(Q):
        Q = np.asarray(Q, dtype=np.float64)
        out = np.empty_like(Q)
        for c in range(k):
            out[:, c] = tables[c][np.minimum((Q[:, c] * n_bins).astype(int), n_bins - 1)]
        return _renormalize(out)
    return transform


def _isotonic_increasing(x, y):
    """Pool-adjacent-violators: non-decreasing least-squares fit of y on sorted x.
    Returns (block x-centers, block values) for interpolation."""
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order].astype(float)
    vals, wts, xsum = [], [], []
    for xi, yi in zip(xs, ys):
        vals.append(yi); wts.append(1.0); xsum.append(xi)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            s = xsum[-2] + xsum[-1]
            vals[-2:], wts[-2:], xsum[-2:] = [v], [w], [s]
    centers = np.array(xsum) / np.array(wts)
    return centers, np.array(vals)


def fit_isotonic(probabilities, targets):
    """One-vs-rest isotonic regression: a monotone map per letter from p(letter) to the empirical
    frequency of that letter being correct; then renormalized."""
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(targets, dtype=int)
    k = p.shape[1]
    maps = [_isotonic_increasing(p[:, c], (y == c).astype(float)) for c in range(k)]

    def transform(Q):
        Q = np.asarray(Q, dtype=np.float64)
        out = np.column_stack([np.interp(Q[:, c], *maps[c]) for c in range(k)])
        return _renormalize(out)
    return transform


# ---- Uncertainty: bootstrap over questions ----

_METRICS = ("accuracy", "ece", "brier")


def bootstrap_ci(probabilities, targets, n_boot=1000, alpha=0.05, n_bins=15, seed=0):
    """Point estimate and (1 - alpha) percentile interval for accuracy, ECE and Brier.

    Resamples questions with replacement. Returns {metric: (point, low, high)}.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(targets, dtype=int)
    point = compute_metrics(p, y, n_bins)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in _METRICS}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        m = compute_metrics(p[idx], y[idx], n_bins)
        for k in _METRICS:
            draws[k].append(m[k])
    return {k: (point[k], float(np.quantile(draws[k], alpha / 2)), float(np.quantile(draws[k], 1 - alpha / 2)))
            for k in _METRICS}


def paired_bootstrap_diff(probs_a, probs_b, targets, n_boot=1000, alpha=0.05, n_bins=15, seed=0):
    """Difference B - A for each metric on the same questions, with a paired bootstrap interval.

    If the interval excludes 0, the difference is unlikely to be resampling noise.
    Returns {metric: (diff, low, high)}.
    """
    pa = np.asarray(probs_a, dtype=np.float64)
    pb = np.asarray(probs_b, dtype=np.float64)
    y = np.asarray(targets, dtype=int)
    if pa.shape != pb.shape or len(y) != len(pa):
        raise ValueError("Both models must be evaluated on the same questions")
    ma, mb = compute_metrics(pa, y, n_bins), compute_metrics(pb, y, n_bins)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in _METRICS}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        a, b = compute_metrics(pa[idx], y[idx], n_bins), compute_metrics(pb[idx], y[idx], n_bins)
        for k in _METRICS:
            draws[k].append(b[k] - a[k])
    return {k: (mb[k] - ma[k], float(np.quantile(draws[k], alpha / 2)), float(np.quantile(draws[k], 1 - alpha / 2)))
            for k in _METRICS}
