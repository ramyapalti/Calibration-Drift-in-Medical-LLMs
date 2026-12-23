"""CPU-only analysis of saved predictions.jsonl files: temperature scaling, bootstrap intervals,
and paired model comparisons. No GPU or model needed.

Temperature scaling: fit T on validation predictions, report on other data (test / MedMCQA):
    python -m medcal.calibrate temperature --fit runs/eval/ce_val/predictions.jsonl \
        --apply runs/eval/ce_test/predictions.jsonl runs/eval/ce_medmcqa/predictions.jsonl

Only validation predictions so far? Fit on a random half, report on the other half:
    python -m medcal.calibrate temperature --fit runs/eval/ce_val/predictions.jsonl --split-half

Compare two models evaluated on the same questions (B - A, paired bootstrap + McNemar):
    python -m medcal.calibrate compare runs/eval/ce_val/predictions.jsonl runs/eval/brier5_val/predictions.jsonl

Training-free letter debiasing (fit on a random half, report on the other half, repeated):
    python -m medcal.calibrate debias outputs/eval/baseline_val/predictions.jsonl outputs/eval/ce_s42_val/predictions.jsonl

Every number in the report's main and confidence tables, per model (add --latex for table rows):
    python -m medcal.calibrate summary outputs/eval/{baseline,ce_s42,brier_l1_s42,brier_l5_s42}_val/predictions.jsonl

How the Brier term's gradient compares with CE's (direction and size, per question) on a model's predictions:
    python -m medcal.calibrate gradients outputs/eval/ce_s42_val/predictions.jsonl

Post-hoc calibration methods compared (temperature, letter offsets, vector/matrix scaling, histogram
binning, isotonic). Validation only: repeated random halves. With --fit/--apply: fit on all of the
validation file, score on test/MedMCQA files of the SAME model:
    python -m medcal.calibrate posthoc outputs/eval/ce_s42_val/predictions.jsonl
    python -m medcal.calibrate posthoc --fit outputs/eval/ce_s42_val/predictions.jsonl \
        --apply outputs/eval/ce_s42_test/predictions.jsonl outputs/eval/ce_s42_medmcqa/predictions.jsonl
"""
from __future__ import annotations

import argparse

import numpy as np

from .metrics import (apply_bias_temperature, apply_prior_correction, apply_temperature, bootstrap_ci,
                      compute_metrics, estimate_prior, fit_bias_temperature, fit_histogram_binning, fit_isotonic,
                      fit_matrix_scaling, fit_temperature, fit_vector_scaling, mcnemar_exact, nll,
                      paired_bootstrap_diff)
from .plots import confidence_gap, load_predictions


def _fmt_ci(ci):
    return "  ".join(f"{k}={v:.4f} [{lo:.4f}, {hi:.4f}]" for k, (v, lo, hi) in ci.items())


def _report(name, P, y, T, n_boot):
    print(f"\n{name}  (n={len(y)})")
    print(f"  before (T=1):    NLL={nll(P, y):.4f}  {_fmt_ci(bootstrap_ci(P, y, n_boot))}")
    Ps = apply_temperature(P, T)
    print(f"  after (T={T:.3f}): NLL={nll(Ps, y):.4f}  {_fmt_ci(bootstrap_ci(Ps, y, n_boot))}")


def cmd_temperature(args):
    ids, P, y = load_predictions(args.fit)
    if args.split_half:
        idx = np.random.default_rng(args.seed).permutation(len(y))
        fit_idx, rep_idx = idx[: len(y) // 2], idx[len(y) // 2:]
        T = fit_temperature(P[fit_idx], y[fit_idx])
        print(f"Fitted T = {T:.3f} on a random half ({len(fit_idx)} questions) of {args.fit}")
        _report(f"{args.fit} (other half)", P[rep_idx], y[rep_idx], T, args.n_boot)
    else:
        T = fit_temperature(P, y)
        print(f"Fitted T = {T:.3f} on {args.fit} ({len(y)} questions)  "
              f"[T > 1 means the model was overconfident]")
        if not args.apply:
            print("Pass --apply <predictions.jsonl ...> to report on held-out data "
                  "(numbers on the fitting set itself are optimistic), or use --split-half.")
    for path in args.apply or []:
        _, Pa, ya = load_predictions(path)
        _report(path, Pa, ya, T, args.n_boot)


def cmd_compare(args):
    ids_a, Pa, y = load_predictions(args.a)
    ids_b, Pb, yb = load_predictions(args.b)
    if ids_a != ids_b or not (y == yb).all():
        raise SystemExit("The two files are not on the same questions in the same order")
    print(f"A = {args.a}\nB = {args.b}\n(n={len(y)}; differences are B - A with 95% paired bootstrap intervals)")
    for k, (d, lo, hi) in paired_bootstrap_diff(Pa, Pb, y, args.n_boot).items():
        verdict = "interval excludes 0" if (lo > 0 or hi < 0) else "consistent with no difference"
        print(f"  {k:8s} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]  {verdict}")
    only_a, only_b, p = mcnemar_exact(Pa.argmax(1) == y, Pb.argmax(1) == y)
    print(f"  McNemar (accuracy): right only by A = {only_a}, only by B = {only_b}, p = {p:.3f}")


LETTERS = "ABCD"

# name -> (needs labels?, fit(P_fit, y_fit) -> transform(P) )
DEBIAS_METHODS = {
    "none": (False, lambda P, y: (lambda Q: Q)),
    "temperature": (True, lambda P, y: (lambda Q, T=fit_temperature(P, y): apply_temperature(Q, T))),
    "prior (no labels)": (False, lambda P, y: (lambda Q, pr=estimate_prior(P): apply_prior_correction(Q, pr))),
    "prior + temperature": (True, lambda P, y: _prior_then_temperature(P, y)),
    "letter offsets + temperature": (True, lambda P, y: (lambda Q, f=fit_bias_temperature(P, y): apply_bias_temperature(Q, *f))),
}


def _prior_then_temperature(P, y):
    prior = estimate_prior(P)
    T = fit_temperature(apply_prior_correction(P, prior), y)
    return lambda Q: apply_temperature(apply_prior_correction(Q, prior), T)


def _letter_counts(P):
    c = np.bincount(P.argmax(1), minlength=4)
    return " ".join(f"{LETTERS[i]}={c[i]}" for i in range(4))


def cmd_debias(args):
    """Each method is fitted on a random half and scored on the other half; repeated over --splits splits."""
    for path in args.files:
        _, P, y = load_predictions(path)
        print(f"\n{path}  (n={len(y)}; fit on a random half, scored on the other; mean ± sd over {args.splits} splits)")
        print(f"  gold letters:      {' '.join(f'{LETTERS[i]}={c}' for i, c in enumerate(np.bincount(y, minlength=4)))}")
        print(f"  predicted letters: {_letter_counts(P)}   mean prob per letter: {np.round(estimate_prior(P), 3).tolist()}")
        rng = np.random.default_rng(args.seed)
        splits = [rng.permutation(len(y)) for _ in range(args.splits)]
        print(f"  {'method':30s} {'labels':>6s}  {'accuracy':>15s}  {'ece':>15s}  {'brier':>15s}")
        for name, (needs_labels, fit) in DEBIAS_METHODS.items():
            rows = []
            for idx in splits:
                a, b = idx[: len(y) // 2], idx[len(y) // 2:]
                m = compute_metrics(fit(P[a], y[a])(P[b]), y[b])
                rows.append([m["accuracy"], m["ece"], m["brier"]])
            mu, sd = np.mean(rows, 0), np.std(rows, 0)
            cells = "  ".join(f"{mu[i]:.3f} ± {sd[i]:.3f}" for i in range(3))
            print(f"  {name:30s} {'yes' if needs_labels else 'no':>6s}  {cells}")
        T, b = fit_bias_temperature(P, y)
        print(f"  letter offsets + temperature fitted on all {len(y)}: T={T:.2f}, offsets "
              + " ".join(f"{LETTERS[i]}={b[i]:+.2f}" for i in range(4))
              + f"; debiased predicted letters: {_letter_counts(apply_bias_temperature(P, T, b))}")


# name -> (parameters, fit(P_fit, y_fit) -> transform(P)). All need labels on the fitting set.
POSTHOC_METHODS = {
    "none": ("0", lambda P, y: (lambda Q: Q)),
    "temperature": ("1", DEBIAS_METHODS["temperature"][1]),
    "letter offsets + temperature": ("1+4", DEBIAS_METHODS["letter offsets + temperature"][1]),
    "vector scaling": ("4+4", fit_vector_scaling),
    "matrix scaling": ("16+4", fit_matrix_scaling),
    "histogram binning (15)": ("4x15", fit_histogram_binning),
    "isotonic regression": ("4 maps", fit_isotonic),
}


def _scores(Q, y):
    m = compute_metrics(Q, y)
    return [m["accuracy"], m["ece"], m["brier"], nll(Q, y)]


def _header():
    print(f"  {'method':30s} {'params':>6s}  " + "  ".join(f"{h:>15s}" for h in ("accuracy", "ece", "brier", "nll")))


def cmd_posthoc(args):
    if args.fit:
        _, P, y = load_predictions(args.fit)
        fitted = {name: fit(P, y) for name, (_, fit) in POSTHOC_METHODS.items()}
        print(f"Fitted every method on all {len(y)} questions of {args.fit}")
        for path in args.apply or []:
            _, Q, yq = load_predictions(path)
            print(f"\n{path}  (n={len(yq)})")
            _header()
            for name, (k, _) in POSTHOC_METHODS.items():
                print(f"  {name:30s} {k:>6s}  " + "  ".join(f"{v:15.3f}" for v in _scores(fitted[name](Q), yq)))
        if not args.apply:
            print("Pass --apply <predictions.jsonl ...> (same model, other data) to report results.")
        return
    for path in args.files:
        _, P, y = load_predictions(path)
        print(f"\n{path}  (n={len(y)}; fit on a random half, scored on the other; mean ± sd over {args.splits} splits)")
        rng = np.random.default_rng(args.seed)
        splits = [rng.permutation(len(y)) for _ in range(args.splits)]
        _header()
        for name, (k, fit) in POSTHOC_METHODS.items():
            rows = []
            for idx in splits:
                a, b = idx[: len(y) // 2], idx[len(y) // 2:]
                rows.append(_scores(fit(P[a], y[a])(P[b]), y[b]))
            mu, sd = np.mean(rows, 0), np.std(rows, 0)
            print(f"  {name:30s} {k:>6s}  " + "  ".join(f"{mu[i]:.3f} ± {sd[i]:.3f}" for i in range(4)))


def summarize(path, n_boot=1000):
    """All per-model numbers used in the report, from one predictions.jsonl."""
    _, P, y = load_predictions(path)
    m = compute_metrics(P, y)
    conf = P.max(1)
    right = P.argmax(1) == y
    gap, lo, hi = confidence_gap(path, n_boot=n_boot)
    hi_conf = conf >= 0.8
    return {
        "n": len(y), "accuracy": m["accuracy"], "mean_conf": float(conf.mean()),
        "ece": m["ece"], "brier": m["brier"], "nll": nll(P, y),
        "gap": gap, "gap_lo": lo, "gap_hi": hi, "T": fit_temperature(P, y),
        "conf_correct": float(conf[right].mean()), "conf_incorrect": float(conf[~right].mean()),
        "n_incorrect": int((~right).sum()),
        "median_conf_incorrect": float(np.median(conf[~right])),
        "incorrect_conf_ge_0.8": float((conf[~right] >= 0.8).mean()),
        "incorrect_conf_ge_0.9": float((conf[~right] >= 0.9).mean()),
        "acc_when_conf_ge_0.8": float(right[hi_conf].mean()) if hi_conf.any() else float("nan"),
        "n_conf_ge_0.8": int(hi_conf.sum()),
        "pred_letters": np.bincount(P.argmax(1), minlength=4).tolist(),
        "gold_letters": np.bincount(y, minlength=4).tolist(),
    }


def _sgn(x):
    return f"${x:+.3f}$"


def cmd_summary(args):
    rows = [(path, summarize(path, args.n_boot)) for path in args.files]
    for path, r in rows:
        print(f"\n{path}  (n={r['n']})")
        print(f"  accuracy {r['accuracy']:.3f}   mean confidence {r['mean_conf']:.3f}   "
              f"ECE {r['ece']:.3f}   Brier {r['brier']:.3f}   NLL {r['nll']:.3f}   T {r['T']:.2f}")
        print(f"  confidence - accuracy {r['gap']:+.3f}  95% CI [{r['gap_lo']:+.3f}, {r['gap_hi']:+.3f}]"
              f"   (> 0 overconfident, < 0 underconfident)")
        print(f"  confidence when correct {r['conf_correct']:.3f}   when incorrect {r['conf_incorrect']:.3f}   "
              f"separation {r['conf_correct'] - r['conf_incorrect']:.3f}   incorrect answers {r['n_incorrect']}")
        print(f"  incorrect answers: median confidence {r['median_conf_incorrect']:.2f}, "
              f"{r['incorrect_conf_ge_0.8']:.0%} at >= 0.8, {r['incorrect_conf_ge_0.9']:.0%} at >= 0.9;   "
              f"accuracy when confidence >= 0.8: {r['acc_when_conf_ge_0.8']:.2f} ({r['n_conf_ge_0.8']} questions)")
        print(f"  predicted letters A-D {r['pred_letters']}   gold {r['gold_letters']}")
    if args.latex:
        print("\n% Main table: Acc & Conf. & ECE & Brier & Conf. - Acc. [95% CI] & T")
        for path, r in rows:
            print(f"{path} & {r['accuracy']:.3f} & {r['mean_conf']:.3f} & {r['ece']:.3f} & {r['brier']:.3f} & "
                  f"{_sgn(r['gap'])} [{_sgn(r['gap_lo'])}, {_sgn(r['gap_hi'])}] & {r['T']:.2f} \\\\")
        print("\n% Confidence table: Conf. (correct) & Conf. (incorrect) & Separation & # incorrect")
        for path, r in rows:
            print(f"{path} & {r['conf_correct']:.3f} & {r['conf_incorrect']:.3f} & "
                  f"{r['conf_correct'] - r['conf_incorrect']:.3f} & {r['n_incorrect']} \\\\")


def loss_gradients(P, y):
    """Per-question gradients w.r.t. the logits of CE and of the Brier score sum_k (p_k - y_k)^2.

    CE: p - y.  Brier: 2 p_j [(p_j - y_j) - sum_k p_k (p_k - y_k)].
    """
    Y = np.eye(P.shape[1])[y]
    g_ce = P - Y
    r = P - Y
    g_brier = 2 * P * (r - (P * r).sum(1, keepdims=True))
    return g_ce, g_brier


def cmd_gradients(args):
    for path in args.files:
        _, P, y = load_predictions(path)
        g_ce, g_br = loss_gradients(P, y)
        n_ce, n_br = np.linalg.norm(g_ce, axis=1), np.linalg.norm(g_br, axis=1)
        ok = (n_ce > 0) & (n_br > 0)
        cos = (g_ce * g_br).sum(1)[ok] / (n_ce[ok] * n_br[ok])
        ratio = n_br[ok] / n_ce[ok]
        p_true = P[np.arange(len(y)), y][ok]
        print(f"\n{path}  (n={len(y)})")
        print(f"  cosine(grad CE, grad Brier): mean {cos.mean():.3f}, median {np.median(cos):.3f}")
        print(f"  |grad Brier| / |grad CE| by probability on the correct answer:")
        for lo, hi in [(0, .1), (.1, .3), (.3, .6), (.6, .9), (.9, 1.01)]:
            sel = (p_true >= lo) & (p_true < hi)
            if sel.any():
                print(f"    p_true in [{lo}, {min(hi, 1)}]: n={sel.sum():4d}  ratio {ratio[sel].mean():.2f}")
        print(f"    overall mean ratio {ratio.mean():.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("temperature", help="Fit a temperature on one file and apply it to others")
    t.add_argument("--fit", required=True, help="predictions.jsonl to fit T on (validation)")
    t.add_argument("--apply", nargs="*", help="predictions.jsonl files from the SAME model to report on")
    t.add_argument("--split-half", action="store_true", help="Fit on a random half of --fit, report on the rest")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--n-boot", type=int, default=1000)
    t.set_defaults(func=cmd_temperature)
    c = sub.add_parser("compare", help="Paired comparison of two models on the same questions")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--n-boot", type=int, default=1000)
    c.set_defaults(func=cmd_compare)
    d = sub.add_parser("debias", help="Training-free letter debiasing (prior correction, offsets + temperature)")
    d.add_argument("files", nargs="+", help="predictions.jsonl files (each analyzed on its own)")
    d.add_argument("--splits", type=int, default=20)
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(func=cmd_debias)
    u = sub.add_parser("summary", help="Every per-model number used in the report (accuracy, confidence, gap, ...)")
    u.add_argument("files", nargs="+", help="predictions.jsonl files")
    u.add_argument("--latex", action="store_true", help="also print LaTeX table rows")
    u.add_argument("--n-boot", type=int, default=1000)
    u.set_defaults(func=cmd_summary)
    g = sub.add_parser("gradients", help="Compare CE and Brier gradients on saved predictions")
    g.add_argument("files", nargs="+", help="predictions.jsonl files")
    g.set_defaults(func=cmd_gradients)
    h = sub.add_parser("posthoc", help="Compare post-hoc calibration methods")
    h.add_argument("files", nargs="*", help="validation predictions.jsonl files (repeated random halves)")
    h.add_argument("--fit", help="fit on all of this file (validation) ...")
    h.add_argument("--apply", nargs="*", help="... and report on these files of the same model (test/MedMCQA)")
    h.add_argument("--splits", type=int, default=20)
    h.add_argument("--seed", type=int, default=0)
    h.set_defaults(func=cmd_posthoc)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
