"""Compare evaluated runs: metric table, metric bars, reliability diagrams, high-confidence errors."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .metrics import compute_metrics

DEFAULT_COLORS = {"Pretrained": "#2a78d6", "CE": "#eb6834", "CE + Brier": "#1baf7a"}  # fixed per model
_FALLBACK_COLORS = ["#7a5cd6", "#d63a8c", "#8a6d1f", "#3a9bb0"]
INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    })
    return plt


def load_predictions(path):
    """Read a predictions.jsonl. Returns (ids, P [N,4], y [N])."""
    rows = [json.loads(line) for line in open(path)]
    # the original notebook baseline saved "correct"; medcal.evaluate saves "true_label"
    y = np.array(["ABCD".index(r.get("true_label", r.get("correct"))) for r in rows])
    P = np.array([r["probs_abcd"] for r in rows], dtype=float)
    return [r["id"] for r in rows], P, y


def load_runs(runs, n_bins=15):
    """runs: {name: predictions.jsonl path}. Skips missing files; checks all runs share questions."""
    data = {}
    for name, path in runs.items():
        if not Path(path).exists():
            print(f"Skipping {name}: {path} not found")
            continue
        ids, P, y = load_predictions(path)
        conf = P.max(1)
        data[name] = {"ids": ids, "P": P, "y": y, "conf": conf, "wrong": P.argmax(1) != y,
                      "m": compute_metrics(P, y, n_bins=n_bins)}
    if not data:
        raise FileNotFoundError("No prediction files found")
    names = list(data)
    ref = data[names[0]]
    for n in names[1:]:
        if data[n]["ids"] != ref["ids"] or not (data[n]["y"] == ref["y"]).all():
            raise ValueError(f"{n} was not evaluated on the same questions as {names[0]}")
    return data


def _colors(names):
    extra = iter(_FALLBACK_COLORS)
    return {n: DEFAULT_COLORS.get(n) or next(extra) for n in names}


def print_summary(data, high_conf=0.8):
    print(f"{'model':12s} {'n':>4s} {'accuracy':>9s} {'ECE':>7s} {'Brier':>7s} {'errors >= ' + str(high_conf):>14s}")
    for n, d in data.items():
        m = d["m"]
        print(f"{n:12s} {m['n']:4d} {m['accuracy']:9.3f} {m['ece']:7.3f} {m['brier']:7.3f} "
              f"{int((d['wrong'] & (d['conf'] >= high_conf)).sum()):14d}")


def plot_metric_bars(data):
    """One small panel per metric, each on its own scale."""
    plt = _style()
    names, colors = list(data), _colors(data)
    metrics = [("accuracy", "Top-1 accuracy", "higher is better"),
               ("ece", "ECE (15 bins)", "lower is better"),
               ("brier", "Multiclass Brier", "lower is better")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (key, title, note) in zip(axes, metrics):
        vals = [data[n]["m"][key] for n in names]
        bars = ax.bar(names, vals, color=[colors[n] for n in names], width=0.6, edgecolor=BG, linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_title(title); ax.set_xlabel(note, color=INK2, fontsize=9)
        ax.set_ylim(0, max(vals) * 1.18); ax.grid(axis="x", visible=False)
    n_q = next(iter(data.values()))["m"]["n"]
    fig.suptitle(f"MedQA validation, first {n_q} questions", color=INK2, fontsize=10)
    fig.tight_layout()
    return fig


def plot_reliability(data, n_bins=15):
    """One reliability diagram per model, with a count histogram underneath."""
    plt = _style()
    names, colors = list(data), _colors(data)
    edges = np.linspace(0, 1, n_bins + 1); width = edges[1] - edges[0]
    fig, axes = plt.subplots(2, len(names), figsize=(4 * len(names), 5.2), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]}, squeeze=False)
    for j, n in enumerate(names):
        d = data[n]; top, bot = axes[0, j], axes[1, j]
        top.plot([0, 1], [0, 1], ls="--", lw=1.2, color=INK2, label="Perfect calibration")
        for b in d["m"]["bins"]:
            left = edges[b["bin"]]
            top.bar(left, b["accuracy"], width=width, align="edge", color=colors[n], edgecolor=BG, linewidth=2)
            top.plot(b["confidence"], b["accuracy"], "o", ms=4, color=INK, zorder=3)  # bin's mean confidence
            bot.bar(left, b["count"], width=width, align="edge", color=colors[n], edgecolor=BG, linewidth=2)
        top.set_xlim(0, 1); top.set_ylim(0, 1)
        top.set_title(f"{n}   ECE = {d['m']['ece']:.3f}")
        if j == 0:
            top.set_ylabel("Accuracy in bin"); bot.set_ylabel("Questions")
            top.legend(loc="upper left", frameon=False, fontsize=9)
        bot.set_xlabel("Confidence (max option probability)")
        bot.grid(axis="x", visible=False)
    fig.text(0.5, 0.005, "Bars below the dashed line = overconfident; dots mark each bin's mean confidence. "
             "Only non-empty bins are drawn.", ha="center", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def plot_high_conf_errors(data, high_conf=0.8, seed=0):
    """Confidence of every wrong answer, per model."""
    plt = _style()
    names, colors = list(data), _colors(data)
    fig, ax = plt.subplots(figsize=(8, 0.9 + 0.8 * len(names)))
    rng = np.random.default_rng(seed)
    for i, n in enumerate(names):
        c = data[n]["conf"][data[n]["wrong"]]
        ax.scatter(c, i + rng.uniform(-0.18, 0.18, len(c)), s=36, color=colors[n],
                   edgecolor=BG, linewidth=1.5, zorder=3)
        k = int((c >= high_conf).sum())
        ax.text(1.02, i, f"{k} of {len(c)} errors\nat conf >= {high_conf}", va="center", fontsize=9, color=INK2,
                transform=ax.get_yaxis_transform())
    ax.axvline(high_conf, ls="--", lw=1.2, color=INK2)
    ax.set_yticks(range(len(names)), names); ax.set_ylim(-0.6, len(names) - 0.4); ax.invert_yaxis()
    ax.set_xlim(0.2, 1.0); ax.set_xlabel("Confidence of the wrong answer"); ax.grid(axis="y", visible=False)
    ax.set_title("Wrong answers by confidence (right of the dashed line = high-confidence errors)")
    fig.tight_layout()
    return fig


def print_most_confident_errors(data, k=5):
    for n, d in data.items():
        idx = np.where(d["wrong"])[0]
        idx = idx[np.argsort(-d["conf"][idx])][:k]
        print(f"\n{n}: {k} most confident errors")
        for q in idx:
            print(f"  id={d['ids'][q]:>4s}  true={'ABCD'[d['y'][q]]}  predicted={'ABCD'[d['P'][q].argmax()]}  "
                  f"conf={d['conf'][q]:.3f}  probs={np.round(d['P'][q], 3).tolist()}")


def compare_runs(runs, out_dir="outputs/figures", n_bins=15, high_conf=0.8, show=True):
    """Everything the notebook's comparison cell did: table, three figures (saved as PNG), worst errors."""
    plt = _style()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    data = load_runs(runs, n_bins=n_bins)
    print_summary(data, high_conf)
    figures = [(lambda: plot_metric_bars(data), "metrics.png", {}),
               (lambda: plot_reliability(data, n_bins), "reliability.png", {}),
               (lambda: plot_high_conf_errors(data, high_conf), "high_conf_errors.png", {"bbox_inches": "tight"})]
    for make, fname, extra in figures:  # build one at a time so each shows before the next
        fig = make()
        fig.savefig(out / fname, dpi=200, **extra)
        if show:
            plt.show()
        else:
            plt.close(fig)
    print_most_confident_errors(data)
    print("\nSaved figures to", out)
    return data


def plot_training_curves(run_dirs, smooth=25):
    """Training loss (moving average) and validation-subset CE/ECE vs epoch, one line per run.

    run_dirs: {name: out_dir}; reads train_log.json and val_log.json (written at every checkpoint,
    so this works while a run is still going).
    """
    plt = _style()
    colors = _colors(run_dirs)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for name, d in run_dirs.items():
        d = Path(d)
        if not (d / "train_log.json").exists():
            print(f"Skipping {name}: no train_log.json in {d}")
            continue
        tr = json.loads((d / "train_log.json").read_text())
        va = json.loads((d / "val_log.json").read_text()) if (d / "val_log.json").exists() else []
        ep = np.array([r["epoch"] for r in tr]); loss = np.array([r["ce"] for r in tr])
        k = max(1, min(smooth, len(loss)))
        axes[0].plot(ep[k - 1:], np.convolve(loss, np.ones(k) / k, mode="valid"), color=colors[name], label=name)
        if va:
            vep = [v["epoch"] for v in va]
            axes[1].plot(vep, [v["val_ce"] for v in va], "o-", ms=3, color=colors[name], label=name)
            axes[2].plot(vep, [v["val_ece"] for v in va], "o-", ms=3, color=colors[name], label=name)
    for ax, title in zip(axes, [f"Training CE (moving avg, {smooth} steps)", "Validation-subset CE",
                                "Validation-subset ECE"]):
        ax.set_title(title); ax.set_xlabel("Epoch")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def confidence_gap(path, n_boot=1000, seed=0):
    """Signed miscalibration of one predictions.jsonl: mean confidence - accuracy (> 0 overconfident),
    with a 95% bootstrap interval over questions."""
    _, P, y = load_predictions(path)
    gap = P.max(1) - (P.argmax(1) == y)
    rng = np.random.default_rng(seed)
    boots = [gap[rng.integers(0, len(gap), len(gap))].mean() for _ in range(n_boot)]
    return float(gap.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def plot_confidence_gap(panels, colors=None):
    """Mean confidence - accuracy vs training epochs, one panel per training regime.

    panels: {panel title: {series name: [(epoch, predictions.jsonl path), ...]}}. Missing files are
    skipped (so the figure can be drawn before every evaluation exists). Epoch 0 = frozen model.
    """
    plt = _style()
    names = list(dict.fromkeys(n for series in panels.values() for n in series))
    colors = colors or _colors(names)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.8), sharey=True, squeeze=False)
    lims = [-0.1, 0.1]
    for ax, (title, series) in zip(axes[0], panels.items()):
        ax.axhline(0, color=INK2, lw=1, ls="--")
        for name, points in series.items():
            pts = sorted((ep, *confidence_gap(p)) for ep, p in points if Path(p).exists())
            if not pts:
                continue
            ep, g, lo, hi = map(np.array, zip(*pts))
            ax.fill_between(ep, lo, hi, color=colors[name], alpha=0.15, lw=0)
            ax.plot(ep, g, "o-", ms=4, color=colors[name], label=name)
            lims = [min(lims[0], lo.min() - 0.03), max(lims[1], hi.max() + 0.05)]
        ax.set_title(title)
        ax.set_xlabel("Epochs over the training set")
        ax.text(0.98, 0.97, "overconfident", transform=ax.transAxes, ha="right", va="top", color=INK2, fontsize=9)
        ax.text(0.98, 0.03, "underconfident", transform=ax.transAxes, ha="right", va="bottom", color=INK2, fontsize=9)
    for ax in axes[0]:
        ax.set_ylim(*lims)
        ax.axhspan(0, lims[1], color="#eb6834", alpha=0.05, lw=0)
        ax.axhspan(lims[0], 0, color="#2a78d6", alpha=0.05, lw=0)
    axes[0][0].set_ylabel("Mean confidence − accuracy")
    axes[0][0].legend(frameon=False, fontsize=9, loc="upper center")
    fig.tight_layout()
    return fig


def accuracy_and_confidence(path):
    """Accuracy and mean confidence (probability of the predicted answer) of one predictions.jsonl."""
    _, P, y = load_predictions(path)
    return float((P.argmax(1) == y).mean()), float(P.max(1).mean())


def plot_accuracy_confidence(panels, colors=None):
    """Accuracy (solid) and mean confidence (dashed) vs training epochs; same `panels` as plot_confidence_gap.
    The vertical distance between a series' two lines is the gap plot_confidence_gap shows."""
    plt = _style()
    from matplotlib.lines import Line2D
    names = list(dict.fromkeys(n for series in panels.values() for n in series))
    colors = colors or _colors(names)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.8), sharey=True, squeeze=False)
    for ax, (title, series) in zip(axes[0], panels.items()):
        for name, points in series.items():
            pts = sorted((ep, *accuracy_and_confidence(p)) for ep, p in points if Path(p).exists())
            if not pts:
                continue
            ep, acc, conf = map(np.array, zip(*pts))
            ax.plot(ep, acc, "o-", ms=4, color=colors[name])
            ax.plot(ep, conf, "s--", ms=4, color=colors[name])
        ax.set_title(title)
        ax.set_xlabel("Epochs over the training set")
    axes[0][0].set_ylabel("Accuracy / mean confidence")
    handles = [Line2D([], [], color=colors[n], lw=2, label=n) for n in names]
    handles += [Line2D([], [], color=INK2, ls="-", marker="o", ms=4, label="Accuracy"),
                Line2D([], [], color=INK2, ls="--", marker="s", ms=4, label="Mean confidence")]
    axes[0][0].legend(handles=handles, frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    return fig
