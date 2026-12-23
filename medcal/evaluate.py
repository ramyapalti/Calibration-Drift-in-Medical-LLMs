"""Compute real model predictions and save raw probability vectors + metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from .data import load_examples
from .metrics import compute_metrics
from .runtime import MODEL_ID, dtype_name, load_model, resolve_dtype, prepare_label_batch, forward_label_logits


def predict(model, processor, examples, progress_every=10):
    """Four-option probabilities for each example with an already-loaded model.

    Returns (probs, labels, rows); rows are the predictions.jsonl records. Each row also records,
    for diagnostics only, `letter_mass` (whole-vocabulary probability that the next token is one of
    the four label tokens) and `top_tokens` (the five most likely next tokens). The scoring itself
    (`probs_abcd`, the softmax over the four label logits) does not depend on them.
    """
    probs, labels, rows = [], [], []
    for idx, item in enumerate(examples):
        prepared = prepare_label_batch(processor, [item], model.device)
        with torch.inference_mode():
            logits, target, full = forward_label_logits(model, prepared, return_full=True)
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"Non-finite logits at example #{idx} (id={item['id']}); check the model dtype")
        probability = torch.softmax(logits, dim=-1)[0].cpu().tolist()
        vocab = torch.softmax(full[0], dim=-1)
        top = torch.topk(vocab, 5)
        probs.append(probability)
        labels.append(target)
        rows.append({"id": item["id"], "true_label": "ABCD"[target],
                     "predicted_label": "ABCD"[int(max(range(4), key=lambda j: probability[j]))],
                     "probs_abcd": probability,
                     "letter_mass": round(float(vocab[prepared[1]].sum()), 6),
                     "top_tokens": [[processor.tokenizer.decode([t]), round(float(q), 4)]
                                    for q, t in zip(top.values.tolist(), top.indices.tolist())]})
        if progress_every and (idx + 1) % progress_every == 0:
            print(f"Evaluated {idx+1}/{len(examples)}", flush=True)
    return probs, labels, rows


def save_results(output_dir, stats, rows):
    """Write metrics.json and predictions.jsonl into output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    with (out / "predictions.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["medqa", "medmcqa"], default="medqa")
    p.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    p.add_argument("--limit", type=int, default=25, help="Max examples; omit or set 0 for full split")
    p.add_argument("--adapter", default=None, help="Local directory containing fine-tuned LoRA weights")
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--dtype", choices=["auto", "fp32", "bf16"], default="auto",
                   help="Compute dtype; auto = bf16 on L4/A100-class GPUs, fp32 on T4")
    p.add_argument("--output-dir", default="outputs/baseline_medqa_val")
    p.add_argument("--allow-final-eval", action="store_true", help="Required for test/external datasets")
    p.add_argument("--allow-train-split", action="store_true",
                   help="Diagnostic only: score the training split (e.g. train-set calibration). "
                        "Not a held-out evaluation; drops the records training also drops")
    args = p.parse_args()
    if (args.dataset != "medqa" or args.split == "test") and not args.allow_final_eval:
        p.error("External datasets / test splits are reserved until model selection is frozen; pass --allow-final-eval deliberately")
    if args.split == "train" and not args.allow_train_split:
        p.error("Use held-out validation/test data for reported evaluations (or pass --allow-train-split for a training-set diagnostic)")
    examples = load_examples(args.dataset, args.split, limit=(args.limit or None),
                             skip_invalid=(args.split == "train"))
    dtype = resolve_dtype(args.dtype)
    processor, model = load_model(args.model_id, adapter_path=args.adapter, dtype=dtype)
    t0 = time.time()
    probs, labels, rows = predict(model, processor, examples)
    stats = compute_metrics(probs, labels)
    masses = sorted(r["letter_mass"] for r in rows)
    stats["letter_mass"] = {"mean": sum(masses) / len(masses), "median": masses[len(masses) // 2],
                            "share_below_0.5": sum(m < 0.5 for m in masses) / len(masses)}
    stats.update({"dataset": args.dataset, "split": args.split,
                  "model_id": args.model_id, "adapter": args.adapter, "compute_dtype": dtype_name(dtype),
                  "wall_seconds": round(time.time()-t0, 2),
                  "subset": "first N examples; not a random sample" if args.limit else "all"})
    out = save_results(args.output_dir, stats, rows)
    print(json.dumps({k: stats[k] for k in ("n", "accuracy", "ece", "brier", "letter_mass", "wall_seconds")}, indent=2))
    print("Results saved in:", out)


if __name__ == "__main__":
    main()
