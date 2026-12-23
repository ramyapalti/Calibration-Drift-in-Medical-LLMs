"""4-bit LoRA training on MedQA using four-way label classification (CE or CE + Brier).

Crash-safe: with --save-every N, the adapter, optimizer state and logs are checkpointed to
<out-dir>/checkpoint every N optimizer steps. Re-running the same command with --resume
continues from the last checkpoint (and starts fresh if there is none), so on Colab put
--out-dir on Google Drive and just re-run the cell after a disconnect.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch

from .data import load_examples
from .metrics import compute_metrics
from .runtime import MODEL_ID, dtype_name, load_model, resolve_dtype, prepare_label_batch, forward_label_logits, calc_loss

# Settings that must match when resuming, or the continued run would be a different experiment.
# Run length (--epochs / --max-steps) may change: the learning rate is constant and the data order
# per epoch is deterministic, so extending a finished 1-epoch run to 2 epochs gives exactly the
# same result as training 2 epochs from the start. (Revisit this if an LR schedule is added.)
_RESUME_KEYS = ("mode", "model_id", "dtype", "max_examples", "grad_accum", "lr",
                "lora_r", "lora_alpha", "lambda_brier", "seed", "eval_examples")


def epoch_order(n, seed, epoch):
    """Shuffled example order for one epoch; deterministic, so a resumed run sees the same order.
    Epoch 0 matches the original pilot's single shuffle (random.seed(seed); random.shuffle)."""
    order = list(range(n))
    random.Random(seed if epoch == 0 else seed + 1_000_003 * epoch).shuffle(order)
    return order


def validate(model, processor, examples):
    """Metrics plus mean cross-entropy on a fixed validation subset (dropout off, no gradients)."""
    from .evaluate import predict
    was_training = model.training
    model.eval()
    probs, labels, _ = predict(model, processor, examples, progress_every=0)
    if was_training:
        model.train()
    m = compute_metrics(probs, labels)
    p_true = np.array([p[y] for p, y in zip(probs, labels)])
    return {"val_ce": float(-np.log(np.clip(p_true, 1e-12, None)).mean()),
            "val_accuracy": m["accuracy"], "val_ece": m["ece"], "val_brier": m["brier"]}


def _write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def save_checkpoint(out_dir, model, optimizer, step, train_log, val_log, run_args, keep_snapshot,
                    snapshot_info=None):
    """Write to checkpoint.tmp, then swap in, so a crash mid-save never leaves a broken checkpoint."""
    tmp, final, old = out_dir / "checkpoint.tmp", out_dir / "checkpoint", out_dir / "checkpoint.old"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    model.save_pretrained(tmp / "adapter")
    torch.save({"step": step, "optimizer": optimizer.state_dict(), "args": run_args,
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()},
               tmp / "state.pt")
    _write_json(tmp / "train_log.json", train_log)
    _write_json(tmp / "val_log.json", val_log)
    shutil.rmtree(old, ignore_errors=True)
    if final.exists():
        final.rename(old)
    tmp.rename(final)
    shutil.rmtree(old, ignore_errors=True)
    # Logs next to the checkpoint are always current, for plotting while training runs.
    _write_json(out_dir / "train_log.json", train_log)
    _write_json(out_dir / "val_log.json", val_log)
    if keep_snapshot:  # small LoRA-only copy per checkpoint, to evaluate/compare steps later
        snap = out_dir / "snapshots" / f"step_{step:06d}"
        model.save_pretrained(snap)
        _write_json(snap / "snapshot_info.json", snapshot_info or {"step": step})


def load_checkpoint(ckpt, model, optimizer, run_args):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    state = torch.load(ckpt / "state.pt", map_location="cpu", weights_only=False)
    mismatched = {k: (state["args"].get(k), run_args.get(k)) for k in _RESUME_KEYS
                  if state["args"].get(k) != run_args.get(k)}
    if mismatched:
        raise SystemExit(f"Cannot resume: settings differ from the checkpoint (saved, now): {mismatched}. "
                         "Use the original command, or a new --out-dir for a new run.")
    set_peft_model_state_dict(model, load_file(str(ckpt / "adapter" / "adapter_model.safetensors")))
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    return (state["step"], json.loads((ckpt / "train_log.json").read_text()),
            json.loads((ckpt / "val_log.json").read_text()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ce", "ce_brier"], required=True)
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--dtype", choices=["auto", "fp32", "bf16"], default="auto",
                    help="Compute dtype; auto = bf16 on L4/A100-class GPUs, fp32 on T4")
    ap.add_argument("--max-examples", type=int, default=128, help="First N training questions; 0 = all 10,178")
    ap.add_argument("--max-steps", type=int, default=20, help="Optimizer steps (ignored if --epochs is given)")
    ap.add_argument("--epochs", type=float, default=None, help="Train for this many passes over the examples")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lambda-brier", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="outputs/pilot")
    ap.add_argument("--save-every", type=int, default=0, help="Checkpoint every N optimizer steps (0 = only at end)")
    ap.add_argument("--keep-snapshots", action="store_true", help="Also keep a permanent copy of the adapter at each checkpoint "
                         "(snapshots/step_XXXXXX; always includes the end of every epoch)")
    ap.add_argument("--resume", action="store_true", help="Continue from <out-dir>/checkpoint if it exists")
    ap.add_argument("--eval-every", type=int, default=0, help="Validation-subset check every N steps (0 = never)")
    ap.add_argument("--eval-examples", type=int, default=200, help="Size of the fixed validation subset")
    args = ap.parse_args()
    if args.max_steps < 1 or args.grad_accum < 1 or args.max_examples < 0:
        ap.error("max-steps and grad-accum must be positive; max-examples must be >= 0")
    if args.epochs is not None and args.epochs <= 0:
        ap.error("epochs must be positive")
    if args.mode == "ce" and args.lambda_brier != 0.1:
        print("--lambda-brier ignored in CE mode")
    lam = 0.0 if args.mode == "ce" else args.lambda_brier
    if lam < 0:
        ap.error("lambda-brier must be nonnegative")
    run_args = vars(args).copy()

    out_dir = Path(args.out_dir)
    ckpt = out_dir / "checkpoint"
    if not ckpt.exists() and (out_dir / "checkpoint.old").exists():
        ckpt = out_dir / "checkpoint.old"  # interrupted between the two renames in save_checkpoint
    if ckpt.exists() and not args.resume:
        ap.error(f"{ckpt} already exists. Pass --resume to continue it, or choose a new --out-dir.")
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    examples = load_examples("medqa", "train", limit=(args.max_examples or None), skip_invalid=True)
    n = len(examples)
    total_steps = math.ceil(args.epochs * n / args.grad_accum) if args.epochs else args.max_steps
    print(f"{n} training questions, {total_steps} optimizer steps x {args.grad_accum} = "
          f"{total_steps * args.grad_accum / n:.2f} epochs", flush=True)
    val_examples = load_examples("medqa", "validation", limit=args.eval_examples) if args.eval_every else []

    dtype = resolve_dtype(args.dtype)
    processor, model = load_model(args.model_id, training=True, dtype=dtype)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    # Text-only QA: only adapt the language backbone, not the multimodal vision encoder.
    target_suffixes = ("q_proj", "k_proj", "v_proj", "o_proj")
    targets = sorted(name for name, _ in model.named_modules()
                     if "language_model" in name and name.endswith(target_suffixes))
    if not targets:
        raise RuntimeError("No language-model attention modules found for LoRA; inspect the MedGemma module tree")
    print(f"Attaching LoRA to {len(targets)} language attention projections")
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                      target_modules=targets, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.train()
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)

    start_step, train_log, val_log = 0, [], []
    if args.resume and ckpt.exists():
        start_step, train_log, val_log = load_checkpoint(ckpt, model, optimizer, run_args)
        print(f"Resumed from {ckpt} at step {start_step}/{total_steps}", flush=True)
    if start_step > total_steps:
        raise SystemExit(f"Checkpoint is at step {start_step}, past the requested {total_steps} steps; "
                         "a run can be extended on resume but not shortened. Evaluate a snapshot instead.")
    if start_step == total_steps:
        print("Checkpoint already reached the final step; writing final outputs only.")

    optimizer.zero_grad(set_to_none=True)
    start = time.time()
    orders = {}
    for step in range(start_step, total_steps):
        total, ce_total, brier_total = 0.0, 0.0, 0.0
        for k in range(args.grad_accum):
            m = step * args.grad_accum + k  # global example counter
            epoch, pos = divmod(m, n)
            if epoch not in orders:
                orders = {epoch: epoch_order(n, args.seed, epoch)}
            item = examples[orders[epoch][pos]]
            prepared = prepare_label_batch(processor, [item], model.device)
            logits, target = forward_label_logits(model, prepared)
            loss, ce, brier = calc_loss(logits, target, lam)
            (loss / args.grad_accum).backward()
            total += float(loss.detach()) / args.grad_accum
            ce_total += float(ce.detach()) / args.grad_accum
            brier_total += float(brier.detach()) / args.grad_accum
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        done = step + 1
        record = {"step": done, "epoch": round(done * args.grad_accum / n, 4),
                  "loss": total, "ce": ce_total, "brier": brier_total}
        train_log.append(record)
        if done % 5 == 0 or step == start_step:
            rate = (time.time() - start) / (done - start_step)
            print(record | {"sec_per_step": round(rate, 2),
                            "eta_min": round(rate * (total_steps - done) / 60, 1)}, flush=True)
        if args.eval_every and (done % args.eval_every == 0 or done == total_steps):
            v = {"step": done, "epoch": record["epoch"]} | validate(model, processor, val_examples)
            val_log.append(v)
            print("validation:", v, flush=True)
        epoch_end = (done * args.grad_accum) // n > ((done - 1) * args.grad_accum) // n  # an epoch finished this step
        if args.save_every and (done % args.save_every == 0 or done == total_steps or epoch_end):
            info = {"step": done, "epoch": done * args.grad_accum / n,
                    "end_of_epoch": (done * args.grad_accum) // n if epoch_end else None}
            save_checkpoint(out_dir, model, optimizer, done, train_log, val_log, run_args, args.keep_snapshots, info)
            print(f"Checkpoint saved at step {done}" + (f" (end of epoch {(done * args.grad_accum) // n})"
                                                        if epoch_end else ""), flush=True)

    model.save_pretrained(out_dir / "adapter")
    processor.save_pretrained(out_dir / "processor")
    run_info = run_args | {"actual_lambda": lam, "compute_dtype": dtype_name(dtype), "n_train": n,
                           "total_steps": total_steps, "resumed_from_step": start_step,
                           "runtime_seconds_this_session": round(time.time() - start, 2)}
    _write_json(out_dir / "run_info.json", run_info)
    _write_json(out_dir / "train_log.json", train_log)
    _write_json(out_dir / "val_log.json", val_log)
    print("Adapter and logs saved to", out_dir)


if __name__ == "__main__":
    main()
