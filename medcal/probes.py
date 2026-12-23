"""Diagnostics for how MedGemma spreads next-token probability over the answer letters.

Exploratory only: the reported pipeline scores answers with runtime.prepare_label_batch /
forward_label_logits (first next token after the prompt, no prefill).
"""
from __future__ import annotations

import statistics
import time

import torch

from .data import DEFAULT_INSTRUCTION, LABELS
from .metrics import compute_metrics
from .runtime import format_prompt


def letter_forms(tokenizer):
    """Per letter, the token ids of "A" and " A" (both count as answering A)."""
    forms = []
    for letter in LABELS:
        ids = set()
        for text in (letter, " " + letter):
            tok_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            if len(tok_ids) != 1:
                raise RuntimeError(f"{text!r} is not a single token")
            ids.add(tok_ids[0])
        forms.append(sorted(ids))
    return forms


def _prompt_ids(processor, item, prefill="", instruction=DEFAULT_INSTRUCTION):
    text = format_prompt(processor, item, instruction) + prefill
    return processor.tokenizer(text, add_special_tokens=False)["input_ids"]


def next_token_dist(model, processor, item, prefill=""):
    """Softmax over the whole vocabulary for the token after prompt + prefill."""
    ids = _prompt_ids(processor, item, prefill)
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([ids], device=model.device), use_cache=False).logits[0, -1].float()
    return torch.softmax(logits, dim=-1)


def letter_probs(full, forms):
    """Probability of each letter (summing its token forms), unnormalized."""
    return torch.stack([full[f].sum() for f in forms])


def top_tokens(full, tokenizer, k=5):
    top = torch.topk(full, k)
    return [(tokenizer.decode([t]), round(p, 3)) for p, t in zip(top.values.tolist(), top.indices.tolist())]


def score_with_prefill(model, processor, examples, prefill=""):
    """Four-letter probabilities (renormalized) and raw letter mass per example."""
    forms = letter_forms(processor.tokenizer)
    probs, masses = [], []
    for item in examples:
        per_letter = letter_probs(next_token_dist(model, processor, item, prefill), forms)
        masses.append(per_letter.sum().item())
        probs.append((per_letter / per_letter.sum()).tolist())
    return probs, masses


def mass_summary(masses):
    return (f"median={statistics.median(masses):.3f}  min={min(masses):.3f}  "
            f">=0.9: {sum(m >= 0.9 for m in masses)}/{len(masses)}")


def generate_reply(model, processor, item, max_new_tokens=60, skip_special_tokens=True):
    """Greedy reply to the standard prompt. Returns (text, number of new tokens)."""
    tok = processor.tokenizer
    ids = torch.tensor([_prompt_ids(processor, item)], device=model.device)
    with torch.inference_mode():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                             max_new_tokens=max_new_tokens, do_sample=False)
    new = out[0, ids.shape[1]:]
    return tok.decode(new, skip_special_tokens=skip_special_tokens), len(new)


def generation_probe(model, processor, examples, instruction, max_new_tokens=200, verbose=True):
    """Let the model write freely under `instruction`; find the final answer letter and its probabilities.

    A reply only counts as answered if the model stopped on its own and its last
    non-punctuation token is a letter.
    """
    tok = processor.tokenizer
    forms = letter_forms(tok)
    letter_of = {i: L for L, f in zip(LABELS, forms) for i in f}
    stop_ids = {tok.convert_tokens_to_ids("<end_of_turn>"), tok.eos_token_id}
    model.eval()
    rows = []
    for i, ex in enumerate(examples):
        ids = torch.tensor([_prompt_ids(processor, ex, instruction=instruction)], device=model.device)
        t0 = time.time()
        with torch.inference_mode():
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                 do_sample=False, return_dict_in_generate=True, output_logits=True,
                                 eos_token_id=sorted(stop_ids))
        secs = time.time() - t0
        gen = out.sequences[0, ids.shape[1]:].tolist()
        # Cut at the first stop token, in case generation ran past the end of the model's turn
        stop_at = next((p for p, t in enumerate(gen) if t in stop_ids), None)
        finished = stop_at is not None
        if finished:
            gen = gen[:stop_at + 1]
        text = tok.decode(gen, skip_special_tokens=False)
        think_open, think_closed = "<unused94>" in text, "<unused95>" in text
        content = [t for t in gen if t not in stop_ids]
        strict = finished and bool(content) and content[-1] in letter_of
        # Final answer = the letter at the very end, allowing trailing ".", "**", ")" etc.
        j = len(content) - 1
        while j >= 0 and tok.decode([content[j]]).strip(" \n.*)]:") == "":
            j -= 1
        k = j if (finished and j >= 0 and content[j] in letter_of) else None

        row = {"i": i, "correct": LABELS[ex["label"]], "label": ex["label"], "n_tokens": len(content),
               "finished": finished, "strict": strict, "secs": secs,
               "think_open": think_open, "think_closed": think_closed, "text": text}
        if k is not None:
            # probabilities at the exact position where the answer letter was written
            per_letter = letter_probs(torch.softmax(out.logits[k][0].float(), dim=-1), forms)
            row.update(written=letter_of[gen[k]], reasoning_tokens=k, mass=per_letter.sum().item(),
                       probs=(per_letter / per_letter.sum()).tolist())
        rows.append(row)
        if verbose:
            print(f"--- Q{i}  correct={row['correct']}  wrote={row.get('written', '-')}  tokens={len(content)}  "
                  f"finished={finished}  ends-with-letter={strict}  thinking={think_open}/{think_closed}  "
                  f"mass={row.get('mass', float('nan')):.3f}  {secs:.1f}s")
            print(text, "\n", flush=True)
    return rows


def summarize_generation_probe(rows, max_new_tokens):
    n = len(rows)
    answered = [r for r in rows if "written" in r]
    print("=" * 60)
    print(f"Ends with a letter token (follows instruction): {sum(r['strict'] for r in rows)}/{n}")
    print(f"Gave a final answer (stopped on its own):      {len(answered)}/{n}")
    print(f"Started a thinking block / closed it:           {sum(r['think_open'] for r in rows)}/{n} / "
          f"{sum(r['think_closed'] for r in rows)}/{n}")
    print(f"Stopped on its own (not cut at {max_new_tokens}):          {sum(r['finished'] for r in rows)}/{n}")
    print(f"Tokens written: median {statistics.median(r['n_tokens'] for r in rows)}, "
          f"max {max(r['n_tokens'] for r in rows)}; <= 60 tokens: {sum(r['n_tokens'] <= 60 for r in rows)}/{n}")
    print(f"Seconds per question: median {statistics.median(r['secs'] for r in rows):.1f}")
    print(f"Accuracy (no answer counts as wrong):           "
          f"{sum(r.get('written') == r['correct'] for r in rows) / n:.3f}")
    if answered:
        print(f"Letter mass at answer position: median {statistics.median(r['mass'] for r in answered):.3f}, "
              f"min {min(r['mass'] for r in answered):.3f}")
        m = compute_metrics([r["probs"] for r in answered], [r["label"] for r in answered])
        print(f"On the {len(answered)} answered questions: acc={m['accuracy']:.3f}  "
              f"ECE={m['ece']:.3f}  Brier={m['brier']:.3f}")
