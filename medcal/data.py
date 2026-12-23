"""Normalize multiple-choice benchmarks to {id,question,choices,label}."""
from __future__ import annotations

import re
import unicodedata

LABELS = "ABCD"


def _clean(s):
    return unicodedata.normalize("NFKC", str(s)).strip()


def _strip_choice_prefix(s):
    return re.sub(r"^\s*\(?[A-Da-d]\)?\s*[.:)\-]\s*", "", _clean(s))


def _key(s):
    return re.sub(r"\s+", " ", _strip_choice_prefix(s)).strip().casefold()


def normalize_medqa(row):
    raw_choices = row["choices"]
    if isinstance(raw_choices, dict):
        # Alternative representations (fail if not exactly four choices).
        raw_choices = [raw_choices.get(c) for c in LABELS]
    if not isinstance(raw_choices, (list, tuple)) or len(raw_choices) != 4:
        raise ValueError(f"Expected four MedQA choices; got {raw_choices!r}")
    choices = [_strip_choice_prefix(x) for x in raw_choices]
    answers = row.get("answer")
    if isinstance(answers, (list, tuple)):
        if len(answers) != 1:
            raise ValueError(f"Expected one correct answer, got {answers!r}")
        answer = _clean(answers[0])
    else:
        answer = _clean(answers)
    if not answer:
        raise ValueError("Empty MedQA answer")
    # Prefer exact answer-text matching, preventing false A/B/C/D label matches.
    matches = [i for i, choice in enumerate(choices) if _key(choice) == _key(answer)]
    if len(matches) == 1:
        label = matches[0]
    elif answer.upper() in LABELS and len(answer) == 1:
        label = LABELS.index(answer.upper())
    else:
        raise ValueError(f"Cannot align answer {answer!r} with choices {choices!r}")
    return {
        "id": str(row.get("id", row.get("question_id", ""))),
        "question": _clean(row["question"]),
        "choices": choices,
        "label": label,
    }


def normalize_medmcqa(row):
    label = row["cop"]
    if isinstance(label, str):
        label = LABELS.index(label.strip().upper()) if label.strip().upper() in LABELS else int(label)
    label = int(label)
    if label not in range(4):
        raise ValueError(f"Unexpected MedMCQA correct-option index: {label}")
    return {
        "id": str(row.get("id", "")),
        "question": _clean(row["question"]),
        "choices": [_clean(row[k]) for k in ("opa", "opb", "opc", "opd")],
        "label": label,
    }


def load_examples(dataset: str = "medqa", split: str = "validation", limit: int | None = None,
                  skip_invalid: bool = False):
    """Always preserve source order. Fixed first-N selection for simple pilots.

    Records whose answer can't be aligned to exactly one choice raise an error, unless
    skip_invalid=True (used for training), in which case they are dropped and reported.
    Known cases: MedQA train #1318 (two identical choices) and #3272 (empty choices);
    MedQA validation/test and MedMCQA validation have none.
    """
    from datasets import load_dataset
    if dataset == "medqa":
        raw = load_dataset("bigbio/med_qa", "med_qa_en_4options_bigbio_qa", split=split)
        f = normalize_medqa
    elif dataset == "medmcqa":
        raw = load_dataset("openlifescienceai/medmcqa", split=split)
        f = normalize_medmcqa
    else:
        raise ValueError("Dataset must be medqa or medmcqa")
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        raw = raw.select(range(min(limit, len(raw))))
    results, skipped = [], []
    for i, row in enumerate(raw):
        try:
            item = f(row)
        except Exception as exc:
            if skip_invalid:
                skipped.append(i)
                print(f"Skipping {dataset}/{split} record #{i}: {exc}", flush=True)
                continue
            raise ValueError(f"Failed to normalize {dataset}/{split} record #{i}: {exc}") from exc
        if not item["id"]:
            item["id"] = str(i)
        results.append(item)
    if skipped:
        print(f"Skipped {len(skipped)} invalid {dataset}/{split} records; kept {len(results)}", flush=True)
    return results


DEFAULT_INSTRUCTION = (
    "Answer the following multiple-choice question. Reply with exactly one letter: A, B, C, or D."
)


def make_user_question(example, instruction=DEFAULT_INSTRUCTION):
    lines = [
        instruction,
        "",
        "Question: " + example["question"],
    ]
    lines.extend(f"{letter}. {choice}" for letter, choice in zip(LABELS, example["choices"]))
    lines.append("Answer:")
    return "\n".join(lines)
