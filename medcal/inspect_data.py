"""Inspect dataset schema and a normalized example without loading the model."""
import argparse
from .data import load_examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["medqa", "medmcqa"], default="medqa")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--limit", type=int, default=3)
    args = ap.parse_args()
    examples = load_examples(args.dataset, args.split, args.limit)
    print(f"Loaded and normalized {len(examples)} {args.dataset}/{args.split} examples")
    for row in examples:
        print("ID:", row["id"], "\nQ:", row["question"][:200])
        print("Choices:", row["choices"], "\nCorrect:", "ABCD"[row["label"]], "\n")


if __name__ == "__main__":
    main()
