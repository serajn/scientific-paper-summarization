#!/usr/bin/env python3
"""
Experiment 1: Direct (single-pass) summarization with LED.

For every paper in the manifest this script:
  1. Loads the preprocessed paper body (abstract and references already removed).
  2. Tokenizes it with the LED tokenizer and records the full token count.
  3. Assigns the paper to Group A (fits in 16,384 tokens) or Group B (truncated).
  4. Runs ONE LED inference on the (possibly truncated) input.
  5. Saves the summary plus timing / length stats for the shared evaluation.

The reference abstracts are never read here (data leakage prevention).

Install:
    pip install torch transformers sentencepiece accelerate

Example (test on 2 papers first):
    python scripts/run_direct_summarization.py --limit 2

Full run:
    python scripts/run_direct_summarization.py
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import LEDForConditionalGeneration, LEDTokenizer

MODEL_NAME = "allenai/led-large-16384-arxiv"
MAX_INPUT_TOKENS = 16384

# Decoding settings. Keep these IDENTICAL in Experiment 2 (hierarchical)
# so the comparison only measures the summarization strategy.
GENERATION_CONFIG = {
    "num_beams": 4,
    # max_new_tokens (not max_length): in the first run, summaries were cut
    # off at about 256 tokens even with max_length=512.
    "max_new_tokens": 512,
    "min_new_tokens": 100,
    "length_penalty": 2.0,
    "no_repeat_ngram_size": 3,
    # early_stopping=False: with True, beam search accepted hypotheses where the
    # model emitted EOS mid-sentence at ~256 tokens (a quirk of this checkpoint).
    "early_stopping": False,
}


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def summarize(
    text: str,
    tokenizer: LEDTokenizer,
    model: LEDForConditionalGeneration,
    device: torch.device,
) -> dict:
    # Full token count (no truncation) decides Group A vs Group B.
    full_ids = tokenizer(text, truncation=False)["input_ids"]
    full_tokens = len(full_ids)

    enc = tokenizer(
        text,
        max_length=MAX_INPUT_TOKENS,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    # LED convention for summarization: global attention on the first token.
    global_attention_mask = torch.zeros_like(input_ids)
    global_attention_mask[:, 0] = 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            attention_mask=attention_mask,
            global_attention_mask=global_attention_mask,
            **GENERATION_CONFIG,
        )

    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    # Count the tokens the model actually generated, so a hit length cap is visible.
    summary_tokens = int(output_ids.shape[1])
    hit_cap = summary_tokens >= GENERATION_CONFIG["max_new_tokens"]

    return {
        "summary": summary,
        "full_input_tokens": full_tokens,
        "used_input_tokens": int(input_ids.shape[1]),
        "truncated": full_tokens > MAX_INPUT_TOKENS,
        "summary_tokens": summary_tokens,
        "hit_length_cap": hit_cap,
        "seconds": seconds,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Experiment 1: direct LED summarization.")
    parser.add_argument("--manifest", type=Path, default=Path("dataset/dataset_manifest.csv"))
    parser.add_argument("--input-dir", type=Path, default=Path("dataset/preprocessed"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/experiment1_direct"))
    parser.add_argument("--device", default="auto", help="auto, cuda, mps, or cpu")
    parser.add_argument("--limit", type=int, default=0, help="Only run the first N papers (0 = all)")
    parser.add_argument("--overwrite", action="store_true", help="Re-run papers that already have a summary")
    args = parser.parse_args()

    if not args.manifest.is_file():
        parser.error(f"Manifest not found: {args.manifest}")
    if not args.input_dir.is_dir():
        parser.error(f"Preprocessed text folder not found: {args.input_dir}")

    summary_dir = args.output_dir / "summaries"
    summary_dir.mkdir(parents=True, exist_ok=True)

    rows = load_manifest(args.manifest)
    if args.limit:
        rows = rows[: args.limit]

    device = pick_device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"Device: {device} ({dtype})")
    print(f"Loading {MODEL_NAME} ...")

    tokenizer = LEDTokenizer.from_pretrained(MODEL_NAME)
    model = LEDForConditionalGeneration.from_pretrained(MODEL_NAME, torch_dtype=dtype)
    model.to(device).eval()

    # Reproducibility record (project section 12).
    run_info = {
        "experiment": "1_direct",
        "model": MODEL_NAME,
        "max_input_tokens": MAX_INPUT_TOKENS,
        "generation_config": GENERATION_CONFIG,
        "device": str(device),
        "dtype": str(dtype),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "python_version": platform.python_version(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "paper_ids": [r["arxiv_id"] for r in rows],
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    results_path = args.output_dir / "results.csv"
    fieldnames = [
        "arxiv_id", "selected_category", "group", "full_input_tokens", "used_input_tokens",
        "truncated", "summary_tokens", "hit_length_cap", "summary_words", "compression_ratio",
        "seconds", "summary_path", "error",
    ]

    existing: dict[str, dict] = {}
    if results_path.exists() and not args.overwrite:
        with results_path.open("r", newline="", encoding="utf-8") as f:
            existing = {r["arxiv_id"]: r for r in csv.DictReader(f) if not r["error"]}

    results: list[dict] = []
    for i, row in enumerate(rows, start=1):
        paper_id = row["arxiv_id"].strip()
        # Build the path from the ID so Windows-style paths in the manifest don't matter.
        input_path = args.input_dir / f"{paper_id}.md"
        out_path = summary_dir / f"{paper_id}.txt"
        print(f"[{i}/{len(rows)}] {paper_id}")

        if paper_id in existing and out_path.exists():
            print("  already done, skipping")
            results.append(existing[paper_id])
            continue

        record = {k: "" for k in fieldnames}
        record["arxiv_id"] = paper_id
        record["selected_category"] = row.get("selected_category", "")

        try:
            text = input_path.read_text(encoding="utf-8").strip()
            if not text:
                raise ValueError("empty input file")

            r = summarize(text, tokenizer, model, device)
            out_path.write_text(r["summary"] + "\n", encoding="utf-8")

            record.update({
                "group": "B" if r["truncated"] else "A",
                "full_input_tokens": r["full_input_tokens"],
                "used_input_tokens": r["used_input_tokens"],
                "truncated": r["truncated"],
                "summary_tokens": r["summary_tokens"],
                "hit_length_cap": r["hit_length_cap"],
                "summary_words": len(r["summary"].split()),
                # Compression ratio = original document tokens / summary tokens.
                "compression_ratio": round(r["full_input_tokens"] / max(r["summary_tokens"], 1), 2),
                "seconds": round(r["seconds"], 2),
                "summary_path": str(out_path),
            })
            print(
                f"  group {record['group']}, {r['full_input_tokens']:,} tokens, "
                f"{r['seconds']:.1f}s, {record['summary_words']} words, "
                f"{r['summary_tokens']} summary tokens"
                + ("  [HIT LENGTH CAP]" if r["hit_length_cap"] else "")
            )
        except Exception as exc:  # keep going on one bad paper
            record["error"] = str(exc)
            print(f"  ERROR: {exc}", file=sys.stderr)
            if device.type == "cuda":
                torch.cuda.empty_cache()

        results.append(record)

        # Write after every paper so a crash doesn't lose finished work.
        with results_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

    done = [r for r in results if not r["error"]]
    group_b = [r for r in done if r["group"] == "B"]
    print("\nFinished.")
    print(f"Summaries: {len(done)}/{len(results)}")
    print(f"Group A (fits): {len(done) - len(group_b)}   Group B (truncated): {len(group_b)}")
    print(f"Results: {results_path}")
    return 0 if done else 1


if __name__ == "__main__":
    raise SystemExit(main())
