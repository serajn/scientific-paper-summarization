#!/usr/bin/env python3
"""
Experiment 2: Hierarchical summarization with LED.

1. Divide scientific papers into sections.
2. Split oversized sections into token-based chunks.
3. Generate intermediate summaries using LED.
4. Combine intermediate summaries.
5. Generate a final summary using LED.
6. Save summaries and experimental statistics.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import LEDForConditionalGeneration, LEDTokenizer


MODEL_NAME = "allenai/led-large-16384-arxiv"
MAX_INPUT_TOKENS = 16384
CHUNK_SIZE = 4096

# Identical final decoding settings to Experiment 1.
GENERATION_CONFIG = {
    "num_beams": 4,
    "max_new_tokens": 512,
    "min_new_tokens": 100,
    "length_penalty": 2.0,
    "no_repeat_ngram_size": 3,
    "early_stopping": False,
}

INTERMEDIATE_GENERATION_CONFIG = {
    "num_beams": 4,
    "max_new_tokens": 256,
    "min_new_tokens": 30,
    "length_penalty": 2.0,
    "no_repeat_ngram_size": 3,
    "early_stopping": False,
}

def split_sections(text: str) -> list[dict[str, str]]:
    """Split a Markdown document into ordered sections."""

    sections = []
    current_heading = "Preamble"
    current_lines = []

    for line in text.splitlines():
        match = re.match(r"^\s*#{1,6}\s+(.+)$", line)

        if match:
            heading = match.group(1).strip()
            heading = heading.replace("**", "").replace("_", "")
            heading = heading.strip()

            # Keep table and figure captions within their section.
            if re.match(r"^(table|figure|fig\.)\b", heading, re.I):
                current_lines.append(line)
                continue

            content = "\n".join(current_lines).strip()

            if content:
                sections.append({
                    "heading": current_heading,
                    "text": content,
                })

            current_heading = heading
            current_lines = []

        else:
            current_lines.append(line)

    # Save the final section.
    content = "\n".join(current_lines).strip()

    if content:
        sections.append({
            "heading": current_heading,
            "text": content,
        })

    return sections


def create_chunks(
    sections: list[dict[str, str]],
    tokenizer: LEDTokenizer,
    chunk_size: int = CHUNK_SIZE,
) -> list[str]:
    """Combine sections into token-limited chunks."""

    chunks = []
    current_tokens = []

    # Reserve space for special tokens.
    max_tokens = (
        chunk_size
        - tokenizer.num_special_tokens_to_add(pair=False)
    )

    for section in sections:

        section_text = (
            section["heading"] + "\n" + section["text"]
        )

        section_tokens = tokenizer.encode(
            section_text + "\n\n",
            add_special_tokens=False,
            truncation=False,
        )

        # Save the current chunk if the next section
        # would exceed the token limit.
        if (
            current_tokens
            and len(current_tokens) + len(section_tokens)
            > max_tokens
        ):
            chunks.append(
                tokenizer.decode(
                    current_tokens,
                    skip_special_tokens=False
                )
            )
            current_tokens = []

        # Split sections that exceed the chunk limit.
        while len(section_tokens) > max_tokens:

            chunks.append(
                tokenizer.decode(
                    section_tokens[:max_tokens],
                    skip_special_tokens=False
                )
            )

            section_tokens = section_tokens[max_tokens:]

        current_tokens.extend(section_tokens)

    # Save the remaining tokens.
    if current_tokens:
        chunks.append(
            tokenizer.decode(
                current_tokens,
                skip_special_tokens=False
            )
        )

    return chunks

def generate_summary(
    text: str,
    tokenizer: LEDTokenizer,
    model: LEDForConditionalGeneration,
    device: torch.device,
    generation_config: dict,
) -> dict:
    """Generate a summary using the LED model."""

    enc = tokenizer(
        text,
        truncation=False,
        return_tensors="pt",
    )

    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    if input_ids.shape[1] > MAX_INPUT_TOKENS:
        raise ValueError("Input exceeds LED token limit")

    # Global attention on the first token.
    global_attention_mask = torch.zeros_like(input_ids)
    global_attention_mask[:, 0] = 1

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            attention_mask=attention_mask,
            global_attention_mask=global_attention_mask,
            **generation_config,
        )

    summary = tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True
    ).strip()

    summary_tokens = int(output_ids.shape[1])

    return {
        "summary": summary,
        "summary_tokens": summary_tokens,
        "hit_length_cap": (
            summary_tokens >= generation_config["max_new_tokens"]
        ),
    }

def summarize_chunks(
    chunks: list[str],
    tokenizer: LEDTokenizer,
    model: LEDForConditionalGeneration,
    device: torch.device,
) -> list[str]:
    """Generate an intermediate summary for each chunk."""

    summaries = []

    for i, chunk in enumerate(chunks, start=1):

        print(f"  Summarizing chunk {i}/{len(chunks)}")

        summary = generate_summary(
            chunk,
            tokenizer,
            model,
            device,
            INTERMEDIATE_GENERATION_CONFIG,
        )

        summaries.append(summary["summary"])

    return summaries

def summarize_final(
    intermediate_summaries: list[str],
    tokenizer: LEDTokenizer,
    model: LEDForConditionalGeneration,
    device: torch.device,
) -> str:
    """Combine intermediate summaries and generate a final summary."""

    if not intermediate_summaries:
        raise ValueError("No intermediate summaries available")

    combined_text = "\n\n".join(intermediate_summaries)

    combined_tokens = len(
        tokenizer.encode(
            combined_text,
            truncation=False
        )
    )

    print("  Combined summary tokens:", combined_tokens)

    if combined_tokens > MAX_INPUT_TOKENS:
        raise ValueError(
            "Combined summaries exceed LED input limit"
        )

    print("  Generating final summary...")

    final_summary = generate_summary(
        combined_text,
        tokenizer,
        model,
        device,
        GENERATION_CONFIG,
    )

    return final_summary

def summarize_hierarchical(
    text: str,
    tokenizer: LEDTokenizer,
    model: LEDForConditionalGeneration,
    device: torch.device,
) -> dict:
    """Run the complete hierarchical summarization pipeline."""

    full_tokens = len(
        tokenizer.encode(text, truncation=False)
    )

    sections = split_sections(text)
    chunks = create_chunks(sections, tokenizer)

    if not chunks:
        raise ValueError("No chunks generated")

    chunk_lengths = [
        len(tokenizer.encode(chunk, truncation=False))
        for chunk in chunks
    ]

    if any(length > CHUNK_SIZE for length in chunk_lengths):
        raise ValueError("Chunk exceeds token limit")

    # Measure intermediate summarization time.
    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    intermediate_summaries = summarize_chunks(
        chunks,
        tokenizer,
        model,
        device,
    )

    if device.type == "cuda":
        torch.cuda.synchronize()

    intermediate_seconds = time.perf_counter() - start

    if not all(s.strip() for s in intermediate_summaries):
        raise ValueError("Empty intermediate summary")

    combined_text = "\n\n".join(intermediate_summaries)

    combined_tokens = len(
        tokenizer.encode(combined_text, truncation=False)
    )

    # Measure final summarization time.
    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    final_result = summarize_final(
        intermediate_summaries,
        tokenizer,
        model,
        device,
    )

    final_summary = final_result["summary"]

    if device.type == "cuda":
        torch.cuda.synchronize()

    final_seconds = time.perf_counter() - start

    if not final_summary.strip():
        raise ValueError("Empty final summary")

    summary_tokens = final_result["summary_tokens"]

    return {
        "summary": final_summary,
        "intermediate_summaries": intermediate_summaries,
        "full_input_tokens": full_tokens,
        "group": "B" if full_tokens > MAX_INPUT_TOKENS else "A",
        "num_sections": len(sections),
        "num_chunks": len(chunks),
        "largest_chunk_tokens": max(chunk_lengths),
        "combined_summary_tokens": combined_tokens,
        "summary_tokens": summary_tokens,
        "summary_words": len(final_summary.split()),
        "hit_length_cap": final_result["hit_length_cap"],
        "compression_ratio": round(
            full_tokens / max(summary_tokens, 1), 2
        ),
        "intermediate_seconds": intermediate_seconds,
        "final_seconds": final_seconds,
        "seconds": intermediate_seconds + final_seconds,
    }

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Experiment 2: Hierarchical LED summarization."
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("dataset/dataset_manifest.csv")
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("dataset/preprocessed")
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/experiment2_hierarchical")
    )

    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    if not args.manifest.is_file():
        parser.error(f"Manifest not found: {args.manifest}")

    if not args.input_dir.is_dir():
        parser.error(f"Input folder not found: {args.input_dir}")

    summary_dir = args.output_dir / "summaries"
    summary_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset manifest.
    with args.manifest.open(
        "r", newline="", encoding="utf-8-sig"
    ) as f:
        rows = list(csv.DictReader(f))

    if args.limit:
        rows = rows[:args.limit]

    # Select device.
    if args.device != "auto":
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    dtype = (
        torch.float16
        if device.type == "cuda"
        else torch.float32
    )

    print(f"Device: {device} ({dtype})")
    print(f"Loading {MODEL_NAME} ...")

    tokenizer = LEDTokenizer.from_pretrained(MODEL_NAME)

    model = LEDForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        dtype=dtype
    )

    model.to(device).eval()

    # Save reproducibility information.
    run_info = {
        "experiment": "2_hierarchical",
        "model": MODEL_NAME,
        "max_input_tokens": MAX_INPUT_TOKENS,
        "chunk_size": CHUNK_SIZE,
        "generation_config": GENERATION_CONFIG,
        "intermediate_generation_config":
            INTERMEDIATE_GENERATION_CONFIG,
        "device": str(device),
        "dtype": str(dtype),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "python_version": platform.python_version(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "paper_ids": [r["arxiv_id"] for r in rows],
    }

    (args.output_dir / "run_config.json").write_text(
        json.dumps(run_info, indent=2),
        encoding="utf-8"
    )

    results_path = args.output_dir / "results.csv"

    fieldnames = [
        "arxiv_id",
        "selected_category",
        "group",
        "full_input_tokens",
        "truncated",
        "num_sections",
        "num_chunks",
        "largest_chunk_tokens",
        "combined_summary_tokens",
        "summary_tokens",
        "hit_length_cap",
        "summary_words",
        "compression_ratio",
        "intermediate_seconds",
        "final_seconds",
        "seconds",
        "summary_path",
        "error",
    ]

    existing = {}

    if results_path.exists():
        with results_path.open(
            "r", newline="", encoding="utf-8"
        ) as f:
            existing = {
                r["arxiv_id"]: r
                for r in csv.DictReader(f)
            }

    results = dict(existing)

    for i, row in enumerate(rows, start=1):

        paper_id = row["arxiv_id"].strip()

        input_path = args.input_dir / f"{paper_id}.md"
        out_path = summary_dir / f"{paper_id}.txt"

        print(f"\n[{i}/{len(rows)}] {paper_id}")

        if (
            not args.overwrite
            and paper_id in existing
            and not existing[paper_id]["error"]
            and out_path.exists()
        ):
            print("  Already completed, skipping.")
            continue

        record = {k: "" for k in fieldnames}

        record["arxiv_id"] = paper_id
        record["selected_category"] = row.get(
            "selected_category", ""
        )

        try:
            text = input_path.read_text(
                encoding="utf-8"
            ).strip()

            if not text:
                raise ValueError("Empty input file")

            r = summarize_hierarchical(
                text,
                tokenizer,
                model,
                device
            )

            out_path.write_text(
                r["summary"] + "\n",
                encoding="utf-8"
            )

            record.update({
                "group": r["group"],
                "full_input_tokens": r["full_input_tokens"],
                "truncated": False,
                "num_sections": r["num_sections"],
                "num_chunks": r["num_chunks"],
                "largest_chunk_tokens":
                    r["largest_chunk_tokens"],
                "combined_summary_tokens":
                    r["combined_summary_tokens"],
                "summary_tokens": r["summary_tokens"],
                "hit_length_cap": r["hit_length_cap"],
                "summary_words": r["summary_words"],
                "compression_ratio": r["compression_ratio"],
                "intermediate_seconds":
                    round(r["intermediate_seconds"], 2),
                "final_seconds":
                    round(r["final_seconds"], 2),
                "seconds": round(r["seconds"], 2),
                "summary_path": str(out_path),
            })

            print(
                f"  Group {r['group']}, "
                f"{r['num_chunks']} chunks, "
                f"{r['summary_tokens']} summary tokens, "
                f"{r['seconds']:.2f} seconds"
            )

        except Exception as exc:
            record["error"] = str(exc)
            print(f"  ERROR: {exc}", file=sys.stderr)

            if device.type == "cuda":
                torch.cuda.empty_cache()

        results[paper_id] = record

        # Save progress after every paper.
        with results_path.open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(results.values())

    done = [
        results[row["arxiv_id"].strip()]
        for row in rows
        if row["arxiv_id"].strip() in results
        and not results[row["arxiv_id"].strip()]["error"]
    ]

    group_b = [r for r in done if r["group"] == "B"]

    print("\nFinished.")
    print(f"Summaries: {len(done)}/{len(rows)}")
    print(f"Group A: {len(done) - len(group_b)}")
    print(f"Group B: {len(group_b)}")
    print(f"Results: {results_path}")

    return 0 if done else 1


if __name__ == "__main__":
    raise SystemExit(main())