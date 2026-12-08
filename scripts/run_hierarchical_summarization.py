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
) -> str:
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

    return summary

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

        summaries.append(summary)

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

    final_summary = summarize_final(
        intermediate_summaries,
        tokenizer,
        model,
        device,
    )

    if device.type == "cuda":
        torch.cuda.synchronize()

    final_seconds = time.perf_counter() - start

    if not final_summary.strip():
        raise ValueError("Empty final summary")

    summary_tokens = len(
        tokenizer.encode(
            final_summary,
            add_special_tokens=False,
        )
    )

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
        "compression_ratio": round(
            full_tokens / max(summary_tokens, 1), 2
        ),
        "intermediate_seconds": intermediate_seconds,
        "final_seconds": final_seconds,
        "seconds": intermediate_seconds + final_seconds,
    }    