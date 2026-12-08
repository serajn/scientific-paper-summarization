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

    CHUNK_SIZE = 4096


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