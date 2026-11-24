#!/usr/bin/env python3
"""Preprocess extracted arXiv Markdown documents.

The script preserves the original extracted files and writes cleaned Markdown
files to a separate output directory.

Cleanup includes conservative whitespace/HTML normalization, academic heading
normalization, author-metadata cleanup, abstract/keyword removal, references
removal, and removal of selected PDF-template metadata.

Example (PowerShell):
    python scripts/preprocess_documents.py `
        --input-dir dataset/extracted `
        --output-dir dataset/preprocessed
"""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path


# ---------------------------------------------------------------------
# Shared patterns
# ---------------------------------------------------------------------

# Supports common escaped email addresses such as name\@university.edu.
EMAIL_RE = re.compile(
    r"\b[A-Z0-9._%+-]+\\?@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    re.IGNORECASE,
)

# Roman numerals are intentionally limited to conventional section numbering.
ROMAN_NUMERAL = r"[IVXLCDM]+"
NUMERIC_SECTION = r"\d+(?:\.\d+)*"


# ---------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------

def collapse_blank_lines(text: str) -> str:
    """Keep at most one empty line between non-empty lines."""

    result: list[str] = []
    previous_was_blank = False

    for line in text.splitlines():
        line = line.rstrip()
        if not line.strip():
            if result and not previous_was_blank:
                result.append("")
            previous_was_blank = True
        else:
            result.append(line)
            previous_was_blank = False

    return "\n".join(result).strip()


def normalize_text(text: str) -> str:
    """Normalize whitespace and common PyMuPDF4LLM extraction artifacts."""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = html.unescape(text)

    # Remove invisible characters while retaining meaningful Unicode text.
    text = re.sub(r"[\x00\u200b\u200c\u200d\ufeff]", "", text)
    text = text.replace("\u00a0", " ").replace("\u2009", " ")

    # Some extracted documents escape the tag delimiters with backslashes,
    # e.g. \\<br> or \\<!-- Start of picture text -->.
    text = re.sub(r"\\+(?=<!--|<br\b)", "", text, flags=re.IGNORECASE)

    # Replace line-break tags with spaces so adjacent words are not joined.
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)

    # Remove only the known picture-text delimiters; retain their contents.
    text = re.sub(
        r"<!--\s*(?:Start|End) of picture text\s*-->",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # PyMuPDF4LLM can escape the first pipe in a Markdown table row.
    # Unescape it only on lines that otherwise look like table rows.
    normalized_lines = []
    for line in text.splitlines():
        if line.count("|") >= 2 and r"\|" in line:
            line = line.replace(r"\|", "|")
        normalized_lines.append(line)
    text = "\n".join(normalized_lines)

    text = collapse_blank_lines(text)
    return text + "\n" if text else ""


# ---------------------------------------------------------------------
# Heading normalization and detection
# ---------------------------------------------------------------------

def strip_outer_markdown_emphasis(line: str) -> str:
    """Remove emphasis wrappers around a whole line, not inline emphasis."""

    line = line.strip()
    # Repeat because some extraction output contains nested/broken wrappers.
    previous = None
    while line != previous:
        previous = line
        line = re.sub(r"^\s*(?:\*\*\*|\*\*|__)\s*", "", line)
        line = re.sub(r"\s*(?:\*\*\*|\*\*|__)\s*$", "", line)
    return line.strip()


def get_plain_heading(line: str) -> str:
    """Return a formatting-insensitive version of a possible heading."""

    line = html.unescape(line).strip()
    line = strip_outer_markdown_emphasis(line)

    # Remove HTML tags, but do not treat ordinary angle-bracket-free text as HTML.
    line = re.sub(r"<[^>]*>", " ", line)

    # Remove Markdown heading markers and escaped formatting characters.
    line = re.sub(r"^\s*#{1,6}\s*", "", line)
    line = re.sub(r"\\([*_`~#])", r"\1", line)
    line = re.sub(r"[*_`~\\]", "", line)
    line = re.sub(r"\s+", " ", line)
    return line.strip()


def _looks_like_heading_text(text: str) -> bool:
    """Conservative check for short, title-like text after a section number."""

    text = text.strip()
    if not text or len(text) > 110:
        return False

    # Headings generally do not end like complete prose sentences.
    if text.endswith((".", ";", ",")):
        return False

    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text)
    if not words:
        return False

    # Accept uppercase headings and title/sentence-case headings. Requiring a
    # capitalized first word helps avoid treating numbered body sentences as headings.
    first_word = words[0]
    if not first_word[0].isupper():
        return False

    # Long sentence-like lines are unlikely to be section titles.
    if len(words) > 14:
        return False

    return True


def is_keywords_heading(line: str) -> bool:
    """Recognize common keyword heading formats, including inline keyword text."""

    plain = get_plain_heading(line)
    return bool(
        re.match(r"^(?:KEYWORDS?|INDEX TERMS?)(?:\s|[:—–-]|$)", plain, re.IGNORECASE)
    )


def is_abstract_heading(line: str) -> bool:
    """Recognize abstract headings, including formatted variants."""

    plain = get_plain_heading(line)
    return bool(re.match(r"^ABSTRACT(?:\s|[:—–-]|$)", plain, re.IGNORECASE))


def is_section_heading(line: str) -> bool:
    """Determine whether a standalone line is likely to be a section heading."""

    raw = line.strip()
    if not raw or is_keywords_heading(raw):
        return False

    unwrapped = strip_outer_markdown_emphasis(raw)
    if re.match(r"^#{1,6}\s+\S", unwrapped):
        return True

    plain = get_plain_heading(raw)
    if not plain or len(plain) > 120 or "|" in plain:
        return False

    # Roman-numbered headings: I. INTRODUCTION, IV) EXPERIMENTS.
    roman_match = re.match(rf"^({ROMAN_NUMERAL})[.)]\s+(.+)$", plain)
    if roman_match and _looks_like_heading_text(roman_match.group(2)):
        return True

    # Numeric headings: 1 Introduction, 2.1 Data Collection, 3. Methods.
    numeric_match = re.match(rf"^({NUMERIC_SECTION})[.)]?\s+(.+)$", plain)
    if numeric_match and _looks_like_heading_text(numeric_match.group(2)):
        return True

    # All-uppercase headings, e.g. INTRODUCTION or ACKNOWLEDGMENTS.
    if (
        plain == plain.upper()
        and len(plain) <= 100
        and len(re.findall(r"[A-Z]", plain)) >= 3
        and not re.search(r"\b(?:FIG|FIGURE|TABLE)\s+\d", plain)
    ):
        return True

    return False


def normalize_section_headings(text: str) -> str:
    """Standardize recognizable headings as Markdown headings.

    Existing Markdown heading levels are preserved. Plain academic numbered
    headings are promoted to level 2. Unrecognized lines are left untouched.
    """

    normalized_lines: list[str] = []

    for line in text.splitlines():
        raw = line.strip()
        if not raw:
            normalized_lines.append("")
            continue

        unwrapped = strip_outer_markdown_emphasis(raw)
        markdown_match = re.match(r"^(#{1,6})\s+(.+?)\s*$", unwrapped)
        if markdown_match:
            # Remove only outer bold wrappers; preserve the heading's content.
            normalized_lines.append(
                f"{markdown_match.group(1)} {markdown_match.group(2).strip()}"
            )
            continue

        if is_section_heading(raw):
            plain = get_plain_heading(raw)
            roman_match = re.match(rf"^{ROMAN_NUMERAL}[.)]\s+", plain)
            numeric_match = re.match(rf"^({NUMERIC_SECTION})[.)]?\s+", plain)
            if roman_match:
                level = 2
            elif numeric_match:
                depth = numeric_match.group(1).count(".") + 1
                level = min(depth + 1, 6)
            else:
                level = 2
            normalized_lines.append(f"{'#' * level} {plain}")
        else:
            normalized_lines.append(line.rstrip())

    return collapse_blank_lines("\n".join(normalized_lines)) + "\n"


# ---------------------------------------------------------------------
# Abstract and references removal
# ---------------------------------------------------------------------

def remove_abstract(text: str) -> tuple[str, bool, str | None]:
    """Remove the abstract and keyword block up to the next paper section."""

    lines = text.splitlines()
    abstract_start = next(
        (i for i, line in enumerate(lines) if is_abstract_heading(line)), None
    )

    if abstract_start is None:
        return text, False, "Abstract heading not found."

    # Keyword headings are explicitly excluded from section-heading detection,
    # so this finds the next actual section (e.g. I. INTRODUCTION).
    next_section = next(
        (i for i in range(abstract_start + 1, len(lines)) if is_section_heading(lines[i])),
        None,
    )

    if next_section is None:
        kept = "\n".join(lines[:abstract_start]).strip()
        result = kept + "\n" if kept else ""
        return result, True, "Abstract found, but no following section heading was detected."

    kept_lines = lines[:abstract_start] + lines[next_section:]
    result = "\n".join(kept_lines).strip()
    return (result + "\n" if result else ""), True, None


def is_references_heading(line: str) -> bool:
    """Recognize common references and bibliography headings."""

    plain = get_plain_heading(line)
    plain = re.sub(
        rf"^(?:{ROMAN_NUMERAL}|{NUMERIC_SECTION})[.)]?\s+",
        "",
        plain,
        flags=re.IGNORECASE,
    )
    return bool(
        re.fullmatch(
            r"(?:REFERENCES?|BIBLIOGRAPH(?:Y|IES|ICAL REFERENCES)|WORKS CITED)",
            plain,
            re.IGNORECASE,
        )
    )


def remove_references(text: str) -> tuple[str, bool, str | None]:
    """Remove the references section and everything following it."""

    lines = text.splitlines()
    for index, line in enumerate(lines):
        if is_references_heading(line):
            kept = "\n".join(lines[:index]).strip()
            return (kept + "\n" if kept else ""), True, None

    return text, False, "References heading not found."


# ---------------------------------------------------------------------
# Author metadata cleanup
# ---------------------------------------------------------------------

def clean_author_line(line: str) -> str:
    """Remove affiliation superscripts and email addresses from an author line."""

    line = html.unescape(line)

    # Remove superscript affiliation markers, including escaped HTML tags.
    line = re.sub(
        r"\\?<sup\b[^>]*>.*?\\?</sup>",
        " ",
        line,
        flags=re.IGNORECASE | re.DOTALL,
    )
    line = re.sub(r"\\?</?[^>]+>", " ", line)

    # Email addresses are removed only in the document's front matter.
    line = EMAIL_RE.sub(" ", line)
    line = re.sub(r"\b(?:e-?mail\s*:?)\s*", " ", line, flags=re.IGNORECASE)

    line = re.sub(r"^\s*#{1,6}\s*", "", line)
    line = re.sub(r"\\?[*_`~]", "", line)
    line = re.sub(r"\s+", " ", line)
    line = re.sub(r"\s+([,.;])", r"\1", line)
    return line.strip(" ,;\t")


def is_front_matter_end(line: str) -> bool:
    """Return True at the abstract or the first non-Markdown paper section.

    A Markdown title (for example, ``# Paper title``) is not a body boundary.
    Academic numbered headings and plain uppercase section headings are.
    """

    if is_abstract_heading(line):
        return True

    unwrapped = strip_outer_markdown_emphasis(line.strip())
    if re.match(r"^#{1,6}\s+", unwrapped):
        return False

    return is_section_heading(line)


def clean_author_metadata(text: str) -> str:
    """Clean affiliation superscripts/emails only before the abstract/body."""

    lines = text.splitlines()
    cleaned: list[str] = []

    for index, line in enumerate(lines):
        if is_front_matter_end(line):
            cleaned.extend(lines[index:])
            break

        if re.search(r"\\?<sup\b|\\?</sup>|\b[A-Z0-9._%+-]+\\?@[A-Z0-9.-]+\.[A-Z]{2,}\b", line, re.I):
            line = clean_author_line(line)

        cleaned.append(line)
    else:
        return "\n".join(cleaned)

    return "\n".join(cleaned)


# ---------------------------------------------------------------------
# PDF template metadata cleanup
# ---------------------------------------------------------------------

def is_submission_date(line: str) -> bool:
    """Recognize common standalone submission-date formats."""

    patterns = (
        r"^[A-Z][a-z]+\s+\d{1,2},?\s+\d{4}$",  # May 30, 2017
        r"^\d{1,2}\s+[A-Z][a-z]+\s+\d{4}$",     # 30 May 2017
        r"^\d{4}-\d{2}-\d{2}$",                 # 2017-05-30
    )
    return any(re.fullmatch(pattern, line.strip(), re.IGNORECASE) for pattern in patterns)


def remove_pdf_metadata(text: str) -> str:
    """Remove selected PDF-template metadata from the document front matter."""

    lines = text.splitlines()
    cleaned: list[str] = []
    skip_next_date = False

    for index, line in enumerate(lines):
        # Do not remove matching phrases from the paper body.
        if is_front_matter_end(line):
            cleaned.extend(lines[index:])
            break

        plain = get_plain_heading(line)

        if re.search(r"corresponding\s+author", plain, re.IGNORECASE):
            continue

        if re.match(r"^\s*(?:email\s+address|e-mail\s+address)\s*:", plain, re.IGNORECASE):
            continue

        if re.search(r"preprint\s+submitted\s+to", plain, re.IGNORECASE):
            skip_next_date = True
            continue

        if skip_next_date:
            skip_next_date = False
            if is_submission_date(plain):
                continue

        cleaned.append(line)
    else:
        return "\n".join(cleaned)

    return "\n".join(cleaned)


# ---------------------------------------------------------------------
# Document preprocessing
# ---------------------------------------------------------------------

def preprocess_document(text: str) -> tuple[str, bool, str | None, bool, str | None]:
    """Apply the complete preprocessing pipeline."""

    text = normalize_text(text)
    text = normalize_section_headings(text)
    text = remove_pdf_metadata(text)
    text = clean_author_metadata(text)

    text, abstract_found, abstract_warning = remove_abstract(text)
    text, references_removed, references_warning = remove_references(text)

    # Re-run normalization after section removal and heading cleanup.
    text = normalize_text(text)
    text = normalize_section_headings(text)

    return (
        text,
        abstract_found,
        abstract_warning,
        references_removed,
        references_warning,
    )


# ---------------------------------------------------------------------
# Directory processing
# ---------------------------------------------------------------------

def process_directory(input_dir: Path, output_dir: Path, recursive: bool = False) -> None:
    """Process all Markdown files while preserving their relative paths."""

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("Input and output directories must be different.")

    output_dir.mkdir(parents=True, exist_ok=True)
    pattern = "**/*.md" if recursive else "*.md"
    files = sorted(input_dir.glob(pattern))

    if not files:
        print(f"No Markdown files found in {input_dir}")
        return

    abstract_count = 0
    references_count = 0
    processed = 0

    print(f"Found {len(files)} Markdown files.\n")

    for input_path in files:
        relative_path = input_path.relative_to(input_dir)
        output_path = output_dir / relative_path

        try:
            original_text = input_path.read_text(encoding="utf-8")
            (
                processed_text,
                abstract_found,
                abstract_warning,
                references_removed,
                references_warning,
            ) = preprocess_document(original_text)

            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(processed_text, encoding="utf-8")
            processed += 1
            abstract_count += int(abstract_found)
            references_count += int(references_removed)

            print(f"[OK] {relative_path}")
            if abstract_warning:
                print(f"  [WARNING] {abstract_warning}")
            if references_warning:
                print(f"  [WARNING] {references_warning}")

        except (OSError, UnicodeError) as error:
            print(f"[ERROR] {relative_path}: {error}")

    print("\nProcessing summary")
    print("------------------")
    print(f"Files found:               {len(files)}")
    print(f"Files processed:           {processed}")
    print(f"Abstracts removed:         {abstract_count}")
    print(f"References removed:        {references_count}")
    print(f"Output directory:          {output_dir}")


# ---------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess extracted arXiv Markdown documents."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("dataset/extracted"),
        help="Directory containing extracted Markdown files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dataset/preprocessed"),
        help="Directory for preprocessed Markdown files.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Process Markdown files in subdirectories recursively.",
    )

    args = parser.parse_args()
    process_directory(args.input_dir, args.output_dir, args.recursive)


if __name__ == "__main__":
    main()
