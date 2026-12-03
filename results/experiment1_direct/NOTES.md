# Experiment 1: Direct Summarization (Baseline)

Owner: Zain Virk
Script: `scripts/run_direct_summarization.py`
Run: Google Colab, T4 GPU, fp16, 2026-11-30

## What was done

Each paper's preprocessed body (abstract and references removed) was given to LED as one input, truncated at 16,384 tokens, with global attention on the first token. One inference per paper. The reference abstracts were never read by the script.

## Files in this folder

| File | Contents |
|---|---|
| `summaries/<arxiv_id>.txt` | Generated summary for each of the 25 manifest papers |
| `results.csv` | Per paper: group (A/B), full and used input tokens, summary tokens and words, compression ratio, generation time in seconds |
| `run_config.json` | Model, decoding settings, library versions, paper IDs |

Compression ratio = full input tokens / summary tokens. Time covers generation only, not model loading.

## Final decoding settings (Experiment 2 must use the same)

| Setting | Value |
|---|---|
| Model | `allenai/led-large-16384-arxiv` |
| Max input tokens | 16384 (global attention on the first token) |
| num_beams | 4 |
| max_new_tokens | 512 |
| min_new_tokens | 100 |
| length_penalty | 2.0 |
| no_repeat_ngram_size | 3 |
| early_stopping | **False** |
| Precision | fp16 on GPU |
| Libraries | transformers 4.57.6, torch 2.14.1 |

Why some of these settings matter:

- **`max_new_tokens` / `min_new_tokens` instead of `max_length` / `min_length`**, so the limits apply to the summary only.
- **`early_stopping=False`.** This checkpoint often emits its end token mid-sentence at about 256 tokens. With `early_stopping=True`, beam search accepted those cut-off summaries. With False, some summaries continue to a natural ending. It does not fix every case (see below).
- Use **transformers 4.x** (`pip install "transformers<5"`). The checkpoint was made with 4.x, and the final run used 4.57.6.

## Summary of results

| Group | Papers | Avg. summary length | Avg. compression ratio | Avg. time |
|---|---|---|---|---|
| A (fits in 16,384 tokens) | 21 | 168 words | 38.8 | 12.5 s |
| B (truncated) | 4 | 171 words | 136.0 | 20.8 s |

Group B papers: 2312.05831, 2609.08121, 2004.04373, 2605.10816. Analyze Group A and Group B separately (project overview, section 7).

Total generation time for all 25 papers: about 346 seconds.

## Data fixes made before the run

The preprocessed files are not in git, so these changes only exist in the copies used for this run. Experiment 2 must use the same fixed files.

1. **1908.04422: abstract leaked into the input.** The PDF's two-column layout put the abstract paragraph under the "1. Introduction" heading, so `preprocess_documents.py` did not remove it. I deleted that paragraph (it starts with "We introduce Point-MVSNet").
2. **2412.08578: abstract-like content.** Removed the "Keywords:" line and the "Policy Significance Statement" section, which repeats a sentence from the abstract word for word.

I checked all 25 inputs against their abstracts. After these two fixes, no input contains a full abstract sentence.

## Known problems in the output (for error analysis)

- **Cut off mid-sentence at about 256 tokens (4):** 2609.30210, 2609.08121, 2403.00032, 2311.18288. This is the checkpoint's own behavior; the model emits its end token there.
- **Garbage ending (1):** 2512.21717 ends with LaTeX-like symbols.
- **Invented metadata at the end:** 2412.08578 ("ams subject classifications"), 1711.00681 and 2503.21788 ("pacs numbers"), 2210.09153 (math classification codes), 2311.18288 ("key words"). Many abstracts in the checkpoint's training data ended with these, so the model adds them. They do not come from the input.
- **"@xmath0" placeholders** (for example 2609.08121): the training data replaced math with these tokens.
- **Misspelled or merged terms**, for example "nlpl" and "MLisotropic".
- **Output style:** lowercase, with spaces around punctuation, for example `( ML )`. This matches the checkpoint's training data and is not a bug.
- **Mostly extractive:** many summaries reuse sentences from the introduction.

If these endings are cleaned before scoring, apply the same cleanup to both experiments in the shared evaluation step.

## Possible overlap with the checkpoint's training data

This checkpoint was fine-tuned on an older arXiv dataset. These papers are old enough that it may have seen them: 1601.06251, 1705.10130, 1711.00681, 1802.06866, 1806.05798. Their scores may be inflated, so mention this in the report (project overview, section 12).

## How to rerun

```
pip install torch "transformers<5" sentencepiece accelerate
python scripts/run_direct_summarization.py --overwrite
```

Run from the repo root, with `dataset/dataset_manifest.csv` and the fixed `dataset/preprocessed/` in place. A GPU is strongly recommended.
