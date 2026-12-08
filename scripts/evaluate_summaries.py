#!/usr/bin/env python3
"""
Evaluate direct and hierarchical summarization
using ROUGE-1, ROUGE-2, and ROUGE-L F1 scores.
"""

import csv
from pathlib import Path
from rouge_score import rouge_scorer


MANIFEST = Path("dataset/dataset_manifest.csv")
ABSTRACT_DIR = Path("dataset/abstracts")

EXPERIMENTS = {
    "direct": Path(
        "results/experiment1_direct/summaries"
    ),
    "hierarchical": Path(
        "results/experiment2_hierarchical/summaries"
    ),
}

OUTPUT_DIR = Path("results/evaluation")


def evaluate_summaries():

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True,
    )

    with MANIFEST.open(encoding="utf-8-sig") as file:
        papers = list(csv.DictReader(file))

    results = []

    for paper in papers:

        paper_id = paper["arxiv_id"]

        reference_path = ABSTRACT_DIR / f"{paper_id}.txt"

        reference = reference_path.read_text(
            encoding="utf-8"
        ).strip()

        if not reference:
            raise ValueError(
                f"Empty reference: {paper_id}"
            )

        for experiment, summary_dir in EXPERIMENTS.items():

            summary_path = summary_dir / f"{paper_id}.txt"

            summary = summary_path.read_text(
                encoding="utf-8"
            ).strip()

            if not summary:
                raise ValueError(
                    f"Empty summary: {summary_path}"
                )

            scores = scorer.score(reference, summary)

            results.append({
                "arxiv_id": paper_id,
                "selected_category": paper["selected_category"],
                "experiment": experiment,
                "rouge1": scores["rouge1"].fmeasure,
                "rouge2": scores["rouge2"].fmeasure,
                "rougeL": scores["rougeL"].fmeasure,
            })

            print(f"[OK] {paper_id} - {experiment}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "rouge_scores.csv"

    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "arxiv_id",
                "selected_category",
                "experiment",
                "rouge1",
                "rouge2",
                "rougeL",
            ],
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n===== EVALUATION COMPLETE =====")
    print("Total papers:", len(papers))
    print("Total evaluations:", len(results))
    print("Results saved to:", output_path)


if __name__ == "__main__":
    evaluate_summaries()