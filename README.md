## Experiment 2 – Hierarchical Summarization

### Objective

The objective of Experiment 2 is to evaluate whether hierarchical summarization improves scientific paper summarization, particularly for documents that exceed the LED model's input limit of 16,384 tokens.

### Methodology

Experiment 2 uses the pretrained `allenai/led-large-16384-arxiv` model and implements a two-stage summarization approach:

1. Load the preprocessed scientific paper.
2. Identify document sections.
3. Divide the document into chunks of approximately 4,096 tokens or fewer.
4. Generate an intermediate summary for each chunk.
5. Combine the intermediate summaries.
6. Generate a final hierarchical summary.
7. Save the summary and performance statistics.

### Execution

Run hierarchical summarization:

```bash
python scripts/run_hierarchical_summarization.py --device cuda
```

Evaluate both experiments using ROUGE:

```bash
python scripts/evaluate_summaries.py
```

### Experimental Results

The hierarchical approach successfully summarized all 25 scientific papers.

| Metric | Direct | Hierarchical |
|---|---:|---:|
| ROUGE-1 | 0.4735 | 0.4762 |
| ROUGE-2 | 0.1766 | 0.1693 |
| ROUGE-L | 0.2595 | 0.2523 |
| Average inference time (s) | 13.83 | 26.90 |
| Truncated documents | 4 | 0 |

### Long Document Results (Group B)

| Metric | Direct | Hierarchical |
|---|---:|---:|
| ROUGE-1 | 0.4970 | 0.5096 |
| ROUGE-2 | 0.2229 | 0.2044 |
| ROUGE-L | 0.2714 | 0.2822 |

### Evaluation Figures

#### Overall ROUGE Comparison

![Overall ROUGE](results/evaluation/figures/rouge_overall.png)

#### Group A Comparison

![Group A](results/evaluation/figures/rouge_group_a.png)

#### Group B Comparison

![Group B](results/evaluation/figures/rouge_group_b.png)

#### Inference Time Comparison

![Inference Time](results/evaluation/figures/execution_time.png)

#### Document Truncation Comparison

![Truncation](results/evaluation/figures/truncation_comparison.png)

### Conclusion

Hierarchical summarization eliminated document truncation and achieved higher ROUGE-1 and ROUGE-L scores for long documents. However, the additional summarization stages increased inference time.

The results demonstrate a trade-off between document coverage, summarization quality, and computational efficiency. Limitations include the small number of long documents and differences in input token counts between implementations.