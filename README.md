# Scientific Paper Summarization

## Project Overview

This project explores the use of natural language processing (NLP) techniques to automatically summarize scientific research papers.

Scientific papers, particularly in STEM fields, can be lengthy and contain complex technical information. Reading and understanding these papers can be time-consuming. The goal of this project is to investigate methods for generating concise summaries that preserve the most important information from a research paper.

The project compares two summarization approaches:

- **Direct Summarization:** The entire document is provided to a pretrained summarization model to generate a summary.
- **Hierarchical Summarization:** The document is divided into smaller sections. Individual sections are summarized before their summaries are combined to generate a final document-level summary.

The two approaches will be evaluated and compared to examine their effectiveness in summarizing scientific literature.

## Technologies

The project primarily uses Python and the following technologies:

- **PyTorch:** Deep learning framework.
- **Hugging Face Transformers:** Access to pretrained NLP models.
- **Longformer Encoder-Decoder (LED):** Pretrained model used for scientific document summarization.
- **PyMuPDF4LLM:** Extracting structured text from PDF documents.
- **Pandas:** Dataset and metadata management.

Additional dependencies are listed in `requirements.txt`.

## Dataset

The project uses scientific papers collected from the [arXiv research paper repository](https://arxiv.org/).

The dataset consists of selected research papers in the following categories:

- Computer Science and Language (cs.CL)
- Artificial Intelligence (cs.AI)
- Machine Learning (cs.LG)
- Computer Vision (cs.CV)

Each paper includes its original PDF and extracted text. Corresponding abstracts are also retained as reference summaries for evaluation.

The dataset is relatively small and intended for experimentation and comparison rather than training a model from scratch.

## Environment Setup

All developers should create their own Python virtual environment and install the project's dependencies before running any scripts.

### 1. Clone the Repository

```bash
git clone <repository-url>
cd <repository-name>
```

### 2. Create a Virtual Environment

Create a virtual environment in the project directory:

**Windows (PowerShell):**

```powershell
python -m venv .venv
```

**Linux / macOS:**

```bash
python3 -m venv .venv
```

### 3. Activate the Virtual Environment

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

Once activated, your terminal should indicate that the virtual environment is active.

### 4. Install Dependencies

With the virtual environment activated, install the required libraries:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This installs the Python packages required to run the project.

### 5. Verify Installation

You can verify that Python is using the virtual environment by running:

```bash
python --version
```

To view the installed dependencies:

```bash
pip list
```

**Note:** Always activate your virtual environment before running project scripts or installing additional dependencies.

## Project Workflow

The project generally follows these stages:

1. **Data Collection:** Obtain scientific papers and their corresponding metadata and abstracts.
2. **Text Extraction:** Extract document text from the original PDF files using PyMuPDF4LLM.
3. **Preprocessing:** Clean and prepare extracted text for summarization.
4. **Document Processing:** Organize document content into a suitable representation for the summarization approaches.
5. **Summarization:** Generate summaries using direct and hierarchical summarization.
6. **Evaluation:** Compare generated summaries against reference abstracts using appropriate evaluation metrics.
7. **Analysis:** Examine the strengths, weaknesses, and differences between the two approaches.

## Model Information

The project uses a pretrained Longformer Encoder-Decoder (LED) model:

`allenai/led-large-16384-arxiv`

The model is specifically intended for long-document summarization and has been pretrained for scientific papers.

**No model training or fine-tuning is required for the current project implementation.** The pretrained checkpoint is used directly to generate summaries.

Hugging Face Transformers downloads the model checkpoint when it is first loaded, so an internet connection may be required during initial model setup.

## Repository Structure

The repository is organized into directories for scripts, dataset files, and project resources.

```text
project/
│
├── dataset/
│   ├── abstracts/
│   ├── extracted/
│   ├── metadata/
│   ├── pdfs/
|   ├── preprocessed/
│   └── dataset_manifest.csv
│
├── scripts/
│   ├── Data collection scripts
│   ├── PDF extraction scripts
│   ├── Preprocessing scripts
│   └── Summarization and evaluation scripts
│
├── requirements.txt
└── README.md
```

The repository structure may evolve as development progresses.

## Development Notes

- Each developer should maintain their own virtual environment.
- Do not commit the `.venv/` directory to Git.
- Install new Python dependencies through `requirements.txt` so the development environment remains consistent across the team.
- The pretrained LED model may require significant memory and computational resources, particularly when processing long documents.
- Model checkpoints are downloaded separately through Hugging Face and do not need to be committed to the repository.

## Project Objective

The overall objective is to determine whether hierarchical summarization offers advantages over direct summarization when working with lengthy scientific research papers.

The results will help assess the effectiveness of different document summarization strategies and identify the challenges associated with automatically summarizing technical literature.