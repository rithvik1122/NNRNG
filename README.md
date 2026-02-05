# Oct2025_NCA — RNG predictability (NN benchmark)

This repository contains the **paper submission files (Oct 2025)** and the **core Python code** used to evaluate random-sequence predictability with multiple neural network architectures.

## What’s included

- `paper/`
  - Submission-ready PDFs and LaTeX sources (main manuscript, title page, supplementary info)
  - `references.bib`
- `code/`
  - Core NN architectures: `alternative_nn_architectures.py`
  - Sequence-scaling evaluator: `sequence_scaling_evaluator_OLD.py`
  - Plot/analysis utilities

## What’s intentionally excluded

- **RNG datasets / raw data** (`Data/`, `.dat`, etc.)
- **Trained model checkpoints** (`.pt`, `.pth`, etc.)
- Large generated plots/results directories (see `.gitignore`)

## Double‑blind review note

If the journal review is double-blind, keep the GitHub repo **private** (or share an anonymized archive/link) until the review process allows disclosure.

## Quick start (code)

Create an environment and install typical dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install numpy pandas matplotlib seaborn tqdm psutil torch
```

Run scripts from the repo root. Some scripts expect a `Data/` folder; point them to your local dataset location when you run them.

## Contact

See the title page in `paper/` for corresponding-author details.
