# Multi-Channel Multi-Domain based Knowledge Distillation Algorithm for Sleep Staging with Single-Channel EEG

This project is a minimal, research-friendly scaffold for developing a deep learning paper and codebase. It includes:

- a runnable PyTorch training pipeline
- a simple baseline model
- YAML-based configuration
- a LaTeX paper skeleton with section files

## Project Structure

```text
.
├── config/
│   └── config.yaml
├── data/
│   └── README.md
├── models/
│   └── model.py
├── paper/
│   ├── main.tex
│   ├── references.bib
│   └── sections/
│       ├── conclusion.tex
│       ├── experiments.tex
│       ├── introduction.tex
│       └── method.tex
├── train/
│   └── train.py
├── utils/
│   └── utils.py
├── requirements.txt
└── run.sh
```

## Quick Start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the training script:

```bash
python train/train.py --config config/config.yaml
```

Or use:

```bash
bash run.sh
```

## Notes

- The current training pipeline uses dummy data so the project is immediately runnable.
- Replace the dummy dataset in `train/train.py` with your real sleep staging data loader later.
- The paper scaffold in `paper/` is ready for direct editing and LaTeX compilation.

## Suggested Next Steps

- replace the baseline MLP with your EEG sleep staging architecture
- add a real dataset loader for Sleep-EDF
- expand the `paper/sections/` files with your final method and experiments
