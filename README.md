# A Fine-grained Model via Soft Labels and Contrastive Learning for Traffic Flow Forecasting

ICDM 2026 submission.

## Directory Structure

```
├── ICDM_paper_english.tex          # Main paper (English)
├── ICDM_paper_chinese_revised_v2.tex # Chinese version
├── ICDM_supplementary.tex           # Supplementary material
├── references.bib                   # Bibliography
├── 复现清单/                         # Reproducibility checklist (11 files)
├── 代码/                             # Source code
│   ├── train.py                     # Training script
│   ├── evaluate.py                  # Evaluation script
│   ├── run_ablation.py              # Ablation experiment runner
│   ├── ablation.py                  # Ablation configurations
│   ├── plot_sensitivity_combined.py  # Fig. 4 generation
│   ├── plot_temperature_blocks_combined.py # Fig. 5 generation
│   ├── feature_extractor_pca_v4.py  # PCA feature extraction
│   ├── create_training_data_pca.py  # Training data preparation
│   ├── data_segmenter.py            # Raw data segmentation
│   ├── text_process.py              # BERT text encoding
│   ├── models/                      # Model definitions
│   ├── utils/                       # Utility modules
│   └── requirements.txt             # Python dependencies
└── sensitivity_combined.pdf         # Fig. 4
    temperature_blocks_combined.pdf  # Fig. 5
```

## Quick Start

```bash
# Install dependencies
pip install -r 代码/requirements.txt

# Train (after preparing data)
cd 代码
python train.py --epochs 30 --alpha 0.7 --lambda_CL 0.1 --tau_rank 0.2 --seed 42

# Evaluate
python evaluate.py --weight results/weights/<model_path>
```

## Data

Experiments use four public PeMS datasets (PEMS03/04/07/08) from Caltrans. Raw data and preprocessed training files are not included in this repository. See `复现清单/02_数据集.md` for details.

## Citation

```bibtex
@inproceedings{...,
  title={A Fine-grained Model via Soft Labels and Contrastive Learning for Traffic Flow Forecasting},
  author={...},
  booktitle={Proceedings of the IEEE International Conference on Data Mining (ICDM)},
  year={2026}
}
```
