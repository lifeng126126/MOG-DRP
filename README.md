# MOG-DRP: An Interpretable Molecular-Graph Neural Network Integrating Multi-Omics for Drug Response Prediction in Triple-Negative Breast Cancer

Core model code and processed dataset repository for the manuscript:

> **An Interpretable Molecular-Graph Neural Network Integrating Multi-Omics for Drug Response Prediction and Dissection in Triple-Negative Breast Cancer**  
> *Frontiers in Pharmacology* — Experimental Pharmacology and Drug Discovery

---

## Overview

**MOG-DRP** is a leak-free, pure-PyTorch (CUDA / Apple MPS / CPU compatible, no PyTorch Geometric compilation required) dual-tower deep-learning framework for anticancer drug-response (`ln IC50`) prediction in triple-negative breast cancer (TNBC):

- **Drug Graph & Multi-Scale Encoder**: 42-dimensional atom features (including explicit tetrahedral chirality) and 14-dimensional edge features (bond order, conjugation, ring membership, and E/Z stereochemistry) processed by a 3-layer residual **Edge-Aware GINE** with `LayerNorm`, Jumping Knowledge, and differentiable **Attentive Readout**, gated-fused with 16 RDKit 2D physicochemical descriptors and 1,024-bit Morgan substructure context.
- **Gated Multi-Omics Cell Encoder**: Modality-specific encoders for transcriptomic expression, copy-number variation (CNV), and somatic mutations with learned sigmoid modality gating (`FoldOmicsProcessor` performs all Top-2,000 feature selection and Z-score standardization **strictly inside each training fold**).
- **Bilinear Residual Interaction Head**: Combines drug ($z_d$) and cell ($z_c$) embeddings via $[z_d,\; z_c,\; z_d \odot z_c,\; |z_d - z_c|]$ into a residual MLP to predict `ln(IC50)`.

---

## Repository Structure

```text
MOG-DRP/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── scripts/
│   ├── 00_download_raw_data.py        # Download raw GDSC1/GDSC2 & Sanger CMP omics files
│   ├── 01_clean_preprocess.py         # Strict SMILES deduplication, TNBC verification & molecular graph building
│   ├── models.py                      # MOG-DRP, baselines (Vanilla-GIN, Graph-GCN, FP-MLP) & FoldOmicsProcessor
│   ├── 02_train_5fold_benchmark.py    # Leak-free 5-fold CV (3 protocols), TNBC cohort & GDSC1->GDSC2 validation
│   └── 02b_refine_random_and_ldo.py   # Full-convergence Random & 3-seed regularized Huber LDO schedule
└── data/
    ├── raw/
    │   └── drug_smiles.csv            # PubChem canonical/isomeric SMILES for GDSC compounds
    └── processed/
        ├── pairs_clean.csv.gz         # 348,578 strictly deduplicated (cell, compound) pairs (89.00% coverage)
        ├── pairs_gdsc1.csv.gz         # 247,365 GDSC1 pairs for cross-screen validation
        ├── pairs_gdsc2_external.csv.gz# 101,213 non-overlapping GDSC2 external validation pairs
        ├── drugs.csv                  # 414 unique canonical compounds with targets & atom counts
        ├── cells.csv                  # 946 multi-omics cancer cell lines with tissue/cancer annotations
        ├── tnbc_cells_verified.csv    # 22 verified TNBC cell lines (log2(TPM+1) + ERBB2 CNV + Lehmann subtypes)
        ├── breast_receptors_verified.csv # All 51 breast carcinoma cell lines with receptor & CNV values
        ├── drug_graphs.pkl            # Prebuilt 42-dim node / 14-dim edge molecular graphs (414 compounds)
        ├── drug_physchem.npy          # 16-dim RDKit 2D physicochemical descriptors
        ├── drug_morgan.npy            # 1024-bit Morgan fingerprints (radius 2)
        ├── gene_names.pkl             # Gene symbol lists for expression, CNV, and mutation matrices
        ├── M_full.npy                 # Binary coding-mutation matrix (946 x 18,751)
        └── data_audit.json            # Exact sample/deduplication counts at every filtering step
```

> **Note on large omics matrices (`E_full.npy`, `C_full.npy`)**:  
> Due to GitHub's 100 MB single-file limit, the dense expression (`E_full.npy`, 148 MB) and CNV (`C_full.npy`, 65 MB) matrices are excluded from this repository. Run Steps 1–2 below to automatically download the public Sanger Cell Model Passports / GDSC files and regenerate `E_full.npy` and `C_full.npy`.

---

## Installation

Python 3.9+ is recommended:

```bash
pip install -r requirements.txt
```

The training scripts automatically use **CUDA**, **Apple Silicon MPS**, or **CPU**.

---

## Quick Start (End-to-End Pipeline)

1. **Download raw public datasets** (GDSC1/GDSC2 + Sanger Cell Model Passports):
   ```bash
   python scripts/00_download_raw_data.py
   ```
2. **Preprocess, deduplicate, verify TNBC cohort, and build molecular graphs**:
   ```bash
   python scripts/01_clean_preprocess.py
   ```
3. **Train and evaluate MOG-DRP & baselines under leak-free 5-fold cross-validation**:
   ```bash
   python scripts/02_train_5fold_benchmark.py
   python scripts/02b_refine_random_and_ldo.py
   ```

---

## Main 5-Fold Leak-Free Performance Summary

| Protocol | Model | RMSE (Mean ± SD) | MAE | Pearson *r* | Spearman *ρ* | *R*² |
|---|---|---:|---:|---:|---:|---:|
| **Random (5-Fold)** | **MOG-DRP (Ours)** | **0.965 ± 0.009** | **0.713** | **0.935 ± 0.001** | **0.914** | **0.875** |
| **Leave-Cell-Out (5-Fold)** | **MOG-DRP (Ours)** | **1.292 ± 0.016** | **0.966** | **0.881 ± 0.004** | **0.845** | **0.775** |
| **Leave-Drug-Out (5-Fold)** | **MOG-DRP (Ours)** | **2.459 ± 0.283** | **1.852** | **0.466 ± 0.108** | **0.419** | **0.172** |
| **TNBC Cohort (n=22, Held-Out)** | **MOG-DRP (Ours)** | **1.276** | **0.970** | **0.879** | **0.833** | **0.769** |

---

## License & Contact

Released under the **MIT License**. Contact: Shengqun Yu (`yushengqun@outlook.com`).
