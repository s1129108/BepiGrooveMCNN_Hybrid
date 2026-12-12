# BepiGrooveMCNN-Hybrid

**A Leakage-Controlled Hybrid Multi-Window Convolutional and Dual Protein Language Model Framework for Linear B-Cell Epitope Prediction**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-green.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-orange.svg)](https://pytorch.org/)

<p align="center">
  <img src="assets/Figure2_Framework_Overview.png" width="92%" alt="BepiGrooveMCNN-Hybrid Framework Overview"/>
</p>

## Overview

**BepiGrooveMCNN-Hybrid** predicts linear B-cell epitopes (8–25 amino acids) by synergistically uniting **four parallel tracks** through a validation-locked two-stage Z-score fusion (`1.54M` trainable parameters; `~10,000 peptides/s` on an RTX 3090 GPU with cached PLM features):

1. **Track A1 — Groove MCNN (Biophysical Context):** Performs multi-scale register scanning (`w = 2, 5, 9, 15`) to select top-3 9-mer cores, builds an identity-invariant `45 × 52` Core+Scaffold tensor (amino-acid identity masked on the 34-aa N17/C17 parent scaffold, retaining seven physicochemical scales), applies cross-boundary multi-window 1D convolutions (`k = 2, 6, 12, 24, 32`) with Squeeze-and-Excitation (SE) and Core–Flank cross-attention (Pairformer), and aggregates scores via Soft-MIL pooling + an N8/C8 surface-flank gate (`+Gate`).
2. **Track A2 — Motif Trees:** Parallel peptide-only tree ensemble combining **ExtraTrees** (220 randomized trees over 34-d AAC + Phys7) and **HistGBDT** (180 boosted trees over 414-d DPC + Phys7).
3. **Track B — ESM-C 300M Per-Residue MCNN:** Frozen evolutionary sequence embeddings (`Synthyra/ESMplusplus_small`, `25 × 960`) fed into a 5-seed multi-window convolutional head (`w = 2, 9, 11, 25`) with max-pooling.
4. **Track C — ProstT5-3Di Per-Residue MCNN:** Frozen bilingual 3Di structural embeddings (`Rostlab/ProstT5` with `<AA2fold>`, `25 × 1,024`) fed into a dedicated 5-seed multi-window convolutional head (`w = 2, 9, 11, 25`).

All pretrained checkpoints and validation-locked calibration statistics (`α = 0.20`, `β = 0.25`, MCC threshold `θ = 1.31227`) are included directly in `checkpoints/`, allowing **out-of-the-box peptide prediction** without retraining.

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/s1129108/BepiGrooveMCNN_Hybrid.git
cd BepiGrooveMCNN_Hybrid
```

### 2. Create a Python environment and install dependencies
```bash
conda create -n bepigroove python=3.10 -y
conda activate bepigroove

# Install PyTorch (CUDA 12.1 example; see https://pytorch.org/ for your system/CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install remaining packages
pip install -r requirements.txt
```

> **Note on pretrained PLM weights:** On the first full Hybrid inference run, `predict.py` automatically downloads `Synthyra/ESMplusplus_small` (~600 MB) and `Rostlab/ProstT5` (~2.4 GB) from HuggingFace Hub and caches them locally. An NVIDIA GPU with ≥8 GB VRAM is recommended for fast PLM extraction, though CPU execution is also supported (`--device cpu`).

---

## Quick Start: Predict Linear B-Cell Epitopes for Your Peptides

### Option 1: Single peptide sequence (no parent protein required)
```bash
python predict.py --peptide RSDAPIDTCISE
```

### Option 2: Single peptide WITH full-length parent antigen sequence (Recommended)
Providing the parent antigen sequence enables **Track A1 (Groove MCNN)** to automatically extract the native **N17/C17 flanking scaffold** (34 aa), **N8/C8 boundary flank** (16 aa), and relative position (`rel_pos`):
```bash
python predict.py \
  --peptide RSDAPIDTCISE \
  --parent QDLPGNDNSTATLCLGHHAVPNGTLVKTITDDQIEVTNATELVQSSSTGKICNNPHRILDGIDCTLIDALLGDPHCDVFQNETWDLFVERSKAFSNCYPYDVPDYASLRSLVASSGTLEFITEGFTWTGVTQNGGSNACKRGPGSGFFSRLNWLTKSGSTYPVLNVTMPNNDNFDKLYIWGVHHPSTNQEQTSLYVQASGRVTVSTRRSQQTIIPNIGSRPWVRGLSSRISIYWTIVKPGDVLVINSNGNLIAPRGYFKMRTGKSSIMRSDAPIDTCISECITPNGSIPNDKPFQNVNKITYGACPKYVKQNTLKLATGMRNVPEKQT
```

You can also pass explicit N-terminal and C-terminal flanking sequences directly (`--n17` and `--c17`):
```bash
python predict.py --peptide RSDAPIDTCISE --n17 RGYFKMRTGKSSIM --c17 CITPNGSIPNDKPFQNV
```

### Option 3: Batch prediction from a CSV file
Prepare a CSV file containing a `sequence` column (and optional `id`, `parent_sequence`, `n17`, or `c17` columns — see [`data/examples/example_peptides.csv`](data/examples/example_peptides.csv)):
```bash
python predict.py \
  --input data/examples/example_peptides.csv \
  --output predictions.csv
```

### Option 4: Batch prediction from a FASTA file
```bash
python predict.py --fasta my_peptides.fasta --output predictions.csv
```

### Option 5: Fast biophysical-only mode (no PLM download required)
To run **Track A (Groove MCNN + Motif Trees)** alone on CPU/GPU without downloading ESM-C or ProstT5:
```bash
python predict.py --input data/examples/example_peptides.csv --biophysical-only
```

### Option 6: Python API usage
```python
from predict import BepiGrooveHybridPredictor

predictor = BepiGrooveHybridPredictor(device="cuda")  # or "cpu"
results = predictor.predict_batch([
    {"id": "pep1", "sequence": "RSDAPIDTCISE", "parent_sequence": "..."},
    {"id": "pep2", "sequence": "MKNNPIYSEGSL"},
])
print(results[["id", "sequence", "hybrid_score", "relative_prob", "prediction"]])
```

### Output columns explained
| Column | Description |
| :--- | :--- |
| `id`, `sequence`, `length` | Query peptide identifier, cleaned sequence (8–25 aa), and length |
| `parent_context_used` | `True` if native N17/C17 parent-antigen scaffold context was extracted |
| `track_a_score` | Validation-standardized Track A (Groove MCNN + Motif Trees) Z-score |
| `dual_plm_score` | Validation-standardized Dual-PLM (ESM-C 300M + ProstT5-3Di) Z-score |
| `hybrid_score` | Final validation-locked Hybrid Z-score (`0.20 × Track A + 0.80 × Dual-PLM`) |
| `relative_prob` | Sigmoid-calibrated confidence relative to the locked MCC cutoff (`σ(score − θ)`) |
| `threshold` | Validation-locked binary decision threshold (`θ = 1.31227`) |
| `prediction` / `binary_label` | Final classification (`Epitope` / `1` if `hybrid_score ≥ θ`, else `Non-Epitope` / `0`) |

---

## Benchmark Performance Summary

All models were trained strictly on the identical zero-leakage MMseqs2 cluster-disjoint training set (**Folds 0–5**, 26,837 peptides), tuned on **Validation Folds 6–7** (9,242 peptides), and evaluated with 2,000-replicate parent-protein-clustered bootstrap 95% confidence intervals:

| Evaluation Cohort | Method | Sn | Sp | Acc | Precision | F1 | MCC | AUROC (95% CI) | AUPRC (95% CI) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **Locked Independent Test N1** (n = 9,122) | **BepiGrooveMCNN-Hybrid** | 0.4844 | **0.9462** | **0.8974** | **0.5155** | **0.4995** | **0.4426** | **0.8360** [0.7298, 0.9098] | **0.4635** [0.2377, 0.5995] |
| **ELIXIR DOME-Purged** (n = 8,273) | **BepiGrooveMCNN-Hybrid** | 0.4874 | **0.9417** | **0.8893** | **0.5213** | **0.5038** | **0.4419** | **0.8302** [0.7194, 0.9066] | **0.4727** [0.2505, 0.6055] |
| **External Post-2024 IEDB** (n = 3,692) | **BepiGrooveMCNN-Hybrid** | 0.5555 | **0.7250** | 0.6059 | **0.8267** | 0.6645 | 0.2568 | **0.6816** [0.5422, 0.7725] | **0.8134** [0.7350, 0.8990] |

Full comparator tables (`BepiPred-3.0`, `EpitopeVec`, `BLMPred`, `iBCE-EL`), 5-PLM benchmarks, stepwise ablations, 5-seed stability, and N3-DM hard-negative controls are stored in [`results/`](results/).

---

## Reproducing Training & Benchmarks from Scratch

1. **Extract PLM embeddings** for the curated zero-leakage datasets (`./plm_cache/`):
   ```bash
   python scripts/extract_plm_cache.py --models esmc prostt5
   ```
2. **Train and evaluate** all tracks with validation-locked fusion and 2,000-replicate clustered bootstrap CIs:
   ```bash
   python scripts/train_and_evaluate.py
   ```

---

## Repository Structure

```text
BepiGrooveMCNN_Hybrid/
├── predict.py                          # Standalone CLI & Python API for peptide inference
├── src/
│   ├── model.py                        # Track A1 (Groove MCNN), Track A2 (Motif Trees), Tracks B/C (PLM MCNN)
│   └── plm_extractor.py                # On-the-fly ESM-C 300M & ProstT5-3Di embedding extractors
├── scripts/
│   ├── extract_plm_cache.py            # Batch 5-PLM embedding cache builder
│   └── train_and_evaluate.py           # Zero-leakage training & 8-metric benchmark evaluation
├── checkpoints/
│   ├── track_a1_groove_mcnn_3seed.pt   # Trained 3-seed Groove MCNN weights
│   ├── track_a2_motif_trees.joblib     # Trained ExtraTrees + HistGBDT motif prior
│   ├── track_b_esmc_mcnn_5seed.pt      # Trained 5-seed ESM-C 300M MCNN weights
│   ├── track_c_prostt5_mcnn_5seed.pt   # Trained 5-seed ProstT5-3Di MCNN weights
│   └── hybrid_calibration.json         # Validation-locked Z-score statistics & MCC threshold
├── data/
│   ├── primary_cluster_disjoint_corpus.csv       # 45,201 UniProt-mapped pre-2024 IEDB peptides (Folds 0–9 + DOME mask)
│   ├── external_post2024_iedb_std.csv            # 3,692 Post-2024 IEDB external temporal test peptides
│   ├── test_tier_N3DM_distribution_matched.csv   # 2,573 covariate-matched hard-negative sensitivity test (N3-DM)
│   ├── dataset_provenance_and_leakage_audit.json # Zero-leakage audit metadata
│   └── examples/example_peptides.csv             # Ready-to-run sample peptides (including PDB: 1QFU)
├── results/                            # Full CSV result tables reproducing Tables 3–5 & S1–S3
├── assets/                             # Biological significance (Figure 1) & Framework overview (Figure 2)
├── requirements.txt
└── LICENSE
```

---

## Citation

If you use **BepiGrooveMCNN-Hybrid** or our curated zero-leakage datasets in your research, please cite:

```bibtex
@article{Le2026BepiGrooveMCNN,
  title   = {BepiGrooveMCNN-Hybrid: A Leakage-Controlled Hybrid Multi-Window Convolutional and Dual Protein Language Model Framework for Linear B-Cell Epitope Prediction},
  author  = {Le, Van The and Nguyen, Dinh-Quy and Yuune, Juan Peter Timothy and Nguyen, Duc-Loc and Ou, Yu-Yen},
  year    = {2026},
  note    = {Yuan Ze University, Taiwan}
}
```
