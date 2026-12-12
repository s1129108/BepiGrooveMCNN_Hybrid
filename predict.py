#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone Inference CLI & Python API for BepiGrooveMCNN-Hybrid.

Predicts linear B-cell epitope scores and binary calls (Epitope vs. Non-Epitope)
for candidate peptide sequences (8-25 amino acids) using the full 4-track
BepiGrooveMCNN-Hybrid framework:
  - Track A1: Groove MCNN (3-seed biophysical + parent scaffold + Pairformer + Gate)
  - Track A2: Motif Trees (ExtraTrees + HistGBDT peptide motif prior)
  - Track B : ESM-C 300M Per-Residue MCNN (5-seed evolutionary sequence PLM)
  - Track C : ProstT5-3Di Per-Residue MCNN (5-seed bilingual structural PLM)

Usage examples:
  1. Single peptide (sequence-only):
     python predict.py --peptide RSDAPIDTCISE

  2. Single peptide with parent antigen context (recommended when parent sequence is known):
     python predict.py --peptide RSDAPIDTCISE --parent <FULL_PARENT_ANTIGEN_SEQUENCE>

  3. Batch CSV prediction (columns: sequence, optional parent_sequence or n17/c17):
     python predict.py --input data/examples/example_peptides.csv --output predictions.csv

  4. Batch FASTA prediction:
     python predict.py --fasta my_peptides.fasta --output predictions.csv

  5. Fast biophysical-only mode (Track A only, no PLM download required):
     python predict.py --peptide RSDAPIDTCISE --biophysical-only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.model import (  # noqa: E402
    BepiGrooveMCNNv5,
    IBCEELEnsemble,
    IsolatedPLMPerResMCNN,
    MAX_PEP_LEN,
    PAD_IDX,
    clean_peptide,
    encode_seq_fixed,
    extract_parent_context,
    z_apply,
)
from src.plm_extractor import (  # noqa: E402
    extract_esmc_embeddings,
    extract_prostt5_embeddings,
)


def parse_fasta(fasta_path: str) -> List[Tuple[str, str]]:
    """Parse a standard FASTA file into (header_id, sequence) pairs."""
    records: List[Tuple[str, str]] = []
    cur_id: Optional[str] = None
    cur_seq: List[str] = []
    with open(fasta_path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    records.append((cur_id, clean_peptide("".join(cur_seq))))
                cur_id = line[1:].strip().split()[0]
                cur_seq = []
            else:
                cur_seq.append(line)
        if cur_id is not None:
            records.append((cur_id, clean_peptide("".join(cur_seq))))
    return records


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic transform mapping Z-scores to (0, 1)."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class BepiGrooveHybridPredictor:
    """High-level inference wrapper for BepiGrooveMCNN-Hybrid."""

    def __init__(
        self,
        checkpoint_dir: Optional[str] = None,
        device: Optional[str] = None,
        biophysical_only: bool = False,
        local_plm_only: bool = False,
    ) -> None:
        self.ckpt_dir = checkpoint_dir or os.path.join(REPO_ROOT, "checkpoints")
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.biophysical_only = biophysical_only
        self.local_plm_only = local_plm_only

        # Load validation-locked Z-score statistics and MCC threshold
        calib_path = os.path.join(self.ckpt_dir, "hybrid_calibration.json")
        with open(calib_path, "r", encoding="utf-8") as fh:
            self.calib = json.load(fh)

        # Load Track A1: 3-seed Groove MCNN ensemble
        a1_path = os.path.join(self.ckpt_dir, "track_a1_groove_mcnn_3seed.pt")
        a1_blob = torch.load(a1_path, map_location="cpu", weights_only=False)
        self.track_a1_models: List[BepiGrooveMCNNv5] = []
        for sd in a1_blob["state_dicts"]:
            model = BepiGrooveMCNNv5(
                kernels=[2, 6, 12, 24, 32],
                n_filters=44,
                scaf_mode="unavg_scaf34",
                use_se=True,
                use_pairformer=True,
                use_gate=True,
            )
            model.load_state_dict(sd, strict=True)
            self.track_a1_models.append(model.to(self.device).eval())

        # Load Track A2: Parallel Motif Trees (with automatic refit fallback across sklearn versions)
        self.track_a2 = self._load_or_fit_track_a2()

        # Load Track B (ESM-C 5-seed MCNN) & Track C (ProstT5-3Di 5-seed MCNN)
        self.track_b_models: List[IsolatedPLMPerResMCNN] = []
        self.track_c_models: List[IsolatedPLMPerResMCNN] = []
        if not self.biophysical_only:
            b_blob = torch.load(
                os.path.join(self.ckpt_dir, "track_b_esmc_mcnn_5seed.pt"),
                map_location="cpu",
                weights_only=False,
            )
            for sd in b_blob["state_dicts"]:
                m = IsolatedPLMPerResMCNN(in_dim=960)
                m.load_state_dict(sd, strict=True)
                self.track_b_models.append(m.to(self.device).eval())

            c_blob = torch.load(
                os.path.join(self.ckpt_dir, "track_c_prostt5_mcnn_5seed.pt"),
                map_location="cpu",
                weights_only=False,
            )
            for sd in c_blob["state_dicts"]:
                m = IsolatedPLMPerResMCNN(in_dim=1024)
                m.load_state_dict(sd, strict=True)
                self.track_c_models.append(m.to(self.device).eval())

    def _load_or_fit_track_a2(self) -> IBCEELEnsemble:
        """Load pre-fitted Track A2 tree ensemble, or refit from the training CSV if needed."""
        a2_path = os.path.join(self.ckpt_dir, "track_a2_motif_trees.joblib")
        if os.path.exists(a2_path):
            try:
                obj = joblib.load(a2_path)
                if isinstance(obj, dict) and "et" in obj and "gb" in obj:
                    ens = IBCEELEnsemble(seed=42)
                    ens.et = obj["et"]
                    ens.gb = obj["gb"]
                    return ens
                return obj
            except Exception as exc:
                print(
                    f"[INFO] Could not load serialized Track A2 ({exc}); "
                    "re-fitting on Folds 0-5 training split...",
                    flush=True,
                )
        train_csv = os.path.join(REPO_ROOT, "data", "primary_cluster_disjoint_corpus.csv")
        if not os.path.exists(train_csv):
            raise FileNotFoundError(
                f"Neither {a2_path} nor {train_csv} found to initialize Track A2."
            )
        df = pd.read_csv(train_csv, usecols=["sequence", "label", "fold"], low_memory=False)
        df_tr = df[df["fold"] <= 5]
        return IBCEELEnsemble(seed=42).fit(
            df_tr["sequence"].astype(str).tolist(),
            df_tr["label"].to_numpy(dtype=int),
        )

    @torch.no_grad()
    def predict_batch(
        self,
        records: List[Dict[str, Optional[str]]],
        batch_size: int = 256,
        threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """Predict linear B-cell epitope scores for a list of peptide dictionaries.

        Each dictionary must contain 'sequence' and may optionally contain:
          - 'id'             : identifier string
          - 'parent_sequence': full-length parent antigen sequence (for automatic N17/C17 extraction)
          - 'n17', 'c17'     : explicit N-terminal / C-terminal 17-aa flanking stems
          - 'scaf34', 'flank16', 'rel_pos': pre-extracted scaffold columns (as in benchmark CSVs)
        """
        n_items = len(records)
        ids: List[str] = []
        seqs: List[str] = []
        pep_idx = np.full((n_items, MAX_PEP_LEN), PAD_IDX, dtype=np.int64)
        pep_len = np.zeros(n_items, dtype=np.int64)
        scaf34_idx = np.full((n_items, 34), PAD_IDX, dtype=np.int64)
        flank16_idx = np.full((n_items, 16), PAD_IDX, dtype=np.int64)
        rel_pos = np.full(n_items, 0.5, dtype=np.float32)
        has_context = np.zeros(n_items, dtype=bool)

        for i, rec in enumerate(records):
            seq = clean_peptide(rec["sequence"])
            if len(seq) < 8:
                raise ValueError(
                    f"Peptide #{i + 1} ('{seq}') is shorter than 8 residues; "
                    "BepiGrooveMCNN-Hybrid supports 8-25 aa linear peptides."
                )
            if len(seq) > MAX_PEP_LEN:
                print(
                    f"[WARN] Peptide #{i + 1} has length {len(seq)} > {MAX_PEP_LEN}; "
                    f"truncating to first {MAX_PEP_LEN} residues for window scoring.",
                    flush=True,
                )
                seq = seq[:MAX_PEP_LEN]

            ids.append(str(rec.get("id") or f"pep_{i + 1}"))
            seqs.append(seq)

            if rec.get("scaf34") is not None and str(rec.get("scaf34")).strip():
                scaf34 = str(rec["scaf34"]).strip().upper()
                flank16 = str(rec.get("flank16") or (scaf34[9:17] + scaf34[17:25])).strip().upper()
                rp = float(rec["rel_pos"]) if rec.get("rel_pos") is not None else 0.5
            else:
                scaf34, flank16, rp = extract_parent_context(
                    peptide=seq,
                    parent_seq=rec.get("parent_sequence"),
                    n17=rec.get("n17"),
                    c17=rec.get("c17"),
                )

            pep_idx[i], pep_len[i] = encode_seq_fixed(seq, MAX_PEP_LEN)
            scaf34_idx[i], _ = encode_seq_fixed(scaf34, 34)
            flank16_idx[i], _ = encode_seq_fixed(flank16, 16)
            rel_pos[i] = rp
            has_context[i] = any(c != "X" for c in scaf34)

        t_pep = torch.tensor(pep_idx, dtype=torch.long)
        t_len = torch.tensor(pep_len, dtype=torch.long)
        t_scaf = torch.tensor(scaf34_idx, dtype=torch.long)
        t_flank = torch.tensor(flank16_idx, dtype=torch.long)
        t_rp = torch.tensor(rel_pos, dtype=torch.float32)

        # ---- Track A1: Groove MCNN (3-seed mean logit) ----
        a1_preds_all = []
        for m in self.track_a1_models:
            preds = np.zeros(n_items, dtype=np.float32)
            for s in range(0, n_items, batch_size):
                e = min(s + batch_size, n_items)
                out = m(
                    t_pep[s:e].to(self.device),
                    t_len[s:e].to(self.device),
                    t_scaf[s:e].to(self.device),
                    t_flank[s:e].to(self.device),
                    t_rp[s:e].to(self.device),
                )
                preds[s:e] = out.detach().cpu().numpy()
            a1_preds_all.append(preds)
        raw_a1 = np.mean(a1_preds_all, axis=0)

        # ---- Track A2: Motif Trees (ExtraTrees + HistGBDT mean logit) ----
        raw_a2 = self.track_a2.predict_logits(seqs)

        # ---- Stage 1 Merge: Track A (Biophysical + Motif Z-score) ----
        zs = self.calib["z_stats"]
        beta = float(self.calib["beta_track_a"])
        z_a1 = z_apply(raw_a1, (zs["track_a1_groove_mcnn"]["mean"], zs["track_a1_groove_mcnn"]["std"]))
        z_a2 = z_apply(raw_a2, (zs["track_a2_motif_trees"]["mean"], zs["track_a2_motif_trees"]["std"]))
        score_track_a = beta * z_a1 + (1.0 - beta) * z_a2

        if self.biophysical_only:
            cutoff = float(threshold if threshold is not None else self.calib["threshold_track_a_mcc"])
            pred_label = (score_track_a >= cutoff).astype(int)
            return pd.DataFrame(
                {
                    "id": ids,
                    "sequence": seqs,
                    "length": pep_len,
                    "parent_context_used": has_context,
                    "track_a_score": np.round(score_track_a, 5),
                    "hybrid_score": np.round(score_track_a, 5),
                    "relative_prob": np.round(sigmoid(score_track_a - cutoff), 4),
                    "threshold": round(cutoff, 5),
                    "prediction": np.where(pred_label == 1, "Epitope", "Non-Epitope"),
                    "binary_label": pred_label,
                }
            )

        # ---- Track B: ESM-C 300M (5-seed Per-Residue MCNN) ----
        print(f"[Track B] Extracting ESM-C 300M embeddings for {n_items} peptide(s)...", flush=True)
        esmc_emb = extract_esmc_embeddings(
            seqs, device=self.device, batch_size=min(batch_size, 128), local_files_only=self.local_plm_only
        )
        t_esmc = torch.tensor(esmc_emb, dtype=torch.float16)
        b_preds_all = []
        for m in self.track_b_models:
            preds = np.zeros(n_items, dtype=np.float32)
            for s in range(0, n_items, batch_size):
                e = min(s + batch_size, n_items)
                preds[s:e] = m(t_esmc[s:e].to(self.device), t_len[s:e].to(self.device)).cpu().numpy()
            b_preds_all.append(preds)
        raw_b = np.mean(b_preds_all, axis=0)

        # ---- Track C: ProstT5-3Di (5-seed Per-Residue MCNN) ----
        print(f"[Track C] Extracting ProstT5-3Di embeddings for {n_items} peptide(s)...", flush=True)
        prost_emb = extract_prostt5_embeddings(
            seqs, device=self.device, batch_size=min(batch_size, 128), local_files_only=self.local_plm_only
        )
        t_prost = torch.tensor(prost_emb, dtype=torch.float16)
        c_preds_all = []
        for m in self.track_c_models:
            preds = np.zeros(n_items, dtype=np.float32)
            for s in range(0, n_items, batch_size):
                e = min(s + batch_size, n_items)
                preds[s:e] = m(t_prost[s:e].to(self.device), t_len[s:e].to(self.device)).cpu().numpy()
            c_preds_all.append(preds)
        raw_c = np.mean(c_preds_all, axis=0)

        # ---- Stage 1 Merge: Dual-PLM Z-score ----
        z_b = z_apply(raw_b, (zs["track_b_esmc_mcnn"]["mean"], zs["track_b_esmc_mcnn"]["std"]))
        z_c = z_apply(raw_c, (zs["track_c_prostt5_mcnn"]["mean"], zs["track_c_prostt5_mcnn"]["std"]))
        score_dual_plm = 0.5 * z_b + 0.5 * z_c

        # ---- Stage 2 Merge: Validation-Locked Hybrid Fusion (alpha = 0.20) ----
        alpha = float(self.calib["alpha_hybrid"])
        z_track_a = z_apply(score_track_a, (zs["track_a_merged"]["mean"], zs["track_a_merged"]["std"]))
        z_dual = z_apply(score_dual_plm, (zs["dual_plm_merged"]["mean"], zs["dual_plm_merged"]["std"]))
        hybrid_score = alpha * z_track_a + (1.0 - alpha) * z_dual

        cutoff = float(threshold if threshold is not None else self.calib["threshold_hybrid_mcc"])
        pred_label = (hybrid_score >= cutoff).astype(int)

        return pd.DataFrame(
            {
                "id": ids,
                "sequence": seqs,
                "length": pep_len,
                "parent_context_used": has_context,
                "track_a_score": np.round(z_track_a, 5),
                "dual_plm_score": np.round(z_dual, 5),
                "hybrid_score": np.round(hybrid_score, 5),
                "relative_prob": np.round(sigmoid(hybrid_score - cutoff), 4),
                "threshold": round(cutoff, 5),
                "prediction": np.where(pred_label == 1, "Epitope", "Non-Epitope"),
                "binary_label": pred_label,
            }
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict linear B-cell epitopes using BepiGrooveMCNN-Hybrid."
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--peptide",
        type=str,
        help="Single candidate peptide sequence (8-25 aa), e.g., RSDAPIDTCISE.",
    )
    src_group.add_argument(
        "--input",
        type=str,
        help="Input CSV file with column 'sequence' (and optional 'parent_sequence', 'n17', 'c17', or 'scaf34').",
    )
    src_group.add_argument(
        "--fasta",
        type=str,
        help="Input FASTA file containing candidate peptide sequences (8-25 aa).",
    )
    parser.add_argument(
        "--parent",
        type=str,
        default=None,
        help="Optional full-length parent antigen sequence (used with --peptide to extract N17/C17 stems).",
    )
    parser.add_argument(
        "--n17",
        type=str,
        default=None,
        help="Optional N-terminal 17-aa flanking sequence (used with --peptide).",
    )
    parser.add_argument(
        "--c17",
        type=str,
        default=None,
        help="Optional C-terminal 17-aa flanking sequence (used with --peptide).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output CSV path to save prediction results.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Computation device (defaults to CUDA if available, else CPU).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Inference batch size (default: 256).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override the validation-locked MCC decision threshold (default: 1.31227).",
    )
    parser.add_argument(
        "--biophysical-only",
        action="store_true",
        help="Run Track A (Groove MCNN + Motif Trees) only, skipping ESM-C and ProstT5 extraction.",
    )
    parser.add_argument(
        "--local-plm-only",
        action="store_true",
        help="Load ESM-C and ProstT5 strictly from the local HuggingFace cache (offline mode).",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    records: List[Dict[str, Optional[str]]] = []

    if args.peptide:
        records.append(
            {
                "id": "query_1",
                "sequence": args.peptide,
                "parent_sequence": args.parent,
                "n17": args.n17,
                "c17": args.c17,
            }
        )
    elif args.fasta:
        for hdr, seq in parse_fasta(args.fasta):
            records.append({"id": hdr, "sequence": seq})
    elif args.input:
        df_in = pd.read_csv(args.input)
        if "sequence" not in df_in.columns:
            raise ValueError("Input CSV must contain a 'sequence' column.")
        for idx, row in df_in.iterrows():
            rec: Dict[str, Optional[str]] = {
                "id": str(row["id"]) if "id" in df_in.columns and pd.notna(row["id"]) else f"pep_{idx + 1}",
                "sequence": str(row["sequence"]),
            }
            for col in ("parent_sequence", "n17", "c17", "scaf34", "flank16", "rel_pos"):
                if col in df_in.columns and pd.notna(row[col]):
                    rec[col] = row[col]
            records.append(rec)

    predictor = BepiGrooveHybridPredictor(
        device=args.device,
        biophysical_only=args.biophysical_only,
        local_plm_only=args.local_plm_only,
    )
    df_out = predictor.predict_batch(records, batch_size=args.batch_size, threshold=args.threshold)

    print("\n=== BepiGrooveMCNN-Hybrid Predictions ===")
    print(df_out.to_string(index=False))

    if args.output:
        out_dir = os.path.dirname(os.path.abspath(args.output))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        df_out.to_csv(args.output, index=False)
        print(f"\nSaved predictions to {args.output}")


if __name__ == "__main__":
    main()
