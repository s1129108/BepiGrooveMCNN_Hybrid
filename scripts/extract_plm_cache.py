#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract per-residue (L_max = 25, float16) and masked mean-pooled (float32) embeddings
for all five benchmarked Protein Language Models (PLMs):
  1. ESM-C 300M    (Synthyra/ESMplusplus_small, 960-d)
  2. ProstT5-3Di   (Rostlab/ProstT5 with <AA2fold> prefix, 1,024-d)
  3. ESM-2 150M    (facebook/esm2_t30_150M_UR50D, 640-d)
  4. ProtBERT-BFD  (Rostlab/prot_bert_bfd, 1,024-d)
  5. ProtT5-XL     (Rostlab/prot_t5_xl_half_uniref50-enc, 1,024-d)

Outputs are saved into ./plm_cache/ for fast benchmark training and evaluation.

Usage:
  python scripts/extract_plm_cache.py --models esmc prostt5
  python scripts/extract_plm_cache.py --models all
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import List

import numpy as np
import pandas as pd
import torch
from numpy.lib.format import open_memmap
from transformers import AutoModel, AutoTokenizer, T5EncoderModel, T5Tokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.plm_extractor import _load_esmc_model, sanitize_plm_sequence  # noqa: E402

DATA_DIR = os.path.join(REPO_ROOT, "data")
EMB_DIR = os.path.join(REPO_ROOT, "plm_cache")
L_MAX = 25


def collect_unique_sequences() -> List[str]:
    """Gather all unique peptide sequences across primary and external benchmark CSVs."""
    seqs = set()
    for fname in (
        "primary_cluster_disjoint_corpus.csv",
        "external_post2024_iedb_std.csv",
        "test_tier_N3DM_distribution_matched.csv",
    ):
        fpath = os.path.join(DATA_DIR, fname)
        if os.path.exists(fpath):
            df = pd.read_csv(fpath, usecols=["sequence"], low_memory=False)
            seqs.update(df["sequence"].dropna().astype(str).tolist())
    return sorted(s for s in seqs if len(s) >= 5)


@torch.no_grad()
def extract_single_plm(
    model_key: str,
    seqs: List[str],
    device: torch.device,
    batch_size: int = 256,
    local_only: bool = False,
) -> None:
    """Extract per-residue (N, 25, D) and mean-pooled (N, D) arrays for one PLM."""
    res_path = os.path.join(EMB_DIR, f"{model_key}_per_res_L25.npy")
    mean_path = os.path.join(EMB_DIR, f"{model_key}_mean.npy")
    if os.path.exists(res_path) and os.path.exists(mean_path):
        print(f"[{model_key}] Cache already exists; skipping.", flush=True)
        return

    t0 = time.time()
    n_seq = len(seqs)

    # Load tokenizer and frozen encoder backbone
    if model_key == "esmc":
        tok, mdl = _load_esmc_model(device=device, local_files_only=local_only)
        dim = 960
        offset = 1
        fmt_fn = lambda s: sanitize_plm_sequence(s)
    elif model_key == "prostt5":
        tok = T5Tokenizer.from_pretrained("Rostlab/ProstT5", do_lower_case=False, local_files_only=local_only)
        mdl = T5EncoderModel.from_pretrained("Rostlab/ProstT5", local_files_only=local_only).to(device).eval()
        if device.type == "cuda":
            mdl = mdl.half()
        dim = 1024
        offset = 1
        fmt_fn = lambda s: "<AA2fold> " + " ".join(list(sanitize_plm_sequence(s)))
    elif model_key == "esm2":
        tok = AutoTokenizer.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=local_only)
        mdl = AutoModel.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=local_only).to(device).eval()
        if device.type == "cuda":
            mdl = mdl.half()
        dim = 640
        offset = 1
        fmt_fn = lambda s: sanitize_plm_sequence(s)
    elif model_key == "protbert":
        tok = AutoTokenizer.from_pretrained("Rostlab/prot_bert_bfd", do_lower_case=False, local_files_only=local_only)
        mdl = AutoModel.from_pretrained("Rostlab/prot_bert_bfd", local_files_only=local_only).to(device).eval()
        if device.type == "cuda":
            mdl = mdl.half()
        dim = 1024
        offset = 1
        fmt_fn = lambda s: " ".join(list(sanitize_plm_sequence(s)))
    elif model_key == "prott5":
        tok = T5Tokenizer.from_pretrained(
            "Rostlab/prot_t5_xl_half_uniref50-enc", do_lower_case=False, local_files_only=local_only
        )
        mdl = (
            T5EncoderModel.from_pretrained("Rostlab/prot_t5_xl_half_uniref50-enc", local_files_only=local_only)
            .to(device)
            .eval()
        )
        if device.type == "cuda":
            mdl = mdl.half()
        dim = 1024
        offset = 0
        fmt_fn = lambda s: " ".join(list(sanitize_plm_sequence(s)))
    else:
        raise ValueError(f"Unsupported model key: {model_key}")

    mm = open_memmap(res_path + ".tmp", mode="w+", dtype=np.float16, shape=(n_seq, L_MAX, dim))
    mean_arr = np.zeros((n_seq, dim), dtype=np.float32)

    # Length-sorted batching minimizes padding waste
    order = sorted(range(n_seq), key=lambda i: len(seqs[i]), reverse=True)
    for start in range(0, n_seq, batch_size):
        batch_idx = order[start : start + batch_size]
        raw_strs = [sanitize_plm_sequence(seqs[i]) for i in batch_idx]
        formatted = [fmt_fn(s) for s in raw_strs]
        enc = tok(formatted, add_special_tokens=True, padding="longest", return_tensors="pt")
        hidden = (
            mdl(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
            )
            .last_hidden_state.float()
            .cpu()
            .numpy()
        )
        for bi, orig_idx in enumerate(batch_idx):
            length = len(raw_strs[bi])
            emb = hidden[bi, offset : offset + length, :]
            mean_arr[orig_idx] = emb.mean(axis=0)
            used_len = min(length, L_MAX)
            buf = np.zeros((L_MAX, dim), dtype=np.float16)
            buf[:used_len] = emb[:used_len].astype(np.float16)
            mm[orig_idx] = buf

        if (start // batch_size) % 25 == 0:
            print(f"  [{model_key}] {min(start + batch_size, n_seq):,}/{n_seq:,} ({time.time() - t0:.1f}s)", flush=True)

    mm.flush()
    del mm, mdl, tok
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    os.replace(res_path + ".tmp", res_path)
    np.save(mean_path, mean_arr)
    print(f"[{model_key}] Completed in {time.time() - t0:.1f}s (dim={dim}).", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract PLM embedding cache for benchmark reproduction.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["esmc", "prostt5"],
        choices=["esmc", "prostt5", "esm2", "protbert", "prott5", "all"],
        help="PLMs to extract (default: esmc prostt5 for Dual-PLM / Hybrid).",
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Extraction batch size.")
    parser.add_argument("--local-only", action="store_true", help="Load HuggingFace weights from local cache only.")
    args = parser.parse_args()

    os.makedirs(EMB_DIR, exist_ok=True)
    seqs = collect_unique_sequences()
    with open(os.path.join(EMB_DIR, "unique_sequences.json"), "w", encoding="utf-8") as fh:
        json.dump(seqs, fh)
    print(f"Collected {len(seqs):,} unique benchmark peptide sequences.", flush=True)

    targets = ["esmc", "prostt5", "esm2", "protbert", "prott5"] if "all" in args.models else args.models
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for mk in targets:
        extract_single_plm(mk, seqs, device=device, batch_size=args.batch_size, local_only=args.local_only)


if __name__ == "__main__":
    main()
