#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
On-the-fly Protein Language Model (PLM) per-residue embedding extractors for
BepiGrooveMCNN-Hybrid inference:
  - Track B: ESM-C 300M (Synthyra/ESMplusplus_small, 960-d per residue)
  - Track C: ProstT5-3Di (Rostlab/ProstT5 with <AA2fold> prefix, 1,024-d per residue)

Models are downloaded automatically from HuggingFace Hub on first run and reused
from the local HuggingFace cache thereafter.
"""
from __future__ import annotations

import gc
import os
import re
import sys
import types
from typing import List

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, T5EncoderModel, T5Tokenizer

L_MAX = 25


def sanitize_plm_sequence(seq: str) -> str:
    """Replace rare/ambiguous amino acid codes (U, Z, O, B) with X for PLM tokenization."""
    return re.sub(r"[UZOB]", "X", str(seq).strip().upper())


ESMC_HF_ID = "Synthyra/ESMplusplus_small"
ESMC_COMPAT_REV = "2e034892424a"


def _load_esmc_model(device: torch.device, local_files_only: bool = False):
    """Load Synthyra/ESMplusplus_small cleanly across Python 3.9+ and Transformers versions."""
    # Path 1: Direct AutoModel load (works on Python 3.10+ where mdl.tokenizer is bundled)
    try:
        mdl = AutoModel.from_pretrained(
            ESMC_HF_ID,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        tok = mdl.tokenizer
    except Exception:
        # Path 2: Python 3.9 fallback using pinned revision with PEP 604 future annotations
        from huggingface_hub import snapshot_download

        try:
            snap = snapshot_download(ESMC_HF_ID, revision=ESMC_COMPAT_REV, local_files_only=local_files_only)
        except Exception:
            snap = snapshot_download(ESMC_HF_ID, local_files_only=local_files_only)
        src_p = os.path.join(snap, "modeling_esm_plusplus.py")
        with open(src_p, "r", encoding="utf-8") as fh:
            code_txt = "from __future__ import annotations\n" + fh.read()
        mod = types.ModuleType("esmc_compat_module")
        sys.modules["esmc_compat_module"] = mod
        exec(compile(code_txt, src_p, "exec"), mod.__dict__)
        mdl = mod.ESMplusplusModel.from_pretrained(snap, local_files_only=local_files_only)
        tok = mdl.tokenizer

    mdl = mdl.to(device).eval()
    if device.type == "cuda":
        mdl = mdl.half()
    return tok, mdl


@torch.no_grad()
def extract_esmc_embeddings(
    sequences: List[str],
    device: torch.device,
    batch_size: int = 128,
    local_files_only: bool = False,
) -> np.ndarray:
    """Extract zero-padded per-residue ESM-C 300M embeddings of shape (N, 25, 960)."""
    n_seq = len(sequences)
    out_arr = np.zeros((n_seq, L_MAX, 960), dtype=np.float16)
    tok, mdl = _load_esmc_model(device=device, local_files_only=local_files_only)

    for start in range(0, n_seq, batch_size):
        batch = [sanitize_plm_sequence(s)[:L_MAX] for s in sequences[start : start + batch_size]]
        enc = tok(batch, add_special_tokens=True, padding="longest", return_tensors="pt")
        hidden = (
            mdl(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
            )
            .last_hidden_state.float()
            .cpu()
            .numpy()
        )
        for bi, seq in enumerate(batch):
            length = min(len(seq), L_MAX)
            # Token index 0 is <cls>, residues span indices [1 : 1 + length]
            out_arr[start + bi, :length, :] = hidden[bi, 1 : 1 + length, :].astype(np.float16)

    del mdl, tok
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return out_arr


@torch.no_grad()
def extract_prostt5_embeddings(
    sequences: List[str],
    device: torch.device,
    batch_size: int = 128,
    local_files_only: bool = False,
) -> np.ndarray:
    """Extract zero-padded per-residue ProstT5-3Di (<AA2fold>) embeddings of shape (N, 25, 1024)."""
    n_seq = len(sequences)
    out_arr = np.zeros((n_seq, L_MAX, 1024), dtype=np.float16)

    tok = T5Tokenizer.from_pretrained(
        "Rostlab/ProstT5", do_lower_case=False, local_files_only=local_files_only
    )
    mdl = T5EncoderModel.from_pretrained(
        "Rostlab/ProstT5", local_files_only=local_files_only
    ).to(device).eval()
    if device.type == "cuda":
        mdl = mdl.half()

    for start in range(0, n_seq, batch_size):
        batch = [sanitize_plm_sequence(s)[:L_MAX] for s in sequences[start : start + batch_size]]
        # Prefix with <AA2fold> and space-separate amino acids as required by ProstT5
        formatted = ["<AA2fold> " + " ".join(list(s)) for s in batch]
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
        for bi, seq in enumerate(batch):
            length = min(len(seq), L_MAX)
            # Token index 0 is <AA2fold>, residues span indices [1 : 1 + length]
            out_arr[start + bi, :length, :] = hidden[bi, 1 : 1 + length, :].astype(np.float16)

    del mdl, tok
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return out_arr
