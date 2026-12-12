#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Core neural and ensemble model definitions for BepiGrooveMCNN-Hybrid.

Architecture summary (four parallel tracks with two-stage validation-locked Z-score fusion):
  - Track A1 (BepiGrooveMCNNv5 / Groove MCNN): Multi-scale register screening,
    identity-invariant 34-residue biophysical parent-antigen scaffold (N17 + C17),
    cross-boundary multi-window 1D convolutions, squeeze-and-excitation (SE),
    core-flank pair attention (Pairformer), Soft-MIL pooling, and isolated N8/C8 surface gate.
  - Track A2 (IBCEELEnsemble / Motif Trees): Parallel peptide-only tree ensemble
    combining ExtraTrees (34-d AAC + Phys7) and HistGBDT (414-d DPC + Phys7).
  - Track B (IsolatedPLMPerResMCNN, 960-d): Dedicated 5-seed per-residue MCNN over ESM-C 300M.
  - Track C (IsolatedPLMPerResMCNN, 1024-d): Dedicated 5-seed per-residue MCNN over ProstT5-3Di.

Authors:
  Yu-Yen Ou Lab, Department of Computer Science and Engineering &
  Graduate Program in Biomedical Informatics, Yuan Ze University, Taiwan.
"""
from __future__ import annotations

import math
import re
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

# Standard 20 amino acids plus padding and separator tokens
AA_LIST = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_LIST)}
PAD_IDX = 20
SEP_IDX = 21

# Fixed sequence geometry constants
MAX_PEP_LEN = 25
CORE_LEN = 9
NUM_REGISTERS = MAX_PEP_LEN - CORE_LEN + 1  # 17 sliding 9-mer registers across L_max = 25

# Structural zone indices along the 34-aa parent scaffold (N17 = 0..16, C17 = 17..33)
ZONE_N_HINGE = [12, 13, 14, 15, 16]
ZONE_C_HINGE = [17, 18, 19, 20, 21]
ZONE_PROX_STEM = [8, 9, 10, 11, 22, 23, 24, 25]
ZONE_DIST_N = [0, 1, 2, 3, 4, 5, 6, 7]
ZONE_DIST_C = [26, 27, 28, 29, 30, 31, 32, 33]

# Seven physicochemical amino-acid scales:
# [0: Parker hydrophilicity, 1: Kyte-Doolittle hydropathy, 2: net charge,
#  3: Chou-Fasman beta-turn, 4: Karplus-Schulz chain flexibility,
#  5: side-chain volume, 6: aromaticity]
_AA_BIOPHYS_7 = {
    "A": [2.1, 1.8, 0.0, 0.66, 0.984, 88.6, 0.0],
    "C": [1.4, 2.5, 0.0, 1.19, 0.906, 108.5, 0.0],
    "D": [10.0, -3.5, -1.0, 1.46, 1.068, 111.1, 0.0],
    "E": [7.8, -3.5, -1.0, 0.74, 1.094, 138.4, 0.0],
    "F": [-9.2, 2.8, 0.0, 0.60, 0.915, 189.9, 1.0],
    "G": [5.7, -0.4, 0.0, 1.56, 1.031, 60.1, 0.0],
    "H": [2.1, -3.2, 0.5, 0.95, 0.950, 153.2, 1.0],
    "I": [-8.0, 4.5, 0.0, 0.47, 0.927, 166.7, 0.0],
    "K": [5.7, -3.9, 1.0, 1.01, 1.102, 168.6, 0.0],
    "L": [-9.2, 3.8, 0.0, 0.59, 0.935, 166.7, 0.0],
    "M": [-4.2, 1.9, 0.0, 0.60, 0.952, 162.9, 0.0],
    "N": [7.0, -3.5, 0.0, 1.56, 1.048, 114.1, 0.0],
    "P": [2.1, -1.6, 0.0, 1.52, 1.049, 112.7, 0.0],
    "Q": [6.0, -3.5, 0.0, 0.98, 1.037, 143.8, 0.0],
    "R": [4.2, -4.5, 1.0, 0.95, 1.008, 173.4, 0.0],
    "S": [6.5, -0.8, 0.0, 1.43, 1.046, 89.0, 0.0],
    "T": [5.2, -0.7, 0.0, 0.96, 0.997, 116.1, 0.0],
    "V": [-3.7, 4.2, 0.0, 0.50, 0.931, 140.0, 0.0],
    "W": [-10.0, -0.9, 0.0, 0.96, 0.904, 227.8, 1.0],
    "Y": [-1.9, -1.3, 0.0, 1.14, 0.929, 193.6, 1.0],
}

# Standard BLOSUM62 evolutionary substitution matrix (rows ordered by AA_LIST)
_BLOSUM62_ROWS = [
    [4, 0, -2, -1, -2, 0, -2, -1, -1, -1, -1, -2, -1, -1, -1, 1, 0, 0, -3, -2],
    [0, 9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2],
    [-2, -3, 6, 2, -3, -1, -1, -3, -1, -4, -3, 1, -1, 0, -2, 0, -1, -3, -4, -3],
    [-1, -4, 2, 5, -3, -2, 0, -3, 1, -3, -2, 0, -1, 2, 0, 0, -1, -2, -3, -2],
    [-2, -2, -3, -3, 6, -3, -1, 0, -3, 0, 0, -3, -4, -3, -3, -2, -2, -1, 1, 3],
    [0, -3, -1, -2, -3, 6, -2, -4, -2, -4, -3, 0, -2, -2, -2, 0, -2, -3, -2, -3],
    [-2, -3, -1, 0, -1, -2, 8, -3, -1, -3, -2, 1, -2, 0, 0, -1, -2, -3, -2, 2],
    [-1, -1, -3, -3, 0, -4, -3, 4, -3, 2, 1, -3, -3, -3, -3, -2, -1, 3, -3, -1],
    [-1, -3, -1, 1, -3, -2, -1, -3, 5, -2, -1, 0, -1, 1, 2, 0, -1, -2, -3, -2],
    [-1, -1, -4, -3, 0, -4, -3, 2, -2, 4, 2, -3, -3, -2, -2, -2, -1, 1, -2, -1],
    [-1, -1, -3, -2, 0, -3, -2, 1, -1, 2, 5, -2, -2, 0, -1, -1, -1, 1, -1, -1],
    [-2, -3, 1, 0, -3, 0, 1, -3, 0, -3, -2, 6, -2, 0, 0, 1, 0, -3, -4, -2],
    [-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2, 7, -1, -2, -1, -1, -2, -4, -3],
    [-1, -3, 0, 2, -3, -2, 0, -3, 1, -2, 0, 0, -1, 5, 1, 0, -1, -2, -2, -1],
    [-1, -3, -2, 0, -3, -2, 0, -3, 2, -2, -1, 0, -2, 1, 5, -1, -1, -3, -3, -2],
    [1, -1, 0, 0, -2, 0, -1, -2, 0, -2, -1, 1, -1, 0, -1, 4, 1, -2, -3, -2],
    [0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1, 0, -1, -1, -1, 1, 5, 0, -2, -2],
    [0, -1, -3, -2, -1, -3, -3, 3, -2, 1, 1, -3, -2, -2, -3, -2, 0, 4, -3, -1],
    [-3, -2, -4, -3, 1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11, 2],
    [-2, -2, -3, -2, 3, -3, 2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1, 2, 7],
]


def clean_peptide(seq: str) -> str:
    """Normalize an input amino-acid string to uppercase letters."""
    return re.sub(r"[^A-Z]", "", str(seq).strip().upper())


def extract_parent_context(
    peptide: str,
    parent_seq: Optional[str] = None,
    n17: Optional[str] = None,
    c17: Optional[str] = None,
) -> Tuple[str, str, float]:
    """Extract the 34-aa parent scaffold (N17+C17), 16-aa boundary flank (N8+C8),
    and relative sequence position (rel_pos) for a candidate peptide.

    If neither parent_seq nor explicit N17/C17 flanks are provided, returns
    missing-scaffold padding ('X' * 34, 'X' * 16, 0.5), which Track A1 handles
    gracefully via its 30% stochastic scaffold-dropout training.
    """
    pep = clean_peptide(peptide)

    # Case 1: Explicit N17 and/or C17 stems provided by user
    if n17 is not None or c17 is not None:
        left = clean_peptide(n17 or "")
        right = clean_peptide(c17 or "")
        left17 = left[-17:].rjust(17, "X")
        right17 = right[:17].ljust(17, "X")
        left8 = left[-8:].rjust(8, "X")
        right8 = right[:8].ljust(8, "X")
        return left17 + right17, left8 + right8, 0.5

    # Case 2: Full-length parent antigen sequence provided -> locate peptide automatically
    if parent_seq is not None and str(parent_seq).strip():
        parent = clean_peptide(parent_seq)
        idx = parent.find(pep)
        if idx >= 0:
            end = idx + len(pep)
            left = parent[max(0, idx - 17):idx]
            right = parent[end:min(len(parent), end + 17)]
            left17 = left.rjust(17, "X")
            right17 = right.ljust(17, "X")
            left8 = left[-8:].rjust(8, "X")
            right8 = right[:8].ljust(8, "X")
            rel_pos = float((idx + 0.5 * len(pep)) / max(1, len(parent)))
            return left17 + right17, left8 + right8, rel_pos

    # Case 3: Peptide-only inference without parent context
    return "X" * 34, "X" * 16, 0.5


def build_52ch_token_lookup() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build per-token feature tables:
      - emb49_pep  (22, 49): 22 one-hot + 20 scaled BLOSUM62 + 7 standardized biophysical scales
      - emb49_scaf (22, 49): identity-masked scaffold table retaining only PAD/SEP indicators
                             and the 7 standardized biophysical scales to prevent parent memorization
      - phys7      (22, 7) : standardized biophysical property lookup table
    """
    phys7 = np.zeros((22, 7), dtype=np.float32)
    for aa, idx in AA_TO_IDX.items():
        phys7[idx] = np.array(_AA_BIOPHYS_7[aa], dtype=np.float32)
    phys7[:20] = (phys7[:20] - phys7[:20].mean(0, keepdims=True)) / (
        phys7[:20].std(0, keepdims=True) + 1e-6
    )

    blosum20 = np.zeros((22, 20), dtype=np.float32)
    blosum20[:20] = np.array(_BLOSUM62_ROWS, dtype=np.float32) / 5.0

    emb49_pep = np.zeros((22, 49), dtype=np.float32)
    for i in range(22):
        emb49_pep[i, i] = 1.0
    emb49_pep[:, 22:42] = blosum20
    emb49_pep[:, 42:49] = phys7

    # Mask amino-acid identity and BLOSUM62 channels on parent scaffolds
    emb49_scaf = np.zeros((22, 49), dtype=np.float32)
    emb49_scaf[PAD_IDX, PAD_IDX] = 1.0
    emb49_scaf[SEP_IDX, SEP_IDX] = 1.0
    emb49_scaf[:, 42:49] = phys7
    return emb49_pep, emb49_scaf, phys7


EMBED_49_NP, EMBED_SCAF_49_NP, PHYS_7_NP = build_52ch_token_lookup()


def encode_seq_fixed(seq: str, max_len: int) -> Tuple[np.ndarray, int]:
    """Encode an amino-acid sequence into a fixed-length integer token array."""
    arr = np.full(max_len, PAD_IDX, dtype=np.int64)
    length = min(len(seq), max_len)
    for i in range(length):
        arr[i] = AA_TO_IDX.get(seq[i], PAD_IDX)
    return arr, length


def z_stats(x: np.ndarray) -> Tuple[float, float]:
    """Compute mean and standard deviation for validation-locked Z-standardization."""
    arr = np.asarray(x, dtype=np.float64)
    return float(arr.mean()), float(max(1e-6, arr.std()))


def z_apply(x: np.ndarray, stats: Tuple[float, float]) -> np.ndarray:
    """Apply validation-locked Z-standardization."""
    mu, sd = stats
    return ((np.asarray(x, dtype=np.float64) - mu) / max(1e-6, sd)).astype(np.float32)


def build_canonical_omega_loop_stem_distance_matrix() -> np.ndarray:
    """Construct canonical 9 x 34 loop-to-stem geometric distance prior (in Angstroms)."""
    core_xyz = np.zeros((9, 3), dtype=np.float32)
    for i in range(9):
        theta = math.pi * (i / 8.0)
        x = -6.8 + 13.6 * (i / 8.0)
        y = 1.8 * math.sin(2.0 * theta)
        z = 5.8 * math.sin(theta)
        core_xyz[i] = [x, y, z]

    scaf_xyz = np.zeros((34, 3), dtype=np.float32)
    for j in range(17):
        step = 17 - j
        scaf_xyz[j] = [-6.8 - 1.95 * step, -1.4 * math.sin(step * 0.9), -0.85 * step]
    for j in range(17, 34):
        step = (j - 17) + 1
        scaf_xyz[j] = [6.8 + 1.95 * step, 1.4 * math.sin(step * 0.9), -0.85 * step]

    dist = np.linalg.norm(core_xyz[:, None, :] - scaf_xyz[None, :, :], axis=-1)
    return np.clip(dist, 3.6, 32.0).astype(np.float32)


class SamePadConv1d(nn.Module):
    """1D convolution preserving exact sequence length for both odd and even kernels."""

    def __init__(self, in_ch: int, out_ch: int, k: int):
        super().__init__()
        self.pad_left = (k - 1) // 2
        self.pad_right = (k - 1) - self.pad_left
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=k, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_left > 0 or self.pad_right > 0:
            x = F.pad(x, (self.pad_left, self.pad_right))
        return self.conv(x)


def extract_epitope_9mer_registers(
    pep_idx: torch.Tensor, pep_len: torch.Tensor, rel_pos: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice all 17 candidate 9-mer registers from each padded 25-aa peptide and compute
    9-dimensional positional metadata (overhangs, length regime, terminal proximity).
    """
    batch_size, _ = pep_idx.shape
    dev = pep_idx.device

    # Handle 8-mer peptides by duplicating the central residue to form one valid 9-mer register
    is_len8 = pep_len == 8
    if is_len8.any():
        ext9 = torch.cat([pep_idx[:, :4], pep_idx[:, 3:4], pep_idx[:, 4:8], pep_idx[:, 8:24]], dim=1)
        pep_work = torch.where(is_len8.unsqueeze(1), ext9, pep_idx)
    else:
        pep_work = pep_idx
    len_eff = torch.clamp(pep_len, min=9)

    cores = pep_work.unfold(dimension=1, size=CORE_LEN, step=1).contiguous()  # (B, 17, 9)
    r_idx = torch.arange(NUM_REGISTERS, device=dev).unsqueeze(0)
    valid_reg = (r_idx + CORE_LEN) <= len_eff.unsqueeze(1)
    valid_reg[:, 0] = True

    n_ov = r_idx.float().expand(batch_size, -1)
    c_ov = (pep_len.unsqueeze(1).float() - (r_idx.float() + 9.0)).clamp(min=0.0)
    lf = pep_len.unsqueeze(1).float().expand(batch_size, NUM_REGISTERS)
    center_off = torch.abs(n_ov - c_ov) / 12.0
    rp = rel_pos.unsqueeze(1).expand(batch_size, NUM_REGISTERS)
    term_prox = torch.minimum(rp, 1.0 - rp) * 2.0

    reg_pf9 = torch.stack(
        [
            n_ov / 12.0,
            c_ov / 12.0,
            center_off,
            (lf - 16.0) / 4.0,
            ((lf >= 12.0) & (lf <= 18.0)).float(),
            (lf <= 10.0).float(),
            torch.clamp(lf - 18.0, min=0.0) * 0.30,
            rp - 0.5,
            term_prox,
        ],
        dim=-1,
    )
    return cores, valid_reg, reg_pf9


class BoltzLoopScaffoldPairformer(nn.Module):
    """4-head cross-attention block computing biophysical and geometric interactions
    between the 9-mer epitope core and the 34-aa N17/C17 flanking scaffold.
    """

    def __init__(self, in_ch: int, d_k: int = 24, d_v: int = 12, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.d_h = d_k // n_heads
        self.q_core = nn.Conv1d(in_ch, d_k, kernel_size=1)
        self.k_scaf = nn.Conv1d(in_ch, d_k, kernel_size=1)
        self.v_scaf = nn.Conv1d(in_ch, d_v, kernel_size=1)

        dist_9x34 = build_canonical_omega_loop_stem_distance_matrix()
        self.register_buffer("dist_9x34", torch.tensor(dist_9x34, dtype=torch.float32))
        self.register_buffer("decay6", torch.exp(-torch.tensor(dist_9x34, dtype=torch.float32) / 6.5))
        offsets = torch.linspace(3.5, 24.5, 16)
        self.rbf_coeff = -0.5 / ((offsets[1] - offsets[0]).item() ** 2)
        self.register_buffer("rbf_offsets", offsets)

        self.pair_mlp = nn.Sequential(
            nn.Linear(20, 20),
            nn.LayerNorm(20),
            nn.GELU(),
            nn.Linear(20, n_heads),
        )

    def forward(
        self,
        core_feat: torch.Tensor,
        scaf_feat: torch.Tensor,
        core_phys7: torch.Tensor,
        scaf_phys7: torch.Tensor,
        scaf_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        n_items = core_feat.shape[0]
        q = F.normalize(self.q_core(core_feat), dim=1)
        k = F.normalize(self.k_scaf(scaf_feat), dim=1)
        v = self.v_scaf(scaf_feat)

        # Zone-level summary interactions (N-hinge, C-hinge, proximal stem, distal stems)
        z_nh = q[:, :, 0:3].mean(-1) * k[:, :, ZONE_N_HINGE].mean(-1)
        z_ch = q[:, :, 6:9].mean(-1) * k[:, :, ZONE_C_HINGE].mean(-1)
        z_ap = q[:, :, 2:7].mean(-1) * k[:, :, ZONE_PROX_STEM].mean(-1)
        z_dn = q[:, :, 0:5].mean(-1) * k[:, :, ZONE_DIST_N].mean(-1)
        z_dc = q[:, :, 4:9].mean(-1) * k[:, :, ZONE_DIST_C].mean(-1)

        # Pairwise radial-basis geometric features + biophysical contrast terms
        d = self.dist_9x34.unsqueeze(0).expand(n_items, -1, -1)
        rbf16 = torch.exp(self.rbf_coeff * (d.unsqueeze(-1) - self.rbf_offsets.view(1, 1, 1, 16)) ** 2)
        dec = self.decay6.unsqueeze(0) * scaf_valid_mask.unsqueeze(1)

        hydro_contrast = (scaf_phys7[:, None, :, 1] - core_phys7[:, :, None, 1]) * dec
        elec_pair = (core_phys7[:, :, None, 2] * scaf_phys7[:, None, :, 2]) * dec
        turn_contrast = (core_phys7[:, :, None, 3] - scaf_phys7[:, None, :, 3]) * dec
        arom_hinge = (core_phys7[:, :, None, 6] * scaf_phys7[:, None, :, 0]) * dec

        pair20 = torch.cat(
            [
                rbf16 * scaf_valid_mask.unsqueeze(1).unsqueeze(-1),
                hydro_contrast.unsqueeze(-1),
                elec_pair.unsqueeze(-1),
                turn_contrast.unsqueeze(-1),
                arom_hinge.unsqueeze(-1),
            ],
            dim=-1,
        )
        pair_bias = self.pair_mlp(pair20).permute(0, 3, 1, 2)

        qh = q.view(n_items, self.n_heads, self.d_h, 9).permute(0, 1, 3, 2)
        kh = k.view(n_items, self.n_heads, self.d_h, 34)
        vh = v.view(n_items, self.n_heads, v.shape[1] // self.n_heads, 34).permute(0, 1, 3, 2)

        logits = torch.matmul(qh, kh) * (1.0 / math.sqrt(self.d_h)) + pair_bias
        has_any_scaf = scaf_valid_mask.sum(dim=1, keepdim=True) > 0.5
        mask_bias = torch.where(
            has_any_scaf[:, None, None, :] & (scaf_valid_mask[:, None, None, :] < 0.5),
            torch.full_like(logits, -1e4),
            torch.zeros_like(logits),
        )
        attn = torch.softmax(logits + mask_bias, dim=-1)
        ctx = torch.matmul(attn, vh).permute(0, 2, 1, 3).reshape(n_items, 9 * v.shape[1])
        ctx = ctx * has_any_scaf.float()

        return torch.cat([z_nh, z_ch, z_ap, z_dn, z_dc, ctx], dim=1)  # 228-d


class IsolatedSurfaceFlankGate(nn.Module):
    """Identity-invariant N8/C8 boundary surface-transition gate (+Gate).
    Reads strictly the 7 standardized biophysical scales across 16 flanking residues.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("phys7", torch.tensor(PHYS_7_NP, dtype=torch.float32))
        self.conv = nn.Sequential(
            nn.Conv1d(9, 24, kernel_size=3, padding=1),
            nn.BatchNorm1d(24),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Conv1d(24, 24, kernel_size=5, padding=2),
            nn.BatchNorm1d(24),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(24 * 2 + 4, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(24, 1),
        )

    def forward(self, flank16_idx: torch.Tensor, rel_pos: torch.Tensor) -> torch.Tensor:
        batch_size = flank16_idx.shape[0]
        dev = flank16_idx.device
        valid = (flank16_idx != PAD_IDX).float()
        if self.training:
            valid = valid * (torch.rand_like(valid) >= 0.25).float()
        has_flank = (valid.sum(dim=1, keepdim=True) > 0.5).float()

        p7 = self.phys7[flank16_idx].permute(0, 2, 1)  # (B, 7, 16)
        side_ind = torch.zeros((batch_size, 2, 16), device=dev)
        side_ind[:, 0, :8] = 1.0
        side_ind[:, 1, 8:] = 1.0
        x = torch.cat([p7, side_ind], dim=1) * valid.unsqueeze(1)  # (B, 9, 16)

        h = self.conv(x) * valid.unsqueeze(1)
        n_pool = h[:, :, :8].sum(-1) / valid[:, :8].sum(-1, keepdim=True).clamp(min=1.0)
        c_pool = h[:, :, 8:].sum(-1) / valid[:, 8:].sum(-1, keepdim=True).clamp(min=1.0)

        phys = self.phys7[flank16_idx]
        inner_hydro = 0.5 * (phys[:, 5:8, 0].mean(1) + phys[:, 8:11, 0].mean(1))
        outer_hydro = 0.5 * (phys[:, 0:5, 0].mean(1) + phys[:, 11:16, 0].mean(1))
        term_prox = torch.minimum(rel_pos, 1.0 - rel_pos) * 2.0
        meta4 = torch.stack([inner_hydro, inner_hydro - outer_hydro, rel_pos - 0.5, term_prox], dim=-1)

        out = self.head(torch.cat([n_pool, c_pool, meta4], dim=-1)).squeeze(-1)
        return out * has_flank.squeeze(-1)


class BepiGrooveMCNNv5(nn.Module):
    """Track A1 (Groove MCNN): Multi-window convolutional neural network with
    identity-invariant parent-antigen scaffold, SE recalibration, Core-Flank Pairformer
    cross-attention, Soft-MIL register pooling, and surface-flank gate.
    """

    def __init__(
        self,
        kernels: List[int] = [2, 6, 12, 24, 32],
        n_filters: int = 36,
        scaf_mode: str = "unavg_scaf34",
        plm_in_dim: int = 0,
        plm_proj_dim: int = 48,
        use_se: bool = True,
        use_pairformer: bool = True,
        use_gate: bool = True,
        top_k_reg: int = 3,
        scaf_mask_prob: float = 0.30,
    ):
        super().__init__()
        self.kernels = list(kernels)
        self.scaf_mode = scaf_mode
        self.plm_in_dim = plm_in_dim
        self.plm_proj_dim = plm_proj_dim if plm_in_dim > 0 else 0
        self.use_se = use_se
        self.use_pairformer = use_pairformer
        self.use_gate = use_gate
        self.top_k_reg = top_k_reg
        self.scaf_mask_prob = scaf_mask_prob

        self.register_buffer("emb49_pep", torch.tensor(EMBED_49_NP, dtype=torch.float32))
        self.register_buffer("emb49_scaf", torch.tensor(EMBED_SCAF_49_NP, dtype=torch.float32))
        self.register_buffer("phys7", torch.tensor(PHYS_7_NP, dtype=torch.float32))

        if plm_in_dim > 0:
            self.plm_proj = nn.Sequential(
                nn.Dropout(0.25),
                nn.Linear(plm_in_dim, self.plm_proj_dim),
                nn.LayerNorm(self.plm_proj_dim),
                nn.GELU(),
            )
        else:
            self.plm_proj = None

        base_ch = 52 + self.plm_proj_dim

        # Stage 1: Global peptide multi-scale register scanner (w = 2, 5, 9, 15)
        self.full_pep_convs = nn.ModuleList(
            [SamePadConv1d(49 + self.plm_proj_dim, 36, w) for w in [2, 5, 9, 15]]
        )
        self.coarse_head = nn.Linear(36 * 4 + 9, 1)

        # Stage 2: Cross-boundary L = 45 Core+Scaffold multi-window CNN trunk
        self.branches = nn.ModuleList([SamePadConv1d(base_ch, n_filters, k) for k in self.kernels])
        cat_ch = n_filters * len(self.kernels)
        self.bn_cat = nn.BatchNorm1d(cat_ch)
        self.drop_cat = nn.Dropout(0.35)
        self.res_conv = nn.Sequential(
            SamePadConv1d(cat_ch, 96, 5),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        self.proj_skip = nn.Conv1d(cat_ch, 96, kernel_size=1)

        if self.use_se:
            self.se = nn.Sequential(
                nn.Linear(96, 24),
                nn.GELU(),
                nn.Linear(24, 96),
                nn.Sigmoid(),
            )

        self.pep_slot_proj = nn.Conv1d(96, 16, kernel_size=1)
        self.scaf_zone_proj = nn.Conv1d(96, 12, kernel_size=1)

        pair_dim = 0
        if self.use_pairformer:
            self.pairformer = BoltzLoopScaffoldPairformer(in_ch=base_ch + 96, d_k=24, d_v=12, n_heads=4)
            pair_dim = 228

        head_in = (9 * 16) + (4 * 12) + 9 + (36 * 4) + pair_dim
        self.groove_head = nn.Sequential(
            nn.Dropout(0.40),
            nn.Linear(head_in, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(128, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(48, 1),
        )

        if self.use_gate:
            self.flank_gate = IsolatedSurfaceFlankGate()
            self.gate_alpha = nn.Parameter(torch.tensor(-0.5))

    def _prepare_scaf34_features(self, scaf34_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = scaf34_idx.shape[0]
        dev = scaf34_idx.device
        if self.scaf_mode == "pep_only":
            return (
                torch.zeros((batch_size, 34, 49), device=dev),
                torch.zeros((batch_size, 34, 7), device=dev),
                torch.zeros((batch_size, 34), device=dev),
            )

        vmask = (scaf34_idx != PAD_IDX).float()
        if self.training and self.scaf_mask_prob > 0.0:
            vmask = vmask * (torch.rand((batch_size, 34), device=dev) >= self.scaf_mask_prob).float()

        s49 = self.emb49_scaf[scaf34_idx] * vmask.unsqueeze(-1)
        s7 = self.phys7[scaf34_idx] * vmask.unsqueeze(-1)

        if self.scaf_mode == "avg_scaf4":
            out49 = torch.zeros_like(s49)
            out7 = torch.zeros_like(s7)
            for sl in [slice(0, 11), slice(11, 17), slice(17, 23), slice(23, 34)]:
                denom = vmask[:, sl].sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
                out49[:, sl, :] = (s49[:, sl, :].sum(dim=1, keepdim=True) / denom) * vmask[:, sl].unsqueeze(-1)
                out7[:, sl, :] = (s7[:, sl, :].sum(dim=1, keepdim=True) / denom) * vmask[:, sl].unsqueeze(-1)
            return out49, out7, vmask

        return s49, s7, vmask

    def forward(
        self,
        pep_idx: torch.Tensor,
        pep_len: torch.Tensor,
        scaf34_idx: torch.Tensor,
        flank16_idx: torch.Tensor,
        rel_pos: torch.Tensor,
        pep_plm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = pep_idx.shape[0]
        dev = pep_idx.device

        cores, valid_reg, reg_pf9 = extract_epitope_9mer_registers(pep_idx, pep_len, rel_pos)

        if self.plm_proj is not None and pep_plm is not None:
            plm_p = self.plm_proj(pep_plm.float())
            is_len8 = pep_len == 8
            if is_len8.any():
                ext_plm = torch.cat([plm_p[:, :4], plm_p[:, 3:4], plm_p[:, 4:8], plm_p[:, 8:24]], dim=1)
                plm_work = torch.where(is_len8[:, None, None], ext_plm, plm_p)
            else:
                plm_work = plm_p
            cores_plm = plm_work.unfold(dimension=1, size=CORE_LEN, step=1).permute(0, 1, 3, 2).contiguous()
        else:
            plm_p = None
            cores_plm = None

        # Stage 1: Global peptide scan & top-K 9-mer register selection
        pep_mask = (torch.arange(MAX_PEP_LEN, device=dev).unsqueeze(0) < pep_len.unsqueeze(1)).float()
        p49 = self.emb49_pep[pep_idx] * pep_mask.unsqueeze(-1)
        full_in = (
            torch.cat([p49, plm_p * pep_mask.unsqueeze(-1)], dim=-1) if plm_p is not None else p49
        ).permute(0, 2, 1)

        fp_maps = [F.gelu(conv(full_in)) * pep_mask.unsqueeze(1) for conv in self.full_pep_convs]
        fp_cat = torch.cat(fp_maps, dim=1)  # (B, 144, 25)
        fp_global = fp_cat.sum(dim=-1) / pep_mask.sum(dim=1, keepdim=True).clamp(min=1.0)

        c_win = fp_cat.unfold(dimension=2, size=CORE_LEN, step=1).mean(dim=-1).permute(0, 2, 1).contiguous()
        coarse_logits = self.coarse_head(torch.cat([c_win, reg_pf9], dim=-1)).squeeze(-1)
        coarse_masked = coarse_logits.masked_fill(~valid_reg, -1e4)

        k_top = min(self.top_k_reg, NUM_REGISTERS)
        _, topk_idx = torch.topk(coarse_masked, k=k_top, dim=1)
        topk_valid = torch.gather(valid_reg, 1, topk_idx)
        topk_pf9 = torch.gather(reg_pf9, 1, topk_idx.unsqueeze(-1).expand(-1, -1, 9))
        topk_cores = torch.gather(cores, 1, topk_idx.unsqueeze(-1).expand(-1, -1, 9))

        # Stage 2: Construct identity-invariant L = 45 (9 core + 2 SEP + 34 scaffold) tensor
        s49, s7, s_vmask = self._prepare_scaf34_features(scaf34_idx)
        n_items = batch_size * k_top

        c49 = self.emb49_pep[topk_cores.reshape(n_items, 9)]
        c7 = self.phys7[topk_cores.reshape(n_items, 9)]
        sep49 = self.emb49_pep[torch.full((n_items, 2), SEP_IDX, dtype=torch.long, device=dev)]
        s49_rep = s49.unsqueeze(1).expand(-1, k_top, -1, -1).reshape(n_items, 34, 49)
        s7_rep = s7.unsqueeze(1).expand(-1, k_top, -1, -1).reshape(n_items, 34, 7)
        sv_rep = s_vmask.unsqueeze(1).expand(-1, k_top, -1).reshape(n_items, 34)

        seq49_l45 = torch.cat([c49, sep49, s49_rep], dim=1)
        reg3 = torch.zeros((n_items, 45, 3), device=dev)
        reg3[:, 0:9, 0] = 1.0
        reg3[:, 9:11, 1] = 1.0
        reg3[:, 11:45, 2] = sv_rep

        if cores_plm is not None:
            topk_plm = torch.gather(
                cores_plm, 1, topk_idx[:, :, None, None].expand(-1, -1, 9, self.plm_proj_dim)
            ).reshape(n_items, 9, self.plm_proj_dim)
            pad_plm = torch.zeros((n_items, 36, self.plm_proj_dim), device=dev)
            joint_l45 = torch.cat([seq49_l45, reg3, torch.cat([topk_plm, pad_plm], dim=1)], dim=-1).permute(0, 2, 1)
        else:
            joint_l45 = torch.cat([seq49_l45, reg3], dim=-1).permute(0, 2, 1)

        # Multi-window convolution + residual 1D convolution + Squeeze-and-Excitation
        b_outs = [F.gelu(br(joint_l45)) for br in self.branches]
        h_cat = self.drop_cat(self.bn_cat(torch.cat(b_outs, dim=1)))
        h = self.res_conv(h_cat) + self.proj_skip(h_cat)

        if self.use_se:
            h = h * self.se(h.mean(dim=-1)).unsqueeze(-1)

        h_core_slot = self.pep_slot_proj(h[:, :, 0:9]).reshape(n_items, 9 * 16)
        h_scaf_12 = self.scaf_zone_proj(h[:, :, 11:45]) * sv_rep.unsqueeze(1)
        z_pools = []
        for sl in [slice(0, 11), slice(11, 17), slice(17, 23), slice(23, 34)]:
            z_pools.append(h_scaf_12[:, :, sl].sum(-1) / sv_rep[:, sl].sum(-1, keepdim=True).clamp(min=1.0))
        h_scaf_zones = torch.cat(z_pools, dim=1)
        fp_rep = fp_global.unsqueeze(1).expand(-1, k_top, -1).reshape(n_items, 144)

        feats = [h_core_slot, h_scaf_zones, topk_pf9.reshape(n_items, 9), fp_rep]

        if self.use_pairformer:
            raw_plus_ctx = torch.cat([joint_l45, h], dim=1)
            pf_vec = self.pairformer(raw_plus_ctx[:, :, 0:9], raw_plus_ctx[:, :, 11:45], c7, s7_rep, sv_rep)
            feats.append(pf_vec)

        reg_e = self.groove_head(torch.cat(feats, dim=-1)).view(batch_size, k_top)
        reg_e = reg_e.masked_fill(~topk_valid, -1e4)

        # Temperature-scaled Soft-MIL pooling across candidate 9-mer registers
        tau = 0.35
        s_mil = tau * torch.logsumexp(reg_e / tau, dim=1)
        s_coarse_mil = tau * torch.logsumexp(coarse_masked / tau, dim=1)
        s_core = 0.80 * s_mil + 0.20 * s_coarse_mil

        if self.use_gate:
            s_flank = self.flank_gate(flank16_idx, rel_pos)
            return s_core + F.softplus(self.gate_alpha) * s_flank

        return s_core


class IBCEELEnsemble:
    """Track A2 (Motif Trees): Parallel peptide-only tree ensemble combining
    ExtraTrees (220 randomized trees over 34-d AAC + Phys7) and HistGBDT
    (180 boosted trees over 414-d DPC + Phys7).
    """

    def __init__(self, seed: int = 42):
        self.et = ExtraTreesClassifier(n_estimators=220, min_samples_leaf=2, n_jobs=-1, random_state=seed)
        self.gb = HistGradientBoostingClassifier(max_iter=180, max_depth=6, learning_rate=0.06, random_state=seed)

    @staticmethod
    def _aac_pcp(seqs: List[str]) -> np.ndarray:
        """Compute 34-dimensional amino acid composition + 7-scale mean/std features."""
        x = np.zeros((len(seqs), 34), dtype=np.float32)
        for i, sq in enumerate(seqs):
            length = max(1, len(sq))
            idxs = [AA_TO_IDX.get(c, 0) for c in sq]
            for ix in idxs:
                x[i, ix] += 1.0 / length
            p7 = PHYS_7_NP[idxs]
            x[i, 20:27] = p7.mean(axis=0)
            x[i, 27:34] = p7.std(axis=0)
        return x

    @staticmethod
    def _dpc_pcp(seqs: List[str]) -> np.ndarray:
        """Compute 414-dimensional dipeptide composition + 7-scale mean/std features."""
        x = np.zeros((len(seqs), 414), dtype=np.float32)
        for i, sq in enumerate(seqs):
            denom = max(1, len(sq) - 1)
            for j in range(len(sq) - 1):
                a, b = AA_TO_IDX.get(sq[j], -1), AA_TO_IDX.get(sq[j + 1], -1)
                if a >= 0 and b >= 0:
                    x[i, a * 20 + b] += 1.0 / denom
            idxs = [AA_TO_IDX.get(c, 0) for c in sq]
            p7 = PHYS_7_NP[idxs]
            x[i, 400:407] = p7.mean(axis=0)
            x[i, 407:414] = p7.std(axis=0)
        return x

    def fit(self, seqs: List[str], y: np.ndarray) -> "IBCEELEnsemble":
        """Fit both parallel tree classifiers on the cluster-disjoint training split."""
        yi = y.astype(int)
        self.et.fit(self._aac_pcp(seqs), yi)
        self.gb.fit(self._dpc_pcp(seqs), yi)
        return self

    def predict_logits(self, seqs: List[str]) -> np.ndarray:
        """Predict mean log-odds motif prior logits."""
        p1 = self.et.predict_proba(self._aac_pcp(seqs))[:, 1]
        p2 = self.gb.predict_proba(self._dpc_pcp(seqs))[:, 1]
        p = np.clip(0.5 * (p1 + p2), 1e-5, 1.0 - 1e-5)
        return np.log(p / (1.0 - p)).astype(np.float32)


class IsolatedPLMPerResMCNN(nn.Module):
    """Tracks B & C: Dedicated per-residue Multi-Window CNN head operating on
    frozen pretrained protein language model embeddings (ESM-C 960-d or ProstT5 1024-d).
    """

    def __init__(self, in_dim: int = 960):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(in_dim, 160),
            nn.LayerNorm(160),
            nn.GELU(),
        )
        self.convs = nn.ModuleList(
            [nn.Conv1d(160, 48, kernel_size=w, padding=w // 2) for w in [2, 9, 11, 25]]
        )
        self.head = nn.Sequential(
            nn.Dropout(0.45),
            nn.Linear(48 * 4, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(96, 1),
        )

    def forward(self, pep_plm: torch.Tensor, pep_len: torch.Tensor) -> torch.Tensor:
        _, lmax, _ = pep_plm.shape
        mask = (torch.arange(lmax, device=pep_plm.device).unsqueeze(0) < pep_len.unsqueeze(1)).float()
        x = (self.proj(pep_plm.float()) * mask.unsqueeze(-1)).permute(0, 2, 1)
        outs = [
            F.gelu(conv(x)[:, :, :lmax]).masked_fill(mask.unsqueeze(1) < 0.5, -1e4).max(dim=-1).values
            for conv in self.convs
        ]
        return self.head(torch.cat(outs, dim=-1)).squeeze(-1)


def count_trainable_params(model: nn.Module) -> int:
    """Return the number of trainable parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
