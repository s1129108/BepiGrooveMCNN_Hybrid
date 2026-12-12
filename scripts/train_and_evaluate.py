#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproduce zero-leakage cluster-disjoint training, validation-locked fusion tuning
(alpha = 0.20, beta = 0.25, MCC cutoff theta), and 8-metric evaluation with
2,000-replicate parent-protein-clustered bootstrap 95% confidence intervals.

Requires precomputed PLM caches in ./plm_cache/ (run scripts/extract_plm_cache.py first).

Usage:
  python scripts/train_and_evaluate.py
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.model import (  # noqa: E402
    BepiGrooveMCNNv5,
    IBCEELEnsemble,
    IsolatedPLMPerResMCNN,
    MAX_PEP_LEN,
    PAD_IDX,
    encode_seq_fixed,
    z_apply,
    z_stats,
)

DATA_DIR = os.path.join(REPO_ROOT, "data")
EMB_DIR = os.path.join(REPO_ROOT, "plm_cache")
OUT_DIR = os.path.join(REPO_ROOT, "results")
CKPT_DIR = os.path.join(REPO_ROOT, "checkpoints")

SEED = 42
SEEDS_5 = [42, 100, 200, 300, 400]
N_BOOT = 2000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(seed: int = SEED) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def opt_mcc_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Lock the binary decision threshold maximizing MCC on the validation partition."""
    qs = np.quantile(scores, np.linspace(0.20, 0.985, 200))
    best_th, best_mcc = float(np.median(scores)), -2.0
    yt = y_true > 0.5
    pos_tot, neg_tot = float(yt.sum()), float((~yt).sum())
    for th in qs:
        pred = scores >= th
        tp = float((pred & yt).sum())
        fp = float((pred & (~yt)).sum())
        tn = neg_tot - fp
        fn = pos_tot - tp
        denom = math.sqrt(max(1e-12, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        mcc = (tp * tn - fp * fn) / denom
        if mcc > best_mcc:
            best_mcc = mcc
            best_th = float(th)
    return best_th


def compute_eight_metrics(y_true: np.ndarray, scores: np.ndarray, th: float) -> Dict[str, float]:
    """Compute Sn, Sp, Acc, Precision, F1, MCC, AUROC, and AUPRC at a fixed cutoff."""
    yt = np.asarray(y_true, dtype=int)
    sc = np.asarray(scores, dtype=np.float64)
    auroc = float(roc_auc_score(yt, sc)) if len(np.unique(yt)) > 1 else 0.5
    auprc = float(average_precision_score(yt, sc)) if len(np.unique(yt)) > 1 else 0.0
    pr = (sc >= th).astype(int)
    tp = float(((pr == 1) & (yt == 1)).sum())
    tn = float(((pr == 0) & (yt == 0)).sum())
    fp = float(((pr == 1) & (yt == 0)).sum())
    fn = float(((pr == 0) & (yt == 1)).sum())
    sn = tp / max(1.0, tp + fn)
    sp = tn / max(1.0, tn + fp)
    acc = (tp + tn) / max(1.0, tp + tn + fp + fn)
    prec = tp / max(1.0, tp + fp)
    f1 = (2.0 * prec * sn) / max(1e-12, prec + sn)
    denom = math.sqrt(max(1e-12, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = (tp * tn - fp * fn) / denom
    return {
        "Sn": round(sn, 4),
        "Sp": round(sp, 4),
        "Acc": round(acc, 4),
        "Precision": round(prec, 4),
        "F1": round(f1, 4),
        "MCC": round(mcc, 4),
        "AUROC": round(auroc, 4),
        "AUPRC": round(auprc, 4),
    }


def make_boot_plan(
    y_true: np.ndarray, clusters: Optional[np.ndarray], n_boot: int = N_BOOT, seed: int = 2026
) -> dict:
    """Create a deterministic parent-protein-clustered bootstrap resampling schedule."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=int)
    use_clusters = clusters is not None and len(np.unique(clusters)) >= 12
    if use_clusters:
        uniq_c, inv = np.unique(clusters, return_inverse=True)
        nc = len(uniq_c)
        c_to_idx = [np.where(inv == k)[0] for k in range(nc)]
        picks = rng.integers(0, nc, size=(n_boot, nc))
        return {"clustered": True, "nc": nc, "inv": inv, "c_to_idx": c_to_idx, "picks": picks}
    pos_i = np.where(yt == 1)[0]
    neg_i = np.where(yt == 0)[0]
    return {
        "clustered": False,
        "p_picks": rng.choice(pos_i, size=(n_boot, len(pos_i)), replace=True),
        "n_picks": rng.choice(neg_i, size=(n_boot, len(neg_i)), replace=True),
    }


def compute_eight_metrics_with_ci(
    y_true: np.ndarray, scores: np.ndarray, th: float, plan: dict
) -> Dict[str, object]:
    """Compute point estimates and 2,000-replicate clustered bootstrap 95% CIs."""
    yt = np.asarray(y_true, dtype=int)
    sc = np.asarray(scores, dtype=np.float64)
    out: Dict[str, object] = dict(compute_eight_metrics(yt, sc, th))

    auroc_b, auprc_b = [], []
    if plan["clustered"]:
        c_to_idx = plan["c_to_idx"]
        picks = plan["picks"]
        for b in range(picks.shape[0]):
            idx = np.concatenate([c_to_idx[p] for p in picks[b]])
            yb = yt[idx]
            if yb.min() != yb.max():
                sb = sc[idx]
                auroc_b.append(roc_auc_score(yb, sb))
                auprc_b.append(average_precision_score(yb, sb))
    else:
        p_idx, n_idx = plan["p_picks"], plan["n_picks"]
        for b in range(p_idx.shape[0]):
            idx = np.concatenate([p_idx[b], n_idx[b]])
            auroc_b.append(roc_auc_score(yt[idx], sc[idx]))
            auprc_b.append(average_precision_score(yt[idx], sc[idx]))

    for name, arr in (("AUROC", auroc_b), ("AUPRC", auprc_b)):
        lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
        out[f"{name}_CI"] = f"[{lo:.4f}, {hi:.4f}]"
    return out


class BenchmarkTensorizer:
    """Encode benchmark DataFrames into PyTorch tensors using cached PLM embeddings."""

    def __init__(self) -> None:
        with open(os.path.join(EMB_DIR, "unique_sequences.json"), "r", encoding="utf-8") as fh:
            self.seq_to_id = {s: i for i, s in enumerate(json.load(fh))}
        self.res = {
            k: np.load(os.path.join(EMB_DIR, f"{k}_per_res_L25.npy"), mmap_mode="r")
            for k in ("esmc", "prostt5")
            if os.path.exists(os.path.join(EMB_DIR, f"{k}_per_res_L25.npy"))
        }

    def encode_df(self, df: pd.DataFrame, plm_mode: str = "none") -> dict:
        n = len(df)
        pep_idx = np.full((n, MAX_PEP_LEN), PAD_IDX, dtype=np.int64)
        pep_len = np.zeros(n, dtype=np.int64)
        scaf34_idx = np.full((n, 34), PAD_IDX, dtype=np.int64)
        flank16_idx = np.full((n, 16), PAD_IDX, dtype=np.int64)
        rel_pos = df["rel_pos"].fillna(0.5).to_numpy(dtype=np.float32) if "rel_pos" in df.columns else np.full(n, 0.5, dtype=np.float32)
        labels = df["label"].to_numpy(dtype=np.float32) if "label" in df.columns else np.zeros(n, dtype=np.float32)
        scaf_col = df["scaf34"].fillna("X" * 34).astype(str).tolist() if "scaf34" in df.columns else ["X" * 34] * n
        flank_col = df["flank16"].fillna("X" * 16).astype(str).tolist() if "flank16" in df.columns else ["X" * 16] * n
        seq_ids = np.zeros(n, dtype=np.int64)

        for i, sq in enumerate(df["sequence"].astype(str).tolist()):
            pep_idx[i], pep_len[i] = encode_seq_fixed(sq, MAX_PEP_LEN)
            scaf34_idx[i], _ = encode_seq_fixed(scaf_col[i], 34)
            flank16_idx[i], _ = encode_seq_fixed(flank_col[i], 16)
            seq_ids[i] = self.seq_to_id[sq]

        pack = {
            "pep_idx": torch.tensor(pep_idx, dtype=torch.long),
            "pep_len": torch.tensor(pep_len, dtype=torch.long),
            "scaf34_idx": torch.tensor(scaf34_idx, dtype=torch.long),
            "flank16_idx": torch.tensor(flank16_idx, dtype=torch.long),
            "rel_pos": torch.tensor(rel_pos, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.float32),
        }
        if plm_mode in self.res:
            pack["pep_plm"] = torch.tensor(np.array(self.res[plm_mode][seq_ids], dtype=np.float16))
        return pack


@torch.no_grad()
def predict_groove(model: BepiGrooveMCNNv5, pack: dict, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    n = len(pack["pep_idx"])
    preds = np.zeros(n, dtype=np.float32)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        args = [pack[k][s:e].to(DEVICE) for k in ("pep_idx", "pep_len", "scaf34_idx", "flank16_idx", "rel_pos")]
        preds[s:e] = model(*args).cpu().numpy()
    return preds


@torch.no_grad()
def predict_plm(model: IsolatedPLMPerResMCNN, pack: dict, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    n = len(pack["pep_idx"])
    preds = np.zeros(n, dtype=np.float32)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        preds[s:e] = model(pack["pep_plm"][s:e].to(DEVICE), pack["pep_len"][s:e].to(DEVICE)).cpu().numpy()
    return preds


def train_plm_mcnn(
    in_dim: int, tr_pack: dict, val_pack: dict, seed: int, epochs: int = 8, batch_size: int = 384, lr: float = 1.2e-3
) -> IsolatedPLMPerResMCNN:
    """Train one dedicated per-residue PLM MCNN head selecting best checkpoint on validation AUROC."""
    seed_all(seed)
    model = IsolatedPLMPerResMCNN(in_dim=in_dim).to(DEVICE)
    loader = DataLoader(
        TensorDataset(tr_pack["pep_plm"], tr_pack["pep_len"], tr_pack["labels"]),
        batch_size=batch_size,
        shuffle=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pw = torch.tensor([2.0], device=DEVICE)

    best_auc, best_state = -1.0, None
    val_y = val_pack["labels"].numpy()
    for _ in range(epochs):
        model.train()
        for xb, lb, yb in loader:
            opt.zero_grad()
            logits = model(xb.to(DEVICE), lb.to(DEVICE))
            loss = F.binary_cross_entropy_with_logits(logits, yb.to(DEVICE), pos_weight=pw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        v_auc = roc_auc_score(val_y, predict_plm(model, val_pack))
        if v_auc > best_auc:
            best_auc = v_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    tz = BenchmarkTensorizer()

    prim = pd.read_csv(os.path.join(DATA_DIR, "primary_cluster_disjoint_corpus.csv"), low_memory=False)
    df_tr = prim[prim["fold"] <= 5].reset_index(drop=True)
    df_val = prim[prim["fold"].isin([6, 7])].reset_index(drop=True)
    df_te = prim[prim["fold"] >= 8].reset_index(drop=True)
    dome_mask = df_te["dome_purged_keep"].to_numpy(dtype=bool)
    df_p24 = pd.read_csv(os.path.join(DATA_DIR, "external_post2024_iedb_std.csv"), low_memory=False)

    y_tr = df_tr["label"].to_numpy(dtype=int)
    y_val = df_val["label"].to_numpy(dtype=int)
    y_te = df_te["label"].to_numpy(dtype=int)
    y_p24 = df_p24["label"].to_numpy(dtype=int)

    # Track A1 (Groove MCNN 3-seed) + Track A2 (Motif Trees)
    print("[1/4] Evaluating Track A (Groove MCNN + Motif Trees)...", flush=True)
    a2_ens = IBCEELEnsemble(seed=SEED).fit(df_tr["sequence"].astype(str).tolist(), y_tr)
    val_a2 = a2_ens.predict_logits(df_val["sequence"].astype(str).tolist())
    te_a2 = a2_ens.predict_logits(df_te["sequence"].astype(str).tolist())
    p24_a2 = a2_ens.predict_logits(df_p24["sequence"].astype(str).tolist())

    a1_sds = torch.load(
        os.path.join(CKPT_DIR, "track_a1_groove_mcnn_3seed.pt"), map_location="cpu", weights_only=False
    )["state_dicts"]
    a1_models = []
    for sd in a1_sds:
        m = BepiGrooveMCNNv5(
            kernels=[2, 6, 12, 24, 32], n_filters=44, scaf_mode="unavg_scaf34", use_se=True, use_pairformer=True, use_gate=True
        )
        m.load_state_dict(sd, strict=True)
        a1_models.append(m.to(DEVICE).eval())

    pk_val_n, pk_te_n, pk_p24_n = [tz.encode_df(d, "none") for d in (df_val, df_te, df_p24)]
    val_a1 = np.mean([predict_groove(m, pk_val_n) for m in a1_models], axis=0)
    te_a1 = np.mean([predict_groove(m, pk_te_n) for m in a1_models], axis=0)
    p24_a1 = np.mean([predict_groove(m, pk_p24_n) for m in a1_models], axis=0)

    st_a1, st_a2 = z_stats(val_a1), z_stats(val_a2)
    val_a = 0.25 * z_apply(val_a1, st_a1) + 0.75 * z_apply(val_a2, st_a2)
    te_a = 0.25 * z_apply(te_a1, st_a1) + 0.75 * z_apply(te_a2, st_a2)
    p24_a = 0.25 * z_apply(p24_a1, st_a1) + 0.75 * z_apply(p24_a2, st_a2)

    # Track B (ESM-C 300M 5-seed)
    print("[2/4] Training 5-seed Track B (ESM-C 300M MCNN)...", flush=True)
    pk_tr_e, pk_val_e, pk_te_e, pk_p24_e = [tz.encode_df(d, "esmc") for d in (df_tr, df_val, df_te, df_p24)]
    va_e, te_e, p24_e = [], [], []
    for sd in SEEDS_5:
        m = train_plm_mcnn(960, pk_tr_e, pk_val_e, seed=sd)
        va_e.append(predict_plm(m, pk_val_e))
        te_e.append(predict_plm(m, pk_te_e))
        p24_e.append(predict_plm(m, pk_p24_e))
    val_b, te_b, p24_b = np.mean(va_e, axis=0), np.mean(te_e, axis=0), np.mean(p24_e, axis=0)

    # Track C (ProstT5-3Di 5-seed)
    print("[3/4] Training 5-seed Track C (ProstT5-3Di MCNN)...", flush=True)
    pk_tr_p, pk_val_p, pk_te_p, pk_p24_p = [tz.encode_df(d, "prostt5") for d in (df_tr, df_val, df_te, df_p24)]
    va_p, te_p, p24_p = [], [], []
    for sd in SEEDS_5:
        m = train_plm_mcnn(1024, pk_tr_p, pk_val_p, seed=sd)
        va_p.append(predict_plm(m, pk_val_p))
        te_p.append(predict_plm(m, pk_te_p))
        p24_p.append(predict_plm(m, pk_p24_p))
    val_c, te_c, p24_c = np.mean(va_p, axis=0), np.mean(te_p, axis=0), np.mean(p24_p, axis=0)

    # Two-stage validation-locked Z-score Hybrid Fusion (alpha = 0.20)
    print("[4/4] Evaluating BepiGrooveMCNN-Hybrid across all three cohorts...", flush=True)
    st_b, st_c = z_stats(val_b), z_stats(val_c)
    val_dual = 0.5 * z_apply(val_b, st_b) + 0.5 * z_apply(val_c, st_c)
    te_dual = 0.5 * z_apply(te_b, st_b) + 0.5 * z_apply(te_c, st_c)
    p24_dual = 0.5 * z_apply(p24_b, st_b) + 0.5 * z_apply(p24_c, st_c)

    st_a, st_d = z_stats(val_a), z_stats(val_dual)
    alpha = 0.20
    val_hyb = alpha * z_apply(val_a, st_a) + (1.0 - alpha) * z_apply(val_dual, st_d)
    te_hyb = alpha * z_apply(te_a, st_a) + (1.0 - alpha) * z_apply(te_dual, st_d)
    p24_hyb = alpha * z_apply(p24_a, st_a) + (1.0 - alpha) * z_apply(p24_dual, st_d)
    th_hyb = opt_mcc_threshold(y_val, val_hyb)

    plan_te = make_boot_plan(y_te, df_te["uniprot"].astype(str).to_numpy())
    plan_dome = make_boot_plan(y_te[dome_mask], df_te["uniprot"].astype(str).to_numpy()[dome_mask])
    plan_p24 = make_boot_plan(y_p24, df_p24["uniprot"].astype(str).to_numpy() if "uniprot" in df_p24.columns else None)

    for label, yt, sc, plan in [
        ("Test N1 (n=9,122)", y_te, te_hyb, plan_te),
        ("DOME-Purged (n=8,273)", y_te[dome_mask], te_hyb[dome_mask], plan_dome),
        ("Post-2024 External (n=3,692)", y_p24, p24_hyb, plan_p24),
    ]:
        m = compute_eight_metrics_with_ci(yt, sc, th_hyb, plan)
        print(
            f"  {label:<30s} | AUROC={m['AUROC']:.4f} {m['AUROC_CI']} | "
            f"AUPRC={m['AUPRC']:.4f} {m['AUPRC_CI']} | MCC={m['MCC']:.4f} | Sp={m['Sp']:.4f} | Pre={m['Precision']:.4f}",
            flush=True,
        )
    print(f"Finished in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
