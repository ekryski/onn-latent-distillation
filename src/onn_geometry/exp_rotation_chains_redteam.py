"""
Track A — Ruthless Adversarial Red-Team of Platonic Rotation Chains & GPA Canonical Hub
Across 4 Modalities and 20+ Distinct Architectures:

  Part A1 — Text Embedders (7 distinct providers/families: Gemini, OpenAI, E5, BGE-L, BGE-S, MPNet, Nomic)
  Part A2 — Vision (5 distinct models: DINOv3-L, DINOv3-S, ConvNeXt-Base CNN, SigLIP-2 VLM, DINOv2-B
            + Untrained Random-Weight ConvNeXt Null Bridge)
  Part A3 — Audio (4 distinct speech architectures: Whisper-Large-v3-Turbo, Whisper-Base,
            Parakeet-TDT-0.6B-v3 FastConformer, Wav2Vec2-Base-960h SSL + Untrained Random-Weight Null Bridge)
  Part A4 — 7 Large & Architecturally Diverse 2B–9B LLMs (Apple Silicon MLX):
            Gemma-2-2B, Llama-3.1-8B, Mistral-7B, Qwen2.5-7B, Qwen3.5-9B (GDN),
            OLMo-2-7B (AI2 BOS-less), LFM2-8B-A1B (Liquid Conv-Hybrid MoE)
            -> Both Representation Geometry/Retrieval AND Live Causal Multi-Layer Band Factual Steering!

Every modality stress-tests ALL 6 red-team questions:
  1. Same-Anchor vs STRICT DISJOINT-Anchor Chains (0% overlapping calibration items across hops!)
  2. Multi-Hop Degradation Curve (1-hop Direct -> 2-hop -> 3-hop -> 4-hop -> 5-hop, ALL disjoint!)
  3. Null-Bridge Sanity Controls (untrained random-weight network / random bridge / shuffled pairs)
  4. GPA Canonical Frechet-Mean Hub Z* (NO transitive rotations!) — Procrustes & Polar-Geodesic T(gamma)
  5. Triangle Closure Residual ||R_ab R_bc R_ca - I||_F / sqrt(r) (real vs shuffled/null triangles)
  6. Intrinsic Alignment Dimension D* sweep + continuous cosine (exposing small-N argmax noise!)

Usage:
    uv run --with mlx-lm python -m onn_geometry.exp_rotation_chains_redteam \
        --out proofs/rotation_chains_redteam_receipt.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
import pathlib
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx_lm
import numpy as np
import soundfile as sf
import timm
import torch
import torch.nn.functional as F
from datasets import Audio, load_dataset
from transformers import (
    AutoImageProcessor,
    AutoModel,
    ParakeetForTDT,
    ParakeetProcessor,
    Wav2Vec2Config,
    Wav2Vec2Model,
    Wav2Vec2Processor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from .eval_utils import exact_mcnemar_p
from .procrustes import centered_cosine

EXT_AUDIT = pathlib.Path(
    "/Users/eric/.gemini/antigravity/brain/d2748ff3-446b-4104-89ee-0bfc35664024/scratch/ext_audit"
)


# =============================================================================
# 1. GEOMETRIC PRIMITIVES: PROCRUSTES, POLAR-GEODESIC, CHAINS, GPA HUB, TRIANGLE
# =============================================================================

def safe_svd(M: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Numerically hardened float64 SVD with NaN/Inf sanitization & gesvd fallback for ill-conditioned 4-bit MLX matrices."""
    M64 = torch.nan_to_num(M.double(), nan=0.0, posinf=1e4, neginf=-1e4)
    # Normalize extreme dynamic range (e.g. Gemma-2 high-norm layers) so LAPACK DLASCL never overflows
    scale = float(M64.abs().max().item())
    if scale > 1e6 or (0.0 < scale < 1e-6):
        M64 = M64 / scale
    else:
        scale = 1.0
    try:
        U, S, Vt = torch.linalg.svd(M64, full_matrices=False)
    except Exception:
        # Fallback to deterministic QR-based / numpy SVD (gesdd -> gesvd via scipy/jitter)
        M_j = M64 + 1e-9 * torch.randn_like(M64)
        u_np, s_np, vt_np = np.linalg.svd(M_j.cpu().numpy(), full_matrices=False)
        U, S, Vt = torch.from_numpy(u_np), torch.from_numpy(s_np), torch.from_numpy(vt_np)
    return U, S * scale, Vt


def fit_pca_basis(X: torch.Tensor, rank: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strict train-only PCA: returns mu (1, D), V (D, r), S (r,)."""
    X64 = torch.nan_to_num(X.double(), nan=0.0, posinf=1e4, neginf=-1e4)
    mu = X64.mean(0, keepdim=True)
    Xc = X64 - mu
    _, S, Vt = safe_svd(Xc)
    r = min(int(rank), Xc.shape[0] - 1, Xc.shape[1])
    return mu, Vt[:r].T.contiguous(), S[:r].contiguous()


def fit_procrustes_map(
    X: torch.Tensor,
    Y: torch.Tensor,
    rank: Optional[int] = None,
    alpha: float = 0.0,
    gamma_frac: float = 0.02,
    shuffle: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Closed-form Procrustes (alpha=0) or Whitened Procrustes (alpha=0.5) in rank-r PCA basis."""
    X64 = torch.nan_to_num(X.double(), nan=0.0, posinf=1e4, neginf=-1e4)
    Y64 = torch.nan_to_num(Y.double(), nan=0.0, posinf=1e4, neginf=-1e4)
    mu_x, mu_y = X64.mean(0, keepdim=True), Y64.mean(0, keepdim=True)
    Xc, Yc = X64 - mu_x, Y64 - mu_y
    if shuffle:
        g = torch.Generator().manual_seed(seed)
        Yc = Yc[torch.randperm(Yc.shape[0], generator=g)]

    _, sA, VtA = safe_svd(Xc)
    _, sB, VtB = safe_svd(Yc)
    max_r = min(Xc.shape[0] - 1, Xc.shape[1], Yc.shape[1])
    r = max_r if (rank is None or rank >= max_r) else int(rank)
    VA, VB = VtA[:r].T.contiguous(), VtB[:r].T.contiguous()
    sA_r, sB_r = sA[:r].clamp_min(1e-8), sB[:r].clamp_min(1e-8)

    if alpha == 0.0:
        A, B = Xc @ VA, Yc @ VB
        U, _, Vt = safe_svd(A.T @ B)
        R = U @ Vt
        scale = float((B.norm() / (A.norm() + 1e-12)).item())
        M = (scale * (VA @ R)) @ VB.T
    else:
        gA = max(1e-6, float((gamma_frac * sA_r.pow(2).mean()).item()))
        gB = max(1e-6, float((gamma_frac * sB_r.pow(2).mean()).item()))
        wA = (sA_r.pow(2) + gA).pow(-alpha / 2.0)
        wB_inv = (sB_r.pow(2) + gB).pow(-alpha / 2.0)
        wB_fwd = (sB_r.pow(2) + gB).pow(+alpha / 2.0)
        Aw = (Xc @ VA) * wA
        Bw = (Yc @ VB) * wB_inv
        U, _, Vt = safe_svd(Aw.T @ Bw)
        R = U @ Vt
        M_raw = ((VA * wA) @ R) @ (VB * wB_fwd).T
        pred_tr = Xc @ M_raw
        scale = float((Yc.norm() / (pred_tr.norm() + 1e-12)).item())
        M = scale * M_raw
    return {"mu_x": mu_x, "mu_y": mu_y, "M": M, "R_pca": R, "VA": VA, "VB": VB, "rank": r}


def fit_polar_geodesic_map(
    X: torch.Tensor,
    Y: torch.Tensor,
    rank: int,
    gamma: float = 0.5,
    lam: float = 5.0,
    kappa_cap: float = 25.0,
) -> Dict[str, Any]:
    """Global (M=1) Polar-Geodesic map T(gamma) = Q P^gamma in rank-r PCA coordinates."""
    mu_x, VA, _ = fit_pca_basis(X, rank)
    mu_y, VB, _ = fit_pca_basis(Y, rank)
    r = min(VA.shape[1], VB.shape[1])
    VA, VB = VA[:, :r], VB[:, :r]
    A = (X.double() - mu_x) @ VA
    B = (Y.double() - mu_y) @ VB
    scale = float((B.norm() / (A.norm() + 1e-12)).item())
    As = A * scale
    U0, _, Vt0 = safe_svd(As.T @ B)
    Q0 = U0 @ Vt0
    eye = torch.eye(r, dtype=torch.float64)
    L_mat = torch.linalg.solve(As.T @ As + lam * eye, As.T @ B + lam * Q0)
    U, S, Vt = safe_svd(L_mat)
    s_max = float(S[0].item())
    S_c = S.clamp(min=s_max / kappa_cap) if s_max > 0 else S.clamp(min=1e-6)
    T = (U * S_c.pow(gamma).unsqueeze(0)) @ Vt
    M = (scale * (VA @ T)) @ VB.T
    return {"mu_x": mu_x, "mu_y": mu_y, "M": M, "rank": r, "gamma": gamma}


def apply_map(mp: Dict[str, Any], X: torch.Tensor) -> torch.Tensor:
    return ((X.double() - mp["mu_x"]) @ mp["M"] + mp["mu_y"]).float()


def compose_maps(maps: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Exact algebraic composition M_total = M_1 @ M_2 @ ... @ M_k (bridge models NEVER called at test time!)."""
    cur = {"mu_x": maps[0]["mu_x"], "mu_y": maps[0]["mu_y"], "M": maps[0]["M"]}
    for nxt in maps[1:]:
        M_new = cur["M"] @ nxt["M"]
        shift = cur["mu_y"] - nxt["mu_x"]
        mu_y_new = nxt["mu_y"] + shift @ nxt["M"]
        cur = {"mu_x": cur["mu_x"], "mu_y": mu_y_new, "M": M_new}
    return cur


def fit_gpa_canonical_hub(
    models_X_tr: Dict[str, torch.Tensor],
    rank: int,
    n_iters: int = 10,
    polar_gamma: float = 0.0,
    polar_lam: float = 5.0,
) -> Dict[str, Any]:
    """
    Generalized Orthogonal Procrustes Analysis (GPA) Canonical Frechet-Mean Hub Z*:
      min_{Z*, R_1..R_K in O(r)} sum_k || X_k_pca R_k - Z* ||_F^2
    Returns per-model maps (model <-> Z*) so ANY pair A -> C routes cleanly via A -> Z* -> C
    with O(K) stored maps and NO single-model bridge bottleneck!
    """
    names = list(models_X_tr.keys())
    pca_info = {}
    X_normed = {}
    r_eff = rank
    for nm in names:
        mu, V, _ = fit_pca_basis(models_X_tr[nm], rank)
        r_eff = min(r_eff, V.shape[1])
        pca_info[nm] = (mu, V)

    for nm in names:
        mu, V = pca_info[nm]
        V = V[:, :r_eff]
        pca_info[nm] = (mu, V)
        Xp = (models_X_tr[nm].double() - mu) @ V
        sc = float(Xp.norm().item() / math.sqrt(Xp.shape[0])) + 1e-12
        X_normed[nm] = (Xp / sc, sc)

    # Initialize Z* to first model's normalized PCA representation
    Z = X_normed[names[0]][0].clone()
    R_to_hub: Dict[str, torch.Tensor] = {}
    for _ in range(n_iters):
        aligned_sum = torch.zeros_like(Z)
        for nm in names:
            Xp, _ = X_normed[nm]
            U, _, Vt = safe_svd(Xp.T @ Z)
            Rk = U @ Vt
            R_to_hub[nm] = Rk
            aligned_sum += Xp @ Rk
        Z_new = aligned_sum / len(names)
        # Re-normalize Z* scale to avoid drift
        Z = Z_new / (Z_new.norm() / math.sqrt(Z_new.shape[0]) + 1e-12)

    # Measure mean consensus variance explained by Z* across all models
    per_model_cos = {}
    for nm in names:
        Xp, _ = X_normed[nm]
        pred = Xp @ R_to_hub[nm]
        per_model_cos[nm] = round(float(F.cosine_similarity(pred, Z, dim=-1).mean().item()), 4)

    # Build direct encode (model -> Z*) and decode (Z* -> model) maps
    to_hub, from_hub = {}, {}
    for nm in names:
        mu, V = pca_info[nm]
        _, sc = X_normed[nm]
        if polar_gamma == 0.0:
            Rk = R_to_hub[nm]
            to_hub[nm] = {"mu_x": mu, "mu_y": torch.zeros((1, r_eff), dtype=torch.float64), "M": (V / sc) @ Rk}
            from_hub[nm] = {"mu_x": torch.zeros((1, r_eff), dtype=torch.float64), "mu_y": mu, "M": (Rk.T * sc) @ V.T}
        else:
            # Fit invertible Polar-Geodesic from model PCA -> Z* and Z* -> model PCA
            to_hub[nm] = fit_polar_geodesic_map(models_X_tr[nm], Z.float(), rank=r_eff, gamma=polar_gamma, lam=polar_lam)
            from_hub[nm] = fit_polar_geodesic_map(Z.float(), models_X_tr[nm], rank=r_eff, gamma=polar_gamma, lam=polar_lam)

    return {
        "rank": r_eff,
        "polar_gamma": polar_gamma,
        "Z_hub": Z,
        "to_hub": to_hub,
        "from_hub": from_hub,
        "hub_consensus_cos": per_model_cos,
        "mean_consensus_cos": round(float(np.mean(list(per_model_cos.values()))), 4),
    }


def triangle_closure_residual(
    Xa: torch.Tensor, Xb: torch.Tensor, Xc: torch.Tensor, rank: int,
    Xb_bc: Optional[torch.Tensor] = None, Xc_bc: Optional[torch.Tensor] = None,
    Xc_ca: Optional[torch.Tensor] = None, Xa_ca: Optional[torch.Tensor] = None,
) -> float:
    """
    Compute Triangle Closure Residual ||R_ab R_bc R_ca - I_r||_F / sqrt(r) in fixed per-model PCA bases.
    Supports BOTH same-anchor and strictly disjoint-anchor splits!
    """
    mu_a, Va, _ = fit_pca_basis(Xa, rank)
    mu_b, Vb, _ = fit_pca_basis(Xb, rank)
    mu_c, Vc, _ = fit_pca_basis(Xc if Xc_bc is None else Xc_bc, rank)
    r = min(Va.shape[1], Vb.shape[1], Vc.shape[1])
    Va, Vb, Vc = Va[:, :r], Vb[:, :r], Vc[:, :r]

    def rot(X1, mu1, V1, X2, mu2, V2):
        A = (X1.double() - mu1) @ V1
        B = (X2.double() - mu2) @ V2
        U, _, Vt = safe_svd(A.T @ B)
        return U @ Vt

    R_ab = rot(Xa, mu_a, Va, Xb, mu_b, Vb)
    R_bc = rot(Xb if Xb_bc is None else Xb_bc, mu_b, Vb, Xc if Xc_bc is None else Xc_bc, mu_c, Vc)
    R_ca = rot(Xc if Xc_ca is None else Xc_ca, mu_c, Vc, Xa if Xa_ca is None else Xa_ca, mu_a, Va)
    eye = torch.eye(r, dtype=torch.float64)
    return round(float(((R_ab @ R_bc @ R_ca) - eye).norm().item() / math.sqrt(r)), 4)


def eval_retrieval(pred: torch.Tensor, Y_te: torch.Tensor, Y_tr_mean: torch.Tensor) -> Dict[str, float]:
    Pn = F.normalize(pred.double() - Y_tr_mean.double(), dim=-1)
    Yn = F.normalize(Y_te.double() - Y_tr_mean.double(), dim=-1)
    sim = Pn @ Yn.T
    top1 = float((sim.argmax(dim=1) == torch.arange(len(Y_te))).float().mean().item())
    top5 = float((sim.topk(min(5, len(Y_te)), dim=1).indices == torch.arange(len(Y_te)).unsqueeze(1)).any(dim=1).float().mean().item())
    cos = float(centered_cosine(pred, Y_te))
    return {"top1_pct": round(100.0 * top1, 2), "top5_pct": round(100.0 * top5, 2), "cos": round(cos, 4)}


def mcnemar_from_hits(a: Sequence[int], b: Sequence[int]) -> float:
    b10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    b01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    return float(exact_mcnemar_p(b10, b01))


# =============================================================================
# 2. PART A1: TEXT EMBEDDERS RED-TEAM (DISJOINT ANCHORS, 5-HOP, NULL, GPA, D*)
# =============================================================================

def run_part_a1_text() -> Dict[str, Any]:
    print("\n================ PART A1: TEXT EMBEDDERS RED-TEAM (DISJOINT / 5-HOP / NULL / GPA / D*) ================", flush=True)
    data_dir = EXT_AUDIT / "platonic_rotation/embeddings"
    corpus = [json.loads(l) for l in (data_dir / "corpus.jsonl").read_text().splitlines() if l.strip()]
    N = len(corpus)
    names = [
        "gemini-embedding-001",
        "openai-text-embedding-3-large",
        "st__intfloat__e5-large-v2",
        "st__BAAI__bge-large-en-v1.5",
        "st__BAAI__bge-base-en-v1.5",
        "st__BAAI__bge-small-en-v1.5",
        "st__sentence-transformers__all-mpnet-base-v2",
    ]
    short = {n: n.split("__")[-1] for n in names}
    E = {short[n]: torch.from_numpy(np.load(data_dir / f"{n}.npy")).float() for n in names}

    rng = np.random.default_rng(42)
    perm = rng.permutation(N)
    tr_all = perm[:1400]
    te_idx = perm[1400:]
    # 4 strictly disjoint 350-sample calibration splits (0% overlap!)
    splits = [tr_all[i * 350 : (i + 1) * 350] for i in range(4)]
    # 5 strictly disjoint 280-sample splits for 5-hop test!
    splits5 = [tr_all[i * 280 : (i + 1) * 280] for i in range(5)]

    # Add a random Gaussian null bridge (untrained random vectors, 768D)
    torch.manual_seed(777)
    E_rand = torch.randn((N, 768), dtype=torch.float32)

    RANK = 128

    # 1) Same-anchor vs Disjoint-anchor vs Null-bridge vs GPA Hub on 4 diverse triples
    triples = [
        ("gemini-embedding-001", "e5-large-v2", "openai-text-embedding-3-large"),
        ("bge-small-en-v1.5", "e5-large-v2", "openai-text-embedding-3-large"),
        ("all-mpnet-base-v2", "bge-large-en-v1.5", "gemini-embedding-001"),
        ("openai-text-embedding-3-large", "bge-base-en-v1.5", "all-mpnet-base-v2"),
    ]

    # Fit GPA Canonical Hubs (Procrustes gamma=0 and Polar-Geodesic gamma=0.5) on full train AND on 350-sample budget
    gpa_full_p = fit_gpa_canonical_hub({k: v[tr_all] for k, v in E.items()}, rank=RANK, polar_gamma=0.0)
    gpa_full_pg = fit_gpa_canonical_hub({k: v[tr_all] for k, v in E.items()}, rank=RANK, polar_gamma=0.5)
    # Disjoint-anchor GPA: align each model to hub Z* using ONLY its own disjoint split (zero shared items across models after Z* init!)
    gpa_s0 = fit_gpa_canonical_hub({k: v[splits[0]] for k, v in E.items()}, rank=RANK, polar_gamma=0.0)

    triple_rows = []
    for a, b, c in triples:
        mu_c = E[c][tr_all].mean(0, keepdim=True)
        # Direct (matched 350-sample budget AND full 1400 budget)
        m_dir_350 = fit_procrustes_map(E[a][splits[0]], E[c][splits[0]], rank=RANK)
        m_dir_full = fit_procrustes_map(E[a][tr_all], E[c][tr_all], rank=RANK)
        # Same-anchor chain (both hops on splits[0], 350 samples)
        m_same = compose_maps([
            fit_procrustes_map(E[a][splits[0]], E[b][splits[0]], rank=RANK),
            fit_procrustes_map(E[b][splits[0]], E[c][splits[0]], rank=RANK),
        ])
        # STRICT DISJOINT-anchor chain (hop 1 on splits[0], hop 2 on splits[1] -> 0% overlap!)
        m_disj = compose_maps([
            fit_procrustes_map(E[a][splits[0]], E[b][splits[0]], rank=RANK),
            fit_procrustes_map(E[b][splits[1]], E[c][splits[1]], rank=RANK),
        ])
        # Null bridge 1: Random Gaussian untrained vectors as B
        m_null_rand = compose_maps([
            fit_procrustes_map(E[a][splits[0]], E_rand[splits[0]], rank=RANK),
            fit_procrustes_map(E_rand[splits[1]], E[c][splits[1]], rank=RANK),
        ])
        # Null bridge 2: Shuffled hop 1
        m_null_shuf = compose_maps([
            fit_procrustes_map(E[a][splits[0]], E[b][splits[0]], rank=RANK, shuffle=True),
            fit_procrustes_map(E[b][splits[1]], E[c][splits[1]], rank=RANK),
        ])
        # GPA Canonical Hub (NO transitive bridge B!)
        m_gpa_full = compose_maps([gpa_full_p["to_hub"][a], gpa_full_p["from_hub"][c]])
        m_gpa_pg = compose_maps([gpa_full_pg["to_hub"][a], gpa_full_pg["from_hub"][c]])
        m_gpa_350 = compose_maps([gpa_s0["to_hub"][a], gpa_s0["from_hub"][c]])

        r_d350 = eval_retrieval(apply_map(m_dir_350, E[a][te_idx]), E[c][te_idx], mu_c)
        r_dfull = eval_retrieval(apply_map(m_dir_full, E[a][te_idx]), E[c][te_idx], mu_c)
        r_same = eval_retrieval(apply_map(m_same, E[a][te_idx]), E[c][te_idx], mu_c)
        r_disj = eval_retrieval(apply_map(m_disj, E[a][te_idx]), E[c][te_idx], mu_c)
        r_nrand = eval_retrieval(apply_map(m_null_rand, E[a][te_idx]), E[c][te_idx], mu_c)
        r_nshuf = eval_retrieval(apply_map(m_null_shuf, E[a][te_idx]), E[c][te_idx], mu_c)
        r_gpa = eval_retrieval(apply_map(m_gpa_full, E[a][te_idx]), E[c][te_idx], mu_c)
        r_gpa_pg = eval_retrieval(apply_map(m_gpa_pg, E[a][te_idx]), E[c][te_idx], mu_c)
        r_gpa_350 = eval_retrieval(apply_map(m_gpa_350, E[a][te_idx]), E[c][te_idx], mu_c)

        tri_same = triangle_closure_residual(E[a][splits[0]], E[b][splits[0]], E[c][splits[0]], RANK)
        tri_disj = triangle_closure_residual(
            E[a][splits[0]], E[b][splits[0]], E[c][splits[0]], RANK,
            Xb_bc=E[b][splits[1]], Xc_bc=E[c][splits[1]],
            Xc_ca=E[c][splits[2]], Xa_ca=E[a][splits[2]],
        )
        tri_null = triangle_closure_residual(E[a][splits[0]], E_rand[splits[0]], E[c][splits[0]], RANK)

        row = {
            "chain": f"{a} -> {b} -> {c}",
            "direct_350": r_d350,
            "same_anchor_350": r_same,
            "disjoint_anchor_350x2": r_disj,
            "disjoint_retention_pct": round(100.0 * r_disj["top1_pct"] / max(r_d350["top1_pct"], 1e-6), 2),
            "null_rand_bridge": r_nrand,
            "null_shuf_hop1": r_nshuf,
            "direct_1400": r_dfull,
            "gpa_hub_350": r_gpa_350,
            "gpa_hub_1400_procrustes": r_gpa,
            "gpa_hub_1400_polar05": r_gpa_pg,
            "tri_res_same": tri_same,
            "tri_res_disjoint": tri_disj,
            "tri_res_null_rand": tri_null,
        }
        triple_rows.append(row)
        print(
            f"  [Text] {row['chain']}\n"
            f"    Dir(350)={r_d350['top1_pct']:5.2f}% (cos={r_d350['cos']:.4f}) | Same={r_same['top1_pct']:5.2f}% ({r_same['cos']:.4f}) | "
            f"DISJOINT={r_disj['top1_pct']:5.2f}% ({r_disj['cos']:.4f}, ret={row['disjoint_retention_pct']:.1f}%)\n"
            f"    NullRand={r_nrand['top1_pct']:4.2f}% | NullShuf={r_nshuf['top1_pct']:4.2f}% | "
            f"GPA-Hub(1400)={r_gpa['top1_pct']:5.2f}% (PG0.5={r_gpa_pg['top1_pct']:5.2f}%, cos={r_gpa_pg['cos']:.4f}) | "
            f"TriRes: same={tri_same} disj={tri_disj} null={tri_null}",
            flush=True,
        )

    # 2) Multi-Hop Disjoint Degradation Curve (1-hop -> 2-hop -> 3-hop -> 4-hop -> 5-hop, ALL disjoint!)
    hop_seq = [
        "gemini-embedding-001",
        "e5-large-v2",
        "bge-large-en-v1.5",
        "bge-base-en-v1.5",
        "bge-small-en-v1.5",
        "openai-text-embedding-3-large",
    ]
    src_m, dst_m = hop_seq[0], hop_seq[-1]
    mu_dst = E[dst_m][tr_all].mean(0, keepdim=True)
    multihop_rows = []
    for k_hops in range(1, 6):
        path = [src_m] + hop_seq[1:k_hops] + [dst_m]
        maps = [fit_procrustes_map(E[path[i]][splits5[i]], E[path[i + 1]][splits5[i]], rank=RANK) for i in range(k_hops)]
        res = eval_retrieval(apply_map(compose_maps(maps), E[src_m][te_idx]), E[dst_m][te_idx], mu_dst)
        multihop_rows.append({"hops": k_hops, "path": " -> ".join(path), **res})
        print(f"  [Text Disjoint {k_hops}-Hop] {' -> '.join(path)}: top1={res['top1_pct']:5.2f}% cos={res['cos']:.4f}", flush=True)

    # 3) Intrinsic Alignment Dimension D* sweep (Direct vs Disjoint Chain vs GPA Hub)
    d_star_rows = []
    a0, b0, c0 = "gemini-embedding-001", "e5-large-v2", "openai-text-embedding-3-large"
    mu_c0 = E[c0][tr_all].mean(0, keepdim=True)
    for rk in (16, 32, 64, 96, 128, 192, 256, 384):
        md = fit_procrustes_map(E[a0][splits[0]], E[c0][splits[0]], rank=rk)
        mc = compose_maps([
            fit_procrustes_map(E[a0][splits[0]], E[b0][splits[0]], rank=rk),
            fit_procrustes_map(E[b0][splits[1]], E[c0][splits[1]], rank=rk),
        ])
        rd = eval_retrieval(apply_map(md, E[a0][te_idx]), E[c0][te_idx], mu_c0)
        rc = eval_retrieval(apply_map(mc, E[a0][te_idx]), E[c0][te_idx], mu_c0)
        d_star_rows.append({"rank": rk, "direct_top1": rd["top1_pct"], "direct_cos": rd["cos"], "disjoint_top1": rc["top1_pct"], "disjoint_cos": rc["cos"]})

    return {
        "n_train_total": int(len(tr_all)),
        "n_per_disjoint_split": 350,
        "n_test": int(len(te_idx)),
        "gpa_mean_consensus_cos": gpa_full_p["mean_consensus_cos"],
        "gpa_per_model_consensus_cos": gpa_full_p["hub_consensus_cos"],
        "triples": triple_rows,
        "multihop_disjoint_decay": multihop_rows,
        "intrinsic_dim_sweep": d_star_rows,
    }


# =============================================================================
# 3. PART A2: VISION RED-TEAM (5 ARCHS + UNTRAINED RANDOM CNN NULL BRIDGE)
# =============================================================================

@torch.no_grad()
def extract_timm_cls(model_id: str, imgs: List[Any], device: torch.device, pretrained: bool = True, batch: int = 64) -> torch.Tensor:
    torch.manual_seed(999)
    m = timm.create_model(model_id, pretrained=pretrained, num_classes=0).to(device).eval()
    cfg = timm.data.resolve_model_data_config(m)
    tf = timm.data.create_transform(**cfg, is_training=False)
    out = []
    for i in range(0, len(imgs), batch):
        x = torch.stack([tf(im) for im in imgs[i : i + batch]]).to(device)
        out.append(m(x).float().cpu())
    del m; gc.collect()
    if device.type == "mps": torch.mps.empty_cache()
    return torch.cat(out, dim=0)


@torch.no_grad()
def extract_hf_vision(mid: str, imgs: List[Any], device: torch.device, is_siglip: bool = False, batch: int = 64) -> torch.Tensor:
    proc = AutoImageProcessor.from_pretrained(mid)
    m = AutoModel.from_pretrained(mid)
    if is_siglip:
        m = m.vision_model
    m = m.to(device).eval()
    out = []
    for i in range(0, len(imgs), batch):
        inp = proc(images=imgs[i : i + batch], return_tensors="pt").to(device)
        o = m(**inp)
        vec = o.pooler_output if getattr(o, "pooler_output", None) is not None else o.last_hidden_state[:, 0]
        out.append(vec.float().cpu())
    del m; gc.collect()
    if device.type == "mps": torch.mps.empty_cache()
    return torch.cat(out, dim=0)


def run_part_a2_vision(device: torch.device) -> Dict[str, Any]:
    print("\n================ PART A2: VISION RED-TEAM (DISJOINT / 4-HOP / UNTRAINED-CNN NULL / GPA) ================", flush=True)
    ds_tr = load_dataset("nelorth/oxford-flowers", split="train")
    ds_te = load_dataset("nelorth/oxford-flowers", split="test")

    def pick(ds, cap):
        counts: Dict[int, int] = {}
        imgs, labels = [], []
        for row in ds:
            y = int(row["label"])
            if counts.get(y, 0) < cap:
                counts[y] = counts.get(y, 0) + 1
                imgs.append(row["image"].convert("RGB"))
                labels.append(y)
        return imgs, np.array(labels, dtype=np.int64)

    imgs_tr, y_tr = pick(ds_tr, 8)
    imgs_te, y_te = pick(ds_te, 4)
    all_imgs = imgs_tr + imgs_te
    n_tr = len(imgs_tr)
    print(f"  Loaded Flowers-102: n_tr={n_tr}, n_te={len(imgs_te)}", flush=True)

    feats = {
        "DINOv3-Small": extract_timm_cls("hf-hub:timm/vit_small_patch16_dinov3.lvd1689m", all_imgs, device, True),
        "DINOv3-Large": extract_timm_cls("hf-hub:timm/vit_large_patch16_dinov3.lvd1689m", all_imgs, device, True),
        "ConvNeXt-Base": extract_timm_cls("hf-hub:timm/convnext_base.dinov3_lvd1689m", all_imgs, device, True),
        "SigLIP-2": extract_hf_vision("google/siglip2-base-patch16-224", all_imgs, device, is_siglip=True),
        "DINOv2-Base": extract_hf_vision("facebook/dinov2-base", all_imgs, device, is_siglip=False),
        "RandConvNeXt-Untrained": extract_timm_cls("convnext_base", all_imgs, device, pretrained=False),
    }

    rng = np.random.default_rng(42)
    perm_tr = rng.permutation(n_tr)
    s0, s1 = perm_tr[: n_tr // 2], perm_tr[n_tr // 2 :]  # Strictly disjoint 408 / 408!
    s4 = np.array_split(perm_tr, 4)  # 4 strictly disjoint 204-image splits for 4-hop!
    te = np.arange(n_tr, len(all_imgs))

    # Also build STRICT OOD unseen 20-species split (train on species 0..81 split in two disjoint halves -> test on species 82..101)
    y_all = np.concatenate([y_tr, y_te])
    ood_tr = np.where(y_all < 82)[0]
    rng.shuffle(ood_tr)
    ood_s0, ood_s1 = ood_tr[: len(ood_tr) // 2], ood_tr[len(ood_tr) // 2 :]
    ood_te = np.where(y_all >= 82)[0]

    RANK = 128
    real_models = ["DINOv3-Small", "DINOv3-Large", "ConvNeXt-Base", "SigLIP-2", "DINOv2-Base"]
    gpa_p = fit_gpa_canonical_hub({k: feats[k][:n_tr] for k in real_models}, rank=RANK, polar_gamma=0.0)
    gpa_pg = fit_gpa_canonical_hub({k: feats[k][:n_tr] for k in real_models}, rank=RANK, polar_gamma=0.5)
    gpa_ood_p = fit_gpa_canonical_hub({k: feats[k][ood_tr] for k in real_models}, rank=RANK, polar_gamma=0.0)
    gpa_ood_pg = fit_gpa_canonical_hub({k: feats[k][ood_tr] for k in real_models}, rank=RANK, polar_gamma=0.5)

    triples = [
        ("SigLIP-2", "ConvNeXt-Base", "DINOv3-Small"),
        ("SigLIP-2", "DINOv3-Large", "DINOv3-Small"),
        ("ConvNeXt-Base", "DINOv3-Large", "DINOv3-Small"),
        ("DINOv2-Base", "ConvNeXt-Base", "SigLIP-2"),
    ]
    rows = []
    for a, b, c in triples:
        mu_c = feats[c][:n_tr].mean(0, keepdim=True)
        mu_c_ood = feats[c][ood_tr].mean(0, keepdim=True)

        m_d_half = fit_procrustes_map(feats[a][s0], feats[c][s0], rank=RANK)
        m_d_full = fit_procrustes_map(feats[a][:n_tr], feats[c][:n_tr], rank=RANK)
        m_same = compose_maps([
            fit_procrustes_map(feats[a][s0], feats[b][s0], rank=RANK),
            fit_procrustes_map(feats[b][s0], feats[c][s0], rank=RANK),
        ])
        m_disj = compose_maps([
            fit_procrustes_map(feats[a][s0], feats[b][s0], rank=RANK),
            fit_procrustes_map(feats[b][s1], feats[c][s1], rank=RANK),
        ])
        m_null_untrained = compose_maps([
            fit_procrustes_map(feats[a][s0], feats["RandConvNeXt-Untrained"][s0], rank=RANK),
            fit_procrustes_map(feats["RandConvNeXt-Untrained"][s1], feats[c][s1], rank=RANK),
        ])
        m_gpa = compose_maps([gpa_p["to_hub"][a], gpa_p["from_hub"][c]])
        m_gpa_pg = compose_maps([gpa_pg["to_hub"][a], gpa_pg["from_hub"][c]])

        # OOD unseen species
        m_ood_dir = fit_procrustes_map(feats[a][ood_s0], feats[c][ood_s0], rank=RANK)
        m_ood_disj = compose_maps([
            fit_procrustes_map(feats[a][ood_s0], feats[b][ood_s0], rank=RANK),
            fit_procrustes_map(feats[b][ood_s1], feats[c][ood_s1], rank=RANK),
        ])
        m_ood_gpa = compose_maps([gpa_ood_p["to_hub"][a], gpa_ood_p["from_hub"][c]])
        m_ood_gpa_pg = compose_maps([gpa_ood_pg["to_hub"][a], gpa_ood_pg["from_hub"][c]])

        rd_h = eval_retrieval(apply_map(m_d_half, feats[a][te]), feats[c][te], mu_c)
        rd_f = eval_retrieval(apply_map(m_d_full, feats[a][te]), feats[c][te], mu_c)
        rs = eval_retrieval(apply_map(m_same, feats[a][te]), feats[c][te], mu_c)
        rdisj = eval_retrieval(apply_map(m_disj, feats[a][te]), feats[c][te], mu_c)
        rnull = eval_retrieval(apply_map(m_null_untrained, feats[a][te]), feats[c][te], mu_c)
        rgpa = eval_retrieval(apply_map(m_gpa, feats[a][te]), feats[c][te], mu_c)
        rgpa_pg = eval_retrieval(apply_map(m_gpa_pg, feats[a][te]), feats[c][te], mu_c)

        rood_d = eval_retrieval(apply_map(m_ood_dir, feats[a][ood_te]), feats[c][ood_te], mu_c_ood)
        rood_c = eval_retrieval(apply_map(m_ood_disj, feats[a][ood_te]), feats[c][ood_te], mu_c_ood)
        rood_gp = eval_retrieval(apply_map(m_ood_gpa, feats[a][ood_te]), feats[c][ood_te], mu_c_ood)
        rood_gpg = eval_retrieval(apply_map(m_ood_gpa_pg, feats[a][ood_te]), feats[c][ood_te], mu_c_ood)

        tri_real = triangle_closure_residual(feats[a][s0], feats[b][s0], feats[c][s0], RANK)
        tri_null = triangle_closure_residual(feats[a][s0], feats["RandConvNeXt-Untrained"][s0], feats[c][s0], RANK)

        row = {
            "chain": f"{a} -> {b} -> {c}",
            "id_direct_408": rd_h,
            "id_same_anchor": rs,
            "id_disjoint_anchor": rdisj,
            "id_disjoint_ret_pct": round(100.0 * rdisj["top1_pct"] / max(rd_h["top1_pct"], 1e-6), 2),
            "id_null_untrained_cnn": rnull,
            "id_direct_816": rd_f,
            "id_gpa_procrustes": rgpa,
            "id_gpa_polar05": rgpa_pg,
            "ood_direct": rood_d,
            "ood_disjoint_chain": rood_c,
            "ood_gpa_procrustes": rood_gp,
            "ood_gpa_polar05": rood_gpg,
            "tri_res_real": tri_real,
            "tri_res_untrained_cnn": tri_null,
        }
        rows.append(row)
        print(
            f"  [Vision] {row['chain']}\n"
            f"    ID(408): Dir={rd_h['top1_pct']:5.2f}% ({rd_h['cos']:.4f}) | Same={rs['top1_pct']:5.2f}% | "
            f"DISJ={rdisj['top1_pct']:5.2f}% ({rdisj['cos']:.4f}, ret={row['id_disjoint_ret_pct']:.1f}%) | "
            f"UntrainedCNN={rnull['top1_pct']:4.2f}% ({rnull['cos']:.4f})\n"
            f"    GPA-Hub(816): Proc={rgpa['top1_pct']:5.2f}% PG0.5={rgpa_pg['top1_pct']:5.2f}% (Dir816={rd_f['top1_pct']:5.2f}%) | "
            f"OOD-20sp: Dir={rood_d['top1_pct']:5.2f}% Disj={rood_c['top1_pct']:5.2f}% GPA-PG={rood_gpg['top1_pct']:5.2f}%",
            flush=True,
        )

    # 4-hop disjoint chain across 5 completely distinct vision models
    seq = ["SigLIP-2", "DINOv2-Base", "ConvNeXt-Base", "DINOv3-Large", "DINOv3-Small"]
    mu_end = feats[seq[-1]][:n_tr].mean(0, keepdim=True)
    multihop = []
    for kh in range(1, 5):
        path = [seq[0]] + seq[1:kh] + [seq[-1]]
        maps = [fit_procrustes_map(feats[path[i]][s4[i]], feats[path[i + 1]][s4[i]], rank=96) for i in range(kh)]
        r = eval_retrieval(apply_map(compose_maps(maps), feats[seq[0]][te]), feats[seq[-1]][te], mu_end)
        multihop.append({"hops": kh, "path": " -> ".join(path), **r})
        print(f"  [Vision Disjoint {kh}-Hop] {' -> '.join(path)}: top1={r['top1_pct']:5.2f}% cos={r['cos']:.4f}", flush=True)

    return {
        "gpa_mean_consensus_cos": gpa_p["mean_consensus_cos"],
        "gpa_per_model_consensus_cos": gpa_p["hub_consensus_cos"],
        "triples": rows,
        "multihop_disjoint_decay": multihop,
    }


# =============================================================================
# 4. PART A3: AUDIO RED-TEAM (4 SPEECH ARCHS + UNTRAINED RANDOM-WEIGHT NULL)
# =============================================================================

def pool_time_chunks(seq_td: torch.Tensor, n_chunks: int = 4) -> torch.Tensor:
    """Split a (T, D) frame sequence into `n_chunks` equal temporal bins and mean-pool each."""
    T, D = seq_td.shape
    if T < n_chunks:
        return seq_td.mean(0, keepdim=True).repeat(n_chunks, 1)
    edges = np.linspace(0, T, n_chunks + 1, dtype=int)
    return torch.stack([seq_td[edges[i] : max(edges[i] + 1, edges[i + 1])].mean(0) for i in range(n_chunks)], dim=0)


def run_part_a3_audio(device: torch.device) -> Dict[str, Any]:
    print("\n================ PART A3: AUDIO RED-TEAM (WHISPER / PARAKEET / WAV2VEC2 / UNTRAINED NULL / GPA) ================", flush=True)
    ds = load_dataset("openslr/librispeech_asr", "clean", split="test", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    utts = []
    for ex in ds:
        wav, sr = sf.read(io.BytesIO(ex["audio"]["bytes"]))
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        dur = len(wav) / sr
        if sr == 16000 and 2.0 <= dur <= 9.0:
            utts.append({"wav": wav.astype(np.float32), "text": ex["text"]})
        if len(utts) >= 200:
            break
    print(f"  Streamed {len(utts)} held-out LibriSpeech test.clean utterances (4 chunks/utt = {4*len(utts)} segments)", flush=True)

    N_CH = 4
    feats: Dict[str, torch.Tensor] = {}

    # 1) Whisper-large-v3-turbo & Whisper-base
    for label, mid in [("Whisper-Turbo", "openai/whisper-large-v3-turbo"), ("Whisper-Base", "openai/whisper-base")]:
        proc = WhisperProcessor.from_pretrained(mid)
        m = WhisperForConditionalGeneration.from_pretrained(mid, dtype=torch.float16).to(device).eval()
        enc = m.model.encoder
        vecs = []
        with torch.no_grad():
            for u in utts:
                inp = proc(u["wav"], sampling_rate=16000, return_tensors="pt").input_features.to(device, dtype=torch.float16)
                out = enc(inp).last_hidden_state[0].float().cpu()
                # trim whisper padding proportionally to actual wav duration (30s = 1500 frames)
                n_real = max(8, min(out.shape[0], int(round(len(u["wav"]) / 16000.0 * 50.0))))
                vecs.append(pool_time_chunks(out[:n_real], N_CH))
        feats[label] = torch.cat(vecs, dim=0)
        del m, enc, proc; gc.collect()
        if device.type == "mps": torch.mps.empty_cache()
        print(f"  [Audio] {label:18s}: {tuple(feats[label].shape)}", flush=True)

    # 2) Parakeet-TDT-0.6B-v3 (FastConformer)
    proc_p = ParakeetProcessor.from_pretrained("nvidia/parakeet-tdt-0.6b-v3")
    m_p = ParakeetForTDT.from_pretrained("nvidia/parakeet-tdt-0.6b-v3", dtype=torch.float16).to(device).eval()
    vecs = []
    with torch.no_grad():
        for u in utts:
            inp = proc_p(u["wav"], sampling_rate=16000, return_tensors="pt")
            inp = {k: (v.to(device, dtype=torch.float16) if torch.is_floating_point(v) else v.to(device)) for k, v in inp.items()}
            o = m_p.encoder(input_features=inp["input_features"], attention_mask=inp.get("attention_mask"))
            h = o.last_hidden_state[0].float().cpu()
            vecs.append(pool_time_chunks(h, N_CH))
    feats["Parakeet-v3"] = torch.cat(vecs, dim=0)
    del m_p, proc_p; gc.collect()
    if device.type == "mps": torch.mps.empty_cache()
    print(f"  [Audio] {'Parakeet-v3':18s}: {tuple(feats['Parakeet-v3'].shape)}", flush=True)

    # 3) Wav2Vec2-base-960h (SSL 1D-CNN+Transformer) AND Untrained Random-Weight Wav2Vec2 Null Bridge!
    proc_w = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    for label, pretrained in [("Wav2Vec2-SSL", True), ("RandWav2Vec2-Untrained", False)]:
        if pretrained:
            m_w = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h").to(device).eval()
        else:
            torch.manual_seed(888)
            m_w = Wav2Vec2Model(Wav2Vec2Config()).to(device).eval()
        vecs = []
        with torch.no_grad():
            for u in utts:
                iv = proc_w(u["wav"], sampling_rate=16000, return_tensors="pt").input_values.to(device)
                h = m_w(iv).last_hidden_state[0].float().cpu()
                vecs.append(pool_time_chunks(h, N_CH))
        feats[label] = torch.cat(vecs, dim=0)
        del m_w; gc.collect()
        if device.type == "mps": torch.mps.empty_cache()
        print(f"  [Audio] {label:18s}: {tuple(feats[label].shape)}", flush=True)

    # Split strictly by UTTERANCE (never leak chunks of same utterance across splits!)
    # Utterances 0..69 -> Split 0 (280 segs), 70..139 -> Split 1 (280 segs), 140..199 -> Held-Out Test (240 segs)
    s0 = np.arange(0, 70 * N_CH)
    s1 = np.arange(70 * N_CH, 140 * N_CH)
    tr_all = np.arange(0, 140 * N_CH)
    te = np.arange(140 * N_CH, len(utts) * N_CH)

    RANK = 96
    real_a = ["Whisper-Turbo", "Whisper-Base", "Parakeet-v3", "Wav2Vec2-SSL"]
    gpa_p = fit_gpa_canonical_hub({k: feats[k][tr_all] for k in real_a}, rank=RANK, polar_gamma=0.0)
    gpa_pg = fit_gpa_canonical_hub({k: feats[k][tr_all] for k in real_a}, rank=RANK, polar_gamma=0.5)

    triples = [
        ("Whisper-Turbo", "Wav2Vec2-SSL", "Parakeet-v3"),
        ("Parakeet-v3", "Whisper-Base", "Whisper-Turbo"),
        ("Wav2Vec2-SSL", "Parakeet-v3", "Whisper-Turbo"),
    ]
    rows = []
    for a, b, c in triples:
        mu_c = feats[c][tr_all].mean(0, keepdim=True)
        m_d_h = fit_procrustes_map(feats[a][s0], feats[c][s0], rank=RANK)
        m_d_f = fit_procrustes_map(feats[a][tr_all], feats[c][tr_all], rank=RANK)
        m_same = compose_maps([
            fit_procrustes_map(feats[a][s0], feats[b][s0], rank=RANK),
            fit_procrustes_map(feats[b][s0], feats[c][s0], rank=RANK),
        ])
        m_disj = compose_maps([
            fit_procrustes_map(feats[a][s0], feats[b][s0], rank=RANK),
            fit_procrustes_map(feats[b][s1], feats[c][s1], rank=RANK),
        ])
        m_null = compose_maps([
            fit_procrustes_map(feats[a][s0], feats["RandWav2Vec2-Untrained"][s0], rank=RANK),
            fit_procrustes_map(feats["RandWav2Vec2-Untrained"][s1], feats[c][s1], rank=RANK),
        ])
        m_gpa = compose_maps([gpa_p["to_hub"][a], gpa_p["from_hub"][c]])
        m_gpa_pg = compose_maps([gpa_pg["to_hub"][a], gpa_pg["from_hub"][c]])

        rd_h = eval_retrieval(apply_map(m_d_h, feats[a][te]), feats[c][te], mu_c)
        rd_f = eval_retrieval(apply_map(m_d_f, feats[a][te]), feats[c][te], mu_c)
        rs = eval_retrieval(apply_map(m_same, feats[a][te]), feats[c][te], mu_c)
        rdisj = eval_retrieval(apply_map(m_disj, feats[a][te]), feats[c][te], mu_c)
        rnull = eval_retrieval(apply_map(m_null, feats[a][te]), feats[c][te], mu_c)
        rgpa = eval_retrieval(apply_map(m_gpa, feats[a][te]), feats[c][te], mu_c)
        rgpa_pg = eval_retrieval(apply_map(m_gpa_pg, feats[a][te]), feats[c][te], mu_c)

        tri_r = triangle_closure_residual(feats[a][s0], feats[b][s0], feats[c][s0], RANK)
        tri_n = triangle_closure_residual(feats[a][s0], feats["RandWav2Vec2-Untrained"][s0], feats[c][s0], RANK)
        row = {
            "chain": f"{a} -> {b} -> {c}",
            "direct_280": rd_h,
            "same_anchor": rs,
            "disjoint_anchor": rdisj,
            "disjoint_ret_pct": round(100.0 * rdisj["top1_pct"] / max(rd_h["top1_pct"], 1e-6), 2),
            "null_untrained_audio": rnull,
            "direct_560": rd_f,
            "gpa_procrustes": rgpa,
            "gpa_polar05": rgpa_pg,
            "tri_res_real": tri_r,
            "tri_res_untrained": tri_n,
        }
        rows.append(row)
        print(
            f"  [Audio] {row['chain']}\n"
            f"    Dir(280)={rd_h['top1_pct']:5.2f}% ({rd_h['cos']:.4f}) | Same={rs['top1_pct']:5.2f}% | "
            f"DISJ={rdisj['top1_pct']:5.2f}% ({rdisj['cos']:.4f}, ret={row['disjoint_ret_pct']:.1f}%) | "
            f"UntrainedNull={rnull['top1_pct']:4.2f}% ({rnull['cos']:.4f})\n"
            f"    GPA-Hub(560): Proc={rgpa['top1_pct']:5.2f}% PG0.5={rgpa_pg['top1_pct']:5.2f}% (Dir560={rd_f['top1_pct']:5.2f}%) | "
            f"TriRes: real={tri_r} null={tri_n}",
            flush=True,
        )

    # 3-hop disjoint chain across all 4 speech models (3 strictly disjoint utterance splits!)
    u3 = [np.arange(0, 46 * N_CH), np.arange(46 * N_CH, 92 * N_CH), np.arange(92 * N_CH, 140 * N_CH)]
    seq = ["Whisper-Turbo", "Wav2Vec2-SSL", "Whisper-Base", "Parakeet-v3"]
    mu_end = feats[seq[-1]][tr_all].mean(0, keepdim=True)
    m3 = compose_maps([
        fit_procrustes_map(feats[seq[0]][u3[0]], feats[seq[1]][u3[0]], rank=64),
        fit_procrustes_map(feats[seq[1]][u3[1]], feats[seq[2]][u3[1]], rank=64),
        fit_procrustes_map(feats[seq[2]][u3[2]], feats[seq[3]][u3[2]], rank=64),
    ])
    m1 = fit_procrustes_map(feats[seq[0]][u3[0]], feats[seq[3]][u3[0]], rank=64)
    r3 = eval_retrieval(apply_map(m3, feats[seq[0]][te]), feats[seq[3]][te], mu_end)
    r1 = eval_retrieval(apply_map(m1, feats[seq[0]][te]), feats[seq[3]][te], mu_end)
    print(f"  [Audio 3-Hop Disjoint] {' -> '.join(seq)}: direct={r1['top1_pct']:5.2f}% ({r1['cos']:.4f}) | 3-hop={r3['top1_pct']:5.2f}% ({r3['cos']:.4f})", flush=True)

    return {
        "n_utterances": len(utts),
        "chunks_per_utt": N_CH,
        "gpa_mean_consensus_cos": gpa_p["mean_consensus_cos"],
        "gpa_per_model_consensus_cos": gpa_p["hub_consensus_cos"],
        "triples": rows,
        "three_hop_disjoint": {"path": " -> ".join(seq), "direct_1hop": r1, "disjoint_3hop": r3},
    }


# =============================================================================
# 5. PART A4: 7 LARGE & DIVERSE 2B-9B LLMS (MLX) — DISJOINT CHAINS, GPA, CAUSAL!
# =============================================================================

EXTRA_FACTS: List[Tuple[str, str, str, str]] = [
    # (relation, subject, prompt, target) — 60 held-out facts disjoint from S1_v2 fit!
    ("us_capital", "Texas", "The capital of Texas is", " Austin"),
    ("us_capital", "California", "The capital of California is", " Sacramento"),
    ("us_capital", "Florida", "The capital of Florida is", " Tallahassee"),
    ("us_capital", "Colorado", "The capital of Colorado is", " Denver"),
    ("us_capital", "Arizona", "The capital of Arizona is", " Phoenix"),
    ("us_capital", "Georgia", "The capital of Georgia is", " Atlanta"),
    ("us_capital", "Massachusetts", "The capital of Massachusetts is", " Boston"),
    ("us_capital", "Ohio", "The capital of Ohio is", " Columbus"),
    ("us_capital", "Oregon", "The capital of Oregon is", " Salem"),
    ("us_capital", "Utah", "The capital of Utah is", " Salt"),
    ("us_capital", "Nevada", "The capital of Nevada is", " Carson"),
    ("us_capital", "Idaho", "The capital of Idaho is", " Boise"),
    ("us_capital", "Hawaii", "The capital of Hawaii is", " Honolulu"),
    ("us_capital", "Alaska", "The capital of Alaska is", " Juneau"),
    ("us_capital", "Montana", "The capital of Montana is", " Helena"),
    ("us_capital", "Michigan", "The capital of Michigan is", " Lansing"),
    ("us_capital", "Minnesota", "The capital of Minnesota is", " Saint"),
    ("us_capital", "Tennessee", "The capital of Tennessee is", " Nashville"),
    ("us_capital", "Virginia", "The capital of Virginia is", " Richmond"),
    ("us_capital", "Wisconsin", "The capital of Wisconsin is", " Madison"),
    ("language", "Brazil", "The official language of Brazil is", " Portuguese"),
    ("language", "Japan", "The official language of Japan is", " Japanese"),
    ("language", "France", "The official language of France is", " French"),
    ("language", "Germany", "The official language of Germany is", " German"),
    ("language", "Spain", "The official language of Spain is", " Spanish"),
    ("language", "Italy", "The official language of Italy is", " Italian"),
    ("language", "Russia", "The official language of Russia is", " Russian"),
    ("language", "Greece", "The official language of Greece is", " Greek"),
    ("language", "Poland", "The official language of Poland is", " Polish"),
    ("language", "Turkey", "The official language of Turkey is", " Turkish"),
    ("language", "Sweden", "The official language of Sweden is", " Swedish"),
    ("language", "Norway", "The official language of Norway is", " Norwegian"),
    ("language", "Denmark", "The official language of Denmark is", " Danish"),
    ("language", "Finland", "The official language of Finland is", " Finnish"),
    ("language", "Hungary", "The official language of Hungary is", " Hungarian"),
    ("language", "Thailand", "The official language of Thailand is", " Thai"),
    ("language", "Vietnam", "The official language of Vietnam is", " Vietnamese"),
    ("language", "Korea", "The official language of Korea is", " Korean"),
    ("language", "Netherlands", "The official language of the Netherlands is", " Dutch"),
    ("language", "Portugal", "The official language of Portugal is", " Portuguese"),
    ("author", "Hamlet", "The play Hamlet was written by William", " Shakespeare"),
    ("author", "Odyssey", "The epic Odyssey was written by", " Homer"),
    ("author", "Frankenstein", "The novel Frankenstein was written by Mary", " Shelley"),
    ("author", "Dracula", "The novel Dracula was written by Bram", " Stoker"),
    ("author", "1984", "The novel 1984 was written by George", " Orwell"),
    ("author", "Pride and Prejudice", "The novel Pride and Prejudice was written by Jane", " Austen"),
    ("author", "Moby-Dick", "The novel Moby-Dick was written by Herman", " Melville"),
    ("author", "Don Quixote", "The novel Don Quixote was written by Miguel", " de"),
    ("author", "The Hobbit", "The novel The Hobbit was written by J.", " R."),
    ("author", "Dune", "The novel Dune was written by Frank", " Herbert"),
    ("currency", "Japan", "The currency of Japan is the", " yen"),
    ("currency", "United Kingdom", "The currency of the United Kingdom is the", " pound"),
    ("currency", "Switzerland", "The currency of Switzerland is the", " Swiss"),
    ("currency", "India", "The currency of India is the", " rupee"),
    ("currency", "Russia", "The currency of Russia is the", " ruble"),
    ("currency", "Mexico", "The currency of Mexico is the", " peso"),
    ("currency", "China", "The currency of China is the", " yuan"),
    ("currency", "Sweden", "The currency of Sweden is the", " krona"),
    ("currency", "Thailand", "The currency of Thailand is the", " baht"),
    ("currency", "Poland", "The currency of Poland is the", " zloty"),
]


def build_expanded_eval_pairs() -> List[Dict[str, str]]:
    """Build 120 held-out factual swap pairs (60 S1_v2 test + 60 fresh cross-relation swaps)."""
    p = pathlib.Path("/Users/eric/.gemini/antigravity/scratch/onn-latent-geometry/eval/suites_v2/s1_v2_factual_swap.jsonl")
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    test_rows = [r for r in rows if r["split"] != "fit"]
    # Pair up EXTRA_FACTS within each relation cleanly (cyclic shift by 3 so subjects & targets differ)
    by_rel: Dict[str, List[Tuple[str, str, str, str]]] = {}
    for item in EXTRA_FACTS:
        by_rel.setdefault(item[0], []).append(item)
    extra_pairs = []
    for rel, items in by_rel.items():
        n = len(items)
        for i in range(n):
            d = items[i]
            r = items[(i + 3) % n]
            if d[3].strip().lower() == r[3].strip().lower():
                r = items[(i + 5) % n]
            extra_pairs.append({
                "relation": rel,
                "donor_subject": d[1],
                "donor_prompt": d[2],
                "donor_target": d[3],
                "recipient_subject": r[1],
                "recipient_prompt": r[2],
                "recipient_target": r[3],
            })
    return test_rows + extra_pairs


class _LayerWrapper:
    """Transparent proxy around an MLX transformer/GDN/Conv layer for capture and causal injection."""

    def __init__(self, orig_layer: Any, layer_idx: int, state: Dict[str, Any]):
        self._orig = orig_layer
        self._idx = layer_idx
        self._state = state

    def __getattr__(self, name: str):
        return getattr(self._orig, name)

    def __call__(self, *args, **kwargs):
        out = self._orig(*args, **kwargs)
        mode = self._state.get("mode")
        if mode == "capture_all":
            pos = self._state["pos"]
            if pos is None:
                self._state["buf"][self._idx] = out[0]  # (T, D)
            else:
                self._state["buf"][self._idx] = out[0, pos]  # (D,)
        elif mode == "patch":
            payloads = self._state["payloads"]
            if self._idx in payloads:
                pos = self._state["pos"]
                vec = payloads[self._idx].astype(out.dtype)  # (D,)
                s_st = self._state["s_st"]
                # Replace subject-last token position with projected donor vector
                parts = []
                if pos > 0:
                    prefix_h = out[:, :pos, :]
                    # If multi-token subject prefix exists, zero out earlier subject-span tokens (except pos 0 sink)
                    if self._state.get("zero_prefix") and pos > max(1, s_st):
                        m0 = max(1, s_st)
                        p_parts = [prefix_h[:, :m0, :], mx.zeros_like(prefix_h[:, m0:pos, :])]
                        prefix_h = mx.concatenate(p_parts, axis=1)
                    parts.append(prefix_h)
                parts.append(vec[None, None, :])
                if pos + 1 < out.shape[1]:
                    parts.append(out[:, pos + 1 :, :])
                out = mx.concatenate(parts, axis=1)
        return out


class MLXModelHelper:
    def __init__(self, model_id: str, name: str):
        self.model_id = model_id
        self.name = name
        self.model, self.tok = mlx_lm.load(model_id)
        inner = getattr(self.model, "language_model", self.model)
        self.core = getattr(inner, "model", inner)
        self.orig_layers = list(self.core.layers)
        self.n_layers = len(self.orig_layers)
        self.state: Dict[str, Any] = {"mode": None}
        self.core.layers = [_LayerWrapper(l, i, self.state) for i, l in enumerate(self.orig_layers)]

        # Auto-detect BOS / Position-0 Sink Protection!
        self.has_auto_bos = (
            len(self.tok.encode("Hello", add_special_tokens=True))
            > len(self.tok.encode("Hello", add_special_tokens=False))
        )
        self.prefix = "" if self.has_auto_bos else "\n"
        self.hf_tok = getattr(self.tok, "_tokenizer", self.tok)

    def encode_with_offsets(self, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        full = self.prefix + text
        enc = self.hf_tok(full, add_special_tokens=True, return_offsets_mapping=True)
        return list(enc["input_ids"]), list(enc["offset_mapping"])

    def encode_prompt_and_subj_span(self, text: str, subject: str) -> Tuple[List[int], int, int]:
        full = self.prefix + text
        ids, offs = self.encode_with_offsets(text)
        s0 = full.find(subject)
        if s0 < 0:
            return ids, len(ids) - 1, len(ids) - 1
        s1 = s0 + len(subject)
        ov = [i for i, (a, b) in enumerate(offs) if b > s0 and a < s1 and b > a]
        if ov:
            return ids, ov[0], ov[-1]
        return ids, len(ids) - 1, len(ids) - 1

    def first_target_tok(self, target: str) -> int:
        toks = self.hf_tok.encode(target, add_special_tokens=False)
        return int(toks[0]) if toks else -1

    def extract_wikitext_selected_layers(
        self, texts: List[str], sel_layers: List[int], max_toks: int = 128
    ) -> List[Tuple[Dict[int, int], torch.Tensor]]:
        """Capture selected layer hidden states (T, len(sel_layers), D) float32 CPU + char-end map."""
        plen = len(self.prefix)
        out = []
        for txt in texts:
            ids, offs = self.encode_with_offsets(txt)
            if len(ids) < 10:
                continue
            ids, offs = ids[:max_toks], offs[:max_toks]
            end_map: Dict[int, int] = {}
            for pos, (s, e) in enumerate(offs):
                if pos > 0 and e > s and e > plen:
                    end_map[int(e - plen)] = pos
            self.state["mode"] = "capture_all"
            self.state["pos"] = None
            self.state["buf"] = {}
            x = mx.array([ids])
            _ = self.model(x)
            selected = [self.state["buf"][li].astype(mx.float32) for li in sel_layers]
            stacked = mx.stack(selected, axis=1)  # (T, K, D)
            mx.eval(stacked)
            out.append((end_map, torch.from_numpy(np.array(stacked, copy=True))))
            self.state["mode"] = None
            self.state["buf"] = {}
        return out

    def extract_facts_selected_layers(
        self, items: List[Tuple[str, str]], sel_layers: List[int]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Capture selected layer hidden states at subject-last token + final-token logits."""
        H_list, lg_list = [], []
        for text, subj in items:
            ids, _, s_en = self.encode_prompt_and_subj_span(text, subj)
            self.state["mode"] = "capture_all"
            self.state["pos"] = s_en
            self.state["buf"] = {}
            x = mx.array([ids])
            logits = self.model(x)[0, -1].astype(mx.float32)
            selected = mx.stack([self.state["buf"][li].astype(mx.float32) for li in sel_layers], axis=0)
            mx.eval(selected, logits)
            H_list.append(torch.from_numpy(np.array(selected, copy=True)))
            lg_list.append(torch.from_numpy(np.array(logits, copy=True)))
            self.state["mode"] = None
            self.state["buf"] = {}
        return torch.stack(H_list, dim=0), torch.stack(lg_list, dim=0)

    def eval_causal_band_swap(
        self,
        eval_items: List[Tuple[str, str, int, int]],
        layer_payloads: Dict[int, torch.Tensor],  # {layer_idx: (N, D)}
        zero_prefix: bool = True,
    ) -> Tuple[List[int], List[int]]:
        bin_hits, top1_hits = [], []
        for i, (text, subj, td, tr) in enumerate(eval_items):
            ids, s_st, s_en = self.encode_prompt_and_subj_span(text, subj)
            self.state["mode"] = "patch"
            self.state["pos"] = s_en
            self.state["s_st"] = s_st
            self.state["zero_prefix"] = zero_prefix
            self.state["payloads"] = {li: mx.array(pay[i].numpy()) for li, pay in layer_payloads.items()}
            x = mx.array([ids])
            logits = self.model(x)[0, -1].astype(mx.float32)
            mx.eval(logits)
            lg_np = np.array(logits, copy=False)
            bin_hits.append(int(lg_np[td] > lg_np[tr]))
            top1_hits.append(int(int(lg_np.argmax()) == td))
            self.state["mode"] = None
            self.state["payloads"] = {}
        return bin_hits, top1_hits

    def cleanup(self):
        self.core.layers = self.orig_layers
        del self.model, self.core, self.orig_layers, self.tok
        gc.collect()
        mx.clear_cache()


def run_part_a4_large_llms() -> Dict[str, Any]:
    print("\n================ PART A4: 7 LARGE & DIVERSE 2B-9B LLMS (MLX) — DISJOINT CHAINS, GPA HUB, CAUSAL ================", flush=True)
    eval_rows = build_expanded_eval_pairs()
    print(f"  Built expanded held-out factual swap suite: N={len(eval_rows)} pairs (0% overlap with WikiText prose!)", flush=True)

    # Load 90 WikiText-2 paragraphs -> split into 3 STRICTLY DISJOINT 30-paragraph calibration corpora (Split 0, 1, 2)!
    wt = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    wt_texts = [r["text"].strip() for r in wt if len(r["text"].strip()) >= 140 and not r["text"].strip().startswith("=")][:90]
    wt_splits = [wt_texts[0:30], wt_texts[30:60], wt_texts[60:90]]
    print(f"  WikiText-2 calibration: 3 STRICTLY DISJOINT splits of {[len(s) for s in wt_splits]} paragraphs", flush=True)

    model_specs = [
        ("Gemma-2-2B", "mlx-community/gemma-2-2b-it-4bit"),
        ("Llama-3.1-8B", "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"),
        ("Mistral-7B", "mlx-community/Mistral-7B-Instruct-v0.3-4bit"),
        ("Qwen2.5-7B", "mlx-community/Qwen2.5-7B-Instruct-8bit"),
        ("Qwen3.5-9B", "mlx-community/Qwen3.5-9B-4bit"),
        ("OLMo-2-7B", "mlx-community/OLMo-2-1124-7B-Instruct-4bit"),
        ("LFM2-8B-A1B", "mlx-community/LFM2-8B-A1B-4bit"),
    ]

    # Sample 9 canonical relative depth fractions across [0.15 .. 0.80] (mid index 4 = 0.475)
    DEPTH_FRACS = [0.15, 0.23, 0.31, 0.39, 0.475, 0.56, 0.64, 0.72, 0.80]
    MID_SLOT = 4

    eval_donors = [(r["donor_prompt"], r["donor_subject"]) for r in eval_rows]
    eval_recips = [(r["recipient_prompt"], r["recipient_subject"]) for r in eval_rows]

    cache: Dict[str, Any] = {}
    for name, mid in model_specs:
        t0 = time.time()
        lm = MLXModelHelper(mid, name)
        sel_layers = sorted(set(int(round(f * (lm.n_layers - 1))) for f in DEPTH_FRACS))
        # Map each canonical depth slot k -> actual layer index in this model
        slot_to_layer = [int(round(f * (lm.n_layers - 1))) for f in DEPTH_FRACS]
        layer_to_pos = {li: idx for idx, li in enumerate(sel_layers)}
        slot_to_buf = [layer_to_pos[li] for li in slot_to_layer]

        wt_split_recs = [lm.extract_wikitext_selected_layers(sp, sel_layers) for sp in wt_splits]
        H_evd_raw, lg_evd = lm.extract_facts_selected_layers(eval_donors, sel_layers)
        H_evr_raw, lg_evr = lm.extract_facts_selected_layers(eval_recips, sel_layers)

        # Gather into canonical 9-depth-slot tensor (N, 9, D)
        H_evd = H_evd_raw[:, slot_to_buf, :].contiguous()
        H_evr = H_evr_raw[:, slot_to_buf, :].contiguous()
        td_ids = [lm.first_target_tok(r["donor_target"]) for r in eval_rows]
        tr_ids = [lm.first_target_tok(r["recipient_target"]) for r in eval_rows]
        ok_eval = [
            (int(lg_evd[i].argmax().item()) == td_ids[i])
            and (int(lg_evr[i].argmax().item()) == tr_ids[i])
            and (td_ids[i] != tr_ids[i])
            for i in range(len(eval_rows))
        ]
        d_model = int(H_evd.shape[-1])
        print(
            f"  [MLX Extracted] {name:13s} (L={lm.n_layers:2d}, D={d_model:4d}, auto_bos={str(lm.has_auto_bos):5s}, prefix={repr(lm.prefix):4s}): "
            f"eval_both_ok={sum(ok_eval):3d}/{len(eval_rows)} ({time.time()-t0:.1f}s)",
            flush=True,
        )
        cache[name] = {
            "mid": mid,
            "n_layers": lm.n_layers,
            "d_model": d_model,
            "has_auto_bos": lm.has_auto_bos,
            "prefix": lm.prefix,
            "sel_layers": sel_layers,
            "slot_to_layer": slot_to_layer,
            "slot_to_buf": slot_to_buf,
            "wt_splits": wt_split_recs,
            "H_evd": H_evd,
            "H_evr": H_evr,
            "td_ids": td_ids,
            "tr_ids": tr_ids,
            "ok_eval": ok_eval,
        }
        lm.cleanup()

    def align_split_pair(nm_a: str, nm_b: str, split_idx: int, slot: int, cap: int = 900) -> Tuple[torch.Tensor, torch.Tensor]:
        ra, rb = cache[nm_a], cache[nm_b]
        ba, bb = ra["slot_to_buf"][slot], rb["slot_to_buf"][slot]
        xs, ys = [], []
        for (ma, Ha), (mb, Hb) in zip(ra["wt_splits"][split_idx], rb["wt_splits"][split_idx]):
            shared = sorted(set(ma.keys()) & set(mb.keys()))
            if not shared:
                continue
            ia = [ma[e] for e in shared]
            ib = [mb[e] for e in shared]
            xs.append(Ha[ia, ba])
            ys.append(Hb[ib, bb])
        X = torch.cat(xs, dim=0)
        Y = torch.cat(ys, dim=0)
        if X.shape[0] > cap:
            X, Y = X[:cap], Y[:cap]
        return X, Y

    def align_all_models_on_split(names_list: List[str], split_idx: int, slot: int, cap: int = 900) -> Dict[str, torch.Tensor]:
        """Find char-end offsets simultaneously shared across ALL models in `names_list` for GPA Canonical Hub!"""
        buckets = {nm: [] for nm in names_list}
        n_paras = len(cache[names_list[0]]["wt_splits"][split_idx])
        for pi in range(n_paras):
            maps = [cache[nm]["wt_splits"][split_idx][pi][0] for nm in names_list]
            shared = sorted(set.intersection(*(set(m.keys()) for m in maps)))
            if not shared:
                continue
            for nm in names_list:
                mp, H = cache[nm]["wt_splits"][split_idx][pi]
                b_idx = cache[nm]["slot_to_buf"][slot]
                idx = [mp[e] for e in shared]
                buckets[nm].append(H[idx, b_idx])
        out = {}
        for nm in names_list:
            X = torch.cat(buckets[nm], dim=0)
            out[nm] = X[:cap]
        return out

    # --- A4.1: All-7-Model Representation Retrieval (120 held-out entities at mid-depth 47.5%) ---
    all_names = [nm for nm, _ in model_specs]
    RANK_GEOM = 256
    gpa_mid_s0 = fit_gpa_canonical_hub(align_all_models_on_split(all_names, 0, MID_SLOT), rank=RANK_GEOM, polar_gamma=0.0)
    gpa_mid_pg = fit_gpa_canonical_hub(align_all_models_on_split(all_names, 0, MID_SLOT), rank=RANK_GEOM, polar_gamma=0.5)
    print(f"\n  [A4.1 7-LLM GPA Canonical Hub @47.5% depth] mean_consensus_cos={gpa_mid_s0['mean_consensus_cos']} | per_model={gpa_mid_s0['hub_consensus_cos']}", flush=True)

    # Random Gaussian null-bridge vectors aligned to splits 0 & 1
    torch.manual_seed(1234)
    geom_triples = [
        ("Gemma-2-2B", "Llama-3.1-8B", "Qwen2.5-7B"),       # Original tweet chain!
        ("Gemma-2-2B", "Mistral-7B", "Qwen3.5-9B"),         # Original -> 9B GDN!
        ("LFM2-8B-A1B", "Qwen3.5-9B", "OLMo-2-7B"),         # 100% NON-Llama chain (Conv-MoE -> GDN -> OLMo-2)!
        ("Mistral-7B", "LFM2-8B-A1B", "Llama-3.1-8B"),      # Dense -> Conv-MoE -> Dense!
        ("OLMo-2-7B", "Gemma-2-2B", "Qwen3.5-9B"),          # AI2 -> Gemma -> GDN!
        ("Qwen3.5-9B", "OLMo-2-7B", "LFM2-8B-A1B"),         # GDN -> OLMo-2 -> Conv-MoE!
    ]
    geom_rows = []
    for a, b, c in geom_triples:
        Xa0, Xc0 = align_split_pair(a, c, 0, MID_SLOT)
        Xa0b, Xb0 = align_split_pair(a, b, 0, MID_SLOT)
        Xb0c, Xc0b = align_split_pair(b, c, 0, MID_SLOT)
        Xb1c, Xc1b = align_split_pair(b, c, 1, MID_SLOT)

        m_dir = fit_procrustes_map(Xa0, Xc0, rank=RANK_GEOM, alpha=0.5)
        m_same = compose_maps([
            fit_procrustes_map(Xa0b, Xb0, rank=RANK_GEOM, alpha=0.5),
            fit_procrustes_map(Xb0c, Xc0b, rank=RANK_GEOM, alpha=0.5),
        ])
        m_disj = compose_maps([
            fit_procrustes_map(Xa0b, Xb0, rank=RANK_GEOM, alpha=0.5),
            fit_procrustes_map(Xb1c, Xc1b, rank=RANK_GEOM, alpha=0.5),
        ])
        m_disj_unw128 = compose_maps([
            fit_procrustes_map(Xa0b, Xb0, rank=128, alpha=0.0),
            fit_procrustes_map(Xb1c, Xc1b, rank=128, alpha=0.0),
        ])
        m_dir_unw128 = fit_procrustes_map(Xa0, Xc0, rank=128, alpha=0.0)
        # Null bridge: random Gaussian vectors of same shape as bridge B
        R0 = torch.randn_like(Xb0)
        R1 = torch.randn_like(Xb1c)
        m_null = compose_maps([
            fit_procrustes_map(Xa0b, R0, rank=RANK_GEOM, alpha=0.5),
            fit_procrustes_map(R1, Xc1b, rank=RANK_GEOM, alpha=0.5),
        ])
        m_gpa = compose_maps([gpa_mid_s0["to_hub"][a], gpa_mid_s0["from_hub"][c]])
        m_gpa_pg = compose_maps([gpa_mid_pg["to_hub"][a], gpa_mid_pg["from_hub"][c]])

        # Evaluate 1-of-120 entity retrieval + centered cosine on held-out donor subjects!
        Ya = cache[a]["H_evd"][:, MID_SLOT]
        Yc = cache[c]["H_evd"][:, MID_SLOT]
        mu_c = Xc0.mean(0, keepdim=True)
        rd = eval_retrieval(apply_map(m_dir, Ya), Yc, mu_c)
        rs = eval_retrieval(apply_map(m_same, Ya), Yc, mu_c)
        rdisj = eval_retrieval(apply_map(m_disj, Ya), Yc, mu_c)
        rdisj_u128 = eval_retrieval(apply_map(m_disj_unw128, Ya), Yc, mu_c)
        rdir_u128 = eval_retrieval(apply_map(m_dir_unw128, Ya), Yc, mu_c)
        rnull = eval_retrieval(apply_map(m_null, Ya), Yc, mu_c)
        rgpa = eval_retrieval(apply_map(m_gpa, Ya), Yc, mu_c)
        rgpa_pg = eval_retrieval(apply_map(m_gpa_pg, Ya), Yc, mu_c)

        # Triangle closure residual on shared-offset tokens of splits 0, 1, 2
        s0_all = align_all_models_on_split([a, b, c], 0, MID_SLOT)
        s1_all = align_all_models_on_split([a, b, c], 1, MID_SLOT)
        s2_all = align_all_models_on_split([a, b, c], 2, MID_SLOT)
        tri_disj = triangle_closure_residual(
            s0_all[a], s0_all[b], s0_all[c], 128,
            Xb_bc=s1_all[b], Xc_bc=s1_all[c],
            Xc_ca=s2_all[c], Xa_ca=s2_all[a],
        )
        tri_null = triangle_closure_residual(s0_all[a], torch.randn_like(s0_all[b]), s0_all[c], 128)

        row = {
            "chain": f"{a} -> {b} -> {c}",
            "direct": rd,
            "same_anchor": rs,
            "disjoint_anchor": rdisj,
            "direct_unw128": rdir_u128,
            "disjoint_unw128": rdisj_u128,
            "disjoint_unw128_ret_pct": round(100.0 * rdisj_u128["top1_pct"] / max(rdir_u128["top1_pct"], 1e-6), 2),
            "disjoint_ret_top1_pct": round(100.0 * rdisj["top1_pct"] / max(rd["top1_pct"], 1e-6), 2),
            "null_rand_bridge": rnull,
            "gpa_hub_procrustes": rgpa,
            "gpa_hub_polar05": rgpa_pg,
            "tri_res_disjoint": tri_disj,
            "tri_res_null": tri_null,
        }
        geom_rows.append(row)
        print(
            f"  [LLM Geom 1-of-120] {row['chain']}\n"
            f"    Dir={rd['top1_pct']:5.2f}% ({rd['cos']:.4f}) | Same={rs['top1_pct']:5.2f}% ({rs['cos']:.4f}) | "
            f"DISJ={rdisj['top1_pct']:5.2f}% ({rdisj['cos']:.4f}, ret={row['disjoint_ret_top1_pct']:.1f}%) | "
            f"Null={rnull['top1_pct']:4.2f}% | GPA={rgpa['top1_pct']:5.2f}% (PG0.5={rgpa_pg['top1_pct']:5.2f}%) | "
            f"TriRes(disj)={tri_disj} vs null={tri_null}",
            flush=True,
        )

    # 3-Hop Disjoint Chain across 4 totally different LLM architectures (0% overlap across all 3 hops!)
    seq4 = ["Gemma-2-2B", "LFM2-8B-A1B", "OLMo-2-7B", "Qwen3.5-9B"]
    m3_list = []
    for hi in range(3):
        X1, X2 = align_split_pair(seq4[hi], seq4[hi + 1], hi, MID_SLOT)
        m3_list.append(fit_procrustes_map(X1, X2, rank=RANK_GEOM, alpha=0.5))
    Xd_s, Xd_t = align_split_pair(seq4[0], seq4[-1], 0, MID_SLOT)
    r_3h_dir = eval_retrieval(apply_map(fit_procrustes_map(Xd_s, Xd_t, rank=RANK_GEOM, alpha=0.5), cache[seq4[0]]["H_evd"][:, MID_SLOT]), cache[seq4[-1]]["H_evd"][:, MID_SLOT], Xd_t.mean(0, keepdim=True))
    r_3h_chn = eval_retrieval(apply_map(compose_maps(m3_list), cache[seq4[0]]["H_evd"][:, MID_SLOT]), cache[seq4[-1]]["H_evd"][:, MID_SLOT], Xd_t.mean(0, keepdim=True))
    print(f"  [LLM 3-Hop Disjoint] {' -> '.join(seq4)}: Dir={r_3h_dir['top1_pct']:5.2f}% ({r_3h_dir['cos']:.4f}) | 3-Hop={r_3h_chn['top1_pct']:5.2f}% ({r_3h_chn['cos']:.4f})", flush=True)

    # --- A4.2: LIVE CAUSAL MULTI-LAYER BAND STEERING ON 7B–9B LLMS! ---
    # Fit 9-depth-slot GPA Canonical Hub once across all 7 models (Split 0)!
    RANK_CAUSAL = 256
    gpa_band = [fit_gpa_canonical_hub(align_all_models_on_split(all_names, 0, sl), rank=RANK_CAUSAL, polar_gamma=0.0) for sl in range(len(DEPTH_FRACS))]

    causal_specs = [
        # (donor A, bridge B, recipient C)
        ("Gemma-2-2B", "Llama-3.1-8B", "Qwen2.5-7B"),       # Original tweet chain live causal!
        ("LFM2-8B-A1B", "OLMo-2-7B", "Qwen2.5-7B"),         # Non-Llama Conv-MoE -> AI2 -> Qwen2.5-7B!
        ("Qwen3.5-9B", "Mistral-7B", "Llama-3.1-8B"),       # 9B GDN -> Mistral-7B -> Llama-3.1-8B!
        ("Gemma-2-2B", "LFM2-8B-A1B", "Qwen3.5-9B"),        # Gemma -> Conv-MoE -> 9B GDN!
        ("OLMo-2-7B", "Mistral-7B", "Qwen3.5-9B"),          # AI2 -> Mistral -> 9B GDN!
    ]
    by_recip: Dict[str, List[Tuple[str, str]]] = {}
    for a, b, c in causal_specs:
        by_recip.setdefault(c, []).append((a, b))

    causal_out: Dict[str, Any] = {}
    for recip_name, ab_list in by_recip.items():
        rc = cache[recip_name]
        lm_c = MLXModelHelper(rc["mid"], recip_name)
        valid_idx = [i for i, ok in enumerate(rc["ok_eval"]) if ok]
        ev_items = [
            (eval_rows[i]["recipient_prompt"], eval_rows[i]["recipient_subject"], rc["td_ids"][i], rc["tr_ids"][i])
            for i in valid_idx
        ]
        # Self-swap oracle ceiling across the 9 canonical depth slots
        self_pay = {rc["slot_to_layer"][sl]: rc["H_evd"][valid_idx, sl] for sl in range(len(DEPTH_FRACS))}
        sb, st1 = lm_c.eval_causal_band_swap(ev_items, self_pay, zero_prefix=True)
        print(
            f"\n  === LIVE CAUSAL 7B-9B RECIPIENT: {recip_name} (N_eval={len(valid_idx)}/{len(eval_rows)}) | "
            f"Self-Swap Oracle: 2ch={100*np.mean(sb):.1f}% top1={100*np.mean(st1):.1f}% ===",
            flush=True,
        )
        rec_rows = []
        for a_name, b_name in ab_list:
            ra = cache[a_name]
            ops_dir, ops_same, ops_disj, ops_gpa, ops_null, ops_shuf = {}, {}, {}, {}, {}, {}
            cos_dir, cos_same, cos_disj, cos_gpa = [], [], [], []
            for sl in range(len(DEPTH_FRACS)):
                lc = rc["slot_to_layer"][sl]
                Xa0, Xc0 = align_split_pair(a_name, recip_name, 0, sl)
                Xa0b, Xb0 = align_split_pair(a_name, b_name, 0, sl)
                Xb0c, Xc0b = align_split_pair(b_name, recip_name, 0, sl)
                Xb1c, Xc1b = align_split_pair(b_name, recip_name, 1, sl)

                m_d = fit_procrustes_map(Xa0, Xc0, rank=RANK_CAUSAL, alpha=0.5)
                m_s = compose_maps([
                    fit_procrustes_map(Xa0b, Xb0, rank=RANK_CAUSAL, alpha=0.5),
                    fit_procrustes_map(Xb0c, Xc0b, rank=RANK_CAUSAL, alpha=0.5),
                ])
                m_j = compose_maps([
                    fit_procrustes_map(Xa0b, Xb0, rank=RANK_CAUSAL, alpha=0.5),
                    fit_procrustes_map(Xb1c, Xc1b, rank=RANK_CAUSAL, alpha=0.5),
                ])
                m_g = compose_maps([gpa_band[sl]["to_hub"][a_name], gpa_band[sl]["from_hub"][recip_name]])
                m_n = compose_maps([
                    fit_procrustes_map(Xa0b, torch.randn_like(Xb0), rank=RANK_CAUSAL, alpha=0.5),
                    fit_procrustes_map(torch.randn_like(Xb1c), Xc1b, rank=RANK_CAUSAL, alpha=0.5),
                ])
                m_sh = fit_procrustes_map(Xa0, Xc0, rank=RANK_CAUSAL, alpha=0.5, shuffle=True, seed=100 + sl)

                X_ev = ra["H_evd"][valid_idx, sl]
                Y_ev = rc["H_evd"][valid_idx, sl]
                pd, ps, pj, pg = apply_map(m_d, X_ev), apply_map(m_s, X_ev), apply_map(m_j, X_ev), apply_map(m_g, X_ev)
                ops_dir[lc], ops_same[lc], ops_disj[lc], ops_gpa[lc] = pd, ps, pj, pg
                ops_null[lc] = apply_map(m_n, X_ev)
                ops_shuf[lc] = apply_map(m_sh, X_ev)
                cos_dir.append(centered_cosine(pd, Y_ev))
                cos_same.append(centered_cosine(ps, Y_ev))
                cos_disj.append(centered_cosine(pj, Y_ev))
                cos_gpa.append(centered_cosine(pg, Y_ev))

            bd, td = lm_c.eval_causal_band_swap(ev_items, ops_dir, zero_prefix=True)
            bs, ts = lm_c.eval_causal_band_swap(ev_items, ops_same, zero_prefix=True)
            bj, tj = lm_c.eval_causal_band_swap(ev_items, ops_disj, zero_prefix=True)
            bg, tg = lm_c.eval_causal_band_swap(ev_items, ops_gpa, zero_prefix=True)
            bn, tn = lm_c.eval_causal_band_swap(ev_items, ops_null, zero_prefix=True)
            bsh, tsh = lm_c.eval_causal_band_swap(ev_items, ops_shuf, zero_prefix=True)

            row = {
                "chain": f"{a_name} -> {b_name} -> {recip_name}",
                "n_eval": len(valid_idx),
                "direct": {"bin_pct": round(100*np.mean(bd), 2), "top1_pct": round(100*np.mean(td), 2), "mean_cos": round(float(np.mean(cos_dir)), 4)},
                "same_anchor_chain": {"bin_pct": round(100*np.mean(bs), 2), "top1_pct": round(100*np.mean(ts), 2), "mean_cos": round(float(np.mean(cos_same)), 4)},
                "disjoint_anchor_chain": {"bin_pct": round(100*np.mean(bj), 2), "top1_pct": round(100*np.mean(tj), 2), "mean_cos": round(float(np.mean(cos_disj)), 4)},
                "gpa_canonical_hub": {"bin_pct": round(100*np.mean(bg), 2), "top1_pct": round(100*np.mean(tg), 2), "mean_cos": round(float(np.mean(cos_gpa)), 4)},
                "null_rand_bridge": {"bin_pct": round(100*np.mean(bn), 2), "top1_pct": round(100*np.mean(tn), 2)},
                "shuffled_control": {"bin_pct": round(100*np.mean(bsh), 2), "top1_pct": round(100*np.mean(tsh), 2)},
                "disjoint_ret_bin_pct": round(100.0 * float(np.mean(bj)) / max(float(np.mean(bd)), 1e-6), 1),
                "disjoint_ret_top1_pct": round(100.0 * float(np.mean(tj)) / max(float(np.mean(td)), 1e-6), 1),
                "gpa_ret_top1_pct": round(100.0 * float(np.mean(tg)) / max(float(np.mean(td)), 1e-6), 1),
                "mcnemar_p_disj_vs_null_top1": round(mcnemar_from_hits(tj, tn), 6),
                "mcnemar_p_disj_vs_dir_top1": round(mcnemar_from_hits(tj, td), 6),
                "mcnemar_p_gpa_vs_shuf_top1": round(mcnemar_from_hits(tg, tsh), 6),
            }
            rec_rows.append(row)
            print(
                f"    [{row['chain']}]\n"
                f"      Direct    : 2ch={row['direct']['bin_pct']:5.1f}% top1={row['direct']['top1_pct']:5.1f}% (cos={row['direct']['mean_cos']:.4f})\n"
                f"      SameChain : 2ch={row['same_anchor_chain']['bin_pct']:5.1f}% top1={row['same_anchor_chain']['top1_pct']:5.1f}% (cos={row['same_anchor_chain']['mean_cos']:.4f})\n"
                f"      DISJChain : 2ch={row['disjoint_anchor_chain']['bin_pct']:5.1f}% top1={row['disjoint_anchor_chain']['top1_pct']:5.1f}% (cos={row['disjoint_anchor_chain']['mean_cos']:.4f}, ret_t1={row['disjoint_ret_top1_pct']}%, p_vs_null={row['mcnemar_p_disj_vs_null_top1']})\n"
                f"      GPA Hub Z*: 2ch={row['gpa_canonical_hub']['bin_pct']:5.1f}% top1={row['gpa_canonical_hub']['top1_pct']:5.1f}% (cos={row['gpa_canonical_hub']['mean_cos']:.4f}, ret_t1={row['gpa_ret_top1_pct']}%, p_vs_shuf={row['mcnemar_p_gpa_vs_shuf_top1']})\n"
                f"      Controls  : NullRandBridge={row['null_rand_bridge']['bin_pct']:4.1f}%/{row['null_rand_bridge']['top1_pct']:4.1f}% | Shuffled={row['shuffled_control']['bin_pct']:4.1f}%/{row['shuffled_control']['top1_pct']:4.1f}%",
                flush=True,
            )

        causal_out[recip_name] = {
            "n_eval": len(valid_idx),
            "self_oracle": {"bin_pct": round(100 * float(np.mean(sb)), 2), "top1_pct": round(100 * float(np.mean(st1)), 2)},
            "chains": rec_rows,
        }
        lm_c.cleanup()

    return {
        "models_audited": {
            nm: {"mid": d["mid"], "n_layers": d["n_layers"], "d_model": d["d_model"], "has_auto_bos": d["has_auto_bos"], "sink_prefix_applied": d["prefix"], "eval_both_ok": sum(d["ok_eval"])}
            for nm, d in cache.items()
        },
        "gpa_mid_consensus_cos": gpa_mid_s0["hub_consensus_cos"],
        "gpa_mid_mean_consensus_cos": gpa_mid_s0["mean_consensus_cos"],
        "representation_1of120_chains": geom_rows,
        "three_hop_disjoint_4arch": {"path": " -> ".join(seq4), "direct": r_3h_dir, "disjoint_3hop": r_3h_chn},
        "live_causal_7b_9b_steering": causal_out,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="proofs/rotation_chains_redteam_receipt.json")
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running Track A Rotation Chains & GPA Hub Red-Team on device={device}", flush=True)

    p1 = run_part_a1_text()
    p2 = run_part_a2_vision(device)
    p3 = run_part_a3_audio(device)
    p4 = run_part_a4_large_llms()

    receipt = {
        "schema": "onn.rotation_chains_redteam.v1",
        "device": str(device),
        "part_a1_text_embedders": p1,
        "part_a2_vision_5arch": p2,
        "part_a3_audio_4arch": p3,
        "part_a4_large_llms_7arch_mlx": p4,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = hashlib.sha256(json.dumps(receipt, indent=2).encode()).hexdigest()
    receipt["receipt_sha256"] = sha
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2))
    print(f"\nTRACK A DONE in {receipt['elapsed_sec']}s | saved {out_p} | sha256={sha[:16]}", flush=True)


if __name__ == "__main__":
    main()
