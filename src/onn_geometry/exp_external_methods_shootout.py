"""
Head-to-Head Empirical Shootout of External Cross-Model Geometry Claims:

Part 1A — Text Embedders (`platonic_rotation` 7-encoder zoo, strict train-only PCA):
  - Global Procrustes vs Global Polar-Geodesic (gamma=0.5) vs Global Ridge vs
    Local Orthogonal Atlases (Latent-SO / Latent-PG, M in {4, 8}, gamma in {0, 0.5, 1.0})
    on BOTH random 70/30 holdout AND strict leave-one-domain-out!
  - 3-encoder rotation chains (A -> B -> C vs direct A -> C) + 256D/64D compression.

Part 1B — Vision (`DINOv3-ViT-Large`, `ConvNeXt-Base` CNN, `SigLIP-2` VLM -> `DINOv3-ViT-Small`)
          on `Flowers-102` (102 classes) & `Food-101` (20 classes):
  - Global Procrustes vs Polar-Geodesic (T_m = Q_m P_m^gamma) vs Whitened Ridge vs
    Coordinate-Free Local Orthogonal Atlases (Latent-SO / Latent-PG, M in {1, 4, 8, 16},
    gamma in {0.0, 0.25, 0.5, 0.75, 1.0}):
      * In-Distribution test split (1-of-N exact retrieval, 1-of-40 retrieval for direct comparison
        with Tensor-Slayer Krea2->QwenVision 68%, zero-shot 102-class probe, condition number kappa)
      * Strictly Out-of-Domain Unseen Classes (82 train species -> 20 completely unseen species!)
        to stress-test whether local chart routing overfits / misroutes OOD!
  - Cross-architecture 3-model vision chains (e.g. SigLIP-2 -> ConvNeXt -> DINOv3-Small).

Part 2  — Cross-Family LLMs (`Qwen3.5-0.8B` GDN, `Qwen3-0.6B` Dense, `Llama-3.2-1B` GQA,
          `Nemotron-H-4B` Mamba-2) on `S1_v2` Factual Swaps + Subject-at-Pos-0 Prompts:
  - Position-0 Attention-Sink Ablation (`no_bos` vs `eot_bos` vs `nl_bos` "\n") on BOS-less
    `Qwen3.5-0.8B` & `Qwen3-0.6B` (Participation Ratio, anisotropy, CKA to Llama-3.2-1B, recall).
  - Platonic Rotation Chains (`A -> B -> C` vs direct `A -> C`) + 256D / low-rank SVD compression
    (`r in {32, 64, 128, 256, 512, full}`) on BOTH:
      (i)  Single-layer last-token swaps (our original P1 protocol, 2-choice & full-vocab top-1)
      (ii) Multi-layer contiguous band (`20%..80%`) subject-last-token + subject-prefix masking +
           whitened Procrustes (`Plato's Imprint` Stage 1 protocol, 2-choice & STRICT full-vocab top-1
           vs shuffled control & self-swap oracle)!

Usage:
    .venv/bin/python -m onn_geometry.exp_external_methods_shootout \
        --out proofs/external_methods_shootout_receipt.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import pathlib
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoImageProcessor, AutoModel, AutoModelForCausalLM, AutoTokenizer

from .eval_utils import exact_mcnemar_p
from .procrustes import centered_cosine, linear_cka


EXT_AUDIT = pathlib.Path(
    "/Users/eric/.gemini/antigravity/brain/d2748ff3-446b-4104-89ee-0bfc35664024/scratch/ext_audit"
)


# =============================================================================
# SHARED GEOMETRY: PCA-PROCRUSTES, POLAR-GEODESIC (LATENT-PG), LOCAL ATLASES
# =============================================================================

def fit_pca_basis(X: torch.Tensor, rank: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit mean mu, top-r right singular vectors V (D, r), and singular values S (r,)."""
    X64 = X.double()
    mu = X64.mean(0, keepdim=True)
    Xc = X64 - mu
    _, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
    max_r = min(Xc.shape[0] - 1, Xc.shape[1])
    r = max_r if (rank is None or rank >= max_r) else int(rank)
    return mu, Vt[:r].T.contiguous(), S[:r].contiguous()


def fit_whitened_procrustes(
    X: torch.Tensor,
    Y: torch.Tensor,
    rank: Optional[int] = None,
    alpha: float = 0.0,
    gamma_frac: float = 0.02,
    shuffle: bool = False,
    seed: int = 42,
    svd_cache: Optional[Tuple[torch.Tensor, ...]] = None,
) -> Dict[str, Any]:
    """
    Plato's Key / Plato's Imprint closed-form whitened orthogonal Procrustes with optional rank truncation.
    alpha=0.0 recovers exact scaled Orthogonal Procrustes (with optional PCA truncation to `rank`).
    Pass `svd_cache = (mu_x, mu_y, Xc, Yc, sA, VtA, sB, VtB)` to make rank sweeps instantaneous!
    """
    if svd_cache is None:
        X32, Y32 = X.float(), Y.float()
        mu_x, mu_y = X32.mean(0, keepdim=True), Y32.mean(0, keepdim=True)
        Xc, Yc = X32 - mu_x, Y32 - mu_y
        if shuffle:
            g = torch.Generator().manual_seed(seed)
            Yc = Yc[torch.randperm(Yc.shape[0], generator=g)]
        _, sA, VtA = torch.linalg.svd(Xc, full_matrices=False)
        _, sB, VtB = torch.linalg.svd(Yc, full_matrices=False)
    else:
        mu_x, mu_y, Xc, Yc, sA, VtA, sB, VtB = svd_cache

    max_r = min(Xc.shape[0] - 1, Xc.shape[1], Yc.shape[1])
    r = max_r if (rank is None or rank >= max_r) else int(rank)
    VA, VB = VtA[:r].T.contiguous(), VtB[:r].T.contiguous()
    sA_r, sB_r = sA[:r], sB[:r]

    if alpha == 0.0:
        A = Xc @ VA
        B = Yc @ VB
        U, _, Vt = torch.linalg.svd(A.T @ B, full_matrices=False)
        R = U @ Vt
        scale = float((B.norm() / (A.norm() + 1e-12)).item())
        M = (scale * (VA @ R)) @ VB.T
    else:
        gA = gamma_frac * sA_r.pow(2).mean()
        gB = gamma_frac * sB_r.pow(2).mean()
        wA = (sA_r.pow(2) + gA).pow(-alpha / 2.0)
        wB_inv = (sB_r.pow(2) + gB).pow(-alpha / 2.0)
        wB_fwd = (sB_r.pow(2) + gB).pow(+alpha / 2.0)
        Aw = (Xc @ VA) * wA
        Bw = (Yc @ VB) * wB_inv
        U, _, Vt = torch.linalg.svd(Aw.T @ Bw, full_matrices=False)
        R = U @ Vt
        M_raw = ((VA * wA) @ R) @ (VB * wB_fwd).T
        pred_tr = Xc @ M_raw
        scale = float((Yc.norm() / (pred_tr.norm() + 1e-12)).item())
        M = scale * M_raw
    return {"mu_x": mu_x.double(), "mu_y": mu_y.double(), "M": M.double(), "rank": r, "alpha": alpha}


def precompute_svd_cache(X: torch.Tensor, Y: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    X32, Y32 = X.float(), Y.float()
    mu_x, mu_y = X32.mean(0, keepdim=True), Y32.mean(0, keepdim=True)
    Xc, Yc = X32 - mu_x, Y32 - mu_y
    _, sA, VtA = torch.linalg.svd(Xc, full_matrices=False)
    _, sB, VtB = torch.linalg.svd(Yc, full_matrices=False)
    return (mu_x, mu_y, Xc, Yc, sA, VtA, sB, VtB)


def apply_linear_map(mp: Dict[str, Any], X: torch.Tensor) -> torch.Tensor:
    return ((X.double() - mp["mu_x"]) @ mp["M"] + mp["mu_y"]).float()


def compose_linear_maps(mp_ab: Dict[str, Any], mp_bc: Dict[str, Any]) -> Dict[str, Any]:
    """Exact algebraic composition of (A -> B) followed by (B -> C): ZERO runtime call to model B!"""
    M_ac = mp_ab["M"] @ mp_bc["M"]
    shift_b = mp_ab["mu_y"] - mp_bc["mu_x"]
    mu_y_eff = mp_bc["mu_y"] + shift_b @ mp_bc["M"]
    return {"mu_x": mp_ab["mu_x"], "mu_y": mu_y_eff, "M": M_ac}


def polar_geodesic_transform(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    gamma: float = 0.5,
    lam: float = 1.0,
    kappa_cap: Optional[float] = 25.0,
    Q_prior: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float]:
    """
    Exact Polar-Geodesic Deformation on SPD(K) (Image 2: A_m = Q_m P_m, T_m(gamma) = Q_m P_m^gamma):
      1. Fit null-space-preserving regularized linear map A_m in R^{K x K} toward prior rotation Q_prior
         (so unseen/null directions stay orthogonal instead of collapsing to 0!):
           min_A || X A - Y ||_F^2 + lam || A - Q_prior ||_F^2
           => A = (X^T X + lam I)^{-1} (X^T Y + lam Q_prior)
      2. Compute exact Polar Decomposition via SVD A = U S V^T:
           Q = U V^T  (proper rotation in SO(K) if det flipped)
           P = V S V^T (symmetric positive definite stretch in SPD(K))
      3. Optional spectral floor (conditioning cap before geodesic power) and SPD geodesic:
           T(gamma) = Q @ V @ diag(S_clamped^gamma) @ V^T = U @ diag(S_clamped^gamma) @ V^T
         Note: gamma=0.0 => pure orthogonal rotation Q (kappa=1.0),
               gamma=0.5 => Latent-PG geodesic midpoint (kappa = sqrt(kappa(P))),
               gamma=1.0 => full regularized linear map A.
    """
    X64, Y64 = X_tr.double(), Y_tr.double()
    K = X64.shape[1]
    eye = torch.eye(K, dtype=torch.float64)
    if Q_prior is None:
        # Global Procrustes prior on the provided pairs
        U0, _, Vt0 = torch.linalg.svd(X64.T @ Y64, full_matrices=False)
        Q_prior = U0 @ Vt0
    A = torch.linalg.solve(X64.T @ X64 + lam * eye, X64.T @ Y64 + lam * Q_prior)
    U, S, Vt = torch.linalg.svd(A, full_matrices=False)
    s_max = float(S[0].item())
    s_min = float(S[-1].item())
    if kappa_cap is not None and s_max > 0:
        S_clamped = S.clamp(min=s_max / kappa_cap)
    else:
        S_clamped = S.clamp(min=1e-6)
    S_pow = S_clamped.pow(gamma)
    T = (U * S_pow.unsqueeze(0)) @ Vt
    kappa_eff = float((S_pow[0] / S_pow[-1].clamp_min(1e-12)).item())
    return T, kappa_eff


def cosine_kmeans(X: torch.Tensor, M: int, iters: int = 25, seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic cosine k-means++ on unit sphere for coordinate-free Local Orthogonal Atlas charts."""
    Xn = F.normalize(X.double(), dim=-1)
    N = Xn.shape[0]
    if M == 1:
        c = F.normalize(Xn.mean(0, keepdim=True), dim=-1)
        return c, torch.zeros(N, dtype=torch.long)
    rng = np.random.default_rng(seed)
    centers = [Xn[int(rng.integers(0, N))]]
    for _ in range(1, M):
        C = torch.stack(centers, dim=0)
        sims = (Xn @ C.T).max(dim=1).values
        d2 = (1.0 - sims).clamp_min(1e-9).numpy()
        probs = d2 / d2.sum()
        centers.append(Xn[int(rng.choice(N, p=probs))])
    C = torch.stack(centers, dim=0)
    labels = torch.zeros(N, dtype=torch.long)
    for _ in range(iters):
        sims = Xn @ C.T
        new_labels = sims.argmax(dim=1)
        if torch.equal(new_labels, labels):
            break
        labels = new_labels
        for m in range(M):
            mask = labels == m
            if mask.sum() > 0:
                C[m] = F.normalize(Xn[mask].mean(0), dim=-1)
    return C, labels


def precompute_chart_split(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_te: torch.Tensor,
    Y_te: torch.Tensor,
    K_chart: int,
) -> Dict[str, Any]:
    """Strict train-only PCA chart (float32 SVD, float64 projection) cached across all (M, gamma) configs."""
    Xt32, Yt32 = X_tr.float(), Y_tr.float()
    mux32, muy32 = Xt32.mean(0, keepdim=True), Yt32.mean(0, keepdim=True)
    _, _, VtX = torch.linalg.svd(Xt32 - mux32, full_matrices=False)
    _, _, VtY = torch.linalg.svd(Yt32 - muy32, full_matrices=False)
    r = min(int(K_chart), VtX.shape[0], VtY.shape[0])
    Vx, Vy = VtX[:r].T.double().contiguous(), VtY[:r].T.double().contiguous()
    mu_x, mu_y = mux32.double(), muy32.double()

    X_tr_pca = (X_tr.double() - mu_x) @ Vx
    Y_tr_pca = (Y_tr.double() - mu_y) @ Vy
    X_te_pca = (X_te.double() - mu_x) @ Vx
    Y_te_pca = (Y_te.double() - mu_y) @ Vy

    Zx_tr = F.normalize(X_tr_pca, dim=-1)
    Zy_tr = F.normalize(Y_tr_pca, dim=-1)
    Zx_te = F.normalize(X_te_pca, dim=-1)
    Zy_te = F.normalize(Y_te_pca, dim=-1)
    rad_scale = float((Y_tr_pca.norm(dim=-1).mean() / X_tr_pca.norm(dim=-1).mean().clamp_min(1e-9)).item())
    U_g, _, Vt_g = torch.linalg.svd(Zx_tr.T @ Zy_tr, full_matrices=False)
    Q_global = U_g @ Vt_g
    return {
        "K_chart": r, "mu_x": mu_x, "mu_y": mu_y, "Vx": Vx, "Vy": Vy,
        "X_te_pca": X_te_pca, "Zx_tr": Zx_tr, "Zy_tr": Zy_tr, "Zx_te": Zx_te, "Zy_te": Zy_te,
        "rad_scale": rad_scale, "Q_global": Q_global, "Y_te": Y_te.float(),
    }


def fit_and_eval_local_atlas(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_te: torch.Tensor,
    Y_te: torch.Tensor,
    K_chart: int,
    M: int,
    gamma: float,
    lam_local: float = 5.0,
    soft_temp: Optional[float] = None,
    seed: int = 0,
    chart_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Strict train-only spherical PCA chart to common dim K_chart + Coordinate-Free Local Orthogonal Atlas
    with Polar-Geodesic Deformation T_m(gamma) = Q_m P_m^gamma.
    Maps X_te -> Y_te in BOTH chart space (for retrieval) and full Y space (for frozen target probe).
    """
    cc = chart_cache if chart_cache is not None else precompute_chart_split(X_tr, Y_tr, X_te, Y_te, K_chart)
    K_chart = cc["K_chart"]
    mu_y, Vy, X_te_pca = cc["mu_y"], cc["Vy"], cc["X_te_pca"]
    Zx_tr, Zy_tr, Zx_te, Zy_te = cc["Zx_tr"], cc["Zy_tr"], cc["Zx_te"], cc["Zy_te"]
    rad_scale, Q_global = cc["rad_scale"], cc["Q_global"]

    centers, labels = cosine_kmeans(Zx_tr, M=M, seed=seed)
    T_list, kappas = [], []
    # Also compute raw unregularized linear kappa for comparison
    raw_kappas = []
    for m in range(M):
        mask = labels == m
        if int(mask.sum()) < 4:
            T_m, kap = Q_global, 1.0
            raw_k = 1.0
        else:
            Xm, Ym = Zx_tr[mask], Zy_tr[mask]
            # Raw unregularized/lightly-regularized condition number diagnostic
            A_raw = torch.linalg.solve(Xm.T @ Xm + 1e-3 * torch.eye(Xm.shape[1], dtype=torch.float64), Xm.T @ Ym)
            s_raw = torch.linalg.svdvals(A_raw)
            raw_k = float((s_raw[0] / s_raw[-1].clamp_min(1e-9)).item())
            T_m, kap = polar_geodesic_transform(
                Xm, Ym, gamma=gamma, lam=lam_local, kappa_cap=25.0, Q_prior=Q_global
            )
        T_list.append(T_m)
        kappas.append(kap)
        raw_kappas.append(raw_k)

    # Route test queries coordinate-free via nearest source-chart centroid
    sims_c = Zx_te @ centers.T  # (N_te, M)
    if soft_temp is None or M == 1:
        assign = sims_c.argmax(dim=1)
        Zy_pred = torch.empty_like(Zx_te)
        Y_te_pca_pred = torch.empty_like(X_te_pca)
        for m in range(M):
            mask = assign == m
            if mask.any():
                Zy_pred[mask] = Zx_te[mask] @ T_list[m]
                Y_te_pca_pred[mask] = (X_te_pca[mask] @ T_list[m]) * rad_scale
    else:
        w = F.softmax(sims_c / soft_temp, dim=-1)  # (N_te, M)
        Zy_pred = torch.zeros_like(Zx_te)
        Y_te_pca_pred = torch.zeros_like(X_te_pca)
        for m in range(M):
            Zy_pred += w[:, m : m + 1] * (Zx_te @ T_list[m])
            Y_te_pca_pred += w[:, m : m + 1] * ((X_te_pca @ T_list[m]) * rad_scale)

    Zy_pred_n = F.normalize(Zy_pred, dim=-1)
    S_ret = Zy_pred_n @ Zy_te.T
    top1_all = float((S_ret.argmax(dim=1) == torch.arange(Zy_te.shape[0])).float().mean().item())
    diag_cos = float((Zy_pred_n * Zy_te).sum(dim=-1).mean().item())

    # 1-of-40 retrieval (averaged over 50 random 40-image draws for direct comparison with Tensor-Slayer!)
    rng = np.random.default_rng(123)
    n_te = Zy_te.shape[0]
    r40_list = []
    if n_te >= 40:
        for _ in range(50):
            sub = rng.choice(n_te, size=40, replace=False)
            S_sub = Zy_pred_n[sub] @ Zy_te[sub].T
            r40_list.append(float((S_sub.argmax(dim=1) == torch.arange(40)).float().mean().item()))
    top1_40 = float(np.mean(r40_list)) if r40_list else top1_all

    Y_hat_full = (Y_te_pca_pred @ Vy.T + mu_y).float()
    return {
        "M": M,
        "gamma": gamma,
        "soft_temp": soft_temp,
        "K_chart": K_chart,
        "top1_all_pct": round(100.0 * top1_all, 2),
        "top1_40_pct": round(100.0 * top1_40, 2),
        "chart_cos": round(diag_cos, 4),
        "full_centered_cos": round(centered_cosine(Y_hat_full, cc["Y_te"]), 4),
        "mean_kappa_T": round(float(np.mean(kappas)), 2),
        "median_raw_kappa_A": round(float(np.median(raw_kappas)), 1),
        "Y_hat_full": Y_hat_full,
    }


# =============================================================================
# PART 1A: TEXT EMBEDDERS (PLATONIC_ROTATION ZOO — STRICT TRAIN-ONLY PCA!)
# =============================================================================

def run_part1a_text_embedders() -> Dict[str, Any]:
    print("\n================ PART 1A: TEXT EMBEDDER SHOOTOUT (LOCAL ATLAS + CHAINS) ================", flush=True)
    emb_dir = EXT_AUDIT / "platonic_rotation" / "embeddings"
    corpus = [json.loads(l) for l in (emb_dir / "corpus.jsonl").read_text().splitlines() if l.strip()]
    domains = sorted(set(r["domain"] for r in corpus))

    names = [
        "gemini-embedding-001",
        "openai-text-embedding-3-large",
        "st__BAAI__bge-large-en-v1.5",
        "st__intfloat__e5-large-v2",
        "st__BAAI__bge-small-en-v1.5",
        "st__sentence-transformers__all-mpnet-base-v2",
    ]
    E = {n: torch.from_numpy(np.load(emb_dir / f"{n}.npy")).float() for n in names}
    N = len(corpus)
    rng = np.random.default_rng(0)
    perm = rng.permutation(N)
    tr_idx, te_idx = perm[:1400], perm[1400:]

    # 1. Local Orthogonal Atlas + Polar-Geodesic vs Global Procrustes on OpenAI-3-large -> BGE-large
    #    (cross-family pair where platonic_rotation showed hardest gap)
    X_all = E["openai-text-embedding-3-large"]
    Y_all = E["st__BAAI__bge-large-en-v1.5"]

    id_grid, ood_grid = [], []
    configs = [
        (1, 0.0, None),   # Global Procrustes
        (1, 0.5, None),   # Global Polar-Geodesic
        (1, 1.0, None),   # Global Ridge
        (4, 0.0, None),   # Local-SO M=4 (hard)
        (4, 0.5, None),   # Latent-PG M=4 (hard)
        (4, 0.5, 0.10),   # Latent-PG M=4 (soft)
        (4, 1.0, None),   # Local-Ridge M=4
        (8, 0.0, None),   # Local-SO M=8
        (8, 0.5, None),   # Latent-PG M=8 (hard)
        (8, 0.5, 0.10),   # Latent-PG M=8 (soft)
    ]
    # Precompute strict train-only PCA charts ONCE for ID + all 10 LODO folds!
    cc_id = precompute_chart_split(X_all[tr_idx], Y_all[tr_idx], X_all[te_idx], Y_all[te_idx], K_chart=128)
    cc_lodo = {}
    for dom in domains:
        h_i = np.array([r["idx"] for r in corpus if r["domain"] == dom])
        t_i = np.setdiff1d(np.arange(N), h_i)
        cc_lodo[dom] = precompute_chart_split(X_all[t_i], Y_all[t_i], X_all[h_i], Y_all[h_i], K_chart=128)

    for M, gam, st in configs:
        res_id = fit_and_eval_local_atlas(
            X_all[tr_idx], Y_all[tr_idx], X_all[te_idx], Y_all[te_idx],
            K_chart=128, M=M, gamma=gam, lam_local=5.0, soft_temp=st, chart_cache=cc_id,
        )
        res_id.pop("Y_hat_full")
        id_grid.append(res_id)

        # Strict Leave-One-Domain-Out across all 10 domains (zero test leakage in PCA OR charts!)
        dom_t1, dom_cos = [], []
        for dom in domains:
            rd = fit_and_eval_local_atlas(
                X_all[:1], Y_all[:1], X_all[:1], Y_all[:1],
                K_chart=128, M=M, gamma=gam, lam_local=5.0, soft_temp=st, chart_cache=cc_lodo[dom],
            )
            dom_t1.append(rd["top1_all_pct"])
            dom_cos.append(rd["chart_cos"])
        ood_grid.append({
            "M": M, "gamma": gam, "soft_temp": st,
            "lodo_mean_top1_pct": round(float(np.mean(dom_t1)), 2),
            "lodo_min_top1_pct": round(float(np.min(dom_t1)), 2),
            "lodo_mean_cos": round(float(np.mean(dom_cos)), 4),
        })
        print(
            f"  [Text OpenAI->BGE-L] M={M:2d} gam={gam:.1f} soft={str(st):4s} | "
            f"ID-600={res_id['top1_all_pct']:5.2f}% (cos={res_id['chart_cos']:.4f}, kap={res_id['mean_kappa_T']:.2f}) | "
            f"LODO-200={ood_grid[-1]['lodo_mean_top1_pct']:5.2f}% (min={ood_grid[-1]['lodo_min_top1_pct']:5.2f}%)",
            flush=True,
        )

    # 2. 3-Model Platonic Rotation Chains on Text Embedders (strict train-only PCA D=128)
    chains = [
        ("gemini-embedding-001", "st__intfloat__e5-large-v2", "openai-text-embedding-3-large"),
        ("st__BAAI__bge-small-en-v1.5", "st__intfloat__e5-large-v2", "openai-text-embedding-3-large"),
        ("st__sentence-transformers__all-mpnet-base-v2", "st__BAAI__bge-large-en-v1.5", "gemini-embedding-001"),
        ("openai-text-embedding-3-large", "st__BAAI__bge-small-en-v1.5", "st__sentence-transformers__all-mpnet-base-v2"),
    ]
    chain_rows = []
    for a, b, c in chains:
        mp_ac = fit_whitened_procrustes(E[a][tr_idx], E[c][tr_idx], rank=128, alpha=0.0)
        mp_ab = fit_whitened_procrustes(E[a][tr_idx], E[b][tr_idx], rank=128, alpha=0.0)
        mp_bc = fit_whitened_procrustes(E[b][tr_idx], E[c][tr_idx], rank=128, alpha=0.0)
        mp_abc = compose_linear_maps(mp_ab, mp_bc)

        Yc_te = F.normalize(E[c][te_idx].double() - E[c][tr_idx].double().mean(0, keepdim=True), dim=-1)
        pred_dir = F.normalize(apply_linear_map(mp_ac, E[a][te_idx]).double() - E[c][tr_idx].double().mean(0, keepdim=True), dim=-1)
        pred_chn = F.normalize(apply_linear_map(mp_abc, E[a][te_idx]).double() - E[c][tr_idx].double().mean(0, keepdim=True), dim=-1)

        t1_dir = float(((pred_dir @ Yc_te.T).argmax(dim=1) == torch.arange(len(te_idx))).float().mean().item())
        t1_chn = float(((pred_chn @ Yc_te.T).argmax(dim=1) == torch.arange(len(te_idx))).float().mean().item())
        ratio = round(100.0 * t1_chn / max(t1_dir, 1e-6), 2)
        chain_rows.append({
            "chain": f"{a.split('__')[-1]} -> {b.split('__')[-1]} -> {c.split('__')[-1]}",
            "direct_top1_pct": round(100.0 * t1_dir, 2),
            "chain_top1_pct": round(100.0 * t1_chn, 2),
            "retention_pct": ratio,
            "direct_cos": round(centered_cosine(apply_linear_map(mp_ac, E[a][te_idx]), E[c][te_idx]), 4),
            "chain_cos": round(centered_cosine(apply_linear_map(mp_abc, E[a][te_idx]), E[c][te_idx]), 4),
        })
        print(f"  [Text Chain] {chain_rows[-1]['chain']}: direct={chain_rows[-1]['direct_top1_pct']:.2f}% chain={chain_rows[-1]['chain_top1_pct']:.2f}% (ret={ratio:.1f}%)", flush=True)

    return {"openai_to_bge_id": id_grid, "openai_to_bge_lodo": ood_grid, "text_chains": chain_rows}


# =============================================================================
# PART 1B: VISION SHOOTOUT (DINOv3-L, ConvNeXt CNN, SigLIP-2 VLM -> DINOv3-S)
# =============================================================================

def fit_linear_probe(X_tr: torch.Tensor, y_tr: torch.Tensor, n_classes: int, steps: int = 300) -> nn.Linear:
    torch.manual_seed(0)
    Xn = F.normalize(X_tr.float(), dim=-1)
    probe = nn.Linear(Xn.shape[1], n_classes)
    opt = torch.optim.AdamW(probe.parameters(), lr=3e-2, weight_decay=1e-3)
    for _ in range(steps):
        loss = F.cross_entropy(probe(Xn), y_tr)
        opt.zero_grad(); loss.backward(); opt.step()
    probe.eval()
    return probe


@torch.no_grad()
def eval_probe_acc(probe: nn.Linear, X_te: torch.Tensor, y_te: torch.Tensor) -> float:
    preds = probe(F.normalize(X_te.float(), dim=-1)).argmax(dim=-1)
    return round(100.0 * float((preds == y_te).float().mean().item()), 2)


def load_flowers_subset(max_per_class_tr: int = 8, max_per_class_te: int = 4):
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
        return imgs, torch.tensor(labels, dtype=torch.long)
    return pick(ds_tr, max_per_class_tr), pick(ds_te, max_per_class_te)


@torch.no_grad()
def extract_timm_cls(model_id: str, imgs: List[Any], device: torch.device, batch: int = 64) -> torch.Tensor:
    m = timm.create_model(model_id, pretrained=True, num_classes=0).to(device).eval()
    cfg = timm.data.resolve_model_data_config(m)
    tf = timm.data.create_transform(**cfg, is_training=False)
    out = []
    for i in range(0, len(imgs), batch):
        x = torch.stack([tf(im) for im in imgs[i:i+batch]]).to(device)
        out.append(m(x).float().cpu())
    del m; gc.collect()
    if device.type == "mps": torch.mps.empty_cache()
    return torch.cat(out, dim=0)


@torch.no_grad()
def extract_siglip2_cls(imgs: List[Any], device: torch.device, batch: int = 64) -> torch.Tensor:
    mid = "google/siglip2-base-patch16-224"
    proc = AutoImageProcessor.from_pretrained(mid)
    m = AutoModel.from_pretrained(mid).vision_model.to(device).eval()
    out = []
    for i in range(0, len(imgs), batch):
        inp = proc(images=imgs[i:i+batch], return_tensors="pt").to(device)
        o = m(**inp)
        vec = o.pooler_output if getattr(o, "pooler_output", None) is not None else o.last_hidden_state.mean(dim=1)
        out.append(vec.float().cpu())
    del m; gc.collect()
    if device.type == "mps": torch.mps.empty_cache()
    return torch.cat(out, dim=0)


def run_part1b_vision(device: torch.device) -> Dict[str, Any]:
    print("\n================ PART 1B: VISION SHOOTOUT (LATENT-PG, OOD SPECIES, CHAINS, 1-of-40) ================", flush=True)
    (imgs_tr, y_tr), (imgs_te, y_te) = load_flowers_subset(8, 4)
    all_imgs = imgs_tr + imgs_te
    n_tr = len(imgs_tr)
    print(f"  Loaded Flowers-102: n_tr={n_tr}, n_te={len(imgs_te)} (102 species)", flush=True)

    feats = {}
    feats["DINOv3-Small"] = extract_timm_cls("hf-hub:timm/vit_small_patch16_dinov3.lvd1689m", all_imgs, device)
    feats["DINOv3-Large"] = extract_timm_cls("hf-hub:timm/vit_large_patch16_dinov3.lvd1689m", all_imgs, device)
    feats["ConvNeXt-Base"] = extract_timm_cls("hf-hub:timm/convnext_base.dinov3_lvd1689m", all_imgs, device)
    feats["SigLIP-2"] = extract_siglip2_cls(all_imgs, device)

    # Train native frozen 102-class probe on DINOv3-Small train split
    Y_tr_all = feats["DINOv3-Small"][:n_tr]
    Y_te_all = feats["DINOv3-Small"][n_tr:]
    probe_small = fit_linear_probe(Y_tr_all, y_tr, n_classes=102)
    native_probe_acc = eval_probe_acc(probe_small, Y_te_all, y_te)
    print(f"  Native DINOv3-Small 102-class probe acc = {native_probe_acc:.2f}%", flush=True)

    # Disjoint OOD species split: train on classes 0..81 (82 species), test on completely UNSEEN classes 82..101 (20 species)!
    y_all = torch.cat([y_tr, y_te], dim=0)
    ood_tr_mask = y_all < 82
    ood_te_mask = y_all >= 82

    donors = ["DINOv3-Large", "ConvNeXt-Base", "SigLIP-2"]
    configs = [
        (1, 0.0, None),   # Global Procrustes
        (1, 0.25, None),  # Global Polar-Geodesic gamma=0.25
        (1, 0.5, None),   # Global Polar-Geodesic gamma=0.50
        (1, 0.75, None),  # Global Polar-Geodesic gamma=0.75
        (1, 1.0, None),   # Global Regularized Ridge
        (4, 0.0, None),   # Latent-SO M=4
        (4, 0.5, None),   # Latent-PG M=4 (hard)
        (4, 0.5, 0.15),   # Latent-PG M=4 (soft)
        (4, 1.0, None),   # Local Ridge M=4
        (8, 0.0, None),   # Latent-SO M=8
        (8, 0.5, None),   # Latent-PG M=8 (hard)
        (8, 0.5, 0.15),   # Latent-PG M=8 (soft)
        (16, 0.5, None),  # Latent-PG M=16 (hard)
    ]

    pair_results = {}
    for dn in donors:
        X_tr, X_te = feats[dn][:n_tr], feats[dn][n_tr:]
        X_ood_tr, X_ood_te = feats[dn][ood_tr_mask], feats[dn][ood_te_mask]
        Y_ood_tr, Y_ood_te = feats["DINOv3-Small"][ood_tr_mask], feats["DINOv3-Small"][ood_te_mask]

        cc_v_id = precompute_chart_split(X_tr, Y_tr_all, X_te, Y_te_all, K_chart=128)
        cc_v_ood = precompute_chart_split(X_ood_tr, Y_ood_tr, X_ood_te, Y_ood_te, K_chart=128)
        id_rows, ood_rows = [], []
        print(f"\n  --- Vision Donor: {dn} ({X_tr.shape[1]}D) -> DINOv3-Small (384D) ---", flush=True)
        for M, gam, st in configs:
            rid = fit_and_eval_local_atlas(
                X_tr, Y_tr_all, X_te, Y_te_all,
                K_chart=128, M=M, gamma=gam, lam_local=5.0, soft_temp=st, chart_cache=cc_v_id,
            )
            rid["probe_102_pct"] = eval_probe_acc(probe_small, rid.pop("Y_hat_full"), y_te)
            id_rows.append(rid)

            rood = fit_and_eval_local_atlas(
                X_ood_tr, Y_ood_tr, X_ood_te, Y_ood_te,
                K_chart=128, M=M, gamma=gam, lam_local=5.0, soft_temp=st, chart_cache=cc_v_ood,
            )
            rood.pop("Y_hat_full")
            ood_rows.append(rood)
            print(
                f"    M={M:2d} gam={gam:4.2f} soft={str(st):4s} | "
                f"ID: R@1(408)={rid['top1_all_pct']:5.2f}% R@1(40)={rid['top1_40_pct']:5.2f}% probe={rid['probe_102_pct']:5.2f}% kap={rid['mean_kappa_T']:4.2f} | "
                f"UNSEEN-20-SPECIES: R@1(240)={rood['top1_all_pct']:5.2f}% R@1(40)={rood['top1_40_pct']:5.2f}% cos={rood['chart_cos']:.4f}",
                flush=True,
            )

        # Also test full-dim 384D Procrustes & 256D compressed Procrustes for 1-of-40 / 1-of-408 comparison!
        rank_rows = []
        for rk in (32, 64, 128, 256, 384):
            mp = fit_whitened_procrustes(X_tr, Y_tr_all, rank=rk, alpha=0.0)
            Yhat = apply_linear_map(mp, X_te)
            p_acc = eval_probe_acc(probe_small, Yhat, y_te)
            Yh_n = F.normalize(Yhat.double() - Y_tr_all.double().mean(0, keepdim=True), dim=-1)
            Yt_n = F.normalize(Y_te_all.double() - Y_tr_all.double().mean(0, keepdim=True), dim=-1)
            t1_all = float(((Yh_n @ Yt_n.T).argmax(dim=1) == torch.arange(len(Y_te_all))).float().mean().item())
            rng = np.random.default_rng(123)
            r40 = [float(((Yh_n[s] @ Yt_n[s].T).argmax(dim=1) == torch.arange(40)).float().mean().item())
                   for s in (rng.choice(len(Y_te_all), 40, replace=False) for _ in range(50))]
            rank_rows.append({
                "rank": rk,
                "probe_102_pct": p_acc,
                "top1_408_pct": round(100.0 * t1_all, 2),
                "top1_40_pct": round(100.0 * float(np.mean(r40)), 2),
                "centered_cos": round(centered_cosine(Yhat, Y_te_all), 4),
            })
        pair_results[dn] = {"id_atlas_grid": id_rows, "ood_unseen_species_grid": ood_rows, "rank_sweep": rank_rows}

    # Cross-architecture 3-model Vision Chains (e.g. SigLIP-2 -> ConvNeXt-Base -> DINOv3-Small)!
    v_chains = [
        ("SigLIP-2", "ConvNeXt-Base", "DINOv3-Small"),
        ("SigLIP-2", "DINOv3-Large", "DINOv3-Small"),
        ("ConvNeXt-Base", "DINOv3-Large", "DINOv3-Small"),
        ("DINOv3-Large", "ConvNeXt-Base", "DINOv3-Small"),
        ("DINOv3-Small", "ConvNeXt-Base", "SigLIP-2"),
    ]
    vchain_rows = []
    print("\n  --- Vision Cross-Architecture 3-Model Rotation Chains (rank=256) ---", flush=True)
    for a, b, c in v_chains:
        Xa_tr, Xa_te = feats[a][:n_tr], feats[a][n_tr:]
        Xb_tr = feats[b][:n_tr]
        Xc_tr, Xc_te = feats[c][:n_tr], feats[c][n_tr:]
        mp_ac = fit_whitened_procrustes(Xa_tr, Xc_tr, rank=256, alpha=0.0)
        mp_ab = fit_whitened_procrustes(Xa_tr, Xb_tr, rank=256, alpha=0.0)
        mp_bc = fit_whitened_procrustes(Xb_tr, Xc_tr, rank=256, alpha=0.0)
        mp_abc = compose_linear_maps(mp_ab, mp_bc)

        pred_d = apply_linear_map(mp_ac, Xa_te)
        pred_c = apply_linear_map(mp_abc, Xa_te)
        mu_c = Xc_tr.double().mean(0, keepdim=True)
        Yc_n = F.normalize(Xc_te.double() - mu_c, dim=-1)
        Pd_n = F.normalize(pred_d.double() - mu_c, dim=-1)
        Pc_n = F.normalize(pred_c.double() - mu_c, dim=-1)
        t1_d = float(((Pd_n @ Yc_n.T).argmax(dim=1) == torch.arange(len(Xc_te))).float().mean().item())
        t1_c = float(((Pc_n @ Yc_n.T).argmax(dim=1) == torch.arange(len(Xc_te))).float().mean().item())
        row = {
            "chain": f"{a} -> {b} -> {c}",
            "direct_r1_408_pct": round(100.0 * t1_d, 2),
            "chain_r1_408_pct": round(100.0 * t1_c, 2),
            "retention_pct": round(100.0 * t1_c / max(t1_d, 1e-6), 2),
            "direct_cos": round(centered_cosine(pred_d, Xc_te), 4),
            "chain_cos": round(centered_cosine(pred_c, Xc_te), 4),
        }
        if c == "DINOv3-Small":
            row["direct_probe_102_pct"] = eval_probe_acc(probe_small, pred_d, y_te)
            row["chain_probe_102_pct"] = eval_probe_acc(probe_small, pred_c, y_te)
        vchain_rows.append(row)
        print(f"    {row['chain']:42s}: dir={row['direct_r1_408_pct']:5.2f}% chn={row['chain_r1_408_pct']:5.2f}% (ret={row['retention_pct']:5.1f}%)", flush=True)

    return {
        "native_dinov3_small_probe_102_pct": native_probe_acc,
        "donor_to_dinov3_small": pair_results,
        "vision_chains": vchain_rows,
    }


# =============================================================================
# PART 2: CROSS-FAMILY LLM CHAINS, 256D COMPRESSION, & PLATO'S IMPRINT AUDIT
# =============================================================================

def get_llm_layers(model):
    if hasattr(model, "backbone") and hasattr(model.backbone, "layers"):
        return model.backbone.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    raise AttributeError(f"Unknown layer container for {type(model).__name__}")


def load_s1_v2_facts() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    p = pathlib.Path("/Users/eric/.gemini/antigravity/scratch/onn-latent-geometry/eval/suites_v2/s1_v2_factual_swap.jsonl")
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    fit_rows = [r for r in rows if r["split"] == "fit"]
    eval_rows = [r for r in rows if r["split"] != "fit"]
    return fit_rows, eval_rows


def build_pos0_prompts(rows: List[Dict[str, Any]]) -> List[Tuple[str, str, str]]:
    """Build subject-at-position-0 prompts (like CounterFact!) from unique S1_v2 facts."""
    seen = set()
    out = []
    for r in rows:
        for subj, prompt, target in [
            (r["donor_subject"], r["donor_prompt"], r["donor_target"]),
            (r["recipient_subject"], r["recipient_prompt"], r["recipient_target"]),
        ]:
            key = (r["relation"], subj)
            if key in seen:
                continue
            seen.add(key)
            if r["relation"] == "country_capital":
                p0 = f"{subj}'s capital city is"
            elif r["relation"] == "element_symbol":
                p0 = f"{subj} has the chemical symbol"
            elif r["relation"] == "author_work":
                p0 = f"{subj} was written by"
            elif r["relation"] == "language_country":
                p0 = f"{subj} has the official language"
            else:
                # Move subject to position 0 if present
                if subj in prompt:
                    idx = prompt.index(subj)
                    p0 = prompt[idx:]
                else:
                    p0 = prompt
            out.append((subj, p0, target))
    return out


class LLMHelper:
    def __init__(self, model_id: str, name: str, device: torch.device, sink_mode: str = "nl_bos"):
        self.model_id = model_id
        self.name = name
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.has_auto_bos = (
            len(self.tok.encode("Hello", add_special_tokens=True))
            > len(self.tok.encode("Hello", add_special_tokens=False))
        )
        self.set_sink_mode(sink_mode)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16
        ).to(device).eval()
        self.layers = get_llm_layers(self.model)
        self.n_layers = len(self.layers)
        self.d_model = int(getattr(self.model.config, "hidden_size", None) or self.model.config.text_config.hidden_size)

    def set_sink_mode(self, mode: str):
        self.sink_mode = mode
        if self.has_auto_bos or mode == "no_bos":
            self.prefix = ""
        elif mode == "eot_bos":
            self.prefix = self.tok.bos_token or self.tok.eos_token or ""
        elif mode == "nl_bos":
            self.prefix = "\n"
        else:
            raise ValueError(mode)

    def encode_prompt_and_subj_span(self, text: str, subject: str) -> Tuple[List[int], int, int]:
        full = self.prefix + text
        enc = self.tok(full, add_special_tokens=True, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        offs = enc["offset_mapping"]
        s0 = full.find(subject)
        if s0 < 0:
            return ids, len(ids) - 1, len(ids) - 1
        s1 = s0 + len(subject)
        ov = [i for i, (a, b) in enumerate(offs) if b > s0 and a < s1 and b > a]
        if ov:
            return ids, ov[0], ov[-1]
        return ids, len(ids) - 1, len(ids) - 1

    def first_target_tok(self, target: str) -> int:
        toks = self.tok.encode(target, add_special_tokens=False)
        return int(toks[0]) if toks else -1

    @torch.no_grad()
    def extract_all_layers_at_pos(self, items: List[Tuple[str, str]], pos_kind: str = "subj_last") -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]]]:
        """Extract hidden states AFTER each layer `l` at either subject-last or prompt-last token.
        Returns H: (N, L, D) float32 CPU, logits: (N, V) float32 CPU, spans: [(s_st, s_en)].
        """
        N = len(items)
        H = torch.empty((N, self.n_layers, self.d_model), dtype=torch.float32)
        logits_out = []
        spans = []
        for i, (text, subj) in enumerate(items):
            ids, s_st, s_en = self.encode_prompt_and_subj_span(text, subj)
            spans.append((s_st, s_en))
            pos = s_en if pos_kind == "subj_last" else (len(ids) - 1)
            inp = torch.tensor([ids], dtype=torch.long, device=self.device)
            buf = [None] * self.n_layers
            handles = []
            def make_hk(li):
                def hk(_m, _in, out):
                    h = out[0] if isinstance(out, tuple) else out
                    buf[li] = h[0, pos].detach().float().cpu()
                return hk
            for li in range(self.n_layers):
                handles.append(self.layers[li].register_forward_hook(make_hk(li)))
            try:
                lg = self.model(input_ids=inp, use_cache=False).logits[0, -1].detach().float().cpu()
            finally:
                for h in handles:
                    h.remove()
            for li in range(self.n_layers):
                H[i, li] = buf[li]
            logits_out.append(lg)
        return H, torch.stack(logits_out, dim=0), spans

    @torch.no_grad()
    def extract_wikitext_all_layers(self, texts: List[str]) -> List[Tuple[Dict[int, int], torch.Tensor]]:
        """Capture all-layer hidden states + char-end offset maps on WikiText paragraphs (with self.prefix)."""
        out = []
        plen = len(self.prefix)
        for txt in texts:
            full = self.prefix + txt
            enc = self.tok(full, add_special_tokens=True, return_offsets_mapping=True)
            ids = list(enc["input_ids"])
            offs = enc["offset_mapping"]
            if len(ids) < 10:
                continue
            # Cap at 160 tokens per paragraph for fast extraction
            ids = ids[:160]
            offs = offs[:160]
            end_map: Dict[int, int] = {}
            for pos, (s, e) in enumerate(offs):
                if pos > 0 and e > s and e > plen:
                    end_map[int(e - plen)] = pos
            inp = torch.tensor([ids], dtype=torch.long, device=self.device)
            buf = [None] * self.n_layers
            handles = []
            def make_hk(li):
                def hk(_m, _in, o):
                    h = o[0] if isinstance(o, tuple) else o
                    buf[li] = h[0].detach().float().cpu()  # (T, D)
                return hk
            for li in range(self.n_layers):
                handles.append(self.layers[li].register_forward_hook(make_hk(li)))
            try:
                self.model(input_ids=inp, use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            # Stack to (T, L, D)
            H_tld = torch.stack(buf, dim=1)
            out.append((end_map, H_tld))
        return out

    @torch.no_grad()
    def eval_layer_band_swap(
        self,
        eval_items: List[Tuple[str, str, int, int]],  # (recip_prompt, recip_subj, donor_tgt_id, recip_tgt_id)
        layer_payloads: Dict[int, torch.Tensor],      # {l_idx: (N, D)}
        pos_kind: str = "subj_last",
        prefix_mask: bool = False,
    ) -> Tuple[List[int], List[int]]:
        """Inject `layer_payloads[l][i]` after layer `l` at `pos_kind`, with optional subject-prefix masking."""
        bin_hits, top1_hits = [], []
        for i, (text, subj, td, tr) in enumerate(eval_items):
            ids, s_st, s_en = self.encode_prompt_and_subj_span(text, subj)
            pos = s_en if pos_kind == "subj_last" else (len(ids) - 1)
            inp = torch.tensor([ids], dtype=torch.long, device=self.device)
            seq_len = len(ids)
            attn_mask = torch.ones((1, seq_len), dtype=torch.long, device=self.device)
            if prefix_mask:
                m_st = max(1, s_st)
                if s_en > m_st:
                    attn_mask[0, m_st:s_en] = 0

            handles = []
            def make_hk(vec_cpu):
                vec_dev = vec_cpu.to(self.device)
                def hk(_m, _in, out):
                    is_tup = isinstance(out, tuple)
                    h = (out[0] if is_tup else out).clone()
                    h[0, pos] = vec_dev.to(h.dtype)
                    return (h,) + out[1:] if is_tup else h
                return hk

            for l_idx, payload in layer_payloads.items():
                handles.append(self.layers[l_idx].register_forward_hook(make_hk(payload[i])))
            try:
                kwargs = {"input_ids": inp, "use_cache": False}
                if prefix_mask:
                    kwargs["attention_mask"] = attn_mask
                logits = self.model(**kwargs).logits[0, -1].float()
            finally:
                for h in handles:
                    h.remove()
            bin_hits.append(int(logits[td].item() > logits[tr].item()))
            top1_hits.append(int(int(logits.argmax().item()) == td))
        return bin_hits, top1_hits


def mcnemar_from_hits(a: Sequence[int], b: Sequence[int]) -> float:
    b10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    b01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    return float(exact_mcnemar_p(b10, b01))


def geom_stats(X: torch.Tensor) -> Dict[str, float]:
    Xc = X.double() - X.double().mean(0, keepdim=True)
    s = torch.linalg.svdvals(Xc)
    s2 = s.pow(2)
    pr = float((s2.sum().pow(2) / (s2.pow(2).sum() + 1e-12)).item())
    med = float(s[:min(128, len(s))].median().item()) + 1e-8
    aniso = float(s[0].item() / med)
    return {"participation_ratio": round(pr, 2), "outlier_anisotropy": round(aniso, 2)}


def run_part2_llms(device: torch.device) -> Dict[str, Any]:
    print("\n================ PART 2: CROSS-FAMILY LLM CHAINS, 256D, & PLATO'S IMPRINT AUDIT ================", flush=True)
    fit_rows, eval_rows = load_s1_v2_facts()
    # Collect unique calibration facts from fit split ONLY (strictly disjoint from eval_rows!)
    fit_unique: List[Tuple[str, str, str]] = []
    seen_fit = set()
    for r in fit_rows:
        for p, s, t in [
            (r["donor_prompt"], r["donor_subject"], r["donor_target"]),
            (r["recipient_prompt"], r["recipient_subject"], r["recipient_target"]),
        ]:
            if p not in seen_fit:
                seen_fit.add(p)
                fit_unique.append((p, s, t))

    eval_donors = [(r["donor_prompt"], r["donor_subject"]) for r in eval_rows]
    eval_recips = [(r["recipient_prompt"], r["recipient_subject"]) for r in eval_rows]
    pos0_facts = build_pos0_prompts(fit_rows + eval_rows)
    print(f"  S1_v2 unique fit facts={len(fit_unique)}, eval swap pairs={len(eval_rows)}, pos0 prompts={len(pos0_facts)}", flush=True)

    # Load 3 distinct architectures: Qwen3.5-0.8B (GDN, BOS-less), Qwen3-0.6B (Dense, BOS-less),
    # Llama-3.2-1B (Llama GQA, auto-BOS), Nemotron-H-4B (Mamba-2 SSM, auto-BOS)!
    specs = [
        ("Qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B"),
        ("Qwen3-0.6B", "Qwen/Qwen3-0.6B"),
        ("Llama-3.2-1B", "unsloth/Llama-3.2-1B"),
        ("Nemotron-H-4B", "nvidia/Nemotron-H-4B-Base-8K"),
    ]

    # --- 2A. Position-0 Attention-Sink Audit (no_bos vs eot_bos vs nl_bos) on BOS-less Qwen models ---
    sink_audit: Dict[str, Any] = {}
    pos0_items = [(p0, subj) for subj, p0, _ in pos0_facts]
    pos0_tgts = [tgt for _, _, tgt in pos0_facts]

    # First extract Llama-3.2-1B mid-layer states on pos0_items as CKA partner
    llama_tmp = LLMHelper("unsloth/Llama-3.2-1B", "Llama-3.2-1B", device, sink_mode="nl_bos")
    H_llama_pos0, lg_llama_pos0, _ = llama_tmp.extract_all_layers_at_pos(pos0_items, pos_kind="subj_last")
    mid_llama = round(0.50 * (llama_tmp.n_layers - 1))
    llama_pos0_ok = sum(
        int(int(lg_llama_pos0[i].argmax().item()) == llama_tmp.first_target_tok(pos0_tgts[i]))
        for i in range(len(pos0_tgts))
    )
    print(f"  [Sink Partner] Llama-3.2-1B pos0 recall={llama_pos0_ok}/{len(pos0_tgts)} geom={geom_stats(H_llama_pos0[:, mid_llama])}", flush=True)
    del llama_tmp; gc.collect()
    if device.type == "mps": torch.mps.empty_cache()

    for qname, qid in [("Qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B"), ("Qwen3-0.6B", "Qwen/Qwen3-0.6B")]:
        Q = LLMHelper(qid, qname, device, sink_mode="no_bos")
        mid_q = round(0.50 * (Q.n_layers - 1))
        sink_audit[qname] = {}
        for sm in ("no_bos", "eot_bos", "nl_bos"):
            Q.set_sink_mode(sm)
            Hq, lgq, _ = Q.extract_all_layers_at_pos(pos0_items, pos_kind="subj_last")
            rec = sum(int(int(lgq[i].argmax().item()) == Q.first_target_tok(pos0_tgts[i])) for i in range(len(pos0_tgts)))
            gs = geom_stats(Hq[:, mid_q])
            cka = round(linear_cka(Hq[:, mid_q], H_llama_pos0[:, mid_llama]), 4)
            sink_audit[qname][sm] = {
                "recall": f"{rec}/{len(pos0_tgts)}",
                "recall_pct": round(100.0 * rec / len(pos0_tgts), 2),
                **gs,
                "cka_to_llama_mid": cka,
            }
            print(f"  [Sink Audit] {qname:13s} [{sm:7s}]: recall={rec:3d}/{len(pos0_tgts)} PR={gs['participation_ratio']:6.2f} aniso={gs['outlier_anisotropy']:7.2f} CKA->Llama={cka:.4f}", flush=True)
        del Q; gc.collect()
        if device.type == "mps": torch.mps.empty_cache()

    # --- 2B. Extract All-Layer States for All 4 Models (using nl_bos for BOS-less models!) ---
    wt_path = pathlib.Path("/Users/eric/.gemini/antigravity/scratch/onn-latent-geometry/eval/prose/wikitext_train.jsonl")
    wt_texts = [json.loads(l)["text"] for l in wt_path.read_text().splitlines() if l.strip()][:12]
    fit_items = [(p, s) for p, s, _ in fit_unique]
    cache: Dict[str, Dict[str, Any]] = {}
    for name, mid in specs:
        lm = LLMHelper(mid, name, device, sink_mode="nl_bos")
        wt_recs = lm.extract_wikitext_all_layers(wt_texts)
        H_fit_subj, lg_fit, _ = lm.extract_all_layers_at_pos(fit_items, pos_kind="subj_last")
        H_fit_last, _, _ = lm.extract_all_layers_at_pos(fit_items, pos_kind="prompt_last")
        H_evd_subj, lg_evd, _ = lm.extract_all_layers_at_pos(eval_donors, pos_kind="subj_last")
        H_evd_last, _, _ = lm.extract_all_layers_at_pos(eval_donors, pos_kind="prompt_last")
        H_evr_subj, lg_evr, _ = lm.extract_all_layers_at_pos(eval_recips, pos_kind="subj_last")
        H_evr_last, _, _ = lm.extract_all_layers_at_pos(eval_recips, pos_kind="prompt_last")

        # Check which eval pairs this model answers correctly on BOTH donor and recipient prompts
        td_ids = [lm.first_target_tok(r["donor_target"]) for r in eval_rows]
        tr_ids = [lm.first_target_tok(r["recipient_target"]) for r in eval_rows]
        ok_eval = [
            (int(lg_evd[i].argmax().item()) == td_ids[i])
            and (int(lg_evr[i].argmax().item()) == tr_ids[i])
            and (td_ids[i] != tr_ids[i])
            for i in range(len(eval_rows))
        ]
        print(f"  [Extracted] {name:14s} (L={lm.n_layers:2d}, D={lm.d_model:4d}): eval_both_ok={sum(ok_eval)}/{len(eval_rows)}", flush=True)
        cache[name] = {
            "mid": mid,
            "n_layers": lm.n_layers,
            "d_model": lm.d_model,
            "wt_recs": wt_recs,
            "H_fit_subj": H_fit_subj,
            "H_fit_last": H_fit_last,
            "H_evd_subj": H_evd_subj,
            "H_evd_last": H_evd_last,
            "H_evr_subj": H_evr_subj,
            "H_evr_last": H_evr_last,
            "td_ids": td_ids,
            "tr_ids": tr_ids,
            "ok_eval": ok_eval,
        }
        del lm; gc.collect()
        if device.type == "mps": torch.mps.empty_cache()

    def align_wt_pair(ra_wt, rb_wt, la: int, lb: int, cap: int = 1200) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for (ma, Ha), (mb, Hb) in zip(ra_wt, rb_wt):
            shared = sorted(set(ma.keys()) & set(mb.keys()))
            if not shared:
                continue
            ia = [ma[e] for e in shared]
            ib = [mb[e] for e in shared]
            xs.append(Ha[ia, la])
            ys.append(Hb[ib, lb])
        X = torch.cat(xs, dim=0)
        Y = torch.cat(ys, dim=0)
        if X.shape[0] > cap:
            X, Y = X[:cap], Y[:cap]
        return X, Y

    def get_cal_pair(ra_d, rb_d, la: int, lb: int, kind: str = "subj") -> Tuple[torch.Tensor, torch.Tensor]:
        Xw, Yw = align_wt_pair(ra_d["wt_recs"], rb_d["wt_recs"], la, lb, cap=1100)
        k = "H_fit_subj" if kind == "subj" else "H_fit_last"
        # Upweight factual anchors 3x alongside ~1,100 diverse prose tokens so rank up to 1024 is well-conditioned!
        Xf = ra_d[k][:, la].repeat(3, 1)
        Yf = rb_d[k][:, lb].repeat(3, 1)
        return torch.cat([Xw, Xf], dim=0), torch.cat([Yw, Yf], dim=0)

    def band_pairs(LA: int, LB: int, lo: float = 0.15, hi: float = 0.80) -> List[Tuple[int, int]]:
        l0 = max(0, round((LB - 1) * lo))
        l1 = min(LB - 1, round((LB - 1) * hi))
        return [(round(lb * (LA - 1) / max(LB - 1, 1)), lb) for lb in range(l0, l1 + 1)]

    # --- 2C. Evaluate on Each Recipient: Direct vs Chains vs 256D Compression vs Multi-Layer Band! ---
    # We test recipients: Llama-3.2-1B (auto-BOS GQA) & Qwen3.5-0.8B (GDN, nl_bos) & Nemotron-H-4B (Mamba-2)!
    llm_experiments: Dict[str, Any] = {}

    chain_specs = [
        # (donor A, bridge B, recipient C)
        ("Qwen3-0.6B", "Qwen3.5-0.8B", "Llama-3.2-1B"),
        ("Qwen3.5-0.8B", "Nemotron-H-4B", "Llama-3.2-1B"),
        ("Qwen3-0.6B", "Llama-3.2-1B", "Nemotron-H-4B"),
        ("Qwen3.5-0.8B", "Llama-3.2-1B", "Nemotron-H-4B"),
        ("Llama-3.2-1B", "Nemotron-H-4B", "Qwen3.5-0.8B"),
        ("Nemotron-H-4B", "Llama-3.2-1B", "Qwen3.5-0.8B"),
    ]

    by_recip: Dict[str, List[Tuple[str, str]]] = {}
    for a, b, c in chain_specs:
        by_recip.setdefault(c, []).append((a, b))

    for recip_name, ab_list in by_recip.items():
        rc = cache[recip_name]
        lm_c = LLMHelper(rc["mid"], recip_name, device, sink_mode="nl_bos")
        # Evaluate on all eval pairs where recipient C knows BOTH facts (fair denominator for recipient flips)
        valid_idx = [i for i, ok in enumerate(rc["ok_eval"]) if ok]
        ev_items = [
            (eval_rows[i]["recipient_prompt"], eval_rows[i]["recipient_subject"], rc["td_ids"][i], rc["tr_ids"][i])
            for i in valid_idx
        ]
        LC = rc["n_layers"]
        l_single_c = round(0.50 * (LC - 1))
        l_late_c = round(0.75 * (LC - 1))
        bp_self = band_pairs(LC, LC, 0.15, 0.80)

        # Self-swap ceilings on recipient C (single-layer vs multi-layer band masked)
        sb_s, st1_s = lm_c.eval_layer_band_swap(
            ev_items, {l_single_c: rc["H_evd_subj"][valid_idx, l_single_c]}, pos_kind="subj_last", prefix_mask=False
        )
        sb_b, st1_b = lm_c.eval_layer_band_swap(
            ev_items, {lc: rc["H_evd_subj"][valid_idx, lc] for _, lc in bp_self}, pos_kind="subj_last", prefix_mask=True
        )
        sb_last, st1_last = lm_c.eval_layer_band_swap(
            ev_items, {l_late_c: rc["H_evd_last"][valid_idx, l_late_c]}, pos_kind="prompt_last", prefix_mask=False
        )
        print(
            f"\n  === Recipient {recip_name} (N_eval={len(valid_idx)}) | "
            f"Self-Subj-Single: 2ch={100*np.mean(sb_s):.1f}% top1={100*np.mean(st1_s):.1f}% | "
            f"Self-Subj-BandMask: 2ch={100*np.mean(sb_b):.1f}% top1={100*np.mean(st1_b):.1f}% | "
            f"Self-LastTok: 2ch={100*np.mean(sb_last):.1f}% top1={100*np.mean(st1_last):.1f}% ===",
            flush=True,
        )

        rec_out = {
            "n_eval": len(valid_idx),
            "self_subj_single": {"bin_pct": round(100 * float(np.mean(sb_s)), 2), "top1_pct": round(100 * float(np.mean(st1_s)), 2)},
            "self_subj_band_masked": {"bin_pct": round(100 * float(np.mean(sb_b)), 2), "top1_pct": round(100 * float(np.mean(st1_b)), 2)},
            "self_lasttok_single": {"bin_pct": round(100 * float(np.mean(sb_last)), 2), "top1_pct": round(100 * float(np.mean(st1_last)), 2)},
            "chains": [],
        }

        for a_name, b_name in ab_list:
            ra, rb = cache[a_name], cache[b_name]
            LA, LB = ra["n_layers"], rb["n_layers"]
            bp_ac = band_pairs(LA, LC, 0.15, 0.80)

            # 1) Single-layer last-token (our original P1 protocol) vs Multi-layer Band Subject-Last Masked (Plato's Imprint Stage 1)
            la_late = round(0.75 * (LA - 1))
            lb_late = round(0.75 * (LB - 1))
            Xa_l, Xc_l = get_cal_pair(ra, rc, la_late, l_late_c, "last")
            Xa_lb, Xb_l = get_cal_pair(ra, rb, la_late, lb_late, "last")
            Xb_lc, Xc_lb = get_cal_pair(rb, rc, lb_late, l_late_c, "last")
            mp_last_dir = fit_whitened_procrustes(Xa_l, Xc_l, rank=None, alpha=0.0)
            mp_last_ab = fit_whitened_procrustes(Xa_lb, Xb_l, rank=None, alpha=0.0)
            mp_last_bc = fit_whitened_procrustes(Xb_lc, Xc_lb, rank=None, alpha=0.0)
            mp_last_chn = compose_linear_maps(mp_last_ab, mp_last_bc)

            b_ld, t_ld = lm_c.eval_layer_band_swap(ev_items, {l_late_c: apply_linear_map(mp_last_dir, ra["H_evd_last"][valid_idx, la_late])}, pos_kind="prompt_last")
            b_lc, t_lc = lm_c.eval_layer_band_swap(ev_items, {l_late_c: apply_linear_map(mp_last_chn, ra["H_evd_last"][valid_idx, la_late])}, pos_kind="prompt_last")

            # 2) Multi-layer Band Subject-Last Masked: Direct vs Chained (A->B->C) vs Shuffled Control vs Rank Sweep!
            #    Also single-layer Subject-Last (Plato's Key) for direct comparison!
            la_sng = round(0.50 * (LA - 1))
            Xa_s, Xc_s = get_cal_pair(ra, rc, la_sng, l_single_c, "subj")
            mp_sng = fit_whitened_procrustes(Xa_s, Xc_s, rank=None, alpha=0.5)
            b_ss, t_ss = lm_c.eval_layer_band_swap(ev_items, {l_single_c: apply_linear_map(mp_sng, ra["H_evd_subj"][valid_idx, la_sng])}, pos_kind="subj_last", prefix_mask=False)

            # Multi-layer direct (unwhitened alpha=0.0 & whitened alpha=0.5), chained (alpha=0.5), and shuffled control!
            ops_dir_unw, ops_dir_wh, ops_chn_wh, ops_shuf = {}, {}, {}, {}
            svd_cache_ac: Dict[int, Tuple[torch.Tensor, ...]] = {}
            for la, lc in bp_ac:
                lb = round(lc * (LB - 1) / max(LC - 1, 1))
                Xa_c, Xc_a = get_cal_pair(ra, rc, la, lc, "subj")
                sc_ac = precompute_svd_cache(Xa_c, Xc_a)
                svd_cache_ac[lc] = sc_ac
                Xa_b, Xb_a = get_cal_pair(ra, rb, la, lb, "subj")
                Xb_c, Xc_b = get_cal_pair(rb, rc, lb, lc, "subj")
                m_du = fit_whitened_procrustes(Xa_c, Xc_a, rank=None, alpha=0.0, svd_cache=sc_ac)
                m_dw = fit_whitened_procrustes(Xa_c, Xc_a, rank=None, alpha=0.5, svd_cache=sc_ac)
                m_ab = fit_whitened_procrustes(Xa_b, Xb_a, rank=None, alpha=0.5)
                m_bc = fit_whitened_procrustes(Xb_c, Xc_b, rank=None, alpha=0.5)
                m_ch = compose_linear_maps(m_ab, m_bc)
                m_sh = fit_whitened_procrustes(Xa_c, Xc_a, rank=None, alpha=0.5, shuffle=True, seed=100 + lc)
                ops_dir_unw[lc] = apply_linear_map(m_du, ra["H_evd_subj"][valid_idx, la])
                ops_dir_wh[lc] = apply_linear_map(m_dw, ra["H_evd_subj"][valid_idx, la])
                ops_chn_wh[lc] = apply_linear_map(m_ch, ra["H_evd_subj"][valid_idx, la])
                ops_shuf[lc] = apply_linear_map(m_sh, ra["H_evd_subj"][valid_idx, la])

            b_du, t_du = lm_c.eval_layer_band_swap(ev_items, ops_dir_unw, pos_kind="subj_last", prefix_mask=True)
            b_dw, t_dw = lm_c.eval_layer_band_swap(ev_items, ops_dir_wh, pos_kind="subj_last", prefix_mask=True)
            b_cw, t_cw = lm_c.eval_layer_band_swap(ev_items, ops_chn_wh, pos_kind="subj_last", prefix_mask=True)
            b_sh, t_sh = lm_c.eval_layer_band_swap(ev_items, ops_shuf, pos_kind="subj_last", prefix_mask=True)

            # Rank compression sweep (r in {32, 64, 128, 256, 512, full}) on the multi-layer band (Direct)
            rank_sweep = []
            for rk in (32, 64, 128, 256, 512):
                ops_rk = {}
                for la, lc in bp_ac:
                    sc_ac = svd_cache_ac[lc]
                    m_rk = fit_whitened_procrustes(sc_ac[2], sc_ac[3], rank=rk, alpha=0.5, svd_cache=sc_ac)
                    ops_rk[lc] = apply_linear_map(m_rk, ra["H_evd_subj"][valid_idx, la])
                br, tr_h = lm_c.eval_layer_band_swap(ev_items, ops_rk, pos_kind="subj_last", prefix_mask=True)
                rank_sweep.append({"rank": rk, "bin_pct": round(100 * float(np.mean(br)), 2), "top1_pct": round(100 * float(np.mean(tr_h)), 2)})
            rank_sweep.append({"rank": "full", "bin_pct": round(100 * float(np.mean(b_dw)), 2), "top1_pct": round(100 * float(np.mean(t_dw)), 2)})

            p_vs_shuf_top1 = round(mcnemar_from_hits(t_dw, t_sh), 6)
            p_vs_shuf_bin = round(mcnemar_from_hits(b_dw, b_sh), 6)
            ret_bin = round(100.0 * float(np.mean(b_cw)) / max(float(np.mean(b_dw)), 1e-6), 1)
            ret_t1 = round(100.0 * float(np.mean(t_cw)) / max(float(np.mean(t_dw)), 1e-6), 1)

            c_row = {
                "chain": f"{a_name} -> {b_name} -> {recip_name}",
                "single_lasttok_direct": {"bin_pct": round(100 * float(np.mean(b_ld)), 2), "top1_pct": round(100 * float(np.mean(t_ld)), 2)},
                "single_lasttok_chain": {"bin_pct": round(100 * float(np.mean(b_lc)), 2), "top1_pct": round(100 * float(np.mean(t_lc)), 2)},
                "single_subj_direct": {"bin_pct": round(100 * float(np.mean(b_ss)), 2), "top1_pct": round(100 * float(np.mean(t_ss)), 2)},
                "band_masked_direct_unw": {"bin_pct": round(100 * float(np.mean(b_du)), 2), "top1_pct": round(100 * float(np.mean(t_du)), 2)},
                "band_masked_direct_wh": {"bin_pct": round(100 * float(np.mean(b_dw)), 2), "top1_pct": round(100 * float(np.mean(t_dw)), 2)},
                "band_masked_chain_wh": {"bin_pct": round(100 * float(np.mean(b_cw)), 2), "top1_pct": round(100 * float(np.mean(t_cw)), 2)},
                "band_masked_shuffled": {"bin_pct": round(100 * float(np.mean(b_sh)), 2), "top1_pct": round(100 * float(np.mean(t_sh)), 2)},
                "chain_retention_bin_pct": ret_bin,
                "chain_retention_top1_pct": ret_t1,
                "mcnemar_p_dir_vs_shuf_top1": p_vs_shuf_top1,
                "mcnemar_p_dir_vs_shuf_bin": p_vs_shuf_bin,
                "rank_sweep": rank_sweep,
            }
            rec_out["chains"].append(c_row)
            print(
                f"    [{c_row['chain']}]\n"
                f"      LastTok-1L: dir={c_row['single_lasttok_direct']['bin_pct']:4.1f}%/{c_row['single_lasttok_direct']['top1_pct']:4.1f}% "
                f"| chn={c_row['single_lasttok_chain']['bin_pct']:4.1f}%/{c_row['single_lasttok_chain']['top1_pct']:4.1f}%\n"
                f"      Subj-1L   : dir={c_row['single_subj_direct']['bin_pct']:4.1f}%/{c_row['single_subj_direct']['top1_pct']:4.1f}%\n"
                f"      Subj-Band : dir_wh={c_row['band_masked_direct_wh']['bin_pct']:4.1f}%/{c_row['band_masked_direct_wh']['top1_pct']:4.1f}% "
                f"| chn_wh={c_row['band_masked_chain_wh']['bin_pct']:4.1f}%/{c_row['band_masked_chain_wh']['top1_pct']:4.1f}% (ret={ret_bin:.1f}%/{ret_t1:.1f}%) "
                f"| shuf={c_row['band_masked_shuffled']['bin_pct']:4.1f}%/{c_row['band_masked_shuffled']['top1_pct']:4.1f}% (p_t1={p_vs_shuf_top1})\n"
                f"      Ranks(top1): {[(x['rank'], x['top1_pct']) for x in rank_sweep]}",
                flush=True,
            )

        llm_experiments[recip_name] = rec_out
        del lm_c; gc.collect()
        if device.type == "mps": torch.mps.empty_cache()

    return {"pos0_sink_audit": sink_audit, "chains_and_band_transfer": llm_experiments}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="proofs/external_methods_shootout_receipt.json")
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running External Methods Shootout on device={device}", flush=True)

    p1a = run_part1a_text_embedders()
    p1b = run_part1b_vision(device)
    p2 = run_part2_llms(device)

    receipt = {
        "schema": "onn.external_methods_shootout.v1",
        "device": str(device),
        "part1a_text_embedders": p1a,
        "part1b_vision_dinov3_atlas_and_chains": p1b,
        "part2_llm_chains_compression_and_imprint_audit": p2,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = hashlib.sha256(json.dumps(receipt, indent=2).encode()).hexdigest()
    receipt["receipt_sha256"] = sha
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2))
    print(f"\nDONE in {receipt['elapsed_sec']}s | saved {out_p} | sha256={sha[:16]}", flush=True)


if __name__ == "__main__":
    main()
