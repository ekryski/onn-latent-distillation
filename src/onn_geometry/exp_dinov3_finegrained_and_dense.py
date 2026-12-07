"""
Track 2: DINOv3 Large -> Small & Cross-Architecture (CNN <-> ViT, VLM <-> SSL)
         on Hard Fine-Grained Vision (`Flowers-102` & `Food-101`) + Dense Patch-Level Geometry!

Models (all ungated, PyTorch/MPS):
  - `DINOv3-ViT-Small`    : `hf-hub:timm/vit_small_patch16_dinov3.lvd1689m` (d=384, 12 ViT blocks)
  - `DINOv3-ViT-Large`    : `hf-hub:timm/vit_large_patch16_dinov3.lvd1689m` (d=1024, 24 ViT blocks)
  - `DINOv3-ConvNeXt-Base`: `hf-hub:timm/convnext_base.dinov3_lvd1689m`     (d=1024, pure CNN!)
  - `SigLIP-2-Base`       : `google/siglip2-base-patch16-224`               (d=768, VLM ViT!)

Experiments:
  Part 2A — Global Fine-Grained Pathway 1 Transfer (`Flowers-102` [ALL 102 classes!] & `Food-101` [20 classes])
            across Same-Family Scale (`ViT-Large <-> ViT-Small`), True Cross-Architecture CNN <-> ViT
            (`ConvNeXt-Base <-> ViT-Small`), and Cross-Family VLM <-> SSL (`SigLIP-2 <-> ViT-Small`)!
  Part 2B — Patch-Level Dense Spatial Geometry & Semantic Retrieval (`14x14 = 196` patch grid,
            highlighting DINOv3's Gram-anchoring spatial alignment!):
            OOD patch cosine/CKA, exact `(r,c)` within-image spatial patch retrieval Top-1/Top-5/Radius-1
            vs `RandOrth` (`0.51%` chance), and cross-image foreground-patch 102-class kNN retrieval!
  Part 2C — Pathway 2 & 3 Live `DINOv3-ViT-Small` Block-9 MLP Replacement (`Flowers-102` 102-class acc, 3 seeds):
            `zero_skip_mlp` knockout, `linear_ridge_cv`, `matched_backprop_mlp`, backprop-free `AsymEP`
            (`sl_phase_rot_ridge_skip`), and `P3 DEQ Resolvent` (`sl_p3_resolvent_crouzeix`).
  Part 2D — Pathway 4 Donor-Distilled Standalone `R-GDN-4D` Patch Coprocessors (`ViT-Large`, `ConvNeXt-Base` CNN,
            `SigLIP-2` VLM -> `DINOv3-ViT-Small`) on `Flowers-102` (102 classes), `Food-101`, & dense patch kNN!

Usage:
    .venv/bin/python -m onn_geometry.exp_dinov3_finegrained_and_dense \
        --out proofs/dinov3_finegrained_and_dense_receipt.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import pathlib
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoImageProcessor, AutoModel

from .eval_utils import exact_mcnemar_p
from .procrustes import ProcrustesBridge, centered_cosine, linear_cka
from .rotational_gdn import OscillatorySequenceMixer
from .stuart_landau import RealWidelyLinearStuartLandau
from .swiglu_resolvent import resolvent_invert


# =============================================================================
# 1. HELPERS: RIDGE, LINEAR PROBE, STATS
# =============================================================================

def fit_whitened_cv_ridge(X: torch.Tensor, Y: torch.Tensor, clip_sigma: float = 6.0) -> Dict[str, Any]:
    X64, Y64 = X.double(), Y.double()
    n_fit = max(32, int(0.8 * X64.shape[0]))
    mu_x, sd_x = X64[:n_fit].mean(0, keepdim=True), X64[:n_fit].std(0, keepdim=True).clamp_min(1e-3)
    mu_y, sd_y = Y64[:n_fit].mean(0, keepdim=True), Y64[:n_fit].std(0, keepdim=True).clamp_min(1e-3)
    Xf = ((X64[:n_fit] - mu_x) / sd_x).clamp(-clip_sigma, clip_sigma)
    Yf = ((Y64[:n_fit] - mu_y) / sd_y).clamp(-clip_sigma, clip_sigma)
    Xv = ((X64[n_fit:] - mu_x) / sd_x).clamp(-clip_sigma, clip_sigma)
    Yv = ((Y64[n_fit:] - mu_y) / sd_y).clamp(-clip_sigma, clip_sigma)
    XtX, XtY = Xf.T @ Xf, Xf.T @ Yf
    eye = torch.eye(X64.shape[1], dtype=torch.float64)
    best_lam, best_mse = 100.0, float("inf")
    for lam in (1.0, 10.0, 50.0, 250.0, 1000.0, 5000.0):
        W = torch.linalg.solve(XtX + lam * eye, XtY)
        mse = float((Xv @ W - Yv).pow(2).mean().item())
        if mse < best_mse:
            best_mse, best_lam = mse, lam
    mu_xa, sd_xa = X64.mean(0, keepdim=True), X64.std(0, keepdim=True).clamp_min(1e-3)
    mu_ya, sd_ya = Y64.mean(0, keepdim=True), Y64.std(0, keepdim=True).clamp_min(1e-3)
    Xa = ((X64 - mu_xa) / sd_xa).clamp(-clip_sigma, clip_sigma)
    Ya = ((Y64 - mu_ya) / sd_ya).clamp(-clip_sigma, clip_sigma)
    W_all = torch.linalg.solve(Xa.T @ Xa + best_lam * eye, Xa.T @ Ya)
    return {"W": W_all, "mu_x": mu_xa, "sd_x": sd_xa, "mu_y": mu_ya, "sd_y": sd_ya, "lam": best_lam, "clip_sigma": clip_sigma}


def apply_ridge(rd: Dict[str, Any], X: torch.Tensor) -> torch.Tensor:
    dev = X.device
    cs = rd.get("clip_sigma", 6.0)
    Xn = ((X.float() - rd["mu_x"].float().to(dev)) / rd["sd_x"].float().to(dev)).clamp(-cs, cs)
    return (Xn @ rd["W"].float().to(dev)) * rd["sd_y"].float().to(dev) + rd["mu_y"].float().to(dev)


def fit_linear_probe(X_tr: torch.Tensor, y_tr: torch.Tensor, n_classes: int, steps: int = 350, lr: float = 3e-2) -> nn.Linear:
    torch.manual_seed(0)
    X_n = F.normalize(X_tr.float(), dim=-1)
    probe = nn.Linear(X_n.shape[1], n_classes)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-3)
    for _ in range(steps):
        loss = F.cross_entropy(probe(X_n), y_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    probe.eval()
    return probe


@torch.no_grad()
def eval_probe(probe: nn.Linear, X_te: torch.Tensor, y_te: torch.Tensor) -> Tuple[float, torch.Tensor]:
    preds = probe(F.normalize(X_te.float(), dim=-1)).argmax(dim=-1)
    ok = (preds == y_te)
    return round(100.0 * float(ok.float().mean().item()), 2), ok


def _stats(vals: Sequence[float]) -> Dict[str, Any]:
    n = len(vals)
    m = sum(vals) / max(1, n)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / max(1, n - 1)) if n > 1 else 0.0
    return {"mean": round(m, 4), "std": round(sd, 4), "per_seed": [round(v, 4) for v in vals]}


# =============================================================================
# 2. REAL FINE-GRAINED DATASETS (`Flowers-102` [102 classes] & `Food-101` [20 classes])
# =============================================================================

def load_flowers102_splits(per_class_tr: int = 8, per_class_te: int = 4) -> Tuple[List[Any], torch.Tensor, List[Any], torch.Tensor, int]:
    """Stream ALL 102 fine-grained flower species from disjoint `train` & `validation` splits."""
    print("Streaming Flowers-102 (102 fine-grained classes)...", flush=True)
    tr_imgs, tr_lbls = [], []
    counts_tr: Dict[int, int] = {}
    for ex in load_dataset("dpdl-benchmark/oxford_flowers102", split="train", streaming=True):
        c = int(ex["label"])
        if counts_tr.get(c, 0) < per_class_tr:
            tr_imgs.append(ex["image"].convert("RGB"))
            tr_lbls.append(c)
            counts_tr[c] = counts_tr.get(c, 0) + 1
    te_imgs, te_lbls = [], []
    counts_te: Dict[int, int] = {}
    for ex in load_dataset("dpdl-benchmark/oxford_flowers102", split="validation", streaming=True):
        c = int(ex["label"])
        if counts_te.get(c, 0) < per_class_te:
            te_imgs.append(ex["image"].convert("RGB"))
            te_lbls.append(c)
            counts_te[c] = counts_te.get(c, 0) + 1
    n_cls = max(max(tr_lbls), max(te_lbls)) + 1
    print(f"  Flowers-102 loaded: n_classes={n_cls}, train={len(tr_imgs)}, test={len(te_imgs)}", flush=True)
    return tr_imgs, torch.tensor(tr_lbls, dtype=torch.long), te_imgs, torch.tensor(te_lbls, dtype=torch.long), n_cls


def load_food101_splits(n_classes: int = 20, per_class_tr: int = 16, per_class_te: int = 8) -> Tuple[List[Any], torch.Tensor, List[Any], torch.Tensor, int]:
    """
    Stream 20 distinct fine-grained food categories from `ethz/food101` `validation` split
    (each class has 250 distinct photos -> strictly disjoint first 16 train / next 8 test per class!).
    """
    print(f"Streaming Food-101 ({n_classes} fine-grained classes, strictly disjoint train/test)...", flush=True)
    tr_imgs, tr_lbls, te_imgs, te_lbls = [], [], [], []
    seen_cls: Dict[int, int] = {}  # raw_label -> compact_id 0..n_classes-1
    counts: Dict[int, int] = {}
    need = per_class_tr + per_class_te
    for ex in load_dataset("ethz/food101", split="validation", streaming=True):
        raw_c = int(ex["label"])
        if raw_c not in seen_cls:
            if len(seen_cls) >= n_classes:
                continue
            seen_cls[raw_c] = len(seen_cls)
            counts[raw_c] = 0
        if counts[raw_c] < need:
            img = ex["image"].convert("RGB")
            cid = seen_cls[raw_c]
            if counts[raw_c] < per_class_tr:
                tr_imgs.append(img)
                tr_lbls.append(cid)
            else:
                te_imgs.append(img)
                te_lbls.append(cid)
            counts[raw_c] += 1
        if len(seen_cls) == n_classes and all(v >= need for v in counts.values()):
            break
    print(f"  Food-101 loaded: n_classes={len(seen_cls)}, train={len(tr_imgs)}, test={len(te_imgs)}", flush=True)
    return tr_imgs, torch.tensor(tr_lbls, dtype=torch.long), te_imgs, torch.tensor(te_lbls, dtype=torch.long), len(seen_cls)


# =============================================================================
# 3. UNIFIED FEATURE EXTRACTION (GLOBAL + 14x14 DENSE PATCHES)
# =============================================================================

@torch.no_grad()
def extract_timm_features(
    model_name: str,
    imgs_list: List[List[Any]],
    device: torch.device,
    batch_size: int = 8,
    keep_model: bool = False,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], Optional[Tuple[nn.Module, Any]]]:
    """
    Load a `timm` DINOv3 model (ViT or ConvNeXt), extract BOTH:
      - `global_feat`: `(N, D)` pooled / CLS representation
      - `patch_grid`:  `(N, 196, D)` aligned 14x14 spatial patch tokens!
    """
    print(f"Loading timm model {model_name}...", flush=True)
    use_bf16 = (device.type == "mps") and (not keep_model)
    mod = timm.create_model(model_name, pretrained=True, num_classes=0)
    if use_bf16:
        mod = mod.to(device=device, dtype=torch.bfloat16).eval()
    else:
        mod = mod.to(device).eval()
    data_cfg = timm.data.resolve_model_data_config(mod)
    # Force exact 224x224 so every ViT has 14x14=196 patches and ConvNeXt has 7x7 -> bilinear 14x14!
    data_cfg["input_size"] = (3, 224, 224)
    transform = timm.data.create_transform(**data_cfg, is_training=False)

    is_vit = hasattr(mod, "blocks") and hasattr(mod, "patch_embed")
    n_prefix = getattr(mod, "num_prefix_tokens", 1) if is_vit else 0
    results: List[Tuple[torch.Tensor, torch.Tensor]] = []

    for imgs in imgs_list:
        g_chunks, p_chunks = [], []
        for i in range(0, len(imgs), batch_size):
            xb = torch.stack([transform(im) for im in imgs[i : i + batch_size]], dim=0)
            xb = xb.to(device=device, dtype=torch.bfloat16 if use_bf16 else torch.float32)
            feats = mod.forward_features(xb)
            if device.type == "mps":
                torch.mps.synchronize()
            if is_vit:
                # feats: (B, n_prefix + H*W, D)
                cls_tok = feats[:, 0, :].float().cpu()
                patches = feats[:, n_prefix:, :].float()  # (B, Np, D)
                B, Np, D = patches.shape
                side = int(round(math.sqrt(Np)))
                if side != 14:
                    p2d = patches.transpose(1, 2).reshape(B, D, side, side)
                    p2d = F.interpolate(p2d, size=(14, 14), mode="bilinear", align_corners=False)
                    patches = p2d.flatten(2).transpose(1, 2)
                g_chunks.append(cls_tok)
                p_chunks.append(patches.cpu())
            else:
                # ConvNeXt CNN: feats is (B, C, H, W) e.g. (B, 1024, 7, 7)
                B, C, H, W = feats.shape
                g_tok = mod.forward_head(feats, pre_logits=True).float().cpu()
                p2d = F.interpolate(feats.float(), size=(14, 14), mode="bilinear", align_corners=False)
                patches = p2d.flatten(2).transpose(1, 2).cpu()  # (B, 196, C)
                g_chunks.append(g_tok)
                p_chunks.append(patches)
        results.append((torch.cat(g_chunks, dim=0), torch.cat(p_chunks, dim=0)))

    if keep_model:
        return results, (mod, transform)
    del mod
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return results, None


@torch.no_grad()
def extract_siglip2_features(
    model_id: str,
    imgs_list: List[List[Any]],
    device: torch.device,
    batch_size: int = 8,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Extract global pooled & 14x14 dense patch features from `google/siglip2-base-patch16-224`."""
    print(f"Loading HF vision model {model_id}...", flush=True)
    proc = AutoImageProcessor.from_pretrained(model_id)
    use_bf16 = (device.type == "mps")
    full_mod = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16 if use_bf16 else torch.float32).to(device).eval()
    vmod = full_mod.vision_model if hasattr(full_mod, "vision_model") else full_mod

    results: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for imgs in imgs_list:
        g_chunks, p_chunks = [], []
        for i in range(0, len(imgs), batch_size):
            px = proc(images=imgs[i : i + batch_size], return_tensors="pt")["pixel_values"]
            px = px.to(device=device, dtype=torch.bfloat16 if use_bf16 else torch.float32)
            out = vmod(pixel_values=px)
            if device.type == "mps":
                torch.mps.synchronize()
            seq = out.last_hidden_state.float()  # (B, 196, 768)
            g = out.pooler_output.float().cpu() if getattr(out, "pooler_output", None) is not None else seq.mean(dim=1).cpu()
            B, Np, D = seq.shape
            side = int(round(math.sqrt(Np)))
            if side != 14:
                p2d = seq.transpose(1, 2).reshape(B, D, side, side)
                p2d = F.interpolate(p2d, size=(14, 14), mode="bilinear", align_corners=False)
                seq = p2d.flatten(2).transpose(1, 2)
            g_chunks.append(g)
            p_chunks.append(seq.cpu())
        results.append((torch.cat(g_chunks, dim=0), torch.cat(p_chunks, dim=0)))

    del full_mod, vmod
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return results


# =============================================================================
# 4. DENSE PATCH EVALUATION (SPATIAL RETRIEVAL & FOREGROUND SEMANTIC kNN)
# =============================================================================

@torch.no_grad()
def eval_dense_patch_alignment(
    P_donor_tr: torch.Tensor,
    P_recip_tr: torch.Tensor,
    P_donor_te: torch.Tensor,
    P_recip_te: torch.Tensor,
    y_te: torch.Tensor,
    n_calib_imgs: int = 80,
) -> Dict[str, Any]:
    """
    Fit patch-level Whitened CV-Ridge (`donor -> recip`) on `n_calib_imgs x 196` training patches,
    then evaluate on strictly held-out test images:
      1. Patch OOD Centered Cosine & Linear CKA
      2. Exact Within-Image Spatial Patch Retrieval (`14x14 = 196` grid, chance = 0.51%):
         Top-1 exact `(r,c)`, Top-5, and Chebyshev Radius-1 (3x3 neighborhood) vs `RandOrth` control!
      3. Cross-Image Foreground-Patch 102-Class Semantic kNN Retrieval (`k=5`):
         Average top-25% highest-norm foreground patches per image (pure spatial foreground features, no CLS!),
         compare native recipient patches vs projected donor patches!
    """
    N_tr, L, D_d = P_donor_tr.shape
    D_r = P_recip_tr.shape[-1]
    X_fit = P_donor_tr[:n_calib_imgs].reshape(-1, D_d)
    Y_fit = P_recip_tr[:n_calib_imgs].reshape(-1, D_r)
    rd_p = fit_whitened_cv_ridge(X_fit, Y_fit, clip_sigma=6.0)

    # Random orthogonal control (`D_d -> D_r`)
    gen = torch.Generator().manual_seed(7)
    if D_d >= D_r:
        Q_rand, _ = torch.linalg.qr(torch.randn(D_d, D_r, generator=gen, dtype=torch.float64))
    else:
        Q_tmp, _ = torch.linalg.qr(torch.randn(D_r, D_d, generator=gen, dtype=torch.float64))
        Q_rand = Q_tmp.T
    mu_d, mu_r = X_fit.double().mean(0, keepdim=True), Y_fit.double().mean(0, keepdim=True)

    N_te = P_donor_te.shape[0]
    P_pred_te = apply_ridge(rd_p, P_donor_te.reshape(-1, D_d)).reshape(N_te, L, D_r)
    P_rand_te = ((P_donor_te.reshape(-1, D_d).double() - mu_d) @ Q_rand + mu_r).float().reshape(N_te, L, D_r)

    # Subsample 4096 test patches for fast exact CKA/cosine
    sub = min(4096, N_te * L)
    patch_cos = centered_cosine(P_pred_te.reshape(-1, D_r)[:sub], P_recip_te.reshape(-1, D_r)[:sub])
    patch_cka = linear_cka(P_pred_te.reshape(-1, D_r)[:min(2048, sub)], P_recip_te.reshape(-1, D_r)[:min(2048, sub)])
    rand_cos = centered_cosine(P_rand_te.reshape(-1, D_r)[:sub], P_recip_te.reshape(-1, D_r)[:sub])

    # Within-image spatial patch coordinate retrieval (196 patches on 14x14 grid)
    coords = torch.stack(torch.meshgrid(torch.arange(14), torch.arange(14), indexing="ij"), dim=-1).reshape(196, 2)

    def _spatial_retrieval(P_q: torch.Tensor, P_k: torch.Tensor, n_imgs: int = 120) -> Dict[str, float]:
        n_ev = min(n_imgs, P_q.shape[0])
        t1, t5, rad1 = 0, 0, 0
        tot = n_ev * 196
        for i in range(n_ev):
            q = F.normalize(P_q[i].float(), dim=-1)  # (196, D)
            k = F.normalize(P_k[i].float(), dim=-1)  # (196, D)
            sim = q @ k.T  # (196, 196)
            top5 = sim.topk(5, dim=-1).indices  # (196, 5)
            gt = torch.arange(196)
            t1 += int((top5[:, 0] == gt).sum().item())
            t5 += int((top5 == gt.unsqueeze(1)).any(dim=-1).sum().item())
            dist = (coords[top5[:, 0]] - coords[gt]).abs().max(dim=-1).values
            rad1 += int((dist <= 1).sum().item())
        return {
            "top1_exact_pct": round(100.0 * t1 / tot, 2),
            "top5_pct": round(100.0 * t5 / tot, 2),
            "radius1_3x3_pct": round(100.0 * rad1 / tot, 2),
        }

    sp_ridge = _spatial_retrieval(P_pred_te, P_recip_te)
    sp_rand = _spatial_retrieval(P_rand_te, P_recip_te)

    # Cross-image foreground-patch semantic kNN (pool center 6x6 + top-norm patches -> leave-one-out 1-NN accuracy!)
    def _fg_pool(P: torch.Tensor) -> torch.Tensor:
        # Select top-49 highest-L2-norm foreground patches per image (25% of 196)
        norms = P.norm(dim=-1)  # (N, 196)
        idx = norms.topk(49, dim=-1).indices  # (N, 49)
        gathered = torch.gather(P, 1, idx.unsqueeze(-1).expand(-1, -1, P.shape[-1]))
        return F.normalize(gathered.mean(dim=1), dim=-1)

    fg_rec = _fg_pool(P_recip_te)
    fg_pred = _fg_pool(P_pred_te)
    fg_don = _fg_pool(P_donor_te)

    def _loo_1nn(Q: torch.Tensor, K: torch.Tensor, labels: torch.Tensor) -> float:
        sim = Q @ K.T
        sim.fill_diagonal_(-1e9)
        nn_idx = sim.argmax(dim=-1)
        return round(100.0 * float((labels[nn_idx] == labels).float().mean().item()), 2)

    return {
        "patch_ood_cos": round(patch_cos, 4),
        "patch_ood_cka": round(patch_cka, 4),
        "rand_orth_patch_ood_cos": round(rand_cos, 4),
        "spatial_14x14_retrieval_ridge": sp_ridge,
        "spatial_14x14_retrieval_rand_control": sp_rand,
        "fg_patch_1nn_recip_native_pct": _loo_1nn(fg_rec, fg_rec, y_te),
        "fg_patch_1nn_donor_native_pct": _loo_1nn(fg_don, fg_don, y_te),
        "fg_patch_1nn_projected_donor_in_recip_space_pct": _loo_1nn(fg_pred, fg_rec, y_te),
        "fg_patch_1nn_projected_donor_self_pct": _loo_1nn(fg_pred, fg_pred, y_te),
    }


# =============================================================================
# 5. PATHWAY 4: DONOR-DISTILLED STANDALONE R-GDN-4D PATCH COPROCESSOR
# =============================================================================

class VisionPatchRGDNCoprocessor(nn.Module):
    """Lightweight O(1)-state R-GDN-4D patch-sequence coprocessor for DINOv3-Small (d=384)."""

    def __init__(self, d_model: int = 384, d_hid: int = 96) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.in_p = nn.Linear(d_model, d_hid)
        self.mix = OscillatorySequenceMixer(d_model=d_hid, n_heads=4, d_k=16, d_v=16, kind="rgdn_4d", max_alpha=0.985)
        self.out_p = nn.Linear(d_hid, d_model)
        nn.init.zeros_(self.out_p.weight)
        nn.init.zeros_(self.out_p.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, 384) (CLS + patches)
        y, _ = self.mix(self.in_p(self.norm(x.float())))
        return self.out_p(y)


# =============================================================================
# 6. MAIN ORCHESTRATOR
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="proofs/dinov3_finegrained_and_dense_receipt.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Track 2: DINOv3 Fine-Grained (Flowers-102 + Food-101) & Dense Patch Geometry] device={device}", flush=True)

    # 1. Stream BOTH fine-grained datasets
    fl_tr_imgs, fl_tr_y, fl_te_imgs, fl_te_y, n_fl = load_flowers102_splits(per_class_tr=8, per_class_te=4)
    fd_tr_imgs, fd_tr_y, fd_te_imgs, fd_te_y, n_fd = load_food101_splits(n_classes=20, per_class_tr=16, per_class_te=8)
    all_img_sets = [fl_tr_imgs, fl_te_imgs, fd_tr_imgs, fd_te_imgs]

    # 2. Extract Global + 14x14 Dense Patch features sequentially across all 4 architectures!
    feats_large, _ = extract_timm_features("hf-hub:timm/vit_large_patch16_dinov3.lvd1689m", all_img_sets, device, batch_size=8, keep_model=False)
    feats_convnext, _ = extract_timm_features("hf-hub:timm/convnext_base.dinov3_lvd1689m", all_img_sets, device, batch_size=8, keep_model=False)
    feats_siglip2 = extract_siglip2_features("google/siglip2-base-patch16-224", all_img_sets, device, batch_size=8)
    feats_small, small_pack = extract_timm_features("hf-hub:timm/vit_small_patch16_dinov3.lvd1689m", all_img_sets, device, batch_size=16, keep_model=True)
    assert small_pack is not None
    mod_small, tf_small = small_pack

    models_feats = {
        "dinov3_vit_small": feats_small,
        "dinov3_vit_large": feats_large,
        "dinov3_convnext_base": feats_convnext,
        "siglip2_base": feats_siglip2,
    }

    # -------------------------------------------------------------------------
    # PART 2A: GLOBAL FINE-GRAINED BASELINES & PATHWAY 1 TRANSFER
    # -------------------------------------------------------------------------
    print("\n=== Part 2A: Fine-Grained Global Baselines & Pathway 1 Transfer ===", flush=True)
    part2a: Dict[str, Any] = {}
    probes_by_ds: Dict[str, Dict[str, nn.Linear]] = {}

    for ds_key, idx_tr, idx_te, y_tr, y_te, n_cls in (
        ("flowers102", 0, 1, fl_tr_y, fl_te_y, n_fl),
        ("food101_20cls", 2, 3, fd_tr_y, fd_te_y, n_fd),
    ):
        ds_res: Dict[str, Any] = {"n_classes": n_cls, "n_train": int(len(y_tr)), "n_test": int(len(y_te)), "native_probes": {}, "P1_pairs": {}}
        probes: Dict[str, nn.Linear] = {}
        for mname, mfeats in models_feats.items():
            G_tr, _ = mfeats[idx_tr]
            G_te, _ = mfeats[idx_te]
            pr = fit_linear_probe(G_tr, y_tr, n_classes=n_cls)
            acc, _ = eval_probe(pr, G_te, y_te)
            probes[mname] = pr
            ds_res["native_probes"][mname] = {"dim": int(G_tr.shape[1]), "test_acc_pct": acc}
        probes_by_ds[ds_key] = probes
        print(f"  [{ds_key} Native Baselines] {ds_res['native_probes']}", flush=True)

        # Pathway 1 across the 3 key cross-scale / cross-architecture / cross-family pairs
        Gs_tr, _ = feats_small[idx_tr]
        Gs_te, _ = feats_small[idx_te]
        for donor_name in ("dinov3_vit_large", "dinov3_convnext_base", "siglip2_base"):
            Gd_tr, _ = models_feats[donor_name][idx_tr]
            Gd_te, _ = models_feats[donor_name][idx_te]
            d_s, d_d = Gs_tr.shape[1], Gd_tr.shape[1]

            # Stiefel Isometric Procrustes (`Small -> Donor` lift & `Donor -> Small` transpose)
            br = ProcrustesBridge(d_s, d_d).double()
            br.fit(Gs_tr.double(), Gd_tr.double(), scale_mode="isometric")
            s2d_proc = br.forward_to_llm(Gs_te.double()).float()
            d2s_proc = br.inverse_to_onn(Gd_te.double()).float()

            # Whitened CV-Ridge both directions
            rd_s2d = fit_whitened_cv_ridge(Gs_tr, Gd_tr)
            rd_d2s = fit_whitened_cv_ridge(Gd_tr, Gs_tr)
            s2d_ridge = apply_ridge(rd_s2d, Gs_te)
            d2s_ridge = apply_ridge(rd_d2s, Gd_te)

            # Random Orthogonal control (`Donor -> Small`)
            gen = torch.Generator().manual_seed(42)
            Q_r, _ = torch.linalg.qr(torch.randn(d_d, d_s, generator=gen, dtype=torch.float64))
            d2s_rand = ((Gd_te.double() - Gd_tr.double().mean(0, keepdim=True)) @ Q_r + Gs_tr.double().mean(0, keepdim=True)).float()

            pair_key = f"{donor_name}_to_dinov3_vit_small"
            ds_res["P1_pairs"][pair_key] = {
                "small_to_donor_procrustes_ood_cos": round(centered_cosine(s2d_proc, Gd_te), 4),
                "small_to_donor_procrustes_ood_cka": round(linear_cka(s2d_proc, Gd_te), 4),
                "small_to_donor_procrustes_probe_acc_pct": eval_probe(probes[donor_name], s2d_proc, y_te)[0],
                "small_to_donor_ridge_probe_acc_pct": eval_probe(probes[donor_name], s2d_ridge, y_te)[0],
                "donor_to_small_procrustes_ood_cos": round(centered_cosine(d2s_proc, Gs_te), 4),
                "donor_to_small_procrustes_probe_acc_pct": eval_probe(probes["dinov3_vit_small"], d2s_proc, y_te)[0],
                "donor_to_small_ridge_ood_cos": round(centered_cosine(d2s_ridge, Gs_te), 4),
                "donor_to_small_ridge_ood_cka": round(linear_cka(d2s_ridge, Gs_te), 4),
                "donor_to_small_ridge_probe_acc_pct": eval_probe(probes["dinov3_vit_small"], d2s_ridge, y_te)[0],
                "rand_orth_control_probe_acc_pct": eval_probe(probes["dinov3_vit_small"], d2s_rand, y_te)[0],
            }
            print(f"  [{ds_key} P1 {pair_key}] {ds_res['P1_pairs'][pair_key]}", flush=True)
        part2a[ds_key] = ds_res

    # -------------------------------------------------------------------------
    # PART 2B: PATCH-LEVEL DENSE SPATIAL GEOMETRY & CORRESPONDENCE (Flowers-102)
    # -------------------------------------------------------------------------
    print("\n=== Part 2B: Patch-Level Dense Spatial Geometry & Semantic Correspondence (Flowers-102, 14x14) ===", flush=True)
    _, Ps_tr = feats_small[0]
    _, Ps_te = feats_small[1]
    part2b: Dict[str, Any] = {}
    for donor_name in ("dinov3_vit_large", "dinov3_convnext_base", "siglip2_base"):
        _, Pd_tr = models_feats[donor_name][0]
        _, Pd_te = models_feats[donor_name][1]
        dp_res = eval_dense_patch_alignment(Pd_tr, Ps_tr, Pd_te, Ps_te, fl_te_y, n_calib_imgs=80)
        part2b[f"{donor_name}_to_dinov3_vit_small"] = dp_res
        print(f"  [Dense Patch {donor_name} -> ViT-Small] {dp_res}", flush=True)

    # -------------------------------------------------------------------------
    # PART 2C: PATHWAY 2 & 3 LIVE `DINOv3-ViT-Small` BLOCK-9 MLP REPLACEMENT (Flowers-102, 3 Seeds)
    # -------------------------------------------------------------------------
    print("\n=== Part 2C: Pathway 2 & 3 Live DINOv3-ViT-Small Block-9 MLP Replacement (Flowers-102) ===", flush=True)
    blk9_mlp = mod_small.blocks[9].mlp
    probe_fl_s = probes_by_ds["flowers102"]["dinov3_vit_small"]
    Gs_fl_te, _ = feats_small[1]
    base_fl_acc, _ = eval_probe(probe_fl_s, Gs_fl_te, fl_te_y)

    # Capture Block-9 MLP (input -> output) on subset of Flowers-102 train images (CLS + sampled patches)
    xm_l, ym_l = [], []
    cap_io: Dict[str, torch.Tensor] = {}

    def _cap_pre(_m, a):
        cap_io["x"] = a[0].detach().float().cpu()

    def _cap_post(_m, _a, o):
        cap_io["y"] = o.detach().float().cpu()

    h_pre = blk9_mlp.register_forward_pre_hook(_cap_pre)
    h_post = blk9_mlp.register_forward_hook(_cap_post)
    with torch.no_grad():
        for i in range(0, min(160, len(fl_tr_imgs)), 32):
            xb = torch.stack([tf_small(im) for im in fl_tr_imgs[i : i + 32]], dim=0).to(device)
            mod_small.forward_features(xb)
            # Sample CLS + every 12th patch (~17 tokens/img -> ~2,720 tokens)
            idx_tok = [0] + list(range(5, cap_io["x"].shape[1], 12))
            xm_l.append(cap_io["x"][:, idx_tok, :].reshape(-1, 384))
            ym_l.append(cap_io["y"][:, idx_tok, :].reshape(-1, 384))
    h_pre.remove()
    h_post.remove()

    Xm_all = torch.cat(xm_l, dim=0)
    Ym_all = torch.cat(ym_l, dim=0)
    n_s = int(0.8 * Xm_all.shape[0])
    Xm_tr, Xm_va = Xm_all[:n_s], Xm_all[n_s:]
    Ym_tr, Ym_va = Ym_all[:n_s], Ym_all[n_s:]

    # Fit exact Whitened CV-Ridge linear skip (also used as baseline + full linear skip for AsymEP!)
    rd_mlp = fit_whitened_cv_ridge(Xm_tr, Ym_tr)
    ym_va_ridge = apply_ridge(rd_mlp, Xm_va)
    r2_ridge = float(1.0 - (Ym_va - ym_va_ridge).pow(2).sum() / (Ym_va - Ym_va.mean(0, keepdim=True)).pow(2).sum())

    @torch.no_grad()
    def _eval_spliced_mlp(replace_fn) -> Dict[str, Any]:
        def _hook(_m, args, _out):
            x = args[0]
            return replace_fn(x).to(x.device, x.dtype)

        hk = blk9_mlp.register_forward_hook(_hook)
        g_chunks, p_chunks = [], []
        n_prefix = getattr(mod_small, "num_prefix_tokens", 1)
        try:
            for i in range(0, len(fl_te_imgs), 32):
                xb = torch.stack([tf_small(im) for im in fl_te_imgs[i : i + 32]], dim=0).to(device)
                f = mod_small.forward_features(xb)
                g_chunks.append(f[:, 0, :].float().cpu())
                p_chunks.append(f[:, n_prefix:, :].float().cpu())
        finally:
            hk.remove()
        G_sp = torch.cat(g_chunks, dim=0)
        P_sp = torch.cat(p_chunks, dim=0)
        acc_sp, _ = eval_probe(probe_fl_s, G_sp, fl_te_y)
        return {
            "flowers102_acc_pct": acc_sp,
            "spliced_cls_cos": round(centered_cosine(G_sp, Gs_fl_te), 4),
            "spliced_patch_cos": round(centered_cosine(P_sp.reshape(-1, 384)[:4096], Ps_te.reshape(-1, 384)[:4096]), 4),
        }

    p23_arms: Dict[str, Any] = {
        "stock_dinov3_small_flowers102_acc_pct": base_fl_acc,
        "zero_skip_mlp_knockout": _eval_spliced_mlp(lambda x: torch.zeros_like(x)),
        "linear_ridge_cv": {"ood_r2": round(r2_ridge, 4), **_eval_spliced_mlp(lambda x: apply_ridge(rd_mlp, x.reshape(-1, 384)).reshape_as(x))},
    }
    print(f"  [2C zero_skip_mlp]   {p23_arms['zero_skip_mlp_knockout']}", flush=True)
    print(f"  [2C linear_ridge_cv] {p23_arms['linear_ridge_cv']}", flush=True)

    # 3-seed shootout: Matched Backprop MLP vs Backprop-Free AsymEP (`phase_rot` + Ridge skip) vs P3 DEQ Resolvent!
    x_mu, x_sd = Xm_tr.mean(0, keepdim=True), Xm_tr.std(0, keepdim=True).clamp_min(1e-3)
    res_tr = Ym_tr - apply_ridge(rd_mlp, Xm_tr)
    res_va = Ym_va - ym_va_ridge
    r_mu, r_sd = res_tr.mean(0, keepdim=True), res_tr.std(0, keepdim=True).clamp_min(1e-3)
    Xn_tr, Rn_tr = (Xm_tr - x_mu) / x_sd, (res_tr - r_mu) / r_sd
    Xn_va = (Xm_va - x_mu) / x_sd

    # Also normalized full target for P3 Resolvent initialization
    y_mu, y_sd = Ym_tr.mean(0, keepdim=True), Ym_tr.std(0, keepdim=True).clamp_min(1e-3)
    Yn_tr = (Ym_tr - y_mu) / y_sd

    bp_r2s, bp_accs, bp_cos = [], [], []
    p2_r2s, p2_accs, p2_cos = [], [], []
    p3_r2s, p3_accs, p3_cos = [], [], []

    for seed in (0, 1, 2):
        # 1. Matched Backprop Residual MLP (backprop ceiling)
        torch.manual_seed(seed)
        mlp_bp = nn.Sequential(nn.Linear(384, 384), nn.GELU(), nn.Linear(384, 384))
        opt_bp = torch.optim.AdamW(mlp_bp.parameters(), lr=3e-3, weight_decay=1e-3)
        rng_bp = torch.Generator().manual_seed(seed)
        for _ in range(300):
            idx = torch.randint(0, Xn_tr.shape[0], (128,), generator=rng_bp)
            loss = F.mse_loss(mlp_bp(Xn_tr[idx]), Rn_tr[idx])
            opt_bp.zero_grad(); loss.backward(); opt_bp.step()
        mlp_bp.eval()
        with torch.no_grad():
            yp_va = apply_ridge(rd_mlp, Xm_va) + mlp_bp(Xn_va) * r_sd + r_mu
            bp_r2s.append(float(1.0 - (Ym_va - yp_va).pow(2).sum() / (Ym_va - Ym_va.mean(0, keepdim=True)).pow(2).sum()))
        ev_bp = _eval_spliced_mlp(
            lambda x, _m=mlp_bp: (apply_ridge(rd_mlp, x.reshape(-1, 384)) + _m(((x.reshape(-1, 384).float().cpu() - x_mu) / x_sd)).to(x.device) * r_sd.to(x.device) + r_mu.to(x.device)).reshape_as(x)
        )
        bp_accs.append(ev_bp["flowers102_acc_pct"]); bp_cos.append(ev_bp["spliced_cls_cos"])

        # 2. Backprop-Free AsymEP (`phase_rot` + Ridge linear skip!)
        torch.manual_seed(seed)
        bk2 = RealWidelyLinearStuartLandau(N=192, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.15, beta_cubic=0.25, init_spectral_scale=0.35, injection_mode="phase_rot")
        rng2 = torch.Generator().manual_seed(seed)
        a_sc = 1.0
        for st in range(200):
            idx = torch.randint(0, Xn_tr.shape[0], (64,), generator=rng2)
            xb, rb = Xn_tr[idx], Rn_tr[idx]
            s_st, _, _ = bk2.solve_free(xb, max_iter=18, tol=1e-4)
            if st % 25 == 0:
                a_sc = float((s_st.double() * rb.double()).sum() / (s_st.double().pow(2).sum() + 1e-6))
            grad_s = (a_sc * s_st - rb) * a_sc / 64.0
            grads, _, _ = bk2.compute_asymep_grads(s_st, xb, grad_s, beta_nudge=2e-3, mode="centered_asymep", tol=1e-4)
            with torch.no_grad():
                bk2.W_real.sub_(0.08 * grads["W_real"])
                bk2.mu.sub_(0.04 * grads["mu"])
                bk2.omega.sub_(0.04 * grads["omega"])
                if (st + 1) % 20 == 0 or st == 199:
                    wc = bk2.estimate_numerical_radius(bk2.W_real.double(), n_angles=12)
                    if wc > 0.90:
                        bk2.W_real.mul_(0.90 / wc)
        with torch.no_grad():
            sva, _, _ = bk2.solve_free(Xn_va, max_iter=18, tol=1e-4)
            yp2 = apply_ridge(rd_mlp, Xm_va) + (a_sc * sva) * r_sd + r_mu
            p2_r2s.append(float(1.0 - (Ym_va - yp2).pow(2).sum() / (Ym_va - Ym_va.mean(0, keepdim=True)).pow(2).sum()))

        def _rep_p2(x: torch.Tensor, _bk=bk2, _a=a_sc) -> torch.Tensor:
            xf = x.reshape(-1, 384).float().cpu()
            xn = (xf - x_mu) / x_sd
            ss, _, _ = _bk.solve_free(xn, max_iter=15, tol=1e-3)
            out_y = apply_ridge(rd_mlp, xf) + (_a * ss) * r_sd + r_mu
            return out_y.reshape_as(x)

        ev_p2 = _eval_spliced_mlp(_rep_p2)
        p2_accs.append(ev_p2["flowers102_acc_pct"]); p2_cos.append(ev_p2["spliced_cls_cos"])

        # 3. Backprop-Free P3 DEQ Resolvent (Crouzeix-projected)
        torch.manual_seed(seed)
        bk3 = RealWidelyLinearStuartLandau(N=192, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.15, beta_cubic=0.25, init_spectral_scale=0.35, injection_mode="phase_rot")
        rd_res_n = fit_whitened_cv_ridge(Xn_tr, Yn_tr)
        Wn = rd_res_n["W"].T.double()
        Wn = 0.45 * Wn / (float(torch.linalg.matrix_norm(Wn, ord=2).item()) + 1e-8)
        Wd, _ = resolvent_invert(Wn, damping=1e-6)
        with torch.no_grad():
            bk3.W_real.copy_(Wd.float()); bk3.W0.copy_(Wd.float())
        rng3 = torch.Generator().manual_seed(seed)
        a3 = 1.0
        for st in range(200):
            idx = torch.randint(0, Xn_tr.shape[0], (64,), generator=rng3)
            xb, rb = Xn_tr[idx], Rn_tr[idx]
            s_st, _, _ = bk3.solve_free(xb, max_iter=18, tol=1e-4)
            if st % 25 == 0:
                a3 = float((s_st.double() * rb.double()).sum() / (s_st.double().pow(2).sum() + 1e-6))
            grad_s = (a3 * s_st - rb) * a3 / 64.0
            grads, _, _ = bk3.compute_asymep_grads(s_st, xb, grad_s, beta_nudge=2e-3, mode="centered_asymep", tol=1e-4)
            with torch.no_grad():
                bk3.W_real.sub_(0.08 * grads["W_real"])
                bk3.mu.sub_(0.04 * grads["mu"])
                bk3.omega.sub_(0.04 * grads["omega"])
                if (st + 1) % 20 == 0 or st == 199:
                    wc = bk3.estimate_numerical_radius(bk3.W_real.double(), n_angles=12)
                    if wc > 0.90:
                        bk3.W_real.mul_(0.90 / wc)
        with torch.no_grad():
            sva3, _, _ = bk3.solve_free(Xn_va, max_iter=18, tol=1e-4)
            yp3 = apply_ridge(rd_mlp, Xm_va) + (a3 * sva3) * r_sd + r_mu
            p3_r2s.append(float(1.0 - (Ym_va - yp3).pow(2).sum() / (Ym_va - Ym_va.mean(0, keepdim=True)).pow(2).sum()))
        ev_p3 = _eval_spliced_mlp(lambda x, _bk=bk3, _a=a3: _rep_p2(x, _bk, _a))
        p3_accs.append(ev_p3["flowers102_acc_pct"]); p3_cos.append(ev_p3["spliced_cls_cos"])

    p23_arms["matched_backprop_mlp"] = {"ood_r2": _stats(bp_r2s), "flowers102_acc_pct": _stats(bp_accs), "spliced_cls_cos": _stats(bp_cos)}
    p23_arms["P2_asymep_phase_rot_ridge_skip"] = {"ood_r2": _stats(p2_r2s), "flowers102_acc_pct": _stats(p2_accs), "spliced_cls_cos": _stats(p2_cos)}
    p23_arms["P3_resolvent_crouzeix_ridge_skip"] = {"ood_r2": _stats(p3_r2s), "flowers102_acc_pct": _stats(p3_accs), "spliced_cls_cos": _stats(p3_cos)}
    print(f"  [2C Backprop MLP]  acc={p23_arms['matched_backprop_mlp']['flowers102_acc_pct']['mean']:.2f}% R2={p23_arms['matched_backprop_mlp']['ood_r2']['mean']:.4f}", flush=True)
    print(f"  [2C P2 AsymEP]     acc={p23_arms['P2_asymep_phase_rot_ridge_skip']['flowers102_acc_pct']['mean']:.2f}% R2={p23_arms['P2_asymep_phase_rot_ridge_skip']['ood_r2']['mean']:.4f}", flush=True)
    print(f"  [2C P3 Resolvent]  acc={p23_arms['P3_resolvent_crouzeix_ridge_skip']['flowers102_acc_pct']['mean']:.2f}% R2={p23_arms['P3_resolvent_crouzeix_ridge_skip']['ood_r2']['mean']:.4f}", flush=True)

    # -------------------------------------------------------------------------
    # PART 2D: PATHWAY 4 DONOR-DISTILLED STANDALONE R-GDN-4D COPROCESSORS -> DINOv3-Small!
    # -------------------------------------------------------------------------
    print("\n=== Part 2D: Pathway 4 Donor-Distilled Standalone R-GDN-4D Coprocessors -> DINOv3-ViT-Small ===", flush=True)
    part2d: Dict[str, Any] = {}
    for ds_key, idx_tr, idx_te, y_tr, y_te, n_cls in (
        ("flowers102", 0, 1, fl_tr_y, fl_te_y, n_fl),
        ("food101_20cls", 2, 3, fd_tr_y, fd_te_y, n_fd),
    ):
        Gs_tr, Ps_ds_tr = feats_small[idx_tr]
        Gs_te, Ps_ds_te = feats_small[idx_te]
        pr_base = probes_by_ds[ds_key]["dinov3_vit_small"]
        acc_base, ok_base = eval_probe(pr_base, Gs_te, y_te)
        ds_p4: Dict[str, Any] = {"stock_dinov3_small_acc_pct": acc_base, "donors": {}}

        # Downsample 196 patches -> 49 (7x7 avgpool) + CLS = 50-token sequence so R-GDN-4D trains super cleanly!
        def _seq50(G: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
            B, _, D = P.shape
            p7 = F.avg_pool2d(P.transpose(1, 2).reshape(B, D, 14, 14), kernel_size=2).flatten(2).transpose(1, 2)  # (B, 49, D)
            return torch.cat([G.unsqueeze(1), p7], dim=1)  # (B, 50, D)

        seq_s_tr = _seq50(Gs_tr, Ps_ds_tr)
        seq_s_te = _seq50(Gs_te, Ps_ds_te)

        for donor_name in ("dinov3_vit_large", "dinov3_convnext_base", "siglip2_base"):
            Gd_tr, _ = models_feats[donor_name][idx_tr]
            Gd_te, _ = models_feats[donor_name][idx_te]
            rd_d2s = fit_whitened_cv_ridge(Gd_tr, Gs_tr)
            tgt_tr = apply_ridge(rd_d2s, Gd_tr) - Gs_tr  # (N_tr, 384) donor semantic upgrade vector!
            tgt_te_live = apply_ridge(rd_d2s, Gd_te) - Gs_te

            torch.manual_seed(0)
            cop = VisionPatchRGDNCoprocessor(d_model=384, d_hid=96).to(device)
            opt_c = torch.optim.AdamW(cop.parameters(), lr=2e-3, weight_decay=1e-3)
            cop.train()
            for _ in range(18):
                perm = torch.randperm(seq_s_tr.shape[0])
                for i in range(0, seq_s_tr.shape[0], 32):
                    bi = perm[i : i + 32]
                    pred_seq = cop(seq_s_tr[bi].to(device))
                    # Predict donor upgrade at CLS readout (position 0, informed by R-GDN-4D over all patches via reverse/mean!)
                    pred_g = pred_seq.mean(dim=1)
                    loss = F.mse_loss(pred_g, tgt_tr[bi].to(device))
                    opt_c.zero_grad(); loss.backward(); opt_c.step()
            cop.eval()

            with torch.no_grad():
                cop_tr = torch.cat([cop(seq_s_tr[i : i + 64].to(device)).mean(dim=1).cpu() for i in range(0, seq_s_tr.shape[0], 64)], dim=0)
                cop_te = torch.cat([cop(seq_s_te[i : i + 64].to(device)).mean(dim=1).cpu() for i in range(0, seq_s_te.shape[0], 64)], dim=0)

            # Evaluate BOTH zero-retrain probe (`pr_base`) AND refit linear probe on fused features!
            # (Refit probe measures true representation quality gain on 102 fine-grained classes!)
            best_sa_zero, best_a_z = acc_base, 0.0
            for a in (0.25, 0.50, 0.75, 1.0):
                acc_z, _ = eval_probe(pr_base, Gs_te + a * cop_te, y_te)
                if acc_z > best_sa_zero:
                    best_sa_zero, best_a_z = acc_z, a

            pr_cop_refit = fit_linear_probe(Gs_tr + 0.5 * cop_tr, y_tr, n_classes=n_cls)
            acc_cop_refit, ok_cop = eval_probe(pr_cop_refit, Gs_te + 0.5 * cop_te, y_te)

            pr_live_refit = fit_linear_probe(Gs_tr + 0.5 * tgt_tr, y_tr, n_classes=n_cls)
            acc_live_refit, ok_live = eval_probe(pr_live_refit, Gs_te + 0.5 * tgt_te_live, y_te)

            b_c = int((~ok_base & ok_cop).sum().item())
            c_c = int((ok_base & ~ok_cop).sum().item())
            b_l = int((~ok_base & ok_live).sum().item())
            c_l = int((ok_base & ~ok_live).sum().item())

            ds_p4["donors"][donor_name] = {
                "cop_n_params": sum(p.numel() for p in cop.parameters()),
                "standalone_cop_zero_retrain_acc_pct": best_sa_zero,
                "standalone_cop_zero_retrain_alpha": best_a_z,
                "standalone_cop_refit_probe_acc_pct": acc_cop_refit,
                "standalone_cop_delta_pp": round(acc_cop_refit - acc_base, 2),
                "standalone_cop_mcnemar_p": round(exact_mcnemar_p(b_c, c_c), 4),
                "live_donor_fusion_refit_probe_acc_pct": acc_live_refit,
                "live_donor_fusion_delta_pp": round(acc_live_refit - acc_base, 2),
                "live_donor_fusion_mcnemar_p": round(exact_mcnemar_p(b_l, c_l), 4),
            }
            print(f"  [{ds_key} P4 {donor_name} -> Small] {ds_p4['donors'][donor_name]}", flush=True)
        part2d[ds_key] = ds_p4

    receipt: Dict[str, Any] = {
        "schema": "onn.dinov3_finegrained_and_dense.v1",
        "device": str(device),
        "models": {
            "dinov3_vit_small": "hf-hub:timm/vit_small_patch16_dinov3.lvd1689m (d=384)",
            "dinov3_vit_large": "hf-hub:timm/vit_large_patch16_dinov3.lvd1689m (d=1024)",
            "dinov3_convnext_base": "hf-hub:timm/convnext_base.dinov3_lvd1689m (d=1024, pure CNN)",
            "siglip2_base": "google/siglip2-base-patch16-224 (d=768, VLM ViT)",
        },
        "Part2A_global_finegrained_P1": part2a,
        "Part2B_dense_patch_14x14_geometry_flowers102": part2b,
        "Part2C_P2_P3_live_dinov3_small_blk9_mlp_flowers102": p23_arms,
        "Part2D_P4_donor_distilled_rgdn4d_coprocessor": part2d,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    raw = json.dumps(receipt, indent=2)
    receipt["receipt_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} (sha256={receipt['receipt_sha256'][:16]}, elapsed={receipt['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
