"""
Vision & Image Generation Universality Suite (Pathways 1, 2, 3, and 4):

Part A — Cross-Family Vision Encoders on Real `CIFAR-10` Natural Images (`uoft-cs/cifar10`):
  - Models: `facebook/dinov2-small` (d=384, SSL), `facebook/dinov2-base` (d=768, SSL),
            `google/vit-base-patch16-224` (d=768, supervised ImageNet-21k — different family!)
  - Pathway 1: Cross-family & Large<->Small Procrustes / Whitened Ridge (`dinov2-small 384 <-> vit-base 768`,
               `vit-base 768 <-> dinov2-base 768`) -> OOD CKA, cosine, & Zero-Shot 10-Class Probe Transfer!
  - Pathway 2 & 3: Live `dinov2-small` L9 MLP replacement (3 seeds) — `zero_skip_mlp` knockout,
                   `linear_ridge_cv`, `matched_gelu_mlp` (backprop), backprop-free `sl_phase_rot_affine`
                   & `sl_p3_resolvent_crouzeix` -> OOD R^2, spliced CLS cosine, live 10-class accuracy!
  - Pathway 4: Larger different-family donor (`vit-base` / `dinov2-base`) distilled `R-GDN-4D` residual
               coprocessor spliced onto `dinov2-small` -> tests if a larger donor improves `dinov2-small`!

Part B — Image Generation Diffusion UNet (`segmind/tiny-sd` + `Qwen/Qwen3.5-0.8B`):
  - B1 (Pathway 1 Cross-Modal LLM -> Diffusion): Align `Qwen3.5-0.8B` (1024) <-> `tiny-sd` CLIP text encoder (768)
       on visual scene captions -> live DDIM denoising from identical noise `z_T` measuring denoised latent
       cosine & RGB image PSNR vs Stock CLIP and Random Orthogonal!
  - B2 (Pathway 2/3 & R-GDN-4D inside Diffusion UNet Mid-Block): Replace UNet `mid_block` Transformer FFN
       with backprop-free `AsymEP` `phase_rot` AND `mid_block` spatial `attn1` with `R-GDN-4D` (vs `zero_skip`
       knockout control) -> live DDIM denoised latent cosine & RGB image PSNR!

Usage:
    .venv/bin/python -m onn_geometry.exp_vision_and_imagegen_universality \
        --out proofs/vision_and_imagegen_universality_receipt.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import pathlib
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from diffusers import DDIMScheduler, StableDiffusionPipeline
from transformers import AutoImageProcessor, AutoModel, AutoModelForCausalLM, AutoTokenizer

from .procrustes import ProcrustesBridge, centered_cosine, linear_cka
from .rotational_gdn import OscillatorySequenceMixer
from .stuart_landau import RealWidelyLinearStuartLandau
from .swiglu_resolvent import resolvent_invert


def fit_whitened_cv_ridge(X: torch.Tensor, Y: torch.Tensor, clip_sigma: float = 6.0) -> Dict[str, Any]:
    X64, Y64 = X.double(), Y.double()
    n_fit = int(0.8 * X64.shape[0])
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
    return {"W": W_all, "mu_x": mu_xa, "sd_x": sd_xa, "mu_y": mu_ya, "sd_y": sd_ya, "lam": best_lam}


def apply_ridge(rd: Dict[str, Any], X: torch.Tensor) -> torch.Tensor:
    dev = X.device
    return (((X.float() - rd["mu_x"].float().to(dev)) / rd["sd_x"].float().to(dev)) @ rd["W"].float().to(dev)) * rd["sd_y"].float().to(dev) + rd["mu_y"].float().to(dev)


def fit_linear_probe(X_tr: torch.Tensor, y_tr: torch.Tensor, n_classes: int = 10, steps: int = 250) -> nn.Linear:
    torch.manual_seed(0)
    probe = nn.Linear(X_tr.shape[1], n_classes)
    opt = torch.optim.AdamW(probe.parameters(), lr=2e-2, weight_decay=1e-3)
    for _ in range(steps):
        loss = F.cross_entropy(probe(X_tr.float()), y_tr)
        opt.zero_grad(); loss.backward(); opt.step()
    probe.eval()
    return probe


def _stats(vals: Sequence[float]) -> Dict[str, Any]:
    n = len(vals)
    m = sum(vals) / max(1, n)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / max(1, n - 1)) if n > 1 else 0.0
    return {"mean": round(m, 4), "std": round(sd, 4), "per_seed": [round(v, 4) for v in vals]}


# =============================================================================
# PART A: CROSS-FAMILY VISION ENCODERS (`DINOv2-Small/Base` <-> `ViT-Base`) ON CIFAR-10
# =============================================================================

def stream_cifar10_balanced(split: str, per_class: int) -> Tuple[List[Any], torch.Tensor]:
    ds = load_dataset("uoft-cs/cifar10", split=split, streaming=True)
    counts = {c: 0 for c in range(10)}
    imgs, lbls = [], []
    for ex in ds:
        c = int(ex["label"])
        if counts[c] < per_class:
            imgs.append(ex["img"].convert("RGB"))
            lbls.append(c)
            counts[c] += 1
        if all(v >= per_class for v in counts.values()):
            break
    return imgs, torch.tensor(lbls, dtype=torch.long)


@torch.no_grad()
def extract_vision_cls(model, proc, imgs: List[Any], device: torch.device, batch_size: int = 32) -> torch.Tensor:
    outs = []
    for i in range(0, len(imgs), batch_size):
        pv = proc(images=imgs[i : i + batch_size], return_tensors="pt")["pixel_values"].to(device)
        h = model(pixel_values=pv).last_hidden_state[:, 0, :].detach().float().cpu()  # CLS token!
        outs.append(h)
    return torch.cat(outs, dim=0)


def run_part_a_vision(device: torch.device, seeds: Sequence[int] = (0, 1, 2)) -> Dict[str, Any]:
    print("\n=== PART A: Cross-Family Vision Encoders (DINOv2-Small/Base <-> ViT-Base) on Real CIFAR-10 ===", flush=True)
    imgs_tr, y_tr = stream_cifar10_balanced("train", per_class=20)  # 200 balanced train images
    imgs_te, y_te = stream_cifar10_balanced("test", per_class=12)   # 120 balanced OOD test images
    print(f"Loaded CIFAR-10 balanced: {len(imgs_tr)} train / {len(imgs_te)} test images", flush=True)

    p_ds = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    m_ds = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    p_db = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    m_db = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()
    p_vb = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
    m_vb = AutoModel.from_pretrained("google/vit-base-patch16-224").to(device).eval()

    H_ds_tr, H_ds_te = extract_vision_cls(m_ds, p_ds, imgs_tr, device), extract_vision_cls(m_ds, p_ds, imgs_te, device)
    H_db_tr, H_db_te = extract_vision_cls(m_db, p_db, imgs_tr, device), extract_vision_cls(m_db, p_db, imgs_te, device)
    H_vb_tr, H_vb_te = extract_vision_cls(m_vb, p_vb, imgs_tr, device), extract_vision_cls(m_vb, p_vb, imgs_te, device)

    # Native linear probes
    pr_ds = fit_linear_probe(H_ds_tr, y_tr)
    pr_db = fit_linear_probe(H_db_tr, y_tr)
    pr_vb = fit_linear_probe(H_vb_tr, y_tr)
    with torch.no_grad():
        acc_ds = round(100.0 * float((pr_ds(H_ds_te).argmax(-1) == y_te).float().mean().item()), 2)
        acc_db = round(100.0 * float((pr_db(H_db_te).argmax(-1) == y_te).float().mean().item()), 2)
        acc_vb = round(100.0 * float((pr_vb(H_vb_te).argmax(-1) == y_te).float().mean().item()), 2)
    print(f"  Native CIFAR-10 Linear Probe Acc: DINOv2-Small={acc_ds:.1f}% | DINOv2-Base={acc_db:.1f}% | ViT-Base={acc_vb:.1f}%", flush=True)

    # Pathway 1: Cross-Family & Large<->Small Procrustes + Whitened Ridge Zero-Shot Probe Transfer!
    def _eval_p1(name: str, Xtr, Xte, Ytr, Yte, probe_tgt, oracle_acc: float) -> Dict[str, Any]:
        dx, dy = int(Xtr.shape[1]), int(Ytr.shape[1])
        rd = fit_whitened_cv_ridge(Xtr, Ytr, clip_sigma=6.0)
        Y_rd = apply_ridge(rd, Xte)

        torch.manual_seed(0)
        if dx <= dy:
            br = ProcrustesBridge(dx, dy).double()
            br.fit(Xtr.double(), Ytr.double(), scale_mode="isometric")
            Y_pr = br.forward_to_llm(Xte.double()).float()
            Qr, _ = torch.linalg.qr(torch.randn(dy, dx, dtype=torch.float64))
            Y_rn = (float(br.s_fwd.item()) * ((Xte.double() - br.X_mean.double()) @ Qr.T) + br.H_mean.double()).float()
        else:
            br = ProcrustesBridge(dy, dx).double()
            br.fit(Ytr.double(), Xtr.double(), scale_mode="isometric")
            Y_pr = br.inverse_to_onn(Xte.double()).float()
            Qr, _ = torch.linalg.qr(torch.randn(dx, dy, dtype=torch.float64))
            Y_rn = (float(br.s_rev.item()) * ((Xte.double() - br.H_mean.double()) @ Qr) + br.X_mean.double()).float()

        with torch.no_grad():
            a_rn = round(100.0 * float((probe_tgt(Y_rn).argmax(-1) == y_te).float().mean().item()), 2)
            a_pr = round(100.0 * float((probe_tgt(Y_pr).argmax(-1) == y_te).float().mean().item()), 2)
            a_rd = round(100.0 * float((probe_tgt(Y_rd).argmax(-1) == y_te).float().mean().item()), 2)
        res = {
            "oracle_tgt_acc_pct": oracle_acc,
            "random_orth_acc_pct": a_rn,
            "procrustes": {"acc_pct": a_pr, "cka": round(linear_cka(Y_pr, Yte), 4), "cos": round(centered_cosine(Y_pr, Yte), 4)},
            "whitened_ridge": {"acc_pct": a_rd, "cka": round(linear_cka(Y_rd, Yte), 4), "cos": round(centered_cosine(Y_rd, Yte), 4)},
        }
        print(f"  [Vision P1 {name:32s}] Oracle={oracle_acc:5.1f}% | Rand={a_rn:4.1f}% | Proc={a_pr:5.1f}% (CKA {res['procrustes']['cka']:.3f}) | Ridge={a_rd:5.1f}%", flush=True)
        return res

    p1_res = {
        "dinov2_small_384_to_vit_base_768": _eval_p1("DINOv2-Small(384)->ViT-Base(768)", H_ds_tr, H_ds_te, H_vb_tr, H_vb_te, pr_vb, acc_vb),
        "vit_base_768_to_dinov2_small_384": _eval_p1("ViT-Base(768)->DINOv2-Small(384)", H_vb_tr, H_vb_te, H_ds_tr, H_ds_te, pr_ds, acc_ds),
        "vit_base_768_to_dinov2_base_768": _eval_p1("ViT-Base(768)->DINOv2-Base(768)", H_vb_tr, H_vb_te, H_db_tr, H_db_te, pr_db, acc_db),
        "dinov2_base_768_to_dinov2_small_384": _eval_p1("DINOv2-Base(768)->DINOv2-S(384)", H_db_tr, H_db_te, H_ds_tr, H_ds_te, pr_ds, acc_ds),
    }

    # Pathway 2 & 3: Live `dinov2-small` Layer-9 MLP Replacement (`384 -> 1536 -> 384`, 3 seeds)
    lay9 = m_ds.encoder.layer[9]

    @torch.no_grad()
    def _cap_ds_l9_mlp(imgs: List[Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        cap = {}
        h1 = lay9.mlp.fc1.register_forward_pre_hook(lambda _m, a: cap.__setitem__("x", a[0][:, ::8, :].detach().float().cpu()))
        h2 = lay9.mlp.fc2.register_forward_hook(lambda _m, _a, o: cap.__setitem__("y", o[:, ::8, :].detach().float().cpu()))
        try:
            for i in range(0, len(imgs), 32):
                pv = p_ds(images=imgs[i : i + 32], return_tensors="pt")["pixel_values"].to(device)
                m_ds(pixel_values=pv)
                xs.append(cap["x"].reshape(-1, 384))
                ys.append(cap["y"].reshape(-1, 384))
        finally:
            h1.remove(); h2.remove()
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0)

    X_m_tr, Y_m_tr = _cap_ds_l9_mlp(imgs_tr)
    X_m_te, Y_m_te = _cap_ds_l9_mlp(imgs_te)
    x_mu, x_sd = X_m_tr.mean(0, keepdim=True), X_m_tr.std(0, keepdim=True).clamp_min(1e-3)
    y_mu, y_sd = Y_m_tr.mean(0, keepdim=True), Y_m_tr.std(0, keepdim=True).clamp_min(1e-3)
    Xn_tr, Yn_tr = (X_m_tr - x_mu) / x_sd, (Y_m_tr - y_mu) / y_sd
    Xn_te, Yn_te = (X_m_te - x_mu) / x_sd, (Y_m_te - y_mu) / y_sd
    ss_tot = float((Y_m_te - Y_m_te.mean(0, keepdim=True)).pow(2).sum().item())

    @torch.no_grad()
    def _eval_spliced_ds(mlp_fn) -> Tuple[float, float]:
        cap = {}
        h1 = lay9.mlp.fc1.register_forward_pre_hook(lambda _m, a: cap.__setitem__("x", a[0]))
        def _post(_m, _a, out):
            xi = cap["x"]
            B_s, T_s, D_s = xi.shape
            return mlp_fn(xi.reshape(-1, D_s).float().cpu()).to(out.device, out.dtype).view(B_s, T_s, D_s)
        h2 = lay9.mlp.fc2.register_forward_hook(_post)
        try:
            H_sp = extract_vision_cls(m_ds, p_ds, imgs_te, device)
        finally:
            h1.remove(); h2.remove()
        cos_cls = float(F.cosine_similarity(H_sp, H_ds_te, dim=-1).mean().item())
        acc_sp = 100.0 * float((pr_ds(H_sp).argmax(-1) == y_te).float().mean().item())
        return cos_cls, acc_sp

    r2_zero = 1.0 - float(Y_m_te.pow(2).sum().item()) / (ss_tot + 1e-12)
    cos_z, acc_z = _eval_spliced_ds(lambda x: torch.zeros_like(x))
    rd_m = fit_whitened_cv_ridge(X_m_tr, Y_m_tr, clip_sigma=6.0)
    r2_rd = 1.0 - float((apply_ridge(rd_m, X_m_te) - Y_m_te).pow(2).sum().item()) / (ss_tot + 1e-12)
    cos_r, acc_r = _eval_spliced_ds(lambda x: apply_ridge(rd_m, x))

    # Precompute Resolvent W_deq
    rd_n = fit_whitened_cv_ridge(Xn_tr, Yn_tr, clip_sigma=6.0)
    W_rn = rd_n["W"].T.double()
    W_rn = 0.45 * W_rn / (float(torch.linalg.matrix_norm(W_rn, ord=2).item()) + 1e-8)
    W_deq_v, _ = resolvent_invert(W_rn, damping=1e-6)
    W_deq_v = W_deq_v.float()

    p2_arms = ["matched_gelu_mlp", "sl_phase_rot_affine", "sl_p3_resolvent_crouzeix"]
    rec_v: Dict[str, Dict[str, List[float]]] = {a: {"r2": [], "cos": [], "acc": []} for a in p2_arms}

    for sd in seeds:
        rng = torch.Generator().manual_seed(200 + sd)
        # Backprop GELU MLP (384 -> 192 -> 384)
        torch.manual_seed(sd)
        mlp = nn.Sequential(nn.Linear(384, 192), nn.GELU(), nn.Linear(192, 384))
        opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(180):
            idx = torch.randint(0, Xn_tr.shape[0], (64,), generator=rng)
            loss = F.mse_loss(mlp(Xn_tr[idx]), Yn_tr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        mlp.eval()
        with torch.no_grad():
            r2_g = 1.0 - float((mlp(Xn_te) * y_sd + y_mu - Y_m_te).pow(2).sum().item()) / (ss_tot + 1e-12)
        cg, ag = _eval_spliced_ds(lambda x, _m=mlp: _m((x - x_mu) / x_sd) * y_sd + y_mu)
        rec_v["matched_gelu_mlp"]["r2"].append(r2_g); rec_v["matched_gelu_mlp"]["cos"].append(cg); rec_v["matched_gelu_mlp"]["acc"].append(ag)

        # Backprop-Free AsymEP (`phase_rot`) & DEQ Resolvent
        for aname, imode, use_res in (("sl_phase_rot_affine", "phase_rot", False), ("sl_p3_resolvent_crouzeix", "additive", True)):
            torch.manual_seed(sd)
            bank = RealWidelyLinearStuartLandau(N=192, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.15, beta_cubic=0.25, init_spectral_scale=0.35, injection_mode=imode)  # type: ignore[arg-type]
            if use_res:
                with torch.no_grad():
                    bank.W_real.copy_(W_deq_v); bank.W0.copy_(W_deq_v)
            a_sc, b_sc = 1.0, 0.0
            for st in range(160):
                idx = torch.randint(0, Xn_tr.shape[0], (64,), generator=rng)
                xb, yb = Xn_tr[idx], Yn_tr[idx]
                s_st, _, _ = bank.solve_free(xb, max_iter=18, tol=1e-4)
                if st % 25 == 0:
                    sf_, xf_, yf_ = s_st.reshape(-1).double(), xb.reshape(-1).double(), yb.reshape(-1).double()
                    a11, a12, a22 = float((sf_ * sf_).sum()) + 1e-6, float((sf_ * xf_).sum()), float((xf_ * xf_).sum()) + 1e-6
                    b1, b2 = float((sf_ * yf_).sum()), float((xf_ * yf_).sum())
                    det = a11 * a22 - a12 * a12 + 1e-12
                    a_sc, b_sc = (a22 * b1 - a12 * b2) / det, (-a12 * b1 + a11 * b2) / det
                grad_s = (a_sc * s_st + b_sc * xb - yb) * a_sc / 64.0
                grads, _, _ = bank.compute_asymep_grads(s_st, xb, grad_s, beta_nudge=2e-3, mode="centered_asymep", tol=1e-4)
                with torch.no_grad():
                    bank.W_real.sub_(0.08 * grads["W_real"])
                    bank.mu.sub_(0.04 * grads["mu"])
                    bank.omega.sub_(0.04 * grads["omega"])
                    if (st + 1) % 15 == 0 or st == 159:
                        wc = bank.estimate_numerical_radius(bank.W_real.double(), n_angles=12)
                        if wc > 0.90:
                            bank.W_real.mul_(0.90 / wc)
            with torch.no_grad():
                S_te, _, _ = bank.solve_free(Xn_te, max_iter=20, tol=1e-4)
                r2_e = 1.0 - float(((a_sc * S_te + b_sc * Xn_te) * y_sd + y_mu - Y_m_te).pow(2).sum().item()) / (ss_tot + 1e-12)
            ce, ae = _eval_spliced_ds(lambda x, _b=bank, _a=a_sc, _bs=b_sc: (_a * _b.solve_free((x - x_mu) / x_sd, max_iter=18, tol=1e-4)[0] + _bs * ((x - x_mu) / x_sd)) * y_sd + y_mu)
            rec_v[aname]["r2"].append(r2_e); rec_v[aname]["cos"].append(ce); rec_v[aname]["acc"].append(ae)

    p2_res = {
        "native_dinov2_small_acc_pct": acc_ds,
        "zero_skip_L9_mlp": {"ood_r2": round(r2_zero, 4), "spliced_cls_cos": round(cos_z, 4), "cifar10_acc_pct": round(acc_z, 2)},
        "linear_ridge_cv": {"ood_r2": round(r2_rd, 4), "spliced_cls_cos": round(cos_r, 4), "cifar10_acc_pct": round(acc_r, 2)},
        "three_seed_arms": {a: {"ood_r2": _stats(rec_v[a]["r2"]), "spliced_cls_cos": _stats(rec_v[a]["cos"]), "cifar10_acc_pct": _stats(rec_v[a]["acc"])} for a in p2_arms},
    }
    print(f"  [Vision P2 DINOv2-S L9 MLP] Native={acc_ds:.1f}% | ZeroSkip={acc_z:.1f}% (R2={r2_zero:.2f}) | Ridge={acc_r:.1f}% | GELU={p2_res['three_seed_arms']['matched_gelu_mlp']['cifar10_acc_pct']['mean']:.1f}% | AsymEP-PhaseRot={p2_res['three_seed_arms']['sl_phase_rot_affine']['cifar10_acc_pct']['mean']:.1f}% | Resolvent={p2_res['three_seed_arms']['sl_p3_resolvent_crouzeix']['cifar10_acc_pct']['mean']:.1f}%", flush=True)

    # Pathway 4: Larger Different-Family Donor (`ViT-Base` 768) -> `R-GDN-4D` Coprocessor augmenting `DINOv2-Small` (384)!
    # Train a standalone R-GDN-4D patch-sequence coprocessor on `DINOv2-Small` tokens distilled to predict `ViT-Base` CLS!
    @torch.no_grad()
    def _cap_ds_patches(imgs: List[Any]) -> torch.Tensor:
        outs = []
        for i in range(0, len(imgs), 32):
            pv = p_ds(images=imgs[i : i + 32], return_tensors="pt")["pixel_values"].to(device)
            # Stride patch tokens to 32 visual tokens + CLS
            outs.append(m_ds(pixel_values=pv).last_hidden_state[:, ::8, :].detach().float().cpu())
        return torch.cat(outs, dim=0)  # (N, ~33, 384)

    P_ds_tr, P_ds_te = _cap_ds_patches(imgs_tr), _cap_ds_patches(imgs_te)
    rd_v2d = fit_whitened_cv_ridge(H_vb_tr, H_ds_tr, clip_sigma=6.0)
    # Target: residual from DINOv2-Small CLS toward ViT-Base projected CLS
    tgt_tr_delta = apply_ridge(rd_v2d, H_vb_tr) - H_ds_tr  # (200, 384)
    torch.manual_seed(0)
    vis_cop = nn.ModuleList([
        nn.Linear(384, 64),
        OscillatorySequenceMixer(d_model=64, n_heads=4, d_k=12, d_v=12, kind="rgdn_4d", max_alpha=0.99),
        nn.Linear(64, 384),
    ])
    opt_vc = torch.optim.AdamW(vis_cop.parameters(), lr=3e-3, weight_decay=1e-3)
    for _ in range(80):
        z = vis_cop[0](P_ds_tr)
        y_seq, _ = vis_cop[1](z)
        pred = vis_cop[2](y_seq[:, -1])
        loss = F.mse_loss(pred, tgt_tr_delta)
        opt_vc.zero_grad(); loss.backward(); opt_vc.step()
    vis_cop.eval()
    with torch.no_grad():
        d_te = vis_cop[2](vis_cop[1](vis_cop[0](P_ds_te))[0][:, -1])
        H_aug_tr = H_ds_tr + 0.5 * vis_cop[2](vis_cop[1](vis_cop[0](P_ds_tr))[0][:, -1])
        H_aug_te = H_ds_te + 0.5 * d_te
        H_live_tr = H_ds_tr + 0.5 * tgt_tr_delta
        H_live_te = H_ds_te + 0.5 * (apply_ridge(rd_v2d, H_vb_te) - H_ds_te)
    pr_aug = fit_linear_probe(H_aug_tr, y_tr)
    pr_live = fit_linear_probe(H_live_tr, y_tr)
    with torch.no_grad():
        acc_p4_vit_cop = round(100.0 * float((pr_aug(H_aug_te).argmax(-1) == y_te).float().mean().item()), 2)
        acc_p4_live = round(100.0 * float((pr_live(H_live_te).argmax(-1) == y_te).float().mean().item()), 2)

    p4_res = {
        "native_dinov2_small_acc_pct": acc_ds,
        "vit_base_donor_distilled_rgdn4d_coprocessor_acc_pct": acc_p4_vit_cop,
        "vit_base_live_donor_fusion_acc_pct": acc_p4_live,
    }
    print(f"  [Vision P4 ViT-Base Donor -> DINOv2-Small] Native={acc_ds:.1f}% | Distilled R-GDN-4D Cop={acc_p4_vit_cop:.1f}% | Live Donor Fusion={acc_p4_live:.1f}%", flush=True)

    del m_ds, m_db, m_vb
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return {
        "dataset": "uoft-cs/cifar10 (200 balanced train / 120 balanced test)",
        "native_probes": {"dinov2_small": acc_ds, "dinov2_base": acc_db, "vit_base": acc_vb},
        "P1_cross_family_procrustes": p1_res,
        "P2_P3_dinov2_small_L9_mlp_replacement": p2_res,
        "P4_vit_base_donor_coprocessor": p4_res,
    }


# =============================================================================
# PART B: IMAGE GENERATION DIFFUSION UNET (`segmind/tiny-sd` + `Qwen/Qwen3.5-0.8B`)
# =============================================================================

SCENE_CAPTIONS_TR = [
    "a red lighthouse standing on rocky ocean cliffs at sunset",
    "a golden retriever running across a snowy mountain meadow",
    "an antique brass compass resting on a wooden nautical map",
    "a steam locomotive crossing an arched stone viaduct over mist",
    "freshly baked sourdough bread cooling on a rustic oak table",
    "a glass greenhouse filled with orchids during light rain",
    "two wooden sailboats moored inside a quiet fjord harbor",
    "a vintage yellow bicycle leaning against a brick bookstore",
    "an astronaut standing beside a lunar rover on dusty craters",
    "a ceramic teapot pouring green tea into a small clay cup",
    "autumn maple leaves floating across a clear forest stream",
    "a snow owl perched on a frosted pine branch under moonlight",
    "colorful hot air balloons drifting above desert sandstone mesas",
    "a black grand piano illuminated by tall cathedral windows",
    "a copper telescope aimed at starry skies from a hilltop dome",
    "a sunlit coral reef teeming with bright orange clownfish",
    "a narrow cobblestone alley lined with glowing paper lanterns",
    "a potter shaping wet stoneware clay on a spinning wooden wheel",
    "wild lavender fields stretching toward distant alpine peaks",
    "a wooden windmill turning slowly beside tulip rows in spring",
    "a silver pocket watch lying beside handwritten ink letters",
    "a coastal freighter navigating through fog near a steel pier",
    "a bright blue kingfisher diving above still pond ripples",
    "a campfire burning under tall redwood trees at twilight",
]

SCENE_CAPTIONS_TE = [
    "a white stone lighthouse overlooking stormy waves at dawn",
    "a brown fox walking along a frozen pine forest trail",
    "a brass astrolabe sitting on old parchment star charts",
    "a red commuter train curving along a sunlit hillside bridge",
    "a wicker basket of ripe apples on a linen kitchen cloth",
    "a quiet wooden dock stretching into a misty mountain lake",
    "a classic green motorcycle parked beside a stone cafe",
    "a crystal prism casting rainbow light onto a slate desk",
]


def psnr_db(img_a: torch.Tensor, img_b: torch.Tensor) -> float:
    """PSNR (dB) between two [0, 1] RGB images."""
    mse = float((img_a.float() - img_b.float()).pow(2).mean().item())
    if mse < 1e-12:
        return 60.0
    return round(10.0 * math.log10(1.0 / mse), 2)


def run_part_b_imagegen(device: torch.device) -> Dict[str, Any]:
    print("\n=== PART B: Image Generation Diffusion UNet (segmind/tiny-sd + Qwen3.5-0.8B) ===", flush=True)
    pipe = StableDiffusionPipeline.from_pretrained("segmind/tiny-sd", torch_dtype=torch.float32, safety_checker=None)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.unet.eval(); pipe.text_encoder.eval(); pipe.vae.eval()

    tok_q = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    mod_q = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16).to(device).eval()
    q_layers = mod_q.model.layers

    # B1: Cross-Modal Pathway 1 (`Qwen3.5-0.8B` L20 d=1024 -> `tiny-sd` CLIP Text Encoder d=768)
    @torch.no_grad()
    def _encode_qwen_and_clip(captions: List[str]) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        hq_list, hc_list = [], []
        for cap in captions:
            # CLIP text embeddings (1, 77, 768)
            c_in = pipe.tokenizer(cap, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids.to(device)
            hc = pipe.text_encoder(c_in)[0][0].detach().float().cpu()  # (77, 768)
            # Qwen3.5 L20 states on same caption, interpolated cleanly to 77 conditioning positions
            q_in = tok_q(cap, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            bq = []
            hk = q_layers[20].register_forward_pre_hook(lambda _m, a: bq.append(a[0][0].detach().float().cpu()))
            mod_q(input_ids=q_in, use_cache=False)
            hk.remove()
            hq_77 = F.interpolate(bq[0].T.unsqueeze(0), size=77, mode="linear", align_corners=False)[0].T  # (77, 1024)
            hq_list.append(hq_77); hc_list.append(hc)
        return hq_list, hc_list

    hq_tr_l, hc_tr_l = _encode_qwen_and_clip(SCENE_CAPTIONS_TR)
    hq_te_l, hc_te_l = _encode_qwen_and_clip(SCENE_CAPTIONS_TE)
    Hq_tr, Hc_tr = torch.cat(hq_tr_l, dim=0), torch.cat(hc_tr_l, dim=0)
    Hq_te, Hc_te = torch.cat(hq_te_l, dim=0), torch.cat(hc_te_l, dim=0)

    rd_q2c = fit_whitened_cv_ridge(Hq_tr, Hc_tr, clip_sigma=6.0)
    br_c2q = ProcrustesBridge(768, 1024).double()
    br_c2q.fit(Hc_tr.double(), Hq_tr.double(), scale_mode="isometric")

    sub_n = min(512, Hc_te.shape[0])
    b1_geo = {
        "clip_768_to_qwen_1024_procrustes_ood_cka": round(linear_cka(br_c2q.forward_to_llm(Hc_te[:sub_n].double()).float(), Hq_te[:sub_n]), 4),
        "clip_768_to_qwen_1024_procrustes_ood_cos": round(centered_cosine(br_c2q.forward_to_llm(Hc_te.double()).float(), Hq_te), 4),
        "qwen_1024_to_clip_768_ridge_ood_cka": round(linear_cka(apply_ridge(rd_q2c, Hq_te[:sub_n]), Hc_te[:sub_n]), 4),
        "qwen_1024_to_clip_768_ridge_ood_cos": round(centered_cosine(apply_ridge(rd_q2c, Hq_te), Hc_te), 4),
    }

    # Live 10-step DDIM denoising from IDENTICAL initial noise `z_T` (256x256 -> latent 32x32 for fast MPS!)
    @torch.no_grad()
    def _denoise_from_cond(cond_emb: torch.Tensor, seed_i: int, unet_hook=None, hook_mod=None) -> Tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator(device="cpu").manual_seed(100 + seed_i)
        latents = torch.randn((1, 4, 32, 32), generator=gen, dtype=torch.float32).to(device)
        uncond_in = pipe.tokenizer("", padding="max_length", max_length=77, return_tensors="pt").input_ids.to(device)
        uncond_emb = pipe.text_encoder(uncond_in)[0]
        emb_cat = torch.cat([uncond_emb, cond_emb.unsqueeze(0).to(device)], dim=0)
        pipe.scheduler.set_timesteps(10, device=device)
        hnd = hook_mod.register_forward_hook(unet_hook) if (unet_hook is not None and hook_mod is not None) else None
        try:
            for t in pipe.scheduler.timesteps:
                lat_in = torch.cat([latents] * 2)
                noise_pred = pipe.unet(lat_in, t, encoder_hidden_states=emb_cat).sample
                nu, nc = noise_pred.chunk(2)
                noise_pred = nu + 7.5 * (nc - nu)
                latents = pipe.scheduler.step(noise_pred, t, latents).prev_sample
        finally:
            if hnd is not None:
                hnd.remove()
        img = pipe.vae.decode(latents / pipe.vae.config.scaling_factor).sample
        img = (img / 2.0 + 0.5).clamp(0.0, 1.0)[0].detach().cpu()
        return latents[0].detach().cpu(), img

    # Reference Stock CLIP denoised latents & images
    ref_lats, ref_imgs = [], []
    q_rdg_lat_cos, q_rdg_psnr, rand_lat_cos, rand_psnr = [], [], [], []
    torch.manual_seed(0)
    Qr_c, _ = torch.linalg.qr(torch.randn(1024, 768, dtype=torch.float64))

    for i, (hq_u, hc_u) in enumerate(zip(hq_te_l, hc_te_l)):
        l_ref, im_ref = _denoise_from_cond(hc_u, i)
        ref_lats.append(l_ref); ref_imgs.append(im_ref)

        hc_from_q = apply_ridge(rd_q2c, hq_u)
        l_q, im_q = _denoise_from_cond(hc_from_q, i)
        q_rdg_lat_cos.append(float(F.cosine_similarity(l_q.reshape(1, -1), l_ref.reshape(1, -1)).item()))
        q_rdg_psnr.append(psnr_db(im_q, im_ref))

        hc_rand = (float(br_c2q.s_rev.item()) * ((hq_u.double() - br_c2q.H_mean.double()) @ Qr_c) + br_c2q.X_mean.double()).float()
        l_rn, im_rn = _denoise_from_cond(hc_rand, i)
        rand_lat_cos.append(float(F.cosine_similarity(l_rn.reshape(1, -1), l_ref.reshape(1, -1)).item()))
        rand_psnr.append(psnr_db(im_rn, im_ref))

    b1_res = {
        "geometry": b1_geo,
        "live_ddim_random_orth_cond": {"latent_cos": round(sum(rand_lat_cos) / len(rand_lat_cos), 4), "rgb_psnr_db": round(sum(rand_psnr) / len(rand_psnr), 2)},
        "live_ddim_qwen35_to_clip_ridge_cond": {"latent_cos": round(sum(q_rdg_lat_cos) / len(q_rdg_lat_cos), 4), "rgb_psnr_db": round(sum(q_rdg_psnr) / len(q_rdg_psnr), 2)},
    }
    print(f"  [ImageGen B1 Qwen3.5->CLIP DDIM] RandOrth cos={b1_res['live_ddim_random_orth_cond']['latent_cos']} PSNR={b1_res['live_ddim_random_orth_cond']['rgb_psnr_db']}dB | Qwen3.5->CLIP cos={b1_res['live_ddim_qwen35_to_clip_ridge_cond']['latent_cos']} PSNR={b1_res['live_ddim_qwen35_to_clip_ridge_cond']['rgb_psnr_db']}dB", flush=True)

    # B2: Diffusion UNet Bottleneck Transformer FFN (`AsymEP` `phase_rot`) & Spatial Self-Attention (`R-GDN-4D`) Replacement!
    # (`segmind/tiny-sd` removes mid_block, so its deepest bottleneck transformer block is `down_blocks[2].attentions[0].transformer_blocks[0]`, dim=1280!)
    tb = (
        pipe.unet.mid_block.attentions[0].transformer_blocks[0]
        if (pipe.unet.mid_block is not None and getattr(pipe.unet.mid_block, "attentions", None))
        else pipe.unet.down_blocks[2].attentions[0].transformer_blocks[0]
    )
    ff_mod = tb.ff
    att1_mod = tb.attn1

    # Capture bottleneck FFN & attn1 activations during DDIM denoising on training captions
    ff_xs, ff_ys, a1_xs, a1_ys = [], [], [], []
    cap_u = {}

    def _cap_ff_pre(_m, a):
        cap_u["fx"] = a[0].detach().float().cpu()

    def _cap_ff_post(_m, _a, o):
        ff_xs.append(cap_u["fx"])
        ff_ys.append(o.detach().float().cpu())

    def _cap_a1_pre(_m, a, kw):
        cap_u["ax"] = (a[0] if a else kw["hidden_states"]).detach().float().cpu()

    def _cap_a1_post(_m, _a, o):
        a1_xs.append(cap_u["ax"])
        a1_ys.append(o.detach().float().cpu())

    hf1 = ff_mod.register_forward_pre_hook(_cap_ff_pre)
    hf2 = ff_mod.register_forward_hook(_cap_ff_post)
    ha1 = att1_mod.register_forward_pre_hook(_cap_a1_pre, with_kwargs=True)
    ha2 = att1_mod.register_forward_hook(_cap_a1_post)
    try:
        for i in range(6):
            _denoise_from_cond(hc_tr_l[i], 500 + i)
    finally:
        for hk in (hf1, hf2, ha1, ha2):
            hk.remove()

    # Subsample tokens for fast AsymEP + R-GDN-4D training; project dynamically to 256-d PCA if d_unet > 512
    D_u = int(ff_xs[0].shape[-1])
    FX = torch.cat([t.reshape(-1, D_u) for t in ff_xs], dim=0)[::4]
    FY = torch.cat([t.reshape(-1, D_u) for t in ff_ys], dim=0)[::4]
    fx_mu, fx_sd = FX.mean(0, keepdim=True), FX.std(0, keepdim=True).clamp_min(1e-3)
    fy_mu, fy_sd = FY.mean(0, keepdim=True), FY.std(0, keepdim=True).clamp_min(1e-3)
    FXn, FYn = (FX - fx_mu) / fx_sd, (FY - fy_mu) / fy_sd
    _, _, Vt_u = torch.linalg.svd(FXn[:1024], full_matrices=False)
    d_osc = min(256, D_u)
    U_u = Vt_u[:d_osc].clone()  # (d_osc, D_u)
    Z_fx, Z_fy = FXn @ U_u.T, FYn @ U_u.T

    # Train backprop-free Centered AsymEP `phase_rot` oscillator on UNet Mid-Block FFN!
    torch.manual_seed(0)
    bk_u = RealWidelyLinearStuartLandau(N=d_osc // 2, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.15, beta_cubic=0.25, init_spectral_scale=0.35, injection_mode="phase_rot")
    rng = torch.Generator().manual_seed(0)
    a_u, b_u = 1.0, 0.0
    for st in range(120):
        idx = torch.randint(0, Z_fx.shape[0], (64,), generator=rng)
        xb, yb = Z_fx[idx], Z_fy[idx]
        s_st, _, _ = bk_u.solve_free(xb, max_iter=18, tol=1e-4)
        if st % 25 == 0:
            sf_, xf_, yf_ = s_st.reshape(-1).double(), xb.reshape(-1).double(), yb.reshape(-1).double()
            a11, a12, a22 = float((sf_ * sf_).sum()) + 1e-6, float((sf_ * xf_).sum()), float((xf_ * xf_).sum()) + 1e-6
            b1, b2 = float((sf_ * yf_).sum()), float((xf_ * yf_).sum())
            det = a11 * a22 - a12 * a12 + 1e-12
            a_u, b_u = (a22 * b1 - a12 * b2) / det, (-a12 * b1 + a11 * b2) / det
        grad_s = (a_u * s_st + b_u * xb - yb) * a_u / 64.0
        grads, _, _ = bk_u.compute_asymep_grads(s_st, xb, grad_s, beta_nudge=2e-3, mode="centered_asymep", tol=1e-4)
        with torch.no_grad():
            bk_u.W_real.sub_(0.08 * grads["W_real"])
            if (st + 1) % 15 == 0 or st == 119:
                wc = bk_u.estimate_numerical_radius(bk_u.W_real.double(), n_angles=12)
                if wc > 0.90:
                    bk_u.W_real.mul_(0.90 / wc)

    # Train Bidirectional `R-GDN-4D` replacing UNet Mid-Block Spatial Self-Attention `attn1`!
    AX = torch.cat(a1_xs, dim=0)  # (N_steps, T_spatial, D_u)
    AY = torch.cat(a1_ys, dim=0)
    torch.manual_seed(0)
    rgdn_att = nn.ModuleList([
        nn.Linear(D_u, 96),
        OscillatorySequenceMixer(d_model=96, n_heads=4, d_k=12, d_v=12, kind="rgdn_4d", max_alpha=0.99),
        OscillatorySequenceMixer(d_model=96, n_heads=4, d_k=12, d_v=12, kind="rgdn_4d", max_alpha=0.99),
        nn.Linear(192, D_u),
        nn.Linear(D_u, D_u),
    ])
    opt_a = torch.optim.AdamW(rgdn_att.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(100):
        idx = torch.randint(0, AX.shape[0], (16,), generator=rng)
        xb, yb = AX[idx], AY[idx]
        z = rgdn_att[0](xb)
        yf, _ = rgdn_att[1](z)
        ybw, _ = rgdn_att[2](torch.flip(z, dims=[1]))
        pred = rgdn_att[4](xb) + rgdn_att[3](torch.cat([yf, torch.flip(ybw, dims=[1])], dim=-1))
        loss = F.mse_loss(pred, yb)
        opt_a.zero_grad(); loss.backward(); opt_a.step()
    rgdn_att.eval()

    # Live DDIM evaluation on held-out captions: ZeroSkip-FFN, AsymEP-FFN, ZeroSkip-Attn1, R-GDN-4D-Attn1!
    def _eval_unet_arm(hook_fn, hook_mod, label: str) -> Dict[str, Any]:
        lcs, psnrs = [], []
        for i, hc_u in enumerate(hc_te_l):
            l_c, im_c = _denoise_from_cond(hc_u, i, unet_hook=hook_fn, hook_mod=hook_mod)
            lcs.append(float(F.cosine_similarity(l_c.reshape(1, -1), ref_lats[i].reshape(1, -1)).item()))
            psnrs.append(psnr_db(im_c, ref_imgs[i]))
        r = {"latent_cos": round(sum(lcs) / len(lcs), 4), "rgb_psnr_db": round(sum(psnrs) / len(psnrs), 2)}
        print(f"  [ImageGen B2 {label:28s}] latent_cos={r['latent_cos']:.4f} | RGB PSNR={r['rgb_psnr_db']:.2f} dB", flush=True)
        return r

    # Pre-capture input x for hooks
    cap_ff_in = {}
    h_ff_pre = ff_mod.register_forward_pre_hook(lambda _m, a: cap_ff_in.__setitem__("x", a[0]))
    def _asymep_ff_hook(_m, _a, out):
        xi = cap_ff_in["x"]
        B_s, T_s, D_s = xi.shape
        xn = (xi.reshape(-1, D_s).float().cpu() - fx_mu) / fx_sd
        zx = xn @ U_u.T
        with torch.no_grad():
            ss, _, _ = bk_u.solve_free(zx, max_iter=15, tol=1e-3)
            zy = a_u * ss + b_u * zx
            yn = zy @ U_u
            yp = yn * fy_sd + fy_mu
        return yp.view(B_s, T_s, D_s).to(out.device, out.dtype)

    cap_a1_in = {}
    h_a1_pre = att1_mod.register_forward_pre_hook(
        lambda _m, a, kw: cap_a1_in.__setitem__("x", a[0] if a else kw["hidden_states"]),
        with_kwargs=True,
    )
    def _rgdn_a1_hook(_m, _a, out):
        xi = cap_a1_in["x"].float().cpu()
        with torch.no_grad():
            z = rgdn_att[0](xi)
            yf, _ = rgdn_att[1](z)
            ybw, _ = rgdn_att[2](torch.flip(z, dims=[1]))
            yp = rgdn_att[4](xi) + rgdn_att[3](torch.cat([yf, torch.flip(ybw, dims=[1])], dim=-1))
        return yp.to(out.device, out.dtype)

    try:
        r_zff = _eval_unet_arm(lambda _m, _a, o: torch.zeros_like(o), ff_mod, "zero_skip_midblock_FFN")
        r_epff = _eval_unet_arm(_asymep_ff_hook, ff_mod, "AsymEP_phase_rot_midblock_FFN")
        r_za1 = _eval_unet_arm(lambda _m, _a, o: torch.zeros_like(o), att1_mod, "zero_skip_midblock_attn1")
        r_rga1 = _eval_unet_arm(_rgdn_a1_hook, att1_mod, "RGDN4D_midblock_attn1")
    finally:
        h_ff_pre.remove(); h_a1_pre.remove()

    del pipe, mod_q
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    return {
        "model": "segmind/tiny-sd (10-step DDIM, 256x256)",
        "unet_midblock_dim": D_u,
        "B1_qwen35_to_clip_crossmodal_conditioning": b1_res,
        "B2_unet_midblock_oscillator_replacement": {
            "zero_skip_midblock_FFN": r_zff,
            "AsymEP_phase_rot_midblock_FFN": r_epff,
            "zero_skip_midblock_attn1": r_za1,
            "RGDN4D_midblock_attn1": r_rga1,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Vision & Image Generation Universality Suite")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=str, default="proofs/vision_and_imagegen_universality_receipt.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    part_a = run_part_a_vision(device, seeds=args.seeds)
    part_b = run_part_b_imagegen(device)

    payload: Dict[str, Any] = {
        "schema": "onn.vision_and_imagegen_universality.v1",
        "device": str(device),
        "seeds": args.seeds,
        "PartA_vision_cross_family": part_a,
        "PartB_imagegen_diffusion_unet": part_b,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(raw).hexdigest()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Vision & ImageGen Universality receipt -> {out_path} ({payload['elapsed_sec']}s, sha256={payload['receipt_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
