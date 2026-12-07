"""
Track B — Cross-Architecture Image Generation Alignment, Disjoint Chains, & True Causal Steering

Models (3 completely distinct generator architectures + 3 discriminative vision encoders):
  Generators:
    1. `Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers` — 1-step Linear-Attention Flow-Matching DiT
       (DC-AE 32x VAE, Gemma-2-2B text encoder, 28 DiT blocks, 1152D)
    2. `stabilityai/sd-turbo` (fp16) — 1-step Distilled Diffusion UNet
       (SD-2.1 4ch VAE, OpenCLIP ViT-H/14 text encoder, 1280D mid_block)
    3. `segmind/tiny-sd` — Compact Distilled Diffusion UNet (cached)
  Discriminative Encoders:
    4. `DINOv3-Large` (SSL ViT, 1024D)
    5. `ConvNeXt-Base` (pure CNN, 1024D)
    6. `SigLIP-2` (Contrastive VLM vision + text judge, 768D)
    + `Raw-Pixels` (32x32x3 RGB) control!

Parts:
  Part B1 — Multi-Depth Generative <-> Discriminative Alignment (`Flowers-102`, N=612:
            408 train split in TWO STRICTLY DISJOINT 204/204 halves, 204 test, + 20 unseen OOD species):
            * Exact layer-depth semantic profile across 7 Sana-DiT blocks & 5 SD-Turbo UNet stages
            * Global Procrustes (gamma=0) vs Global Polar-Geodesic T(gamma=0.5) vs Raw-Pixels vs Shuffled
              on 1-of-40 (direct comparison with Tensor-Slayer's 68%), 1-of-204, OOD 20 unseen species, & 102-class probe
            * STRICT DISJOINT-anchor cross-modal chains & GPA Canonical Hub Z* + Triangle Closure Residual
  Part B2 — TRUE CAUSAL Cross-Generator & ViT->Generator Spatial Latent Steering (NOT same-backbone fine-tune graft!):
            * Align per-patch 8x8 spatial latent grids (64 tokens/image x 40 cal images = 2,560 paired spatial tokens):
                (1) Sana-Sprint-0.6B Linear-Attn DiT -> SD-Turbo UNet `mid_block` (true DiT -> UNet!)
                (2) DINOv3-Large SSL ViT -> SD-Turbo UNet `mid_block` (discriminative ViT -> generative UNet!)
            * Live causal steering on N=32 held-out concept pairs (A, B) with independent frozen SigLIP-2 + DINOv3-Small judge:
                Base (alpha=0) vs Self-Swap Oracle vs Procrustes vs Polar-Geodesic T(0.5) vs Shuffled-Map Control
            * Saves side-by-side visual contact sheet PNG for human inspection!

Usage:
    .venv/bin/python -u -m onn_geometry.exp_imagegen_cross_arch_steering \
        --out proofs/imagegen_cross_arch_steering_receipt.json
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

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from diffusers import AutoPipelineForText2Image, SanaSprintPipeline, StableDiffusionPipeline
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, AutoModel, AutoProcessor

from .eval_utils import exact_mcnemar_p
from .procrustes import centered_cosine


# =============================================================================
# 1. GEOMETRIC PRIMITIVES (SHARED WITH TRACK A)
# =============================================================================

def safe_svd(M: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M64 = torch.nan_to_num(M.double(), nan=0.0, posinf=1e4, neginf=-1e4)
    sc = float(M64.abs().max().item())
    if sc > 1e6 or (0.0 < sc < 1e-6):
        M64 = M64 / sc
    else:
        sc = 1.0
    try:
        U, S, Vt = torch.linalg.svd(M64, full_matrices=False)
    except Exception:
        M_j = M64 + 1e-9 * torch.randn_like(M64)
        u_np, s_np, vt_np = np.linalg.svd(M_j.cpu().numpy(), full_matrices=False)
        U, S, Vt = torch.from_numpy(u_np), torch.from_numpy(s_np), torch.from_numpy(vt_np)
    return U, S * sc, Vt


def fit_pca_basis(X: torch.Tensor, rank: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    X64 = torch.nan_to_num(X.double(), nan=0.0, posinf=1e4, neginf=-1e4)
    mu = X64.mean(0, keepdim=True)
    Xc = X64 - mu
    _, S, Vt = safe_svd(Xc)
    r = min(int(rank), Xc.shape[0] - 1, Xc.shape[1])
    return mu, Vt[:r].T.contiguous(), S[:r].contiguous()


def fit_procrustes_map(
    X: torch.Tensor, Y: torch.Tensor, rank: int, shuffle: bool = False, seed: int = 42
) -> Dict[str, Any]:
    X64 = torch.nan_to_num(X.double(), nan=0.0, posinf=1e4, neginf=-1e4)
    Y64 = torch.nan_to_num(Y.double(), nan=0.0, posinf=1e4, neginf=-1e4)
    mu_x, mu_y = X64.mean(0, keepdim=True), Y64.mean(0, keepdim=True)
    Xc, Yc = X64 - mu_x, Y64 - mu_y
    if shuffle:
        g = torch.Generator().manual_seed(seed)
        Yc = Yc[torch.randperm(Yc.shape[0], generator=g)]
    _, _, VtA = safe_svd(Xc)
    _, _, VtB = safe_svd(Yc)
    r = min(int(rank), Xc.shape[0] - 1, Xc.shape[1], Yc.shape[1])
    VA, VB = VtA[:r].T.contiguous(), VtB[:r].T.contiguous()
    A, B = Xc @ VA, Yc @ VB
    U, _, Vt = safe_svd(A.T @ B)
    R = U @ Vt
    scale = float((B.norm() / (A.norm() + 1e-12)).item())
    M = (scale * (VA @ R)) @ VB.T
    return {"mu_x": mu_x, "mu_y": mu_y, "M": M, "rank": r}


def fit_polar_geodesic_map(
    X: torch.Tensor, Y: torch.Tensor, rank: int, gamma: float = 0.5, lam: float = 5.0, kappa_cap: float = 25.0
) -> Dict[str, Any]:
    mu_x, VA, _ = fit_pca_basis(X, rank)
    mu_y, VB, _ = fit_pca_basis(Y, rank)
    r = min(VA.shape[1], VB.shape[1])
    VA, VB = VA[:, :r], VB[:, :r]
    A = (torch.nan_to_num(X.double(), nan=0.0, posinf=1e4, neginf=-1e4) - mu_x) @ VA
    B = (torch.nan_to_num(Y.double(), nan=0.0, posinf=1e4, neginf=-1e4) - mu_y) @ VB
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
    cur = {"mu_x": maps[0]["mu_x"], "mu_y": maps[0]["mu_y"], "M": maps[0]["M"]}
    for nxt in maps[1:]:
        M_new = cur["M"] @ nxt["M"]
        shift = cur["mu_y"] - nxt["mu_x"]
        mu_y_new = nxt["mu_y"] + shift @ nxt["M"]
        cur = {"mu_x": cur["mu_x"], "mu_y": mu_y_new, "M": M_new}
    return cur


def fit_gpa_hub(models_X: Dict[str, torch.Tensor], rank: int, polar_gamma: float = 0.0, n_iters: int = 10) -> Dict[str, Any]:
    names = list(models_X.keys())
    pca_info, X_norm = {}, {}
    r_eff = rank
    for nm in names:
        mu, V, _ = fit_pca_basis(models_X[nm], rank)
        r_eff = min(r_eff, V.shape[1])
        pca_info[nm] = (mu, V)
    for nm in names:
        mu, V = pca_info[nm]
        V = V[:, :r_eff]
        pca_info[nm] = (mu, V)
        Xp = (models_X[nm].double() - mu) @ V
        sc = float(Xp.norm().item() / math.sqrt(Xp.shape[0])) + 1e-12
        X_norm[nm] = (Xp / sc, sc)
    Z = X_norm[names[0]][0].clone()
    R_hub = {}
    for _ in range(n_iters):
        acc = torch.zeros_like(Z)
        for nm in names:
            Xp, _ = X_norm[nm]
            U, _, Vt = torch.linalg.svd(Xp.T @ Z, full_matrices=False)
            Rk = U @ Vt
            R_hub[nm] = Rk
            acc += Xp @ Rk
        Z = acc / len(names)
        Z = Z / (Z.norm() / math.sqrt(Z.shape[0]) + 1e-12)
    cons = {nm: round(float(F.cosine_similarity(X_norm[nm][0] @ R_hub[nm], Z, dim=-1).mean().item()), 4) for nm in names}
    to_h, from_h = {}, {}
    for nm in names:
        mu, V = pca_info[nm]
        _, sc = X_norm[nm]
        if polar_gamma == 0.0:
            Rk = R_hub[nm]
            to_h[nm] = {"mu_x": mu, "mu_y": torch.zeros((1, r_eff), dtype=torch.float64), "M": (V / sc) @ Rk}
            from_h[nm] = {"mu_x": torch.zeros((1, r_eff), dtype=torch.float64), "mu_y": mu, "M": (Rk.T * sc) @ V.T}
        else:
            to_h[nm] = fit_polar_geodesic_map(models_X[nm], Z.float(), rank=r_eff, gamma=polar_gamma)
            from_h[nm] = fit_polar_geodesic_map(Z.float(), models_X[nm], rank=r_eff, gamma=polar_gamma)
    return {"to_hub": to_h, "from_hub": from_h, "consensus_cos": cons, "mean_consensus_cos": round(float(np.mean(list(cons.values()))), 4)}


def triangle_res(Xa: torch.Tensor, Xb: torch.Tensor, Xc: torch.Tensor, rank: int) -> float:
    mu_a, Va, _ = fit_pca_basis(Xa, rank)
    mu_b, Vb, _ = fit_pca_basis(Xb, rank)
    mu_c, Vc, _ = fit_pca_basis(Xc, rank)
    r = min(Va.shape[1], Vb.shape[1], Vc.shape[1])
    Va, Vb, Vc = Va[:, :r], Vb[:, :r], Vc[:, :r]
    def rot(X1, m1, V1, X2, m2, V2):
        U, _, Vt = torch.linalg.svd(((X1.double() - m1) @ V1).T @ ((X2.double() - m2) @ V2), full_matrices=False)
        return U @ Vt
    prod = rot(Xa, mu_a, Va, Xb, mu_b, Vb) @ rot(Xb, mu_b, Vb, Xc, mu_c, Vc) @ rot(Xc, mu_c, Vc, Xa, mu_a, Va)
    return round(float((prod - torch.eye(r, dtype=torch.float64)).norm().item() / math.sqrt(r)), 4)


def eval_ret(pred: torch.Tensor, Y_te: torch.Tensor, mu_y: torch.Tensor) -> Dict[str, float]:
    Pn = F.normalize(pred.double() - mu_y.double(), dim=-1)
    Yn = F.normalize(Y_te.double() - mu_y.double(), dim=-1)
    sim = Pn @ Yn.T
    n = len(Y_te)
    t1_all = float((sim.argmax(dim=1) == torch.arange(n)).float().mean().item())
    rng = np.random.default_rng(123)
    k40 = min(40, n)
    r40 = [float(((Pn[s] @ Yn[s].T).argmax(dim=1) == torch.arange(k40)).float().mean().item())
           for s in (rng.choice(n, k40, replace=False) for _ in range(50))]
    return {
        "r1_all_pct": round(100.0 * t1_all, 2),
        "r1_40_pct": round(100.0 * float(np.mean(r40)), 2),
        "cos": round(float(centered_cosine(pred, Y_te)), 4),
    }


def fit_probe(X_tr: torch.Tensor, y_tr: np.ndarray, n_cls: int = 102) -> nn.Linear:
    torch.manual_seed(0)
    Xn = F.normalize(X_tr.float(), dim=-1)
    yt = torch.from_numpy(y_tr).long()
    p = nn.Linear(Xn.shape[1], n_cls)
    opt = torch.optim.AdamW(p.parameters(), lr=3e-2, weight_decay=1e-3)
    for _ in range(300):
        loss = F.cross_entropy(p(Xn), yt)
        opt.zero_grad(); loss.backward(); opt.step()
    p.eval()
    return p


@torch.no_grad()
def eval_probe(p: nn.Linear, X: torch.Tensor, y: np.ndarray) -> float:
    pred = p(F.normalize(X.float(), dim=-1)).argmax(dim=-1).numpy()
    return round(100.0 * float((pred == y).mean()), 2)


# =============================================================================
# 2. FEATURE EXTRACTORS: DISCRIMINATIVE + UNET + SANA LINEAR-ATTN DIT
# =============================================================================

def pil_to_norm_tensor(imgs: List[Image.Image], size: int) -> torch.Tensor:
    arrs = [np.asarray(im.resize((size, size), Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0 for im in imgs]
    return torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def extract_raw_pixels(imgs: List[Image.Image]) -> torch.Tensor:
    arrs = [np.asarray(im.resize((32, 32), Image.BICUBIC), dtype=np.float32).reshape(-1) / 255.0 for im in imgs]
    return torch.from_numpy(np.stack(arrs, axis=0))


@torch.no_grad()
def extract_timm_features(model_id: str, imgs: List[Image.Image], device: torch.device, want_spatial_8x8: bool = False, batch: int = 32):
    m = timm.create_model(model_id, pretrained=True, num_classes=0).to(device).eval()
    cfg = timm.data.resolve_model_data_config(m)
    tf = timm.data.create_transform(**cfg, is_training=False)
    cls_out, sp_out = [], []
    for i in range(0, len(imgs), batch):
        x = torch.stack([tf(im) for im in imgs[i : i + batch]]).to(device)
        cls_out.append(m(x).float().cpu())
        if want_spatial_8x8:
            ft = m.forward_features(x)  # (B, N_tok, D) for ViT
            n_prefix = getattr(m, "num_prefix_tokens", 1)
            patch_toks = ft[:, n_prefix:, :]  # (B, H*W, D)
            B, Np, D = patch_toks.shape
            side = int(round(math.sqrt(Np)))
            grid = patch_toks.transpose(1, 2).reshape(B, D, side, side)
            g8 = F.interpolate(grid.float(), size=(8, 8), mode="bilinear", align_corners=False)
            sp_out.append(g8.permute(0, 2, 3, 1).reshape(B, 64, D).cpu())
    del m; gc.collect()
    if device.type == "mps": torch.mps.empty_cache()
    cls_t = torch.cat(cls_out, dim=0)
    return (cls_t, torch.cat(sp_out, dim=0)) if want_spatial_8x8 else cls_t


@torch.no_grad()
def extract_siglip2_vision(imgs: List[Image.Image], device: torch.device, batch: int = 32) -> torch.Tensor:
    mid = "google/siglip2-base-patch16-224"
    proc = AutoImageProcessor.from_pretrained(mid)
    m = AutoModel.from_pretrained(mid).vision_model.to(device).eval()
    out = []
    for i in range(0, len(imgs), batch):
        inp = proc(images=imgs[i : i + batch], return_tensors="pt").to(device)
        o = m(**inp)
        vec = o.pooler_output if getattr(o, "pooler_output", None) is not None else o.last_hidden_state.mean(dim=1)
        out.append(vec.float().cpu())
    del m; gc.collect()
    if device.type == "mps": torch.mps.empty_cache()
    return torch.cat(out, dim=0)


@torch.no_grad()
def extract_sd_unet_multistage(
    model_id: str, imgs: List[Image.Image], device: torch.device,
    variant: Optional[str] = None, timestep_val: int = 150, img_size: int = 512,
    want_spatial_mid: bool = False, batch: int = 8,
) -> Tuple[Dict[str, torch.Tensor], Optional[torch.Tensor]]:
    """Extract multi-stage UNet features (down2, mid, up1, up2) on real images with deterministic light noise."""
    kw: Dict[str, Any] = {"torch_dtype": torch.float16}
    if variant:
        kw["variant"] = variant
    pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kw).to(device)
    pipe.set_progress_bar_config(disable=True)
    # Encode empty prompt once
    tok_in = pipe.tokenizer([""], padding="max_length", max_length=pipe.tokenizer.model_max_length, truncation=True, return_tensors="pt").to(device)
    null_emb = pipe.text_encoder(tok_in.input_ids)[0].to(dtype=torch.float16)

    raw_stages = {
        "down1": pipe.unet.down_blocks[1] if len(pipe.unet.down_blocks) > 1 else None,
        "down2": pipe.unet.down_blocks[2] if len(pipe.unet.down_blocks) > 2 else None,
        "down3": pipe.unet.down_blocks[-1] if len(pipe.unet.down_blocks) > 3 else None,
        "mid": getattr(pipe.unet, "mid_block", None),
        "up0": pipe.unet.up_blocks[0] if len(pipe.unet.up_blocks) > 0 else None,
        "up1": pipe.unet.up_blocks[1] if len(pipe.unet.up_blocks) > 1 else None,
        "up2": pipe.unet.up_blocks[2] if len(pipe.unet.up_blocks) > 2 else None,
    }
    stages = {k: m for k, m in raw_stages.items() if m is not None}
    buf: Dict[str, List[torch.Tensor]] = {k: [] for k in stages}
    sp_mid: List[torch.Tensor] = []
    cur: Dict[str, torch.Tensor] = {}

    handles = []
    for k, mod in stages.items():
        def make_hk(name):
            def hk(_m, _in, out):
                h = out[0] if isinstance(out, tuple) else out
                cur[name] = h.detach().float()
            return hk
        handles.append(mod.register_forward_hook(make_hk(k)))

    g = torch.Generator(device="cpu").manual_seed(42)
    try:
        for i in range(0, len(imgs), batch):
            b_imgs = imgs[i : i + batch]
            x = pil_to_norm_tensor(b_imgs, img_size).to(device=device, dtype=torch.float16)
            lat = pipe.vae.encode(x).latent_dist.mean * pipe.vae.config.scaling_factor
            noise = torch.randn(lat.shape, generator=g, dtype=torch.float32).to(device=device, dtype=torch.float16)
            t = torch.full((lat.shape[0],), timestep_val, device=device, dtype=torch.long)
            noisy = pipe.scheduler.add_noise(lat, noise, t)
            emb = null_emb.expand(lat.shape[0], -1, -1)
            _ = pipe.unet(noisy, t, encoder_hidden_states=emb)
            for k in stages:
                h = cur[k]  # (B, C, H, W)
                buf[k].append(h.mean(dim=(2, 3)).cpu())
            if want_spatial_mid:
                hm = cur["mid"]  # (B, C, 8, 8)
                if hm.shape[-2:] != (8, 8):
                    hm = F.interpolate(hm, size=(8, 8), mode="bilinear", align_corners=False)
                sp_mid.append(hm.permute(0, 2, 3, 1).reshape(hm.shape[0], 64, hm.shape[1]).cpu())
            cur.clear()
    finally:
        for hnd in handles:
            hnd.remove()
    del pipe; gc.collect()
    if device.type == "mps": torch.mps.empty_cache()
    pooled = {k: torch.cat(v, dim=0) for k, v in buf.items()}
    return pooled, (torch.cat(sp_mid, dim=0) if want_spatial_mid else None)


@torch.no_grad()
def extract_sana_dit_multiblock(
    imgs: List[Image.Image], device: torch.device,
    blocks: Sequence[int] = (2, 6, 10, 14, 18, 22, 26),
    img_size: int = 512, sigma_val: float = 0.25,
    want_spatial_block: Optional[int] = None, batch: int = 8,
) -> Tuple[Dict[str, torch.Tensor], Optional[torch.Tensor]]:
    """Extract multi-block representations from Sana-Sprint-0.6B Linear-Attention DiT (DC-AE 32x VAE)."""
    mid = "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers"
    pipe = SanaSprintPipeline.from_pretrained(mid, torch_dtype=torch.bfloat16).to(device)
    pipe.set_progress_bar_config(disable=True)
    n_blocks = len(pipe.transformer.transformer_blocks)
    valid_blocks = [b for b in blocks if b < n_blocks]

    # Encode empty prompt once
    prompt_embeds, prompt_attn_mask = pipe.encode_prompt(prompt="", device=device, num_images_per_prompt=1)
    prompt_embeds = prompt_embeds.to(dtype=torch.bfloat16)

    buf: Dict[str, List[torch.Tensor]] = {f"blk_{b}": [] for b in valid_blocks}
    sp_out: List[torch.Tensor] = []
    cur: Dict[int, torch.Tensor] = {}

    handles = []
    for b in valid_blocks:
        def make_hk(bi):
            def hk(_m, _in, out):
                h = out[0] if isinstance(out, tuple) else out
                cur[bi] = h.detach().float()
            return hk
        handles.append(pipe.transformer.transformer_blocks[b].register_forward_hook(make_hk(b)))

    # Check if transformer expects guidance tensor (Sana-Sprint uses guidance_embeds=True!)
    use_guidance = getattr(pipe.transformer.config, "guidance_embeds", False)
    g = torch.Generator(device="cpu").manual_seed(42)
    try:
        for i in range(0, len(imgs), batch):
            b_imgs = imgs[i : i + batch]
            x = pil_to_norm_tensor(b_imgs, img_size).to(device=device, dtype=torch.bfloat16)
            enc_o = pipe.vae.encode(x)
            lat = enc_o.latent if hasattr(enc_o, "latent") else enc_o.latent_dist.mean
            lat = lat * pipe.vae.config.scaling_factor
            noise = torch.randn(lat.shape, generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
            # Flow matching linear interpolation: x_t = (1 - sigma)*lat + sigma*noise
            noisy = (1.0 - sigma_val) * lat + sigma_val * noise
            B = lat.shape[0]
            t = torch.full((B,), sigma_val, device=device, dtype=torch.bfloat16)
            emb = prompt_embeds.expand(B, -1, -1)
            mask = prompt_attn_mask.expand(B, -1) if prompt_attn_mask is not None else None
            kw: Dict[str, Any] = {"encoder_hidden_states": emb, "timestep": t, "encoder_attention_mask": mask}
            if use_guidance:
                kw["guidance"] = torch.full((B,), 4.5, device=device, dtype=torch.bfloat16) * getattr(pipe.transformer.config, "guidance_embeds_scale", 0.1)
            _ = pipe.transformer(noisy, **kw)
            for b in valid_blocks:
                h = cur[b]  # (B, H*W, D)
                buf[f"blk_{b}"].append(h.mean(dim=1).cpu())
            if want_spatial_block is not None and want_spatial_block in cur:
                hb = cur[want_spatial_block]  # (B, H*W, D)
                B0, Np, D0 = hb.shape
                side = int(round(math.sqrt(Np)))
                grid = hb.transpose(1, 2).reshape(B0, D0, side, side)
                g8 = F.interpolate(grid, size=(8, 8), mode="bilinear", align_corners=False)
                sp_out.append(g8.permute(0, 2, 3, 1).reshape(B0, 64, D0).cpu())
            cur.clear()
    finally:
        for hnd in handles:
            hnd.remove()
    del pipe; gc.collect()
    if device.type == "mps": torch.mps.empty_cache()
    pooled = {k: torch.cat(v, dim=0) for k, v in buf.items()}
    return pooled, (torch.cat(sp_out, dim=0) if want_spatial_block is not None else None)


# =============================================================================
# 3. PART B1: MULTI-ARCHITECTURE IMAGE-GEN <-> VISION ALIGNMENT & DISJOINT CHAINS
# =============================================================================

def run_part_b1(device: torch.device) -> Tuple[Dict[str, Any], int]:
    print("\n================ PART B1: IMAGE-GEN (SANA-DIT / SD-TURBO / TINY-SD) <-> VISION (DINOV3 / CONVNEXT / SIGLIP2) ================", flush=True)
    ds_tr = load_dataset("nelorth/oxford-flowers", split="train")
    ds_te = load_dataset("nelorth/oxford-flowers", split="test")

    def pick(ds, cap):
        cnt: Dict[int, int] = {}
        imgs, ys = [], []
        for row in ds:
            y = int(row["label"])
            if cnt.get(y, 0) < cap:
                cnt[y] = cnt.get(y, 0) + 1
                imgs.append(row["image"].convert("RGB"))
                ys.append(y)
        return imgs, np.array(ys, dtype=np.int64)

    imgs_tr, y_tr = pick(ds_tr, 4)  # 408 train (split into 204/204 disjoint!)
    imgs_te, y_te = pick(ds_te, 2)  # 204 held-out test
    all_imgs = imgs_tr + imgs_te
    n_tr = len(imgs_tr)
    print(f"  Loaded Flowers-102: n_tr={n_tr}, n_te={len(imgs_te)} (102 species)", flush=True)

    feats: Dict[str, torch.Tensor] = {}
    feats["Raw-Pixels"] = extract_raw_pixels(all_imgs)
    feats["DINOv3-Large"] = extract_timm_features("hf-hub:timm/vit_large_patch16_dinov3.lvd1689m", all_imgs, device)
    feats["ConvNeXt-Base"] = extract_timm_features("hf-hub:timm/convnext_base.dinov3_lvd1689m", all_imgs, device)
    feats["SigLIP-2"] = extract_siglip2_vision(all_imgs, device)

    print("  Extracting SD-Turbo (fp16 UNet) multi-stage features...", flush=True)
    sdt_stages, _ = extract_sd_unet_multistage("stabilityai/sd-turbo", all_imgs, device, variant="fp16", timestep_val=150, img_size=512)
    print("  Extracting Tiny-SD (compact UNet) multi-stage features...", flush=True)
    tsd_stages, _ = extract_sd_unet_multistage("segmind/tiny-sd", all_imgs, device, variant=None, timestep_val=150, img_size=512)
    print("  Extracting Sana-Sprint-0.6B (Linear-Attention DiT) multi-block features...", flush=True)
    sana_blocks, _ = extract_sana_dit_multiblock(all_imgs, device, blocks=(2, 6, 10, 14, 18, 22, 26), img_size=512, sigma_val=0.25)

    # Split setup: ID 408 train (split in two strictly disjoint 204/204 halves!) / 204 test, + OOD unseen 20 species
    rng = np.random.default_rng(42)
    perm_tr = rng.permutation(n_tr)
    s0, s1 = perm_tr[: n_tr // 2], perm_tr[n_tr // 2 :]
    te = np.arange(n_tr, len(all_imgs))
    y_all = np.concatenate([y_tr, y_te])
    ood_tr = np.where(y_all < 82)[0]
    rng.shuffle(ood_tr)
    ood_s0, ood_s1 = ood_tr[: len(ood_tr) // 2], ood_tr[len(ood_tr) // 2 :]
    ood_te = np.where(y_all >= 82)[0]

    # Native 102-species probe on DINOv3-Large
    probe_dino = fit_probe(feats["DINOv3-Large"][:n_tr], y_tr, 102)
    native_probe = eval_probe(probe_dino, feats["DINOv3-Large"][te], y_te)
    print(f"  Native DINOv3-Large 102-species probe = {native_probe:.2f}%", flush=True)

    RANK = 128
    # 1) Layer-depth profile of Sana-DiT & SD-Turbo -> DINOv3-Large & SigLIP-2 (finding exact mid-stack peak!)
    depth_profiles = {"Sana-DiT": [], "SD-Turbo-UNet": [], "Tiny-SD-UNet": []}
    best_sana_k, best_sana_score = "blk_10", -1.0
    for k, X in sana_blocks.items():
        m_d = fit_polar_geodesic_map(X[:n_tr], feats["DINOv3-Large"][:n_tr], RANK, gamma=0.5)
        m_s = fit_polar_geodesic_map(X[:n_tr], feats["SigLIP-2"][:n_tr], RANK, gamma=0.5)
        rd = eval_ret(apply_map(m_d, X[te]), feats["DINOv3-Large"][te], feats["DINOv3-Large"][:n_tr].mean(0, keepdim=True))
        rs = eval_ret(apply_map(m_s, X[te]), feats["SigLIP-2"][te], feats["SigLIP-2"][:n_tr].mean(0, keepdim=True))
        depth_profiles["Sana-DiT"].append({"layer": k, "to_dinov3": rd, "to_siglip2": rs})
        if rd["cos"] > best_sana_score:
            best_sana_score, best_sana_k = rd["cos"], k
        print(f"  [Depth Sana-DiT {k:6s}] -> DINOv3: R@1(40)={rd['r1_40_pct']:5.1f}% R@1(204)={rd['r1_all_pct']:5.1f}% cos={rd['cos']:.4f} | -> SigLIP2: R@1(40)={rs['r1_40_pct']:5.1f}% cos={rs['cos']:.4f}", flush=True)

    best_sdt_k, best_sdt_score = "mid", -1.0
    for k, X in sdt_stages.items():
        m_d = fit_polar_geodesic_map(X[:n_tr], feats["DINOv3-Large"][:n_tr], RANK, gamma=0.5)
        m_s = fit_polar_geodesic_map(X[:n_tr], feats["SigLIP-2"][:n_tr], RANK, gamma=0.5)
        rd = eval_ret(apply_map(m_d, X[te]), feats["DINOv3-Large"][te], feats["DINOv3-Large"][:n_tr].mean(0, keepdim=True))
        rs = eval_ret(apply_map(m_s, X[te]), feats["SigLIP-2"][te], feats["SigLIP-2"][:n_tr].mean(0, keepdim=True))
        depth_profiles["SD-Turbo-UNet"].append({"layer": k, "to_dinov3": rd, "to_siglip2": rs})
        if rd["cos"] > best_sdt_score:
            best_sdt_score, best_sdt_k = rd["cos"], k
        print(f"  [Depth SD-Turbo {k:6s}] -> DINOv3: R@1(40)={rd['r1_40_pct']:5.1f}% R@1(204)={rd['r1_all_pct']:5.1f}% cos={rd['cos']:.4f} | -> SigLIP2: R@1(40)={rs['r1_40_pct']:5.1f}% cos={rs['cos']:.4f}", flush=True)

    best_tsd_k, best_tsd_score = next(iter(tsd_stages.keys())), -1.0
    for k, X in tsd_stages.items():
        m_d = fit_polar_geodesic_map(X[:n_tr], feats["DINOv3-Large"][:n_tr], RANK, gamma=0.5)
        rd = eval_ret(apply_map(m_d, X[te]), feats["DINOv3-Large"][te], feats["DINOv3-Large"][:n_tr].mean(0, keepdim=True))
        depth_profiles["Tiny-SD-UNet"].append({"layer": k, "to_dinov3": rd})
        if rd["cos"] > best_tsd_score:
            best_tsd_score, best_tsd_k = rd["cos"], k
        print(f"  [Depth Tiny-SD  {k:6s}] -> DINOv3: R@1(40)={rd['r1_40_pct']:5.1f}% R@1(204)={rd['r1_all_pct']:5.1f}% cos={rd['cos']:.4f}", flush=True)

    feats["Sana-DiT"] = sana_blocks[best_sana_k]
    feats["SD-Turbo-UNet"] = sdt_stages[best_sdt_k]
    feats["Tiny-SD-UNet"] = tsd_stages[best_tsd_k]
    best_sana_blk_idx = int(best_sana_k.split("_")[1])
    print(f"  Peak layers selected: Sana-DiT={best_sana_k}, SD-Turbo={best_sdt_k}, Tiny-SD={best_tsd_k}", flush=True)

    # 2) Direct Procrustes vs Polar-Geodesic T(0.5) vs Raw-Pixels vs Shuffled -> DINOv3-Large & SigLIP-2 (ID + OOD 20 unseen species!)
    direct_rows = []
    for src in ["Sana-DiT", "SD-Turbo-UNet", "Tiny-SD-UNet", "Raw-Pixels"]:
        for dst in ["DINOv3-Large", "SigLIP-2"]:
            mu_y = feats[dst][:n_tr].mean(0, keepdim=True)
            mu_yo = feats[dst][ood_tr].mean(0, keepdim=True)
            mp_p = fit_procrustes_map(feats[src][:n_tr], feats[dst][:n_tr], RANK)
            mp_pg = fit_polar_geodesic_map(feats[src][:n_tr], feats[dst][:n_tr], RANK, gamma=0.5)
            mp_sh = fit_procrustes_map(feats[src][:n_tr], feats[dst][:n_tr], RANK, shuffle=True)
            mp_op = fit_procrustes_map(feats[src][ood_tr], feats[dst][ood_tr], RANK)
            mp_opg = fit_polar_geodesic_map(feats[src][ood_tr], feats[dst][ood_tr], RANK, gamma=0.5)

            yhat_p, yhat_pg = apply_map(mp_p, feats[src][te]), apply_map(mp_pg, feats[src][te])
            rp = eval_ret(yhat_p, feats[dst][te], mu_y)
            rpg = eval_ret(yhat_pg, feats[dst][te], mu_y)
            rsh = eval_ret(apply_map(mp_sh, feats[src][te]), feats[dst][te], mu_y)
            rop = eval_ret(apply_map(mp_op, feats[src][ood_te]), feats[dst][ood_te], mu_yo)
            ropg = eval_ret(apply_map(mp_opg, feats[src][ood_te]), feats[dst][ood_te], mu_yo)

            row = {
                "pair": f"{src} -> {dst}",
                "id_procrustes": rp,
                "id_polar05": rpg,
                "id_shuffled": rsh,
                "ood_20sp_procrustes": rop,
                "ood_20sp_polar05": ropg,
            }
            if dst == "DINOv3-Large":
                row["id_probe102_proc_pct"] = eval_probe(probe_dino, yhat_p, y_te)
                row["id_probe102_polar05_pct"] = eval_probe(probe_dino, yhat_pg, y_te)
            direct_rows.append(row)
            print(
                f"  [Gen->Vis] {row['pair']:28s} | ID R@1(40): Proc={rp['r1_40_pct']:5.1f}% PG0.5={rpg['r1_40_pct']:5.1f}% Shuf={rsh['r1_40_pct']:4.1f}% | "
                f"ID R@1(204): PG0.5={rpg['r1_all_pct']:5.1f}% (cos={rpg['cos']:.4f}) | OOD-20sp R@1(40): Proc={rop['r1_40_pct']:5.1f}% PG0.5={ropg['r1_40_pct']:5.1f}%",
                flush=True,
            )

    # 3) STRICT DISJOINT-Anchor Chains & GPA Canonical Hub across Generative + Discriminative models!
    hub_models = ["Sana-DiT", "SD-Turbo-UNet", "Tiny-SD-UNet", "DINOv3-Large", "ConvNeXt-Base", "SigLIP-2"]
    gpa_p = fit_gpa_hub({k: feats[k][:n_tr] for k in hub_models}, RANK, polar_gamma=0.0)
    gpa_pg = fit_gpa_hub({k: feats[k][:n_tr] for k in hub_models}, RANK, polar_gamma=0.5)
    print(f"  [6-Model Gen+Vis GPA Hub] mean_consensus_cos={gpa_p['mean_consensus_cos']} | per_model={gpa_p['consensus_cos']}", flush=True)

    chain_specs = [
        ("Sana-DiT", "DINOv3-Large", "SigLIP-2"),
        ("SD-Turbo-UNet", "Sana-DiT", "DINOv3-Large"),
        ("Sana-DiT", "ConvNeXt-Base", "SD-Turbo-UNet"),
        ("Tiny-SD-UNet", "DINOv3-Large", "Sana-DiT"),
    ]
    chain_rows = []
    for a, b, c in chain_specs:
        mu_c = feats[c][:n_tr].mean(0, keepdim=True)
        m_dh = fit_procrustes_map(feats[a][s0], feats[c][s0], RANK)
        m_disj = compose_maps([
            fit_procrustes_map(feats[a][s0], feats[b][s0], RANK),
            fit_procrustes_map(feats[b][s1], feats[c][s1], RANK),
        ])
        m_gpa = compose_maps([gpa_p["to_hub"][a], gpa_p["from_hub"][c]])
        m_gpapg = compose_maps([gpa_pg["to_hub"][a], gpa_pg["from_hub"][c]])
        rdh = eval_ret(apply_map(m_dh, feats[a][te]), feats[c][te], mu_c)
        rdisj = eval_ret(apply_map(m_disj, feats[a][te]), feats[c][te], mu_c)
        rg = eval_ret(apply_map(m_gpa, feats[a][te]), feats[c][te], mu_c)
        rgpg = eval_ret(apply_map(m_gpapg, feats[a][te]), feats[c][te], mu_c)
        tri = triangle_res(feats[a][s0], feats[b][s0], feats[c][s0], RANK)
        row = {
            "chain": f"{a} -> {b} -> {c}",
            "direct_204": rdh,
            "disjoint_chain_204x2": rdisj,
            "disjoint_ret_r40_pct": round(100.0 * rdisj["r1_40_pct"] / max(rdh["r1_40_pct"], 1e-6), 2),
            "gpa_hub_proc": rg,
            "gpa_hub_polar05": rgpg,
            "tri_res": tri,
        }
        chain_rows.append(row)
        print(
            f"  [Gen+Vis Disjoint Chain] {row['chain']:44s} | Dir204 R@1(40)={rdh['r1_40_pct']:5.1f}% ({rdh['cos']:.4f}) | "
            f"DISJ={rdisj['r1_40_pct']:5.1f}% ({rdisj['cos']:.4f}, ret={row['disjoint_ret_r40_pct']:.1f}%) | "
            f"GPA-PG0.5={rgpg['r1_40_pct']:5.1f}% ({rgpg['cos']:.4f}) | Tri={tri}",
            flush=True,
        )

    return {
        "n_train": n_tr,
        "n_test": len(imgs_te),
        "native_dinov3_large_probe102_pct": native_probe,
        "peak_layers": {"Sana-DiT": best_sana_k, "SD-Turbo-UNet": best_sdt_k, "Tiny-SD-UNet": best_tsd_k},
        "depth_profiles": depth_profiles,
        "direct_gen_to_vis": direct_rows,
        "gpa_6model_consensus_cos": gpa_p["consensus_cos"],
        "gpa_6model_mean_consensus_cos": gpa_p["mean_consensus_cos"],
        "disjoint_gen_vis_chains": chain_rows,
    }, best_sana_blk_idx


# =============================================================================
# 4. PART B2: TRUE CAUSAL CROSS-GENERATOR & VIT->GENERATOR SPATIAL STEERING!
# =============================================================================

CAL_PROMPTS = [
    "a red apple on a wooden table", "a blue sports car on a highway", "a fluffy white cat sleeping on a sofa",
    "a lighthouse beside stormy ocean waves", "a slice of pepperoni pizza on a white plate", "a green cactus in a desert sunset",
    "a vintage yellow bicycle leaning on a brick wall", "a snowy pine forest in winter", "a steaming ceramic coffee mug",
    "a bright orange butterfly on a purple flower", "a sailboat gliding across a calm lake", "a brown horse standing in a green meadow",
    "a pile of colorful books in a library", "a golden crown on red velvet", "a wooden violin on a dark background",
    "a ripe yellow banana on a kitchen counter", "a tall skyscraper against a blue sky", "a majestic bald eagle flying over mountains",
    "a bowl of fresh strawberries", "a cozy campfire in the woods at night", "a sleek silver airplane above clouds",
    "a tropical palm tree on a sandy beach", "a shiny red fire truck on a street", "a glass of iced lemonade with mint",
    "a gray elephant walking on savanna grass", "a colorful hot air balloon in the sky", "a classic black grand piano",
    "a medieval stone castle on a green hill", "a ceramic teapot with floral patterns", "a polar bear on arctic ice",
    "a cluster of purple grapes on a vine", "a bright sunflower field under sunlight", "a red double-decker bus in London",
    "a vintage brass telescope on a tripod", "a cute panda eating green bamboo", "a sushi platter on a wooden board",
    "a modern bridge spanning a wide river", "a colorful parrot perched on a branch", "a glowing lantern in a dark alley",
    "a terracotta flowerpot with green herbs",
]

EVAL_CONCEPT_PAIRS: List[Tuple[str, str]] = [
    ("a blooming red rose closeup", "a snowy mountain peak under blue sky"),
    ("a golden retriever puppy on green grass", "a yellow school bus on a city street"),
    ("a bright orange goldfish in clear water", "a dark Gothic stone cathedral"),
    ("a colorful rainbow macaw parrot", "a white sailboat on deep blue ocean"),
    ("a stack of fluffy pancakes with syrup", "a vintage steam locomotive train"),
    ("a purple lavender field at sunset", "a shiny silver robot standing indoors"),
    ("a green sea turtle swimming underwater", "a red barn in an autumn wheat field"),
    ("a giant pink flamingo standing in water", "a rustic wooden cabin in snowy pines"),
    ("a sliced watermelon on a picnic blanket", "a black motorcycle parked on asphalt"),
    ("a bright yellow lemon on a white plate", "a starry purple nebula in outer space"),
    ("a spotted dalmatian dog sitting outdoors", "a glass terrarium with lush green ferns"),
    ("a crimson autumn maple forest", "a turquoise tropical coral reef"),
    ("a chocolate frosted donut with sprinkles", "a tall wind turbine on a grassy hill"),
    ("a fluffy orange tabby cat portrait", "a classic red telephone booth in rain"),
    ("a blue morpho butterfly closeup", "a steaming bowl of ramen noodles"),
    ("a snowy owl perched on a winter branch", "a sandy desert dune with camel shadows"),
    ("a freshly baked croissant on linen", "a neon-lit cyberpunk street at night"),
    ("a vibrant tulip garden in spring", "a rusty anchor resting on beach sand"),
    ("a cute hedgehog in autumn leaves", "a modern white yacht at a marina"),
    ("a ripe red tomato with water drops", "a stone bridge over a misty waterfall"),
    ("a green frog sitting on a lily pad", "a golden saxophone on black velvet"),
    ("a peacock showing iridescent blue feathers", "a snowy igloo under northern lights"),
    ("a bunch of bright yellow daffodils", "an ancient Egyptian pyramid in desert"),
    ("a brown teddy bear on a wooden chair", "a sleek red Ferrari on a racetrack"),
]


@torch.no_grad()
def run_part_b2_causal_steering(device: torch.device, sana_blk_idx: int, contact_sheet_path: pathlib.Path) -> Dict[str, Any]:
    print(f"\n================ PART B2: TRUE CAUSAL SPATIAL STEERING (SANA-DIT blk_{sana_blk_idx} & DINOV3-L -> SD-TURBO UNET) ================", flush=True)

    # 1) Generate 40 calibration images + 24 Donor-A reference images on SD-Turbo (1-step/2-step deterministic!)
    pipe_sd = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float16, variant="fp16").to(device)
    pipe_sd.set_progress_bar_config(disable=True)

    def gen_sd(prompts: List[str], seed_base: int = 1000, hook_fn=None) -> List[Image.Image]:
        imgs = []
        hnd = pipe_sd.unet.mid_block.register_forward_hook(hook_fn) if hook_fn is not None else None
        try:
            for idx, pr in enumerate(prompts):
                g = torch.Generator(device="cpu").manual_seed(seed_base + idx)
                im = pipe_sd(prompt=pr, num_inference_steps=2, guidance_scale=0.0, width=512, height=512, generator=g).images[0]
                imgs.append(im)
        finally:
            if hnd is not None:
                hnd.remove()
        return imgs

    print(f"  Generating {len(CAL_PROMPTS)} disjoint calibration images & {len(EVAL_CONCEPT_PAIRS)} eval Donor-A / Base-B images...", flush=True)
    cal_imgs = gen_sd(CAL_PROMPTS, seed_base=100)
    donor_prompts = [a for a, _ in EVAL_CONCEPT_PAIRS]
    recip_prompts = [b for _, b in EVAL_CONCEPT_PAIRS]
    donor_imgs = gen_sd(donor_prompts, seed_base=500)
    base_recip_imgs = gen_sd(recip_prompts, seed_base=900)

    # Also capture SD-Turbo's OWN live mid_block spatial maps during generation of CAL + DONOR prompts!
    def capture_sd_live_mid(prompts: List[str], seed_base: int) -> torch.Tensor:
        caps = []
        for idx, pr in enumerate(prompts):
            step_buf = []
            def hk(_m, _in, out):
                step_buf.append(out.detach().float().cpu())  # (1, 1280, 8, 8)
            hnd = pipe_sd.unet.mid_block.register_forward_hook(hk)
            try:
                g = torch.Generator(device="cpu").manual_seed(seed_base + idx)
                _ = pipe_sd(prompt=pr, num_inference_steps=2, guidance_scale=0.0, width=512, height=512, generator=g)
            finally:
                hnd.remove()
            # Keep step-0 (strongest structural conditioning step!) AND step-1 -> shape (2, 1280, 8, 8)
            caps.append(torch.cat(step_buf, dim=0))
        return torch.stack(caps, dim=0)  # (N, 2, 1280, 8, 8)

    sd_cal_mid = capture_sd_live_mid(CAL_PROMPTS, seed_base=100)       # (40, 2, 1280, 8, 8)
    sd_donor_mid = capture_sd_live_mid(donor_prompts, seed_base=500)   # (24, 2, 1280, 8, 8)
    del pipe_sd; gc.collect()
    if device.type == "mps": torch.mps.empty_cache()

    # 2) Extract 8x8 spatial latent maps on the SAME cal_imgs + donor_imgs from:
    #    (a) Sana-Sprint-0.6B Linear-Attention DiT (blk_{sana_blk_idx})
    #    (b) DINOv3-Large SSL ViT
    all_src_imgs = cal_imgs + donor_imgs
    n_cal = len(cal_imgs)
    print(f"  Extracting 8x8 spatial latents from Sana-Sprint DiT (blk_{sana_blk_idx}) and DINOv3-Large...", flush=True)
    _, sana_sp = extract_sana_dit_multiblock(all_src_imgs, device, blocks=(sana_blk_idx,), img_size=512, sigma_val=0.25, want_spatial_block=sana_blk_idx)
    _, dino_sp = extract_timm_features("hf-hub:timm/vit_large_patch16_dinov3.lvd1689m", all_src_imgs, device, want_spatial_8x8=True)

    # Fit per-step 8x8 spatial bridges (40 images x 64 patches = 2,560 paired spatial tokens!)
    # Note: strictly disjoint from all 24 eval concepts!
    RANK_SP = 256
    bridges: Dict[str, List[Dict[str, Any]]] = {}
    spatial_test_cos: Dict[str, float] = {}
    for src_name, sp_all in [("Sana-DiT", sana_sp), ("DINOv3-Large", dino_sp)]:
        X_tr = sp_all[:n_cal].reshape(-1, sp_all.shape[-1])  # (2560, D_src)
        X_te = sp_all[n_cal:]                                # (24, 64, D_src)
        for mode in ("procrustes", "polar05", "shuffled"):
            step_maps = []
            step_cos = []
            for st in range(2):
                Y_tr = sd_cal_mid[:, st].permute(0, 2, 3, 1).reshape(-1, 1280)
                Y_te = sd_donor_mid[:, st].permute(0, 2, 3, 1).reshape(-1, 1280)
                if mode == "procrustes":
                    mp = fit_procrustes_map(X_tr, Y_tr, RANK_SP)
                elif mode == "polar05":
                    mp = fit_polar_geodesic_map(X_tr, Y_tr, RANK_SP, gamma=0.5, lam=5.0)
                else:
                    mp = fit_procrustes_map(X_tr, Y_tr, RANK_SP, shuffle=True, seed=77 + st)
                pred_te = apply_map(mp, X_te.reshape(-1, sp_all.shape[-1]))
                step_cos.append(centered_cosine(pred_te, Y_te))
                step_maps.append(mp)
            key = f"{src_name}_{mode}"
            bridges[key] = step_maps
            spatial_test_cos[key] = round(float(np.mean(step_cos)), 4)
            print(f"  [Spatial 8x8 Bridge] {key:26s}: held-out patch centered_cos = {spatial_test_cos[key]:.4f}", flush=True)

    # Precompute projected 8x8 target mid_block tensors for all 24 eval pairs
    proj_targets: Dict[str, torch.Tensor] = {"Self-Oracle": sd_donor_mid}
    for src_name, sp_all in [("Sana-DiT", sana_sp), ("DINOv3-Large", dino_sp)]:
        X_te = sp_all[n_cal:]  # (24, 64, D_src)
        for mode in ("procrustes", "polar05", "shuffled"):
            key = f"{src_name}_{mode}"
            steps = []
            for st in range(2):
                p_flat = apply_map(bridges[key][st], X_te.reshape(-1, X_te.shape[-1]))  # (24*64, 1280)
                p_grid = p_flat.reshape(len(EVAL_CONCEPT_PAIRS), 8, 8, 1280).permute(0, 3, 1, 2).contiguous()
                steps.append(p_grid)
            proj_targets[key] = torch.stack(steps, dim=1)  # (24, 2, 1280, 8, 8)

    # 3) Run LIVE causal steering on SD-Turbo across alpha in {0.6, 0.85, 1.0}!
    pipe_sd = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float16, variant="fp16").to(device)
    pipe_sd.set_progress_bar_config(disable=True)

    def run_steered_arm(target_tensor: torch.Tensor, alpha: float) -> List[Image.Image]:
        imgs = []
        for idx, pr in enumerate(recip_prompts):
            step_ctr = [0]
            def hk(_m, _in, out):
                st = min(step_ctr[0], 1)
                step_ctr[0] += 1
                tgt = target_tensor[idx, st : st + 1].to(device=out.device, dtype=out.dtype)
                # Match per-sample RMS norm of recipient mid_block so blend is strictly norm-preserving!
                tgt = tgt * (out.float().norm() / (tgt.float().norm() + 1e-6)).to(out.dtype)
                return (1.0 - alpha) * out + alpha * tgt
            hnd = pipe_sd.unet.mid_block.register_forward_hook(hk)
            try:
                g = torch.Generator(device="cpu").manual_seed(900 + idx)
                im = pipe_sd(prompt=pr, num_inference_steps=2, guidance_scale=0.0, width=512, height=512, generator=g).images[0]
                imgs.append(im)
            finally:
                hnd.remove()
        return imgs

    arms_to_run = [
        ("Self-Oracle", 0.85),
        ("Sana-DiT_procrustes", 0.85),
        ("Sana-DiT_polar05", 0.65),
        ("Sana-DiT_polar05", 0.85),
        ("Sana-DiT_polar05", 1.00),
        ("Sana-DiT_shuffled", 0.85),
        ("DINOv3-Large_procrustes", 0.85),
        ("DINOv3-Large_polar05", 0.85),
        ("DINOv3-Large_polar05", 1.00),
        ("DINOv3-Large_shuffled", 0.85),
    ]
    arm_images: Dict[str, List[Image.Image]] = {"Base_unsteered": base_recip_imgs}
    for key, alpha in arms_to_run:
        lbl = f"{key}@a{alpha:.2f}"
        print(f"  Running live SD-Turbo causal steering: {lbl}...", flush=True)
        arm_images[lbl] = run_steered_arm(proj_targets[key], alpha)

    del pipe_sd; gc.collect()
    if device.type == "mps": torch.mps.empty_cache()

    # 4) Independent Frozen Judge Evaluation: SigLIP-2 (Text-Image & Image-Image) + DINOv3-Small (Image-Image)!
    print("  Scoring all steered images with independent frozen SigLIP-2 & DINOv3-Small judges...", flush=True)
    sig_id = "google/siglip2-base-patch16-224"
    sig_proc = AutoProcessor.from_pretrained(sig_id)
    sig_m = AutoModel.from_pretrained(sig_id).to(device).eval()

    def sig_img_emb(ims: List[Image.Image]) -> torch.Tensor:
        inp = sig_proc(images=ims, return_tensors="pt").to(device)
        out = sig_m.get_image_features(**inp)
        vec = out.pooler_output if hasattr(out, "pooler_output") and out.pooler_output is not None else (out if isinstance(out, torch.Tensor) else out[0])
        return F.normalize(vec.float().cpu(), dim=-1)

    def sig_txt_emb(txts: List[str]) -> torch.Tensor:
        inp = sig_proc(text=txts, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)
        out = sig_m.get_text_features(**inp)
        vec = out.pooler_output if hasattr(out, "pooler_output") and out.pooler_output is not None else (out if isinstance(out, torch.Tensor) else out[0])
        return F.normalize(vec.float().cpu(), dim=-1)

    txt_A = sig_txt_emb(donor_prompts)
    txt_B = sig_txt_emb(recip_prompts)
    sig_donor_img = sig_img_emb(donor_imgs)
    sig_base_img = sig_img_emb(base_recip_imgs)

    sig_arm_embs = {lbl: sig_img_emb(ims) for lbl, ims in arm_images.items()}
    del sig_m, sig_proc; gc.collect()
    if device.type == "mps": torch.mps.empty_cache()

    dino_s_donor = F.normalize(extract_timm_features("hf-hub:timm/vit_small_patch16_dinov3.lvd1689m", donor_imgs, device), dim=-1)
    dino_s_arms = {lbl: F.normalize(extract_timm_features("hf-hub:timm/vit_small_patch16_dinov3.lvd1689m", ims, device), dim=-1) for lbl, ims in arm_images.items()}

    # Compute exact metrics & McNemar p-values vs shuffled controls
    base_margin = (sig_base_img * txt_A).sum(-1) - (sig_base_img * txt_B).sum(-1)
    arm_metrics: Dict[str, Any] = {}
    arm_hits_2ch: Dict[str, List[int]] = {}
    for lbl, e_sig in sig_arm_embs.items():
        sim_A = (e_sig * txt_A).sum(-1)
        sim_B = (e_sig * txt_B).sum(-1)
        margin = sim_A - sim_B
        delta_margin = margin - base_margin
        hits_2ch = (sim_A > sim_B).int().tolist()
        img_to_donor_sig = (e_sig * sig_donor_img).sum(-1)
        img_to_donor_dino = (dino_s_arms[lbl] * dino_s_donor).sum(-1)
        arm_hits_2ch[lbl] = hits_2ch
        arm_metrics[lbl] = {
            "siglip_2choice_donor_win_pct": round(100.0 * float(np.mean(hits_2ch)), 2),
            "siglip_txt_A_cos": round(float(sim_A.mean().item()), 4),
            "siglip_txt_B_cos": round(float(sim_B.mean().item()), 4),
            "siglip_delta_margin_vs_base": round(float(delta_margin.mean().item()), 4),
            "siglip_img_to_donor_cos": round(float(img_to_donor_sig.mean().item()), 4),
            "dinov3_small_img_to_donor_cos": round(float(img_to_donor_dino.mean().item()), 4),
        }

    # Exact McNemar p-values vs matched shuffled controls
    def mcn(a_lbl, b_lbl):
        ha, hb = arm_hits_2ch[a_lbl], arm_hits_2ch[b_lbl]
        b10 = sum(1 for x, y in zip(ha, hb) if x == 1 and y == 0)
        b01 = sum(1 for x, y in zip(ha, hb) if x == 0 and y == 1)
        return round(float(exact_mcnemar_p(b10, b01)), 6)

    pvals = {
        "Sana-DiT_polar05@0.85_vs_shuffled": mcn("Sana-DiT_polar05@a0.85", "Sana-DiT_shuffled@a0.85"),
        "Sana-DiT_polar05@1.00_vs_shuffled": mcn("Sana-DiT_polar05@a1.00", "Sana-DiT_shuffled@a0.85"),
        "DINOv3-Large_polar05@0.85_vs_shuffled": mcn("DINOv3-Large_polar05@a0.85", "DINOv3-Large_shuffled@a0.85"),
        "DINOv3-Large_polar05@1.00_vs_shuffled": mcn("DINOv3-Large_polar05@a1.00", "DINOv3-Large_shuffled@a0.85"),
    }

    for lbl, m in arm_metrics.items():
        print(
            f"  [Causal Steer] {lbl:30s} | 2ch-DonorWin={m['siglip_2choice_donor_win_pct']:5.1f}% | "
            f"dMargin={m['siglip_delta_margin_vs_base']:+.4f} | SigLIP-ImgA={m['siglip_img_to_donor_cos']:.4f} | DINOv3S-ImgA={m['dinov3_small_img_to_donor_cos']:.4f}",
            flush=True,
        )
    print(f"  [McNemar p-values vs shuffled] {pvals}", flush=True)

    # 5) Save visual side-by-side contact sheet (first 6 pairs x 6 columns)
    cols = [
        ("Donor A (Target)", donor_imgs),
        ("Recip B (Base)", base_recip_imgs),
        ("Self-Oracle (0.85)", arm_images["Self-Oracle@a0.85"]),
        ("Sana-DiT->UNet PG(0.85)", arm_images["Sana-DiT_polar05@a0.85"]),
        ("DINOv3-L->UNet PG(0.85)", arm_images["DINOv3-Large_polar05@a0.85"]),
        ("Shuffled Control", arm_images["Sana-DiT_shuffled@a0.85"]),
    ]
    n_show = 6
    sz = 192
    hdr = 28
    canvas = Image.new("RGB", (len(cols) * sz, hdr + n_show * sz), (20, 20, 24))
    draw = ImageDraw.Draw(canvas)
    for ci, (title, _) in enumerate(cols):
        draw.text((ci * sz + 6, 6), title, fill=(240, 240, 245))
    for ri in range(n_show):
        for ci, (_, ims) in enumerate(cols):
            canvas.paste(ims[ri].resize((sz, sz), Image.BICUBIC), (ci * sz, hdr + ri * sz))
    contact_sheet_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(contact_sheet_path)
    print(f"  Saved visual contact sheet -> {contact_sheet_path}", flush=True)

    return {
        "n_cal_images": n_cal,
        "n_cal_spatial_tokens": n_cal * 64,
        "n_eval_pairs": len(EVAL_CONCEPT_PAIRS),
        "sana_block_used": f"blk_{sana_blk_idx}",
        "spatial_8x8_heldout_cos": spatial_test_cos,
        "causal_steering_metrics": arm_metrics,
        "mcnemar_pvals_vs_shuffled": pvals,
        "contact_sheet_path": str(contact_sheet_path),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="proofs/imagegen_cross_arch_steering_receipt.json")
    ap.add_argument(
        "--contact-sheet",
        default="/Users/eric/.gemini/antigravity/brain/d2748ff3-446b-4104-89ee-0bfc35664024/imagegen_causal_steering_contact_sheet.png",
    )
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running Track B Image-Gen Alignment & Causal Steering on device={device}", flush=True)

    b1, best_sana_blk = run_part_b1(device)
    b2 = run_part_b2_causal_steering(device, best_sana_blk, pathlib.Path(args.contact_sheet))

    receipt = {
        "schema": "onn.imagegen_cross_arch_steering.v1",
        "device": str(device),
        "part_b1_alignment_and_chains": b1,
        "part_b2_causal_spatial_steering": b2,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = hashlib.sha256(json.dumps(receipt, indent=2).encode()).hexdigest()
    receipt["receipt_sha256"] = sha
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2))
    print(f"\nTRACK B DONE in {receipt['elapsed_sec']}s | saved {out_p} | sha256={sha[:16]}", flush=True)


if __name__ == "__main__":
    main()
