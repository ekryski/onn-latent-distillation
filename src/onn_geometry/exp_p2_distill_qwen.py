"""
Pathway 2 Offline Latent-Space Distillation & Attribution Controls on Qwen3 / Qwen3.5.

Distills the midpoint SwiGLU MLP (Layer 14 in Qwen3-0.6B; Layer 12 in Qwen3.5-0.8B)
using the residual equilibrium formulation (s* = x_norm + delta_gain * y_norm,
y_hat = (s* - x_norm) / delta_gain) matching Lean Theorem 20a (exact DEQ resolvent),
and splices EVERY arm back into the live frozen LLM to measure end-to-end dPPL & KL:

- Linear-Ridge (exact D x D linear upper bound)
- Frozen-ONN Twin (Paper 1 Control 1: frozen W_real, trained Ridge readout only)
- Retrained Uncoupled W_offdiag=0 (Paper 1 Control 3a)
- Centered AsymEP Dense Stuart-Landau (Target backprop-free algorithm + Step-10 guard)
- Zeroed-at-Test Uncoupled (Paper 1 Control 3b)
- Exact IFT Adjoint Oracle (verifies AsymEP matches exact IFT)
- 80%-Sparse Modular vs Randomized Twin (Paper 1 Control 4)
- Pathway 3 Resolvent Warm-Start (Theorem 20a Step-0 + AsymEP calibration vs Random Init!)
- 4-Way Input-Injection Ablation (additive, phase_rot, freq_mod, input_gated)

Usage:
    .venv/bin/python -m onn_geometry.exp_p2_distill_qwen --model Qwen/Qwen3-0.6B --out proofs/qwen3_0.6b_p2_receipt.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .exp_p1_p3_qwen3 import build_prose_batches, eval_lm_loss_and_kl, get_decoder_layers
from .procrustes import centered_cosine, linear_cka
from .stuart_landau import InjectionMode, RealWidelyLinearStuartLandau
from .swiglu_resolvent import fold_swiglu_ridge, resolvent_invert


def _eval_pred_metrics(Y_pred: torch.Tensor, Y_true: torch.Tensor, ss_tot: float) -> Dict[str, float]:
    ss_res = (Y_true - Y_pred).pow(2).sum().item()
    return {
        "r2_test": round(1.0 - ss_res / ss_tot, 4),
        "centered_cos": round(centered_cosine(Y_pred, Y_true), 4),
        "linear_cka": round(linear_cka(Y_pred[:512], Y_true[:512]), 4),
    }


def _train_asymep_arm(
    bank: RealWidelyLinearStuartLandau,
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_te: torch.Tensor,
    Y_te: torch.Tensor,
    delta_gain: float = 0.5,
    steps: int = 80,
    batch_size: int = 128,
    lr: float = 4e-3,
    grad_mode: str = "centered_asymep",
    seed: int = 0,
    freeze_W: bool = False,
) -> Dict[str, Any]:
    """Train Stuart-Landau bank with backprop-free AsymEP (or IFT oracle) + AdamW."""
    torch.manual_seed(seed)
    device = X_tr.device
    ss_tot = (Y_te - Y_te.mean(dim=0, keepdim=True)).pow(2).sum().item() + 1e-12

    if freeze_W:
        # Frozen-ONN Twin: compute fixed equilibrium features, fit closed-form Ridge readout P_out
        with torch.no_grad():
            S_tr, _, it_tr = bank.solve_free(X_tr, max_iter=35, tol=1e-5)
            S_te, res_te, _ = bank.solve_free(X_te, max_iter=35, tol=1e-5)
            P_out, _ = fold_swiglu_ridge(S_tr, Y_tr, ridge_lam=2.0)
            Y_pred = S_te @ P_out.T
            m = _eval_pred_metrics(Y_pred, Y_te, ss_tot)
            return {
                **m,
                "deq_converged_pct": 100.0 if res_te < 1e-4 else 0.0,
                "mean_deq_iters": float(it_tr),
                "step10_dead_tensors": 0,
                "step10_all_finite": True,
                "P_out": P_out,
            }

    # Target equilibrium state: s* = X + delta_gain * Y  =>  Y_hat = (s* - X) / delta_gain
    Y_res_tr = X_tr + delta_gain * Y_tr

    m_W = torch.zeros_like(bank.W_real)
    v_W = torch.zeros_like(bank.W_real)
    m_mu = torch.zeros_like(bank.mu)
    v_mu = torch.zeros_like(bank.mu)
    beta1, beta2, eps, wd = 0.9, 0.999, 1e-8, 1e-4

    step10_dead = 0
    step10_finite = True
    conv_ok = 0
    conv_tot = 0
    iters_sum = 0
    loss_hist: List[float] = []

    N_tr = X_tr.shape[0]
    for step in range(1, steps + 1):
        idx = torch.randint(0, N_tr, (min(batch_size, N_tr),), device=device)
        xb, y_res_b = X_tr[idx], Y_res_tr[idx]

        s_star, res, iters = bank.solve_free(xb, max_iter=30, tol=1e-5)
        conv_tot += 1
        conv_ok += int(res < 1e-4)
        iters_sum += iters

        err = s_star - y_res_b
        loss = 0.5 * err.pow(2).sum(dim=-1).mean().item() / (delta_gain ** 2)
        if step in (1, 10, 25, 50, steps):
            loss_hist.append(round(loss, 4))

        grads, _, _ = bank.compute_asymep_grads(
            s_star, xb, err, beta_nudge=2e-3, mode=grad_mode, tol=1e-5  # type: ignore[arg-type]
        )
        gW = grads["W_real"]
        gmu = grads["mu"]

        if step == 10:
            if not (torch.isfinite(gW).all() and torch.isfinite(gmu).all()):
                step10_finite = False
            if gW.abs().max().item() == 0.0:
                step10_dead += 1
            if gmu.abs().max().item() == 0.0:
                step10_dead += 1

        with torch.no_grad():
            if not (torch.isfinite(gW).all() and torch.isfinite(gmu).all()):
                continue
            m_W.mul_(beta1).add_(gW, alpha=1.0 - beta1)
            v_W.mul_(beta2).addcmul_(gW, gW, value=1.0 - beta2)
            m_hat = m_W / (1.0 - beta1 ** step)
            v_hat = v_W / (1.0 - beta2 ** step)
            bank.W_real.mul_(1.0 - lr * wd).addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
            bank.W_real.mul_(bank.coupling_mask)

            m_mu.mul_(beta1).add_(gmu, alpha=1.0 - beta1)
            v_mu.mul_(beta2).addcmul_(gmu, gmu, value=1.0 - beta2)
            mm_hat = m_mu / (1.0 - beta1 ** step)
            vm_hat = v_mu / (1.0 - beta2 ** step)
            bank.mu.addcdiv_(mm_hat, vm_hat.sqrt().add_(eps), value=-lr)
            bank.mu.clamp_(-1.5, 0.25)

            if step % 10 == 0:
                sym_ln = bank.estimate_sym_log_norm(n_power_iters=6)
                max_allowed = 0.85
                if sym_ln > max_allowed:
                    bank.W_real.mul_(max_allowed / (sym_ln + 1e-8))

    with torch.no_grad():
        S_te, _, _ = bank.solve_free(X_te, max_iter=35, tol=1e-5)
        Y_pred = (S_te - X_te) / delta_gain
        m = _eval_pred_metrics(Y_pred, Y_te, ss_tot)

    return {
        **m,
        "deq_converged_pct": round(100.0 * conv_ok / max(1, conv_tot), 2),
        "mean_deq_iters": round(iters_sum / max(1, conv_tot), 2),
        "step10_dead_tensors": step10_dead,
        "step10_all_finite": step10_finite,
        "loss_checkpoints": loss_hist,
        "P_out": None,
    }


@torch.no_grad()
def _eval_spliced_bank(
    model,
    mlp,
    bank: RealWidelyLinearStuartLandau,
    x_scale: torch.Tensor,
    y_scale: torch.Tensor,
    delta_gain: float,
    P_out: Optional[torch.Tensor],
    eval_batches: List[torch.Tensor],
    base_ppl: float,
    base_lps: List[torch.Tensor],
    device: torch.device,
) -> Dict[str, float]:
    def _hook(_m, args, _out):
        x = args[0]
        xf = x.float() / x_scale
        s_star, _, _ = bank.solve_free(xf, max_iter=30, tol=1e-4)
        if P_out is not None:
            y_norm = s_star @ P_out.T
        else:
            y_norm = (s_star - xf) / delta_gain
        y_hat = y_norm * y_scale
        out = _out.clone()
        if out.shape[1] > 4:
            out[:, 4:, :] = y_hat[:, 4:, :].to(out.dtype)
        return out

    h = mlp.register_forward_hook(_hook)
    ppl, kl, _ = eval_lm_loss_and_kl(model, eval_batches, device, base_lps)
    h.remove()
    return {"ppl": round(ppl, 4), "delta_ppl": round(ppl - base_ppl, 4), "kl": round(kl, 5)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pathway 2 AsymEP distillation & controls on Qwen.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--suites-dir", type=str, default="eval/suites")
    parser.add_argument("--out", type=str, default="proofs/qwen3_0.6b_p2_receipt.json")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading {args.model} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if device.type == "mps" else torch.float32
    )
    model.to(device)
    model.eval()

    layers = get_decoder_layers(model)
    mid_layer = len(layers) // 2
    mlp = layers[mid_layer].mlp
    D = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    N = D // 2
    delta_gain = 0.5

    batches = build_prose_batches(tokenizer, pathlib.Path(args.suites_dir), max_seqs=24, seq_len=128)
    tr_batches, te_batches = batches[:16], batches[16:24]

    base_ppl, _, base_lps = eval_lm_loss_and_kl(model, te_batches, device, None)
    print(f"Layer {mid_layer} | Base eval PPL: {base_ppl:.4f}")

    X_tr_l, Y_tr_l, X_te_l, Y_te_l = [], [], [], []
    split_flag = {"s": "tr"}

    def _cap(_m, args, out):
        x = args[0][:, 4:, :].reshape(-1, D).float()
        y = out[:, 4:, :].reshape(-1, D).float()
        if split_flag["s"] == "tr":
            X_tr_l.append(x)
            Y_tr_l.append(y)
        else:
            X_te_l.append(x)
            Y_te_l.append(y)

    with torch.no_grad():
        hc = mlp.register_forward_hook(_cap)
        for inp in tr_batches:
            model(input_ids=inp.to(device), use_cache=False)
        split_flag["s"] = "te"
        for inp in te_batches:
            model(input_ids=inp.to(device), use_cache=False)
        hc.remove()

        X_tr_raw = torch.cat(X_tr_l, dim=0)
        Y_tr_raw = torch.cat(Y_tr_l, dim=0)
        X_te_raw = torch.cat(X_te_l, dim=0)
        Y_te_raw = torch.cat(Y_te_l, dim=0)

        # Exact invertible per-channel RMS standardization (Fix F4: tames 50x massive activations)
        x_scale = X_tr_raw.pow(2).mean(dim=0, keepdim=True).sqrt().clamp_min(1e-3) * 2.0
        y_scale = Y_tr_raw.pow(2).mean(dim=0, keepdim=True).sqrt().clamp_min(1e-3) * 2.0
        X_tr, Y_tr = X_tr_raw / x_scale, Y_tr_raw / y_scale
        X_te, Y_te = X_te_raw / x_scale, Y_te_raw / y_scale

    ss_tot = (Y_te - Y_te.mean(dim=0, keepdim=True)).pow(2).sum().item() + 1e-12
    results: Dict[str, Any] = {}

    # 0. Zero-Delta Skip-MLP Lower Control
    def _skip_hook(_m, args, _out):
        out = _out.clone()
        if out.shape[1] > 4:
            out[:, 4:, :] = 0.0
        return out

    hs = mlp.register_forward_hook(_skip_hook)
    ppl_skip, kl_skip, _ = eval_lm_loss_and_kl(model, te_batches, device, base_lps)
    hs.remove()
    results["zero_delta_skip_mlp"] = {
        "r2_test": 0.0,
        "spliced": {"ppl": round(ppl_skip, 4), "delta_ppl": round(ppl_skip - base_ppl, 4), "kl": round(kl_skip, 5)},
    }
    print(f"[zero_delta_skip_mlp] dPPL={ppl_skip - base_ppl:+.4f} KL={kl_skip:.5f}")

    # 1. Linear-Ridge Baseline (in exact same per-channel standardized coordinates)
    W_ridge, _ = fold_swiglu_ridge(X_tr, Y_tr, ridge_lam=2.0)
    Y_ridge_te = X_te @ W_ridge.T
    ridge_m = _eval_pred_metrics(Y_ridge_te, Y_te, ss_tot)

    def _ridge_hook(_m, args, _out):
        x = args[0]
        y_hat = ((x.float() / x_scale) @ W_ridge.T) * y_scale
        out = _out.clone()
        if out.shape[1] > 4:
            out[:, 4:, :] = y_hat[:, 4:, :].to(out.dtype)
        return out

    hr = mlp.register_forward_hook(_ridge_hook)
    ppl_r, kl_r, _ = eval_lm_loss_and_kl(model, te_batches, device, base_lps)
    hr.remove()
    results["linear_ridge"] = {
        **ridge_m,
        "spliced": {"ppl": round(ppl_r, 4), "delta_ppl": round(ppl_r - base_ppl, 4), "kl": round(kl_r, 5)},
    }
    print(f"[linear_ridge] R2={ridge_m['r2_test']:.4f} dPPL={ppl_r - base_ppl:+.4f} KL={kl_r:.5f}")

    def run_arm(
        name: str,
        bank: RealWidelyLinearStuartLandau,
        grad_mode: str = "centered_asymep",
        freeze_W: bool = False,
        steps: Optional[int] = None,
    ):
        stats = _train_asymep_arm(
            bank,
            X_tr,
            Y_tr,
            X_te,
            Y_te,
            delta_gain=delta_gain,
            steps=args.steps if steps is None else steps,
            grad_mode=grad_mode,
            seed=args.seed,
            freeze_W=freeze_W,
        )
        P_out = stats.pop("P_out")
        spliced = _eval_spliced_bank(
            model, mlp, bank, x_scale, y_scale, delta_gain, P_out, te_batches, base_ppl, base_lps, device
        )
        stats["spliced"] = spliced
        results[name] = stats
        print(
            f"[{name}] R2={stats['r2_test']:.4f} cos={stats['centered_cos']:.4f} "
            f"dPPL={spliced['delta_ppl']:+.4f} KL={spliced['kl']:.5f} iters={stats['mean_deq_iters']}"
        )
        return bank, P_out

    # 2. Frozen-ONN Twin (Paper 1 Control 1)
    torch.manual_seed(args.seed)
    b_frozen = RealWidelyLinearStuartLandau(
        N=N, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.0, beta_cubic=0.25, init_spectral_scale=0.4
    ).to(device)
    run_arm("frozen_onn_twin", b_frozen, freeze_W=True)

    # 3. Retrained Uncoupled W_offdiag=0 (Paper 1 Control 3a)
    torch.manual_seed(args.seed)
    b_unc = RealWidelyLinearStuartLandau(
        N=N, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.0, beta_cubic=0.25, init_spectral_scale=0.35
    ).to(device)
    b_unc.set_sparsity_mask(mode="uncoupled")
    run_arm("uncoupled_retrained", b_unc)

    # 4. Core Centered AsymEP Dense Stuart-Landau
    torch.manual_seed(args.seed)
    b_dense = RealWidelyLinearStuartLandau(
        N=N, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.0, beta_cubic=0.25, init_spectral_scale=0.35
    ).to(device)
    b_dense, P_dense = run_arm("sl_asymep_dense", b_dense, grad_mode="centered_asymep")

    # 4b. Zeroed-at-Test Uncoupled (Paper 1 Control 3b)
    b_dense_zero = RealWidelyLinearStuartLandau(
        N=N, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.0, beta_cubic=0.25
    ).to(device)
    with torch.no_grad():
        b_dense_zero.W_real.copy_(b_dense.W_real)
        b_dense_zero.mu.copy_(b_dense.mu)
        b_dense_zero.set_sparsity_mask(mode="uncoupled")
        S_te_z, _, _ = b_dense_zero.solve_free(X_te, max_iter=35, tol=1e-5)
        Y_pred_z = (S_te_z - X_te) / delta_gain
        m_z = _eval_pred_metrics(Y_pred_z, Y_te, ss_tot)
    sp_z = _eval_spliced_bank(
        model, mlp, b_dense_zero, x_scale, y_scale, delta_gain, P_dense, te_batches, base_ppl, base_lps, device
    )
    results["sl_asymep_zeroed_at_test"] = {**m_z, "spliced": sp_z}
    print(f"[sl_asymep_zeroed_at_test] R2={m_z['r2_test']:.4f} dPPL={sp_z['delta_ppl']:+.4f} KL={sp_z['kl']:.5f}")

    # 5. Exact IFT Adjoint Oracle (same init as sl_asymep_dense!)
    torch.manual_seed(args.seed)
    b_ift = RealWidelyLinearStuartLandau(
        N=N, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.0, beta_cubic=0.25, init_spectral_scale=0.35
    ).to(device)
    run_arm("sl_ift_oracle", b_ift, grad_mode="exact_adjoint")

    # 6. 80%-Sparse Modular vs Randomized Sparse Twin (Paper 1 Control 4)
    torch.manual_seed(args.seed)
    b_mod = RealWidelyLinearStuartLandau(
        N=N, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.0, beta_cubic=0.25, init_spectral_scale=0.35
    ).to(device)
    b_mod.set_sparsity_mask(density=0.20, mode="modular", n_modules=8, seed=args.seed)
    run_arm("sl_modular_20pct", b_mod)

    torch.manual_seed(args.seed)
    b_rand = RealWidelyLinearStuartLandau(
        N=N, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.0, beta_cubic=0.25, init_spectral_scale=0.35
    ).to(device)
    b_rand.set_sparsity_mask(density=0.20, mode="random", seed=args.seed)
    run_arm("sl_random_20pct", b_rand)

    # 7. Pathway 3 Theorem 20a Resolvent Warm-Start (Step-0 vs Post-AsymEP Calibration!)
    torch.manual_seed(args.seed)
    b_warm = RealWidelyLinearStuartLandau(
        N=N, gamma_leak=1.0, mu_init=0.0, omega_scale=0.0, beta_cubic=0.25, init_spectral_scale=0.0
    ).to(device)
    with torch.no_grad():
        W_deq, res_info = resolvent_invert((delta_gain * W_ridge).cpu(), damping=1e-2)
        b_warm.W_real.copy_(W_deq.to(device))
        sym_ln0 = b_warm.estimate_sym_log_norm(n_power_iters=8)
        if sym_ln0 > 0.80:
            b_warm.W_real.mul_(0.80 / (sym_ln0 + 1e-8))
        S_te_0, _, it_0 = b_warm.solve_free(X_te, max_iter=35, tol=1e-5)
        m_0 = _eval_pred_metrics((S_te_0 - X_te) / delta_gain, Y_te, ss_tot)
    sp_0 = _eval_spliced_bank(
        model, mlp, b_warm, x_scale, y_scale, delta_gain, None, te_batches, base_ppl, base_lps, device
    )
    results["sl_p3_resolvent_step0"] = {**m_0, "mean_deq_iters": float(it_0), "resolvent_stats": res_info, "spliced": sp_0}
    print(f"[sl_p3_resolvent_step0] R2={m_0['r2_test']:.4f} dPPL={sp_0['delta_ppl']:+.4f} KL={sp_0['kl']:.5f}")
    run_arm("sl_p3_resolvent_asymep", b_warm)

    # 8. 4-Way Input-Injection Ablation (Paper 1: additive already above; test phase_rot, freq_mod, input_gated)
    inj_modes: List[InjectionMode] = ["phase_rot", "freq_mod", "input_gated"]
    for inj in inj_modes:
        torch.manual_seed(args.seed)
        b_inj = RealWidelyLinearStuartLandau(
            N=N,
            gamma_leak=1.0,
            mu_init=-0.05,
            omega_scale=0.0,
            beta_cubic=0.25,
            kappa=1.0,
            injection_mode=inj,
            init_spectral_scale=0.35,
        ).to(device)
        run_arm(f"sl_inj_{inj}", b_inj, steps=min(40, args.steps))

    receipt = {
        "schema": "onn.p2.distill.v2",
        "model_id": args.model,
        "layer_distilled": mid_layer,
        "N": N,
        "D": D,
        "delta_gain": delta_gain,
        "steps": args.steps,
        "seed": args.seed,
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 2),
        "base_eval_ppl": round(base_ppl, 4),
        "arms": results,
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"Saved receipt to {out_path} in {receipt['elapsed_sec']}s")


if __name__ == "__main__":
    main()
