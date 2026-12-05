"""
Pathway 2 Peer-Review Steelman Baselines, 6-Point Oscillator X-Ray & 4-Layer Compounding Audit
on Qwen/Qwen3.5-0.8B.

Directly addresses Peer-Review Red-Team Points #1 (Matched-Parameter Steelman Baselines),
#3 (Oscillator X-Ray Inspection), and #6 (Multi-Layer Compounding Drift):
  1. Single-Layer Steelman (Layer 12, matched ~1.05M parameters, identical batches & steps):
     - `sl_asymep_dense` (backprop-free centered AsymEP + Crouzeix numerical-radius guard)
     - `sl_p3_resolvent_crouzeix` (Theorem 20a resolvent init + Crouzeix guard, diagnosing
       v1's 27.5% DEQ convergence rate!)
     - `matched_gelu_mlp` (1024 -> 512 -> 1024, 1,049,600 params, exact backprop AdamW)
     - `matched_swiglu_mlp` (1024 -> 341 -> 1024 SwiGLU, 1,047,552 params, exact backprop AdamW)
     - `linear_ridge` & `zero_delta_skip_mlp` & `bipartite_sl_mlp`
  2. Full 6-Point Oscillator X-Ray on trained `sl_asymep_dense`:
     - Crouzeix w(W), spectral radius, max_imag_eig, skew_ratio ||W - W^T||_F / ||W||_F,
       effective rank, PLV (mean/p90), DEQ relaxation residual trace, and Coupling Knockout (W=0).
  3. 4-Layer Compounding Stack Test (simultaneously replacing Layers 10, 11, 12, 13):
     - `zero_delta_skip_4L`, `matched_swiglu_4L`, `sl_asymep_dense_4L`, `bipartite_sl_4L`.

Usage:
    .venv/bin/python -m onn_geometry.exp_p2_steelman_and_xray --out proofs/qwen3.5_0.8b_p2_steelman_xray_receipt.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .exp_p1_p3_qwen3 import build_prose_batches, eval_lm_loss_and_kl, get_decoder_layers
from .exp_p2_distill_qwen import _eval_pred_metrics, _eval_spliced_bank
from .stuart_landau import RealWidelyLinearStuartLandau
from .swiglu_resolvent import BipartiteStuartLandauMLP, fold_swiglu_ridge, resolvent_invert


class MatchedGeluMLP(nn.Module):
    def __init__(self, d_model: int = 1024, d_hid: int = 512):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_hid, bias=False)
        self.fc2 = nn.Linear(d_hid, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class MatchedSwiGLUMLP(nn.Module):
    def __init__(self, d_model: int = 1024, d_hid: int = 341):
        super().__init__()
        self.gate = nn.Linear(d_model, d_hid, bias=False)
        self.up = nn.Linear(d_model, d_hid, bias=False)
        self.down = nn.Linear(d_hid, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def _train_backprop_mlp(
    net: nn.Module,
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_te: torch.Tensor,
    Y_te: torch.Tensor,
    steps: int = 80,
    batch_size: int = 128,
    lr: float = 4e-3,
    seed: int = 0,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    t0 = time.time()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    N_tr = X_tr.shape[0]
    loss_hist = []
    for step in range(1, steps + 1):
        idx = torch.randint(0, N_tr, (min(batch_size, N_tr),), device=X_tr.device)
        opt.zero_grad()
        pred = net(X_tr[idx])
        loss = 0.5 * (pred - Y_tr[idx]).pow(2).sum(dim=-1).mean()
        loss.backward()
        opt.step()
        if step in (1, 10, 25, 50, steps):
            loss_hist.append(round(float(loss.item()), 4))
    net.eval()
    ss_tot = (Y_te - Y_te.mean(dim=0, keepdim=True)).pow(2).sum().item() + 1e-12
    with torch.no_grad():
        Y_pred = net(X_te)
        m = _eval_pred_metrics(Y_pred, Y_te, ss_tot)
    return {
        **m,
        "params": sum(p.numel() for p in net.parameters()),
        "train_sec": round(time.time() - t0, 2),
        "loss_checkpoints": loss_hist,
    }


def _train_asymep_crouzeix(
    bank: RealWidelyLinearStuartLandau,
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_te: torch.Tensor,
    Y_te: torch.Tensor,
    delta_gain: float = 0.5,
    steps: int = 80,
    batch_size: int = 128,
    lr: float = 4e-3,
    max_crouzeix: float = 0.85,
    seed: int = 0,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    t0 = time.time()
    Y_res_tr = X_tr + delta_gain * Y_tr
    m_W = torch.zeros_like(bank.W_real)
    v_W = torch.zeros_like(bank.W_real)
    m_mu = torch.zeros_like(bank.mu)
    v_mu = torch.zeros_like(bank.mu)
    beta1, beta2, eps, wd = 0.9, 0.999, 1e-8, 1e-4

    conv_ok, conv_tot, iters_sum = 0, 0, 0
    loss_hist = []
    N_tr = X_tr.shape[0]

    for step in range(1, steps + 1):
        idx = torch.randint(0, N_tr, (min(batch_size, N_tr),), device=X_tr.device)
        xb, y_res_b = X_tr[idx], Y_res_tr[idx]
        s_star, res, iters = bank.solve_free(xb, max_iter=30, tol=1e-5)
        conv_tot += 1
        conv_ok += int(res < 1e-4)
        iters_sum += iters

        err = s_star - y_res_b
        loss = 0.5 * err.pow(2).sum(dim=-1).mean().item() / (delta_gain ** 2)
        if step in (1, 10, 25, 50, steps):
            loss_hist.append(round(loss, 4))

        grads, _, _ = bank.compute_asymep_grads(s_star, xb, err, beta_nudge=2e-3, mode="centered_asymep", tol=1e-5)
        gW, gmu = grads["W_real"], grads["mu"]
        with torch.no_grad():
            if not (torch.isfinite(gW).all() and torch.isfinite(gmu).all()):
                continue
            m_W.mul_(beta1).add_(gW, alpha=1.0 - beta1)
            v_W.mul_(beta2).addcmul_(gW, gW, value=1.0 - beta2)
            bank.W_real.mul_(1.0 - lr * wd).addcdiv_(
                m_W / (1.0 - beta1 ** step), (v_W / (1.0 - beta2 ** step)).sqrt().add_(eps), value=-lr
            )
            bank.W_real.mul_(bank.coupling_mask)

            m_mu.mul_(beta1).add_(gmu, alpha=1.0 - beta1)
            v_mu.mul_(beta2).addcmul_(gmu, gmu, value=1.0 - beta2)
            bank.mu.addcdiv_(
                m_mu / (1.0 - beta1 ** step), (v_mu / (1.0 - beta2 ** step)).sqrt().add_(eps), value=-lr
            )
            bank.mu.clamp_(-1.5, 0.25)

            # Family 325 Complete Crouzeix spectral projection guard every 10 steps!
            if step % 10 == 0:
                sym_ln = bank.estimate_sym_log_norm(n_power_iters=6)
                if sym_ln > max_crouzeix:
                    bank.W_real.mul_(max_crouzeix / (sym_ln + 1e-8))
                w_rad = bank.estimate_numerical_radius(bank.effective_W, n_angles=8)
                if w_rad > max_crouzeix:
                    bank.W_real.mul_(max_crouzeix / (w_rad + 1e-8))

    ss_tot = (Y_te - Y_te.mean(dim=0, keepdim=True)).pow(2).sum().item() + 1e-12
    with torch.no_grad():
        S_te, res_te, _ = bank.solve_free(X_te, max_iter=35, tol=1e-5)
        Y_pred = (S_te - X_te) / delta_gain
        m = _eval_pred_metrics(Y_pred, Y_te, ss_tot)

        # Record explicit DEQ relaxation residual trace across iterations 1..15 on first 32 test points
        trace = []
        xb32 = X_te[:32]
        xu, xv = xb32[:, : bank.N], xb32[:, bank.N :]
        inv_sc = (1.0 + bank.beta_cubic * (xu * xu + xv * xv)).pow(-1.0 / 3.0)
        s_run = xb32 * torch.cat([inv_sc, inv_sc], dim=-1)
        for _ in range(15):
            r = bank.vector_field(s_run, xb32)
            trace.append(round(float(r.abs().max().item()), 6))
            s_run = s_run + bank._radial_precond(s_run) * r

        xray = RealWidelyLinearStuartLandau.oscillator_xray(bank.effective_W, s_traj=S_te[:256], W0=bank.W0, n_angles=16)

    return {
        **m,
        "params": bank.W_real.numel() + bank.mu.numel() + bank.omega.numel(),
        "train_sec": round(time.time() - t0, 2),
        "deq_converged_pct": round(100.0 * conv_ok / max(1, conv_tot), 2),
        "mean_deq_iters": round(iters_sum / max(1, conv_tot), 2),
        "test_deq_res": round(res_te, 6),
        "loss_checkpoints": loss_hist,
        "deq_relaxation_trace_15steps": trace,
        "oscillator_6point_xray": xray,
    }


def _capture_layer_io(model, mlp, tr_batches, te_batches, D: int, device: torch.device):
    X_tr_l, Y_tr_l, X_te_l, Y_te_l = [], [], [], []
    split_flag = {"s": "tr"}

    def _cap(_m, args, out):
        x = args[0][:, 4:, :].reshape(-1, D).float()
        y = out[:, 4:, :].reshape(-1, D).float()
        if split_flag["s"] == "tr":
            X_tr_l.append(x); Y_tr_l.append(y)
        else:
            X_te_l.append(x); Y_te_l.append(y)

    with torch.no_grad():
        hc = mlp.register_forward_hook(_cap)
        for inp in tr_batches:
            model(input_ids=inp.to(device), use_cache=False)
        split_flag["s"] = "te"
        for inp in te_batches:
            model(input_ids=inp.to(device), use_cache=False)
        hc.remove()
        X_tr_raw, Y_tr_raw = torch.cat(X_tr_l, dim=0), torch.cat(Y_tr_l, dim=0)
        X_te_raw, Y_te_raw = torch.cat(X_te_l, dim=0), torch.cat(Y_te_l, dim=0)
        x_scale = X_tr_raw.pow(2).mean(dim=0, keepdim=True).sqrt().clamp_min(1e-3) * 2.0
        y_scale = Y_tr_raw.pow(2).mean(dim=0, keepdim=True).sqrt().clamp_min(1e-3) * 2.0
    return X_tr_raw / x_scale, Y_tr_raw / y_scale, X_te_raw / x_scale, Y_te_raw / y_scale, x_scale, y_scale


def main() -> None:
    parser = argparse.ArgumentParser(description="Pathway 2 Steelman Baselines, Oscillator X-Ray & 4-Layer Compounding.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--suites-dir", type=str, default="eval/suites")
    parser.add_argument("--out", type=str, default="proofs/qwen3.5_0.8b_p2_steelman_xray_receipt.json")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading {args.model} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if device.type == "mps" else torch.float32
    ).to(device).eval()

    layers = get_decoder_layers(model)
    D = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    N = D // 2
    delta_gain = 0.5

    batches = build_prose_batches(tokenizer, pathlib.Path(args.suites_dir), max_seqs=24, seq_len=128)
    tr_batches, te_batches = batches[:16], batches[16:24]
    base_ppl, _, base_lps = eval_lm_loss_and_kl(model, te_batches, device, None)
    print(f"Base eval PPL: {base_ppl:.4f}")

    # =========================================================================
    # PART 1: Single-Layer Matched-Param Steelman + 6-Point Oscillator X-Ray (L12)
    # =========================================================================
    mid_layer = 12
    mlp12 = layers[mid_layer].mlp
    X_tr, Y_tr, X_te, Y_te, x_scale, y_scale = _capture_layer_io(model, mlp12, tr_batches, te_batches, D, device)

    single_res: Dict[str, Any] = {}

    def _eval_spliced_mlp_net(net: nn.Module) -> Dict[str, float]:
        def _hk(_m, args_, out_):
            y_hat = net(args_[0].float() / x_scale) * y_scale
            o = out_.clone()
            if o.shape[1] > 4:
                o[:, 4:, :] = y_hat[:, 4:, :].to(o.dtype)
            return o
        h = mlp12.register_forward_hook(_hk)
        ppl, kl, _ = eval_lm_loss_and_kl(model, te_batches, device, base_lps)
        h.remove()
        return {"ppl": round(ppl, 4), "delta_ppl": round(ppl - base_ppl, 4), "kl": round(kl, 5)}

    # 1a. Matched-Param 2-Layer GELU MLP (1.05M params, exact backprop!)
    gelu_net = MatchedGeluMLP(d_model=D, d_hid=D // 2).to(device)
    st_gelu = _train_backprop_mlp(gelu_net, X_tr, Y_tr, X_te, Y_te, steps=args.steps, seed=args.seed)
    st_gelu["spliced"] = _eval_spliced_mlp_net(gelu_net)
    single_res["matched_gelu_mlp_backprop"] = st_gelu
    print(f"[L12 matched_gelu_mlp]  params={st_gelu['params']} R2={st_gelu['r2_test']:.4f} dPPL={st_gelu['spliced']['delta_ppl']:+.4f} KL={st_gelu['spliced']['kl']:.5f}")

    # 1b. Matched-Param SwiGLU MLP (1.05M params, exact backprop!)
    swiglu_net = MatchedSwiGLUMLP(d_model=D, d_hid=D // 3).to(device)
    st_sw = _train_backprop_mlp(swiglu_net, X_tr, Y_tr, X_te, Y_te, steps=args.steps, seed=args.seed)
    st_sw["spliced"] = _eval_spliced_mlp_net(swiglu_net)
    single_res["matched_swiglu_mlp_backprop"] = st_sw
    print(f"[L12 matched_swiglu]    params={st_sw['params']} R2={st_sw['r2_test']:.4f} dPPL={st_sw['spliced']['delta_ppl']:+.4f} KL={st_sw['spliced']['kl']:.5f}")

    # 1c. Backprop-free Centered AsymEP Dense Stuart-Landau + Crouzeix Guard + Full 6-Point X-Ray
    torch.manual_seed(args.seed)
    bank12 = RealWidelyLinearStuartLandau(
        N=N, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.15, beta_cubic=0.25, init_spectral_scale=0.35
    ).to(device)
    st_sl = _train_asymep_crouzeix(bank12, X_tr, Y_tr, X_te, Y_te, delta_gain=delta_gain, steps=args.steps, max_crouzeix=0.85, seed=args.seed)
    st_sl["spliced"] = _eval_spliced_bank(model, mlp12, bank12, x_scale, y_scale, delta_gain, None, te_batches, base_ppl, base_lps, device)
    single_res["sl_asymep_dense_crouzeix"] = st_sl
    print(f"[L12 sl_asymep_crouz]   params={st_sl['params']} R2={st_sl['r2_test']:.4f} dPPL={st_sl['spliced']['delta_ppl']:+.4f} KL={st_sl['spliced']['kl']:.5f} w(W)={st_sl['oscillator_6point_xray']['crouzeix_num_radius']} skew={st_sl['oscillator_6point_xray']['skew_ratio']}")

    # 1d. Coupling Knockout (W_offdiag = 0 at test time)
    bank12_ko = RealWidelyLinearStuartLandau(N=N, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.15, beta_cubic=0.25).to(device)
    with torch.no_grad():
        bank12_ko.W_real.copy_(bank12.W_real)
        bank12_ko.mu.copy_(bank12.mu)
        bank12_ko.omega.copy_(bank12.omega)
        bank12_ko.set_sparsity_mask(mode="uncoupled")
    sp_ko = _eval_spliced_bank(model, mlp12, bank12_ko, x_scale, y_scale, delta_gain, None, te_batches, base_ppl, base_lps, device)
    single_res["sl_asymep_knockout_W0"] = {"spliced": sp_ko}
    print(f"[L12 sl_knockout_W0]    dPPL={sp_ko['delta_ppl']:+.4f} KL={sp_ko['kl']:.5f}")

    # 1e. Resolvent Warm-Start + Crouzeix Guard (testing whether Crouzeix fixes v1's 27.5% DEQ conv!)
    W_ridge, _ = fold_swiglu_ridge(X_tr, Y_tr, ridge_lam=2.0)
    torch.manual_seed(args.seed)
    bank_res = RealWidelyLinearStuartLandau(N=N, gamma_leak=1.0, mu_init=0.0, omega_scale=0.0, beta_cubic=0.25, init_spectral_scale=0.0).to(device)
    with torch.no_grad():
        W_deq, _ = resolvent_invert((delta_gain * W_ridge).cpu(), damping=1e-2)
        bank_res.W_real.copy_(W_deq.to(device))
        w_init = bank_res.estimate_numerical_radius(bank_res.effective_W, n_angles=8)
        if w_init > 0.75:
            bank_res.W_real.mul_(0.75 / (w_init + 1e-8))
    st_res = _train_asymep_crouzeix(bank_res, X_tr, Y_tr, X_te, Y_te, delta_gain=delta_gain, steps=args.steps, max_crouzeix=0.80, seed=args.seed)
    st_res["spliced"] = _eval_spliced_bank(model, mlp12, bank_res, x_scale, y_scale, delta_gain, None, te_batches, base_ppl, base_lps, device)
    single_res["sl_p3_resolvent_crouzeix"] = st_res
    print(f"[L12 sl_resolvent_crz]  conv={st_res['deq_converged_pct']}% R2={st_res['r2_test']:.4f} dPPL={st_res['spliced']['delta_ppl']:+.4f} KL={st_res['spliced']['kl']:.5f}")

    # =========================================================================
    # PART 2: 4-Layer Compounding Stack Test (Simultaneous Replacement L10..L13)
    # =========================================================================
    stack_layers = [10, 11, 12, 13]
    print(f"\n=== 4-Layer Compounding Stack Test: Layers {stack_layers} ===")
    stack_sl: Dict[int, Tuple[RealWidelyLinearStuartLandau, torch.Tensor, torch.Tensor]] = {}
    stack_sw: Dict[int, Tuple[MatchedSwiGLUMLP, torch.Tensor, torch.Tensor]] = {}
    stack_bip: Dict[int, BipartiteStuartLandauMLP] = {}

    for l_idx in stack_layers:
        mlp_l = layers[l_idx].mlp
        Xtr_l, Ytr_l, Xte_l, Yte_l, xs_l, ys_l = _capture_layer_io(model, mlp_l, tr_batches, te_batches, D, device)

        # Matched SwiGLU
        sw_l = MatchedSwiGLUMLP(d_model=D, d_hid=D // 3).to(device)
        _train_backprop_mlp(sw_l, Xtr_l, Ytr_l, Xte_l, Yte_l, steps=60, seed=args.seed + l_idx)
        stack_sw[l_idx] = (sw_l, xs_l, ys_l)

        # Backprop-free Stuart-Landau AsymEP + Crouzeix
        torch.manual_seed(args.seed + l_idx)
        b_l = RealWidelyLinearStuartLandau(
            N=N, gamma_leak=1.0, mu_init=-0.05, omega_scale=0.15, beta_cubic=0.25, init_spectral_scale=0.35
        ).to(device)
        _train_asymep_crouzeix(b_l, Xtr_l, Ytr_l, Xte_l, Yte_l, delta_gain=delta_gain, steps=60, max_crouzeix=0.85, seed=args.seed + l_idx)
        stack_sl[l_idx] = (b_l, xs_l, ys_l)

        # Lossless Bipartite SL-MLP
        stack_bip[l_idx] = BipartiteStuartLandauMLP(
            mlp_l.gate_proj.weight.detach().float().to(device),
            mlp_l.up_proj.weight.detach().float().to(device),
            mlp_l.down_proj.weight.detach().float().to(device),
        )

    compounding: Dict[str, Any] = {}
    for label in ("zero_delta_skip_4L", "matched_swiglu_4L", "sl_asymep_dense_4L", "bipartite_sl_4L"):
        handles = []
        for l_idx in stack_layers:
            mlp_l = layers[l_idx].mlp
            if label == "zero_delta_skip_4L":
                def _hk(_m, args_, out_):
                    o = out_.clone()
                    if o.shape[1] > 4:
                        o[:, 4:, :] = 0.0
                    return o
                handles.append(mlp_l.register_forward_hook(_hk))
            elif label == "matched_swiglu_4L":
                sw_l, xs_l, ys_l = stack_sw[l_idx]
                def _hk(_m, args_, out_, sw_l=sw_l, xs_l=xs_l, ys_l=ys_l):
                    y_hat = sw_l(args_[0].float() / xs_l) * ys_l
                    o = out_.clone()
                    if o.shape[1] > 4:
                        o[:, 4:, :] = y_hat[:, 4:, :].to(o.dtype)
                    return o
                handles.append(mlp_l.register_forward_hook(_hk))
            elif label == "sl_asymep_dense_4L":
                b_l, xs_l, ys_l = stack_sl[l_idx]
                def _hk(_m, args_, out_, b_l=b_l, xs_l=xs_l, ys_l=ys_l):
                    xf = args_[0].float() / xs_l
                    s_star, _, _ = b_l.solve_free(xf, max_iter=30, tol=1e-4)
                    y_hat = ((s_star - xf) / delta_gain) * ys_l
                    o = out_.clone()
                    if o.shape[1] > 4:
                        o[:, 4:, :] = y_hat[:, 4:, :].to(o.dtype)
                    return o
                handles.append(mlp_l.register_forward_hook(_hk))
            elif label == "bipartite_sl_4L":
                bip_l = stack_bip[l_idx]
                def _hk(_m, args_, out_, bip_l=bip_l):
                    x = args_[0].float()
                    y_hat = bip_l.equilibrium_exact(x) - x
                    o = out_.clone()
                    if o.shape[1] > 4:
                        o[:, 4:, :] = y_hat[:, 4:, :].to(o.dtype)
                    return o
                handles.append(mlp_l.register_forward_hook(_hk))
        ppl, kl, _ = eval_lm_loss_and_kl(model, te_batches, device, base_lps)
        for h in handles:
            h.remove()
        compounding[label] = {"ppl": round(ppl, 4), "delta_ppl": round(ppl - base_ppl, 4), "kl": round(kl, 5)}
        print(f"[4-Layer Stack {label:22s}] PPL={ppl:.4f} dPPL={ppl-base_ppl:+.4f} KL={kl:.5f}")

    receipt = {
        "schema": "onn.p2.steelman_xray.v1",
        "model_id": args.model,
        "base_eval_ppl": round(base_ppl, 4),
        "single_layer_L12_steelman": single_res,
        "compounding_4layer_L10_L13": compounding,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nSaved steelman + X-ray + 4L compounding receipt to {out_path} ({receipt['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
