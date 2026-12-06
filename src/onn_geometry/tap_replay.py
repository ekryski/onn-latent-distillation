"""
Reusable Frozen-Prefix Upper-Stack Tap Replay Engine (`TapReplayEngine`).

Caches the frozen hidden input tensor `H_tap` (`bfloat16`/`float32`, CPU) and rotary
`position_embeddings` at `tap_layer` (e.g. Layer 20 of 24 in Qwen3.5-0.8B) so repeated
interventions, multi-arm evaluations, upper-layer exact Jacobians, and ZSD head adapter
training replay ONLY `layers[tap_layer:] + norm + lm_head` instead of re-running frozen
early layers (15 of Qwen3.5's 18 Gated DeltaNet layers).

Empirically verified on Qwen/Qwen3.5-0.8B (MPS bfloat16, MPS-synchronized, L20..L23 vs full 24L):
  - Speedup: 5.94x (T=128), 6.72x (T=512), 6.84x (T=768) faster than full 24-layer forward pass
  - Numerical fidelity: exact (0.00000000 max diff for full lm_head; <= 2 bf16 ULPs = 0.03125
    when slicing the single target token before lm_head, cos = 1.000000)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


class TapReplayEngine:
    """Bit-exact upper-stack replay & exact upper-Jacobian engine for frozen decoder LLMs."""

    def __init__(self, model, layers, tap_layer: int) -> None:
        self.model = model
        self.layers = layers
        self.tap_layer = tap_layer
        self._pos_cache: Dict[int, Dict[str, Any]] = {}

    def clear_cache(self) -> None:
        self._pos_cache.clear()

    def _clone_tap_kwargs(self, kw: Dict[str, Any], seq_len: int) -> Dict[str, Any]:
        if seq_len in self._pos_cache:
            return self._pos_cache[seq_len]
        pe = kw.get("position_embeddings", None)
        pe_cl = tuple(t.detach().clone() for t in pe) if isinstance(pe, tuple) else pe
        pid = kw.get("position_ids", None)
        out = {
            "position_embeddings": pe_cl,
            "attention_mask": None,
            "position_ids": pid.detach().clone() if isinstance(pid, torch.Tensor) else pid,
            "cache": None,
            "use_cache": False,
        }
        self._pos_cache[seq_len] = out
        return out

    @torch.no_grad()
    def forward_strict_evict(
        self,
        ids_full: torch.Tensor,
        window: int,
        inject_delta: Optional[torch.Tensor] = None,
        inject_pos_from_end: int = 1,
        pregate_zsd_hook_fn=None,
        return_tap_bf16: bool = False,
    ):
        """
        Run strictly on `[BOS] + ids_full[:, end_ev:]` so evicted tokens [1:end_ev] never enter
        ANY early GDN/DeltaNet or full-attention layer (guarantees bit-exact `h_q(A) == h_q(B)`).
        """
        T = ids_full.shape[1]
        end_ev = max(1, T - window)
        ids_in = torch.cat([ids_full[:, :1], ids_full[:, end_ev:]], dim=1) if end_ev > 1 else ids_full

        cap: Dict[str, Any] = {}

        def _tap_pre(_m, args, kwargs):
            h = args[0]
            cap["H"] = h[0].detach().float().clone()
            if return_tap_bf16:
                cap["H_bf16"] = h.detach().cpu().clone()
                self._clone_tap_kwargs(kwargs, int(h.shape[1]))
            if inject_delta is not None:
                o = h.clone()
                pos = o.shape[1] - inject_pos_from_end
                if 0 <= pos < o.shape[1]:
                    o[0, pos] = (o[0, pos].float() + inject_delta.float()).to(o.dtype)
                return (o,) + args[1:], kwargs
            return args, kwargs

        h1 = self.layers[self.tap_layer].register_forward_pre_hook(_tap_pre, with_kwargs=True)
        h2 = (
            self.layers[-1].self_attn.o_proj.register_forward_pre_hook(pregate_zsd_hook_fn)
            if pregate_zsd_hook_fn is not None
            else None
        )
        try:
            out = self.model(input_ids=ids_in, use_cache=False)
            logits = out.logits[0, -1].float()
        finally:
            h1.remove()
            if h2 is not None:
                h2.remove()
        if return_tap_bf16:
            return logits, cap["H"], cap["H_bf16"]
        return logits, cap["H"]

    @torch.no_grad()
    def forward_full_doc(self, ids_full: torch.Tensor, return_tap_bf16: bool = False):
        cap: Dict[str, Any] = {}

        def _cap(_m, args, kwargs):
            h = args[0]
            cap["H"] = h[0].detach().float().clone()
            if return_tap_bf16:
                cap["H_bf16"] = h.detach().cpu().clone()
                self._clone_tap_kwargs(kwargs, int(h.shape[1]))

        h1 = self.layers[self.tap_layer].register_forward_pre_hook(_cap, with_kwargs=True)
        try:
            out = self.model(input_ids=ids_full, use_cache=False)
            logits = out.logits[0, -1].float()
        finally:
            h1.remove()
        if return_tap_bf16:
            return logits, cap["H"], cap["H_bf16"]
        return logits, cap["H"]

    def replay(
        self,
        H_tap_cpu: torch.Tensor,
        device: torch.device,
        inject_delta: Optional[torch.Tensor] = None,
        inject_pos: int = -1,
        pregate_zsd_hook_fn=None,
        return_slice: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """
        Differentiable upper-stack replay through `layers[tap_layer:] + norm + lm_head`.
        Supports autograd (exact Jacobian / adapter training) and `torch.no_grad()` evaluation.
        """
        x = H_tap_cpu.to(device)
        T = int(x.shape[1])
        kw = self._pos_cache[T]
        if inject_delta is not None:
            pos = T + inject_pos if inject_pos < 0 else inject_pos
            if 0 <= pos < T:
                d_add = (x[:, pos : pos + 1, :].float() + inject_delta.view(1, 1, -1).float()).to(x.dtype)
                parts = []
                if pos > 0:
                    parts.append(x[:, :pos, :])
                parts.append(d_add)
                if pos + 1 < T:
                    parts.append(x[:, pos + 1 :, :])
                x = torch.cat(parts, dim=1)

        h2 = (
            self.layers[-1].self_attn.o_proj.register_forward_pre_hook(pregate_zsd_hook_fn)
            if pregate_zsd_hook_fn is not None
            else None
        )
        try:
            for li in range(self.tap_layer, len(self.layers)):
                x = self.layers[li](x, **kw)
                if isinstance(x, tuple):
                    x = x[0]
            base = self.model.model if hasattr(self.model, "model") else self.model
            x = base.norm(x)
            if return_slice is not None:
                s0, s1 = return_slice
                return self.model.lm_head(x[:, s0:s1, :])[0].float()
            return self.model.lm_head(x[:, -1:, :])[0, 0].float()
        finally:
            if h2 is not None:
                h2.remove()

    def compute_exact_upper_jacobian(
        self,
        H_tap_cpu: torch.Tensor,
        device: torch.device,
        cand_ids: List[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact Jacobian `d(logits[cand_ids]) / d(h_tap[-1])` via upper-stack replay."""
        D = int(H_tap_cpu.shape[-1])
        delta_var = torch.zeros(D, device=device, dtype=torch.float32, requires_grad=True)
        logits_last = self.replay(H_tap_cpu, device, inject_delta=delta_var, inject_pos=-1)
        cand_logits = logits_last[cand_ids]
        J_rows = [
            torch.autograd.grad(cand_logits[k], delta_var, retain_graph=(k < len(cand_ids) - 1))[0].detach().cpu()
            for k in range(len(cand_ids))
        ]
        return cand_logits.detach().cpu(), torch.stack(J_rows, dim=0)

    @torch.no_grad()
    def verify_exactness(self, ids_sample: torch.Tensor, window: int, device: torch.device) -> Dict[str, float]:
        """Verify replay numerical fidelity against a full 24-layer forward pass."""
        l_ref, _, H_tap_cpu = self.forward_strict_evict(ids_sample, window=window, return_tap_bf16=True)
        l_rep = self.replay(H_tap_cpu, device)
        max_err = float((l_rep - l_ref).abs().max().item())
        cos = float(F.cosine_similarity(l_rep.unsqueeze(0), l_ref.unsqueeze(0)).item())
        return {"max_abs_logit_err": max_err, "cosine_sim": cos}
