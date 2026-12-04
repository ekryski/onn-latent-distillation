# `ONNGeometry` — Lean 4 + Mathlib4 Verification Project

> **Build Status:** Starter specification scaffold (uncompiled — `elan` / `lake` are not yet installed on this machine). All theorem stubs currently contain `sorry` pending toolchain installation, `lake exe cache get`, and kernel-checked proof completion.

See [01-lean4-formal-verification-plan.md](../01-lean4-formal-verification-plan.md) for the full theorem roadmap, flaw-to-theorem traceability matrix, and proof gates (`L1`–`L4`).

## Quick Start

```bash
# 1. Install elan (if not installed)
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh
source ~/.profile

# 2. Fetch precompiled Mathlib4 cache & build
cd lean
lake exe cache get
lake build
```

*(If `v4.36.0` does not match your preferred Mathlib4 tag, update both `lean-toolchain` and `rev` in `lakefile.toml` to the same Mathlib4 release tag before running `lake exe cache get`.)*
