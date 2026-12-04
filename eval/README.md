# Evaluation Suites (`S0`–`S7`) & Receipt Harness

See [../04-eval-protocol-and-prompt-suites.md](../04-eval-protocol-and-prompt-suites.md) for the full specification.

## Generate Deterministic Locked Suites

```bash
# Self-contained synthetic suites (zero external dependencies — S1 starter, S2, S3b, S5, S6, S7)
python3 eval/generate_suites.py --out-dir eval/suites --seed 42

# Include HuggingFace corpora (S3a WikiText-103 val, etc. — requires `uv sync`)
uv run python eval/generate_suites.py --out-dir eval/suites --seed 42 --include-hf
```

## Verify Phase 0 Gates

```bash
# Pure-Python stdlib verification (zero dependencies)
python3 -m unittest discover -s tests -v

# Full PyTorch Phase 0 gates (G1.0-G4.0 + 6 Known-Bad fault controls)
uv run python -m onn_geometry.phase0_verify --out runs/phase0_receipt.json
```
