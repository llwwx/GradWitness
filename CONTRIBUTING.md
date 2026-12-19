# Contributing to GradWitness

Thank you for your interest in improving **GradWitness**! Because GradWitness is intentionally designed as a **zero-extra-dependency, single-file PyTorch micro-tool**, contributions should preserve its focus, clarity, and strict architectural boundaries.

## Design Invariants

1. **Single-file core (`gradwitness.py`)**: Keep runtime logic self-contained in `gradwitness.py` using only the Python 3.10+ standard library and `torch>=2.5`. Do not add runtime dependencies (such as `rich`, `tabulate`, or `numpy`).
2. **Witness, never trainer**: GradWitness must never mutate model parameters, gradients, buffers, optimizer states, or RNG state, and must never execute an extra forward or backward pass on the user's model.
3. **Strict JSON compatibility**: Default CLI output (`--format json`) must remain valid, deterministic JSON (`allow_nan=False`) conforming to `schema_version: 1`.
4. **Honest diagnostics**: Flags report verifiable tensor/optimizer observations—avoid heuristic guesses that claim a model's training quality is "good" or "bad."

## Local Development Setup

```sh
# 1. Install GradWitness in editable mode with dev tooling (install CPU/GPU PyTorch first if needed)
pip install -e ".[dev]"

# 2. Run unit tests
python -m unittest discover -s tests -v

# 3. Run linter & format checks
ruff check .

# 4. Verify CLI modes
python gradwitness.py --demo clean --strict
python gradwitness.py --demo missing-layer --pretty --strict
python gradwitness.py --inspect examples/missing-layer.json --pretty
```

## Submitting Changes

- Include a concise unit test in `tests/test_gradwitness.py` covering any new flag, edge case, or CLI option.
- If modifying `demo()`, regenerate `examples/clean.json` and `examples/missing-layer.json` and verify they match deterministic output.
- By submitting a contribution, you agree to license your work under the repository's [Zero-Clause BSD (`0BSD`)](LICENSE) license.
