[![CI](https://github.com/llwwx/GradWitness/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/llwwx/GradWitness/actions/workflows/ci.yml)

<div align="center">

<img src="assets/banner.svg" alt="GradWitness Banner" width="100%"/>

<br/>

**Did your parameters actually update?**<br/>
A zero-extra-dependency, single-step PyTorch parameter update witness—not another training wrapper.

<p align="center">
  <img src="assets/badges.svg" alt="Python 3.10+, PyTorch 2.5+, 0 extra deps, TypedDict, Ruff, 0BSD License" height="22"/>
</p>

**English** · [简体中文](README.zh-CN.md)

[Why GradWitness?](#why-gradwitness) · [Quick Start](#quick-start) · [Integration Recipes](#integration-recipes) · [Diagnostic Flags](#diagnostic-flags) · [CLI & JSON Schema](#cli--json-schema) · [Scope & Limits](#scope-and-limits)

</div>

## Why GradWitness?

A PyTorch training loop can look completely healthy—loss decreases smoothly, `loss.backward()` populates `.grad` tensors, and zero exceptions are raised—while critical parameters never move:

- **Forgotten parameter groups**: You attach a new task head, adapter, or projection layer after constructing `optimizer = AdamW(...)`. It receives nonzero gradients on every backward pass, yet stays frozen at random initialization (`missing_optimizer` + `gradient_without_update`).
- **Silent step skips & zero LR bugs**: Warmup schedule bugs (`lr = 0.0`), aggressive underflow, or unspotted AMP `GradScaler` overflow leave parameters untouched despite valid gradients (`gradient_without_update`).
- **Disconnected subgraphs**: Conditional branches or accidental `.detach()` calls starve trainable tensors of gradients (`missing_gradient`).
- **Accidental mutation & duplicate groups**: Frozen backbone weights drift due to manual in-place ops (`frozen_parameter_changed`), or overlapping parameter groups step the same tensor twice (`duplicate_optimizer_membership`).

**GradWitness** witnesses **one real optimization step** inside your existing loop. It records optimizer membership, pre-step gradient norms, exact `float64` parameter deltas, tied-weight aliases, and `BatchNorm` buffer updates—**without running an extra forward or backward pass**.

<p align="center">
  <img src="assets/terminal-demo.svg" alt="GradWitness terminal output catching a missing layer" width="100%"/>
</p>

## Quick Start

Requires **Python 3.10+** and **PyTorch 2.5+** (install the CPU or CUDA/ROCm build suited to your machine). GradWitness itself is a single ~400-line module (`gradwitness.py`) with **zero additional third-party dependencies**.

```sh
# Optional: install the `gradwitness` console command into your environment
pip install .

# Human-readable terminal table (--pretty / -f table)
python gradwitness.py --demo clean --pretty --strict
python gradwitness.py --demo missing-layer --pretty --strict

# Machine-readable JSON output (default; ideal for CI pipelines and jq)
python gradwitness.py --demo missing-layer --strict

# Inspect or gate an existing saved JSON report (works even without PyTorch)
python gradwitness.py --inspect examples/missing-layer.json --pretty --only-flagged

# Run the test suite
python -m unittest discover -s tests -v
```

In `--demo missing-layer --strict`, the output linear layer (`2.weight` and `2.bias`) is intentionally excluded from `SGD`. GradWitness pinpoints both tensors with `missing_optimizer` and `gradient_without_update` and exits with status `1`.

## Integration Recipes

<p align="center">
  <img src="assets/lifecycle.svg" alt="GradWitness single-step lifecycle diagram" width="100%"/>
</p>

### 1. Minimal Context Manager (`track_step`)

Construct `StepAudit` **before** `forward()` so `BatchNorm` running statistics updated during the forward pass are captured, then wrap `optimizer.step()` with `audit.track_step()`:

```python
from gradwitness import StepAudit

optimizer.zero_grad()
audit = StepAudit(model, optimizer)        # 1. before forward() to observe BN buffers

loss = loss_fn(model(x), y)
loss.backward()

with audit.track_step():                   # 2. snapshots pre-step grads & post-step deltas
    optimizer.step()

print(audit.format_report(color=True))     # or inspect `audit.last_report` dict
```

### 2. Mixed Precision (AMP) & Gradient Clipping

When using `torch.amp.GradScaler` or gradient clipping, call `before_step()` **after** `scaler.unscale_(optimizer)` and `clip_grad_norm_()` so GradWitness observes the exact gradients handed to the optimizer:

```python
from gradwitness import StepAudit

optimizer.zero_grad(set_to_none=True)
audit = StepAudit(model, optimizer)

with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    loss = loss_fn(model(x), y)

scaler.scale(loss).backward()
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

audit.before_step()                        # capture unscaled, clipped gradients
scaler.step(optimizer)
scaler.update()
report = audit.after_step()                # inspect before next zero_grad()
```

### 3. Gradient Accumulation

Place `StepAudit(model, optimizer)` before the final micro-batch `forward()` (or before the full accumulation window if you want cumulative `BatchNorm` buffer movement across all micro-batches), and call `before_step()` / `after_step()` only around the step where `optimizer.step()` actually runs.

### 4. One-Step Smoke Test in `pytest` / `unittest`

Drop a 5-line regression test into CI whenever you refactor model heads, LoRA adapters, or parameter-group builders:

```python
def test_first_step_updates_all_trainable_params(model, optimizer, batch):
    optimizer.zero_grad()
    audit = StepAudit(model, optimizer)
    loss_fn(model(batch.x), batch.y).backward()
    with audit.track_step():
        optimizer.step()
    report = audit.last_report
    assert report["flag_counts"] == {}, audit.format_report(only_flagged=True)
    assert report["foreign_optimizer_entries"] == 0
```

## Diagnostic Flags

GradWitness deduplicates shared/tied weights by Python object identity (`id(p)`), recording all module paths pointing to the same tensor in `names` (e.g. `["encoder.embed.weight", "decoder.lm_head.weight"]`). Each unique parameter is checked against seven conditions:

| Flag / Field | Trigger Condition | Typical Real-World Cause |
| :--- | :--- | :--- |
| `missing_optimizer` | `requires_grad=True` and `optimizer_memberships == 0` | Module instantiated or attached after creating `optimizer`, or filtered out of `param_groups`. |
| `duplicate_optimizer_membership` | `optimizer_memberships > 1` | Overlapping parameter-group rules (e.g. decay vs. no-decay regex matching the same tensor twice). |
| `missing_gradient` | `requires_grad=True` and `p.grad is None` | Unused conditional branch, accidental `.detach()`, or loss disconnected from module output. |
| `nonfinite` | `NaN`/`Inf` in `p.grad` or in pre/post parameter values | Exploding gradients, division by zero, unstable log/sqrt, or raw AMP scale before unscaling. |
| `gradient_without_update` | `requires_grad=True`, `‖∇‖₂ > 0`, and `torch.equal(before, after)` | Parameter missing from optimizer, `lr == 0.0`, `GradScaler` skipped step on overflow, or fp16/bf16 underflow. |
| `frozen_parameter_changed` | `requires_grad=False` and tensor values changed | In-place custom weight decay, EMA/momentum hook writing into frozen backbone tensors. |
| `unmanaged_parameter_changed` | `optimizer_memberships == 0` and tensor values changed | External hook, second optimizer, or manual `with torch.no_grad():` mutation outside `optimizer`. |
| `foreign_optimizer_entries` | Top-level integer count (`> 0` fails `--strict`) | Optimizer holds tensors not registered on `model` (e.g. orphaned parameters after replacing a submodule). |

> **Note on BatchNorm buffers**: `running_mean`, `running_var`, and `num_batches_tracked` legitimately update during `forward()` even when parameters are frozen. GradWitness reports their `finite`, `changed`, and `max_abs_delta` fields in `batchnorm_buffers` for human inspection without treating them as failure flags.

## CLI & JSON Schema

```text
usage: gradwitness [-h] (--demo {clean,missing-layer} | --inspect JSON_FILE)
                   [-f {json,table}] [-p] [--only-flagged]
                   [--color {auto,always,never}] [--strict] [-V]
```

- **Default output (`--format json`)**: Emits strict RFC-compliant JSON (`allow_nan=False`, `schema_version: 1`) suitable for programmatic checks. See [`examples/clean.json`](examples/clean.json) and [`examples/missing-layer.json`](examples/missing-layer.json) for complete reference payloads.
- **Table output (`--pretty` / `-f table`)**: Renders an aligned Unicode box-drawing summary (automatically falling back to ASCII borders on non-UTF-8 pipes and honoring `NO_COLOR`). Combine with `--only-flagged` on hundred-layer models to isolate problem tensors immediately.
- **Exit codes**: Returns `0` normally; with `--strict`, returns `1` whenever `flag_counts` is non-empty or `foreign_optimizer_entries > 0`.

The `--inspect` command validates report structure, schema and flag summaries before reporting success; malformed input exits with code `2`. Very small or large finite gradients use a scaled norm calculation when direct reduction underflows or overflows. For a finite tensor pair whose delta magnitude exceeds the float64 range, `max_abs_delta` is `null`, while `finite` and `changed` remain factual.

## Scope and Limits

- **Single step, single optimizer, eager dense models**: Designed for conventional eager PyTorch models (`torch.nn.Module` + `torch.optim.Optimizer`). Parameter object identity, shape, and `dtype` must remain stable across the observed step; gradients may be strided or sparse (`sparse_coo` entries are coalesced before computing `‖∇‖₂`).
- **Debug-time CPU snapshot overhead**: GradWitness clones pre-step parameters to CPU (`detach().cpu().clone()`) and computes deltas in `float64` / `complex128`. Memory overhead is roughly 1× model parameter size on CPU plus transient delta buffers—run it on step 1, epoch boundaries, or smoke tests rather than every production iteration.
- **Witnessed facts, not automatic bug verdicts**: A diagnostic flag is an objective observation of tensor state, not infallible proof of a defect. Conditional computation paths (`MoE` / gated branches), intentional `lr = 0` warmup freezes, `GradScaler` overflow skips, tiny updates rounded below `dtype` precision, and gradient accumulation windows can legitimately trigger flags.
- **Explicit non-goals**: Does not certify `DDP`/`FSDP`, `DTensor`/sharded/meta/quantized tensor subclasses, `torch.compile`-wrapped optimizers, or gradient checkpointing internals, and never mutates your model or claims training convergence quality.

## License

Released under the [Zero-Clause BSD (`0BSD`)](LICENSE) license—public-domain-equivalent freedom with no attribution requirement.
