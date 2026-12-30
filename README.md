<h1 align="center">GradWitness</h1>

<p align="center"><strong>Follow a gradient through one optimizer step and check what actually changed.</strong></p>

<div align="center">

**English** · [简体中文](README.zh-CN.md) · [CI](https://github.com/llwwx/GradWitness/actions/workflows/ci.yml) · [License](LICENSE)

</div>

<p align="center"><img src="assets/banner.svg" alt="All five gradients are nonzero. Two parameters are absent from SGD and never update." width="960"></p>

**One minute from a checkout** · Did the head update while BatchNorm statistics stayed fixed? Inspect the saved step with Python 3.10+ and no PyTorch. Read the last three lines.

```bash
python gradwitness.py --inspect examples/clean.json --expect-update "2.*" --expect-static "1.running_*" --pretty --color never
```

```text
Step expectations [FAILED]  checked=4  violations=2
  1.running_mean: expected unchanged, observed changed
  1.running_var: expected unchanged, observed changed
```

Exit `1` is expected. The normal parameter checks pass, yet both running statistics moved in this single step.

<p align="center"><img src="assets/badges.svg" width="675" alt="GradWitness 0.1.1 · Python · torch ≥2.5 · Ruff"></p>

[Why GradWitness?](#why-gradwitness) · [Quick start](#quick-start) · [Reading the result](#reading-the-result) · [Input, output and exit codes](#input-output-and-exit-codes) · [Release checks](#release-checks)

## Why GradWitness?

A PyTorch training loop can look completely healthy—loss decreases smoothly, `loss.backward()` populates `.grad` tensors, and zero exceptions are raised—while critical parameters never move:

- **Forgotten parameter groups**: You attach a new task head, adapter, or projection layer after constructing `optimizer = AdamW(...)`. It receives nonzero gradients on every backward pass, yet stays frozen at random initialization (`missing_optimizer` + `gradient_without_update`).
- **Silent step skips & zero LR bugs**: Warmup schedule bugs (`lr = 0.0`), aggressive underflow, or unspotted AMP `GradScaler` overflow leave parameters untouched despite valid gradients (`gradient_without_update`).
- **Disconnected subgraphs**: Conditional branches or accidental `.detach()` calls starve trainable tensors of gradients (`missing_gradient`).
- **Accidental mutation & duplicate groups**: Frozen backbone weights drift due to manual in-place ops (`frozen_parameter_changed`), or overlapping parameter groups step the same tensor twice (`duplicate_optimizer_membership`).

**GradWitness** witnesses **one real optimization step** inside your existing loop. It records optimizer membership, pre-step gradient norms, parameter change detection and promoted-precision deltas, tied-weight aliases, and `BatchNorm` buffer updates—**without running an extra forward or backward pass**.

<p align="center">
  <img src="assets/concept.svg" width="960" alt="Two parameters update as expected, but running mean and variance violate the freeze policy.">
</p>

## Quick start

Try the bundled report with Python 3.10+; no PyTorch installation required:

```bash
git clone https://github.com/llwwx/GradWitness.git
cd GradWitness
python gradwitness.py --inspect examples/missing-layer.json --pretty --only-flagged --strict --color never
```

Actual output excerpt:

```text
GradWitness Audit [FLAGGED] — 4 flag(s) across 2/5 parameter(s).
Parameters: 5 unique  │  Foreign opt entries: 0  │  BN buffers: 3/3 changed
Active flags: gradient_without_update=2, missing_optimizer=2
```

`2.weight` and `2.bias` have nonzero gradients but no optimizer membership or parameter movement. Strict mode returns `1` as expected: the gate intercepted a known failure.

<p align="center">
  <img src="assets/demo.svg" width="960" alt="Three excerpts distinguish missing optimizer membership, a clean audit and a failed freeze policy.">
</p>

The figure uses the installed command. For source-only inspection, replace `gradwitness` with `python gradwitness.py`.

## Reading the result

Two tensors account for four flags. Group flags by parameter name before estimating the number of affected weights. Reproduce the distinction with the bundled CPU demo.

```python
from gradwitness import demo

report = demo(bug=True)
bad = [p["names"][0] for p in report["parameters"] if p["flags"]]
assert bad == ["2.weight", "2.bias"]
assert report["flag_counts"]["missing_optimizer"] == len(bad)
```

From the checkout, this command can gate a CI job without PyTorch.

```bash
python gradwitness.py --inspect examples/clean.json --strict
```

## Input, output and exit codes

| Item | Contract |
| --- | --- |
| `--inspect` | A UTF-8 report file, or `-` for stdin. Inspection alone needs no PyTorch. |
| `unique_parameters` | Must equal the number of parameter records, with aliases grouped. |
| `flag_counts` | Each count matches the number of rows carrying that flag. |

`0` successful inspection · `1` for unmet expectations, or for flags or foreign optimizer entries when `--strict` is set · `2` invalid report or usage.

Selected fields from the example report

```json
{"unique_parameters": 5, "flag_counts": {"gradient_without_update": 2, "missing_optimizer": 2}}
```

### Enforce the intended freeze policy

Repeat `--expect-update GLOB` and `--expect-static GLOB` with either input mode. Quote patterns so your shell leaves them intact. Case-sensitive shell patterns match full parameter aliases **and** BatchNorm buffer names. Each tied tensor counts once. A typo matching nothing or opposing rules on one tensor exit `2`. Unknown movement (including nonfinite tensors) fails either rule.

```python
import json
from pathlib import Path
from gradwitness import check_expectations

step = json.loads(Path("examples/clean.json").read_text(encoding="utf-8"))
checks = check_expectations(step, update=["2.*"], static=["1.running_*"])
assert checks["checked"] == 4 and len(checks["violations"]) == 2
```

With expectations enabled JSON wraps the original `report` and adds `expectations` containing `checked` and `violations`. Any violation exits `1`. Add `--strict` to gate ordinary flags and foreign optimizer entries too. This tests observed movement, including buffer updates in forward, independently of the value of `requires_grad`.

## Witness a real training step

Install the PyTorch 2.5+ build appropriate for your machine (CPU, CUDA or ROCm), then install from the checkout. GradWitness introduces no extra runtime third-party dependencies:

```bash
python -m pip install .
gradwitness --demo clean --pretty --strict
gradwitness --demo missing-layer --pretty --strict
```

The clean demonstration returns `0`; the intentionally omitted output layer returns `1`. Output defaults to JSON for CI and scripting. Use `--pretty --only-flagged` to list just the flagged parameters in a table.

## Integration Recipes

### 1. Minimal Context Manager (`track_step`)

Construct `StepAudit` **before** `forward()` so `BatchNorm` running statistics updated during the forward pass are captured, then wrap `optimizer.step()` with `audit.track_step()`:

```python
from gradwitness import StepAudit

optimizer.zero_grad()
audit = StepAudit(model, optimizer)  # 1. before forward() to observe BN buffers

loss = loss_fn(model(x), y)
loss.backward()

with audit.track_step():  # 2. snapshots pre-step grads & post-step deltas
    optimizer.step()

print(audit.format_report(color=True))  # or inspect `audit.last_report` dict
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

audit.before_step()  # capture unscaled, clipped gradients
scaler.step(optimizer)
scaler.update()
report = audit.after_step()  # inspect before next zero_grad()
```

### 3. Gradient Accumulation

Place `StepAudit(model, optimizer)` before the final micro-batch `forward()` (or before the full accumulation window if you want cumulative `BatchNorm` buffer movement across all micro-batches), and call `before_step()` / `after_step()` only around the step where `optimizer.step()` actually runs.

### 4. One-step smoke test in `pytest`

Supply your own `model`, `optimizer`, `batch` and `loss_fn` fixtures after refactoring a model head, LoRA adapter or parameter groups. This test checks flags and foreign optimizer entries. A parameter with a zero gradient can stay unchanged without a flag. Use `check_expectations` to require movement.

```python
from gradwitness import StepAudit


def test_first_step_updates_cleanly(model, optimizer, batch, loss_fn):
    optimizer.zero_grad()
    audit = StepAudit(model, optimizer)
    loss_fn(model(batch.x), batch.y).backward()
    with audit.track_step():
        optimizer.step()
    report = audit.last_report
    assert report is not None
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
| `gradient_without_update` | `requires_grad=True`, a finite nonzero gradient and unchanged finite values (`torch.equal(before, after)`) | Parameter missing from optimizer, `lr == 0.0`, `GradScaler` skipped step on overflow, or fp16/bf16 underflow. |
| `frozen_parameter_changed` | `requires_grad=False` and tensor values changed | In-place custom weight decay, EMA/momentum hook writing into frozen backbone tensors. |
| `unmanaged_parameter_changed` | `optimizer_memberships == 0` and tensor values changed | External hook, second optimizer, or manual `with torch.no_grad():` mutation outside `optimizer`. |
| `foreign_optimizer_entries` | Top-level integer count (`> 0` fails `--strict`) | Optimizer holds tensors not registered on `model` (e.g. orphaned parameters after replacing a submodule). |

> **Note on BatchNorm buffers**: `running_mean`, `running_var`, and `num_batches_tracked` legitimately update during `forward()` in training mode even when parameters are frozen. GradWitness reports their `finite`, `changed`, and `max_abs_delta` fields in `batchnorm_buffers` for human inspection without treating them as failure flags.

## CLI & JSON Schema

The installed command shows this synopsis with `gradwitness --help`. From source, use `python gradwitness.py --help`.

```text
usage: gradwitness [-h] (--demo {clean,missing-layer} | --inspect JSON_FILE)
                   [-f {json,table}] [-p] [--only-flagged]
                   [--color {auto,always,never}] [--strict] [-V]
                   [--expect-update GLOB] [--expect-static GLOB]
```

- **Default output (`--format json`)**: Emits strict JSON (`allow_nan=False`). The report has `schema_version: 1` and sits inside `report` when expectations are enabled. See [`examples/clean.json`](examples/clean.json) and [`examples/missing-layer.json`](examples/missing-layer.json) for complete reference payloads.
- **Table output (`--pretty` / `-f table`)**: Renders an aligned Unicode box-drawing summary (automatically falling back to ASCII borders on non-UTF-8 pipes and honoring `NO_COLOR`). Combine with `--only-flagged` on hundred-layer models to isolate problem tensors immediately.
- **Exit codes**: Unmet movement expectations return `1`. With `--strict`, the command also returns `1` whenever `flag_counts` is non-empty or `foreign_optimizer_entries > 0`.

The `--inspect` command validates report structure, schema and flag summaries before reporting success; malformed input exits with code `2`. Very small or large finite gradients use a scaled norm calculation when direct reduction underflows or overflows. For a finite tensor pair whose delta magnitude exceeds the float64 range, `max_abs_delta` is `null`, while `finite` and `changed` remain factual.

## Scope and Limits

- **Single step, single optimizer, eager dense models**: Designed for conventional eager PyTorch models (`torch.nn.Module` + `torch.optim.Optimizer`). Parameter object identity, shape, and `dtype` must remain stable across the observed step; gradients may be strided or sparse (`sparse_coo` entries are coalesced before computing `‖∇‖₂`).
- **Debug-time CPU snapshot overhead**: GradWitness clones pre-step parameters to CPU (`detach().cpu().clone()`) and computes deltas in `float64` / `complex128`. Memory overhead is roughly 1× model parameter size on CPU plus transient delta buffers—run it on step 1, epoch boundaries, or smoke tests rather than every production iteration.
- **Witnessed facts, not automatic bug verdicts**: A diagnostic flag is an objective observation of tensor state, not infallible proof of a defect. Conditional computation paths (`MoE` / gated branches), intentional `lr = 0` warmup freezes, `GradScaler` overflow skips, tiny updates rounded below `dtype` precision, and gradient accumulation windows can legitimately trigger flags.
- **Explicit non-goals**: Does not certify `DDP`/`FSDP`, `DTensor`/sharded/meta/quantized tensor subclasses, `torch.compile`-wrapped optimizers, or gradient checkpointing internals, and never mutates your model or claims training convergence quality.

## Development & contribution

```bash
python -m pip install ".[dev]"
python -m unittest discover -s tests -v
ruff check gradwitness.py tests/test_gradwitness.py
```

For a bug report on [GitHub Issues](https://github.com/llwwx/GradWitness/issues), include the minimal PyTorch model, optimizer construction, versions and non-sensitive report. See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidance.

## Release checks

Run from a fresh checkout in an isolated environment. See the [workflow](.github/workflows/ci.yml) for the full platform matrix.

```bash
python -m pip install ".[dev]" build "ruff==0.17.8"
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
python -m build
python tools/check_release.py dist
```

## License

Released under the [Zero-Clause BSD (`0BSD`)](LICENSE) license—public-domain-equivalent freedom with no attribution requirement.
