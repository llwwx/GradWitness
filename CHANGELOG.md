# Changelog

All notable changes to **GradWitness** are documented in this file.
Format follows standard Keep a Changelog conventions.

## Unreleased

- Check per-tensor movement with check_expectations(), --expect-update and --expect-static. Detect ambiguous aliases and report unknown buffer movement accurately.

## [0.1.1] - 2026-12-20

### Fixed
- Separate valid optimizer-step test from malformed optimizer membership observation.
- Fix Ruff imports; use CPU-only PyTorch for the CI matrix.

## [0.1.0] - 2026-12-19

### Added
- **`StepAudit` single-step witness**: Pre-forward `BatchNorm` buffer snapshotting, pre-step parameter/gradient/membership capture (`before_step`), and post-step `float64` / `complex128` delta measurement (`after_step`).
- **Context-manager ergonomics**: Added `with audit.track_step():` shorthand and `audit.last_report` / `audit.format_report()`.
- **Seven parameter diagnostic flags**: `missing_optimizer`, `duplicate_optimizer_membership`, `missing_gradient`, `nonfinite`, `gradient_without_update`, `frozen_parameter_changed`, and `unmanaged_parameter_changed`, plus top-level `foreign_optimizer_entries` counting and tied-weight alias deduplication.
- **Terminal table renderer & report inspector**: Added `format_report()` and CLI options `--pretty` (`-f table`), `--only-flagged`, `--color {auto,always,never}`, `--inspect JSON_FILE` (including `-` stdin), and `--version`, with automatic ASCII border fallback on non-UTF-8 streams.
- **Static typing & CI**: Added PEP 484 type annotations (`StepReport`, `ParameterRow`, `BufferRow`), bilingual documentation (`README.md` & `README.zh-CN.md`), reference JSON payloads in `examples/`, and cross-platform GitHub Actions CI.
