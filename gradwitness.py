"""Observe one PyTorch optimization step without modifying training."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Any, Literal, TextIO, TypedDict

if TYPE_CHECKING:
    import torch

__version__ = "0.1.1"
__all__ = [
    "BufferRow",
    "ExpectationResult",
    "GradState",
    "Violation",
    "check_expectations",
    "ParameterRow",
    "StepAudit",
    "StepReport",
    "__version__",
    "demo",
    "format_report",
    "main",
]

GradState = Literal["missing", "nonfinite", "zero", "nonzero"]


class BufferRow(TypedDict):
    name: str
    finite: bool
    changed: bool | None
    max_abs_delta: float | None


class ParameterRow(TypedDict):
    names: list[str]
    trainable: bool
    optimizer_memberships: int
    gradient: GradState
    gradient_norm: float | None
    finite: bool
    changed: bool | None
    max_abs_delta: float | None
    flags: list[str]


class StepReport(TypedDict):
    schema_version: int
    unique_parameters: int
    foreign_optimizer_entries: int
    flag_counts: dict[str, int]
    parameters: list[ParameterRow]
    batchnorm_buffers: list[BufferRow]


_ASCII_FALLBACK = str.maketrans(
    {
        "┌": "+",
        "┬": "+",
        "┐": "+",
        "├": "+",
        "┼": "+",
        "┤": "+",
        "└": "+",
        "┴": "+",
        "┘": "+",
        "─": "-",
        "│": "|",
        "—": "-",
        "Δ": "delta",
    }
)


def _copy(t: torch.Tensor) -> torch.Tensor:
    return t.detach().cpu().clone()


def _measure(before: torch.Tensor, after: torch.Tensor) -> dict[str, Any]:
    import torch

    after_cpu = _copy(after)
    if before.shape != after_cpu.shape or before.dtype != after_cpu.dtype:
        raise ValueError("tensor shape or dtype changed during observation")
    finite = bool(torch.isfinite(before).all() and torch.isfinite(after_cpu).all())
    if not finite:
        return {"finite": False, "changed": None, "max_abs_delta": None}
    up_after = after_cpu.to(torch.complex128 if after_cpu.is_complex() else torch.float64)
    up_before = before.to(torch.complex128 if before.is_complex() else torch.float64)
    delta = (up_after - up_before).abs()
    maximum = float(delta.max()) if delta.numel() else 0.0
    return {
        "finite": True,
        "changed": not torch.equal(before, after_cpu),
        "max_abs_delta": maximum if math.isfinite(maximum) else None,
    }


def _grad(p: torch.Tensor) -> tuple[GradState, float | None]:
    import torch

    g = p.grad
    if g is None:
        return "missing", None
    g = g.detach()
    if g.layout != torch.strided:
        # Coalesce duplicate COO entries; other sparse layouts use their values.
        g = g.coalesce().values() if g.layout == torch.sparse_coo else g.values()
    if not bool(torch.isfinite(g).all()):
        return "nonfinite", None
    up = g.to(torch.complex128 if g.is_complex() else torch.float64)
    norm = float(torch.linalg.vector_norm(up))
    nonzero = norm != 0 or bool(torch.any(g != 0))
    if nonzero and (norm == 0 or not math.isfinite(norm)):
        # Avoid squaring tiny/huge values during Euclidean norm calculation.
        magnitude = up.abs()
        scale = float(magnitude.max())
        if scale and math.isfinite(scale):
            norm = float(torch.linalg.vector_norm(magnitude / scale)) * scale
    return ("nonzero" if nonzero else "zero"), (norm if math.isfinite(norm) else None)


class StepAudit:
    """Construct before forward, capture before step, inspect after step.

    The caller owns ``backward()``, ``optimizer.step()``, AMP unscaling, and
    gradient clipping. One ``StepAudit`` instance observes one step; call
    ``after_step()`` before ``zero_grad()``.
    """

    def __init__(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
        import torch

        self.model = model
        self.optimizer = optimizer
        self.params: dict[int, tuple[torch.nn.Parameter, list[str]]] = {}
        for name, p in model.named_parameters(remove_duplicate=False):
            if id(p) not in self.params:
                self.params[id(p)] = (p, [])
            self.params[id(p)][1].append(name)
        self.bn: dict[str, tuple[torch.nn.Module, str, torch.Tensor]] = {}
        for name, m in model.named_modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                for key in ("running_mean", "running_var", "num_batches_tracked"):
                    value = getattr(m, key, None)
                    if value is not None:
                        self.bn[f"{name}.{key}".lstrip(".")] = (m, key, _copy(value))
        self.phase: Literal["initial", "captured", "finished"] = "initial"
        self.foreign: int = 0
        self.snapshots: dict[int, tuple[torch.Tensor, bool, GradState, float | None, int]] = {}
        self.last_report: StepReport | None = None

    def before_step(self) -> None:
        """Snapshot pre-step parameter values, gradients, and optimizer membership."""
        if self.phase != "initial":
            raise RuntimeError("before_step() is called exactly once")
        current = {id(p) for p in self.model.parameters()}
        if current != set(self.params):
            raise ValueError("model parameter objects changed since audit construction")
        membership = Counter(id(p) for g in self.optimizer.param_groups for p in g["params"])
        membership_ids = set(membership)
        self.foreign = sum(membership[k] for k in membership_ids - set(self.params))
        self.snapshots = {}
        for key, (p, _names) in self.params.items():
            state, norm = _grad(p)
            self.snapshots[key] = (
                _copy(p),
                bool(p.requires_grad),
                state,
                norm,
                membership[key],
            )
        self.phase = "captured"

    def after_step(self) -> StepReport:
        """Compare post-step tensors against pre-step snapshots and emit diagnostics."""
        if self.phase != "captured":
            raise RuntimeError("call before_step() before after_step(); one audit per step")
        if {id(p) for p in self.model.parameters()} != set(self.params):
            raise ValueError("model parameter objects changed during the observed step")
        rows: list[ParameterRow] = []
        for key, (p, names) in self.params.items():
            old, trainable, grad, norm, membership = self.snapshots[key]
            update = _measure(old, p)
            flags: list[str] = []
            if trainable and membership == 0:
                flags.append("missing_optimizer")
            if membership > 1:
                flags.append("duplicate_optimizer_membership")
            if trainable and grad == "missing":
                flags.append("missing_gradient")
            if grad == "nonfinite" or not update["finite"]:
                flags.append("nonfinite")
            if trainable and grad == "nonzero" and update["changed"] is False:
                flags.append("gradient_without_update")
            if not trainable and update["changed"]:
                flags.append("frozen_parameter_changed")
            if membership == 0 and update["changed"]:
                flags.append("unmanaged_parameter_changed")
            rows.append(
                {
                    "names": names,
                    "trainable": trainable,
                    "optimizer_memberships": membership,
                    "gradient": grad,
                    "gradient_norm": norm,
                    "finite": update["finite"],
                    "changed": update["changed"],
                    "max_abs_delta": update["max_abs_delta"],
                    "flags": flags,
                }
            )
        buffers: list[BufferRow] = [
            {"name": name, **_measure(old, getattr(m, key))}
            for name, (m, key, old) in self.bn.items()
        ]
        self.phase = "finished"
        counts = dict(sorted(Counter(f for row in rows for f in row["flags"]).items()))
        report: StepReport = {
            "schema_version": 1,
            "unique_parameters": len(rows),
            "foreign_optimizer_entries": self.foreign,
            "flag_counts": counts,
            "parameters": rows,
            "batchnorm_buffers": buffers,
        }
        self.last_report = report
        return report

    @contextmanager
    def track_step(self) -> Iterator[StepAudit]:
        """Context manager wrapping ``optimizer.step()`` with before/after snapshots."""
        self.before_step()
        yield self
        self.after_step()

    def format_report(self, *, only_flagged: bool = False, color: bool = False) -> str:
        """Render the completed step report as an aligned terminal diagnostic table."""
        if self.last_report is None:
            raise RuntimeError("no report available yet; call after_step() first")
        return format_report(self.last_report, only_flagged=only_flagged, color=color)


def _fmt_num(val: float | None, *, finite: bool = True) -> str:
    if not finite:
        return "nonfinite"
    if val is None:
        return "—"
    if val == 0.0:
        return "0.0"
    abs_v = abs(val)
    if abs_v < 1e-3 or abs_v >= 1e4:
        return f"{val:.3e}"
    return f"{val:.4f}"


def _fmt_names(names: list[str], max_width: int = 34) -> str:
    joined = " = ".join(names)
    if len(joined) <= max_width or len(names) == 1:
        return joined
    return f"{names[0]} (+{len(names) - 1} tied)"


def format_report(
    report: StepReport | dict[str, Any],
    *,
    only_flagged: bool = False,
    color: bool = False,
) -> str:
    """Render a GradWitness report dictionary as a human-readable diagnostic table."""
    c_reset = "\033[0m" if color else ""
    c_bold = "\033[1m" if color else ""
    c_dim = "\033[2m" if color else ""
    c_green = "\033[32m" if color else ""
    c_red = "\033[31m" if color else ""
    c_yellow = "\033[33m" if color else ""
    c_cyan = "\033[36m" if color else ""

    flag_counts: dict[str, int] = report.get("flag_counts", {})
    foreign = int(report.get("foreign_optimizer_entries", 0))
    params: list[dict[str, Any]] = list(report.get("parameters", []))
    buffers: list[dict[str, Any]] = list(report.get("batchnorm_buffers", []))

    total_flags = sum(flag_counts.values())
    flagged_params = sum(1 for p in params if p.get("flags"))
    healthy = total_flags == 0 and foreign == 0

    if healthy:
        badge = f"{c_bold}{c_green}PASS{c_reset}"
        headline = "No parameter flags or foreign optimizer entries."
    else:
        badge = f"{c_bold}{c_red}FLAGGED{c_reset}"
        parts = []
        if total_flags:
            parts.append(
                f"{total_flags} flag(s) across {flagged_params}/{len(params)} parameter(s)"
            )
        if foreign:
            parts.append(f"{foreign} foreign optimizer entry(ies)")
        headline = "; ".join(parts) + "."

    lines: list[str] = [
        f"{c_bold}GradWitness Audit{c_reset} [{badge}] — {headline}",
        (
            f"{c_dim}Parameters:{c_reset} {report.get('unique_parameters', len(params))} unique  "
            f"{c_dim}│{c_reset}  {c_dim}Foreign opt entries:{c_reset} {foreign}  "
            f"{c_dim}│{c_reset}  {c_dim}BN buffers:{c_reset} "
            f"{sum(1 for b in buffers if b.get('changed'))}/{len(buffers)} changed"
        ),
    ]

    if flag_counts:
        summary_pills = ", ".join(f"{k}={v}" for k, v in flag_counts.items())
        lines.append(f"{c_yellow}Active flags:{c_reset} {summary_pills}")

    shown = [p for p in params if p.get("flags")] if only_flagged else params
    if shown:
        headers = (
            "Parameter",
            "Train",
            "Opt",
            "Grad",
            "||grad||_2",
            "Updated",
            "max |delta|",
            "Status / Flags",
        )
        raw_rows: list[tuple[str, ...]] = []
        row_flagged: list[bool] = []
        for p in shown:
            p_flags: list[str] = list(p.get("flags", []))
            is_bad = bool(p_flags)
            row_flagged.append(is_bad)
            changed = p.get("changed")
            upd_str = "yes" if changed is True else ("no" if changed is False else "n/a")
            raw_rows.append(
                (
                    _fmt_names(p.get("names", ["<unnamed>"])),
                    "yes" if p.get("trainable") else "frozen",
                    str(p.get("optimizer_memberships", 0)),
                    str(p.get("gradient", "—")),
                    _fmt_num(
                        p.get("gradient_norm"),
                        finite=(p.get("gradient") != "nonfinite"),
                    ),
                    upd_str,
                    _fmt_num(p.get("max_abs_delta"), finite=bool(p.get("finite", True))),
                    ", ".join(p_flags) if is_bad else "OK",
                )
            )

        widths = [max(len(headers[i]), *(len(r[i]) for r in raw_rows)) for i in range(len(headers))]
        right_align = {2, 4, 6}

        def _pad(text: str, idx: int) -> str:
            return text.rjust(widths[idx]) if idx in right_align else text.ljust(widths[idx])

        top = "┌─" + "─┬─".join("─" * w for w in widths) + "─┐"
        mid = "├─" + "─┼─".join("─" * w for w in widths) + "─┤"
        bot = "└─" + "─┴─".join("─" * w for w in widths) + "─┘"

        lines.append("")
        lines.append(f"{c_dim}{top}{c_reset}")
        hdr_cells = [f"{c_bold}{_pad(headers[i], i)}{c_reset}" for i in range(len(headers))]
        lines.append(
            f"{c_dim}│{c_reset} " + f" {c_dim}│{c_reset} ".join(hdr_cells) + f" {c_dim}│{c_reset}"
        )
        lines.append(f"{c_dim}{mid}{c_reset}")

        for r, is_bad in zip(raw_rows, row_flagged, strict=True):
            cells = [_pad(r[i], i) for i in range(len(headers))]
            if is_bad:
                cells[0] = f"{c_bold}{cells[0]}{c_reset}"
                cells[-1] = f"{c_red}{cells[-1]}{c_reset}"
            else:
                cells[-1] = f"{c_green}{cells[-1]}{c_reset}"
            lines.append(
                f"{c_dim}│{c_reset} " + f" {c_dim}│{c_reset} ".join(cells) + f" {c_dim}│{c_reset}"
            )
        lines.append(f"{c_dim}{bot}{c_reset}")
    elif only_flagged:
        lines.append(f"\n{c_green}No flagged parameters to display.{c_reset}")

    if buffers and not only_flagged:
        bn_parts = []
        for b in buffers:
            delta_s = _fmt_num(b.get("max_abs_delta"), finite=bool(b.get("finite", True)))
            if not b.get("finite") or b.get("changed") is None:
                state_s = "unknown"
            else:
                state_s = f"Δ={delta_s}" if b["changed"] else "unchanged"
            bn_parts.append(f"{c_cyan}{b['name']}{c_reset} ({state_s})")
        lines.append(f"{c_dim}BatchNorm buffers:{c_reset} " + ", ".join(bn_parts))

    return "\n".join(lines)


def _safe_write(text: str, stream: TextIO | None = None) -> None:
    target = sys.stdout if stream is None else stream
    enc = getattr(target, "encoding", None) or "utf-8"
    try:
        text.encode(enc)
        print(text, file=target)
    except UnicodeEncodeError:
        safe = text.translate(_ASCII_FALLBACK)
        print(safe.encode(enc, errors="replace").decode(enc), file=target)


def demo(bug: bool) -> StepReport:
    """Run a self-contained one-step toy audit (clean or missing output layer)."""
    import torch

    torch.manual_seed(11)
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 4, bias=False),
        torch.nn.BatchNorm1d(4),
        torch.nn.Linear(4, 1),
    )
    params = list(model.parameters())
    opt = torch.optim.SGD(params[:-2] if bug else params, lr=0.1)
    audit = StepAudit(model, opt)
    model(torch.randn(8, 4)).square().mean().backward()
    audit.before_step()
    opt.step()
    return audit.after_step()


def _use_color(mode: str) -> bool:
    if mode == "always":
        return True
    if mode == "never" or "NO_COLOR" in os.environ:
        return False
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous input instead of silently accepting the last value."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _validate_report(report: Any) -> None:
    """Reject malformed reports instead of claiming a strict check passed."""
    if (
        not isinstance(report, dict)
        or type(report.get("schema_version")) is not int
        or report["schema_version"] != 1
    ):
        raise ValueError("expected GradWitness schema_version 1 report")
    params, buffers = report.get("parameters"), report.get("batchnorm_buffers")
    unique, foreign = report.get("unique_parameters"), report.get("foreign_optimizer_entries")
    if (
        not isinstance(params, list)
        or not isinstance(buffers, list)
        or type(unique) is not int
        or unique != len(params)
        or type(foreign) is not int
        or foreign < 0
    ):
        raise ValueError("invalid report parameter/buffer counts")
    counts: Counter[str] = Counter()
    for row in params:
        if not isinstance(row, dict):
            raise ValueError("parameter row must be an object")
        flags, names = row.get("flags"), row.get("names")
        if (
            not isinstance(flags, list)
            or not all(isinstance(flag, str) for flag in flags)
            or len(set(flags)) != len(flags)
            or not isinstance(names, list)
            or not names
            or not all(isinstance(name, str) for name in names)
            or row.get("gradient") not in ("missing", "nonfinite", "zero", "nonzero")
            or type(row.get("optimizer_memberships")) is not int
            or row["optimizer_memberships"] < 0
            or type(row.get("trainable")) is not bool
        ):
            raise ValueError("invalid parameter row")
        counts.update(flags)
    flag_counts = report.get("flag_counts")
    if (
        not isinstance(flag_counts, dict)
        or not all(type(count) is int and count > 0 for count in flag_counts.values())
        or flag_counts != dict(counts)
    ):
        raise ValueError("flag_counts does not agree with parameter flags")
    for row in [*params, *buffers]:
        if (
            not isinstance(row, dict)
            or type(row.get("finite")) is not bool
            or (row.get("changed") is not None and type(row["changed"]) is not bool)
        ):
            raise ValueError("invalid tensor row")
        for field in ("max_abs_delta", "gradient_norm"):
            value = row.get(field)
            if value is not None and (
                type(value) not in (float, int) or not math.isfinite(value) or value < 0
            ):
                raise ValueError(f"invalid {field}")
    if not all(isinstance(row.get("name"), str) for row in buffers):
        raise ValueError("invalid BatchNorm buffer name")
    json.dumps(report, allow_nan=False)


class Violation(TypedDict):
    names: list[str]
    expected: str
    observed: str


class ExpectationResult(TypedDict):
    checked: int
    violations: list[Violation]


def check_expectations(
    report: StepReport,
    *,
    update: Sequence[str] = (),
    static: Sequence[str] = (),
) -> ExpectationResult:
    """Check every tensor selected by a case-sensitive shell pattern, once per alias group.

    Selectors match both parameters and BatchNorm buffers. Unmatched patterns or
    conflicting demands are configuration errors. Unknown movement fails either rule.
    """
    _validate_report(report)
    targets = [(row["names"], row["finite"], row.get("changed")) for row in report["parameters"]]
    targets.extend(
        ([buf["name"]], buf["finite"], buf.get("changed")) for buf in report["batchnorm_buffers"]
    )
    by_name: dict[str, int] = {}
    for index, (names, _, _) in enumerate(targets):
        for name in names:
            if not name or name in by_name:
                raise ValueError(f"empty or ambiguous tensor name: {name!r}")
            by_name[name] = index
    wanted: dict[int, bool] = {}
    for patterns, changed in ((update, True), (static, False)):
        if isinstance(patterns, str):
            raise ValueError("pass a sequence of patterns, e.g. ['head.*']")
        for pattern in patterns:
            if not isinstance(pattern, str) or not pattern:
                raise ValueError("expectations require non-empty string patterns")
            matches = {i for name, i in by_name.items() if fnmatchcase(name, pattern)}
            if not matches:
                raise ValueError(f"no tensor matches {pattern!r}")
            for i in matches:
                if wanted.setdefault(i, changed) != changed:
                    raise ValueError(f"conflicting expectations for {targets[i][0]!r}")
    if not wanted:
        raise ValueError("provide at least one update or static pattern")
    violations: list[Violation] = []
    for i, (names, finite, observed) in enumerate(targets):
        if i not in wanted:
            continue
        if not finite:
            observed = None
        if observed is not wanted[i]:
            violations.append(
                {
                    "names": list(names),
                    "expected": "changed" if wanted[i] else "unchanged",
                    "observed": "unknown"
                    if observed is None
                    else ("changed" if observed else "unchanged"),
                }
            )
    return {"checked": len(wanted), "violations": violations}


def _format_expectations(result: ExpectationResult) -> str:
    problems = result["violations"]
    status = "FAILED" if problems else "PASS"
    lines = [
        f"Step expectations [{status}]  checked={result['checked']}  violations={len(problems)}"
    ]
    for row in problems:
        lines.append(
            f"  {' = '.join(row['names'])}: expected {row['expected']}, observed {row['observed']}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="gradwitness", description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--demo",
        choices=["clean", "missing-layer"],
        help="run built-in PyTorch single-step demonstration",
    )
    src.add_argument(
        "--inspect",
        metavar="JSON_FILE",
        help="render or validate an existing GradWitness JSON report ('-' for stdin)",
    )
    p.add_argument(
        "-f",
        "--format",
        choices=["json", "table"],
        default="json",
        help="output format (default: json)",
    )
    p.add_argument(
        "-p",
        "--pretty",
        action="store_const",
        const="table",
        dest="format",
        help="shorthand for --format table",
    )
    p.add_argument(
        "--only-flagged",
        action="store_true",
        help="in table mode, display only parameters with active diagnostic flags",
    )
    p.add_argument(
        "--color",
        choices=["auto", "always", "never"],
        default="auto",
        help="ANSI color mode for table output (default: auto)",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 on any parameter flag or foreign optimizer entry",
    )
    p.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    for option, state in (("update", "change"), ("static", "remain unchanged")):
        p.add_argument(
            f"--expect-{option}",
            metavar="GLOB",
            action="append",
            default=[],
            help=f"require all matching parameters and BatchNorm buffers to {state} (repeatable)",
        )
    args = p.parse_args(argv)

    if args.inspect is not None:
        try:
            if args.inspect == "-":
                report = json.load(sys.stdin, object_pairs_hook=_unique_object)
            else:
                with open(args.inspect, encoding="utf-8") as fh:
                    report = json.load(fh, object_pairs_hook=_unique_object)
            _validate_report(report)
        except (OSError, ValueError, TypeError, OverflowError, RecursionError) as exc:
            p.error(f"failed to read report {args.inspect!r}: {exc}")
    else:
        try:
            report = demo(args.demo == "missing-layer")
        except ImportError:
            p.error("install CPU or GPU PyTorch before using GradWitness")

    expectations = None
    if args.expect_update or args.expect_static:
        try:
            expectations = check_expectations(
                report,
                update=args.expect_update,
                static=args.expect_static,
            )
        except (ValueError, TypeError, OverflowError) as exc:
            p.error(str(exc))
    if args.format == "table":
        _safe_write(
            format_report(
                report,
                only_flagged=args.only_flagged,
                color=_use_color(args.color),
            )
        )
        if expectations is not None:
            _safe_write(_format_expectations(expectations))
    else:
        output = (
            report if expectations is None else {"report": report, "expectations": expectations}
        )
        print(json.dumps(output, indent=2, allow_nan=False))

    strict_failed = args.strict and bool(
        report["flag_counts"] or report["foreign_optimizer_entries"]
    )
    return int(strict_failed or bool(expectations and expectations["violations"]))


if __name__ == "__main__":
    raise SystemExit(main())
