from __future__ import annotations

import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

from gradwitness import StepAudit, __version__, _safe_write, demo, format_report, main

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parent.parent


class ReportFormattingAndInspectTest(unittest.TestCase):
    """Pure-Python tests for report formatting and --inspect CLI mode."""

    def setUp(self) -> None:
        self.clean_path = ROOT / "examples" / "clean.json"
        self.missing_path = ROOT / "examples" / "missing-layer.json"
        self.clean = json.loads(self.clean_path.read_text(encoding="utf-8"))
        self.missing = json.loads(self.missing_path.read_text(encoding="utf-8"))

    def test_format_report_clean_and_flagged(self) -> None:
        clean_txt = format_report(self.clean, color=False)
        self.assertIn("GradWitness Audit [PASS]", clean_txt)
        self.assertIn("0.weight", clean_txt)
        self.assertIn("1.running_mean", clean_txt)

        flagged_txt = format_report(self.missing, color=False)
        self.assertIn("GradWitness Audit [FLAGGED]", flagged_txt)
        self.assertIn("missing_optimizer, gradient_without_update", flagged_txt)

        only_flagged_txt = format_report(self.missing, only_flagged=True, color=False)
        self.assertNotIn("0.weight", only_flagged_txt)
        self.assertIn("2.weight", only_flagged_txt)
        self.assertIn("2.bias", only_flagged_txt)

    def test_format_report_tied_names_and_nonfinite(self) -> None:
        synthetic = {
            "schema_version": 1,
            "unique_parameters": 2,
            "foreign_optimizer_entries": 1,
            "flag_counts": {"nonfinite": 1},
            "parameters": [
                {
                    "names": ["encoder.embed.weight", "decoder.lm_head.weight"],
                    "trainable": True,
                    "optimizer_memberships": 1,
                    "gradient": "nonzero",
                    "gradient_norm": 1.5e-5,
                    "finite": True,
                    "changed": True,
                    "max_abs_delta": 2.5e-6,
                    "flags": [],
                },
                {
                    "names": ["head.weight"],
                    "trainable": True,
                    "optimizer_memberships": 1,
                    "gradient": "nonfinite",
                    "gradient_norm": None,
                    "finite": False,
                    "changed": None,
                    "max_abs_delta": None,
                    "flags": ["nonfinite"],
                },
            ],
            "batchnorm_buffers": [],
        }
        rendered = format_report(synthetic, color=True)
        self.assertIn("(+1 tied)", rendered)
        self.assertIn("1 foreign optimizer entry(ies)", rendered)
        self.assertIn("nonfinite", rendered)
        self.assertIn("\033[", rendered)

    def test_safe_write_ascii_fallback(self) -> None:
        raw_bytes = io.BytesIO()
        latin_stream = io.TextIOWrapper(raw_bytes, encoding="ascii")
        _safe_write(format_report(self.missing, color=False), stream=latin_stream)
        latin_stream.flush()
        decoded = raw_bytes.getvalue().decode("ascii")
        self.assertIn("+---", decoded)
        self.assertIn("delta=0.0206", decoded)

    def test_inspect_rejects_malformed_and_inconsistent_report(self) -> None:
        for report in (
            {},
            [],
            {**self.missing, "flag_counts": {}},
            {**self.clean, "schema_version": True},
        ):
            result = subprocess.run(
                [sys.executable, str(ROOT / "gradwitness.py"), "--inspect", "-", "--strict"],
                input=json.dumps(report),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_cli_inspect_and_version(self) -> None:
        self.assertEqual(main(["--inspect", str(self.clean_path), "--strict"]), 0)
        self.assertEqual(
            main(["--inspect", str(self.missing_path), "--pretty", "--strict"]),
            1,
        )

        p = subprocess.run(
            [sys.executable, str(ROOT / "gradwitness.py"), "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p.returncode, 0)
        self.assertIn(__version__, p.stdout)

        p_stdin = subprocess.run(
            [
                sys.executable,
                str(ROOT / "gradwitness.py"),
                "--inspect",
                "-",
                "--pretty",
                "--only-flagged",
                "--strict",
            ],
            input=self.missing_path.read_text(encoding="utf-8"),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_stdin.returncode, 1)
        self.assertIn("2.weight", p_stdin.stdout)
        self.assertNotIn("0.weight", p_stdin.stdout)


@unittest.skipUnless(torch is not None, "real PyTorch required")
class TrainingTest(unittest.TestCase):
    def test_clean(self) -> None:
        r = demo(False)
        self.assertEqual(r["flag_counts"], {})
        self.assertTrue(all(p["changed"] for p in r["parameters"]))
        self.assertTrue(any(b["changed"] for b in r["batchnorm_buffers"]))

    def test_missing_layer(self) -> None:
        r = demo(True)
        self.assertEqual(r["flag_counts"]["missing_optimizer"], 2)
        self.assertEqual(r["flag_counts"]["gradient_without_update"], 2)
        self.assertTrue(all(p["gradient"] == "nonzero" for p in r["parameters"][-2:]))

    def test_zero_lr_and_unused_parameter(self) -> None:
        m = torch.nn.Module()
        m.a = torch.nn.Parameter(torch.tensor(1.0))
        m.b = torch.nn.Parameter(torch.tensor(1.0))
        m.frozen = torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)
        opt = torch.optim.SGD(m.parameters(), lr=0.0)
        audit = StepAudit(m, opt)
        (m.a * 2).backward()
        audit.before_step()
        opt.step()
        r = audit.after_step()
        self.assertEqual(
            r["flag_counts"],
            {"gradient_without_update": 1, "missing_gradient": 1},
        )
        self.assertEqual(r["parameters"][-1]["flags"], [])

    def test_tied_parameters_and_phase(self) -> None:
        m = torch.nn.Module()
        m.a = torch.nn.Parameter(torch.tensor(1.0))
        m.b = m.a
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        audit = StepAudit(m, opt)
        with self.assertRaises(RuntimeError):
            audit.after_step()
        m.a.backward()
        audit.before_step()
        opt.step()
        r = audit.after_step()
        self.assertEqual(r["unique_parameters"], 1)
        self.assertEqual(r["parameters"][0]["names"], ["a", "b"])
        with self.assertRaises(RuntimeError):
            audit.after_step()

    def test_track_step_context_manager_and_mutations(self) -> None:
        m = torch.nn.Module()
        m.active = torch.nn.Parameter(torch.tensor(1.0))
        m.frozen = torch.nn.Parameter(torch.tensor(2.0), requires_grad=False)
        foreign_param = torch.nn.Parameter(torch.tensor(3.0))
        opt = torch.optim.SGD(
            [{"params": [m.active]}, {"params": [foreign_param]}],
            lr=0.1,
        )
        audit = StepAudit(m, opt)
        (m.active * 2).backward()
        with audit.track_step():
            opt.step()
            with torch.no_grad():
                m.frozen.add_(0.5)
        r = audit.last_report
        assert r is not None
        self.assertEqual(r["foreign_optimizer_entries"], 1)
        self.assertNotIn("duplicate_optimizer_membership", r["flag_counts"])
        self.assertIn("frozen_parameter_changed", r["flag_counts"])
        self.assertIn("unmanaged_parameter_changed", r["flag_counts"])
        self.assertIn("[FLAGGED]", audit.format_report())

    def test_duplicate_optimizer_membership(self) -> None:
        # PyTorch rejects duplicate parameters across real SGD groups. Supply an
        # observed malformed group list without constructing or stepping invalid SGD.
        m = torch.nn.Module()
        m.active = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = Mock(spec=torch.optim.Optimizer)
        optimizer.param_groups = [{"params": [m.active]}, {"params": [m.active]}]
        audit = StepAudit(m, optimizer)
        (m.active * 2).backward()
        with audit.track_step(), torch.no_grad():
            m.active.add_(-0.2)
        r = audit.last_report
        assert r is not None
        self.assertEqual(r["flag_counts"], {"duplicate_optimizer_membership": 1})
        self.assertEqual(r["parameters"][0]["optimizer_memberships"], 2)
        self.assertTrue(r["parameters"][0]["changed"])
        optimizer.step.assert_not_called()

    def test_nonfinite_json(self) -> None:
        m = torch.nn.Linear(1, 1, bias=False)
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        a = StepAudit(m, opt)
        m(torch.tensor([[float("nan")]])).sum().backward()
        a.before_step()
        opt.step()
        r = a.after_step()
        self.assertEqual(r["flag_counts"], {"nonfinite": 1})
        json.dumps(r, allow_nan=False)

    def test_finite_float64_delta_overflow_is_json_safe(self) -> None:
        m = torch.nn.Module()
        m.a = torch.nn.Parameter(torch.tensor(1e308, dtype=torch.float64))
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        audit = StepAudit(m, opt)
        m.a.backward()
        audit.before_step()
        with torch.no_grad():
            m.a.fill_(-1e308)
        row = audit.after_step()["parameters"][0]
        self.assertTrue(row["finite"])
        self.assertTrue(row["changed"])
        self.assertIsNone(row["max_abs_delta"])
        json.dumps(audit.last_report, allow_nan=False)

    def test_float64_gradient_underflow_is_not_zero(self) -> None:
        m = torch.nn.Module()
        m.a = torch.nn.Parameter(torch.tensor([1.0, 1.0], dtype=torch.float64))
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        audit = StepAudit(m, opt)
        m.a.grad = torch.tensor([1e-300, 1e-300], dtype=torch.float64)
        audit.before_step()
        opt.step()
        report = audit.after_step()["parameters"][0]
        self.assertEqual(report["gradient"], "nonzero")
        self.assertGreater(report["gradient_norm"], 1e-300)
        self.assertIn("gradient_without_update", report["flags"])

    def test_sparse_grad(self) -> None:
        m = torch.nn.Embedding(10, 3, sparse=True)
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        a = StepAudit(m, opt)
        m(torch.tensor([1, 1, 2])).sum().backward()
        a.before_step()
        opt.step()
        self.assertEqual(a.after_step()["flag_counts"], {})

    def test_cli_strict(self) -> None:
        for case, code in (("clean", 0), ("missing-layer", 1)):
            p = subprocess.run(
                [sys.executable, str(ROOT / "gradwitness.py"), "--demo", case, "--strict"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p.returncode, code, p.stderr)
            self.assertIn("parameters", json.loads(p.stdout))


if __name__ == "__main__":
    unittest.main()
