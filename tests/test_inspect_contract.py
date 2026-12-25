"""Regression tests for inspecting archived step reports on CPU-only systems."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import gradwitness

ROOT = Path(__file__).resolve().parents[1]


class InspectContract(unittest.TestCase):
    def test_json_roundtrip_for_both_strict_verdicts(self) -> None:
        for name, code in (("clean", 0), ("missing-layer", 1)):
            path = ROOT / f"examples/{name}.json"
            proc = subprocess.run(
                [sys.executable, "-m", "gradwitness", "--inspect", str(path), "--strict"],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, code, proc.stderr)
            self.assertEqual(json.loads(proc.stdout), json.loads(path.read_text(encoding="utf-8")))

    def test_malformed_stdin_cannot_silently_pass_or_produce_output(self) -> None:
        clean = (ROOT / "examples/clean.json").read_text(encoding="utf-8")
        malformed = [
            "null",
            "[]",
            "{",
            "{}",
            clean.replace("{", '{"flag_counts":{"x":1},', 1),
            clean.replace('"names":', '"flags":["old"],"names":', 1),
        ]
        for bad in ("false", "-1", "NaN", "Infinity", "-Infinity"):
            malformed.append(
                clean.replace(
                    '"foreign_optimizer_entries": 0', '"foreign_optimizer_entries": ' + bad
                )
            )
        for raw in malformed:
            with (
                self.subTest(raw=raw[:60]),
                patch("sys.stdin", io.StringIO(raw)),
                redirect_stdout(io.StringIO()) as out,
                redirect_stderr(io.StringIO()) as err,
                self.assertRaises(SystemExit) as caught,
            ):
                gradwitness.main(["--inspect", "-", "--strict"])
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("failed to read report", err.getvalue())
            self.assertEqual(out.getvalue(), "")
