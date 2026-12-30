"""Step movement checks also run on archived reports without importing torch."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from gradwitness import check_expectations, format_report, main

ROOT = Path(__file__).resolve().parents[1]


class ExpectationsTest(unittest.TestCase):
    def setUp(self):
        self.path = ROOT / "examples/clean.json"
        self.report = json.loads(self.path.read_text(encoding="utf-8"))

    def test_clean_step_can_violate_bn_freeze(self):
        self.assertFalse(self.report["flag_counts"])
        result = check_expectations(self.report, update=["2.*"], static=["1.running_*"])
        self.assertEqual(result["checked"], 4)
        self.assertEqual(
            [x["names"][0] for x in result["violations"]],
            ["1.running_mean", "1.running_var"],
        )

    def test_tied_names_checked_once_and_results_detached(self):
        self.report["parameters"][0]["names"].append("tied.weight")
        result = check_expectations(self.report, static=["tied.*", "0.weight"])
        self.assertEqual(result["checked"], 1)
        result["violations"][0]["names"].clear()
        self.assertIn("0.weight", self.report["parameters"][0]["names"])
        with self.assertRaisesRegex(ValueError, "conflicting"):
            check_expectations(self.report, update=["0.*"], static=["tied.*"])

    def test_nonfinite_never_means_static(self):
        buffer = self.report["batchnorm_buffers"][0]
        buffer.update(finite=False, changed=None, max_abs_delta=None)
        for kwargs in ({"static": [buffer["name"]]}, {"update": [buffer["name"]]}):
            result = check_expectations(self.report, **kwargs)
            self.assertEqual(result["violations"][0]["observed"], "unknown")
        self.assertIn("1.running_mean (unknown)", format_report(self.report))

    def test_pattern_typo_and_duplicate_names_fail_closed(self):
        for patterns in ([], ["0.*", "2.WEIGHT"], "", [""], "0.*", [None]):
            with self.subTest(patterns=patterns), self.assertRaises(ValueError):
                check_expectations(self.report, update=patterns)
        self.report["batchnorm_buffers"][0]["name"] = "2.bias"
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            check_expectations(self.report, update=["*"])

    def test_cli_strict_is_additive(self):
        broken = str(ROOT / "examples/missing-layer.json")
        for extra, code in (([], 0), (["--strict"], 1)):
            with redirect_stdout(io.StringIO()) as out:
                actual = main(["--inspect", broken, "--expect-static", "2.*", *extra])
            self.assertEqual(code, actual)
            data = json.loads(out.getvalue())
            self.assertEqual(data["expectations"], {"checked": 2, "violations": []})
            self.assertTrue(data["report"]["flag_counts"])

    def test_cli_repeated_and_table_violations(self):
        with redirect_stdout(io.StringIO()) as out:
            code = main(
                [
                    "--inspect",
                    str(self.path),
                    "--pretty",
                    "--only-flagged",
                    "--expect-static",
                    "2.bias",
                    "--expect-static",
                    "0.*",
                ]
            )
        self.assertEqual(code, 1)
        self.assertIn("checked=2  violations=2", out.getvalue())
        self.assertIn("2.bias: expected unchanged, observed changed", out.getvalue())

    def test_cli_does_not_print_partial_reports(self):
        with (
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()) as err,
            self.assertRaises(SystemExit) as exc,
        ):
            main(["--inspect", str(self.path), "--expect-update", "bad.*"])
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("no tensor matches", err.getvalue())
        self.assertFalse(out.getvalue())
