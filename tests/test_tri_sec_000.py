"""Offline mandate checks. No checkpoint, benchmark or application runtime."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class SovereignPlanningTests(unittest.TestCase):
    def run_plan(self, *args):
        return subprocess.run(
            [sys.executable, "-B", "-S", "scripts/tri_sec_000.py", *args],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
            capture_output=True, text=True, timeout=10,
        )

    def test_targets_are_projections(self):
        result = self.run_plan()
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["schema"], "trinite.sovereign.planning.v1")
        self.assertEqual(plan["classification"], "DERIVED")
        self.assertEqual(plan["hardware_qualification"], "UNKNOWN")
        self.assertEqual(plan["cpu_ram_targets_gib"], [8, 16, 32])
        self.assertEqual(plan["native_parameter_ceiling"], 8_000_000_000)
        rows = plan["projections"]
        self.assertEqual([row["unique_parameters"] for row in rows], [
            125_000_000, 350_000_000, 1_000_000_000, 3_000_000_000, 8_000_000_000,
        ])
        self.assertEqual(rows[-1]["ideal_weight_bytes_by_bits"], {
            "2": 2_000_000_000, "4": 4_000_000_000,
            "8": 8_000_000_000, "16": 16_000_000_000,
        })

    def test_partial_bytes_round_up(self):
        result = self.run_plan("--parameters", "5")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["projections"], [{
            "unique_parameters": 5,
            "ideal_weight_bytes_by_bits": {"2": 2, "4": 3, "8": 5, "16": 10},
        }])

    def test_invalid_and_over_ceiling_counts_fail_without_report(self):
        for count in ("0", "-1", "1.5", "8000000001"):
            with self.subTest(count=count):
                result = self.run_plan("--parameters", count)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
