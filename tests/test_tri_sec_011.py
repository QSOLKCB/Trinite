"""Synthetic tests of the isolated, stdin-only timeline tool."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
ROW = dict(source="S-0001", sequence=1, event="E-0001", asset="A-0001",
           time="2026-12-18T14:30:00+10:30", kind="restore", outcome="success")


def case(*rows):
    return json.dumps({"schema": "trinite.case.v1", "case": "C-0001", "records": rows}).encode()


def run(raw):
    return subprocess.run([sys.executable, "-I", "-B", "-S", "scripts/tri_sec_011.py"],
                          cwd=ROOT, input=raw, capture_output=True, timeout=10)


class InvestigatorTests(unittest.TestCase):
    def valid(self, data):
        result = run(data)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, b"")
        report = json.loads(result.stdout)
        self.assertTrue(report["review_required"])
        self.assertEqual(report["input_sha256"], hashlib.sha256(data).hexdigest())
        return report

    def test_equal_instant_and_unknown_are_not_conflicts(self):
        other = dict(ROW, source="S-0002", time="2026-12-18T04:00:00Z", outcome="unknown")
        raw = case(other, ROW)
        report = self.valid(raw)
        self.assertEqual(report["disagreements"], [])
        self.assertEqual(report["unknown_outcomes"], 1)
        self.assertEqual(report["record_count"], 2)
        self.assertEqual(report["distinct_event_ids"], 1)
        self.assertEqual(report["timeline"][0]["source"], "S-0001")
        self.assertEqual(report["timeline"][0]["utc"], "2026-12-18T04:00:00.000000Z")
        self.assertEqual(run(raw).stdout, run(raw).stdout)

    def test_gap_intervals_and_clock_reversal_follow_source_sequence(self):
        late = dict(ROW, sequence=2147483647, time="2026-12-17T01:00:00.123Z", event="E-0002")
        report = self.valid(case(late, ROW))
        self.assertEqual(report["sequence_gaps"], [
            {"source": "S-0001", "first": 2, "last": 2147483646}])
        self.assertEqual(report["time_reversals"], [
            {"source": "S-0001", "sequences": [1, 2147483647]}])
        self.assertEqual(report["timeline"][0]["event"], "E-0002")

    def test_disagreements_keep_both_claims(self):
        other = dict(ROW, source="S-0002", time="2026-12-18T04:00:01Z",
                     asset="A-0002", kind="review", outcome="failure")
        report = self.valid(case(ROW, other))
        self.assertEqual(report["disagreements"], [
            {"event": "E-0001", "fields": ["asset", "kind", "outcome", "utc"],
             "references": ["S-0001#1", "S-0002#1"]}])
        self.assertEqual(len(report["timeline"]), 2)

    def test_closed_schema_no_partial_output_or_echo(self):
        marker = "PRIVATE_MARKER"
        bad = [case(), case(ROW, ROW), case(dict(ROW, note=marker)),
               case(dict(ROW, source=marker)), case(dict(ROW, sequence=True)),
               case(dict(ROW, outcome=[])), case(dict(ROW, sequence=1.0)),
               case(ROW).replace(b'"case":', b'"case":"C-0002","case":'),
               b'\xff', b'[' * 5000, b' ' * 1048577]
        for stamp in ("2026-01-01T00:00:00", "2026-01-01T00:00:00-00:00",
                      "2026-02-30T00:00:00Z", "0001-01-01T00:00:00+10:00"):
            bad.append(case(dict(ROW, time=stamp)))
        for i, raw in enumerate(bad):
            with self.subTest(i=i):
                result = run(raw)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, b"")
                self.assertNotIn(marker.encode(), result.stderr)
                self.assertNotIn(b"Traceback", result.stderr)

    def test_record_cap(self):
        rows = [dict(ROW, sequence=i + 1) for i in range(2001)]
        self.assertEqual(self.valid(case(*rows[:-1]))["record_count"], 2000)
        self.assertEqual(run(case(*rows)).returncode, 1)

    def test_documented_example(self):
        text = (ROOT / "docs/TRI-SEC-011.md").read_text(encoding="utf-8")
        raw = text.split("```json\n")[1].split("```")[0].encode()
        report = self.valid(raw)
        self.assertEqual(report["record_count"], 3)
        self.assertEqual(report["sequence_gaps"], [
            {"source": "S-0001", "first": 42, "last": 42}])
        self.assertEqual(report["disagreements"], [
            {"event": "E-0002", "fields": ["outcome"],
             "references": ["S-0001#43", "S-0002#7"]}])


if __name__ == "__main__":
    unittest.main()
