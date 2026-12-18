"""THE INVESTIGATOR: build a local timeline from one screened JSON case on stdin."""

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import re
import sys

MAX_BYTES = 1_048_576
MAX_ROWS = 2_000
KINDS = {"alert", "access", "change", "outage", "containment", "restore", "review"}
OUTCOMES = {"success", "failure", "unknown"}
FIELDS = {"source", "sequence", "event", "asset", "time", "kind", "outcome"}
TIMESTAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate field")
        result[key] = value
    return result


def reject_number(_):
    raise ValueError("only integers are admitted")


def reference(value, prefix):
    return isinstance(value, str) and re.fullmatch(prefix + r"-[0-9]{4,10}", value)


def utc(value):
    if (not isinstance(value, str) or not TIMESTAMP.fullmatch(value)
            or value.endswith("-00:00")):
        raise ValueError("explicit offset required")
    stamp = datetime.fromisoformat(value).astimezone(timezone.utc)
    return stamp.isoformat(timespec="microseconds").replace("+00:00", "Z")


def investigate(raw: bytes):
    if not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("case size")
    case = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields,
                      parse_constant=reject_number, parse_float=reject_number)
    if (not isinstance(case, dict) or set(case) != {"schema", "case", "records"}
            or case["schema"] != "trinite.case.v1" or not reference(case["case"], "C")
            or not isinstance(case["records"], list)
            or not 1 <= len(case["records"]) <= MAX_ROWS):
        raise ValueError("case schema")

    timeline = []
    by_source = defaultdict(dict)
    claims = defaultdict(list)
    for row in case["records"]:
        if (not isinstance(row, dict) or set(row) != FIELDS
                or not reference(row["source"], "S") or not reference(row["event"], "E")
                or not reference(row["asset"], "A")
                or type(row["sequence"]) is not int or not 1 <= row["sequence"] <= 2**31 - 1
                or not isinstance(row["kind"], str) or row["kind"] not in KINDS
                or not isinstance(row["outcome"], str) or row["outcome"] not in OUTCOMES):
            raise ValueError("record schema")
        stream = by_source[row["source"]]
        seq = row["sequence"]
        if seq in stream:
            raise ValueError("ambiguous source reference")
        entry = {**row, "utc": utc(row["time"])}
        stream[seq] = entry["utc"]
        timeline.append(entry)
        claims[row["event"]].append(entry)

    # Sort only for display. Equal timestamps do not imply a causal order.
    timeline.sort(key=lambda r: (r["utc"], r["source"], r["sequence"]))
    gaps, reversals, disagreements = [], [], []
    for source, stream in sorted(by_source.items()):
        ordered = sorted(stream)
        for left, right in zip(ordered, ordered[1:]):
            if right > left + 1:
                gaps.append({"source": source, "first": left + 1, "last": right - 1})
            if stream[right] < stream[left]:
                reversals.append({"source": source, "sequences": [left, right]})
    for event, rows in sorted(claims.items()):
        fields = []
        for field in ("asset", "kind", "outcome", "utc"):
            values = {r[field] for r in rows}
            if field == "outcome":
                values.discard("unknown")
            if len(values) > 1:
                fields.append(field)
        if fields:
            disagreements.append({
                "event": event, "fields": fields,
                "references": sorted(f"{r['source']}#{r['sequence']}" for r in rows),
            })

    return {
        "schema": "trinite.timeline.v1", "case": case["case"],
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "scope": "screened records only", "review_required": True,
        "record_count": len(timeline), "distinct_event_ids": len(claims),
        "source_ids": sorted(by_source), "asset_ids": sorted({r["asset"] for r in timeline}),
        "unknown_outcomes": sum(r["outcome"] == "unknown" for r in timeline),
        "sequence_gaps": gaps, "time_reversals": reversals,
        "disagreements": disagreements, "timeline": timeline,
        "unestablished": ["completeness", "authenticity", "causation", "attribution"],
    }


def main():
    if len(sys.argv) != 1:
        sys.exit("Usage: python scripts/tri_sec_011.py < screened-case.json")
    try:
        report = investigate(sys.stdin.buffer.read(MAX_BYTES + 1))
    except (ValueError, OverflowError, RecursionError, OSError):
        sys.exit("Case rejected. Check size, schema, timestamps and source references.")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
