# TRI-SEC-011 — THE INVESTIGATOR

**Offline timeline prototype for post-incident review.** A business has restored
a system. The operator needs to know what was reported, which records disagree
and what evidence to request next. This tool works on a manually screened,
pseudonymised event list. It needs no model, database or network.

Follow [isolation before inspection](TRI-SEC-000.md#isolation-before-inspection).
Keep original evidence and the private mapping from case references to originals
under separate local custody. Only a reviewer-approved summary crosses into this
tool. Never feed it raw logs, suspect files, commands, personal details or secrets.
The schema checks structure. It cannot establish that a reviewer screened the data.

## Try a synthetic case

Copy this example into a new file named `case.json`. The two sources report
the same restore attempt using Adelaide summer time and UTC.

```json
{
  "schema": "trinite.case.v1",
  "case": "C-0001",
  "records": [
    {"source":"S-0002","sequence":7,"event":"E-0002","asset":"A-0001","time":"2026-12-18T04:00:00Z","kind":"restore","outcome":"failure"},
    {"source":"S-0001","sequence":41,"event":"E-0001","asset":"A-0001","time":"2026-12-18T14:10:00+10:30","kind":"outage","outcome":"unknown"},
    {"source":"S-0001","sequence":43,"event":"E-0002","asset":"A-0001","time":"2026-12-18T14:30:00+10:30","kind":"restore","outcome":"success"}
  ]
}
```

From the checkout root, with Python 3.11 or newer already installed:

```sh
uv run --offline --no-project python -I -B -S scripts/tri_sec_011.py < case.json
uv run --offline --no-project python -B -m unittest discover -s tests -p test_tri_sec_011.py -v
```

The tool prints local JSON to standard output. Use a private terminal and protect
any saved report. It never writes to the input. An invalid case exits nonzero
without a partial report or reflected input in the error.

### Reading the result

| Classification | Case finding |
| --- | --- |
| OBSERVED | Source S-0001 reports an outage at 14:10 +10:30. |
| DERIVED | That time converts to 03:40 UTC. Both restore records refer to 04:00 UTC. |
| DERIVED | Sequence 42 is absent between S-0001 records 41 and 43 in this export. |
| OBSERVED | S-0001#43 reports success and S-0002#7 reports failure for E-0002. |
| UNKNOWN | Whether the restore worked, why the record is absent and what caused the outage. |
| PROPOSED | Ask the custodian for record 42, check export coverage and request an independent restore check. |

A gap could be an export filter. A time reversal could reflect clock drift.
A conflict could reflect different definitions of success. Check source clocks,
scope and case correlation before drawing conclusions. The report always requires
human review, even if all lists of discrepancies are empty.

## Input and output contract

- One UTF-8 JSON object on standard input, at most 1 MiB and 1–2,000 records.
  Use exactly the illustrated keys. Duplicate keys, floats and extra fields fail.
- Use prefixes `C-`, `S-`, `E-` and `A-` for the case, source stream, event and
  asset, respectively, each followed by 4–10 ASCII digits. Keep IDs local to
  the case. Assign a shared event ID only when a reviewer has linked observations
  to the same event. A repeated attempt gets a new ID.
- A source is one consecutive, non-resetting stream. Sequence is an integer
  from 1 to 2,147,483,647, unique within its stream. Assign a different source
  ID after a counter reset. Gaps describe internal missing ranges only.
- Use a calendar date and 24-hour time with seconds, optional 1–6 fractional
  digits and an explicit `Z` or signed HH:MM offset. Unknown offsets
  (`-00:00`), leap seconds and out-of-range UTC conversions fail.
- Kind is one of `alert`, `access`, `change`, `outage`, `containment`, `restore`,
  `review`. Outcome is `success`, `failure` or `unknown` as reported by the source.
- Output `trinite.timeline.v1` retains every accepted record, the SHA-256 of the
  exact input bytes, original times and UTC conversions. Display order is UTC,
  source, then sequence. Equal times convey no causal ordering. Reversals compare
  neighbouring available sequence numbers. The tool reports differing asset,
  kind, UTC time or known outcome per event and retains source references.
  An unknown outcome cannot settle a disagreement.
- The digest identifies the screened input alone. It does not authenticate
  the sources. No automatic attribution, determination of compromise,
  remediation, upload or certification is performed.

## HERESY-SEC research connection

QSOL-IMC credits **Dr. John Robitaille (Dr. J)** for both the independent
**HERESY-GEOM** architecture and the parallel Forman resolution package.
The original credits are preserved in HERESY-SEC's
[source lineage](https://github.com/QSOLKCB/HERESY-SEC/blob/451b201d9bc83c810298557f93eff0a880422d9e/docs/SOURCE_LINEAGE.md)
and [project notice](https://github.com/QSOLKCB/HERESY-SEC/blob/451b201d9bc83c810298557f93eff0a880422d9e/NOTICE.md).
This architectural acknowledgement implies no certification or endorsement.

The prototype adopts the idea that a reviewer should be able to locate the
observations behind a discrepancy. Follow the event and source references to
read both accounts. No HERESY-SEC code, academic text or model is bundled.

**PROPOSED** next study. Compare a simple timeline with directed action graphs
built from separately admitted, explicitly linked observations. Examine impossible
permission transitions, compare short and long windows, and bind each finding to
specific records. Keep an independent replay path. A geometry signal alone cannot
prove an attack, identify a person or grant authority. No graph engine or
HERESY-SEC adapter is active here.

For background on clocks and event coverage, see the Australian Signals
Directorate's [event logging guidance](https://www.cyber.gov.au/publication/best-practices-for-event-logging-and-threat-detection).
