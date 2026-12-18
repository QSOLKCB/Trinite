# Roadmap

## Sovereign security programme

**18 December 2026 · QSOL-IMC Australia.** Develop a read-only, offline assistant
that helps Australian businesses interpret their own security records on ordinary
CPUs. [THE SOVEREIGN MANDATE](TRI-SEC-000.md) defines the architecture and the
[hardware trials](TRI-SEC-000.md#cpu-targets-and-planning). The native research
programme continues independently under its existing gates.

[Winning without fighting](TRI-SEC-000.md#winning-without-fighting) applies
Blue Forge's defensive principles to THE GUARDIAN, THE BLACKSMITH and THE
INQUISITION. Each blocked operation needs a paired test showing that legitimate
business can continue.

[Isolation before inspection](TRI-SEC-000.md#isolation-before-inspection)
applies across all follow-on missions. Only a separately authorised,
verified, disposable sandbox may inspect or test suspect code. The local
assistant receives screened reports. Unavailable isolation blocks the task.

| Mission | Name | Status | Evidence required for completion |
| --- | --- | --- | --- |
| TRI-SEC-000 | **THE SOVEREIGN MANDATE** | Foundation implemented | Architecture, authority boundaries, CPU targets and tested offline weight projections. Hardware qualification remains open. |
| TRI-SEC-001 | **THE ACCOUNTANT** | Planned | Delegate exact arithmetic and units to checked operators. Test overlap, missing operands, rounding, zero denominators and conflicting results against an independent oracle. |
| TRI-SEC-002 | **THE LOGICIAN** | Planned | Track assumptions and contradictions across records. Test entailment, counterexamples and insufficient information on unseen families. |
| TRI-SEC-003 | **THE EXAMINER** | Planned | Independently check proposed answers. Measure false agreement, uncertainty and sensitivity to authority cues using paired true and false claims. |
| TRI-SEC-004 | **THE LIBRARIAN** | Planned | Retrieve approved local material with dated citations. Test offline operation and correct handling of missing, stale and conflicting sources. |
| TRI-SEC-005 | **THE APPRENTICE** | Planned | Build an admitted specialist curriculum. Compare small native models, external references and isolated adapters on fresh reasoning, retention and plain-English tasks. |
| TRI-SEC-006 | **THE GUARDIAN** | Planned | Integrate HERESY-SEC for policy decisions. Stop denied or uncertain requests. Verify [fixed YAML or XML declines](TRI-SEC-000.md#structured-response-under-pressure) on an existing agent request channel. Keep all incident details local. |
| TRI-SEC-007 | **THE BLACKSMITH** | Planned | Evaluate supplied Blue Forge verification records. Require independent evidence, preserved legitimate behaviour and reproducible regression checks. |
| TRI-SEC-008 | **THE SILICON DIET** | Planned | Compare packed CPU inference with the reference. Publish parity, memory and latency results on the 8, 16 and 32 GiB trial hosts, including failed runs. |
| TRI-SEC-009 | **THE INQUISITION** | Planned | Conduct an independent, blinded evaluation on locked families. Report unsupported conclusions, false reassurance, transfer, abstention and performance by host. |
| TRI-SEC-010 | **THE SENTINEL** | Planned | Demonstrate the complete read-only workflow offline, from a supplied record to a human-reviewed report. Verify local data control, reproducible checks and visible limitations. |

### Parallel post-incident work

| Mission | Name | Status | Evidence required for completion |
| --- | --- | --- | --- |
| TRI-SEC-011 | **THE INVESTIGATOR** | Offline prototype | [Reconstruct a timeline](TRI-SEC-011.md) from screened case summaries. Preserve contradictory claims, trace them to sources and identify gaps and time reversals. Independent case review and real-world qualification remain open. |

This tool can be tested independently of the assistant. The planned HERESY-GEOM
comparison requires a separate research protocol. For the main sequence,
start with [the overlap example](TRI-SEC-000.md#a-decision-the-system-must-handle)
for THE ACCOUNTANT. Use the full mission name in issues and receipts. Older
references to TRI-SEC-001 describe [SQLite hardening in PR #145](https://github.com/QSOLKCB/Trinite/pull/145),
a separate completed change.

Each row describes an engineering or evaluation deliverable. A negative study can
complete an investigation while leaving the capability unproven. Future training,
deployment and release decisions remain separate. Dated entries below preserve
their original scope and status at the time of writing.

## MTC-HERETIC-001 — surgical authority-conditioned false-agreement pilot (10 November 2026)

**ADDITIVE OFFLINE PILOT, NOT MODEL EXECUTION:** [MTC-HERETIC-001](MTC-HERETIC-001.md) introduces a balanced exposed truth × formal-language probe bank, independent Python scoring and an *optional* Heretic 2.x custom scorer adapter. The goal is to distinguish mathematical false agreement under fake proofs and synthetic authority cues from ordinary courtesy, correction or appropriate refusal. No default Heretic refusal suppression, new model install, weight modification, training rights admission, archive resealing, release or merge is authorized here. Future Heretic ARA execution, safety-preservation evaluation and new locked data are separate reviewed, owner-authorized phases; merged teacher recruitment and 2×2 Modelfile/harness ablation remain independent.

## Proposed research design — MTC-SCAFFOLD-ABLATION-001 (10 November 2026)

**DOCS-ONLY / proposed, not executed:** [MTC-SCAFFOLD-ABLATION-001](MTC-SCAFFOLD-ABLATION-001.md) specifies a four-arm Modelfile × inference-harness comparison for a *fixed, separately qualified teacher* (stock / profile / harness / combined). The deterministic Python oracle remains independent; any oracle-assisted application is scored separately, never as model arithmetic. Start with a strictly exposed software/transport pilot, then a frozen prospective family-level test only after exact-scope local owner authorization. A later native-weight training stage may compare unassisted model gains before/after, subject to a separate learning, rights and checkpoint protocol. **Do not treat Modelfiles or harnesses as weight training, automatically promote a candidate, or alter the frozen Qwen results.** Recruitment PR #156 remains separately reviewable and is not modified.

## Current implementation — TRI-CHAT-DB-001 explicit session persistence (9 November 2026)

**Status: implementation proposal in a separate PR after merged TRI-CHAT-001, TRI-SQLITE-001 and TRI-SEC-001.** Connect the existing rules-first local chat server and vanilla browser UI to version-1 SQLite only with **two distinct owner/user decisions**: server startup with `--enable-persistence`, and a per-browser explicit **Remember in local SQLite** choice. See [TRI-CHAT-DB-001](TRI-CHAT-DB-001.md).

Acceptance: original no-database chat request shape and tests unchanged; saved requests never trust client-provided transcript history, load a bounded SQLite tail and prune context under the existing request budget; show separate exact-vs-unverified result status; persist only completed exchanges after atomic commits; generate unpredictable session identifiers; explicit reload and logical deletion; no automatic model retries or cloud fallback. Failure to open/validate the database fails startup closed. Storage permission/backup/retention/security semantics remain TRI-SQLITE-001/SEC-001, not new research evidence. Model advice cannot authorize persistence or native training.

**After this gate:** separately review **TRI-DECIDE-001** optional d1 advisory routing comparison against the frozen rule-first baseline. Notion continues as a curated cloud index only; no raw chat upload or model training admission.



## Implemented application foundation — TRI-SQLITE-001 local persistence (9 November 2026)

**Historical planning record (implemented in merged PR #144, hardened in merged PR #145):** the standalone Python standard-library `sqlite3` persistence adapter is the approved application storage foundation. The following bullets preserve its original acceptance decisions. This is a prospective application feature, **not** native Trinite training, MTC data admission, model reasoning evidence, or permission to persist users' messages without opt-in.

- **Storage:** default application path `data/trinite.db`, **excluded from Git** by a narrowly scoped `.gitignore` rule (`/data/trinite.db` and associated `-wal`/`-shm` sidecars, backups and temporary artifacts). No database bytes, private conversations or credentials committed; choose a private, owner-writable local directory and restrict access.
- **Schema:** additive versioned migrations with `PRAGMA user_version`, parameterized SQL only, explicit transaction ownership and foreign keys. Separate `conversations`, `messages`, `route_decisions`, `tool_results`, `model_registry` and `receipt_refs` (stored metadata and identities only); define constraints and limits before use. Avoid model-provided SQL and uncontrolled extension loading.
- **Privacy/retention:** persistence **off by default** until the owner opts in; explicit session retention, listing, export and deletion semantics, no secret/raw model-output leakage into logs and **no silent training corpus admission**. Avoid claiming secure erasure simply by deleting SQLite rows; define WAL/checkpoint/backup retention and disk-forensic limitations.
- **Backup:** an explicit offline CLI backup/restore/verify workflow using SQLite's online Backup API (`sqlite3.Connection.backup()`) rather than copying a live WAL database file; backup into a fresh, owner-selected local path with no clobber, SHA-256 receipt, `PRAGMA integrity_check`, schema compatibility and restore on an isolated destination before any replacement. Document encryption at rest as an OS/storage responsibility, not a builtin guarantee of standard-library SQLite.
- **Determinism and evidence:** serialize/identify events canonically, distinguish recorded controller replay from fresh neural model inference, preserve rejected/partial outcomes, and never reinterpret old research evidence. Git/PROVENANCE remain authoritative for source-bound scientific artifacts. Notion remains an optional **cloud-hosted curated knowledge index**, not Trinite's runtime chat database.
- **Acceptance before merge:** clean migration/reopen/rollback, power-loss/interruption fault injections, WAL reader/writer and busy-timeout tests, oversized/invalid text, no-opt-in persistence, bounded rows/history, backup against concurrent writes and verified restore on a fresh file, symlink/path protections and read-only inventory tests. Document which checks are software conformance vs real host persistence tests.

**Order:** finish TRI-CHAT-001 correction and code review → TRI-SQLITE-001 new PR and owner-reviewed storage/backup protocol → optional later TRI-DECIDE-001 model routing study. This entry changes **ROADMAP.md only** and does not authorize implementation or local state mutation by itself.


## Current engineering deliverable — TRI-ORCH-001 docs-only design gate (9 November 2026)

**Owner sequencing:** create/review **documentation and invariants only** in [TRI-ORCH-001](TRI-ORCH-001.md) before any application code. The local WebUI/chat prototype is [TRI-CHAT-001](TRI-CHAT-001.md), a **separate next PR after design review/merge**. A later TRI-DECIDE-001 evaluates optional d1 routing. No live inference, model download, owner-local run, native training, new CI workflow, deployment or release is authorized by this docs-only milestone.

Proposed application roles: Trinite deterministic orchestration/authorization; optional Liquid d1-2B **advisory decision** classification; external Liquid LFM3-1.7B **generative teacher** for conversation; exact formal operator + independent oracle for verified arithmetic. d1 does **not** produce conversational answers, prove reasoning or grant authority. Rule-first local chat must be viable without d1. All external weights/teacher output remain isolated from native Trinite's random-initialized research and from MTC's separately admitted teacher corpus.

The **new prospective** [TRI-O01–TRI-O12 application invariants](INVARIANTS.md#prospective-application-orchestration-invariants-tri-orch-001) add to, not replace, TRI-I01–TRI-I14. Current MTC-001 priority and MTC-002 evidence/data decisions below remain preserved as a distinct workstream. Earlier diagnostic-first native work remains deferred, **not cancelled**; no historical experiment is reinterpreted. GAN training is not part of the chat/decision solution: for exact formal labels favor deterministic generation/oracles; adversarial testing belongs in the prototype; any GAN-based visual/audio synthetic corpus needs a separately approved future dataset proposal.


## Current priority — MTC-001 local Master Teacher Corpus (8 November 2026)

**Owner-directed scheduling change (PROPOSED for merge):** defer the diagnostic-first execution sequence below as the immediate engineering priority and develop [MTC-001's local multi-modal teacher capture pilot](MASTER-TEACHER-CORPUS-V1.md). This is a new, isolated corpus-preparation/evidence workstream, not cancellation or retrospective reinterpretation of the earlier research. It does not authorize native training, new generalisation claims, model-distillation data admission, release or publication of raw captures.

The first tranche uses separately frozen **formal** (22 tasks: modular arithmetic, GF(3) operations and context-symbol relations) and **vision** (6 deterministic synthetic image counts) tracks with independent oracle labels. Separate GitHub Actions workflows provide **hosted offline contract tests** and **explicitly approved owner-local capture**. Captures bind installed Ollama model digests, exact requests, source/protocol closure and SHA-256 manifests; responses, local logs and unmatched cases remain private and quarantined. Current TRINITE has no vision encoder, so vision outputs are external evidence only. Existing DATA/TEACHER-INTAKE rights restrictions, original experimental source/evidence identities, TRI invariants and the zero geometry-loss setting remain unchanged.

**Next decision (MTC-002, not implemented):** after independent review of a genuine local capture, freeze a larger multi-model corpus policy with source/rights checks, family-diverse generators, oracle-only controls, a privileged heldout evaluator and separate owner authorization for any student training. The attached 8 November Ollama server log provides runtime evidence only; it contains no recoverable prompt/answer pairs and is not imported as training data.

## Prior diagnostic-first development order — 26 October 2026 (deferred)

The [diagnostic-first v1 roadmap](ROADMAP-V1.md) now consolidates the 22 October
research and [subsequent findings](research/UPDATE-2026-10-26.md), including a
source-pinned shrek_GPT review. That plan remains retained for eventual resumption; the phase
contracts and historical chronology below remain preserved and authoritative
for their existing numerical, evidence and scientific gates.

1. One canonical native diagnostic workflow, using existing successful controls.
2. One useful dense task and one evidence-justified intervention.
3. Fresh confirmation before a matched ternary comparison.
4. Safe CPU inference/export, measured resources and independent reproduction.

RSH exact geometry, bounded-integer inference and the three-size capacity study
remain separate prospective tracks. Geometry loss stays zero. The proposed
workbench-versus-trained-model v1 distinction is not a release authorization or
waiver of the original Phase 9 requirements. No new model run, teacher call,
training, data intake, cap change, runtime or release is enabled by these docs.
The immutable v0.4.0 baseline remains `be4ac55b79f88be3c1a6052d5bc61f1d31be1f4a`.

**Status correction for the older “next” entries below:** the local teacher pilot
is [complete without demonstrated advantage](TEACHER-PILOT-LOCAL-EVIDENCE.md).
The [Bonsai/Needle preflight](TINY-PREFLIGHT-LOCAL-EVIDENCE.md) and
[Needle compatibility v2 attempt](NEEDLE-COMPATIBILITY-LOCAL-EVIDENCE.md) are
retained negative/blocked results, not a completed 64-call comparison. The old
proposed PR #64 number is superseded, not a pending reservation. Qwen/LFM
remains optional future work, behind native diagnosis; no silent rerun follows.

## Teacher Lab TT-001–TT-004 — separate research track (4 November 2026)

[TT-001 Teacher Lab foundation and TT-003 CUDA preflight roadmap](TEACHER-LAB-V1.md) specify the in-repository offline preflight, immutable first-party source-candidate identities and **separate dataset/weight rights records**. TT-001 does not create a training dataset or run a model. TT-002 must first admit generated formal sources and independent mathematical oracles. **TT-003 is conditional native teacher training** and, for the optional RTX 50-class GPU path, must fail closed without CUDA toolkit/runtime **12.8+**, genuine **sm_120** support, a compatible driver/PyTorch build, actual kernel execution and frozen hardware evidence; no silent CPU fallback. TT-004 distillation remains future work. The existing learning, source/evidence, CPU, licensing and release gates are unchanged; no new target run is authorized by this roadmap.

## TT-003-FIT-002 — failure-mechanism investigation (5 November 2026)

[TT-003-FIT-002 research design](TEACHER-LAB-FIT-002.md) and its
[fixed diagnostic/control matrix](TEACHER-LAB-FIT-002-DIAGNOSTICS.md)
follow the source-bound TT-003-FIT-001 three-seed training and the
[merged independent evidence review](TEACHER-LAB-FIT-001-EVIDENCE-REVIEW.md).
All three original 256-update attempts finished and **none** met the 72/72
complete-answer TRAIN fit gate (seeds 17/29/43: 23/72, 18/72, 23/72).
This **documentation-first** phase records competing EOS/termination,
check-label shortcut, vector-transformation fitting and null hypotheses;
the read-only discriminants, predeclared denominator/negative controls,
alternative explanations and a future intervention-selection gate.
These outcomes are engineering-exposed TRAIN observations, not independent
holdout generalisation. No additional optimiser updates, source-bound
run requests, authorisations, model inference, changed loss, private evidence
publication, release or TT-004 are approved. Original FIT-001 single-use
attempts remain consumed and their source/evidence identities immutable.

## TT-003-DIAG-001 — frozen teacher behaviour audit (4 November 2026)

[TT-003-DIAG-001](TEACHER-LAB-DIAG-001.md) introduces a read-only audit of all 972 admitted TRAIN rows for the original 32-update teacher checkpoint, comparing initial/final raw greedy outputs across the 128 visited and 844 unvisited inputs. It separates output length/EOS/format from exact semantic answers; it does not alter previous evidence, train a model, score scientific holdouts or permit TT-004 distillation. Target checkpoint stays owner-local, while CI uses a separate no-update forward canary.

## TT-003 — bounded native teacher producer (4 November 2026)

[TT-003](TEACHER-LAB-TT-003.md) supplies a source-bound small dense CPU teacher producer using the unchanged native optimizer, exact TT-002 training-only data and separate explicit owner approval. A real one-step CI regression is engineering conformance, not a full model-training result. The separately callable CUDA 12.8+/sm_120 preflight does not enable GPU training in the current CPU-only decoder. Frozen source, rights, failed-learner evidence and existing phase gates remain untouched.

## TT-002 — QEC GF(3) teacher curriculum (4 November 2026)

[TT-002's source-specific admission](TEACHER-LAB-TT-002.md) adds original QEC-derived GF(3) formal examples with independent nine-ket oracle checks, training-only labels, public development observations, separate privileged targets, exact rights records and cold source-bound replay. All seven circuit families remain engineering-exposed; neither fresh model generalization nor training authority follows. TT-003 remains separately gated, including the prospective CUDA 12.8+/sm_120 preflight for RTX 50-class GPU training.

## Prospective external JSON environments — 1 November 2026

The [external environment roadmap](EXTERNAL-ENVIRONMENTS-ROADMAP.md) keeps
standalone runners behind versioned observation JSON. Race simulation merged
in [PR #105](https://github.com/QSOLKCB/Trinite/pull/105); the
[queue module](QUEUE-SIM-V1.md) merged in [PR #106](https://github.com/QSOLKCB/Trinite/pull/106).
The [inventory module](INVENTORY-SIM-V1.md) merged in [PR #107](https://github.com/QSOLKCB/Trinite/pull/107).
The [qutrit decoder and noisy-syndrome adapter](QUTRIT-MODULES-V1.md) merged in
[PR #108](https://github.com/QSOLKCB/Trinite/pull/108). The generic
[sensor environment](SENSOR-NETWORK-V1.md) merged in
[PR #109](https://github.com/QSOLKCB/Trinite/pull/109). The
[music-event environment](MUSIC-EVENTS-V1.md) merged in
[PR #110](https://github.com/QSOLKCB/Trinite/pull/110). Build modules first, train later. Independent
oracles, structural family splits and controlled transfer evaluation precede
learning claims. This does not authorize implementation of future modules,
training or target runs, or displace the diagnostic-first order above.

## Preserved phase plan and research chronology

Phases 0–4 are merged. The merged OPT detour applies exact reuse and CI orchestration improvements, with independent equivalence checks and scoped timing evidence in [OPTIMIZATION.md](OPTIMIZATION.md). The following three-lane/QEC detour is implemented and measured in [COMPARISON.md](COMPARISON.md). Phase 5 remains the next geometry phase; the foundations learning-adequacy gate precedes it; fresh confirmatory evaluation and independent replication remain empirical gates. Phases 5–9 are pending. Phase numbers describe work order, not published version tags. See [PHASE-1.md](PHASE-1.md), [PHASE-2.md](PHASE-2.md), [PHASE-3.md](PHASE-3.md), and [PHASE-4.md](PHASE-4.md) for evidence and limits.

| Phase | Deliverable | Completion gate |
| --- | --- | --- |
| 0 — Contracts | Clean docs layout, stack, model/module plan, research/data/evidence boundaries | Reviewed docs-only diff; original idea/artwork retained; internal links resolve |
| 1 — Foundation | Python package, configuration validation, byte tokenizer, rights-admissible formal generator, family splits, CPU CI | Offline tokenizer/span fixtures; rights/split audits; dependency lock and bounded CI |
| 2 — Reference model | ~1.25M dense and ternary models, quantizer, bounded inspection | Shape/count assertions; masks; quantizer/gradient conformance; dense/ternary forward fixtures |
| 3 — Native training | Tiny controlled supervised runs, explicit checkpoints/resume, first PROVENANCE adapter | Frozen run settings; learning smoke; interrupted replay; pinned upstream acquisition/conformance and Trinite mapping checks in PROVENANCE; observer isolation and integrity checks |
| 4 — Geometry measurement | Trinite capture instrument and pinned QSOL-GEO-REASON cross-check | Synthetic conformance; capture identity/span/dtype checks; preregistered observation and controls |
| 5 — Controlled intervention | Frozen geometry objective and matched ablations | All lanes/controls in RESEARCH evaluated; uncertainty, extra compute, null/negative outcomes retained |
| 6 — CPU export | Packed format and offline importer/inference/inspection | Invalid-input rejection; code/logit/token/capture parity; measured CPU resources |
| 7 — Reproduction and edge evidence | Repeated runs, at least one measured laptop and one capable SBC lane | Scoped device reports and replay outcomes; no universal hardware claim |
| 8 — Conditional expansion | Larger tier and optional Unsloth/native-backend experiments | Earlier results justify resource spend; compatibility, exposure, budgets, and parity frozen |
| 9 — Release readiness and formal verification | Full source/data/weights/protocol/evidence inventory; multi-prover verification of a stable candidate; distribution and archive | Full-open checklist; scoped Lean and Isabelle/HOL proofs with implementation correspondence; pre-launch stress reports; verified publication inventory |

The Phase 3 observer gate uses the exact revision and acceptance checks in [PROVENANCE.md](PROVENANCE.md). An unavailable or incompatible upstream contract blocks that integration and Phase 3 completion; it must not be replaced with an unverified local schema. Native training performed while the observer gate is blocked remains explicitly unintegrated.

## Three-lane / QEC detour

Authorised by Trent Slade on 2026-10-09 after OPT: defer Phase 5 again to implement the dense/ternary/four-state comparison matrix and independently verified QEC task lane. The protocol is frozen at 3bc49f478ce0997b0ab46d36c79b9eb7ba7319cd, with 27 paired cells, native geometry loss zero, all failures retained and exact answer generation as primary evidence. See [COMPARISON.md](COMPARISON.md) and [COMPARISON-PROTOCOL.md](COMPARISON-PROTOCOL.md). This introduces classical quantization and generated numeric tasks, without quantum hardware or packed inference. The complete local 27-cell matrix and all six required CI jobs passed their software/integrity gates. All lanes scored 0% held-out complete answers, so weight-format selection remains inconclusive; a separately frozen learning-adequacy increment is needed before drawing comparative capability conclusions. Complete evidence is retained; independent replication and the manual hosted full matrix remain pending. Original Phase 4 negative results remain unchanged.

## Next roadmap phase

A separate [Phase 5 authorization preflight](PHASE-5-PREFLIGHT.md) now validates prospective source/data/protocol bindings, a complete paired geometry-off/on/null-control matrix, external trust-policy digest and distinct Ed25519 steward/verifier signatures. It produces only an immutable **blocked** receipt: neither a positive learning gate, full optimizer replay, independent confirmation, objective conformance, nor a geometry runner exists in this increment. No `phase5_ready` state is unlocked; measured prerequisites and explicit future authorization remain necessary.

After the foundations learning-adequacy gate is measured and passes under a separately frozen protocol, scope Phase 5's controlled intervention: freeze the differentiable objective and acceptable quality/cost margins, then evaluate matched dense/ternary geometry-off/on lanes and auxiliary-loss controls. The first Phase 4 contrasts are negative, and reversal of both paths is an orientation-invariance diagnostic; neither supplies evidence of a reasoning benefit. Any revised order-scrambling or confirmatory observation needs a new protocol frozen before its target outcomes. Geometric loss remains zero until that reviewed increment. Curriculum intake still requires a separate source-admission and evaluation/exposure increment; no wholesale repository import.

Each phase should be a reviewable increment with stated requirements, completed checks, and unresolved gates. A software fixture does not close an empirical milestone. “Implemented” and “measured” are separate statuses.

Scaling is conditional: first prove the data, semantics, and measurement procedure, then decide whether a larger parameter tier is worth training. The initial 0.5B target is not a prerequisite or an automatic promise. Formal verification comes after a stable implementation target and before launch; it cannot prove language-model reasoning or substitute for empirical evaluation.

## PR #31 ternary dynamics and PR #32 Aizawa geometry reference

**Implementation status:** [PR #31](https://github.com/QSOLKCB/Trinite/pull/31) is **merged** at `507eabffce79d4702dc6a3ce53ea73cf0635ea06`, retaining a descriptive quantizer/STE instrument without a causal learning claim. [PR #32](https://github.com/QSOLKCB/Trinite/pull/32) is **merged** at `30350e2e82c2e3e7fec913ff4d20f3faac42f7e0`, adding the separate [Aizawa synthetic geometry benchmark](AIZAWA-REFERENCE.md) under a protocol frozen first at `c7fa03d25d21d1f3526d15cb76d5c725a798724c`. The existing [immutable v0.2.0 research checkpoint](https://github.com/QSOLKCB/Trinite/releases/tag/v0.2.0) points to that exact merge commit. This status correction creates no tag or release and does not clear scientific gates.

**Order and boundary:** PR #30 and #31 have merged. PR #32 operates on a fixed **synthetic** reference and reads neither neural snapshots nor training gradients. Neither instrument authorizes geometry-on training, relaxes learning thresholds, changes the frozen quantizer, or establishes model superiority. Future activation-to-Aizawa or quantizer-to-geometry mapping would require a separate frozen protocol and independently bound inputs.

### PR #31 (merged) — Ternary training dynamics: is STE saturation suppressing useful updates?

- **Hypothesis, not a result:** The current `quantize()` uses detached absmean scale `alpha`, codes `round(W / alpha).clamp(-1,1)` and a masked surrogate passing gradients only where `abs(W / alpha) < 1`. The zero-code region is *not* intrinsically gradient dead; saturation outside the surrogate mask may prevent some weight updates. A masked gradient does not by itself establish that an update would have improved learning.
- **First deliverable:** New **read-only, CPU-only** diagnostics at frozen model/checkpoint/step identities: per-matrix ternary `-1/0/+1` occupancy, scale, normalized latent/threshold distribution, fraction inside/outside the STE support, realized gradient/update support, code transitions across predeclared steps and any non-finite/invalid cases. Distinguish upstream zero gradients from STE-masked gradients and optimizer state from observable code changes.
- **Controls and custody:** Keep the original random initialization, quantizer/AdamW/update/data path, context, geometry loss zero, and retained source closures unchanged. Pair seeds, tasks, exposure and budget with a separate dense comparator where valid. The new diagnostic must not mutate tensors, RNG or training order. Declare sampling steps and artifact schema before observing outcomes; bind exact source/model/checkpoint identities and retain all seeds/tasks, negative results, failures and resource overhead.
- **Gate:** Pass conformance and observer-on/off numerical parity; report *per-task* training/held-out eligibility under existing gates, not an aggregate-only improvement. Diagnostic correlations **cannot** prove saturation caused learning failure. Only a subsequent separately frozen intervention may compare a versioned alternative STE/scale against the unmodified baseline. Native training must not silently become QAT, teacher-distillation or packed-inference training.

### PR #32 (merged) — Aizawa attractor: controlled geometry reference benchmark

- **Reference-only implementation:** Fixed parameters `a=0.95, b=0.7, c=0.6, d=3.5, e=0.25, f=0.1`, initial `(0.1,0,0)`, interval `[0,100]`, CPU binary64 classical RK4 with 20,000/40,000 update steps and 201 inclusive sampled positions. Early refinement convergence is gated; full-horizon disagreement is descriptive. SciPy `solve_ivp(RK45)` is not a hidden runtime dependency.
- **Geometry contract:** Each 201×3 sampled trajectory satisfies the existing **at most 256 point** `geometry.points()` interface; the unchanged pinned kernel computes distance, differences, Menger curvature and alignment. The canonical request, source/runtime closure, control samples, integration stream identities and report are independently recomputed by `--verify-only`.
- **Controls:** Full native trajectory, independent seeded temporal permutations, Rademacher sign null, periodic and affine analytic controls; orientation reversal is a **diagnostic only**, not an independent shuffle null. Retain all source-bound samples and metrics. This is `SIMULATION`, not learning, reasoning or a causal advantage.
- **After PR #31:** If independently verified native dense/ternary captures are available, freeze an additional *separate* mapping to compare their geometry with the synthetic reference and PR #31's code/gradient diagnostics. Never treat Aizawa states as model hidden states without a defined mapping, exposure boundary and matched controls. ETQ-101/303 graph-walk/fibre mapping is an optional separately specified follow-up, not a positive result or default Phase 5 intervention.

**Scientific boundary:** No new held-out scoring, geometry-on objective, learner modification, format selection, Phase 5 authorization or release claim is introduced by adding this roadmap.

## Post-v0.2.0 COSMO exact-oracle, triadic and Lean research (planned)

Authorised to record for later research by Trent on 2026-10-13. Use the [immutable COSMO v0.1.0 baseline](https://github.com/QSOLKCB/COSMO/releases/tag/v0.1.0), commit `51bdc9221553b06668168d1d8c21ec245b9b6707`, as a **source-pinned mathematical donor** only after PR #32 is merged, required post-merge CI is checked, and an explicitly approved **immutable Trinite v0.2.0** tag is published. PR #32 does not vendor COSMO, install Lean, change a numerical updater or claim an empirical benefit. COSMO's MIT and Trinite's MPL-2.0 attribution obligations must be carried into any eventual copied or adapted source.

- **Independent E8/Weyl oracle:** Compare COSMO `cosmo_core/e8.py`'s exact doubled-coordinate 240-root construction, lattice tests and 240 Weyl reflections with Trinite's existing E8 and embedded D4-triality reference. Predeclare the exact vector/scale conventions; Weyl reflections are **not** the same operator as the D4 triality. Retain algebraic invariants, cross-repository Git blob/source identities, counterexamples and failure modes; do not duplicate or weaken the authoritative Trinite runtime.
- **Triadic dynamics as a measured control:** COSMO `cosmo_core/triadic.py` provides a deterministic 8×8×8 = **512-cell** `{0,1,2}` lattice, synchronous periodic-neighbour updates, reproducible seeded states, loop closure and state entropy. Test whether its independently specified dynamics provides a useful *reference/null* for the PR #31 `{-1,0,+1}` occupancy/transitions and PR #32 geometry, **only after** freezing a sign-to-trit map, zero semantics, a bounded 512-cell-to-≤256-sample projection, paired seeds, nulls, comparison metric and source/exposure ledger. The lattice is neither a Trinite neural layer nor evidence of reasoning.
- **Lean theorem/implementation correspondence:** Source-pin COSMO `cosmovirus.lean`, Lean 4.33.1 and its Mathlib/trust policy. Its formal `(1,-2,1)` integer second-difference annihilation and six-state symbolic transition results can inform independently checked **integer** or finite-state specifications, with explicit tests translating those definitions to Trinite. They do **not** prove binary64 RK4, the Aizawa attractor, neural hidden-state dynamics, Trinite's surrogate-gradient behaviour or generalization.
- **Later export resilience:** COSMO's SECDED, ternary repetition-code and deterministic bytes↔DNA/FASTA storage can supply scoped corruption/recovery *software* controls for the future Phase 6 CPU export. Do not mistake error correction for cryptographic custody or biological evidence.
- **Claim maturity:** Preserve COSMO's **FORMAL / COMPUTATIONAL / SCIENTIFIC / HYPOTHESIS / SYMBOLIC** distinctions, explicit falsification and all negative outcomes. A later separate protocol must be source frozen before observing Trinite learning outcomes, with no Phase 5 authorization inherited.

**Checkpoint boundary:** The existing immutable `v0.2.0` checkpoint at
`30350e2e82c2e3e7fec913ff4d20f3faac42f7e0` is preserved. COSMO integration
remains planned and needs its own scoped source/rights/protocol review and
applicable evidence. The existence of a source checkpoint changes no empirical
gate and does not itself authorize a new experiment or release.

## Planned training corpus and curriculum

Status: curriculum approved by Trent Slade on 2026-10-09. The first short generated pack is implemented and measured in FOUNDATIONS; its dense-learning gate failed. Broader corpus preparation, admission and training remain pending. Teach short, verified basics first, then introduce curated first-party material and scale only after measured results. This section does not import data or extend the current Phase 3 training-conformance task.

| Tier | Source | Training target | Admission / evaluation gate |
| --- | --- | --- | --- |
| 1 — Foundations | Independently verified generated arithmetic, logic, short sequences, and basic vector/matrix operations | Correct answers, structured completion, and simple transformations | Formal verification, content identities, and family-held-out evaluation; visible software fixtures remain conformance data |
| 2 — YAML | A new generated YAML stress corpus | Structure, indentation, types, validation, and minimal repairs; harder cases introduced gradually | Pin YAML version/parser and resource limits; verify answers with that oracle; keep valid/invalid variants and repair counterparts in the same family |
| 3 — Epistemic discipline | Selected public [QSOL-SUBSTRATE](https://github.com/QSOLKCB/QSOL-SUBSTRATE) contracts and source-bound records | Distinguish known, retrieved, inferred, unknown, conflicting, and fictional claims; preserve claim maturity | Pin source revision/record hashes and metadata; select stable interpretation rules for training; deliver changing project facts through retrieval |
| 4 — Contextual language | Curated [AUSTRALIAN-FOR-AIS](https://github.com/QSOLKCB/AUSTRALIAN-FOR-AIS) training examples | Banter, understatement, ambiguity, and context-dependent meaning | Preserve benchmark/pilot evaluation sets; create separate training examples and group related context contrasts; preserve annotation uncertainty |

AUSTRALIAN-FOR-AIS currently documents 60 synthetic pilot prompts awaiting human annotation. They are not human-labelled gold training targets. Referenced comedy programmes and other third-party works remain research references rather than automatically admitted dialogue.

The authorised data-policy addition is **Trent's own material explicitly approved for training**, alongside the existing eligible formal/public-domain inputs. Before importing it, reflect this category consistently in DATA and the affected invariants and record the author/rights holder, permission scope, supporting evidence, immutable source identities, transformations, and split/exposure audit. Repository ownership is not a blanket admission of bundled third-party material or private records.

Each source must be selected at file/record level rather than dumped wholesale. Maintain separate training, validation, and fresh confirmatory evaluation families; benchmarks used for training or tuning cannot also support an uncontaminated generalisation claim. QSOL-SUBSTRATE mutable facts should retain source/date context rather than becoming timeless memorised assertions.

At the initial roughly 1.25M parameter tier, target narrow completion, classification, and transformation tasks. Establish reproducible learning and held-out behavior before broader language training, larger parameter tiers, or the conditional 0.5B goal. Curriculum acquisition requires a separately reviewed training/data increment after this Phase 3 conformance gate; expansion remains conditional in Phase 8.

## Foundations reference intake

Suggested by Trent on 2026-10-09: [Codecademy linear-algebra cheatsheet](https://www.codecademy.com/learn/dsml-math-for-machine-learning/modules/math-ds-linear-algebra/cheatsheet) and [quanghuy0497/Cheatsheet-collection](https://github.com/quanghuy0497/Cheatsheet-collection/tree/19a000df986efad76cefabdd7544b00dee21baad). These are curriculum-planning references, not admitted training data or changes to the completed comparison protocol. The collection is an index of material from multiple authors; inspect each original source and its rights separately.

Use the topic map to design our own short numeric examples: vector addition/scaling, dot products, matrix shapes/products, identity/permutation operations, and small exact linear systems. Build labels with independent bounded integer/rational oracles, retain generation/admission evidence, and group related examples and transformations into the same split family. Keep ordinary integer/rational algebra distinct from GF(3) and packed-ququart algebra. Probability and optimisation topics can follow after the basic exact-answer/EOS gates succeed. Third-party explanations, sheets and bundled examples require separate file-level admission before any training use.

## Repository-informed learning-adequacy increment

Trent requested intake of the QSOLKCB scan on 2026-10-09. Candidate revisions,
concrete tasks, source boundaries and evaluation limits are recorded in
[RESEARCH.md](RESEARCH.md#qsolkcb-repository-intake-research). This is a planned
increment before Phase 5, implemented in [FOUNDATIONS.md](FOUNDATIONS.md), with scoped numeric admission
and a separately frozen protocol. Its empirical gate is reported there. It does not change the frozen comparison experiment or admit a
repository wholesale.

| Order | Proposed addition | Completion gate |
| --- | --- | --- |
| 1 — Short foundations | HERESY-API arithmetic/fraction normalization; CONSTRAINT-SHIFT count/sum/squares; LATTICE address parsing, role mapping and traversal | File-level admission; new bounded examples; independently checked labels; semantic-family splits; frozen train and held-out exact-answer/EOS learning gates |
| 2 — Structure and errors | QSOL-MACH typed-contract classification and the generated YAML stress corpus; RUNE rounding/overflow tasks | Frozen error precedence, parser/numeric rules and limits; invalid-input coverage; related valid/invalid/repair examples grouped |
| 3 — Exact linear algebra | Small vector/matrix operations, E8 finite integer transformations and a narrow SONIFICATION rational/polynomial subset; TFT as a topic reference | Independent exact oracles; orbit/transformation grouping; measured learning before increasing task length or model size; approximate float diagnostics kept separate |
| 4 — Epistemic/context assessment | Fresh synthetic QSOL-ARK and QSOL-SEMANTIC-RELAY task families alongside QSOL-SUBSTRATE; later WHOAMI Gauntlet-style assessment | Evaluation answer keys excluded from training; real/absent/corrupt-context controls; unknown/contradictory evidence scored explicitly; visible donor fixtures remain conformance references |
| Separate engineering gate | Pinned PROVENANCE research-manifest integration; RUNE CPU export/resource patterns in Phase 6 | Upstream canonical/schema conformance and retained source/adaptation evidence; exported numerical parity and measured resources; no inferred truth, rights certification or speedup |

First establish useful learning on the short pack with an explicit preregistered
budget and thresholds. Then compare dense, ternary and four-state lanes using
matched inputs, initialization and training budgets, retaining all failures.
The thresholds and budget are frozen in [FOUNDATIONS-PROTOCOL.md](FOUNDATIONS-PROTOCOL.md). The measured 27-cell foundations run retained a blocked dense-learning gate; no held-out scoring was unlocked.
Preserve the initial null/inconclusive comparison and freeze a new request for
changed sources; changed tasks or scientific settings require a separately frozen
protocol. Keep Phase 5 intervention and larger-tier expansion conditional on
these measured gates.

The foundations implementation shares the native update loop, independently
checks new finite labels and prompt carriers, retains a source-bound training
decision and prevents held-out evaluation if dense learning fails. Software
conformance does not close the empirical gate; see [FOUNDATIONS.md](FOUNDATIONS.md).
YAML, typed contracts, linear algebra and geometry intervention remain later work.

The first foundations run is measured and integrity-verified, but **not
learning-adequate**. All nine dense cells fail at least one training task.
Held-out evaluation and format selection remain blocked. The next increment
is training-only convergence/stability development followed by a separately
frozen learning protocol; Phase 5, structure/algebra expansion and scaling
remain conditional. Preserve this blocked result alongside the earlier null
comparison. [FOUNDATIONS.md](FOUNDATIONS.md) retains the counts and evidence.

## Tail-end reproduction, verification and distribution

Requested by Trent after merging PR #8. These are planned deliverables, not
completed integrations or evidence that the failed learning gate passed.

| Placement | Deliverable | Completion gate |
| --- | --- | --- |
| Phase 7 — Accessible reproduction | Google Colab Free and Kaggle CPU notebooks; no GPU requirement | Commit-pinned source and hash-locked CPU dependencies; small inspect/audit/replay examples; clean-session execution on both providers; explicit environment differences, resource limits and downloadable evidence |
| Phase 7 / pre-launch — Independent stress | qBraid agent handoff in [QBRAID.md](QBRAID.md), updated for the stable candidate | Bounded CPU jobs, pinned agent/runtime/source, negative cases, complete failure retention and independent reproduction; human review of findings |
| Phase 9 — Formal software verification | Lean plus Isabelle/HOL for selected exact software contracts | Fixed release-candidate revision, explicit specifications/assumptions/trusted bases, checked proofs without unresolved proof holes, and tests or translation connecting specifications to implementation |
| Phase 9 — Hugging Face | Stable weights and model card, with optional permitted promotion | Owner chooses namespace/visibility; rights and current platform terms reviewed; safe tensors, model/config/tokenizer/source identities, reproduction instructions and honest limitations; verified download parity before public announcement |
| Phase 9 — README access | Centered notebook links and real version, CI and DOI badges directly below the logo | Targets actually exist and resolve; CI describes the named workflow, version names a real release, DOI names its deposited immutable archive; no placeholder success or DOI badges |

The notebooks use existing modules and bounded commands, rather than a second
training implementation. Keep interactive CPU demos small enough to recover
from interrupted sessions; full experimental matrices are explicit separate
runs. Colab's free resources are variable and not guaranteed. Check current
Kaggle settings/quotas at execution; record what actually ran. Do not use free
notebook hosts as persistent model-serving or background agent infrastructure.

Formal scope starts with tokenizer round trips, family split separation,
quantizer code/threshold laws, checkpoint consistency, archive path collision
rejection and evidence-gate state transitions. Lean and Isabelle/HOL provide two
proof environments; agreement on a specification alone does not verify Python,
PyTorch, filesystem behavior or floating-point kernels. Require a concrete
implementation correspondence argument and disclose those remaining trusted
components. TLA+ may supplement the gate/orchestration state machine if useful;
Rocq, F* and Why3 remain alternatives if a specific implementation boundary
justifies them. Avoid multiplying tools without a proof obligation.

Sources: [Colab FAQ](https://research.google.com/colaboratory/faq.html),
[Kaggle notebooks](https://www.kaggle.com/docs/notebooks),
[qBraid Lab](https://qbraid.com/lab),
[Hugging Face model cards](https://huggingface.co/docs/hub/model-cards),
[Hub terms](https://huggingface.co/terms-of-service),
[Lean theorem proving](https://lean-lang.org/theorem_proving_in_lean4/) and
[Isabelle overview](https://isabelle.in.tum.de/overview.html).

## Training convergence development

The next training-only diagnostic is implemented in [CONVERGENCE.md](CONVERGENCE.md),
with a separately frozen [protocol](CONVERGENCE-PROTOCOL.md). It retains all
dense learning-rate candidates and never selects a new learning protocol or
unlocks held-out scoring automatically. Phase 5 remains conditional.

The complete convergence development matrix is measured and verified: 27 dense
cells, no worker/aggregate errors, and no candidate passes every training task
across all seeds. Lower-rate arithmetic/lattice improvements do not close the
fold gate. The next increment needs a separately frozen training budget/schedule
or curriculum decision before another learning/evaluation protocol. Complete
counts, failures and retrieval instructions are in [CONVERGENCE.md](CONVERGENCE.md).
Held-out scoring and Phase 5 remain blocked.


## Training budget development and game-theory curriculum

The next training-only budget increment is implemented in [BUDGET.md](BUDGET.md)
under its separately frozen [protocol](BUDGET-PROTOCOL.md): nine dense cells,
constant 0.001 and four times the prior updates, with replayable checkpoints at
every milestone. Held-out evaluation, format selection and Phase 5 remain gated.

Trent also requested game theory. The introductory [exact numeric pack](GAME-THEORY.md)
and independent oracle are implemented; teaching/training is a separate pending
curriculum protocol. Progress from payoff comparison and best responses through
strict dominance and pure Nash equilibria, then independently checked rational
mixed-strategy/minimax tasks and bounded repeated games. Keep symmetry-related
games in one split family and retain ties/no-pure-equilibrium cases. A claim of
strategic advantage requires scoped, fresh evaluation and comparator evidence.

QEC geometry, ETQ and UFT-ID 3.0 are recorded in [RESEARCH.md](RESEARCH.md#qec-geometry-etq-and-uft-id-intake).
Exact algebra/invariant tasks can precede a geometry-feature experiment after
learning succeeds. E8 features, harmonic observation, neural representations,
finite decoder games and physical quantum behavior require separate contracts
and evidence. Lean proofs of an observation specification do not verify a neural
model or the Python implementation automatically.


## Ethics and public-domain narrative intake

Trent requested an [ethics crash course](ETHICS.md) and reality/narrative
separation, using Asimov's laws as a fiction discussion reference and Harvard's
public-domain collection as a potential source. Curriculum preparation is
planned alongside game theory: evidence/fiction classification, consent/privacy,
conflicting duties, uncertainty, safe alternatives and escalation, followed by
fresh human-reviewed scenarios. It is not an admitted or trained ethics corpus.

The [Harvard intake review](ETHICS.md#harvard-public-domain-intake) records access
and rights boundaries. Select bounded exact editions with source, rights,
acquisition, OCR and exposure receipts before admission. Keep
real and fictional contexts explicitly labelled, and preserve disagreement in
ethical rubrics. Pre-launch stress and formal software verification cannot
substitute for this behavioural evaluation.

The [curated public-domain shortlist](PUBLIC-DOMAIN.md) proposes Mill, Kant (Abbott translation), Boole and Shelley for later small, source-bound ethics/logic/narrative intake. Exact editions, file identities, Australian rights, transformations and exposure gates precede admission; none enters the current training experiment.

The [Australian shortlist](PUBLIC-DOMAIN.md#australian-source-candidates) adds
Lawson, Banjo Paterson, Miles Franklin and Catherine Helen Spence for historical
Australian language, figurative interpretation and narrative perspectives.
Begin with bounded Lawson stories alongside separately admitted modern material.
Exact editions, contributor rights, transformations and distribution/exposure
review remain prerequisites; these are source candidates, not downloaded,
admitted or trained books.


The complete budget-development matrix is measured: all nine cells passed every
final per-task **training-only** check, with all milestone predictions/losses
verified against retained models. Prefix and one full same-host replay checks
are retained in [BUDGET.md](BUDGET.md). This resolves the exposed training floor
for the chosen longer dense budget, not held-out learning adequacy. The next
reviewable increment is implemented in [LEARNING.md](LEARNING.md), with a
separately frozen learning/evaluation protocol, matched lanes and this explicit
budget decision. Its corrected complete 27-cell run scored held-out examples, but every dense seed failed at least one per-task learning gate. Arithmetic/fold generalization stays low; lattice’s 80% aggregate hides traversal failure. Format selection and Phase 5 remain blocked. The next increment requires a separately frozen curriculum/generalization decision; curriculum training remains pending. Earlier negative and
blocked evidence stays preserved.

## Generalization diagnosis and scalar curriculum decision

The next separately frozen increment is implemented in
[GENERALIZATION.md](GENERALIZATION.md) under
[GENERALIZATION-PROTOCOL.md](GENERALIZATION-PROTOCOL.md): fresh read-only
verification of the complete corrected learning matrix, per-task/carrier
coverage and EOS/component diagnostics, and independently checked scalar
fold/traversal preparation over unchanged family splits. Arithmetic remains an
unchanged-text control. Diagnostic observations are descriptive; no new model
is trained in this increment.

The next training experiment must freeze its matched budget, exposure schedule,
checkpoint profile and per-task gates before outcomes. It should measure the
scalar curriculum and subsequently test original composed outputs under a
separately declared protocol. Correlated projections cannot count as independent
samples, component credit cannot replace exact-answer/EOS gates, and unseen
answers/vocabulary observations cannot establish a causal explanation of failure.
Phase 5, format selection, structure/algebra expansion and scaling stay blocked.

The diagnostic is now measured and retained: all 27 parent cells freshly verified,
with the 1,306-file parent inventory unchanged. Dense fold count components
reached 311–319/320 while complete answers remained 0–37/320; traversal stayed
0/8 and all dense held-out errors were wrong-answer rather than EOS failures.
All 27 lanes/cells remain in the report. This does not close learning adequacy;
the subsequently frozen scalar training experiment is reported below.

## Matched scalar curriculum learning

The next separately frozen training increment is implemented in
[SCALAR-LEARNING.md](SCALAR-LEARNING.md), under
[SCALAR-LEARNING-PROTOCOL.md](SCALAR-LEARNING-PROTOCOL.md). It trains the prepared
scalar corpus in all 27 matched fresh CPU cells with 4,096 updates, fixed parent/
projection exposure, safe checkpoints and fresh verified per-task gates. Arithmetic
texts remain the control. Original composed outputs are outside this experiment;
their assessment requires a separately declared protocol. Scalar success cannot
close composed learning adequacy, select a format or unlock Phase 5.

All 27 training workers completed. Dense arithmetic and lattice passed their
training tasks in every seed, but fold sum reached 934/1,150, 868/1,150 and
882/1,150, below the unchanged 90% training gate. The verified matrix decision
therefore blocked every held-out model call. The complete negative result,
checkpoints, update histories, receipts and exact producer closure are retained
with this increment. Nine arithmetic control payloads and normalized histories
match the earlier learning run exactly on the same host.

The next learning increment needs a separately frozen training-only decision
about fold-sum exposure or budget before further outcomes. Original fold-tuple
and traversal-address assessment still needs its own protocol. Geometry
intervention, format selection, broader corpus admission and release remain
blocked; this result does not justify proceeding directly to Phase 5.


## Separate external reference observation

The [reference geometry increment](REFERENCE-GEOMETRY.md) compares internal
activations from retained Trinite arithmetic training with pinned open-weight
Qwen stock and a SYSTEM-only Modelfile-derived profile. It adds byte audits, an
independent exact arithmetic oracle, fresh worker replay and separate closed
PROVENANCE bundles. Routine CI uses tiny simulations; pretrained model pilot
evidence is reported separately. These visible training probes do not establish
learning adequacy, matched compute or generalization. The fold-sum scalar gate,
held-out scoring, geometry intervention and Phase 5 remain blocked.

The retained pretrained pilot completed all three conditions with exact paired
fresh-worker capture/output replay, independent arithmetic checks and four
verified closed PROVENANCE bundles. The lossless packet includes exact producer
source and all captures; stock/profile final-state CKA was 0.996344 while output
format changed. This small descriptive result does not unlock later phases.

## Training-only fold-sum exposure development

The next reviewable increment is implemented in [FOLD-EXPOSURE.md](FOLD-EXPOSURE.md)
under a separately frozen [protocol](FOLD-EXPOSURE-PROTOCOL.md). Nine dense cells
compare fixed sum multiplicities 1, 2 and 4 over unchanged scalar examples and
4,096 updates. All count/sum/squares training gates and candidates are retained.
All nine cells completed and freshly verified; no candidate passes every
training task in every seed. Extra consecutive sum exposure reduces sum accuracy
in every seed and the 4× schedule also fails squares. All three 1× controls match
prior model/AdamW, history and prediction bytes exactly. There are no held-out
model calls or automatic schedule selection. Any subsequent learning or composed assessment needs a separate
protocol. Phase 5, format selection and scaling remain blocked.


## Training-only fold-order control

Following the negative fold-exposure result, the next separately frozen
training-only increment is implemented in [FOLD-ORDER.md](FOLD-ORDER.md), under
[FOLD-ORDER-PROTOCOL.md](FOLD-ORDER-PROTOCOL.md). Six dense cells compare parent
grouping with deterministic mixed-task order, preserving exactly eight visits
per example and equal total scored targets. The shared 3,450-update budget is an
explicit new decision, not a relabelling of the preceding 4,096-update evidence.
All six cells completed and freshly verified without worker or pairing errors;
both orderings fail the sum training gate in every seed while passing count and
squares. Mixed order improves one seed and worsens two. No schedule is selected.
A new separately frozen training-only decision must precede further outcomes. Held-out and composed assessment, format
selection, scaling and Phase 5 remain blocked.


## User-authorised finite maths pilot

Requested by Trent Slade after PR #18 on 2026-10-09. [MATHS.md](MATHS.md) implements a separately frozen finite maths/linear algebra corpus and paired arithmetic-control training pilot. This explicit new scope permits exploratory held-out diagnostics for its own protocol while historical fold-sum and composed adequacy remain blocked. It selects no format and unlocks no geometry phase or scaling; Both complete pilots are measured and retained. The corrected pilot improves over the arithmetic control in both seeds, but only one seed beats the overall majority baseline and arithmetic retention regresses. Unique-system solving remains mixed. Learning adequacy and drift prevention are unresolved; historical gates stay blocked.


## Fixed arithmetic rehearsal development

After PR #19, the next separately frozen learning increment is [MATHS-RETENTION.md](MATHS-RETENTION.md): repeat the pooled maths pilot and compare four arithmetic/four maths examples in each batch with the same two seeds and update budget. All four cells completed and freshly verified. Rehearsal passes the arithmetic training criterion in both seeds but reduces maths accuracy; all maths training criteria remain failed. Both pooled safe tensors, histories and predictions reproduce PR #19 exactly. Actual visits, targets and training criteria remain visible. The reused test diagnostics are exploratory. No schedule is selected and historical learning adequacy, composed assessment, format selection, scaling and Phase 5 remain blocked.

## Planned retention audit and joint-learning budget comparison

Requested by Trent on 2026-10-12 after review of
[PR #21 at 84b54d2](https://github.com/QSOLKCB/Trinite/pull/21).
Status: assurance PR #21 merged; the next separately frozen budget comparison is
implemented in [MATHS-RETENTION-BUDGET.md](MATHS-RETENTION-BUDGET.md), with production
outcomes measured below. Software
verification, training performance, fresh generalization and release readiness
are separate decisions. A successful replay does not clear an accuracy gate.

The supplied independent review reports a complete four-cell production rerun
on Ryzen/AVX2 with exact within-host optimizer replay and read-only verification,
but its delivery contains the report alone. Preserve the complete audit as a
lossless source-bound archive before treating those local records as a published
evidence package: experiment request/digest, independently retained external
verification request/digest, replay summary, all model/AdamW payloads, histories,
predictions, custody, logs and an immutable member inventory. Retain the original
EPYC/AVX512 producers and negative results unchanged. Different host counts do
not justify changing an archived environment fingerprint.

The next learning question is whether a larger balanced-rehearsal training
budget improves finite maths learning while preserving arithmetic training
performance. Freeze the protocol and publish its producer before target outcomes.

| Arm | Updates | Arithmetic visits | Maths visits | Seeds |
| --- | --- | --- | --- | --- |
| Balanced rehearsal control | 4,096 | 16,384 | 16,384 | 0, 1 |
| Balanced rehearsal candidate | 8,192 | 32,768 | 32,768 | 0, 1 |

Both arms use the same four-arithmetic/four-maths batch composition, admitted
corpus, native initialization, model, optimizer and constant learning rate.
Rerun both arms under one new producer and declared environment. Freeze resource
limits, diagnostic/checkpoint schedule and stop conditions in advance. Doubling
updates increases both corpora's exposure and extends the optimizer trajectory;
this tests the larger-budget recipe, not the causal effect of maths exposure
alone, and is not a compute-matched superiority comparison.

The current flat v1 `BudgetPlan`/`MathsPlan` rejects more than 4,096 updates.
Introduce a separately versioned plan/protocol and complete runtime source
closure; preserve the frozen v1 plan, fixtures and evidence. Reuse one
authoritative updater, scorer, admission operation and safe tensor reader.

Predeclare joint-training acceptance as at least 90% complete canonical
answer-plus-EOS accuracy in each of the four arithmetic and 12 maths tasks, in
every candidate seed. Use exact admitted task counts and integer thresholds;
for arithmetic each task needs at least 60/66. All expected control and candidate
cells must complete and verify for a complete matrix, while scientific failures
and negative contrasts remain visible. Require all six v2 checks, including
complete optimizer replay, for every full-replay claim. Retain actual visits,
scored targets/input tokens, unique training diagnostics, majority comparisons,
singular/unique solve counts and drift diagnostics.

Recipe development and selection are training-only. Existing reused test
diagnostics remain exploratory and cannot select the budget, ratio, checkpoint
or winning seed. Prepare a genuinely fresh family-level confirmation protocol
before later capability comparisons, with independent exact labels, exposure
history and declared singular/unique-system and rational-solving coverage.
Resplitting public examples is not a fresh benchmark.

Original fold-sum and composed-answer adequacy need their own frozen experiments.
Finite maths success cannot silently replace those tasks. Phase 5 still needs
original learning adequacy and a separately reviewed geometry objective,
quality/cost margins, matched geometry-off/on arms and controls. Format
selection, scaling, independent replication, CPU export and release remain
separate gates. Replace proposal language with actual verified outcomes after
execution, including negative results; no candidate success is promised.

The budget comparison is now measured: all four cells completed and passed all
six replay/custody checks without pairing or worker errors on the newly declared
Xeon/AVX512 host. Arithmetic passes all training tasks. Maths aggregate counts
increase from 975 to 1,206 and 1,074 to 1,269 out of 1,998, but every maths task
fails its 90% gate in both candidate seeds. No budget is selected; joint learning
acceptance remains false. The complete source-bound packet and exact producer
are retained in [MATHS-RETENTION-BUDGET.md](MATHS-RETENTION-BUDGET.md). A new separately
frozen training-only decision is needed before further learning outcomes. Fresh
confirmation, original fold/composed adequacy, format selection, geometry,
scaling and release remain separate blocked gates. The originally reported full
Ryzen audit still requires its own producer/artifacts; these new records do not
replace it.

## Task-balanced maths scheduling increment

After merging PR #23, Trent selected further learning development on 2026-10-12.
The next separately frozen [training-only increment](MATHS-TASK-BALANCE.md)
compares ranked maths-row cycling with equal task visits at 8,192 updates in
both arms, seeds 0 and 1. Four arithmetic/four maths slots per batch, native
initialization, model, optimizer, diagnostic view and final-checkpoint rule stay
fixed. Task frequency and ordering change together; token exposure is measured,
not matched. No held-out outcomes inform this recipe or select a winner.

The implementation retains all six assurance checks and lossless evidence,
with the same every-task/every-candidate-seed 90% joint-training gate.
[PR #29](https://github.com/QSOLKCB/Trinite/pull/29) subsequently reported all
four research cells complete, with small aggregate maths gains but ten maths
tasks still failing. Its additional archival replay remains labelled in
progress, and the complete original packet and independent commitments have
not been located in the inspected evidence. See the
[attributed counts and closure checklist](MATHS-TASK-BALANCE.md#reported-matrix-and-unresolved-archival-closure);
the historical archival obligation is unresolved, not closed by a later study.
This increment does not clear original fold/composed adequacy, fresh confirmation, Phase 5, format,
scaling or release gates. Previous negative results and producers stay intact.

## Exact recursive 3×3×3 geometry scaffold

Requested by Trent on 2026-10-12. The separately frozen [integer-only lattice scaffold](LATTICE-SCAFFOLD.md)
implements a bounded Menger-style 20/27 retention rule at depths 0–3,
parent/child occupancy identities, face adjacency and read-only source-bound
verification. **This is an analytic address/graph reference, not a neural
mapping or enabled geometry loss.**

The mask, recursion depth, integer coordinate/index order, parent groups,
face adjacency and resource ceiling are now fixed in lattice protocol v1;
the scaffold is deterministically reconstructible without training or Torch.
Other masks or control geometries require separate versioned specifications.

The next separately frozen [activation-to-lattice observation](ACTIVATION-LATTICE.md)
uses the exact previously retained *trained native* reference capture packet,
fixed signed 64→3 projection, calibration restricted to the first source family,
and second-family measurement. It compares 20-anchor/edge-matched Menger,
nonrecursive, shuffled-topology and random-anchor conditions. This
**retrospective, training-exposed** experiment is exploratory rather than
prospective or independent, and does not train a neural mapping. Equal/negative
results and every control remain visible. A visually orderly mapping does not
establish reasoning or a mechanism; Phase 5 geometry loss stays zero until
fresh learning adequacy and a separately reviewed intervention protocol.

## Future RES=RAG / CSNP measurement integration

Requested by Trent on 2026-10-12. Evaluate
[RES=RAG / CSNP v1.1.0](https://github.com/QSOLKCB/res-rag/releases/tag/v1.1.0),
pinned to commit `053bf73d7493ec745f31806a99e522e9818c0f27`, as a future
operational measurement and receipt reference. Its RES/RAG names denote
receptive/context-grounded and generative dynamics in that specification.
Status: planned research adapter; no new training mechanism or calibrated
control is enabled.

A Trinite study must define its own observable proxies for the two states,
their common representation space, ground metric, Wasserstein estimator,
sampling windows and local calibration before measuring discrepancy. Bind
layer/token selections, any projection or lattice-anchor mapping, input/output
identities and temporal alignment in a versioned metric profile. Compare the
recursive scaffold with the matched alternative mappings rather than assuming
that the donor theory explains model behavior.

Retain signed temporal displacement `T_RAG - T_RES` separately from its
absolute magnitude, with explicit clock/units and missing-data rules. Keep
provenance-labelled research claims separate from operational thresholds;
values such as 0.42, 0.66 and approximately 2.14 need explicit reproducible local
calibration before any control use. Freeze any positive rate-pressure
denominator floor and its reciprocal-time units.

A future adapter should test the pinned RFC 8785/JCS SHA-256 receipt semantics,
version compatibility and actual verifier against declared positive/negative
cases, while retaining Trinite's existing PROVENANCE custody separately.
The donor verifier constrains a producer-labelled `governable` receipt one way;
it does not derive the entire classification label space. The four-stage
semantic cycle is an operational state model, with no consciousness inference.
An eventual `multitask_brake` experiment needs predeclared controls, timing,
estimators, observation windows, quality/cost measures and falsifiable success
criteria; its stabilizing effect is a hypothesis.

Honor the donor's CC BY 4.0 attribution and contribution records for any adapted
material. Training intake still requires Trinite's file-level rights, source and
exposure admission. Measurement, intervention, numerical calibration, security,
learning adequacy and release claims remain separate reviewed gates.


## E8/ETQ reference map and future neural observation

Requested by Trent on 2026-10-12. The [exact reference calculator](E8-REFERENCE.md)
implements the 240 doubled-coordinate roots and the pinned E8 laboratory's
embedded D4 × D4 order-three action, preserving all roots/inner products. It
declares a separate 3D receiver and +pi/2 z display rotation. The `[1,−2,1]`
stencil reuses the existing second-difference metric in a synthetic example.
The ETQ-compatible extension preserves SONIFICATION's canonical 101-site
selector and 303-state independent-fibre map, exact phase cycles, graph lift,
symbolic note labels and all seven published finite-payload commitments.
Actual donor-runtime event/graph/registry comparison agrees exactly. Status:
analytic software reference/map implemented; no neural observation or learning
benefit measured. Existing geometry and learning gates stay unchanged.

A neural study needs a separately frozen source-bound capture/projection
protocol with training-only fitting, units/alignment and matched controls before
target outcomes. Native second differences and an explicit E8 anchor receiver
are candidate diagnostics, with shuffled-order/orbit/anchor and matched random
receivers as declared controls. Exact symmetry or a pleasing projection does
not establish a learned representation. Phase 5 and its original learning
prerequisites still govern any geometry-on training experiment.

## Post-v0.1.0 CNR-001: measured connectome and ETQ-303 topology

The separately frozen [CNR-001 experiment](CNR-001.md) is a retrospective
measurement increment **after** immutable v0.1.0, never a replacement for
its failed and pending learning experiments. It compares the identical retained
trained-native 16-probe captures and original baseline scorer under eight
20-receiver/24-edge graph conditions: Menger v0.1.0, biological MaleCNS,
ETQ-101, ETQ-303, degree-preserving controls, and a seeded random graph.
The original MaleCNS 100-neuron, 3,630-connection biased subset is copied
under CC BY 4.0, source blobs pinned, and the authentic ingestion tested in
its isolated hash-locked reader workflow. Full ETQ-303 303-state event/phase
closure is verified separately from a true 303-step lifted-graph walk.

The corrected [CNR-001 v2 run 38290658293](https://github.com/QSOLKCB/Trinite/actions/runs/38290658293)
passed full genuine-input execution and read-only replay. A further
separately frozen [v3 run 38291828194](https://github.com/QSOLKCB/Trinite/actions/runs/38291828194)
passed complete pinned-reader module/import-byte attestation, original
decoder/source pins, new versioned request and analysis schema and full
read-only replay. V3 reproduced v2's negative/saturated graph-hop scores. The earlier
[historical v1 run 38288002645](https://github.com/QSOLKCB/Trinite/actions/runs/38288002645)
is retained separately: Codex exposed spurious no-op degree rewires in its
control producer. Both exact requests and analyses are now permanently
stored in the [lossless v1/v2 evidence packet](../fixtures/cnr-001-evidence/cnr001-v1-v2.tar.gz)
with explicit immutable byte commitments, alongside the separate
[v3 full evidence packet](../fixtures/cnr-001-evidence/cnr001-v3.tar.gz)
(SHA-256 fcec1f268a3985aeb921899d2cfcd8886ec91d53598faa6184761eb800a5ef5a).
The original v0.1.0 source and all three research records stay unchanged.
The corrected v2 protocol pins original v0.1.0 scorer/E8 basis Git blobs and
the transitive source closure. **No biological or ETQ arm beats the baseline:**
all block.0 hop sums remain zero with only two occupied anchors; final
Menger/ETQ-101/ETQ-303/random tie at 2, MaleCNS/revised rewired MaleCNS/
rewired ETQ-303 score 4. **The ETQ-101 rewired control is ineligible**:
its graph permits no effective rewiring under the frozen procedure.
Five of eight final vectors collide at receivers. ETQ's exact 303 event
steps are all nonedges of the Cartesian lift; the distinct genuine graph
walk visits 179 states. These are strongly saturation-limited **negative
descriptive findings**, not advantages for any structural hypothesis.

This topology observation uses arbitrary receiver slot placement, not
neurobiological homology, new learning, held-out generalization or a causal
geometry mechanism. Do not unlock Phase 5, format selection, device
benchmarks, scaling or release readiness. The historical v0.1.0 producer
and its earlier negative records remain unchanged.


CNR-001 v4 corrects installed-package baseline pin resolution and rejects
injected samples from official analyses. The real wheel boundary, authentic
v4 run/replay and historical v3 replay passed in
[run 38295236828](https://github.com/QSOLKCB/Trinite/actions/runs/38295236828).
Its [separate permanent packet](../fixtures/cnr-001-evidence/cnr001-v4.tar.gz)
retains the complete new request, analysis and receipts; original v1/v2/v3
packets remain unchanged. V4 reproduces the same negative/saturated scores,
with no model, graph-algorithm or research-gate advancement. See
[CNR-001](CNR-001.md#v4-package-and-authentic-input-boundary-correction).


## QEC-guided procedural supervision (PR #34 — merged)

The [QEC procedural learning detour](PROCEDURAL-QEC.md) adds independently checked intermediate running-sum and **pinned QEC GF(3)** supervision, paired with final-answer-only native CPU training on two seeds. Frozen protocol v1 was preserved **unexecuted** after data-conformance CI exposed arithmetic-subtraction/fold-sum prompt collisions; a new pre-outcome v2 requires an explicit arithmetic-task namespace and preserves original fold sum final prompts. Parent families/splits and exact formal labels are bound, no test/validation model calls are authorised, and the original 261 conformance tests remain unchanged.

This is a *conditional training-development experiment*, not Phase 5. Only full four-cell research training with independent native optimizer/custody replay can support an exploratory per-task comparison. The code and software smoke do not show improvement. A training-only success cannot substitute for fresh confirmatory families, original fold/composed adequacy, independent replication, format selection, geometry-on training, larger scaling, CPU export or release readiness. No history, immutable baseline or prior negative result is reinterpreted. The prior task-balance archive-closure decision remains outstanding separately.


## PR #35 — QEC procedural full-research execution and evidence transport

Following merged PR #34, the [separate research execution increment](PROCEDURAL-QEC-RESEARCH.md)
implements a manual, source-bound full 4,096-update × four-cell experiment
over the **unchanged** procedural-QEC protocol v2 and native training path.
It adds exclusive lossless archival, independent request/verifier/ZIP/inventory
commitments, fresh full optimizer replay and a standard-library-only read-only
transport check. The archive-tool bytes are bound separately from the unchanged
numerical producer. CI verifies structural tamper rejection and a real four-cell
small-model archive smoke; those are software/assurance results only.

**Research status: completed negative study on 13 October 2026.** [Run 38355170260](PROCEDURAL-QEC-NEGATIVE-RESULT.md) finished all four research cells and passed full source-bound native optimiser/custody replay. It failed the per-task original answer+EOS training gate; procedural fold/GF(3) final-answer regressions are preserved. The historical ZIP remains unchanged, with a separately source-bound full-Git-tree supplement. This completion does not establish improved learning or satisfy fresh confirmation. A complete negative result remains
publishable; no accuracy-based checkpoint/arm selection or relaxed gate is
authorised. Original folded/composed-answer, fresh confirmation, weight-format
choice, independent replication, geometry-on Phase 5, scaling and release
readiness remain blocked. The earlier task-balance archival closure and
full-versus-core curriculum decision are still separate work, not claimed
completed by PR #35.

## QEC procedural v2 negative evidence and corrected-cursor v3 (PR #36 — merged)

The [fully verified v2 procedural experiment](PROCEDURAL-QEC-NEGATIVE-RESULT.md)
ran all four 4,096-update cells on 2026-10-13, each with the original
source-bound AdamW replay. Its **training gate failed**; fold-sum final
accuracy regressed in both procedural seeds, while some intermediate-prefix
accuracy improved. The original bundle, model checkpoints and results remain
unchanged. The confirmed v2 parity scheduler excluded half of the possible
prefix and trace rows in every auxiliary stream. The separately verified
full-Git-tree source supplement restores a reproducible standalone original
dataset source without rewriting the earlier 136-member ZIP.

PR #36 merged at `609d30160a15af938770b81bc0a40b278ce7323f`;
PR #37 evidence/CI hardening and PR #38 installed-wheel compatibility are
also merged, through `cc996e272800a5c02667001f7c96c8d11cb513cc`. These are
implementation and conformance milestones.

The [frozen v3 producer](PROCEDURAL-QEC-V3.md) is retained for explicitly
requested, historically confounded reproduction. **Do not launch another
current-v3 matrix for an exact-parity or isolated-cursor comparison.** Its
intended change was independent procedural cursors, with model, optimizer,
mathematical examples, update budget, seeds and original answer+EOS scorer
fixed. However,
the [historical control audit](PROCEDURAL-QEC-V3.md#historical-control-ordering-audit-13-october-2026)
found that changed generator-source identities reorder the current final-only
stream relative to the historical v2 producer. Same-current-row function
parity does not establish historical parity. Preserve this additional
comparison limitation and require a separately frozen, reviewed correction;
do not claim an isolated cursor-only effect.
The [complete local v3 negative study](PROCEDURAL-QEC-V3-NEGATIVE-RESULT.md)
now retains all four 4,096-update cells, exact original final-answer+EOS counts,
full/final/per-mode losses, exposure and visited/unvisited auxiliary correctness.
All six assurance checks and three native replay passes succeeded; all 107 run
files stayed byte-identical through replay/archive verification. Both procedural
seeds fail the training gate; fold counts change from 808 to 614 and 778 to 762
against their current-source controls. Private retention of the complete
research/source/verification artifacts is verified; permanent public publication
and independent-host replication are not claimed. Historical-order parity still
fails. Original composed task adequacy, unseen-family confirmation, format,
geometry, scaling and release remain separately blocked.


## Review-only non-displacing auxiliary proposal

The [prospective design](PROCEDURAL-QEC-NONDISPLACING-PROPOSAL.md) separates a
historical ordered-input/custody prerequisite from one new hypothesis: preserve
the original eight-row primary final-answer batches, then compare additional
procedural updates with matched-shape additional final-answer rehearsal. It
proposes two fresh arms and two seeds, each with 4,096 paired rounds and 8,192
native updates. Data-only planning counts and existing plan/padding bounds are
checked; no new learner, protocol freeze or research execution is implemented.

This proposal is **not approved for merge or execution**. Historical input
matching, new source-bound production/replay tests, a frozen protocol and
explicit scientific plus time/storage/resource authorization remain required.
The existing numerical updater, original evidence and acceptance thresholds are
unchanged. Additional updates alter the optimizer trajectory; the proposal is
not historical reproduction, a cursor-only comparison or an unlocked Phase 5,
format, scaling or release milestone.

## Non-displacing auxiliary implementation for review

The [additive engineering implementation](PROCEDURAL-QEC-AUXILIARY-IMPLEMENTATION.md)
implements actual historical input mapping, paired eight-row update scheduling,
source-bound native checkpoint/replay and archival support under a tiny fixed
engineering-only profile. The [original review-only proposal](PROCEDURAL-QEC-NONDISPLACING-PROPOSAL.md)
and all retained evidence remain unchanged. Its historical statement that no
learner was implemented describes that original proposal, not this later code.

The candidate scientific profile remains disabled and unfrozen. Engineering
conformance is not a learning result. A separately reviewed scientific freeze
and explicit host, total time, memory/storage and full-replay authorization are
still required before any 4,096-round target cell. Existing learning thresholds,
negative results and blocked milestones are unchanged.

## Planned smaller-teacher comparison after the local gpt-oss test

Requested by Trent on 2026-10-21. **Planned, not implemented or measured:**
finish the separately reviewed local `gpt-oss-20b` teacher-origin intake test
and retain its outcomes first. Then propose a new comparison PR; this roadmap
entry does not expand the current teacher pilot, launch inference or training,
or change historical producers, fixtures and negative results.

- **Candidate teachers:** keep [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b)
  as the larger reference, with at least one smaller Qwen and one LFM.
  [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) (Apache-2.0) and
  [LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct)
  are initial candidates; [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
  is an optional later size point. LFM uses its custom
  [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct/blob/main/LICENSE),
  not Apache/MIT: review the applicable use, output, attribution and redistribution
  terms before integration. Model names are candidates, not frozen artifact pins.
- **Local placement:** load teachers sequentially, one at a time on the RTX
  5060 Ti; keep the Trinite student on CPU. Measure actual fit with short,
  bounded contexts and batch size one before selecting exact local artifacts,
  runtimes and precision/quantization profiles. Do not assume simultaneous
  residency or that parameter count alone determines VRAM needs. No Vast/H200
  work is planned for this comparison.
- **Matched proposal experiment:** freeze common semantic prompts and proposal
  slots, model-specific chat templates, reasoning modes, sampling settings,
  output/time/resource ceilings and rejection rules before target outcomes.
  Bind model/tokenizer/runtime/source hashes and per-item teacher origin,
  raw responses, transformations and independent exact-verifier outcomes.
  Preserve rejected, duplicate, failed and timed-out attempts; no silent
  repair, refill or post-outcome selection. Keep validation/test families
  out of proposal generation and student updates.
- **Report what is measured:** compare schema compliance, accepted unique
  verified proposals, rejection reasons, coverage/diversity, load and generation
  time, verified proposals per second, peak VRAM and host RAM. Record tokens
  alongside bytes/characters because tokenizers differ; equal token caps do
  not imply equal compute. Exact oracle-supplied answers do not establish
  teacher reasoning accuracy, and model/runtime/precision differences limit
  causal claims about size alone.
- **Separate learning follow-up:** only a later, separately frozen matched
  student study may test whether those admitted proposals improve learning.
  Pair initialization, seeds, semantic exposure and training budgets with an
  oracle-only control, retain complete replay and negative results, and report
  any unavoidable coverage/exposure differences. Valid proposals alone do not
  establish student benefit or clear existing learning, Phase 5, scaling or
  release gates. Apply the explicitly reviewed teacher-origin admission policy,
  not blanket admission of unverified teacher prose.

### Inserted tiny output-only comparison before Qwen/LFM

After PR #62 retained the local gpt-oss result, the next prospective step is the
[Needle3 versus Bonsai2-2B output-only lane](TINY-OUTPUT.md). It compares literal
numeric extraction and exact modular answers, not teacher proposal admission or
student training. Needle is model-plus-engine assisted, with upstream repair;
Prism is text-only rotated ternary with non-ternary scales/auxiliary tensors.
No target inference or actual fit is claimed. Runtime compatibility and a reviewed
local adapter remain preflight prerequisites. Colibri is an inference engine,
not a model. Keep the Qwen/LFM proposal above as the following planned PR #64;
numbering is a plan, not a result or permission to launch it.


## Frozen addition all-token observational diagnostics

The separately versioned [frozen token diagnostic](FROZEN-TOKEN-DIAGNOSTIC.md)
adds source-bound, model-only import and bounded all-answer-position observations
for all six final addition-development checkpoints. Gold-prefix probabilities and
ranks, including EOS, remain separate from byte-preserved original raw scores.
This is engineering implementation, not a target diagnostic result, retraining,
causal explanation, successful generalisation, or a newly passed learning gate.
Review, exact-commit green CI and explicit owner local-run authorization precede
target execution. Original source commitments and historical negatives stay intact.


## Frozen finite-domain failure mapping

The [failure-map v1](FAILURE-MAP.md) implementation complements the all-token
diagnostic with raw prompt-only coverage of all 338 already admitted 0–12 inputs
for all six final checkpoints. It retains seen anchors, exact historical-output
comparisons, controlled carrier/order contrasts, confounded range/length labels,
all per-case failures and explicit untested cells. Consistent wrong answers are
not successes. This is implementation/conformance, not a measured target map,
retraining, fresh confirmation or advancement of a learning/release gate.
Original producers, bound contracts and negative results remain unchanged.

## Coverage-balanced addition training recipe

The [separately versioned balanced-addition lane](BALANCED-ADDITION.md) implements
fresh paired-seed training of a40-family broad-output recipe against the existing
five-family control at fixed capacity and exact matched token/visit budgets.
It includes common family-held-out evaluation, seen-anchor regressions and raw
failure/pair maps within the same run. Output/operand marginals, repetition and
unique coverage differ: this is a data-recipe comparison, not an isolated causal
mechanism test. Engineering conformance is not a measured target outcome or a
passed learning gate. Previous source closures, diagnostics and negative evidence
remain unchanged; review, green CI and explicit local-run authorization precede
research execution.

## CPU-first arithmetic position preparation

The [position interface conformance increment](POSITION-COUPLING.md) implements
validated explicit positions, prompt/slot-derived significance addresses and a
bounded source-bound native parity check. It is not the target position-coupling
training study. First assess the existing #74 balanced-coverage evidence; then
freeze a separate format-matched two-arm study with explicit family inventories,
carry coverage, offset exposure, budgets and success thresholds. HashedNets-style
learned LUT sharing remains an independent later compression direction. Prior
producers, negatives and learning gates remain unchanged.

## Coverage-balanced addition: retained local result

The [26 October six-cell result](BALANCED-ADDITION-RESULT.md) fits all training
rows and seen anchors but does not reliably improve shared development transfer:
candidate seeds score 8/56, 0/56 and 0/56 versus control 4/56 in each; every
range/length result is 0/138. All outcomes are preserved as partial public
source-bound evidence, not closed custody or numerical replay. This completes
assessment of the existing coverage recipe, not a learning gate. Position
conformance remains engineering preparation; a separate frozen format-matched
study is the next prospective decision, not permission to run it. Earlier
implementation-time contract statements and source closures remain unchanged.

## Position coupling: retained local result — 26 October 2026 UTC

The separately frozen PR #77 study has now completed its owner-authorized
six-cell run. The [preserved mixed/negative result](POSITION-STUDY-RESULT.md)
retains perfect training fit but does not meet its all-seed/length transfer
criteria: unseen whole-family gains are −1, 0 and +3 out of 24, and both
longer-number strata score zero in all cells. Public evidence is partial custody,
not numerical replay or independent replication. Earlier prospective paragraphs
remain historical implementation-time statements; the frozen protocol and its
original source bindings are unchanged.

This completes assessment of that frozen run, not a learning or release gate.
A possible later investigation must separate carry transfer from positional/role
exposure and retain matched controls; no next experiment, adaptive repair,
router implementation or fresh confirmation is authorized by this result note.

## Prospective CPU address/coarse-role exposure ablation

The separately versioned [exposure protocol](POSITION-EXPOSURE-V1.md) implements
sequence/coupled addressing crossed with fixed-zero/balanced cycle offsets,
three seeds and concurrent controls. Arithmetic examples, format and per-cell
budget remain unchanged. The static gate covers embedding address/coarse-role
pairs, not untrained significance/answer-slot roles; those gaps stay explicit.
Target execution remains unrun and requires review, green exact-commit CI and
separate owner-local authorization. This does not replace preserved negative
results, implement carry curriculum/router work or advance a learning gate.

## Prospective native capacity ceiling and own-model compression

The [model-size policy v1](MODEL-SIZE-POLICY.md) establishes **8,000,000,000 total
unique parameters as a ceiling, not a goal**. Its checkout-only preflight and
native adapter are engineering preparation; explicit adoption in new source-bound
workflows is required. Existing 5M native limits, historical source closures,
negative results, learning gates and diagnostic-first order remain unchanged.

After demonstrated useful learning, a separately reviewed study may distill our
own teacher (which need not reach 8B) into a smaller student, then assess a
quantized candidate with rights/provenance, fresh held-out evaluation, safe
artifact parity and measured CPU resources. Quantization reduces precision/bytes,
not parameter count. No scaling, teacher/student run, download, distillation,
new quantization implementation or release is authorized by this roadmap entry.


## Experimental qutrit sensor and decoder modules

The [external qutrit modules](QUTRIT-MODULES-V1.md) add a fixed GF(3) five-qutrit
syndrome decoder and a separate noisy-syndrome sensor with compatible JSON.
Privileged truth remains outside decoding. Candidate corrections are not success
claims, and measurement noise can cause miscorrections. This is a scoped first
sensor adapter, not generic sensor-network completion or native model learning.
Modules come first; training and evaluation protocols remain separate.

## Generic sensor environment

The [sensor network v1 contract](SENSOR-NETWORK-V1.md) adds a bounded external
integer sensing environment: latent signals, explicit noise, bias/stuck faults,
dropout and sensor-to-signal topology. Prefix observation JSON omits latent
truth and fault labels; privileged outcomes are separate. The QEC-specific
modules merged in [PR #108](https://github.com/QSOLKCB/Trinite/pull/108) remain
unchanged. These are engineering environments, not learned fault detection or
calibrated uncertainty. The music-event environment is implemented below and in the
[environment roadmap](EXTERNAL-ENVIRONMENTS-ROADMAP.md);
training, held-out family evaluation and transfer remain separate gates.


## External music-event environment

The [music-event v1 contract](MUSIC-EVENTS-V1.md) adds original synthetic note
intervals, timing shifts, event loss, channel mute and masked prefix observation
grids. Ideal events and impairment controls remain privileged. The generic
sensor environment merged in [PR #109](https://github.com/QSOLKCB/Trinite/pull/109).
These modules provide engineering environments, not learned reconstruction,
audio preservation or cross-domain transfer. Admission, frozen evaluation
protocols and explicitly authorized training remain separate future work.

## Queue prediction/evaluation engineering gate

Music-event infrastructure merged in [PR #110](https://github.com/QSOLKCB/Trinite/pull/110).
The [queue-only evaluation gate](QUEUE-EVALUATION-V1.md) adds explicit preparation,
public prediction commitment, privileged scoring and read-only artifact replay.
Two externally retained anchors bind the private episode and public prediction;
abstention is distinct from zero error. This is infrastructure before useful
within-domain and cross-domain experiments, not a training or transfer result.
Prior modules, native gates and historical evidence remain unchanged.

The [bounded queue-learning bridge](QUEUE-LEARNING-V1.md) now proposes a separate
queue-only admission, lossless public observation carrier, grouped 384-episode
protocol and bounded native supervised controller. Engineering checks use the
existing two-anchor gate; no pilot training or learning result is reported.
Reviewed green merge and explicit approval of a fresh frozen run remain required.

## Prospective procedural dataset and context-offload modules

The next external tranche separates exact ternary evidence scoring, a pinned
C99 tombstone/splice adapter and the original
[context-symbol relation module](CONTEXT-SYMBOL-RELATION-V1.md). See the
[ordered implementation-to-learning plan](EXTERNAL-ENVIRONMENTS-ROADMAP.md#procedural-dataset-modules-next-engineering-tranche).
These are standalone engineering foundations for reproducible on-demand formal
examples, not native training, larger context capacity or proven learning gains.
Next gates are task admission, compact lossless observation carriers with measured
token/compute costs, grouped fresh evaluation families, baseline/ablation controls
and explicit approval of a fresh frozen run. Curriculum complexity/diversity/volume
may later track measured competence and capacity under unchanged model-size policy,
with fixed anchors and locked tests. No optimizer is run, queue-learning-v2 remains
unchanged, and historical source-bound evidence and negative results are preserved.

## Procedural dataset admission engineering

The [three-module procedural dataset v1](PROCEDURAL-DATASET-V1.md) adds bounded
seeded generation, nine whole structural families, lossless compact public
carriers, unchanged 256-byte-token context admission and train-only native-oracle
target export. Full source/binary-bound regeneration and independent formal
oracles reject malformed, tampered, leaking and overlength artifacts. This is
public engineering conformance—not unseen family generalization, model training,
a context-capacity gain or a scientific pilot. Fresh frozen baseline/ablation
comparison, operator isolation, prediction commitment, green reviewed merged code
and explicit training-run approval remain separate gates. Existing numerical,
geometry, queue-v1/v2 and historical evidence remain unchanged.

## Context-symbol learning execution path

The [context-symbol-only v1 bridge](CONTEXT-SYMBOL-LEARNING-V1.md) implements
fresh grouped table families, source-specific admission, native answer/EOS
supervision, an exact final fit gate, bounded two-seed runs, fixed baselines,
prediction commitment and read-only score verification. Its later
[owner-approved stopped run](evidence/context-symbol-learning-v1/REPORT.md)
retains 128 fit updates and 8/8 final answer+EOS generations, followed by a failed
independent validation subprocess. Both main seeds remain unattempted; no
heldout scores or baseline improvement are claimed. Original frozen protocols,
queue-v1's negative result and queue-v2's unrun status are unchanged. The
post-run read-only checkpoint audit does not replace the failed lifecycle gate
or authorize a retry/resume. No research/release gate advances.

## Approved OMI → QEC adapter → bounded controller sequence

The [2 November external sequence](EXTERNAL-ENVIRONMENTS-ROADMAP.md#approved-external-arithmetic-sequence--2-november-2026)
starts with the [OMI arithmetic/admission/token ledger](OMI-MODULE-V1.md).
Keep the QEC evidence adapter and bounded controller in separate subsequent PRs.
Existing diagnostics and historical outcomes remain unchanged. Module building
is not training authorization: fresh exact freeze and approval remain required.


## Local qutrit conformance adapter — 2 November 2026

[Qutrit conformance v1](QUTRIT-CONFORMANCE-V1.md) adds a separate dependency-free
Rust SUM/SWAP runner and strict Python admission/token ledger, after OMI and before
the prospective bounded controller. It uses public two-qutrit mathematical operands,
independent finite-field checks and structural engineering splits. Existing QEC
decoder/sensor modules, external QEC certificates and historical evidence remain
unchanged. Implemented software is not training, held-out gains, hardware evidence
or authorization for the later controller or a scientific run. Training still
requires a reviewed green producer, new exact freeze and explicit approval.

## Bounded external controller — engineering increment

The [controller/policy interface](BOUNDED-CONTROLLER-V1.md) follows OMI and
qutrit conformance admission: public-only iterative OMI state, explicit budgets,
strict EOS, no retries and separate post-episode evaluation. Qutrit remains
one-shot small public conformance. No checkpoint adapter, training or learning
gain is claimed; future scientific execution requires a fresh exact freeze and
owner approval. Historical negative evidence and numerical bridges are unchanged.
