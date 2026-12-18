# Documentation

Trinite investigates whether a small, fully inspectable model can combine ternary linear weights with controlled geometric reasoning experiments and practical CPU inference.

Phases 1–4 implement the offline foundation, a frozen symbolic fixture, dense/ternary CPU models, inspection, native training, safe replay, detached prompt capture, pinned geometry analysis, and a pinned PROVENANCE observer. Tiny visible-fixture learning and geometry observations are conformance/descriptive evidence. The three-lane/QEC detour adds bounded greedy generation and a complete initial comparison; all lanes scored zero held-out complete answers, leaving format selection inconclusive. General generation/export, geometry intervention, and fresh capability evaluation remain planned.

## Reading map

| Document | Purpose |
| --- | --- |
| [TRI-SEC-000.md](TRI-SEC-000.md) | Sovereign security programme, read-only architecture and offline CPU planning tool |
| [Mission register](ROADMAP.md#sovereign-security-programme) | THE SOVEREIGN MANDATE through THE SENTINEL and the parallel investigation track |
| [TRI-SEC-011.md](TRI-SEC-011.md) | THE INVESTIGATOR, a local incident timeline with a worked synthetic case |
| [IDEA.md](IDEA.md) | Original brainstorming, preserved verbatim; questions are not decisions |
| [INVARIANTS.md](INVARIANTS.md) | Openness, data, scientific, and runtime requirements |
| [TRI-ORCH-001.md](TRI-ORCH-001.md) | Proposed local deterministic orchestrator, decision/teacher roles, trust boundaries and review gates; **docs-only** |
| [TRI-CHAT-001.md](TRI-CHAT-001.md) | **Separate next PR** plan for local conversation WebUI/server and adversarial verification |
| [ARCHITECTURE.md](ARCHITECTURE.md) | First model specification and system boundaries |
| [MODULES.md](MODULES.md) | Responsibilities, interfaces, and permitted dependencies |
| [TECH-STACK.md](TECH-STACK.md) | Language, dependencies, alternatives, and source references |
| [DATA.md](DATA.md) | Admissible data, lineage, curation, and split policy |
| [TEACHER-LAB-DIAG-001.md](TEACHER-LAB-DIAG-001.md) | Frozen TT-003 teacher read-only training-row audit, EOS/length taxonomy and evidence boundaries |
| [TEACHER-LAB-TT-003.md](TEACHER-LAB-TT-003.md) | Versioned tiny native teacher producer, owner-local approval, CPU evidence and RTX 50 preflight |
| [TEACHER-LAB-TT-002.md](TEACHER-LAB-TT-002.md) | Source-bound GF(3) formal teacher curriculum; rights, splits and independent oracle, no training |
| [TRAINING.md](TRAINING.md) | Quantizer, training procedure, reproducibility, and workflow plan |
| [RESEARCH.md](RESEARCH.md) | Geometric reasoning, controls, comparisons, and evidence limits |
| [INFERENCE.md](INFERENCE.md) | CPU execution, export, inspection, and resource measurements |
| [PROVENANCE.md](PROVENANCE.md) | Observation boundary and evidence requirements |
| [ROADMAP.md](ROADMAP.md) | Current development-order entrypoint and preserved phase gates/history |
| [ROADMAP-V1.md](ROADMAP-V1.md) | Diagnostic-first milestones, RSH/integer/capacity tracks and conditional v1 scope |
| [Native diagnostic workflow](NATIVE-DIAGNOSTIC.md) | Source-bound dense-arithmetic preflight, prospective run and read-only audit |
| [Frozen-checkpoint unseen evaluation](UNSEEN-EVALUATION.md) | Source-bound historical held-out diagnosis; exploratory, not fresh confirmation |
| [Historical unseen negative result](UNSEEN-NEGATIVE-RESULT.md) | Seed-0 training fit versus held-out failure, exact public row preservation |
| [Coverage diagnostic](COVERAGE-DIAGNOSTIC.md) | Read-only support analysis and addition-first development proposal; no target training |
| [Addition-first development experiment](ADDITION-DEVELOPMENT.md) | Matched coverage schedules, original six-cell producer contract and retained audit; later next-step status in ROADMAP-V1 |
| [Frozen addition all-token diagnostic](FROZEN-TOKEN-DIAGNOSTIC.md) | Source-bound gold-prefix observations, preserved raw scores, no retraining or target diagnostic result |
| [Frozen addition failure map](FAILURE-MAP.md) | All 338 admitted inputs across six frozen models; seen anchors, raw replay, failure categories and correctness/consistency kept distinct |
| [Memory traffic accounting](MEMORY-TRAFFIC.md) | Native tensor observations and separately labelled analytic weight/activation/cache costs; no cache backend |
| [Compute/KV harness proposal](COMPUTE-KV-HARNESS-PROPOSAL.md) | Uncached resource instrumentation followed by separately gated cached inference |
| [Research update, 26 October](research/UPDATE-2026-10-26.md) | Later research candidates and source-pinned shrek_GPT lessons |
| [Research assessment, 22 October](research/ASSESSMENT-2026-10-22.md) | Dated supporting rationale and original source/rights limitations |
| [INSTRUCTIONS.md](INSTRUCTIONS.md) | Contributor and implementing-agent workflow |
| [GETTING_STARTED.md](GETTING_STARTED.md) | Runnable foundation/model commands, dependency acquisition, and artifacts |
| [PHASE-1.md](PHASE-1.md) | Foundation conformance evidence and limits |
| [PHASE-2.md](PHASE-2.md) | Reference-model interfaces, numerical checks, and limits |
| [PHASE-3.md](PHASE-3.md) | Native-training protocol, replay/observer evidence, and limits |
| [GEOMETRY-PROTOCOL.md](GEOMETRY-PROTOCOL.md) | Protocol frozen before the first target geometry outcomes |
| [E8-REFERENCE.md](E8-REFERENCE.md) | Exact E8/ETQ-101/303 map, phase cycles and second-difference proposal; no neural intervention |
| [GEOMETRY.md](GEOMETRY.md) | Capture, numerical adapter, request binding, and artifact contracts |
| [PHASE-4.md](PHASE-4.md) | Geometry conformance, observed contrasts, and control limitations |
| [OPTIMIZATION.md](OPTIMIZATION.md) | Exact reuse, CI coverage, local timing evidence and rollback contracts |
| [COMPARISON-PROTOCOL.md](COMPARISON-PROTOCOL.md) | Frozen three-lane / exact QEC task experiment |
| [COMPARISON.md](COMPARISON.md) | Matrix commands, task admission, results and scientific limits |
| [PROCEDURAL-QEC-V3.md](PROCEDURAL-QEC-V3.md) | Frozen cursor implementation, historical-order limitation and pinned reproduction boundary |
| [PROCEDURAL-QEC-V3-NEGATIVE-RESULT.md](PROCEDURAL-QEC-V3-NEGATIVE-RESULT.md) | Complete local four-cell negative result, original-byte evidence and archive identities |
| [PROCEDURAL-QEC-NONDISPLACING-PROPOSAL.md](PROCEDURAL-QEC-NONDISPLACING-PROPOSAL.md) | Review-only extra-update hypothesis, historical-order prerequisite and explicit scientific/resource gate |
| [FOUNDATIONS-PROTOCOL.md](FOUNDATIONS-PROTOCOL.md) | Frozen basics curriculum and learning gates before Phase 5 |
| [FOUNDATIONS.md](FOUNDATIONS.md) | Foundations admission, replay, scoring, evidence and measured gate |

## Source and contract precedence

The current user instruction controls task scope. Within this plan, INVARIANTS defines requirements; the topic contracts define their specific interfaces; ROADMAP defines implementation order. IDEA is historical motivation. A contradiction must be resolved explicitly before implementing the affected feature, with all affected documents updated together.

The phrase “fully open” is a release goal covering source, configuration, tokenizer, data lineage and admissible data, training procedure, weights, inspection, and evaluation evidence. Publication of weights alone cannot satisfy it. Inspecting activations does not guarantee a complete explanation of the learned computation.

Keep the root limited to the short project README, LICENSE, and eventually necessary build/configuration entrypoints. All narrative documentation belongs in docs/; the logo is a documentation asset in docs/assets/. Planned source layout is described in MODULES; no empty module scaffolding is introduced now.

Tail-end reproduction, formal verification and distribution plans are in
[ROADMAP.md](ROADMAP.md#tail-end-reproduction-verification-and-distribution).
The initial pre-launch agent handoff is [QBRAID.md](QBRAID.md).

The historical training-only diagnostic is [CONVERGENCE.md](CONVERGENCE.md),
with its frozen [protocol](CONVERGENCE-PROTOCOL.md). The additive
[native diagnostic workflow](NATIVE-DIAGNOSTIC.md) implements the first narrow
slice of [ROADMAP-V1.md](ROADMAP-V1.md); the owner's seed-0 training run is now complete.
The separate [unseen-evaluation workflow](UNSEEN-EVALUATION.md) prepares
read-only frozen-checkpoint inference on historical validation/test rows;
the later owner-run [negative result](UNSEEN-NEGATIVE-RESULT.md) is now preserved.

- [Training budget development](BUDGET.md) and [frozen protocol](BUDGET-PROTOCOL.md).
- [Exact game-theory foundations](GAME-THEORY.md); numeric corpus prepared, training pending.
- [Ethics, reality and narrative curriculum](ETHICS.md); Harvard source intake pending.
- [Curated public-domain sources](PUBLIC-DOMAIN.md); editions/rights/exposure admission pending.

- [Matched learning/evaluation](LEARNING.md) and [frozen protocol](LEARNING-PROTOCOL.md); complete three-lane evidence and scoped learning gates.

- [Generalization diagnostics and scalar preparation](GENERALIZATION.md) — read-only verified failure/coverage analysis, inherited family splits and untrained scalar targets.
- [Generalization protocol](GENERALIZATION-PROTOCOL.md) — frozen parent identities, diagnostic definitions and conservative gates.

- [Scalar curriculum learning](SCALAR-LEARNING.md) and [frozen protocol](SCALAR-LEARNING-PROTOCOL.md) — matched scalar training, fresh gates and separate composed-output limits.

- [Fold-sum exposure development](FOLD-EXPOSURE.md) and [frozen protocol](FOLD-EXPOSURE-PROTOCOL.md).

- [Fold-order development](FOLD-ORDER.md) and its [frozen protocol](FOLD-ORDER-PROTOCOL.md): equal-exposure training-only ordering control.


## Finite maths curriculum

[MATHS.md](MATHS.md): admitted exact finite maths/algebra, independently checked oracles, family isolation, paired native-training control, full prediction/checkpoint/PROVENANCE retention and explicit exploratory limits.

[MATHS-RETENTION.md](MATHS-RETENTION.md): fixed balanced arithmetic rehearsal versus the unchanged pooled maths curriculum, explicit exposure accounting and fresh safe-state verification.

[MATHS-RETENTION-V2.md](MATHS-RETENTION-V2.md): separate verification tiers, external artifact commitments, complete optimizer replay, strict admitted task counts and real integration coverage.

- [Balanced rehearsal budget development](MATHS-RETENTION-BUDGET.md): training-only 4,096/8,192-update comparison and lossless replay archive.
- [Task-balanced maths scheduling](MATHS-TASK-BALANCE.md): separately frozen training-only task exposure comparison at 8,192 updates in both arms.

## Recursive 3×3×3 scaffold

[LATTICE-SCAFFOLD.md](LATTICE-SCAFFOLD.md): frozen integer Menger-style
parent/child geometry and exact face adjacency, source-bound reproducible
artifact verification, independent tests and blocked neural-mapping gates.

## Trained activation-to-lattice observation

[ACTIVATION-LATTICE.md](ACTIVATION-LATTICE.md): source-bound retrospective
64→3 projection of retained real native trained captures, four edge/cardinality
matched lattice controls, split-restricted normalization and no new training.

## Post-v0.1.0 CNR-001 structural study

[CNR-001.md](CNR-001.md): CC BY MaleCNS source, v0.1.0 native activation
replay, ETQ-101/303 reduced graph comparisons, exact full 303-state cycle and
actual lifted-graph walk, degree-preserving controls and separate read-only
research evidence. No trained model changes or Phase 5 claim.

- [Non-displacing auxiliary engineering implementation](PROCEDURAL-QEC-AUXILIARY-IMPLEMENTATION.md): actual historical mapping and bounded native conformance; scientific execution remains disabled.

- [Fixed-code scale-refit engineering candidate](SCALE-REFIT.md): separately
  versioned numerical approximation tests; no native training-lane activation.

- [Declared-state observation and legacy migration](DECLARED-STATE.md): strict optional label codec, raw-text checks, seven-file audit; no training or epistemic capability claim.

- [Matched PCGrad engineering lane](PCGRAD-ENGINEERING.md): exact two-vector
  projection and same-snapshot toy optimizer replay; scientific execution gated.

- [Learned ternary scale engineering](LEARNED-TERNARY-SCALES.md): isolated learned/frozen controls and exact tiny replay; no learning claim.

- [Fixed-code refit training pilot](SCALE-REFIT-TRAINING.md): paired versioned model integration, exploratory formal-fixture quality and complete bounded replay.

- [External NCM reference feasibility pilot](NCM-REFERENCE-PILOT.md): isolated
  pretrained Sudoku adapter and CPU contracts; [RTX smoke result and archive](NCM-RTX-SMOKE-RESULTS.md)
  retain the initial failure and successful four-board replay, not generalization evidence.

- [Coverage-balanced addition](BALANCED-ADDITION.md): prospective broad-output
  training recipe, paired fixed-budget comparison and shared development failure
  maps; implementation/conformance only, no target learning claim.

- [CPU position coupling preparation](POSITION-COUPLING.md): explicit-position
  conformance and prospective format-matched arithmetic study; no target training
  or learned LUT execution.

- [Prospective position study v1](POSITION-STUDY-V1.md): frozen format-matched
  coupling ablation, perturbation probes and source-bound owner-local workflow;
  original pre-outcome contract; the completed owner-local run is recorded separately below.
- [Coverage-balanced addition result](BALANCED-ADDITION-RESULT.md): all six
  completed cells, mixed/negative transfer evidence and a byte-exact partial
  public subset; no new training or replay claim.

- [Position-coupling result](POSITION-STUDY-RESULT.md): all six completed cells,
  mixed/negative transfer findings, byte-exact partial public evidence and
  read-only metric verification; no new numerical run or replay claim.

- [CPU positional-exposure ablation](POSITION-EXPOSURE-V1.md): frozen pre-outcome twelve-cell matched offset/addressing protocol; coarse-role coverage with explicit fine-role gaps.

- [Positional-exposure negative result](POSITION-EXPOSURE-RESULT.md): all twelve cells, four failed frozen contrasts and partial public evidence.

## External synthetic race environment

- [Race simulator v1](RACE-SIM-V1.md): opt-in CPU Rust process, bounded seeded
  integer dynamics, separate learner observations and privileged outcomes.
  Engineering conformance only; no native training, reward learner, real-racing
  prediction or advancement of existing research gates.
