# Explorer Execution Migration Plan

## 1. Purpose

This plan completes the migration from a linear analysis runtime to an Explorer-driven
capability system. The external seam is an Explorer session. The runtime validates one
capability invocation and records its evidence; it never selects the next capability,
retries a failed adapter, resolves dependencies, generates a report, performs review, or
finalizes a session automatically.

The plan uses the deep-module vocabulary deliberately:

- `CapabilityExecution` is the deep module exposed to Explorer callers.
- `ExecutionRequest` and `ExecutionReceipt` are its small interface.
- Python and local subprocess implementations are adapters at an internal seam.
- `SessionStore` and `ArtifactStore` remain injected local-substitutable dependencies.
- Contract validation, artifact materialization, evidence resolution, and graph commit stay
  behind the execution seam.

## 2. Confirmed Decisions

The following decisions were stress-tested before implementation:

1. Framework seams are stabilized before broad semantic coverage.
2. No Executor, Reviewer, planner, recipe runner, or fixed capability order is introduced.
3. The execution module exposes `catalog()` and `execute(request)` only.
4. Inputs use explicit named artifact bindings; suffix scanning is removed.
5. Every execution attempt in an `OPEN` session records exactly one event, including blocked
   and recoverable attempts. Closed sessions do not run handlers or append events.
6. Capability failures return structured receipts. Persistence and unsafe storage failures
   raise typed runtime errors instead of being mislabeled recoverable tool failures.
7. Adapters return untrusted drafts. Only the runtime materializes immutable artifacts and
   graph nodes.
8. Scope expansion is a capability mutation committed in the same transaction as its event.
9. Local subprocess adapters use a versioned canonical JSON protocol. They do not return
   trusted artifact IDs or write the formal store.
10. Effects, input/output specs, limits, mutation kinds, and acceptance obligations become
    executable versioned contract data.
11. Acceptance supports `BUG`, `UNKNOWN`, `CLEAN_REJECT`, and `SUPPORTED_STATIC`; all four
    are valid terminal results, while only the last one means all obligations are closed.
12. Evidence conflicts are immutable artifacts with blocking unresolved gaps. Reconciliation
    and review are independent append-only capabilities.
13. Each migration phase has one commit, full gates, fixed-target smoke where applicable, and
    a clean worktree before the next phase starts.

## 3. External Interface

The public execution module will live under `runtime/execution.py`.

```python
@dataclass(frozen=True)
class ArtifactBinding:
    name: str
    artifact_ids: tuple[str, ...]


@dataclass(frozen=True)
class ExecutionRequest:
    session_id: str
    capability_id: str
    inputs: tuple[ArtifactBinding, ...] = ()
    parameters: dict[str, object] = field(default_factory=dict)
    actor_id: str = 'explorer'
    parent_events: tuple[str, ...] | None = None
    decision: dict[str, object] = field(default_factory=dict)
    attempt_id: str | None = None
    expected_revision: int | None = None
    expected_tip: str | None = None


@dataclass(frozen=True)
class ExecutionReceipt:
    capability_id: str
    status: str
    result: CapabilityResult | None
    session: SessionRecord | None
    event_id: str | None
    committed: bool
    retryable: bool
    diagnostics: tuple[dict[str, object], ...]
    backend: str
    attempt_id: str


class CapabilityExecution(Protocol):
    def catalog(self) -> tuple[CapabilityDescriptor, ...]: ...

    def execute(self, request: ExecutionRequest) -> ExecutionReceipt: ...
```

Each catalog descriptor carries a versioned executable contract. Inputs name their binding,
accepted artifact kinds/schemas, cardinality, and requiredness. Outputs declare accepted schemas
and cardinality. Limits cap input/output artifact counts and mutation counts; `mutation_kinds`
and `acceptance_obligations` make side effects and proof responsibility visible in the catalog.
`requires` is evaluated against the immutable session policy and installed environment before an
adapter runs. `consumes` and `produces` remain compact catalog projections for Explorer discovery.

`catalog()` exposes capability metadata and does not imply a recipe. `execute()` reloads the
latest session by ID, so callers cannot accidentally execute against a stale `SessionRecord`.
`parent_events` is optional only as a convenience for the current event tip; explicit parents
are used for branches, retries, fallback choices, and joins.

The execution module does not expose `CapabilityContext`, `SessionStore`, `ArtifactStore`,
temporary directories, file locks, or graph append methods to normal callers.

## 4. Internal Seams

The external interface stays small while the implementation uses replaceable internal seams:

| Internal seam | First adapters | Responsibility |
|---|---|---|
| capability contract | typed Python contract, JSON contract | validate request/output and limits |
| capability adapter | Python adapter, local subprocess adapter | execute one prepared invocation |
| artifact repository | file store, in-memory test store | immutable artifact reads/writes |
| session transaction | file-backed transaction, test transaction | atomic graph/scope commit |
| process runner | real subprocess runner, fake runner | timeout, exit status, stream limits |
| mutation applier | scope expansion applier | apply one validated mutation |

The execution module invokes one adapter exactly once. It never invokes another capability.
This preserves Explorer leverage and prevents the new module from becoming a shallow workflow
controller.

## 5. Invocation Protocol

Every invocation follows this safety protocol. The protocol is fixed for one invocation, not
the order of the analysis as a whole:

1. Load the capability registration and latest session.
2. Verify session identity, `OPEN` status, policy, actor, request JSON, and parent events.
3. Validate named artifact bindings, kind/schema/cardinality, recursive hashes, environment,
   scope, and lineage.
4. Validate `requires`, effects, mutation permissions, and resource limits.
5. Construct an immutable read-only prepared invocation.
6. Execute the selected Python or subprocess adapter once.
7. Normalize adapter exceptions and untrusted drafts into a typed result.
8. Validate output status, artifact kinds/schemas, evidence references, paths, sizes, and
   lineage. Resolve output-key evidence only after artifact IDs are known.
9. Stage artifact, claim, gap, and mutation writes.
10. Commit exactly one event and the updated session under the session transaction.
11. Return a receipt containing the result, commit status, event ID, and latest session.

No step chooses another capability or changes the Explorer's decision.

## 6. Status and Commit Matrix

| Condition | Result | Event | Session |
|---|---|---|---|
| unknown capability or invalid request in `OPEN` | `blocked` | one diagnostic event | remains `OPEN` |
| policy/effect/input/scope preflight failure | `blocked` | one diagnostic event | remains `OPEN` |
| adapter timeout, nonzero exit, or transient failure | `recoverable` | one attempt event | remains `OPEN` |
| usable evidence with unresolved gaps | `incomplete` | one evidence event | remains `OPEN` |
| stale upstream or superseded evidence | `invalidated` | one invalidation event | remains `OPEN` |
| artifact or graph integrity violation | `integrity_error` | safe failure event where possible | `FROZEN` |
| `FINALIZED`/`FROZEN` invocation | `blocked` | no event, no handler | unchanged |
| session load/lock/write failure | typed persistence error | no fabricated event | unchanged or explicitly frozen |

`committed` and `event_id` are always explicit in the receipt. The caller never infers graph
state from the presence of output artifacts.

## 7. Draft and Artifact Rules

Adapters return untrusted records:

```python
@dataclass(frozen=True)
class ArtifactDraft:
    output_key: str
    kind: str
    schema: str
    payload: object
    inputs: tuple[str, ...] = ()
    parameters: dict[str, object] = field(default_factory=dict)
```

Claims and gaps use the same output-key/evidence-token convention. The runtime computes
content hashes and artifact IDs, fills tool/version/environment metadata, resolves evidence
tokens, rejects absolute/temp paths, and only then persists immutable nodes. No adapter can
fabricate an `ArtifactRef` or write the session graph.

The session graph is stored as one atomically replaced `graph.json` state. A per-session
exclusive lock protects each commit; `revision` and `tip_event_id` are checked before a
prepared execution can materialize artifacts or append its event. A stale execution raises a
typed conflict and leaves the graph unchanged. `scope.expand` is a runtime-native capability
whose `ScopeExpansion` mutation is validated and applied in the same graph transaction as its
event and session update.

## 8. Local Subprocess Protocol

The subprocess adapter receives one versioned canonical JSON request through stdin or an
isolated input file and returns one canonical JSON draft envelope. The parent runtime owns all
artifact identity and graph writes.

Required controls:

- `shell=False` and a registered executable allowlist;
- workspace-controlled executable and environment fingerprint;
- isolated staging directory, no formal-store writes by the child;
- no project source writes, network access, compile/link/NVCC/GPU effects by policy;
- timeout and stdout/stderr/output byte limits;
- no absolute paths or machine-specific temporary paths in returned drafts;
- timeout, nonzero exit, or malformed draft maps to structured recoverable/blocked status;
- a higher-level container or job platform is required for OS-level network/system-call
  isolation; this repository does not pretend descriptor effects are an OS sandbox.

The test suite will use a fake process runner and fixture executables through the same adapter
seam.

## 9. Acceptance and Evidence Conflict

Acceptance becomes a versioned contract-owned artifact with:

- objective IDs;
- result enum: `BUG`, `UNKNOWN`, `CLEAN_REJECT`, `SUPPORTED_STATIC`;
- obligation records and disposition;
- blockers and recovery capabilities;
- evidence references and provenance;
- schema/contract version.

The runtime validates references and immutability but does not interpret proof semantics. The
acceptance contract decides whether unresolved gaps, conflicts, or `agent_assertion` prevent a
result. `session-finalize` remains explicit and accepts any valid result enum.

An evidence conflict is an immutable artifact citing the conflicting claims/artifacts,
observations, conflict type, and resolution state. It never overwrites either source claim.
Unresolved conflicts produce blocking gaps. A future reconciliation capability creates a new
resolution artifact; an optional review capability only appends review evidence.

## 10. Migration Phases

Each phase is independently committed and must leave a clean worktree.

### Phase 0: Design baseline

- Commit this plan and link it from architecture indexes.
- Gate: document review, clean worktree.
- Commit: `docs: define explorer execution migration plan`.

### Phase 1: Execution seam and drafts

- Add `ExecutionRequest`, `ExecutionReceipt`, `ArtifactBinding`, draft contracts, and
  `CapabilityExecution` implementation.
- Introduce the Python adapter behind the new internal adapter seam.
- Move artifact materialization and evidence resolution into the execution implementation.
- Preserve dynamic ordering and explicit parent branches.
- Add deep interface tests for status, receipts, lineage, and draft persistence.
- Gate: full Python/lint/format/compile gates and runtime fixture matrix.
- Commit: `refactor: add explorer execution seam`.

### Phase 2: CLI and plugin migration

- Make `capability-invoke` construct an execution request and print the receipt.
- Remove manual context construction, output-input inference, and direct `append_result` from
  CLI/plugin paths.
- Update Explorer skill and tool-contract references.
- Replace caller-side composition tests with execution-seam tests.
- Gate: CLI integration, full gates, clean worktree.
- Commit: `refactor: migrate cli to explorer execution`.

### Phase 3: Atomic graph transaction and scope capability

- Add per-session lock and optimistic revision/tip checks.
- Add one transaction operation for artifact/claim/gap/mutation/event/session writes.
- Register `scope.expand` as a runtime-native capability and remove direct scope mutation entry.
- Add scope mutation, duplicate/no-op, budget, source, and stale-session tests.
- Gate: concurrency fixtures, scope fixtures, audit/freeze tests, full gates.
- Commit: `refactor: make scope expansion transactional`.

### Phase 4: Typed capability contracts

- Add versioned input/output specs, schema/cardinality, limits, mutation kinds, and acceptance
  obligations.
- Turn `requires` into executable environment/policy preflight.
- Keep `consumes`/`produces` only as catalog projections.
- Gate: contract matrix across all registered capabilities and malformed draft tests.
- Commit: `refactor: add versioned capability contracts`.

### Phase 5: Local subprocess adapters (completed)

- Add canonical JSON wire schema, process runner, allowlist, timeout and output caps.
- Add fake process runner tests for success, timeout, nonzero exit, malformed output,
  forged artifact identity, shell disabling and allowlist rejection. Drafts are staged by
  `ExplorerRuntime` and cannot write the formal artifact store directly.
- Gate: subprocess matrix, draft staging/lineage tests and fixed-target read-only smoke.
- Commit: `refactor: add local subprocess adapter`.

### Phase 6: Acceptance results and evidence conflicts (completed)

- Extend acceptance to `BUG` and `CLEAN_REJECT`.
- Add immutable `evidence-conflict-v1`, `evidence-reconciliation-v1` and optional
  `evidence-review-v1` artifacts. Conflicts never overwrite source claims or artifacts.
- Ensure unresolved or contradictory resolutions propagate as blocking gaps and downgrade
  a would-be `SUPPORTED_STATIC` acceptance to `UNKNOWN`.
- Add optional review capability as append-only evidence, never as a required role.
- Gate: result/obligation/conflict matrix, finalize tests, full gates, fixed-target smoke.
- Commit: `refactor: add acceptance outcomes and evidence conflicts`.

### Phase 7: Semantic coverage slices

The first slice is registration binding. `kernel-discover` recognizes concrete registration
calls and records `PD_REGISTER_KERNEL_FOR_ALL_BACKEND_DTYPE`/`PD_REGISTER_KERNEL_FOR_ALL_DTYPE`
as explicit unresolved diagnostics instead of silently dropping variants.

Implement one risk slice per commit, without changing the execution interface:

1. overload/template and registration binding;
2. cross-function arguments and returns;
3. type/range and integer overflow reasoning;
4. loop summaries and bounded invariants;
5. memory byte/offset contracts;
6. launch/thread-index contracts;
7. dependency closure and external-boundary summaries.

Each slice must preserve unknowns as gaps, add focused fixture tests, run the fixed Paddle
target smoke, and pass the complete repository gates.

- Slice 7.1 commit: `refactor: preserve unresolved registration macro bindings`.
- Slice 7.2 commit: `refactor: preserve cross-function return uncertainty`.

Slice 7.2 makes cross-function return contracts explicit. Function models persist a parsed
`return_type`, return-statement source types, and per-call result types. Binding first proves
argument correspondence and then uses the observed result type to select an overload. Exact and
implicit matches are retained as such; dependent, missing, ambiguous, and incompatible return
types remain `unknown`/blocking gaps and never become a guessed compatible model. Constructors
are represented as calls with a canonical `::<constructor>` target and their result type is
preserved. The execution interface and Explorer-controlled ordering remain unchanged.

- Slice 7.3 commit: `refactor: make integer range evidence conservative`.

Slice 7.3 centralizes machine-integer domains and interval arithmetic behind
`modeling.integer_ranges`. Semantic models emit `observations.integer_operations` for arithmetic
and integral casts, including the target domain, mathematical range, and `observed`/`unknown`
status. Signedness changes, narrowing conversions, division by a range containing zero, and
intervals outside the target domain stay unknown. Boundary contracts turn those records into
blocking gaps and symbolic paths preserve the same blockers; no fixed capability order is added.

- Slice 7.4 commit: `refactor: preserve loop bounds and invariants conservatively`.

Slice 7.4 preserves `for` initialization/update clauses in the IR and adds the deep
`modeling.loop_summaries` seam. Canonical constant induction loops can expose a finite
iteration bound and progress invariant only when the induction variable, direction, step,
machine domain, and terminal value are all proven. Dynamic bounds, missing updates, direction
mismatches, and terminal overflow remain `unknown`; boundary contracts and symbolic paths carry
those loop-bound and loop-invariant gaps without imposing a capability order.

- Slice 7.5 commit: `refactor: preserve memory byte and offset evidence conservatively`.

Slice 7.5 adds the deep `modeling.memory_ranges` seam for normalized allocation/copy calls. It
extracts only explicitly known byte/offset argument positions and reuses integer range evidence;
non-negative byte ranges can be observed, while pointer provenance, allocation capacity, lifetime,
and unbound offsets remain unknown. Boundary contracts expose separate bytes, offset, and capacity
records, and symbolic paths inherit their gaps without turning argument evidence into an access
safety proof.

- Slice 7.6 commit: `refactor: preserve launch geometry and thread index evidence conservatively`.

Slice 7.6 adds `modeling.launch_contracts` for positive grid/block dimension ranges and recognized
CUDA built-in index expressions. Geometry can be observed from explicit positive ranges, but thread
index coverage, relation to geometry, synchronization, and kernel access bounds remain unknown.
Boundary contracts split launch geometry, dimensions, and thread-index evidence; symbolic paths
carry the resulting blockers without GPU execution or a mandatory launch-analysis step.

- Slice 7.7 commit: `refactor: preserve dependency closure and external boundaries conservatively`.

Slice 7.7 exposes transitive dependency nodes from the existing contract index through
`modeling.dependency_closure`. Internal models, explicit public-contract external boundaries,
missing transitive models, incomplete contracts, and recursive cycles receive stable summaries.
Only a complete evidence-backed closure is observed; boundary contracts and symbolic paths retain
unknown closure/external-boundary gaps instead of treating a resolved direct call as a closed proof.

## 11. Global Acceptance Gates

Every implementation phase must run:

```bash
source /root/.venv-lihaoyang08/bin/activate
export PROJECT_ROOT=$PWD
source scripts/workspace-env.sh
python -m pytest -q tests
python -m ruff check src/paddle_phi_analyzer tests
python -m ruff format --check src/paddle_phi_analyzer tests
python -m compileall -q src/paddle_phi_analyzer tests
git diff --check
git status --short
```

The fixed Paddle target smoke validates session creation, identity hashes, locked profile,
scope reads, capability catalog, artifact lineage, and acceptance status without compiling,
linking, invoking NVCC, launching GPU code, or modifying `.workspace/paddle`.

## 12. Non-goals and Risks

- No automatic recipe, planner, retry loop, fallback selector, reviewer role, or finalizer is
  hidden behind the execution module.
- No remote capability service is introduced in this migration.
- Python adapters are trusted in-process code; subprocess controls are process-level unless a
  higher-level sandbox is supplied.
- Atomic file transactions may leave unreferenced staging data after a crash; graph audit must
  never reference partial evidence, and later cleanup can be independent.
- Runtime contract depth is a prerequisite for semantic depth; semantic slices must not add
  caller-visible special cases.
