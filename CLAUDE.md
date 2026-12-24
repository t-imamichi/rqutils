# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**This file holds only the rules.** Every measurement, post-mortem, rejected alternative and dated
record lives in **`NOTES.md`**, or in the `poc/*.md` write-up a NOTES entry points to — read it before
changing anything here that looks redundant or over-engineered, because most of it is load-bearing for a
reason someone had to find the hard way.
When a rule needs evidence, it points there rather than restating it.

## Environment

- **Always `uv run python`**, never bare `python` — the venv at `.venv` is managed by uv.
- **`qiskit` is a required dependency**; `mpl`, `qutip`, `mpi`, `docs` and `dev` (pytest, ruff, ty, rumdl,
  codespell) are extras and are **not** installed by default. Pull those in per invocation:
  `uv run --extra mpl python <script>`. `qiskit` is required because it is a public *input*
  type (`PauliSumXZ.from_paulisum` takes a `SparsePauliOp`, `svsim` takes a `QuantumCircuit`) — the
  `HAS_QISKIT` guards stay regardless, since they turn a broken install into a `RuntimeError` at the
  call site rather than an `ImportError` at `import rqutils`. The `qiskit` extra survives as an **empty
  alias** so the `--extra qiskit` invocations throughout this file, `NOTES.md`, `markdown/` and the
  `poc/` docstrings keep resolving; it installs nothing.
- **Every multi-process run needs `--extra mpi`.** `mpi4py` is an extra rather than a dependency because
  it builds against the host MPI, so requiring it would make every install depend on a system MPI, and
  nothing under `rqutils/` imports it — only `examples/{sqd,svsim}.py --gpus mpi`
  and `poc/*.py --devices mpi` do, via
  `jax.distributed.initialize(cluster_detection_method="mpi4py")`. `mpirun … --devices mpi` without the
  extra raises at that call.
- **No `timeout` on macOS** (it is GNU coreutils) — use the Bash tool's own timeout.
- **The Bash tool runs zsh, not the login shell fish: quote globs** (`--include="*.py"`). An unmatched
  glob aborts the *whole* command line with `(eval):1: no matches found`, which reads as "no results";
  fish syntax (`for …; end`) fails to parse, a bare `=word` is expanded (`echo ====` errors), and
  `read path` clobbers `PATH` (zsh ties the two), so name loop variables anything else.
- **macOS `sed -i` needs an explicit backup arg** (`sed -i '' 's/x/y/' f`). Without it BSD sed reads the
  filename as the suffix and fails — **while exiting 0**, so it looks like a successful no-op. Prefer a
  short `uv run python -` heredoc for in-place edits (system `python3` is older than the venv's), and assert the match count before writing.
- **Don't put `cd` in a backgrounded command.** "Session cwd remains" applies to *subsequent* commands,
  not the backgrounded one, so `cd /tmp && uv run ...` leaves the project and fails with `No module
  named jax`. Use `uv run --directory <project>`.

### Git

- **No network access**: `git fetch` fails. `origin/*` is whatever the last fetch left, so
  `rev-list --left-right --count` can report `0 0` for commits that were never pushed — and the reverse.
- **`git branch -r --contains <sha>` plus `git reflog show origin/<branch>` is the reliable check**
  before amending, rebasing, or any force-push. The reflog distinguishes `update by push` from a fetch.
- **`dev` is this line's only live branch; `main` is upstream's, and the two have diverged.** They
  share only `dc63162`: with `origin/main` at `9b1450b` (2026-12-17) `dev` holds 610 commits it lacks and
  `origin/main` 73 that `dev` lacks (sharded `uniquify_states` and `get_xsource`, `orth=` excited
  states in `ground_locg`), by another maintainer, through merged PRs. `main` keeps a single
  `rqutils/sqd.py` and the older `ground_locg` signature, so **a `dev → main` PR is a reconciliation, not
  a fast-forward**, and a change for upstream is built against `main`'s code, not ported from `dev`.
  Local `main` only tracks `origin/main` (a strict ancestor of it); never commit to it.
- **`metal` is a stale reference branch** — do not merge it, and do not delete it: it alone holds the
  segment-sum diagonal builder for ragged X groups. It is *ahead* of `dev` in commit count, which makes
  it look like pending work; it is not. A closed idea's record is its note, not a kept branch.
- **Integrate with `git merge --ff`**, not `--no-ff`. Older history shows merge commits; that is not the
  convention to follow.
- **A background review agent may `git stash` your working tree.** One silently reverted an in-progress
  edit mid-turn; the "file modified on disk" warning was the only signal. Commit before running one.
- **Worktrees need `worktree.baseRef: "head"`** (already set in `.claude/settings.json`). The default
  `fresh` branches from `origin/main`, which predates the `dev` extra, so `uv run --extra dev` fails
  outright.

### Docs

`docs/` holds only the published Sphinx source; working notes and request/response memos live in
`markdown/`, and proof-of-concept scripts in `poc/`.

**A POC's results go in a `poc/<name>.md` write-up beside its script, not in `NOTES.md`.** Follow
`poc/sparse/pairs.md`: a provenance line (script, hardware, date), numbered sections by topic rather
than by date, a "What it means" and an "Open" section, and a closing section on the script checked
against its argparse. A superseded claim is stated once, in its final form, with what was retracted.
Say so when no committed script reproduces a number. `NOTES.md` keeps the entry's `###` heading
byte-identical — code, this file and `markdown/` cite headings as pointers — under a 1–4 line verdict
ending in `` `poc/<name>.md` §N ``.

**`examples/` and `tests/` (the scratchpad notebooks) are the original files from `main`; don't touch
them unless asked.** New tests go in `test/`, new scripts in `poc/`.

```bash
cd docs && uv run --extra docs make html    # output in docs/build/html
cd docs && uv run --extra docs make clean   # also removes source/apidoc (not committed)
```

**Sphinx caches: a rebuild prints no warnings even when they exist.** `make clean` first, or a docstring
regression reads as a clean build. Note `grep -c warning` on the output counts the "build succeeded, N
warnings" summary line too.

## Linting and type checking

```bash
uv sync --extra dev --extra mpl --extra qutip --extra docs   # once; `mpi` may be added, it no longer matters
uv run make check     # codespell, ruff check + format --check, ty, rumdl -- all must stay clean
uv run make format    # the fixing counterparts; review the diff, `ty check --fix` edits code
```

`ty` needs `mpl`/`qutip`/`docs` installed, or it reports their imports as 6 real `unresolved-import`s.
`poc/` loads `mpi4py` through `importlib.import_module` so `ty` is clean with or without the `mpi` extra; a
static import needs a suppression that is *unused* whenever `mpi4py` is installed, and `make format`'s
`ty check --fix` then deletes it. Keep the dynamic form. `examples/` keeps its static import and is
outside `make check`'s targets. (A global `unused-ignore-comment = "ignore"` is
the wrong trade -- that rule is what flags the other six suppressions going stale.)

Config is in `[tool.ruff]` / `[tool.ty.rules]` in `pyproject.toml`, and every suppression carries the
reason it exists — read those comments before adding another. Pre-commit runs only whitespace/EOF/YAML/large-file hooks, not ruff or ty. Notebooks are
excluded from both: they get names from IPython magics that static analysis cannot see.

- **A global ignore hides real defects; prefer a per-line `# ty: ignore[rule]`.** Several `ty` rules are
  `ignore`d because JAX ships almost no type information and numpy's stubs are stricter than the
  dtype-generic `npmod` convention allows — but prefer fixing a real finding over widening the list.
  Count first with `ty check -c 'rules.X="error"'`, then read the diagnostics rather than the count.
  The two patterns that work are a per-line suppression where the stub is genuinely wrong, and
  `@overload` where a runtime flag picks the return shape.
- **New scripts under `poc/` trip a rule the library does not: B023**, a function in a `for` loop
  capturing the loop variable — endemic to benchmark harnesses; bind it as a default arg
  (`lambda vec=vec: ...`). `ruff --fix` does not resolve it. E402 is not enabled under the current ruff,
  so imports after the mandatory `jax.config.update('jax_enable_x64', True)` need no `noqa`.

## Testing

```bash
uv run make test                       # whole suite, parallel (`-n auto`)
uv run pytest -v -x                    # serial: verbose, stop at first failure
```

**Run the full extras** — `--extra dev --extra mpl --extra qutip` — or tests **silently skip**. The
qiskit reference comparisons this file treats as the trustworthy oracle need no extra, since
`qiskit` is a required dependency; `mpl` and `qutip` still do. A fresh worktree gets a bare venv, so
this bites there first.

**Don't run the suite for a markdown-only change.** `testpaths = ["test"]` and
`python_files = ["test_*.py"]`, so pytest never looks at `*.md` — the result is known before it runs, and
a green run that could not have been red dilutes the signal. `git status --short` is the check; `make
check` still applies, since codespell and rumdl read markdown. **Docstrings are the exception**: they live in
`.py`, so editing one *is* a code change for `ty` and the docs build.

`test/conftest.py` enables `jax_enable_x64` before any `rqutils` import — every tolerance depends on it
— and holds the shared reference helpers, each validated against qiskit before being trusted. It also
configures caches taking the suite from ~53 s cold to ~12–20 s warm under `-n auto`. One `test/test_<module>.py`
per module, except `sqd`, split by concern into `test_sqd.py` (end-to-end, validation, tolerances),
`test_sqd_kernels.py`, `test_sqd_hproj.py` and `test_sqd_sharded.py`; helpers two of them share live
in `conftest`. `test/sharded/*.py` are subprocessed under
`XLA_FLAGS=--xla_force_host_platform_device_count=4` (the device count must be set before jax
initializes) by `conftest.run_sharded_child`; not named `test_*`, so pytest does not collect them. Each
imports `common` first and prints one JSON object through `common.emit` after every case has run, so a
child that dies partway fails rather than passing on a partial grid. The scratchpad notebooks are in
`tests/`, outside `testpaths`.

### Writing tests

- **Tests are organized by defect.** Name the defect a new test locks down and record the measured wrong
  value. Prefer an *independent* reference (dense construction, scipy, qiskit) over self-consistency:
  several bugs made every internal path agree on the same wrong number.
- **A "does X change the answer?" test needs an arm where X is truly absent.** Verify that; don't infer
  it from the parameter being unset.
- **Fixtures are built inside each test body; there are no `@pytest.fixture` state generators.**
  Deliberate — tests pick a seed for a specific pathology and assert the fixture still has it, and
  moving draws into fixtures makes RNG stream position depend on fixture ordering. Keep new generators
  as plain functions taking `rng` **last**: `real_pauli_strings(num_qubits, count, rng)` (strings only —
  draw coefficients separately), `unique_states(num_draws, num_qubits, rng)`.
- **Sweep `matvec`, don't sample it** — bugs hide behind the default `"indices"`, and one needed a
  *complex* fixture rather than just the parameter varied.
- **A physically-motivated fixture can invert a conclusion a synthetic one reaches.** Build it from the
  Hamiltonian's own structure; `poc/hash_partition`'s `xxz_krylov` is the pattern. And **check the
  fixture exercises the thing under test** — a hop on qubits 0-1 gives a band-limited subspace a 0% hit
  rate, so the search is never called.
- **For a change that must not alter the trajectory, assert the iteration count, not the energy.** A
  batched matvec reusing the wrong vector still converges to the correct eigenvalue on a
  well-conditioned fixture — measured 55 iterations against 50 at dim=24, 137 against 117 at dim=256 —
  so `pytest.approx` on the eigenvalue passes the mutant while `int(a[2]) == int(b[2])` kills it.
- **Don't assert an exact float boundary against a separately computed value.** Two summation orders
  over the same numbers differ in the last ulp, so an `x == threshold` arm tests floating-point
  associativity rather than the code. Test strictly inside the region.

### Mutation testing

**Verify a new test fails against the bug it targets by reverting the fix in place.** A copy of the repo
does not work — the venv holds an editable install pointing at the original. Mutate `@jax.jit` code in a
**fresh subprocess** or both arms reuse one compiled kernel. `NOTES.md` has the recipe.

**Undo a mutation with `cp` from your own backup, never `git checkout <file>`.** The file usually holds
unrelated uncommitted work; a checkout discards all of it, and the suite passes either way so nothing
flags it. The restore step is the half that matters.

Five reasons a mutant survives that are *not* missing coverage:

- **Wrong layer or branch.** Check which branch your fixture reaches before concluding anything.
- **Fixture too small.** If the defect is in how something *scales*, the fixture must span that axis —
  magnitude, not just code path. A threshold thousands of times looser than the correct one is still
  satisfied by the solver's own overshoot on a small fixture.
- **Compounding guards.** Some guards are only reachable when other defects coincide. Look for a more
  direct assertion — the invariant itself, or `debug=True` diagnostics — before recording a negative.
- **The option is a genuine no-op on that fixture.** To prove an option does nothing, compare traced
  graphs (`jax.make_jaxpr` string equality), not energies: a *working* option can return a bit-identical
  energy, so "same as baseline" is satisfied by both arms and pins nothing.
- **The line is redundant in the library.** An early-out whose condition a later line already covers
  changes speed, not answers — there is nothing to pin. Check for a subsuming branch *and* for an
  earlier guard returning first, which is the mirror trap: `_is_lex_sorted`'s duplicate-row test was a
  second copy of the filler test, because fillers are caught two lines above the pass it named.

### Sharding tests

- **Multi-device paths are testable on CPU** via `--xla_force_host_platform_device_count=4`. Correctness
  only — timings under virtual devices are meaningless.
- **`with jax.set_mesh(mesh)` scopes the mesh; the bare call is global.** A test needing both arms uses
  the `with` form, and a mesh-rejecting entry point is testable only that way.
- **Virtual devices cannot test multi-*process* at all** — they are one process, so every device is
  addressable and the entire class of "spans non-addressable devices" errors is unreachable. That is how
  `sqd` shipped unable to return its own eigenvalue on a 4-node mesh (`float()` on a rank-0 array whose
  sharding names the whole mesh). **Anything reading a device value on the host needs a real
  multi-process run**, or `_host_scalar`-style handling by construction. `poc/sqd-multinode.md` §1 has the
  wrong gathers this produced.
- **`addressable_shards` is topology-dependent, so assert its length.** It holds *every* shard when one
  process owns the mesh and only *this rank's* when it does not, so concatenating it is exact
  single-process and **silently partial** across processes — measured, 50782 rows against a true 157051,
  no error raised. Compare against `sharding.num_devices` before trusting it.
- **A collective inside a conditional deadlocks.** `process_allgather` is whole-world, so a rank that
  skipped the branch never arrives and the job dies on a shutdown barrier at `2/4 tasks`. Prefer a local
  read, or scope the collective to the sub-mesh (`jax.jit(out_shardings=P())` under
  `jax.set_mesh(arr.sharding.mesh)`).
- **Assert the sharding *spec*, not just the values.** A replicated run agrees with single-device to
  exactly 0.0, so "correct but silently unsharded" is invisible to value comparison.
- **A guard on a sharding decision may be invisible single-device.** If a change touches resharding, add
  a `test/sharded/*.py` case and mutation-test it *there*; `conftest.run_sharded_child` is the driver.
- **`poc/sharding.py` is the fuller harness.** Run it after any change to
  `ground_locg`'s reductions or helper signatures, not just after touching `sqd`.
- **`svsim` requires `mesh.size` to divide `2^num_qubits`** — documented rather than fixed, since a state
  vector's indices *are* the basis states and cannot be padded. `PartitionSpec(None)` replicates.

## Measuring

- **Use `eigvalsh` or sparse `eigsh(k=1)`, never `eigh`** — 77 s vs 0.02 s at the sizes here.
- **A/B whole calls against a worktree of the pre-change revision**, not a predicate in isolation. A
  predicate microbenchmark has twice reported a regression that whole-call timing showed to be zero.
- **An in-process A/B of a patched kernel needs a function of its own per arm, and a check that it took.**
  A second `jax.jit` of the same function reuses the first's trace, so a table read at trace time is
  patched for neither: both arms ran the shipped kernel. Assert the arms' `.lower(...).as_text()` differ.
  `poc/sparse/layout.md` §4.
- **A/B both arms warm.** Changing a traced expression invalidates the compilation cache; one cold run
  measured 125 s against a warm 20 s, which reads as catastrophic and is not.
- **Pass arrays as arguments to a `jit`ted benchmark, never close over them.** XLA constant-folds a
  closed-over input, so the work happens once at trace time — 0.175 ms against a true 40.8 ms, a 233x
  phantom speedup. The tell is a `slow_operation_alarm ... Constant folding` line, not an error.
- **Ask how many times per solve the target is paid, before believing any ratio.** A one-off precompute
  is 4.5–8.4% of a solve, so Amdahl capped one 5.6–9.4x optimization at 1.09x; a per-matvec target
  consumed ~129 times kept most of its 5.0–8.2x. Same solver, opposite outcomes, one discriminator.
- **A quantity measured at one size is not a law.** Sweep the parameter before calling something flat,
  and prefer a ratio of two measured terms over an absolute.
- **For memory and compilation counts, ask XLA rather than a formula.**
  `fn.lower(*args).compile().memory_analysis().temp_size_in_bytes` and `fn._cache_size()`. Byte-count
  formulas have predicted a saving where the measured peak *rose*.
- **A broken arm flatters its own benchmark.** An undersized capacity, a dropped term, a truncated
  candidate list all do *less work* and so report a *better* number. Verify the output before quoting
  the time.
- **A single noisy arm can make a real win unresolvable — interleave the arms instead of raising
  `trials`.** `fmt_ratio`'s noise floor is the *max* of the two spreads, so one outlier in either arm
  suppresses the verdict however many trials you add: a 1.21× win sat at "UNRESOLVED, noise floor
  66.6%" across three re-runs, the ON arm tight at 1.4% and OFF dragging a tail. Alternating the two in
  one loop and reporting min/median plus a paired win count settled it at 1.21×, 25/25 rounds. Add the
  paired count to any A/B whose spreads straddle the effect.
- **A memory delta's *sign* can depend on the operator, so name the operator with the number.**
  Batching `ground_locg`'s matvec pair measured −16.00 B/slot through `run_sqd` (the gather is paid once
  instead of twice) and *+1 vector* against an elementwise operator with no gather to save — same code,
  same method, opposite conclusions. When two measurements of one quantity disagree, suspect the fixture
  differs before deciding either is wrong.
- **Verify the referent of a cross-reference, not just that it resolves.**

## Architecture

Eight modules under `rqutils/`, largely independent: only `sqd/ → {paulis/symplectic.py,
ground_locg.py}` and `qprint.py → paulis/general.py` couple them. `_types.py` and `math.py` are support.

### Two unrelated Pauli representations — do not confuse them

**`paulis/general.py`** — dense generalized (Gell-Mann-like) basis for arbitrary dimension. Public
surface is `paulis(dim)`, `pauli_matrices(dim)`, `components()`, `labels()`.

- Normalization is `tr(λ_k λ_l) = 2δ_kl`, so **`λ_0 = sqrt(2/n)·I`, not `I`** — the most bug-prone
  invariant here.
- Basis-index ordering is fixed by a shell-by-shell construction loop, and `components`/`labels` both
  index by basis position, so a reordering would disagree with the labels users read while every
  function stayed self-consistent.
- Shapes: `paulis(dim)` → `(d1², …, D, D)` (basis axes *first*); component arrays → `(…, d1², …)`
  (component axes *last*). Everything is memoized keyed by a `tuple(int)`-normalized `dim`.

**`paulis/symplectic.py`** — `PauliSumXZ`, a bit-packed qubit-only form for JAX/GPU. Convention
`Q = (-i)^{x·z} Z^z X^x` with **little-endian qubit ordering** (Qiskit's `.x`/`.z` are reversed on
ingest). Terms are grouped by unique X signature, Z groups zero-padded to a rectangle, the
`(-i)^{popcount(x&z)}` phase folded into the coefficients, then `np.packbits`.

- Signatures always reserve **one pad bit at position 0**, aligning with the pad bit consumers put in
  their state bitstrings — not optional, so alignment cannot be got wrong.
- Decoding a packed signature back to an integer must shift by `8*nbytes - (num_qubits + 1)`; dropping
  the `+1` silently returns a *permutation*.
- **A complex coefficient raises** (non-Hermitian); there is no `force_real` flag and none could work.
  Check `.c.dtype` if you need float64.
- **Real groups come first, counted by the static `num_real_groups`**, so `run_sqd`'s `TABLES` caches
  their diagonals as float64 even when one odd-Y term makes `.c` complex (0.63–0.66× memory). Only
  `TABLES` splits: `INDICES` measured 0.92× on one Hamiltonian (`poc/real-groups.md` §6). Never reorder
  groups after construction: a complex group inside that prefix loses its imaginary part silently. `0`,
  the default, promises nothing.
- **`term_counts` and `identity_first` are static too**, filled by `from_paulisum`: each group's Z-term
  count and whether group 0 is the identity. `run_sqd`'s `"indices"`/`"onthefly"` trust them to sum
  each diagonal over a fixed trip count, bucketed by count, the identity's cached once per solve —
  `get_diagonal`'s `while_loop` synced with the host per term on a GPU (`poc/dense-tune.md`). Reordering
  groups breaks these as well. Both are required: there is no `while_loop` fallback.
- **`zfree_first`** (static, required) flags groups whose term 0 has no Z part;
  `from_paulisum` moves that term first. Those kernels fold it into a constant (1.28–1.50× CPU,
  1.13–1.18× GH200, `poc/dense-codes.md`). A flag on a term with a Z part is a wrong diagonal, not a slowdown.

### `sqd/` — sample-based quantum diagonalization

Project a Pauli-sum Hamiltonian onto the subspace spanned by computational-basis bitstrings and solve
matrix-free. `sqd(...)` is the entry point, `hproj(...)` the dense/debug path — and `hproj` **raises under
a mesh**, deliberately: it returns a host scipy matrix, so sharding buys it nothing. Call it outside the
mesh context (`poc/sharding.py` is the pattern, building its dense oracle outside its
own `with jax.set_mesh(...)` block).

**Return shapes.** `sqd` returns 3 values with `return_eigvec=True` (`eigval, eigvec, basis`) and a bare
`float` otherwise — not a 5-tuple; the convergence flag and subspace dim are consumed inside `sqd`,
which raises on non-convergence. It also recomputes the residual after every solve, never from a cached diagonal, and
raises `EigenpairCheckError` — a distinct subclass, and its message must never say "did not converge",
since callers retry on that substring. `run_sqd` returns a `SqdResult` named tuple (optional fields `None`)
and fills `residual`/`ax_norm` only under `check_residual=True`; pad its input with `_pad_states`. `hproj` returns a scipy `csr_array`, so `np.asarray()` on it yields a
**0-d object array** and the failure surfaces frames later as `IndexError`. Use `.toarray()`.

**Two invariants that produced silent wrong answers:**

- **States carry one extra zero pad bit at position 0** before `packbits`, aligned with
  `PauliSumXZ`'s by construction. Filler slots from uniquification are `255`, detected via
  `states_u[:, 0] >> 7`.
- **`states` must be lex-sorted** — `get_xsource` is a binary search, not a sort. Always required;
  `hproj(unique_states=True)` skips its `np.unique` and so can violate it. Two paths selected statically
  on width (`uint64` keys for `B ≤ 8` bytes, explicit lexicographic beyond) — a **correctness** boundary,
  not a performance one.

**`matvec=` takes a `Matvec` member** (a `StrEnum`; plain strings raise `TypeError`, since the string form was
never released) **naming the kernel by what it stores**: `"onthefly"` (nothing; sources searched and factors
computed every matvec — the memory floor), `"indices"` (per-group source-index tables; the default) and
`"tables"` (indices *and* factors), plus two sparse kernels, `"pairs"` (each transition once, with its
factor) and `"bcsr"` (each entry by row). `"csr"` and `"ell"` were removed for `"pairs"`, dominated or mixed on both backends
(`poc/sparse/tune.md` §3); `poc/sparse/legacy.py` keeps them for the POCs, keyed by string name.
**On CUDA `_scan_add` carries a complex `out` as real and imaginary parts; don't merge them** — XLA's GPU
scatter would split the whole carry every scan step, 2.5–17.9× per iteration. The split loses on CPU, so
`platform_dependent` keeps it CUDA-only (`poc/sparse/split.md`). No scatter is marked
`indices_are_sorted`: it slows a GPU scatter 2–3× and buys a CPU nothing (`poc/sparse/tune.md`).
`"pairs"`' entry count depends on the data, so `sqd()` builds it **host-side before the jitted solve**
(in `2^19`-entry chunks on a GPU, `_GPU_PAIRS_CHUNK`, else `2^15`, its sort by `i` done on the device),
rounding the chunk count to `m·2^k` (8 ≤ m < 16) so the solve recompiles per size class. Entries with an exactly-zero factor are dropped before the sort (`_nonzero_pairs`), so the int32 entry guard
counts stored entries; XX+YY hops cancel on aligned spins, 86% of `type1`'s pairs. The check must keep reading the unfiltered `pairs`. It is
`sqd`-only (`run_sqd` and `apply_h` reject it), **term-parallel under a mesh** (`_sparse_operator(..., mesh)`, applied by `_apply_pairs_mesh`: one
contiguous slice of the flat entries per device, balanced to one entry, one all-gather and one reduce-scatter per matvec; every process still builds the
whole host operator, so multi-process is unrun), and its
residual check runs on the host after the solve, from the build's searched pairs and recomputed
diagonals (`_sparse_residual`), so it reads none of its cached data. Measurements: `poc/sparse/pairs.md` §9–§10.
Before 2026-09-26 `matvec=` was `cache_level=(source_indices, diagonals)`, the three being `(0, 0)`, `(1, 0)` and
`(1, 2)`; `NOTES.md` and older docs still use the tuples. The other three tuples were dominated on memory
*and* time (`NOTES.md`'s n=100 memory and n=22 six-level timing tables), which is why no name exists for them.

**`"bcsr"` shares `"pairs"`' search, guard, size classes and check; `_SPARSE_KERNELS` maps each sparse kernel to
its build and applies.** Its speed is jaxlib's CPU CSR call, which **a `data` dtype unlike the vector's silently
skips**: keep `data` in `.c`'s dtype; `TestBcsrKernel` asserts the call (`poc/sparse/cpu-kernels.md`).

- **Prefer a stored-index kernel to `"onthefly"`.** `get_xsource` setup is 66–97% of a solve — a figure
  **weighted by call count** (the `J`-fold search per matvec against once), *not* headroom for
  accelerating the precompute, which is only 4.5–8.4% of an `"indices"`/`"tables"` solve. Misreading it as
  the latter is a recorded trap.
- **Which axis dominates is set by `K`**, the Z signatures per X group — a property of the Hamiltonian,
  not the subspace. **Quote `K` with any memory figure and never size from `4 * J * N` alone.**
  `states_size` also rounds **up to a power of two**.

**The public `apply_h` is keyword-only**: name the arrays you have and the strategy follows. Internally
`run_sqd` calls the private `_apply_h_kernel` with an assembled tuple and `matvec` bound via
`functools.partial` — it **must** stay static there, since `ground_locg` splats `args` positionally and
`static_argnames` would never see it. `states_size` exists solely to pin array shapes against JIT
recompilation.

**Rule for a new solver option on `run_sqd`:** forwarded to `ground_locg` by *keyword* → `static_argnames`;
riding inside the positionally-splatted `args` → bind with `functools.partial`. `matvec` is the
second case, `prefilter` the first — so the `static_argnames` list is not evidence that `matvec`
could join it.

**`sqd` forwards `prefilter` but not `precond`** — that gap is deliberate (see Closed investigations).
The prefilter's published 1.88x is `ground_locg`-on-dense-operators and **unmeasured through `apply_h`**,
so treat it as off-by-default plumbing rather than a recommended setting.

**Two initial-vector invariants, both of which returned a wrong eigenvalue with `converged=True`:**

- **`run_sqd`'s initial vector is a deterministic pseudo-random spread (`_spread_seed`), not a one-hot.**
  A one-hot cannot leave its connected component, so a Hamiltonian splitting into disconnected blocks
  silently returned that block's minimum.
- **`vinit_from_min_diag`'s added weight must carry the seed component's own sign.** A bare `+1.0`
  subtracts where the seed is negative. Don't replace `jnp.sign` with `copysign` — the seed is complex
  whenever the coefficients are.

**`states` must be replicated today, but that is not fundamental.** The `13 * N` per-device cost is the
one term the `"onthefly"` floor cannot shed. Only `searchsorted` fails on a partitioned `[N, B]`; a
hash-ownership-plus-local-search design is verified bit-identical at 16× less per-device memory, and the
popcount diagonal path already shards with zero collectives. **Hash the whole key, not a prefix, and not
a range split.** `uniquify_states` is the exception — its output feeds a binary search so it must stay
globally lex-sorted, which needs *range* partitioning; that is built and bit-identical too. What remains
unverified is whether the routing pays, which needs a real interconnect. `poc/partition-states.md` has the cost tables,
the balance measurements, the dead ends, and what is unbuilt. **A sort is the anti-pattern for sharding**
— only elementwise ops and reductions survive a partitioned axis.

### `ground_locg.py` — the eigensolver

Single-vector (block-size-1) LOBPCG specialization used as `sqd`'s eigensolver, with the Rayleigh–Ritz
step solved analytically (`eigenpair_2x2`, `eigenpair_3x3` via Cardano) rather than via `eigh`, to keep
memory down for huge vectors.

**Why LOBPCG rather than Davidson, measured against `diaglib`'s implementation of both.** Davidson's
footprint is *linear in history depth* (51 vectors/eigenpair at its competitive depth 25, against
`ground_locg`'s measured 8), and it buys its matvec advantage with that memory almost linearly. At
*matched* memory the two regimes split: Davidson is ~1.9x better on a diagonally dominant operator, and
~1.4x worse on a non-dominant one. `sqd`'s projected `H` is **not** diagonally dominant — the same fact
that closes `precond` — and `N` is the binding constraint, so this is the regime where LOBPCG wins.
Accuracy is comparable, with `ground_locg` better at the residual floor. Don't switch algorithms without
redoing that measurement on a physical Hamiltonian.

**Every guard in it is load-bearing and was measured**; `markdown/locg.md` catalogues seven defects that each
failed *silently* (it is stale on scope and line numbers). Don't "simplify" the balancing, the
re-orthogonalizations or the zero-direction masks, don't unify `body_iter1`'s exclusion bound with
`body()`'s, and don't reintroduce the one-matmul `_compute_sas` form.

**The re-orthogonalization pass counts are fixed at 2 deliberately — don't make them adaptive.** Measured
`|⟨x|y⟩| ≤ 1.3e-16` across diagonal shifts 0–1e12, against the `diaglib` reference implementation's
`tol_ortho = 2·eps ≈ 4.4e-16`: a measured loop would exit at its first check every iteration and cost an
extra O(N) reduction to learn that. Nor can 2 drop to 1 — a well-conditioned fixture cannot tell them
apart, but `TestProjectOut` fails at once.

**Sharding-transparent only if the `mat` callable preserves output sharding** — that contract is why
every `apply_*` in `sqd/` passes `out_sharding=jax.typeof(vec).sharding`.

**Convergence is `‖r‖ < max(atol, rtol·(‖Ax‖ + |θ|))`** — either arm suffices.

- `atol` is an absolute residual bound, default `0.0` (no absolute arm). **`None` is rejected**: a
  derived absolute bound is the unintuitive construct this replaced.
- `rtol` is a fraction of the operator magnitude — the `np.allclose` meaning, dimension-independent.
  **`None` is accepted** and resolves to `4·eps` of the *promoted* dtype, which cannot be a literal: a
  hardcoded float64 value exhausts a 500-iteration cap at float32.
- **Do not put an `n` factor in `rtol`'s scale.** It makes the bound exceed `‖A‖` at large `n`, so the
  first iterate reports convergence on an arbitrary eigenpair. The reason is the **disjunction**: a
  dimension-dependent arm is fatal here because either arm suffices, but harmless in a conjunction, where
  it can only tighten. `diaglib` ships `‖r‖/√n < tol AND max|r| < 10·tol` and is safe for exactly that
  reason — don't read its `√n` as licence for one here.
- **Both arms are guarded against accept-anything** (`rtol >= 0.5`, `atol >= Σ|c_k|`), and a below-floor
  `atol` raises **only when `rtol == 0`** — with a live relative arm it is harmless, and rejecting it
  would fire on correct input. The floor is `4·eps·Σ|c_k|`, exposed as `residual_floor`.
- **`converged` requires a finite θ.** A zero or non-finite iterate has no Rayleigh quotient, so the
  seed step sets θ to NaN (`_theta_of`), the flag needs `isfinite(θ)` and the loop stops on a NaN θ;
  `sqd` raises `EigenpairCheckError` on it *before* reading `converged`. `body()` has no `_theta_of` on
  purpose — its `x` is invalid only when θ already is. Without the seed-step guard a zero `xinit`
  returned a converged `0.0` (`NOTES.md`, "ground_locg.ground_locg: a zero or non-finite iterate
  reported convergence").

**`prefilter` needs `prefilter_hi`, a true upper bound on `λ_max`, and there is no way to compute one
from matvecs.** Kuczyński–Woźniakowski (1992) prove it. The array path derives Gershgorin automatically;
a **callable raises** without it; `sqd` passes `Σ|c_k|`. Don't "fix" a missing bound with a
power-iteration or Lanczos estimate — that defect returned an **excited** eigenpair with
`converged=True`. Prefer a loose bound: over-estimating degrades resolution smoothly, under-estimating
changes the answer. Its call site must stay **after** the dtype promotion and **before** `body_iter0`.
The prohibition is on a power-iteration estimate as a **filter bound**, not on the estimate itself: as a
*convergence-test scale* it is safe, since under-estimating there only tightens the test. Other
implementations use it exactly that way.

**`sqd` defaults to `prefilter=(32, 2)`** — 1.49× median end-to-end (min 1.15×). Quote *that*, not the
2.43× dense wall-clock or the 5.02× iteration count. `ground_locg` defaults to `None`, since it cannot
derive a bound from a callable.

**`batch_matvec` stacks each group of independent applications into one `(k, n)` call** — the
steady-state iteration's pair, and `debug=True`'s three diagnostics. Needs no kernel change: `sqd`'s
`apply_xgrp` indexes `vec.at[..., xsource]` and scales elementwise, both width-agnostic. 1.15–1.21×
end-to-end at `matvec=Matvec.INDICES` (1.61–1.81× on the pair alone), and it **cuts the sharded
all-gathers** in the compiled loop body **3 → 2** (4 devices, `"indices"`; `test/sharded/batch_matvec.py`
asserts it — the once-recorded 6 → 3 does not reproduce), because the operator's gather is paid once
per group — `jnp.stack` on a `P('x')`
vector gives `P(None, 'x')`, so the data axis keeps its partitioning. `run_sqd` always batches;
`ground_locg` defaults to `False`, since an arbitrary callable need not accept a batch, and an **array** `mat`
raises — its matvec is a `jax.lax.dot`, which rejects a rank-2 rhs. **`"tables"` is the one kernel that can
lose**: everything cached leaves no per-matvec setup to share, so only the stack cost remains — 0.93× at
N=2k, recovering to 1.04–1.09× by N=8k–30k as it amortizes. Every other kernel measured 1.20–1.24×.
`run_sqd` batches it regardless: spinchain's `"tables"` solves run at N ≥ 1.5M, far past the crossover. The
contract is "broadcasts over a leading axis of *any* size", not just 2 — so **any new length check on `vec` must read `shape[-1]`**; a
`shape[0]` check rejected a valid `(2, N)` call as "vec length 2". **Memory depends on the operator and the two regimes have
opposite signs** — measured, not reasoned: against `sqd`'s matvec, whole-`run_sqd` temp *falls* a flat
−16.00 B/slot (0.942×, N=4000–60000), because the unbatched arm holds two gather results live where the
batched arm holds one `(2, N)` buffer; against an elementwise operator with no gather to save, it rises
a vector. So it is not a time-for-memory trade as shipped. Generalizing this is the lever for any site applying one
operator to several independent vectors; the Chebyshev prefilter is **not** one (its terms are
sequential), nor is `body()`'s third matvec (downstream of the Rayleigh–Ritz result).

**`debug=True` runs the full `maxiter`** — it switches `while_loop` to `scan`, so it does *not* stop at
convergence, and appends a dict of per-iteration diagnostics (`x`, `y`, `r`, `theta`, `rho`, `kappa`,
`sas`, `rtol_scale`, `converged`; 2 extra leading rows for the seed steps). With `atol=rtol=0` that makes
the residual *trajectory* observable, which is how a floor or plateau gets measured. `sqd` rejects that
pair as unsatisfiable; a direct `ground_locg` call does not validate, which is what makes it usable as an
instrument.

**A validator belongs in the module that owns the gate it compensates for.** `_check_prefilter` and
`_check_tols` live here, not in `sqd/`, because this module holds the branches that would otherwise
absorb a malformed value silently. `sqd/` imports them — and is the caller for `_check_tols`, being the
outermost point where `Σ|c_k|` is concrete (`run_sqd` is jitted, and a traced value cannot raise).

### `svsim.py`

JAX state-vector simulator. Gates compile to the same symplectic form and apply via a single
`jax.lax.scan`, so only `x, y, z, cz, rx, ry, rz, rzz` are supported — transpile to
`basis_gates=['rx','ry','rz','rzz']` first. **`sin` is complex128, not real** — it carries the rotation's
leading `i` and the convention's `(-i)^{x·z}` phase, and narrowing it silently breaks every `y`/`ry` gate
and so every transpiled circuit. `cz` is only decomposed on the `QuantumCircuit` path, and is correct
only up to a uniform `exp(iπ/4)`.

**`examples/svsim.py` is the repo's reference for a correct multi-process path**, and the first one
tested on real nodes: it writes `final_state.addressable_shards` per rank with
`h5py`, serialized by `MPI.COMM_WORLD` token-passing and gated on `jax.process_index()`, never fetching a
global array. Follow it rather than inventing a second convention. The asymmetry that let `sqd`'s bug
survive is worth remembering — `svsim` returns a large distributed array, so addressability had to be
confronted to write it out at all, while `sqd` returns a **scalar** that looks innocuous. **The dangerous
return type is the small one.**

### `qprint.py`

Pretty-printer with two orthogonal axes: `fmt` picks the content class (`QPrintBraKet` / `QPrintPauli` /
`QPrintMatrix`) and `output` picks the rendering (`'text'` returns the object for lazy `__repr__`,
`'latex'` a string, `'mpl'` a Figure). `QPrintBase` owns all numerics; subclasses override only
`_qobj_data`, `_add_labels`, `_format_lhs`. **Test the full `fmt` × `output` grid, not a diagonal** —
bugs have lived in cells nothing exercised.

## Conventions when editing

**`npmod`** — numeric functions take `npmod: ModuleType = np` as the last kwarg so callers can pass
`jax.numpy` for traceable execution. **Validation and early returns must be gated on `if npmod is np:`;
Python-level shape inference must NOT be** — it operates on static values and both backends need it
identically. Use `np` explicitly for shape arithmetic, not `npmod` (`jnp.sqrt` rejects the plain tuples
`array.shape` returns). Prefer an unrolled Python loop over `jax.lax.fori_loop` when the trip count is
static — a traced index cannot subscript a static dimension tuple. `components` is the only consumer
left; `TestNpmodParity` pins it, including under `jax.jit`.

**Optional dependencies** — uniform `try: import X / except ImportError: HAS_X = False / else:
HAS_X = True` at module top, every use guarded by `HAS_X and isinstance(...)`, and the runtime path
raising `RuntimeError` rather than failing at import. `numpy`, `scipy`, `h5py` and **`jax`** are hard
dependencies.

**A type alias must name every arm in its `type` statement — never widen one afterwards with
`X |= OptionalType` under a `HAS_*` guard.** A `type` statement is evaluated statically, so the augmented
assignment mutates only the runtime object and the added arm is invisible to a type checker. Naming the
arm unconditionally is safe because a `type` statement is **lazy** — import it under `TYPE_CHECKING` if
not already needed at runtime. **This repo cannot see the defect itself**: `invalid-argument-type` is
`ignore`d, so `ty check` passes against the broken form. The regression tests re-enable the rule
per-invocation via `conftest.assert_type_checks`. Two traps: `ty` silently checks **nothing** for a file
outside the project root, and resolves an alias to an opaque `TypeAliasType` without evaluating it, so no
runtime assertion can pin this.

**Sharding is implicit** — the library reads `jax.sharding.get_abstract_mesh()`; setting the mesh is the
*caller's* job. Examples establish the pattern: a single axis named `'x'` with `AxisType.Explicit`, plus
`jax.config.update('jax_enable_x64', True)` (without x64 you silently get complex64/int32).

**The two mesh accessors are a forced choice.** Only `get_abstract_mesh()` works under tracing; only
`get_mesh()` works with `device_put`. So a host-side placement uses `get_mesh()` and must early-out on
`isinstance(x, jax.core.Tracer)` — which needs an explicit `import jax.core`, or `ty` flags the submodule.

**"Is this array on the live mesh?" is `jax.typeof(x).sharding.mesh is mesh.abstract_mesh`, never
`isinstance(x, jax.Array)`** — a single-device-committed `jax.Array` carries an empty mesh exactly as a
host array does, so the isinstance form admits the very case placement exists to catch.

**Don't index a sharded array to read one element.** `seed.at[i].add(f(seed[i]))` is correct arithmetic
but emits an `all-gather` per read, each materializing the whole vector on every device — which is what
`ground_locg`'s single-vector budget exists to avoid. Use a `broadcasted_iota` mask and an elementwise
`where`; bit-identical, no collective. Check with
`.lower(...).compile().as_text().count("all-gather")`, not by reading the source.

### Comments

**One line, and prefer none. The ceiling is hard: 1–2 lines inline, 3–5 per docstring paragraph.** Over
that, it belongs in `NOTES.md` (evidence) or the docstring (user-facing). State the constraint; never
narrate the code. A measured defect earns **one line plus a `NOTES.md` pointer** — not any length, or the
clause licenses everything, since here every comment documents a measured defect. Check every comment
and docstring you add against it before finishing an edit.

Three failure modes that produce length without content:

- **Editing by appending** — adding a paragraph instead of rewriting, leaving two explanations of one
  statement and often a now-false opening sentence.
- **Restating `NOTES.md`, `markdown/` or a `poc/*.md` write-up.** One statement plus a pointer, wherever a rule would appear twice.
- **A private helper re-explaining its caller.** The public docstring owns the contract; the helper states
  only what is non-obvious at its own site. Three docstrings for one 9-line function is the smell.

### Docstrings

**They feed the published API reference.** Every module opens with a raw docstring that is a full reST
document: over/underlined title, `.. currentmodule::`, prose with `.. math::` derivations, and an
explicit API section. Function docstrings are Google-style (`Args:` / `Returns:` / `Raises:`) via
napoleon. Adding a public module requires **both** those directives **and** a manual `toctree` line in
`docs/source/index.rst`.

Four hazards no tool catches — ruff, `ty`, pytest and the control-char sweep all pass:

- **LaTeX needs a raw string.**
- **`.. autoclass::` needs `:members:`.**
- **`:math:` exponents must be braced.**
- **Body indentation must be uniform** — 8-space continuations in a 4-space docstring make reST read the
  deeper lines as a block quote, nesting `Args:`/`Returns:`/`Raises:` beyond napoleon's reach.

**One `Args:` entry per parameter.** Documenting two in one entry leaves the second absent from the
rendered reference.

**Writing `Raises:` sections finds bugs** — it caught three wrong claims in one pass. Trigger every raise
you document.

## Known rough edges

Downstream-visible breaks and hard limits. `CHANGELOG.md` carries each of these too (one line, under
"Known breaks carried from earlier releases"); add a new one to both.

- **`paulis(dim)`** for multiple subsystems uses `np.einsum` with 3 letters per subsystem, capping at ~17
  subsystems. `sparse=True` for products raises `NotImplementedError`.
- **`N ≤ 2^31 - 1` subspace states**, enforced (`_MAX_STATES`) in `sqd` and `hproj` *and* on
  `uniquify_states`' static `states_size`, where the int32 iota is created — `poc/` scripts
  call the un-underscored helpers directly and reach the iota with neither entry-point guard in the
  chain. `TestInt32Ceiling` covers both sides.
- **`hproj(unique_states=True)` raises on unsorted or duplicate-containing input**, where it used to
  return a silently non-symmetric projection. The check is host-side numpy at 12–14% of `hproj`, on that
  opt-in path only. Pass `np.unique(states, axis=0)` or leave `unique_states=False`.
- **`apply_h` is keyword-only**; the positional `(scanned, cache_level)` form raises `TypeError`. A hard
  break rather than a shim, so the three valid input sets become the only constructible ones. Bind the
  *arrays* for a matvec thunk (`functools.partial(apply_h, xsources=xs, diagonals=dg)`), not a
  kernel name.
- **`apply_h` places a host `vec` on the live mesh but will not round its length.** With `xsignatures=`
  the *`states`* count must divide `mesh.size` (`get_xsource` reshards per state); `xsources=` takes any
  length. Rounding is **declined, not unimplemented** — the two precomputed diagonals put the state axis
  on opposite ends. `markdown/spinchain/rqutils-apply-h-mesh-response.md`; implementation recoverable at `1a339e8`.
- **`hproj` raises under a mesh**, rather than half-supporting one it was never able to serve.
- **`sqd(..., packed=True)` returns *packed* states.** One flag governs both directions, so a round trip
  needs no re-pack — which also removes a hazard, `pack_states` not being idempotent. A caller comparing
  the result against an unpacked array breaks loudly on the shape mismatch. Both overloads annotate
  `StateList`, which cannot express the width, so **`ty` will not catch a caller assuming the wrong one**.
- **`cache_level` is gone, replaced by `matvec=` (2026-09-26)**: `(0, 0)` → `"onthefly"`, `(1, 0)` →
  `"indices"`, `(1, 2)` → `"tables"`; `cache_level=` raises `TypeError`, as does a tuple for `matvec`. The
  same day removed the dominated `(0, 1)`, `(0, 2)` and `(1, 1)` — and with them `apply_h(diag_signs=)`,
  `get_diag_signs` and `compute_diagonal` — and `xcache_groups` (`TypeError`): a solve `"indices"` cannot
  fit now falls back to `"pairs"`, not `"onthefly"`. `run_sqd` always batches; `ground_locg` keeps its flag. Evidence: `NOTES.md`, "`cache_level[1] = 1`
  is dominated on both axes" and "`xcache_groups`: an intermediate count can *raise* peak memory".
- **`tol` is gone**, replaced by `atol`/`rtol` (see `ground_locg.py` above). `tol=` raises `TypeError`
  with no alias, deliberately: it meant *relative* in one revision and *absolute* in the next, so
  silently resolving it to one of the pair would be the worst option. `tol=x` on the absolute form is
  `atol=x, rtol=0.0`; on the relative form there is **no exact equivalent**. Also an **arity** change —
  `ground_locg`'s positional signature gained a slot.
- **Multi-process host reads go through `_host_scalar`.** `float(eigval)`/`bool(converged)` raise
  "spans non-addressable devices" on a multi-process mesh, because a reduction over a partitioned vector
  is a rank-0 array whose sharding still names the whole mesh. Fixed, but the shape recurs: `jax.reshard`
  does **not** help (the spec is already `P()` — the problem is addressability, not layout), and the fix
  must stay non-collective so a rank on another branch cannot deadlock. `main` and `metal` still carry the
  unfixed line.
- **`ground_locg` returns `eigval` NaN with `converged=False` for a zero or non-finite iterate**, where
  a zero `xinit` returned a converged `0.0`. `from_paulisum` raises on a non-finite coefficient. Rule and
  reasons: the `converged` bullet under `ground_locg.py` above.
- **`apply_h` with a real `vec` and complex128 coefficients raises** on the scan carry dtype.
  Pre-existing and reproduces single-device: an undocumented contract that `vec` be promotable to `.c`'s
  dtype.

## Closed investigations — don't reopen without reading `NOTES.md`

- **Restacking `ground_locg`'s basis as `(3, N)`** to cut its vector work. It measured no gain: the
  copy-free form writes the same 51 vectors per iteration, and updating the carry in place adds copies.
  The writes are set by where a reduction must finish before it scales a vector, not by the layout.
  Deferring the normalizations instead is capped near 1.07× per solve, and it touches the guards
  (`NOTES.md`, "a stacked `(3, N)` basis does not cut the vector work").
- **Preconditioning `sqd`**, and `precond` is deleted. It measured well on a *shifted* operator, but
  `sqd` solves the raw indefinite projected `H` where literal Jacobi fails to converge, and the blocking
  argument is structural: no bound on `H`, however tight, reaches the shift those figures used. Six
  routes measured and rejected, including the deflation candidate. Don't reintroduce it as a fallback for
  a missing `prefilter_hi` — that trades a clean `ValueError` for a silent wrong answer.
- **Reducing `ground_locg`'s `O(N)` vector count.** The working set is 7 vectors, measured, and 7 is the
  *algorithmic minimum* for a 3-dim Rayleigh–Ritz basis — so it is a basis-size question, not buffer
  reuse, and no aliasing work helps. The 2-dim variant converges but takes 3.2–11.9× more iterations for
  13.3% off the floor. The module docstring's "three-vector memory budget" means the Rayleigh–Ritz basis,
  **not** the total footprint.
- **Reduced precision in `ground_locg`, both variants.** f32 arithmetic with f64 storage is 0.42×
  end-to-end. f32 *storage* of a carried vector is closed by one measurement: rounding `ax` to f32 raises
  the residual floor 3.1e6× above tolerance, from catastrophic cancellation in `r = Ax - θx`, not a
  tunable tolerance. **The `"onthefly"` floor is 120 B/slot and that is the honest single-device ceiling** —
  lowering it needs a solver with fewer carried `O(N)` vectors, not a dtype change.
- **The Bloom pre-filter for `get_xsource`.** Every mechanic was settled and it is still not worth
  building: it can only attach to the precompute, which is 4.5–8.4% of a solve, so Amdahl caps it at
  1.09×; and the path that would save memory is the one it cannot reach. Three variants separately
  rejected. **The memory lever is the diagonal axis, not this one.**
- **A partial *diagonal* cache is measured and works but is not implemented** — half the diagonal memory
  for 2.45×, bit-identical energies. Two constraints if it is ever built: **do not split both axes**, and
  **one compiled variant per distinct `J'`** (power-of-two rounding makes that *worse*). The overhead is
  4.0% of the memory the split returns, so the dial is only cheap at large `J`.
- **Subspace selection by weight shell + diagonal ranking.** Sound against a *uniform random* baseline,
  which is not what a real SQD workflow produces. Do not build on it.
- **The MLX port**, deleted rather than deprecated because the JAX solver measured faster even on the
  MLX GPU backend. Don't reintroduce a second solver implementation without that measurement going the
  other way first.
- **Reusing `Ax` to cut `body()`'s 3 matvecs to 2.** Measured 1.31–1.42× through `apply_h` (1.5× dense)
  and it makes the **reported residual understate the true one by 59×** in float32, because
  `r = ax − θx` cancels against the staleness the two terms share. **The error originates in the operator
  application, not the reconstruction** — an exact f64 combination of f32 images still drifts 1.43e-07 —
  so every technique that improves how the terms are combined works on the wrong stage. Sixteen arms
  measured (compensated sums, Dekker exact products, f64 widening, six orderings, cycling, fixed and
  triggered refresh, a carried error term, an `⟨x|r⟩` detector): **all sit at honesty
  `TRUE‖r‖/reported‖r‖` = 6.5–13.6× against baseline's 0.95**, and arithmetic accuracy is *uncorrelated*
  with it. Judge any future arm by that ratio, not by spurious-convergence counts, which reward an
  inflated-but-wrong residual. The only clean arms cost their speedup back (~1.10×), matching the +22.1%
  "delayed convergence" the residual-replacement literature reports. Total replacement on a verified
  decision is measured too: honest, 1.09–1.22× at +1 vector, and dominated by a verified Lanczos
  (`poc/lanczos/lanczos.md` §6). Don't reopen without reading the entry.
- **Compensated summation anywhere in `ground_locg`.** `jnp.sum` is already tree-reduced (~1.5e-16
  relative, flat in `N`), a blocked-Kahan `compute_sas` leaves the residual floor bit-identical, and
  compensation **breaks sharding** — sequential accumulation over blocks reshapes a partitioned axis and
  `lax.scan` raises `0th dimension of all xs should be replicated`. The whole family is closed by a
  published measurement: CG with *every* inner product **and matvec** correctly rounded (Ozaki scheme,
  doi:10.1145/3432261.3432270) leaves the true residual at **median 1.002×**, worse in 3 of 8 cases. It
  buys reproducibility and some iteration count, never attainable accuracy.
