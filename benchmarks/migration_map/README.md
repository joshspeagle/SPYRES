# MESA 26.4.1 to SPYRES Migration Map (`#1817`)

This directory holds the split TOML fragments defining the authoritative
mapping from MESA `26.4.1` controls, history/profile columns, hooks, state
fields, and routines to their SPYRES Rust and Python counterparts
(`docs/design/settings-contract.md`, `#1810`).

## 1. Directory Layout and Fragment Conventions

Standard fragment files live directly under `benchmarks/migration_map/`:

| Fragment | Required Row `kind` / Table | Purpose |
|---|---|---|
| `controls.toml` | `[[rows]]` with `kind = "control"` | Namelist parameters (`&controls`, `&star_job`, `&eos`, `&kap`, `&colors`, `&binary_job`, `&binary_controls`, `&astero_search_controls`, `&pgstar`, `&pgbinary`) |
| `columns.toml` | `[[rows]]` with `kind = "column"` | History and profile output columns (`history_columns.list`, `profile_columns.list`, `binary_history_columns.list`) |
| `hooks.toml` | `[[rows]]` with `kind = "hook"` | User callbacks (`run_star_extras`, `run_binary_extras`, `other_*`) |
| `fields.toml` | `[[rows]]` with `kind = "field"` | State derived-type fields (`Star_Info` / `s% ...`, `Binary_Info` / `b% ...`) |
| `routines.toml` | `[[rows]]` with `kind = "routine"` | Explicit upstream Fortran subroutine/function overrides (canonical routine rows are wired dynamically from `routine_table` / `port_manifest` and `github_snapshot.json`, `#1822`) |
| `internal_writes.toml` | `[[internal_writes]]` (`V2-S4`, `#1814`) | MESA-internal runtime `s% <ctrl> =` / `b% <ctrl> =` write sites outside `ctrls_io` |
| `departures.toml` | `[[departures]]` (`#2209`) | Approved or proposed `spyres`-engine departures from MESA `26.4.1` (`spyres map check --ledger <path> --release-check`) |

Sharded fragment stems using a standard prefix (such as `controls_star.toml` or
`routines_kap.toml`) enforce the same `kind` constraint as the base stem. Custom
fragment stems outside the standard prefixes may hold valid `[[rows]]` of any
allowed `kind`. Subdirectories and non-TOML files other than `README.md` are
rejected.

## 2. Top-Level Fragment Structure

Every `*.toml` fragment uses version `1` and must declare `schema_version = 1`
together with `rows` (`[[rows]]` or `rows = []`) and/or `internal_writes`
(`[[internal_writes]]` or `internal_writes = []`). Unknown top-level keys are
rejected loudly.

```toml
schema_version = 1

[[rows]]
kind = "control"
namelist = "controls"
mesa_name = "initial_mass"
mesa_source = "star/defaults/controls.defaults:36"
rust_target = "crates/spyres-star/src/controls/mod.rs::StarControls::initial_mass"
python_name = "controls.initial_mass"
status = "ported"
transform = "identity"
evidence = "case:star/1.3M_ms_high_Z"
issues = []
```

## 3. Allowed `kind` Values

Each `[[rows]]` entry must set `kind` to one of five canonical values:

- `control`: Namelist control parameter (`namelist` required).
- `column`: History or profile column identifier or directive.
- `hook`: Overridable user callback or `other_*` physics hook.
- `field`: Runtime state struct field.
- `routine`: Upstream Fortran procedure.

## 4. Allowed `status` Values and Per-Status Rules

Aligned with `docs/design/settings-contract.md`, `status` describes Rust engine
fidelity to MESA `26.4.1` for every row kind (controls, columns, hooks, fields,
and routines); Python exposure is tracked only by `python_name`, never by
`status`. Every `status` must be one of eight canonical values:

| Status | Meaning | `rust_target` | `transform` | `evidence` | `issues` |
|---|---|---|---|---|---|
| `ported` | Rust engine behavior matches upstream MESA `26.4.1` (for every row kind, even when Python bindings or trait signatures are not yet frozen, `#1833`; Python exposure is tracked only by `python_name`) | required | required | required | optional |
| `partial` | Implemented with missing upstream MESA runtime behavior, modes, subscripts, types, or wiring (never merely an unfrozen API; name the missing behavior in `notes`) | required | required | required | required (`>= 1`) |
| `inert_unless_enabled` | Implemented in SPYRES, inert unless a parent gate holds (`CFG-INERT-001/002`) | required | required | required | optional |
| `headless_plotting` | Interactive PGPLOT/GUI plotting item omitted in headless runs (`CFG-INERT-004`) | optional | optional | required | optional |
| `unused` | Declared upstream or in inventory without runtime effect (`CFG-INERT-004`) | optional | optional | required | optional |
| `unimplemented` | Not yet implemented in SPYRES (`CFG-INERT-004`) | optional | optional | optional | required (`>= 1`) |
| `deferred` | Intentionally deferred (`v0.3.0+` unpin or out-of-scope tracking) | optional | optional | optional | required (`>= 1`) |
| `not_applicable` | Upstream-only artifact outside SPYRES runtime scope | optional | optional | required | optional |

Whenever `rust_target` is non-empty (regardless of `status`), it must resolve to
an existing Rust file and symbol under `crates/*/src/`. Whenever `issues` is
non-empty, every element must match the tracker grammar.

## 5. Entry Fields and Uniqueness Keys

### `[[rows]]` Fields

- **Required on every row:** `kind`, `mesa_name`, `mesa_source`, `rust_target`,
  `python_name`, `status`, `transform`, `evidence`, `issues`.
- **Required for `kind = "control"` (forbidden non-empty otherwise):**
  `namelist` (lowercase Fortran namelist identifier matching
  `^[a-z_][a-z0-9_]*$`, without leading `&`).
- **Optional:** `fortran_type` (normalized Fortran declaration type for
  `kind = "control"` rows, forbidden non-empty otherwise, `#2024`: `<base>` or
  `<base>, dimension(<dims>)`, e.g. `real(dp)`, `real`, `integer`, `logical`,
  `character(len=strlen)`, or `real(dp), dimension(0:3,max_nl)`), `read_when`
  (predicate string used by `V2-M1` / `CFG-INERT-*`), `plot_support`
  (`"honoured"`, `"approximated"`, or `"ignored"`; required on
  `headless_plotting` controls in `pgstar`, `pgbinary`, and
  `astero_pgstar_controls`, forbidden otherwise, `#2102`), `plot_option`
  (the `spyres.plotting` reader option fed by the control; required when
  `plot_support` is `"honoured"` or `"approximated"`, empty otherwise,
  `#2102`), `notes` (free-text clarification).
- **Unknown fields:** Rejected loudly (strict allowlist).

**Identity keys:**
- For `kind = "control"`: `(kind, namelist.lower(), mesa_name.lower())`.
- For `column`, `hook`, `field`, `routine`: `(kind, mesa_name.lower())`.

Duplicate identity keys within a fragment or across fragments fail validation.

### `[[internal_writes]]` Fields (`V2-S4` Compatibility)

Reserved for `#1814` runtime internal-write cataloguing (`CFG-RTW-003`):

- **Required:** `site_id`, `namelist`, `mesa_name`, `mesa_source`,
  `rust_target`, `status`, `trigger`, `evidence`, `issues`.
- **Optional:** `notes`.
- **Identity key:** `site_id.lower()` (unique across all fragments).

### `python_name` and `evidence` Semantics (`#1817`)

- **`python_name`:** for a control, its `spyres-config/1` path (for example `controls.mesh_delta_coeff`); for a field, its name in the read-only `get()` accessor (`#1832`); for a hook, its method name in the public Python extras API (`#2003`). Leave empty (`""`) for columns, routines, and rows that are not implemented (`headless_plotting`, `unused`, `unimplemented`, `deferred`, `not_applicable`), including `headless_plotting` controls mapped onto the Python plotter (which record their plotter option in `plot_option` instead, `#2102`). A `control`, `field`, or `hook` row marked as implemented (`ported`, `partial`, or `inert_unless_enabled`) must declare its non-empty `python_name` (enforced as a `spyres map check` error when `V2-M7` `#2004` lands; for `hook` rows, enforcement begins once `#2003` merges and populates every implemented hook row's `python_name`).
- **`plot_support` and `plot_option` (`#2102`):** generated deterministically by `scripts/audit/generate_plotting_controls_map.py` from the AST of the Python plotter's namelist readers (`--check` fails on drift). `status` remains `"headless_plotting"` because these controls have no effect on evolution. `"honoured"` requires that the Python plotter applies the control with the same meaning and a plotting test exercises it; `"approximated"` covers controls read by the Python plotter with different semantics (explained in `notes`); `"ignored"` covers controls unread by the Python plotter (`issues = ["#804"]`, `evidence = test_headless_plotting_rows_accepted_with_no_runtime_effect`). Only `"honoured"` and `"approximated"` rows carry plotting `test:` tokens in `evidence`.
- **`evidence`:** whitespace-separated tokens where **every** token must fully match one of the four accepted forms (never a source path, free text, or trailing unrecognized token):
  - `case:<suite>/<case>` (or bare `<suite>/<case>`), checked against `benchmarks/history_harness/case_manifest.toml` (so unmanifested paths such as `star/private` are rejected; a missing manifest is an error).
  - `oracle:<id>`, a single oracle identifier without slashes or file extensions (for example `oracle:gyre_lapack_nan_oracle`; `oracle:module_hex/eos` and `oracle:foo.hex` are rejected).
  - `test:<rust_module_path>` (for example `test:spyres-kap::kap_golden::test_kap_co_enhanced_matches_fortran_golden_test_2`) or a pytest node id under `tests/` (`test:tests/.../test_foo.py::test_bar` or `tests/.../test_foo.py::test_bar[param]`; bare test file paths without `::node` and `..`/`.` segments are rejected).

Rejected source-path, free-text, and path-like forms include `crates/`, `src/`, `benchmarks/`, `docs/`, `notes/`, `scripts/`, `./`, `../`, `/`, `~/`, `://`, `#L<n>`, backslashes, `.hex` or other source/config file extensions, prefixed paths (`x:crates/...`), `oracle:a/b`, free text, and unmanifested `a/b` paths.

`spyres map check` rejects any non-empty `evidence` value that contains a disallowed source-path, free-text, or unrecognized token as an error (zero transitional allowlisted source-path warnings). It also validates that every `test:` token resolves to a real test in the repository: Python `test:tests/...py::...` node ids via AST (stripping `[...]` parametrize suffixes) and Rust `test:<crate>::<path>::<fn>` ids against `crates/<crate>/` `src/` (including `#[path = "..."]` module mounts) and `tests/` sources (normalizing `_` to `-` in `<crate>`). For `#2058`, a routine row is evidenced only by a test that executes the routine's normal path and checks its result, either by calling `rust_target` directly or through a call chain named in a one-line `# call chain: <test> -> <caller> -> <rust_target>` comment on the row; a test of only an error path, or a test that merely runs nearby code, does not count. An `internal_write` row is evidenced only when the written control named in `mesa_name` itself is checked, either (a) by a test assertion on that control's value during or after the routine (for example a temporary sentinel or the restored value afterwards) or (b) by campaign `run_record.json` internal-write evidence (`CFG-RTW-003`) naming that `site_id`, cited by run and case (via `case:<suite>/<case>` and a one-line `# run_record: campaign <run_id> <case> CFG-RTW-003 <site_id>` comment). Rows whose status requires evidence but currently have no mechanically derivable `case:`, `oracle:`, or `test:` identifier carry `evidence = ""` and cite `#2058` in `issues`. The committed ratchet file (`benchmarks/migration_map_unevidenced_ratchet.toml`) enforces exact downward-only ceilings keyed by `"<kind>:<status>"` (`720` total at `#2004` closeout): `actual > ceiling`, `actual < ceiling`, an undeclared bucket with `actual > 0`, empty `evidence` without `#2058`, or non-empty `evidence` that still cites `#2058` all fail validation. `benchmarks/migration_map_evidence_allowlist.toml` was retired in `#2004`.

### Non-Namelist Defaults Entries (`#2249`)

Sixteen entries present in MESA `26.4.1` `.defaults` files (`7` in
`&controls`, `9` in `&kap`) are absent from the corresponding Fortran
`namelist` statements (`star/private/ctrls_io.f90:35-551` and
`kap/private/kap_ctrls_io.f90:92-130`), so MESA rejects any inlist that
assigns them. These rows remain in the migration map (to preserve the
bijective `.defaults` inventory) with `issues = ["#2249"]`:

| Namelist | Key | Status | `mesa_source` | Namelist span | Declaration / copy / read `file:line` |
|---|---|---|---|---|---|
| `controls` | `burn_h_mix_region_logT` | `partial` | `star/defaults/controls.defaults:2842` | `star/private/ctrls_io.f90:35-551` | copy `star/private/ctrls_io.f90:1101,2822`; read `star/private/mix_info.f90:731,909` |
| `controls` | `burn_he_mix_region_logT` | `partial` | `star/defaults/controls.defaults:2841` | `star/private/ctrls_io.f90:35-551` | copy `star/private/ctrls_io.f90:1100,2821`; read `star/private/mix_info.f90:725,904` |
| `controls` | `burn_z_mix_region_logT` | `partial` | `star/defaults/controls.defaults:2840` | `star/private/ctrls_io.f90:35-551` | copy `star/private/ctrls_io.f90:1099,2820`; read `star/private/mix_info.f90:719,899` |
| `controls` | `report_max_infall_inside_fe_core` | `partial` | `star/defaults/controls.defaults:1794` | `star/private/ctrls_io.f90:35-551` | copy `star/private/ctrls_io.f90:1910,3621`; read `star/private/report.f90:410` |
| `controls` | `steps_before_start_stress_test` | `unused` | `star/defaults/controls.defaults:11716` | `star/private/ctrls_io.f90:35-551` | copy `star/private/ctrls_io.f90:2483,4199`; unread (`CONTROLS_UNREAD`) |
| `controls` | `stress_test_relax` | `unused` | `star/defaults/controls.defaults:11717` | `star/private/ctrls_io.f90:35-551` | copy `star/private/ctrls_io.f90:2484,4200`; unread (`CONTROLS_UNREAD`) |
| `controls` | `surface_accel_div_grav_limit` | `unused` | `star/defaults/controls.defaults:1086` | `star/private/ctrls_io.f90:35-551` | copy `star/private/ctrls_io.f90:2482,4192`; unread (`CONTROLS_UNREAD`) |
| `kap` | `dbg` | `not_applicable` | `kap/defaults/kap.defaults:512` | `kap/private/kap_ctrls_io.f90:92-130` | decl `kap/private/kap_ctrls_io.f90:77` |
| `kap` | `logT_lo` | `not_applicable` | `kap/defaults/kap.defaults:513` | `kap/private/kap_ctrls_io.f90:92-130` | decl `kap/private/kap_ctrls_io.f90:78` |
| `kap` | `logT_hi` | `not_applicable` | `kap/defaults/kap.defaults:514` | `kap/private/kap_ctrls_io.f90:92-130` | decl `kap/private/kap_ctrls_io.f90:78` |
| `kap` | `logRho_lo` | `not_applicable` | `kap/defaults/kap.defaults:515` | `kap/private/kap_ctrls_io.f90:92-130` | decl `kap/private/kap_ctrls_io.f90:79` |
| `kap` | `logRho_hi` | `not_applicable` | `kap/defaults/kap.defaults:516` | `kap/private/kap_ctrls_io.f90:92-130` | decl `kap/private/kap_ctrls_io.f90:79` |
| `kap` | `X_lo` | `not_applicable` | `kap/defaults/kap.defaults:517` | `kap/private/kap_ctrls_io.f90:92-130` | decl `kap/private/kap_ctrls_io.f90:80` |
| `kap` | `X_hi` | `not_applicable` | `kap/defaults/kap.defaults:518` | `kap/private/kap_ctrls_io.f90:92-130` | decl `kap/private/kap_ctrls_io.f90:80` |
| `kap` | `Z_lo` | `not_applicable` | `kap/defaults/kap.defaults:519` | `kap/private/kap_ctrls_io.f90:92-130` | decl `kap/private/kap_ctrls_io.f90:81` |
| `kap` | `Z_hi` | `not_applicable` | `kap/defaults/kap.defaults:520` | `kap/private/kap_ctrls_io.f90:92-130` | decl `kap/private/kap_ctrls_io.f90:81` |

Note that `&star_job`, `&eos`, binary, and astero namelists have not yet been
audited for non-member defaults entries. Runtime converter/parser rejection and
`regenerate --check` namelist validation are tracked under `#2249`.

## 6. Citation and Issue Grammars

- **`mesa_source`:** Normalized relative POSIX path with a MESA package prefix
  and 1-based line or inclusive line range:
  `<mesa_subdir>/...:<line>` or `<mesa_subdir>/...:<line_start>-<line_end>`
  (where `1 <= line_start <= line_end`; cannot begin with `crates/` or `src/`).
- **`rust_target`:** Empty string `""` (when optional for the status), or
  `crates/<crate>/src/<rel>.rs` with optional `:<line[-end]>` and/or
  `::<Symbol>[::<Member>...][+<Symbol>...]` (each symbol segment must match
  `[A-Za-z_][A-Za-z0-9_]*` and exist in the comment/string-stripped Rust file).
- **`issues`:** List of GitHub issue tags matching `#NNN` or `owner/repo#NNN`
  with positive integer `NNN` and no duplicates within a row.

## 7. Validation Command

Run the fail-closed validator across all fragments and wired routine-table rows:

```bash
spyres map check
spyres map check --map-dir benchmarks/migration_map --repo-root . --json
spyres map check --github-snapshot benchmarks/dashboard/github_snapshot.json
spyres map check --no-routines
spyres map check --warning-counts
```

`--warning-counts` prints the exact per-bucket (`"<kind>:<status>"`) counts of
unevidenced rows (`evidence = ""` citing `#2058`) that
`benchmarks/migration_map_unevidenced_ratchet.toml` holds at exact,
downward-only ceilings (see Section 5 above). Both increases (`actual >
ceiling`) and unratcheted decreases (`actual < ceiling`), as well as any
undeclared bucket with `actual > 0`, fail `spyres map check`. Lower a bucket's
ceiling in the same pull request that adds evidence for those rows.

Exit status is `0` when all fragments pass and `1` (with diagnostics on
`stderr`) on any schema, duplicate, grammar, or target resolution failure.

## 8. Regeneration Command (`V2-M7a`, `#2004`)

Regenerate repo-derived columns (`rust_target` symbol locations) across all 13
fragments without external MESA sources, or pass `--mesa-dir` to also
check/refresh `mesa_source` lines, check row sets for `columns.toml` and
`fields*.toml` against upstream MESA `26.4.1` headers/lists, and run
`scripts/audit/extract_internal_writes.py` against `internal_writes.toml`:

```bash
spyres map regenerate --check
spyres map regenerate
spyres map regenerate --mesa-dir /path/to/mesa-26.04.1 --check
```

Every column across all 13 fragments is classified below as either generated
(checked and/or refreshed by `spyres map regenerate`) or hand-edited (preserved
byte-for-byte across regeneration):

| Column | Fragments | Classification | Derivation / Preservation Rule |
|---|---|---|---|
| `kind` | `rows` (12 fragments) | Generated (row identity) | Fixed by fragment stem (`control`, `column`, `field`, `hook`, `routine`) |
| `namelist` | `controls*.toml`, `internal_writes.toml` | Generated (row identity) | Namelist block parsed from MESA `.defaults` / `ctrls_io` / `extract_internal_writes.py` |
| `mesa_name` | All 13 fragments | Generated (row identity) | MESA identifier from `.defaults`, `*_columns.list`, `star_data*.inc`/`binary_data*.inc`, hook specs, `routine_table`, or `extract_internal_writes.py` |
| `mesa_source` | All 13 fragments | Generated (`--mesa-dir`) | Checked against `lines[line_start-1:line_end]` for the row identifier; uniquely shifted lines are relocated on write (with `star_history_def.f90` / `star_profile_def.f90` fallback for unlisted star columns and bundle-omitted fallbacks) |
| `fortran_type` | `controls*.toml` | Generated (`--mesa-dir`) | Derived strictly from MESA `26.4.1` declaring `.inc` / `*_def.f90` / `*_ctrls_io.f90` files (never inferred from `.defaults` literals); normalized as `<base>` or `<base>, dimension(<dims>)` (`#2024`) |
| `rust_target` | All 13 fragments | Generated (repo-derived) | Checked for file, line bounds, owning symbol existence, and row-identity alignment (`identity`/`rename:`/`indexed_array:`/`prefix_to_enum:` leaf, hook transform symbol, or column handler); uniquely moved files are relocated on write |
| `python_name` | `rows` (12 fragments) | Generated (`control`, `field`); `hooks.toml` pending `#2003` | Implemented controls use canonical lowercase `<namelist>.<mesa_name>`; readable XT4 fields use bare field names from `STAR_FIELD_CATALOG` / `BINARY_FIELD_CATALOG`; non-implemented rows are `""`; `hooks.toml` stays preserved pending `#2003` |
| `status` | All 13 fragments | Hand-edited | Preserved verbatim across regeneration |
| `transform` | `rows` (12 fragments) | Hand-edited | Preserved verbatim across regeneration (also guides `rust_target` identity validation) |
| `evidence` | All 13 fragments | Generated (mechanical; unevidenced tracked under `#2058`) | Non-runtime statuses cite `test_migration_map_nonruntime.py`; `unimplemented`/`deferred` clear non-conforming prose; `columns.toml` uses `all_columns_oracle` and 106-case column lists; `controls*.toml` uses K2 converted configs then receiver-scoped gcov census (`s%`, `s% job%`, `b%`, `b% job%`, module scope); `fields*.toml`, `hooks.toml`, `internal_writes.toml`, and `routine_table` use gcov census (cap 3 cases) and passing `oracle_claims`. Evidence-requiring rows with zero derivable tokens carry `evidence = ""` and cite `#2058` in `issues`, bounded by `benchmarks/migration_map_unevidenced_ratchet.toml` |
| `issues` | All 13 fragments | Hand-edited | Preserved verbatim across regeneration |
| `read_when` | `controls*.toml` | Hand-edited | Preserved verbatim across regeneration |
| `notes` | All 13 fragments | Hand-edited | Preserved verbatim across regeneration |
| `site_id` | `internal_writes.toml` | Generated (row identity) | Derived by `scripts/audit/extract_internal_writes.py` (`<file>:<control>:l<line>`) |
| `trigger` | `internal_writes.toml` | Hand-edited | Preserved verbatim across regeneration |

Comments, key order, and blank lines are preserved byte-for-byte. `--check`
exits `1` when regenerating would modify any fragment or hits a missing,
mismatched, or ambiguous relocation, row-set discrepancy, or missing
`--mesa-dir` prerequisite (fail closed). CI runs `spyres map check
--warning-counts` and `spyres map regenerate --check --mesa-dir "$MESA_DIR"` in
the `docs` job.
