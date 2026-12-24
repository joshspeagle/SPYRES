# Config Schema v1 (`spyres-config/1`, `v0.2.0`, `#1824`)

- **Status:** Approved design specification for `v0.2.0` (`#1824`, tracker `#1809`)
- **Companion:** [Settings & Conflict Contract](settings-contract.md) (`#1810`)
- **Upstream Baseline:** MESA `26.4.1` (`star/defaults/star_job.defaults`, `star/defaults/controls.defaults`, `eos/defaults/eos.defaults`, `kap/defaults/kap.defaults`, `colors/defaults/colors.defaults`, `binary/defaults/binary_job.defaults`, `binary/defaults/binary_controls.defaults`, `astero/defaults/astero_search.defaults`, `astero/public/astero_def.f90`)

---

## 1. Purpose, Scope, and Design Principles

`spyres-config/1` is SPYRES's versioned TOML configuration schema for `v0.2.0`. It replaces multi-file Fortran `&namelist` chains, shell `rn` driver scripts, and implicit source hooks with a single validated, machine-checkable specification consumed both by the `V2-K1` MESA-to-TOML converter (`spyres convert`) and by direct Rust/Python execution.

Four structural rules govern `v0.2.0`:

1. **Preserve MESA `26.4.1` Control Names:** All namelist keys remain MESA `26.4.1`'s own identifiers (canonicalized to lowercase per `crates/spyres-schema/data/mesa_26_4_1_namelist_keys.txt`). Key renaming and higher-level physical grouping (`#1846`) remain deferred to `v0.3.0`.
2. **Fail Closed on Unknown Fields and Unported Hooks:** Top-level tables, `[run]`, `[inputs]`, `[[stages]]`, `[extras]`, `[policy]`, and namelist sections reject unknown keys, invalid subscripts, missing inputs, and unported custom Fortran `extras` before step 1.
3. **Zero Silent State Transitions:** Multi-stage `rn` workflows, loaded `.mod`/`.photo` files, abundance tables, and stage-to-stage model handoffs are explicit schema fields checked against `CFG-STAGE-*`, `CFG-INERT-*`, and `CFG-INCON-*` in [Settings & Conflict Contract](settings-contract.md).
4. **Single Source of Truth for Validation and Tooling:** Both runtime parsing and the generated JSON Schema (`spyres-config-v1.schema.json`) derive from the same `mesa_26_4_1_namelist_keys.txt` and `#1818` `controls.toml` metadata registry.

---

## 2. Core Schema Header & `[run]` Pinned Reproducibility Block

Every configuration file opens with explicit schema and upstream baseline tags followed by a `[run]` table pinning execution semantics:

```toml
schema = "spyres-config/1"
mesa_release = "26.4.1"

[run]
suite = "star"            # "star" | "binary" | "astero" | "rsp"
physics = "mesa-26.4.1"   # frozen upstream 26.4.1 physics in v0.2.0
arithmetic = "strict"     # "strict" (default) | "fast"
backend = "rust"          # "rust" in v0.2.0 ("jax" / "auto" reserved for v0.5.0)
threads = 4               # optional positive integer
# seed = 42               # optional u64 RNG seed when stochastic search/sampling applies
```

| Field | Required | Allowed Values (`v0.2.0`) | Contract Semantics |
|---|---|---|---|
| `schema` | Yes | `"spyres-config/1"` | Exact format version tag; unknown versions fail closed before parsing sections. |
| `mesa_release` | Yes | `"26.4.1"` | Pins the `.defaults` baseline used to resolve omitted keys and bounds. |
| `run.suite` | Yes | `"star"`, `"binary"`, `"astero"`, `"rsp"` | Selects allowed control tables and runner driver (`"rsp"` is a SPYRES-only suite label with no separate MESA `&rsp` namelist; it configures the `star` engine with RSP envelope initialization, `star/defaults/star_job.defaults:506`, `star/defaults/star_job_dev.defaults:30`). |
| `run.physics` | Yes | `"mesa-26.4.1"` | Pins upstream `26.4.1` physics; `"spyres"` becomes selectable at the `v0.3.0` unpin (`#804`). |
| `run.arithmetic` | No (default `"strict"`) | `"strict"`, `"fast"` | `"strict"` selects `crlibm` (`CRMATH 1.2`) without FMA contraction and preserves IEEE-754 evaluation order; `"fast"` opts out explicitly and records `diagnostic (numerics_mode=fast)` in `run_record.json`. |
| `run.backend` | No (default `"rust"`) | `"rust"` | Selects Safe Rust execution (`"jax"` and `"auto"` reserved for `v0.5.0`). |
| `run.threads` | No | Integer `>= 1` | Caps worker thread pool (`rayon`); `arithmetic = "strict"` is required to be bit-identical (Level 1) across thread counts and supported architectures. |
| `run.seed` | No | Unsigned 64-bit integer | Explicit RNG seed (`SPEC 7` / explicit seed record); omitted for deterministic `star` and `binary` evolutions. |

**Strict unknown-field rejection:** Unknown keys at the document root or inside `[run]` emit a fatal pre-run `error` (never ignored).

---

## 3. Namelist Control Sections & Array Subscripts

### 3.1 Canonical Control Sections & Suite Matrix

TOML tables preserve MESA's namelist group names and apply strict suite scoping:

| TOML Table | Upstream Namelist | Allowed `run.suite` | Notes |
|---|---|---|---|
| `[star_job]`, `[controls]`, `[eos]`, `[kap]`, `[colors]` | `&star_job`, `&controls`, `&eos`, `&kap`, `&colors` | `"star"`, `"rsp"` (SPYRES-only label), `"astero"` | Shared star baseline across stages; forbidden at top level for `"binary"` unless scoped under `[binary.star1.*]` / `[binary.star2.*]`. |
| `[binary_job]`, `[binary_controls]` | `&binary_job`, `&binary_controls` | `"binary"` | Coupled orbit, mass-transfer, and binary termination settings (`binary/defaults/binary_job.defaults`, `binary/defaults/binary_controls.defaults`). |
| `[binary.star1.<sec>]`, `[binary.star2.<sec>]` | Per-star `inlist1` / `inlist2` (`star_job`, `controls`, `eos`, `kap`, `colors`, and `pgstar` when `--keep-pgstar` is passed) | `"binary"` | Replaces `binary_job.inlist_names(1..2)` file indirection (`binary/defaults/binary_job.defaults:55-56`) inside one `spyres.toml`; no companion `star1_config` / `star2_config` files (see §10, Q2). |
| `[multi_stars.multi_stars_job]`, `[multi_stars.star<k>.<sec>]` | `inlist_multi_stars_job` and per-star inlists (`star_job`, `controls`, `eos`, `kap`, `colors`, and `pgstar` when `--keep-pgstar` is passed) | `"star"` | Represents concurrent multi-star runs (for example, `star/test_suite/twin_studies`) in one `spyres.toml` without duplicating top-level `[star_job]`/`[controls]` tables; `multi_stars_job` values keep inline `# inlist_multi_stars_job:<line>` comments and companion sidecar provenance entries (see §10, Q5). |
| `[astero_search_controls]` | `&astero_search_controls` | `"astero"` | Optimization, oscillation frequency targets, and chi-squared weights (`astero/defaults/astero_search.defaults`). |
| `[pgstar]`, `[pgbinary]`, `[astero_pgstar_controls]` | `&pgstar`, `&pgbinary`, `&astero_pgstar_controls` | Suite-matching (if enabled) | Headless plotting keys (`CFG-INERT-004`); `spyres convert` omits them by default with a `headless_plotting` entry in the conversion report unless `--keep-pgstar` is passed (see §10, Q4). When `--keep-pgstar` is passed for `"binary"`, system plots go in `[pgbinary]` and per-star `&pgstar` tables go in `[binary.star1.pgstar]` / `[binary.star2.pgstar]`. |

**Case normalization & include keys:**
- Fortran namelists are case-insensitive, whereas TOML keys and JSON Schema properties are case-sensitive. `spyres-config/1` requires canonical lowercase key names matching `crates/spyres-schema/data/mesa_26_4_1_namelist_keys.txt` (for example, `zbase`, `create_rsp_model`, `overshoot_f`), and `spyres convert` folds case variants (`Zbase`, `create_RSP_model`) to lowercase while recording the original spelling in provenance.
- Legacy include directives (`read_extra_*_inlist`, `extra_*_inlist_name`) use module-level shared slots in MESA (`star/private/ctrls_io.f90:30-31, 696-709`): `read_controls_file` copies and resets slot `i` only inside the `do i=1, max_extra_inlists` loop right before descending into the child (`level < 10`, line 665), so a child inlist overrides any unconsumed parent slot `j > i` (and leaves untouched parent slots active during the child's loop before clearing them on return). `spyres convert` reproduces that exact MESA `26.4.1` DFS slot semantics (`star/private/ctrls_io.f90:30-31, 696-709`, `star/private/star_job_ctrls_io.f90:597-607`, `binary/private/binary_job_ctrls_io.f90:131-140`, `binary/private/binary_ctrls_io.f90:319-328`, `astero/public/astero_def.f90:895-905`) and flattens resolved settings into target TOML tables with `CFG-OVR-002` provenance recorded. Native `spyres-config/1` rejects unexpanded `read_extra_*` keys so configuration files remain self-contained and acyclic.

### 3.2 Fortran Array Elements & Slices (`WriteEvent::subscript`, `CFG-OVR-003`)

MESA uses sparse 1-based arrays (`overshoot_f(1)`, `xa_central_lower_limit(1)`, `x_ctrl(1)`), full-array broadcasts (`overshoot_f(:) = 0d0`, `star/defaults/controls.defaults:2713-2714`), and four 0-based `astero_search_controls` arrays (`nl(0:3)`, `iscan_factor(0:3)`, `freq_target(0:3,:)`, `freq_sigma(0:3,:)` in `astero/defaults/astero_search.defaults:276-278,1372-1375`).

To preserve exact `WriteEvent::subscript` strings (`#1810`), sparse indexing without dummy padding, and per-slot `CFG-OVR-003` overwrite diagnostics, `spyres-config/1` uses **canonical quoted subscript keys** inside the owning section table (no nested slot objects; see §10, Q3):

```toml
[controls]
initial_mass = 1.5
initial_z = 0.014
"overshoot_f(:)" = 0.0
"overshoot_f(1)" = 0.016
"overshoot_f0(1)" = 0.004
"xa_central_lower_limit_species(1)" = "h1"
"xa_central_lower_limit(1)" = 1.0e-4

[kap]
zbase = 0.014
use_zbase_for_type1 = true

[astero_search_controls]
"nl(0)" = 4
"freq_target(0,1)" = 2110.5
"freq_sigma(0,1)" = 0.35
```

Canonical subscript rules:
1. **Normalized subscript string & value lists:** Remove inner whitespace (`"(0, 1)"` canonicalizes to `"(0,1)"`). Unsubscripted assignments to array controls follow Fortran leading-element semantics (`#562`) and normalize during `spyres convert` to the control's Fortran lower bound (`"(1)"`, or `"(0)"` / `"(0,1)"` for the 0-based astero arrays). A Fortran value list fills consecutive elements starting at the target index or lower bound (for example, `user_kap_Xs = 0.0d0, 0.1d0, 0.2d0, 0.35d0, 0.5d0, 0.7d0, 0.8d0, 0.9d0` in `star/test_suite/low_z/inlist_low_Z:32` fills slots `1` through `8`); `spyres convert` writes one quoted key per element (`"user_kap_xs(1)" = 0.0`, ..., `"user_kap_xs(8)" = 0.9`).
2. **Deterministic broadcast vs. element/slice precedence:** Within a single TOML table (where keys are unordered in memory), any broadcast key `"<name>(:)"` applies before explicit index or slice keys (`"<name>(i)"`, `"<name>(lo:hi)"`, `"<name>(i,j)"`, `"<name>(0:3,:)"`, matching `astero/defaults/astero_search.defaults:276-278`). If an explicit slice `"<name>(1:3)"` overlaps `"<name>(1)"` in the same table, the resolver rejects ambiguous overlapping slices as a schema `error` (whereas `spyres convert` resolves Fortran line order, keeps the winning slot values, and records `CFG-OVR-003` in provenance).
3. **Bounds validation:** Every subscript is validated against the control's declared rank, `lo <= hi` ordering on ranges, and MESA index bounds (`1..=N`, or `0..=3` on dimension 0 for the four astero controls) before step 1.

### 3.3 Fortran Literal Conversion to TOML

`spyres convert` converts Fortran namelist scalar literals into typed TOML values while preserving exact IEEE-754 `f64` bit patterns:

| Fortran Namelist Literal | Example | TOML Value | Rule & Bit-Preservation Rationale |
|---|---|---|---|
| `d` / `D` exponent float | `0.0d0`, `1.5d-4`, `1D+3` | `0.0`, `1.5e-4`, `1.0e3` | Replace `d`/`D` with `e` (TOML only allows `e`/`E` exponents). |
| Leading or trailing dot float | `1.`, `.5`, `-.5` | `1.0`, `0.5`, `-0.5` | Supply the missing `0` digit on either side of the decimal point (TOML requires digits on both sides). |
| Boolean literal | `T`, `F`, `.t.`, `.f.`, `.true.`, `.false.` (case-insensitive) | `true`, `false` | Normalize to TOML lowercase booleans. |
| Integer for real-typed control | `0` for `freq_target(0:3,:)` (`astero/defaults/astero_search.defaults:277`) | `0.0` | Emit a TOML float matching the declared `f64` control type so JSON Schema `type: "number"` checks stay strict. |
| Doubled single quotes in strings | `'it''s'` | `"it's"` | Decode Fortran string escaping into a valid TOML string literal. |
| Shortest round-trip float formatting | Parsed `f64` value | Shortest decimal re-parsing to same `f64` | Format each binary64 value using shortest round-trip decimal output (preserving `-0.0` vs `0.0`). Re-parsing that TOML literal yields the identical IEEE-754 `f64` bit pattern (`to_bits()`), so the effective-value digest in §8 matches byte-for-byte. |

---

## 4. `[inputs]` Block & Model, Photo, and Abundance Files

Upstream MESA determines the starting state through interacting flags (`load_saved_model`, `load_saved_photo`, `create_pre_main_sequence_model`, `create_initial_model`, `create_rsp_model`, `create_rsp2_model`, and ambient `restart_photo` files; `star/job/run_star_support.f90:1620-1635`, `star/defaults/star_job.defaults:358`, `star/defaults/star_job_dev.defaults:105-106`). `spyres-config/1` isolates initial state selection and external data files inside `[inputs]`:

```toml
[inputs]
initial_state = "model_file"           # "zams" | "pre_ms" | "initial_model" | "model_file" | "photo_file" | "rsp_model" | "rsp2_model" | "merger_model"
load_model = "models/tams.mod"         # required when initial_state = "model_file"
# load_photo = "photos/x120"           # required when initial_state = "photo_file"
# restart_photo = "photos/x250"        # explicit process restart checkpoint (replaces implicit restart_photo)
uniform_xa_file = "inputs/comp_co.dat" # maps star_job.file_for_uniform_xa
zams_file = "inputs/zams_custom.data"  # maps controls.zams_filename
net_file = "nets/custom_cno.net"       # custom network file (or use nets_dir)
history_columns_file = "history_columns.list"
profile_columns_file = "profile_columns.list"

[inputs.sha256]
load_model = "4f8d2c1b0e7a9a3c..."
uniform_xa_file = "91e0a31f5b7c8d20..."
```

For `run.suite = "binary"`, system-wide restart photos live in `[inputs]` (`binary_photo`), while component models and abundances live in `[binary.star1.inputs]` and `[binary.star2.inputs]` alongside an optional `[inputs.sha256]` map.

**Invariants:**
- **Mutually exclusive `initial_state`:** Using one enum replaces competing booleans in `[star_job]`. If legacy flags such as `star_job.load_saved_model = true` or `star_job.load_model_filename` appear alongside `[inputs]`, conflicting values trigger `CFG-INCON-*` / pre-run `error` (and `spyres convert` translates them cleanly into `[inputs]`).
- **Config-anchored relative paths:** All relative paths in `[inputs]` resolve relative to the directory containing the `spyres-config/1` file, never the shell's working directory.
- **Optional SHA-256 verification:** Any entry in `[inputs.sha256]` is checked before step 1 and aborts on mismatch. Regardless of whether `[inputs.sha256]` is supplied, runtime computes SHA-256 digests for all consumed input files and records them in `run_record.json` (`inputs[]`, matching [Settings & Conflict Contract](settings-contract.md) §6).

---

## 5. Multi-Stage Sequencing (`[[stages]]`)

Upstream multi-stage `rn` scripts chain `do_one <inlist> [output_mod] [logs_dir]`, `cp` checkpoint commands, and `MESA_SKIP_OPTIONAL` conditionals (`crates/spyres-star/src/init/rn_parser.rs`). `spyres-config/1` replaces shell control flow with an ordered `[[stages]]` array:

```toml
[[stages]]
name = "start_to_tams"
handoff = "fresh"                      # first stage initializes from [inputs]
output_model = "end_core_h_burn.mod"
logs_dir = "LOGS_to_end_core_h_burn"
required_termination_code = "xa_central_lower_limit"

[stages.controls]
max_model_number = 500
"xa_central_lower_limit(1)" = 1.0e-4

[[stages]]
name = "climb_rgb"
optional = true                        # mirrors MESA_SKIP_OPTIONAL=t
fallback_model = "standard_start_he_core_flash.mod"
handoff = "saved_model"                # "saved_model" | "saved_photo" | "fresh" ("in_memory" reserved for v0.3.0)
input_model = "end_core_h_burn.mod"
output_model = "start_he_core_flash.mod"
logs_dir = "LOGS_to_start_he_core_flash"

[stages.controls]
he_core_mass_limit = 0.45

[[stages]]
name = "to_wd"
handoff = "saved_model"                # matches separate do_one process boundary; "in_memory" reserved for v0.3.0
input_model = "start_he_core_flash.mod"
output_model = "final.mod"
logs_dir = "LOGS_to_wd"

[stages.controls]
mesh_delta_coeff = 0.8
```

**Stage resolution, inheritance, and safety rules:**
1. **Baseline inheritance without bleed-through:** Top-level control tables (`[star_job]`, `[controls]`, `[eos]`, `[kap]`, `[colors]`, `[binary_job]`, `[binary_controls]`, `[astero_search_controls]`) establish the run baseline (`WriteKind::StageDefault`). Each stage `k` inherits that baseline plus its own `[stages.<section>]` overrides; overrides from stage `k` never persist silently into stage `k+1`.
2. **Stage diff diagnostics (`CFG-STAGE-001`):** For every consecutive pair `(k, k+1)`, the resolver diffs effective control values and logs `CFG-STAGE-001` records listing `(stage_from, stage_to, key, old_val, new_val, old_source, new_source)`.
3. **Explicit handoff (`CFG-STAGE-002`):**
   - `handoff = "saved_model"` or `"saved_photo"` serializes and reloads through `output_model` / `output_photo` -> `input_model` / `input_photo`, matching separate `do_one` MESA process boundaries.
   - `handoff = "fresh"` starts from stage-local `[stages.inputs]`; if stage `k` produced an `output_model` or `output_photo` and stage `k+1` resets to `handoff = "fresh"` (or omits `input_model` when `saved_model` is expected), `CFG-STAGE-002` warns loudly (or aborts under `policy.mode = "strict"`).
   - `handoff = "in_memory"` has no MESA equivalent and is **reserved for `v0.3.0`**; `spyres convert` never emits it. (In `v0.3.0`, it may pass the evolved state struct directly without a `.mod`/`.photo` round-trip.)
4. **Optional stages (`optional = true`):** Replaces `MESA_SKIP_OPTIONAL` shell conditionals. When skipped via `--skip-optional`, `fallback_model` (or `fallback_checkpoint`) supplies the checkpoint expected by stage `k+1`.
5. **Pre-stage copies (`pre_copy = [{ src = "...", dst = "..." }]`):** Represents `cp <src> <dst>` commands executed before a stage in `rn` (including fallback copies emitted when `MESA_SKIP_OPTIONAL=t` skips an optional stage, and unconditional copies such as `cp standard_lgTmax_9.5.mod lgTmax_9.5.mod`). Both `src` and `dst` must be non-empty strings. Post-stage optional writebacks (`cp <output_model> <fallback_model>` right after an optional stage) are not emitted as `pre_copy` on the following stage. A single-stage `rn` script that carries `logs_dir`, `optional`, or `pre_copy` is still emitted as a one-element `[[stages]]` array so those fields are preserved.

---

## 6. Extras Binding (`[extras]`) & Fail-Closed Fortran Gate

Custom physics and stopping callbacks (`run_star_extras.f90`, `run_binary_extras.f90`, `astero` parameter/constraint hooks) bind explicitly through `[extras]` (or per-stage `[stages.extras]`):

```toml
[extras]
language = "rust"                      # "rust" (recommended) | "python" | "none"
handler = "my_project::CoreDragExtras" # Rust trait impl or Python "pkg.mod:factory"
hooks = [
  "extras_controls",
  "extras_finish_step",
  "other_wind",
]
```

**Binding & fail-closed rules (`#1826`, `#1829`):**
1. **`language = "none"`:** Valid only when no custom hooks run and all `use_other_*` flags are `false`. `spyres convert` selects `"none"` automatically when normalized `src/run_star_extras.f90` / `src/run_binary_extras.f90` matches a known stock no-op template digest (`STOCK_EXTRAS_DIGESTS`).
2. **Hook cross-validation against `hooks.toml`:** Every name in `extras.hooks` must match a canonical hook identifier in the `hooks.toml` registry (`StarExtras`, `BinaryExtras`, or `AsteroCaseHooks` depending on `run.suite`). Enabling any `use_other_* = true` control without declaring the matching hook in `extras.hooks` (and providing it on `handler`) fails pre-run with an `error`.
3. **Loud fail-closed refusal for unported Fortran hooks:** When `spyres convert` detects non-stock Fortran logic in `src/run_star_extras.f90` or `src/run_binary_extras.f90`, it generates a Rust or Python skeleton stub (`#1829`) and emits:

```toml
[extras]
language = "rust"
status = "unported_fortran_stub"
fortran_source = "src/run_star_extras.f90"
fortran_sha256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
detected_hooks = ["extras_check_model", "other_wind"]
stub_path = "extras/star_extras_stub.rs"
```

Attempting to convert a case with non-stock Fortran extras via `spyres convert` **fails closed by default (exit `1`)**, writes no config or sidecar files (unless `--emit-stubs <dir>` is passed, which still writes the Rust and Python skeleton stubs while exiting `1`), and prints the refusal message on `stderr` naming `fortran_source`, `detected_hooks`, and the `spyres extras skeleton <work_dir> --lang rust` (recommended) and `spyres extras skeleton <work_dir> --lang python` commands. Passing `--allow-unported-extras` opts in to exiting `0` and writing `spyres.toml` marked `extras.status = "unported_fortran_stub"` while still printing the same guidance on `stderr` as a warning (`--strict-extras` is retained as a documented no-op alias of the default refusal and overrides `--allow-unported-extras`). Attempting to execute a configuration while `extras.status = "unported_fortran_stub"` **fails immediately before step 1** with the same refusal details. Custom Fortran physics is never silently dropped. Once the user implements the stub and removes `status` (or sets `status = "active"`), normal execution proceeds.

---

## 7. Policy & Acknowledgement Block (`[policy]`)

`[policy]` configures conflict reporting and enforcement 1-to-1 with [Settings & Conflict Contract](settings-contract.md) §5:

```toml
[policy]
mode = "warn"                       # "warn" | "strict" (CLI: --strict-config)
quiet_warnings = false              # CLI: --quiet-warnings; suppress stderr banner only; run_record.json still records 100%
verbose_notes = false               # CLI: --verbose-notes; print CFG-RTW-003 internal writes to terminal
strict_notes = false                # CLI: --strict-notes; CI audit opt-in: fail strict mode on CFG-RTW-003 notes
provenance_include_defaults = false # omit unchanged .defaults keys from run_record.json by default
acknowledge = [
  "CFG-OVR-002:controls.mesh_delta_coeff",
  "CFG-INCON-001:controls.initial_z+kap.Zbase",
]
```

- **No blanket wildcards:** Entries in `acknowledge` must carry at least `<rule>` (`CFG-OVR-002`) and preferably `<rule>:<subject>` (`CFG-OVR-002:controls.mesh_delta_coeff`); bare class tokens (`"CFG-OVR"`, `"CFG-*"`, `"*"`) are rejected as schema errors.
- **Anti-staleness (`CFG-POLICY-001`):** Any entry in `acknowledge` matching zero warnings during the run emits `CFG-POLICY-001` (`warn` in default mode, fatal under `mode = "strict"`).

---

## 8. Provenance Representation & Converter Round-Trip (`V2-K1`)

When converting legacy MESA directories (`inlist*`, `rn`, `src/`), `spyres convert` must preserve every `SourceLocation`, `include_chain`, and superseded write (`CFG-OVR-001..003`) from [Settings & Conflict Contract](settings-contract.md) §3 without making the user-editable configuration unreadable.

### Trade-Off: Companion Sidecar vs. Inline `[provenance]`

| Criterion | Option A: `<config>.provenance.toml` Sidecar + Header Comments (Adopted) | Option B: Inline `[provenance]` Table in `<config>.toml` (Rejected) |
|---|---|---|
| Hand-editability & diffs | Primary `spyres.toml` stays compact; human edits produce clean diffs. | Multi-stage/override provenance bloats the main config file 2x-4x. |
| Machine-exact history | Sidecar stores full `SourceLocation`, `include_chain`, and shadowed `WriteEvent`s linked by `config_sha256`. | Self-contained in one file; zero sidecar drift risk. |
| Conflict & drift detection | If user edits `spyres.toml` manually, `config_sha256` detects sidecar staleness cleanly without breaking runtime. | Inline entries can still drift from edited controls unless re-validated or stripped on edit. |

Under the adopted Option A (`--emit-provenance` default during `spyres convert`; see §10, Q1), `spyres.toml` keeps concise inline origin comments (`# file:line`, e.g., `# inlist_project:42`) while `<config>.provenance.toml` (`schema = "spyres-provenance/1"`, linked by `config_sha256`) records machine-readable `WriteEvent` histories (no inline `[provenance]` table):

```toml
# spyres.provenance.toml (companion sidecar for spyres.toml)
schema = "spyres-provenance/1"
config_file = "spyres.toml"
config_sha256 = "9f86d081884c7d65..."

[[entries]]
stage = "start_to_tams"
namelist = "controls"
key = "mesh_delta_coeff"
effective_value = 0.5

  [[entries.history]]
  seq = 14
  kind = "InlistAssignment"
  value = 1.0
  file = "inlist_common"
  line = 88
  include_chain = []

  [[entries.history]]
  seq = 41
  kind = "InlistAssignment"
  value = 0.5
  file = "inlist_project"
  line = 31
  include_chain = ["inlist_project:12 -> read_extra_controls_inlist(1)"]
```

**Converter round-trip guarantees (`V2-K1`):**
1. **Effective-value digest equality:** Resolving the converted `spyres-config/1` TOML produces an effective control digest byte-identical to resolving the source MESA inlist tree through the provenance-aware namelist resolver (`#1811`), relying on the shortest round-trip IEEE-754 `f64` conversion rules in §3.3.
2. **Full item accounting:** `spyres convert` emits a structured conversion report classifying every input line/file (`converted`, `flattened_override`, `headless_plotting`, `unused`, `terminal_output`, `unimplemented`, `unported_extras_stub`).

---

## 9. JSON Schema Generation (`spyres-config-v1.schema.json`)

Editor tooling (VS Code Even Better TOML / Taplo, CI validation) uses a generated Draft `2020-12` JSON Schema (`spyres-config-v1.schema.json`), activated with a directive at the top of config files:

```toml
#:schema https://joshspeagle.github.io/SPYRES/schemas/spyres-config-v1.schema.json
```

(Or a local checkout/packaged schema path in offline editor settings.)

**Generation architecture:**
1. **Single metadata source:** A build/CI generator combines `crates/spyres-schema/data/mesa_26_4_1_namelist_keys.txt` (11 upstream sections) with the typed control catalog (`controls.toml` from `#1818`: `type`, `default`, `is_array`, `rank`, `lower_bounds`, `upper_bounds`, `status`, `units`, and `.defaults` docstrings).
2. **Exact structural constraints:**
   - Top-level and `[run]`, `[inputs]`, `[extras]`, `[policy]`, `[[stages]]` enforce `additionalProperties: false` and enum constraints (`suite`, `physics`, `arithmetic`, `backend`, `initial_state`, `handoff` with `"fresh"`, `"saved_model"`, `"saved_photo"` in `v0.2.0` and `"in_memory"` reserved for `v0.3.0`, `language`, `policy.mode`).
   - Namelist tables enforce strict property types for scalars and `patternProperties` matching valid subscript keys (`^<array_key>\((?::|\d+(?::\d+)?)(?:,(?::|\d+(?::\d+)?))*\)$`), allowing `:`, `i`, and `lo:hi` per dimension (matching `astero/defaults/astero_search.defaults:276-278` such as `nl(0:3)` and `freq_target(0:3,:)`), with rank, `lo <= hi`, and index bounds enforced by the validator.
   - Keys classified `headless_plotting` or `unused` emit `deprecated: true` and `x-spyres-status` metadata so editors flag inert knobs inline.
3. **CI drift gate:** A `--check` subcommand (matching `scripts/data/build_namelist_keys.py --check`) verifies in CI that `spyres-config-v1.schema.json` matches the live Rust control structs and `controls.toml` metadata with zero drift.

---

## 10. Design Decisions (Project Lead Sign-Off)

The Project Lead approved Option A for each of Q1-Q4 on 2026-12-19 (`#1824`, PR `#1914`). `V2-K1` (`#1825`) and `V2-K2` (`#1826`) build on these four decisions:

1. **Q1 (Provenance persistence in `spyres convert`): Option A.** `spyres convert` writes a companion `<config>.provenance.toml` sidecar (`schema = "spyres-provenance/1"`, linked by `config_sha256`) and keeps concise `# file:line` origin comments in the main config. No inline `[provenance]` table.
2. **Q2 (Binary per-component configuration layout): Option A.** One `spyres.toml` per binary run, with per-star controls under `[binary.star1.<sec>]` and `[binary.star2.<sec>]`. No companion `star1_config` / `star2_config` files.
3. **Q3 (Fortran array subscript syntax in TOML): Option A.** Quoted canonical subscript keys, for example `"overshoot_f(1)" = 0.016`, `"overshoot_f(:)" = 0.0`, and `"freq_target(0,1)" = 2110.5`. No nested slot objects.
4. **Q4 (`&pgstar`, `&pgbinary`, and `&astero_pgstar_controls` handling in `spyres convert`): Option A.** Omitted from the generated TOML by default, with a `headless_plotting` entry in the conversion report; `--keep-pgstar` opts in to keeping them as tables.
5. **Q5 (Multi-star `inlist_multi_stars_job` layout, approved 2026-12-21, `#1825`).** Concurrent multi-star runs (such as `star/test_suite/twin_studies`) use `[multi_stars.multi_stars_job]` and one `[multi_stars.star<k>.<sec>]` block per star (`star_job`, `controls`, `eos`, `kap`, `colors`, and `pgstar` when `--keep-pgstar` is passed), with inline `# inlist_multi_stars_job:<line>` comments and sidecar provenance entries for `multi_stars_job` values and no duplicate top-level `[star_job]` or `[controls]` tables.
