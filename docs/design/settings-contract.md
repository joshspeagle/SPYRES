# Settings & Conflict Contract (`v0.2.0`, `#1810`)

- **Status:** Approved design specification for `v0.2.0` (`#1810`, tracker `#1809`)
- **Upstream Baseline:** MESA `26.4.1` (`star/private/ctrls_io.f90`, `star/private/init.f90`, `star/private/relax.f90`, `star/job/run_star_support.f90`, `kap/defaults/kap.defaults`, `kap/private/kap_eval.f90`)

---

## 1. Purpose, Core Guarantee, and Scope Boundaries

MESA's inlist stack, nested `read_extra_*_inlist` includes, multi-stage `rn` scripts, loaded `.mod` / `.photo` files, `extras` callbacks, and MESA-internal runtime assignments frequently overwrite or contradict user-specified settings without surfacing the conflict. In `v0.2.0`, SPYRES establishes a binding **settings and conflict contract**:

1. **Passive and Bit-Identical in Strict Mode:** Enabling full provenance resolution, conflict classification, runtime write recording, and `run_record` emission **never alters numerical outputs**. Strict-path `mesa-26.4.1` runs remain `0`-ULP bit-identical to uninterrupted MESA execution.
2. **Warn Without Blocking By Default:** Every detected overwrite, inert/ignored key, physical inconsistency, stage transition diff, and runtime control mutation emits a named, structured record citing both sides (`file:line`, stage, writer). Default execution warns loudly and proceeds unless `--strict-config` promotes unacknowledged warnings to fatal pre-run errors.
3. **Immutable Resolved Settings + Explicit Override Path:** Once resolved for a stage, control structs (`StarControls`, `StarJobControls`, `EosConfig`, `KapConfig`, `BinaryControls`, `BinaryJobControls`, `AsteroSearchControls`) become **read-only (`FrozenControls`)**. Any post-load change must traverse one explicit override API (`override_control`) that checks mutability policy and appends a provenance event (`who`, `what`, `why`, `model_number`) to the run record.
4. **Preserve MESA Keys in `v0.2.0`:** Key names remain MESA `26.4.1`'s own in `spyres-config/1`; key renaming and higher-level grouping are deferred until after the contract is proven in production.

---

## 2. Five Warning Classes & Stable Warning IDs

Every warning carries a stable machine-readable identifier of the form:

```text
<class-code>:<normalized-subject>
```

where `<class-code>` (`CFG-OVR-NNN`, `CFG-INERT-NNN`, `CFG-INCON-NNN`, `CFG-STAGE-NNN`, `CFG-RTW-NNN`) identifies the exact failure mode across releases, and `<normalized-subject>` scopes acknowledgements cleanly to a single key, key pair, or rule site (for example, `CFG-OVR-002:controls.mesh_delta_coeff` or `CFG-INCON-001:initial_z+zbase`).

Severity levels have three distinct tiers so user mistakes never drown in expected MESA internal bookkeeping:

- **`error`** (never silent; blocks execution even without `--strict-config`): parse/type errors, unknown keys under strict resolution, cyclic `read_extra_*_inlist` includes beyond depth limit, missing `override_control` reason, or direct unrecorded mutation in tests/harnesses.
- **`warn`** (printed and recorded; becomes fatal under `--strict-config` unless acknowledged by ID): Classes 1 to 4 and user/adapter Class 5 (`star_job` / `extras`) writes.
- **`note`** (printed and recorded separately from user warnings; does **not** trigger `--strict-config` by default unless `--strict-notes` is passed, or explicitly referenced by rule): MESA-internal `s% <ctrl> =` mutations (`CFG-RTW-003`).

### Class 1: Overwrite (`CFG-OVR-*`)

Reproduces MESA `26.4.1` gfortran namelist precedence (`-std=f2008` leading-element array section rules `#562` and recursive `read_extra_*_inlist` DFS order in `star/private/ctrls_io.f90:698-699`), while logging every superseded write:

| Warning ID | Sub-case | Primary & Overwriting Sources Recorded | Effective Winner Rule |
|---|---|---|---|
| `CFG-OVR-001` | Repeated scalar or same-element assignment in the same namelist block | `(file_a, line_1)` -> `(file_a, line_2)` | Last assignment in file order wins (exact gfortran behavior) |
| `CFG-OVR-002` | Nested `read_extra_*_inlist` include overrides parent or sibling file | `(parent_file, line_p)` <-> `(extra_file, line_e)` + full `include_chain` | Reproduces MESA's exact before/after include traversal (`read_extra_*` cleared after read) |
| `CFG-OVR-003` | Overlapping array slice or element override within user inputs (`a(:) = x` followed by `a(1) = y`) | Slice/element spans `(subscript_span_1)` vs `(subscript_span_2)` | Trailing assignment wins per index; reports only overridden indices |
| `CFG-OVR-004` | Multi-source config or CLI/Python kwargs overriding converted base TOML | Base config item `(file, line)` -> programmatic/CLI override `(caller_site, arg)` | Programmatic override wins; distinguishes explicit API override vs silent file clash |

*(Note: Replacing a value that came only from a MESA `.defaults` file never emits `CFG-OVR-003`, whatever the default value; `#1816`.)*

### Class 2: Inert or Ignored (`CFG-INERT-*`)

Detects keys written by a user whose value has zero effect on execution (`V2-M1` supplies the machine-checked `"read when"` predicate table for every namelist key):

| Warning ID | Sub-case | Detection Basis | Actionable Diagnostic Field |
|---|---|---|---|
| `CFG-INERT-001` | Gated off by parent boolean/mode control (e.g., Type-2 opacity knobs when `use_Type2_opacities = .false.`, `kap/defaults/kap.defaults:101,173`; `Zbase` ignored unless `kap_eval.f90:631` condition holds) | Evaluated boolean AST over resolved controls (`gate_expr`, MESA `file:line`) | Names enabling control and current blocking value (`use_Type2_opacities = false`) |
| `CFG-INERT-002` | Superseded within the run by another mutually exclusive mode control or special star_job flag | Active mode selector vs shadowed key | Names the active selector overriding this knob |
| `CFG-INERT-003` | Explicitly ignored by MESA on the active branch (e.g., `inlist initial_z` ignored when loading saved model `s% initial_z`, `star/private/init.f90:1152-1155`; `new_omega` replaced by `new_surface_rotation_v`, `star/job/run_star_support.f90:969-972`) | Upstream ignore condition (`file:line`) | Emits exact MESA quantity actually used (`saved model initial_z`) |
| `CFG-INERT-004` | Unread / never-consulted control in configured stage (`&pgstar`/`&pgbinary` headless keys, `unused` controls in inventory, or unreferenced stage block) | Control map inventory status (`headless_plotting`, `unused`, `unimplemented`) | Distinguishes headless plotting (`note`/`warn`) vs silently dropped/unsupported |

### Class 3: Inconsistent Physical Quantities or Loaded Models (`CFG-INCON-*`)

Flags places where two inputs encode the same physical concept with conflicting values (every rule MUST cite both upstream MESA `file:line` read sites):

| Warning ID | Domain & Conflicting Quantities | Upstream MESA Sites (Verified in `26.4.1`) | Initial Check Condition |
|---|---|---|---|
| `CFG-INCON-001` | Metallicity across `&controls::initial_z`, `&kap::Zbase`, EOS/kap mixture choice (`initial_zfracs`), net species (`new_net_name`), and loaded `.mod` composition | `init.f90:892,1152-1155`; `ctrls_io.f90:778`; `micro.f90:710,723-724` | Trigger when both sides are explicitly specified (or `.mod` is loaded) and relative diff exceeds tight tolerance (e.g. `1e-3`, matching `init.f90:1153`), OR metal abundance `Z` of net/`initial_zfracs` disagrees with `Zbase` |
| `CFG-INCON-002` | Stellar mass across `&controls::initial_mass` vs loaded `.mod` / `.photo` `M_star` (without `relax_mass` / `set_initial_mass` action) | `init.f90:873`, `ctrls_io.f90` vs `.mod` reader | User sets `initial_mass` while loading a `.mod`/`.photo` whose mass differs without a relax action |
| `CFG-INCON-003` | Rotation controls (`change_rotation_flag`, `new_omega`, `new_omega_div_omega_crit`, `new_surface_rotation_v`) vs `.mod` rotation state (`omega(:)`) | `star_job_ctrls_io.f90:313-352,899-933`; `run_star_support.f90:969-972` | Multiple competing `new_*` rotation targets set simultaneously, or rotation knobs set while `change_rotation_flag = .false.` and `.mod` is non-rotating |
| `CFG-INCON-004` | Initial composition & network species compatibility (`initial_y`, `initial_he3`, net isotope set vs loaded `.mod` isotopes) | `init.f90:894` + `.mod` net match | Negative/sentinel vs explicit `initial_y` clash with `.mod` abundances, or requested reaction net omits species needed by burning/diffusion controls |
| `CFG-INCON-005` | EOS / Opacity / Binary cross-star parameter mismatches (e.g., blend boundaries inverted, binary component `inlist1` vs `inlist2` shared `Zbase`/EOS disagreement) | `kap_eval.f90`, `eosDT`, `binary_controls` | Cross-component or boundary-ordering mismatch |

### Class 4: Stage-to-Stage Changes (`CFG-STAGE-*`)

Tracks transitions across multi-part `rn` / `[[stages]]` sequences so nothing silently persists or drops when advancing from stage `i` to stage `i + 1`:

| Warning ID | Sub-case | Payload Contents |
|---|---|---|
| `CFG-STAGE-001` | Control value changes between stage `k` and stage `k+1` (e.g., different `inlist_part2` modifies `mesh_delta_coeff`, `max_age`, EOS/kap, or `&star_job` load/save targets) | `(stage_from, stage_to, key, old_val, new_val, old_source, new_source)` |
| `CFG-STAGE-002` | Stage state handoff ambiguity: stage `k+1` reloads a fresh ZAMS/model instead of previous stage's `save_model_filename`, or silently inherits/resets controls across `.mod` vs `.photo` boundary | `(stage_from, stage_to, model_handoff_kind, expected_path, actual_path)` |

### Class 5: Run-Time Writes After Resolution (`CFG-RTW-*`)

Catalogues (`#1814`) and records (`#1815`) every mutation of resolved controls after stage load:

| Warning ID | Actor Classification | Default Severity | Upstream Mechanism | Recording Behavior |
|---|---|---|---|---|
| `CFG-RTW-001` | `&star_job` startup / termination / step action (`relax_*`, `set_*`, `change_*`, `star_job` adjustments in `run_star_support.f90:969-972`) | **`warn`** | Recorded at `star_job` dispatch boundary before step loop | Records action name, `model_number = 0` (or trigger step), prior value, new value, upstream `file:line` |
| `CFG-RTW-002` | User `extras` hook / explicit Python or Rust `override_control` call during evolution | **`warn`** (explicit `override_control` can downgrade or mark `acknowledged_by_api` in log, still recorded) | Rust `StarExtras` / PyO3 update adapter (`star_apply_extras_updates`) or `override_control(...)` | Records caller (`extras::<method>` or user reason string), `model_number`, step retry/redo context, old -> new value |
| `CFG-RTW-003` | MESA-internal runtime write (`s% <ctrl> = ...` inside `star` engine modules such as `evolve.f90`, `relax.f90`, `hydro_rsp2.f90`) | **`note`** (separate section in CLI and run record; never treated as user input bug) | Static write catalogue + lightweight hook/write log | Records catalogued `write_site_id`, upstream `file:line`, `model_number`, old -> new value, trigger summary; deduplicated per `(site_id, key)` with fire count |

---

## 3. Provenance Record Data Model

Every resolved namelist control entry (and every nested scalar or array slot) carries a full ordered write history from `.defaults` through stage load and runtime mutations:

```rust
pub enum WriteKind {
    MesaDefault,       // <pkg>/defaults/*.defaults baseline (only recorded if queried or overridden)
    InlistAssignment,  // explicit key = val or key(sub) = val from a namelist file
    StageDefault,      // inherited value across multi-stage rn/TOML sequence
    StarJobAction,     // Class 5 CFG-RTW-001 (e.g., set_initial_age, new_surface_rotation_v)
    ExplicitOverride,  // Class 5 CFG-RTW-002 user override_control(...) or CLI/TOML override
    ExtrasHook,        // Class 5 CFG-RTW-002 star_apply_extras_updates / Rust StarExtras
    MesaInternalWrite, // Class 5 CFG-RTW-003 MESA-internal s% ctrl = assignment
}

pub struct SourceLocation {
    pub file: String,                // repo-relative or workdir-relative path
    pub line: Option<usize>,         // 1-based line number when from text/TOML
    pub namelist: String,            // "controls", "star_job", "eos", "kap", "binary_controls", etc.
    pub include_chain: Vec<String>,  // stack of ["inlist:23 -> read_extra_controls_inlist(1)", ...]
}

pub struct WriteEvent {
    pub seq: u64,                    // deterministic total order during resolution / run
    pub stage_id: String,            // e.g., "stage_1" or part name from rn / [[stages]]
    pub model_number: Option<i64>,   // None during static resolution; Some(n) at runtime
    pub kind: WriteKind,
    pub subscript: Option<String>,   // None for scalars; canonical 1-based slot (e.g. "1" or "1,2") for arrays
    pub value: ControlValue,         // exact typed value (Bool, Int, Float with shortest exact repr, String)
    pub source: SourceLocation,
    pub reason: Option<String>,      // required non-empty for ExplicitOverride; upstream ref for StarJob/Internal
    pub actor: Option<String>,       // e.g., "extras:extras_check_model", "star_job:relax_mass", caller tag
}

pub struct ControlProvenance {
    pub key: String,                 // canonical lowercase MESA key name
    pub namelist: String,
    pub effective_value: ControlValue, // or per-subscript map for array keys
    pub history: Vec<WriteEvent>,    // chronological writes (defaults omitted unless changed; full user writes)
}
```

**Design invariants:**
- **Exact numeric fidelity:** `WriteEvent::value` stores native Rust types alongside the raw token string when parsed from Fortran text, avoiding decimal round-trip drift between resolver and engine.
- **Deterministic `seq` ordering:** All static writes follow exact DFS namelist + `read_extra_*_inlist` expansion order; runtime `WriteEvent`s increment a monotonic step-ordered counter (`rollbacks` on solver retries mark `rolled_back: true` or record inside attempt scope so accepted trajectory provenance stays unambiguous).

---

## 4. Post-Load Immutability & Explicit Override API

Resolved controls remain immutable during execution unless mutated deliberately:

1. **Two-Phase Lifecycle (`Builder` -> `FrozenControls`):**
   - **Phase A (Resolution):** The provenance-aware resolver (`#1811`) ingests base defaults, work-dir inlists / `spyres-config/1` TOML, CLI overrides, and environment settings, builds `ControlProvenance`, runs Classes 1 to 4 conflict analyzers, evaluates policy (`warn` / `--strict-config` / `acknowledge`), and constructs a **locked `FrozenControls` wrapper** around resolved control structs (`pub(crate)` fields so engine internals cannot arbitrarily overwrite user settings without recording).
   - **Phase B (Execution):** Only read-only access (`controls.get()`, `model.controls()`) is exposed to general user Python/Rust code and the generic read-only field accessor (`#1832`).
2. **Explicit Override API (Rust & Python):**
   ```rust
   // Rust (#1815): returns Result<(), OverrideError>
   pub fn override_control(
       &mut self,
       namelist: &str,
       key: &str,
       subscript: Option<&str>,
       value: ControlValue,
       actor: &str,
       reason: &str, // must be non-empty; empty reason fails closed
   ) -> Result<ControlProvenance, OverrideError>
   ```
   ```text
   # Python / Jupyter front-end interface sketch
   model.override_control(
       "controls",
       "mesh_delta_coeff",
       0.5,
       actor="notebook:cell_4",
       reason="halve spatial step post-RGB bump",
   )
   ```
   - **Pre-condition enforcement:** Empty `reason`, unknown `key`, invalid `subscript`, or type mismatch returns an explicit error before touching state.
   - **Audited effect:** Updates the underlying control field, appends a `WriteEvent { kind: WriteKind::ExplicitOverride, ... }` + `CFG-RTW-002` event to the run log, and re-runs affected Class 2/3 conflict checks for the new value (emitting a fresh warning if the override makes another knob inert or inconsistent).
   - **MESA-internal `crate`-restricted channel (`#1815`):** Catalogued engine routines call a `pub(crate)` helper `set_internal_control(site_id, ...)` that logs `CFG-RTW-003` (`note` severity) in the run record without requiring user-supplied reasons.

---

## 5. Policy, CLI Flags, and Acknowledgement Syntax

### 5.1 Execution Policy Modes

| Mode | Trigger | Behavior on Warning Classes 1 to 5 (`warn` severity) | Behavior on `error` Severity | Behavior on `note` (`CFG-RTW-003`) |
|---|---|---|---|---|
| **Default (`warn`)** | Normal `spyres run` / Python API | Prints concise grouped diagnostic summary (`stderr` / logger) and writes all entries to `run_record.json` / `.toml`; continues execution | Aborts before step 1 with non-zero exit code | Recorded cleanly under `internal_notes` in run record; optional `--verbose-notes` prints to terminal |
| **Strict (`--strict-config`)** | CLI `--strict-config` or config `policy = "strict"` | Aborts before step loop (or at `extras` write for `CFG-RTW-002`) if **any** unacknowledged warning (`CFG-OVR-*`, `CFG-INERT-*`, `CFG-INCON-*`, `CFG-STAGE-*`, user/star_job `CFG-RTW-001/002`) fires | Always aborts | Recorded only; never fails `--strict-config` (optional `--strict-notes` opt-in for CI audits) |
| **Quiet (`--quiet-warnings`)** | CLI flag (never silently hides from run record) | Suppresses terminal banner; **still writes 100% of warnings into `run_record`** | Always aborts | Recorded in `run_record` |

### 5.2 Acknowledgement Format (`spyres-config/1` TOML + CLI)

Deliberate overrides/conflicts are acknowledged explicitly by warning ID in `spyres-config/1` TOML (or `--acknowledge <id>` CLI flags):

```toml
schema = "spyres-config/1"
mesa_release = "26.4.1"

[policy]
mode = "warn" # or "strict"
acknowledge = [
  # Exact scoped target (recommended; silences only that specific key/pair)
  "CFG-OVR-002:controls.mesh_delta_coeff",
  "CFG-INCON-001:controls.initial_z+kap.Zbase",
  # Scoped rule+subject (bare class prefixes like "CFG-OVR" are REJECTED)
  "CFG-INERT-003:controls.initial_z",
]
```

**Fail-closed & anti-staleness guarantees (`#1816`):**
1. **No wildcard blanket disables:** `acknowledge` rejects bare class wildcards (`"*"`, `"CFG-*"`, `"CFG-OVR"`). Minimum granularity is a rule code (`CFG-OVR-002`) or rule+subject (`CFG-OVR-002:controls.mesh_delta_coeff`). Scoped rule+subject is emitted in CLI diagnostics and recommended in documentation.
2. **Stale-acknowledgement audit (`CFG-POLICY-001`):** Any entry in `acknowledge` that matches **zero** warnings during the run emits an informational `stale_acknowledgements` warning (fatal under `--strict-config`) so obsolete suppressions get pruned when inlists are cleaned up.
3. **Always recorded:** Acknowledged warnings are not deleted: they move into `run_record.warnings_acknowledged` so downstream reproducibility always shows *which* conflict existed and *that* the user signed off on it.

---

## 6. Run-Record Format (`run_record.json`)

Written at run initialization (pre-step header + warnings) and finalized on run completion/error under the output directory (alongside `LOGS/`):

```json
{
  "schema": "spyres-run-record/1",
  "spyres_version": "0.2.0",
  "mesa_release": "26.4.1",
  "strict_numerics": true,
  "config_digest_sha256": "<sha256-of-canonical-resolved-settings-and-stage>",
  "policy": {
    "mode": "warn",
    "strict_config": false,
    "strict_notes": false,
    "acknowledged_ids": ["CFG-OVR-002:controls.mesh_delta_coeff"],
    "config_path": "spyres.toml"
  },
  "inputs": [
    {
      "stage": "stage_1",
      "kind": "inlist",
      "path": "inlist_project",
      "sha256": "<sha256>",
      "includes": ["inlist_common", "inlist_pgstar"]
    }
  ],
  "triggered_warnings": [
    {
      "id": "CFG-INCON-001:controls.initial_z+kap.Zbase",
      "rule": "CFG-INCON-001",
      "class": "inconsistent",
      "severity": "warn",
      "stage": "stage_1",
      "message": "controls.initial_z (0.02) differs from kap.Zbase (0.014) without use_Zbase_for_Type1",
      "sources": [
        {"file": "inlist_project", "line": 42, "namelist": "controls", "value": 0.02, "mesa_ref": "star/private/init.f90:892"},
        {"file": "inlist_project", "line": 71, "namelist": "kap", "value": 0.014, "mesa_ref": "star/private/micro.f90:710"}
      ],
      "effective_value": {"controls.initial_z": 0.02, "kap.Zbase": 0.014},
      "acknowledged": false
    }
  ],
  "warnings_emitted": [
    {
      "id": "CFG-INCON-001:controls.initial_z+kap.Zbase",
      "rule": "CFG-INCON-001",
      "class": "inconsistent",
      "severity": "warn",
      "stage": "stage_1",
      "message": "controls.initial_z (0.02) differs from kap.Zbase (0.014) without use_Zbase_for_Type1",
      "sources": [
        {"file": "inlist_project", "line": 42, "namelist": "controls", "value": 0.02, "mesa_ref": "star/private/init.f90:892"},
        {"file": "inlist_project", "line": 71, "namelist": "kap", "value": 0.014, "mesa_ref": "star/private/micro.f90:710"}
      ],
      "effective_value": {"controls.initial_z": 0.02, "kap.Zbase": 0.014},
      "acknowledged": false
    }
  ],
  "warnings_acknowledged": [
    {
      "id": "CFG-OVR-002:controls.mesh_delta_coeff",
      "rule": "CFG-OVR-002",
      "class": "overwrite",
      "severity": "warn",
      "acknowledged_by": "CFG-OVR-002:controls.mesh_delta_coeff"
    }
  ],
  "stale_acknowledgements": [],
  "errors": [],
  "runtime_overrides": [
    {
      "id": "CFG-RTW-002:controls.varcontrol_target",
      "model_number": 250,
      "stage": "stage_1",
      "actor": "notebook:cell_4",
      "reason": "tighten varcontrol near core helium flash",
      "old_value": 1e-4,
      "new_value": 3e-5
    }
  ],
  "internal_write_notes": [
    {
      "id": "CFG-RTW-003:controls.max_timestep@evolve_init",
      "site_id": "evolve:relax_dt",
      "mesa_ref": "star/private/evolve.f90:710",
      "key": "controls.max_timestep",
      "first_model": 1,
      "last_model": 12,
      "count": 12,
      "last_old_value": 1e36,
      "last_new_value": 1e7
    }
  ],
  "provenance": {
    "controls.mesh_delta_coeff": {
      "effective_value": 0.5,
      "history": [
        {"seq": 14, "stage_id": "stage_1", "kind": "InlistAssignment", "value": 1.0, "file": "inlist_common", "line": 88},
        {"seq": 41, "stage_id": "stage_1", "kind": "InlistAssignment", "value": 0.5, "file": "inlist_project", "line": 31, "include_chain": ["inlist_project:12 -> read_extra_controls_inlist(1)"]}
      ]
    }
  }
}
```

*(Note: `run_record.json` omits unchanged `.defaults` baseline values from `provenance` by default to stay compact, while setting `--full-provenance` or `provenance_include_defaults = true` dumps every defaulted key too.)*

---

## 7. Implementation Issues & Approved Design Decisions

### Downstream Issues

- **`#1811`:** Provenance-tracking inlist resolver (`SourceLocation`, `WriteEvent`, `ControlProvenance`, DFS `read_extra_*_inlist` resolution, `CFG-OVR-*`, `CFG-STAGE-*`, and 106-case effective-value digest parity against the existing Rust namelist loader).
- **`#1812`:** Conflict corpus (minimal synthetic MESA setups under tests covering every sub-code `CFG-{OVR,INERT,INCON,STAGE,RTW}-*` and asserting exact expected IDs and sources).
- **`#1813`:** Inert/ignored and consistency rules (`CFG-INERT-*` from the `"read when"` map table and `CFG-INCON-*` from MESA `file:line`-cited rule tables, plus 106-case triage).
- **`#1814`:** MESA-internal write catalogue (mapping every `s% <ctrl> =` / `b% <ctrl> =` assignment in MESA `26.4.1` `star/` and `binary/` outside `ctrls_io`/`*_ctrls_io`).
- **`#1815`:** Run-time write recording (`FrozenControls`, `override_control(...)`, `CFG-RTW-001/002/003` recording, and strict `0`-ULP trajectory bit-identity proof).
- **`#1816`:** Policy and acknowledgement (`--strict-config`, `acknowledge`, stale-acknowledgement checks, and `spyres-run-record/1` serializer).

### Approved Design Decisions

1. **Stale acknowledgement severity (`CFG-POLICY-001`):** Fail `--strict-config` if an acknowledged ID does not trigger during the run (catching stale suppressions, analogous to unused lint ignores); warn only in default `warn` mode.
2. **Array-slot granularity in `CFG-OVR-003`:** Track provenance per canonical element slot (`controls.overshoot_f(1)`, matching `#562` leading-element gfortran resolution), so setting `overshoot_f(1)` then `overshoot_f(2)` does not emit a false overwrite warning, while `overshoot_f(:)` followed by `overshoot_f(1)` warns cleanly on slot `(1)`.
3. **Default run-record format and defaults inclusion:** Write `run_record.json` by default, omitting untouched `.defaults` entries unless `--full-provenance` or `provenance_include_defaults = true` is enabled.
4. **Test-suite baseline triage bar:** Converted MESA `26.4.1` `test_suite` cases run in default `warn` mode and report real upstream inlist conflicts transparently; synthetic clean cases (`#1812`) and `--strict-config` require `0` unacknowledged warnings.
