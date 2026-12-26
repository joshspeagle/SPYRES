# Migrating from MESA

This guide walks through converting an existing MESA `26.4.1` work directory into a validated `spyres-config/1` TOML configuration, a companion provenance sidecar, a 5-status conversion report, and (when custom Fortran hooks exist) Rust or Python extras stubs.

!!! note "Current CLI status"
    The inspection, conversion, policy, stub-generation, and execution commands shown below (`spyres map lookup`, `spyres map resolve`, `spyres map analyze-extras`, `spyres convert`, `spyres extras skeleton`, and `spyres run`) are available today. Converted configurations also feed the provenance/policy checks and Rust runner crates described in [Rust Extras Loading](../design/rust-extras-loading.md) and [Custom Physics Hooks](custom-physics-hooks.md).

## End-to-End Migration Workflow

1. **Look up controls, hooks, columns, or routines** with `spyres map lookup <query>`.
2. **Resolve the inlist tree and inspect conflicts** with `spyres map resolve <work_dir>`.
3. **Convert to `spyres-config/1` TOML and a 5-status report** with `spyres convert resolve <work_dir> --out <dir> --report-json report.json --report-md report.md`.
4. **Port custom Fortran extras** (no Fortran extras bridge is supported): `spyres convert` fails closed (exit `1`) whenever `src/run_star_extras.f90` or `src/run_binary_extras.f90` differs from the stock MESA template, printing the source path, detected hooks, and stub-generation commands on `stderr`.
5. **Apply settings-contract acknowledgements** in `[policy]` and inspect the resulting `spyres-run-record/1` JSON output.

```console
# Search the migration map for a control or hook
spyres map lookup overshoot_f
spyres map lookup use_other_wind

# Resolve a MESA work directory and print provenance + conflict diagnostics
spyres map resolve path/to/work_dir --mesa-dir "$MESA_DIR"

# Convert a work directory (fails closed with exit 1 on custom Fortran extras)
spyres convert resolve path/to/work_dir --mesa-dir "$MESA_DIR" \
  --out build/config --report-json build/report.json --report-md build/report.md

# Emit Rust (recommended) and Python extras stubs alongside a refusal
spyres convert resolve path/to/work_dir --mesa-dir "$MESA_DIR" \
  --out build/config --emit-stubs build/extras

# Opt in to writing spyres.toml marked unported_fortran_stub (still warns on stderr)
spyres convert resolve path/to/work_dir --mesa-dir "$MESA_DIR" \
  --out build/config --allow-unported-extras
```

`spyres convert` accepts `--keep-pgstar` to retain `&pgstar`, `&pgbinary`, and `&astero_pgstar_controls` tables instead of omitting them as headless plotting entries, and `--skip-optional` to honor `MESA_SKIP_OPTIONAL` branches in `rn` (optional stages are included by default with `fallback_model` metadata). The `--strict-extras` flag is retained as a no-op alias of the default refusal and overrides `--allow-unported-extras`.

## Walkthrough 1: Converting MESA `26.4.1` Test-Suite Cases

Every conversion reads MESA's shared module-state DFS include order (`star/private/ctrls_io.f90:697-708`, `star/private/star_job_ctrls_io.f90:597-607`, `star/private/pgstar_ctrls_io.f90:3123-3133`, `eos/private/eos_ctrls_io.f90:344-354`, `kap/private/kap_ctrls_io.f90:207-217`), folds namelist keys to canonical lowercase, preserves quoted Fortran subscripts (`"overshoot_f(1)"`, `"freq_target(0,1)"` for 0-based astero arrays in `astero/defaults/astero_search.defaults:276-278`), keeps binary components inline under `[binary.star1.*]` / `[binary.star2.*]` (`binary/defaults/binary_job.defaults:55-56`), and writes a companion `<config>.provenance.toml` linked by `config_sha256`.

### 1.1 Look Up a Control and a Hook

Use `spyres.migrate.store` and `spyres.migrate.lookup` (backing `spyres map lookup`) to inspect how upstream controls and hooks map to SPYRES identifiers, statuses, and tracking issues.

```python
import contextlib
import io
import json
import pathlib
import tempfile
import tomllib

from spyres import cli
from spyres.data import fetch
from spyres.migrate import convert, extras_skeleton, lookup, policy, resolver, store

repo_root = pathlib.Path.cwd()
mesa_dir = fetch.resolve_mesa_test_inputs_dir()

mmap = store.load_migration_map(repo_root / "benchmarks" / "migration_map")
for query in ("overshoot_f", "use_other_wind"):
    hits = lookup.lookup_entries(mmap.entries, query, exact=True)
    assert hits, f"Expected migration-map entry for {query}"
    entry = hits[0]
    print(
        f"{entry.kind} {entry.namelist}.{entry.mesa_name}: "
        f"status={entry.status}, rust={entry.rust_target}"
    )
```

### 1.2 Convert a Stock-Extras Case (`star/test_suite/high_z`)

When `src/run_star_extras.f90` matches the stock MESA template with no custom routines, `other_*` hook bindings, or lifecycle overrides, `spyres convert` exits `0` silently on `stderr`, sets `[extras] language = "none"`, and emits a 5-status report (`exact`, `mapped_with_note`, `na_headless`, `unsupported`, `conflict`) with zero unclassified items.

```python
high_z_dir = mesa_dir / "star" / "test_suite" / "high_z"

with tempfile.TemporaryDirectory() as tmpdir:
    out_dir = pathlib.Path(tmpdir) / "high_z_cfg"
    rep_json = pathlib.Path(tmpdir) / "high_z_report.json"
    rep_md = pathlib.Path(tmpdir) / "high_z_report.md"

    stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
    with (
        contextlib.redirect_stdout(stdout_buf),
        contextlib.redirect_stderr(stderr_buf),
    ):
        rc = cli.main(
            [
                "convert",
                "resolve",
                str(high_z_dir),
                "--mesa-dir",
                str(mesa_dir),
                "--out",
                str(out_dir),
                "--report-json",
                str(rep_json),
                "--report-md",
                str(rep_md),
            ]
        )

    assert rc == 0
    assert stderr_buf.getvalue() == ""
    cfg = tomllib.loads((out_dir / "spyres.toml").read_text(encoding="utf-8"))
    prov = tomllib.loads(
        (out_dir / "spyres.provenance.toml").read_text(encoding="utf-8")
    )
    report = json.loads(rep_json.read_text(encoding="utf-8"))
    md_text = rep_md.read_text(encoding="utf-8")

    assert cfg["extras"] == {"language": "none"}
    assert prov["schema"] == convert.PROVENANCE_SCHEMA_TAG
    assert report["report_schema"] == convert.REPORT_SCHEMA_TAG
    assert report["unclassified_count"] == 0
    assert sum(report["report_status_counts"].values()) == len(report["items"])
    assert "## Status Summary" in md_text
    print("high_z statuses:", report["report_status_counts"])
```

### 1.3 Contrast a Custom-Extras Case (`star/test_suite/1M_pre_ms_to_wd`)

Cases with custom Fortran routines, `other_*` hook pointers, or lifecycle overrides fail closed by default: `spyres convert` exits `1`, writes no config or provenance sidecar files, and prints actionable guidance on `stderr` naming the Fortran source path, its SHA-256 digest, detected hooks, and the `spyres extras skeleton --lang rust` (recommended) and `--lang python` commands. Passing `--allow-unported-extras` opts in to writing `spyres.toml` marked `status = "unported_fortran_stub"` while still printing the same guidance as a warning on `stderr`.

```python
ms_wd_dir = mesa_dir / "star" / "test_suite" / "1M_pre_ms_to_wd"

with tempfile.TemporaryDirectory() as tmpdir:
    def_out = pathlib.Path(tmpdir) / "default_out"
    err_def = io.StringIO()
    with (
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(err_def),
    ):
        rc_def = cli.main(
            [
                "convert",
                "resolve",
                str(ms_wd_dir),
                "--mesa-dir",
                str(mesa_dir),
                "--out",
                str(def_out),
            ]
        )

    assert rc_def == 1
    assert not (def_out / "spyres.toml").exists()
    assert not (def_out / "spyres.provenance.toml").exists()
    msg_def = err_def.getvalue()
    assert "src/run_star_extras.f90" in msg_def
    assert "spyres extras skeleton 1M_pre_ms_to_wd --lang rust" in msg_def
    assert "spyres extras skeleton 1M_pre_ms_to_wd --lang python" in msg_def

    allow_out = pathlib.Path(tmpdir) / "allow_out"
    err_allow = io.StringIO()
    with (
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(err_allow),
    ):
        rc_allow = cli.main(
            [
                "convert",
                "resolve",
                str(ms_wd_dir),
                "--mesa-dir",
                str(mesa_dir),
                "--out",
                str(allow_out),
                "--allow-unported-extras",
            ]
        )

    assert rc_allow == 0
    assert err_allow.getvalue().startswith("warning: ")
    allow_cfg = tomllib.loads(
        (allow_out / "spyres.toml").read_text(encoding="utf-8")
    )
    assert allow_cfg["extras"]["status"] == "unported_fortran_stub"
    assert allow_cfg["stages"][2]["optional"] is True
    assert (
        allow_cfg["stages"][2]["fallback_model"]
        == "standard_start_he_core_flash.mod"
    )
    print("1M_pre_ms_to_wd detected hooks:", allow_cfg["extras"]["detected_hooks"])
```

### 1.4 Apply Conflict Policy and Inspect `spyres-run-record/1`

The settings contract separates `error`, `warn`, and `note` severities and records acknowledged warnings alongside emitted warnings rather than deleting them (see [Settings & Conflict Contract](../design/settings-contract.md)). Use exact `<rule>` or `<rule>:<subject>` identifiers in `--acknowledge` or `[policy]`; bare wildcards such as `"*"` or `"CFG-*"` fail closed.

```python
res_high_z = resolver.resolve_case(
    high_z_dir,
    mesa_dir=mesa_dir,
    skip_optional=False,
    run_conflict_rules=True,
)
sample_acks = sorted(
    {
        w.warning_id
        for w in res_high_z.warnings
        if w.severity == "warn"
        and w.rule.startswith(
            ("CFG-OVR-", "CFG-INERT-", "CFG-INCON-", "CFG-STAGE-", "CFG-RTW-")
        )
    }
)[:1]
_cfg, evaluation = policy.resolve_effective_policy(
    res_high_z,
    workspace_dir=high_z_dir,
    cli_strict_config=False,
    cli_acknowledge=sample_acks,
)
run_record = policy.build_run_record(res_high_z, evaluation)
assert run_record["schema"] == policy.RUN_RECORD_SCHEMA
assert run_record["policy"]["acknowledged_ids"] == sample_acks
assert len(run_record["warnings_acknowledged"]) >= len(sample_acks)
print(
    f"run_record schema={run_record['schema']}, "
    f"triggered={len(run_record['triggered_warnings'])}, "
    f"acknowledged={len(run_record['warnings_acknowledged'])}"
)
```

## Walkthrough 2: Migrating a User Work Directory

A typical research work directory combines an `inlist` / `inlist_project` chain (often with a repeated control override or an `initial_z` versus `Zbase` mismatch across `star/private/init.f90:892,1152-1155` and `star/private/micro.f90:710`) and a custom `src/run_star_extras.f90` implementing hooks that read or mutate `s%` fields.

### 2.1 Convert, Refuse by Default, and Emit Rust + Python Stubs

Passing `--emit-stubs <dir>` generates both `extras_skeleton.rs` and `extras_skeleton.py` while keeping the default exit `1` refusal intact so no unported configuration is written accidentally.

```python
with tempfile.TemporaryDirectory() as tmpdir:
    work_dir = pathlib.Path(tmpdir) / "user_wind_run"
    work_dir.mkdir()
    (work_dir / "inlist").write_text(
        "&star_job\n"
        "  create_pre_main_sequence_model = .true.\n"
        "/\n"
        "&kap\n"
        "  Zbase = 0.014d0\n"
        "/\n"
        "&controls\n"
        "  read_extra_controls_inlist(1) = .true.\n"
        "  extra_controls_inlist_name(1) = 'inlist_project'\n"
        "  initial_mass = 1.5d0\n"
        "  initial_z = 0.02d0\n"
        "  mesh_delta_coeff = 0.8d0\n"
        "/\n"
    )
    (work_dir / "inlist_project").write_text(
        "&controls\n"
        "  mesh_delta_coeff = 0.5d0\n"
        "/\n"
    )
    (work_dir / "src").mkdir()
    (work_dir / "src" / "run_star_extras.f90").write_text(
        "module run_star_extras\n"
        "  contains\n"
        "  subroutine extras_controls(id, ierr)\n"
        "    integer, intent(in) :: id\n"
        "    integer, intent(out) :: ierr\n"
        "    ierr = 0\n"
        "    s% other_wind => custom_wind\n"
        "  end subroutine extras_controls\n"
        "  subroutine custom_wind(id, L, M, R, T, X, Y, Z, w, ierr)\n"
        "    integer, intent(in) :: id\n"
        "    integer, intent(out) :: ierr\n"
        "    real :: L, M, R, T, X, Y, Z, w\n"
        "    if (s% star_age > 1.0d6) then\n"
        "      s% x_ctrl(1) = 1.0d0\n"
        "      w = 1.0d-10\n"
        "    else\n"
        "      w = 0.0d0\n"
        "    end if\n"
        "    ierr = 0\n"
        "  end subroutine custom_wind\n"
        "end module run_star_extras\n"
    )

    out_dir = pathlib.Path(tmpdir) / "converted"
    stub_dir = pathlib.Path(tmpdir) / "stubs"
    err_buf = io.StringIO()
    with (
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(err_buf),
    ):
        rc_refuse = cli.main(
            [
                "convert",
                "resolve",
                str(work_dir),
                "--mesa-dir",
                str(mesa_dir),
                "--out",
                str(out_dir),
                "--emit-stubs",
                str(stub_dir),
            ]
        )

    assert rc_refuse == 1
    assert not (out_dir / "spyres.toml").exists()
    assert "other_wind" in err_buf.getvalue()
    rs_stub = (stub_dir / "extras_skeleton.rs").read_text(encoding="utf-8")
    py_stub = (stub_dir / "extras_skeleton.py").read_text(encoding="utf-8")
    assert "impl StarExtras for" in rs_stub
    assert "other_wind" in rs_stub
    assert "class " in py_stub and "other_wind" in py_stub

    # Also callable directly from Python for CI/notebook automation.
    skel = extras_skeleton.generate_extras_skeleton(
        work_dir, lang="both", out_dir=stub_dir, mesa_dir=mesa_dir
    )
    assert skel.rust_path is not None and skel.python_path is not None

    # Opt in to emitting spyres.toml while porting, then inspect conflicts.
    err_allow = io.StringIO()
    with (
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(err_allow),
    ):
        rc_opt_in = cli.main(
            [
                "convert",
                "resolve",
                str(work_dir),
                "--mesa-dir",
                str(mesa_dir),
                "--out",
                str(out_dir),
                "--allow-unported-extras",
            ]
        )

    assert rc_opt_in == 0
    assert err_allow.getvalue().startswith("warning: ")
    user_res = resolver.resolve_case(
        work_dir, mesa_dir=mesa_dir, run_conflict_rules=True
    )
    warn_rules = {w.rule for w in user_res.warnings}
    assert "CFG-OVR-002" in warn_rules
    assert "CFG-INCON-001" in warn_rules

    # Strict policy fails before acknowledgement, passes after exact acks.
    _pcfg, strict_fail = policy.resolve_effective_policy(
        user_res, workspace_dir=work_dir, cli_strict_config=True
    )
    assert strict_fail.exit_code == 1
    exact_acks = sorted(
        {w.warning_id for w in user_res.warnings if w.severity == "warn"}
    )
    _pcfg, strict_ok = policy.resolve_effective_policy(
        user_res,
        workspace_dir=work_dir,
        cli_strict_config=True,
        cli_acknowledge=exact_acks,
    )
    assert strict_ok.exit_code == 0
    user_record = policy.build_run_record(user_res, strict_ok)
    assert user_record["schema"] == policy.RUN_RECORD_SCHEMA
    print(
        "user_wind_run rules:",
        sorted(warn_rules),
        "strict_ok exit:",
        strict_ok.exit_code,
    )
```

### 2.2 Porting the Generated Rust and Python Stubs

The generated `extras_skeleton.rs` targets the static-dispatch user Cargo crate model described in [Rust Extras Loading](../design/rust-extras-loading.md):

- **Separate user Cargo crate (recommended):** Put your ported struct implementing `spyres_star::StarExtras` (or `spyres_binary::BinaryExtras`, `spyres_astero::AsteroCaseHooks`) in a standalone Cargo binary crate depending on `spyres-star` (and `spyres-runner` for multi-stage directories) by git tag.
- **Safety and static dispatch:** Keep `#![forbid(unsafe_code)]` (`[lints.rust] unsafe_code = "forbid"`) and link your `StarExtras` implementation statically in `src/main.rs` rather than building a dynamic plugin.
- **Python stub (`extras_skeleton.py`):** Mirrors the same hook names and field access summaries for rapid prototyping and notebook inspection while raising `NotImplementedError` on every unported method until implemented.
- **Clearing the refusal gate:** Once the stub is implemented and wired, remove `extras.status` or set `extras.status = "active"` in `spyres.toml` before passing the config to a runner.

### 2.3 Index-Valued Field Conventions (`#2246`)

When porting Fortran `s%` or `b%` lookups to `star_get_field` / `binary_get_field` (or `StarFieldView` / `BinaryFieldView`), note that several `star` index-valued fields return **0-based** values where Fortran MESA is **1-based**. `spyres extras skeleton` emits an explicit `WARNING (#2246)` comment next to every reference to a 0-based field in both `extras_skeleton.rs` and `extras_skeleton.py`.

#### 0-based `star` fields (departures from MESA's 1-based indexing)

| Group | Fields | Returned value / absent sentinel | MESA convention |
| :--- | :--- | :--- | :--- |
| Always-present solver slots (`Usize`) | `i_lnd`, `i_lnt`, `i_lnr`, `i_lum`, `i_equl`, `i_dv_dt` (alias `i_du_dt`), `i_dlnd_dt`, `i_dlne_dt` | 0-based slot in `VarLayout` | 1-based |
| Optional solver slots (`Option<usize>`) | `i_alpha_rti`, `i_dalpha_rti_dt`, `i_w` (alias `i_detrb_dt`), `i_dj_rot_dt`, `i_dlnr_dt`, `i_equ_hp`, `i_equ_w_div_wc`, `i_hp`, `i_j_rot`, `i_u`, `i_v`, `i_w_div_wc` | 0-based slot; `None` when disabled | 1-based (`0` when disabled) |
| Core boundary zones (`Option<usize>`) | `co_core_k`, `fe_core_k`, `he_core_k`, `neutron_rich_core_k`, `one_core_k` | 0-based zone (`kbdy - 1`); `None` when absent | 1-based (`0` when absent) |
| Mixing / convective boundaries (`I64Vec`) | `conv_bdy_loc`, `mix_bdy_loc` | 0-based cell indices | 1-based |
| Constant-mass boundary (`Usize`) | `k_const_mass` | 0-based zone; `0` when unset | 1-based (`1` when unset) |
| Species lookup map (`I64Vec`) | `net_iso` | 0-based species indices keyed by 1-based `chem_id`; `-1` when absent | 1-based (`0` when absent) |

#### 1-based fields (match MESA)

- **`star`:** `chem_id` and `dominant_iso_for_thermohaline` (1-based catalog `chem_id` values), `mixing_region_bottom` and `mixing_region_top` (1-based cell indices), `k_below_const_q` (default `1`), `k_below_just_added` (`1` when none), `k_for_test_CpT_absMdot_div_L` (`1` initially), `photosphere_cell_k` (`None` when uncached), `shock_k` (`0` when no shock), and timestep culprit indices (`dX_nuc_drop_max_j`, `dX_nuc_drop_max_k`, `Tlim_dlgL_nuc_category`, `Tlim_dlgL_nuc_cell`, `Tlim_dt_div_min_dr_div_cs_cell`, `Tlim_dX_cell`, `Tlim_dX_div_X_cell`, `Tlim_dX_div_X_species`, `Tlim_dX_species`, `Tlim_dXnuc_cell`, `Tlim_dXnuc_drop_cell`, `Tlim_dXnuc_drop_species`, `Tlim_dXnuc_species`; `-1`/`0` sentinels preserved).
- **`binary`:** `d_i` (`1` or `2`), `a_i` (`3 - donor_i`, `0` if `donor_i >= 3`), and `point_mass_i` (`1` or `2`, `0` when both components are stars).

See `benchmarks/migration_map/fields_star.toml` and `benchmarks/migration_map/fields.toml` for the per-field annotations.

### 2.4 Non-Namelist Defaults Settings (`#2249`)

Sixteen settings appear in MESA `26.4.1` `.defaults` files even though they are absent from the corresponding Fortran `namelist` statements, so MESA rejects any inlist that assigns them:

- **`&controls` (7; absent from `namelist /controls/` at `star/private/ctrls_io.f90:35-551`):** `burn_h_mix_region_logT`, `burn_he_mix_region_logT`, `burn_z_mix_region_logT`, `report_max_infall_inside_fe_core` (`partial`, read at runtime from their default values), and `steps_before_start_stress_test`, `stress_test_relax`, `surface_accel_div_grav_limit` (`unused`).
- **`&kap` (9; absent from `namelist /kap/` at `kap/private/kap_ctrls_io.f90:92-130`):** `dbg`, `logT_lo`, `logT_hi`, `logRho_lo`, `logRho_hi`, `X_lo`, `X_hi`, `Z_lo`, `Z_hi` (`not_applicable`, module-private debug variables; note that the same 9 names remain valid members of `&eos`).

Do not set these keys in migrated inlists. See `benchmarks/migration_map/README.md`, `benchmarks/migration_map/controls.toml`, and `benchmarks/migration_map/controls_micro.toml` for per-key source citations and status details. Runtime converter/parser rejection and checks for remaining namelists are tracked under `#2249`.

## Walkthrough 3: Stock MESA `26.4.1` Work Templates

All three stock MESA `26.4.1` work directories (`star/work`, `binary/work`, and `astero/work`) convert with `0` unclassified items, `0` extras refusals, and `0` validation errors, and execute end to end through `spyres run --numerics-mode strict` against reference outputs recorded in `benchmarks/fortran_mesa/stock_work_oracles/` (recipe: `benchmarks/fortran_mesa/recipes/stock_work_oracles.toml`, manifest: `mesa_26_4_1_stock_work_manifest.tsv`, saved comparison output: `comparison_summary.json`, path-redacted execution records: `*/run_record.json`).

Step counts (`207`, `1000`, `676`), termination codes, and the `astero/work` best-model summary (`model 620`, `chi^2 = 0.7745880264`) are recorded in `benchmarks/fortran_mesa/stock_work_oracles/comparison_summary.json`. Wall-clock durations below are single-machine timings (1 thread each) captured during reference generation, not cross-machine performance claims.

| Template | Scope | Steps | Termination | MESA `26.4.1` (1t, single machine) | `spyres run` (1t, single machine) | Compared outputs |
| :--- | :--- | ---: | :--- | ---: | ---: | :--- |
| `star/work` | Uncapped | 207 | `Lnuc_div_L_zams_limit` | 163 s | 60.5 s | `LOGS/history.data`, `LOGS/profiles.index`, `LOGS/profile1..6.data`, `photos/*` (5) |
| `binary/work` | Capped prefix (1000 binary models) | 1000 | `max_model_number` | 2008 s | 718.9 s | `LOGS1/history.data`, `LOGS1/profiles.index`, `LOGS1/profile1..21.data`, `binary_history.data`, `photos/*` (40) |
| `astero/work` | Uncapped | 676 | `limit_num_chi2_too_big` (best model 620, `chi^2 = 0.7745880264`) | 781 s | 314.6 s | `LOGS/history.data`, `LOGS/profiles.index`, `LOGS/profile1..15.data`, `outputs/sample_0001.data`, `photos/*` (14) |

The stock `binary/work` template enables no termination control (an uncapped 3-hour MESA `26.4.1` run passed model `4055` while still evolving), so the reference caps `binary/work` externally via wrapper inlists (`inlist_k5_cap` and `inlist1_k5_cap` setting `max_model_number = 1000`) while leaving stock `inlist`, `inlist_project`, `inlist1`, and `inlist2` unmodified; `spyres run` sets the matching `max_model_number = 1000` under `[binary.star1.controls]` so terminal photo `photos/b_1000` also matches byte-for-byte. All 59 photos pass under `benchmarks/history_harness/artifact_masks.toml` (`star_photo_unset_rotation_arrays` only). For `binary_history.data`, MESA `26.4.1` writes an 8-column header without `math_backend` while SPYRES emits the 9-column header including `math_backend`; header provenance keys (`compiler`, `build`, `MESA_SDK_version`, `math_backend`, `date`) are masked and every body row matches byte-for-byte. Deliberately excluded files (`LOGS/pgstar.dat`, `LOGS1/pgstar.dat`, and SPYRES-only copy `tracks/sample_0001_history.data`) are listed with reasons in `comparison_summary.json`.

```console
# Convert and execute a stock template locally (set max_model_number = 1000 under [binary.star1.controls] for binary/work)
spyres convert resolve "$MESA_DIR/star/work" --mesa-dir "$MESA_DIR" --out build/star_cfg
spyres run build/star_cfg/spyres.toml --out build/star_out --numerics-mode strict --json

# Run all three stock work templates on hosted CI via case-run.yml
gh workflow run case-run.yml --ref <branch> \
  -f mode=harness -f spyres_run=true -f cases="star/work binary/work astero/work"
```

## Next Steps

- [Config Schema v1](../design/config-schema-v1.md): canonical TOML tables, subscript rules, `[multi_stars.*]`, `[extras]`, and `spyres-provenance/1` sidecar specification.
- [Settings & Conflict Contract](../design/settings-contract.md): full catalogue of `CFG-OVR-*`, `CFG-INERT-*`, `CFG-INCON-*`, `CFG-STAGE-*`, and `CFG-RTW-*` rules and `spyres-run-record/1` fields.
- [Rust Extras Loading](../design/rust-extras-loading.md): user Cargo crate layout, crate-root trait exports, and trait freeze milestone (`#1833`).
- [Custom Physics Hooks](custom-physics-hooks.md): Python and Rust hook recipes for `spyres run` and standalone Cargo runners.
