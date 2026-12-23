# STELLA Supernova Light Curves

`spyres-stella` (`#172`) is a Safe Rust (`#![forbid(unsafe_code)]`) port of the four-stage `STELLA` supernova light-curve pipeline shipped with MESA `26.4.1` (`star/test_suite/ccsn_IIp`, `NFREQ=40`, `Mzon=400`). It runs in memory with no Fortran compiler, no shell invocations, and no Python wrapper exposed yet.

!!! note "Status on `main`"
    All four stages (`eve2`, `xronfict`, `xstella6_mesa`, and `stella_extras`) are merged on `main` (stage 4 landed in [PR #2193](https://github.com/joshspeagle/SPYRES/pull/2193), `1b8586c3b`).

## What Is Ported

MESA `26.4.1` compiles fixed-form `.f` `STELLA` sources with `-c -O2 -ffixed-line-length-132 -w -fno-automatic` (`stella/obj/f90StellaGF.mak:176-185`), not `-finit-real=snan`. Every local variable in fixed-form routines is static, initialized to zero once at program startup, and retains its previous value across calls. `spyres-stella` preserves those semantics explicitly through state structs (`EosState`, `AzdatCommon`, `EdensolState`, `GshfdState`, `OpacityState`, `LineExpState`, `StradState`, `VolenState`, `GdeposState`, `DifjacState`, and `HcdfnradState`) without mutable globals or per-call resets.

| Stage | Program | Source Scope | Status on `main` |
| :--- | :--- | :--- | :--- |
| S1a | `eve2` | 7 Fortran files (8 routines, 2,268 lines): `azdat.f`, `length.f`, `stradio.f`, `sahaandd.f`, `evesn2.f`, `opazr.f`, `sahaz.f` | Merged |
| S1b | `xronfict` | Active multigroup opacity generator and dependencies under `stella/vladsf/` (`ronfndec.f`, `opacityt.f`, `lineexpab_cor.f`, `edensol.f`, `sahaeqn.f`, `pfsaha.f`, `gshfdxsec.f`, `gffcalc.f`, `hMinusAbsorp.f`, `setnucms.f`, `ndex.f`, `tablsort.f`, `valence_nl.f`, `bessi0.f`, `bessk0ex.f`, `dmach.f`, `lnblnk.f`, plus 6 called BLAS/sparseBLAS routines from `blas.f` and `sparseblas.f`) | Merged |
| S1c-1 | `xstella6_mesa` solver and utilities | 19 called zero-`COMMON` files (2,690 lines): `m28y12.f`, `m28aux.f`, `f01brqt.f`..`f01brzt.f`, `p01abf.f`, `p01abz.f`, `x04aaf.f`, `x04abf.f`, `x04baf.f`, `words.f`, `burnc.f`, `vtimef90.f` | Merged |
| S1c-2 | `xstella6_mesa` physics and state | Consolidated `StradState` (flat `Vec<f32>` opacity buffers replacing Fortran `EQUIVALENCE`) plus 13 files (4,395 lines): `hapsepnc.f`, `oparon.f`, `volenpumnoint.f`, `gdepos6.f`, `nthnew.f`, `traneq.f`, `eddi.f`, `hcdhaph.f`, `hcdfjrad.f`, `hcdfnrad.f`, `ubv.f`, `obsubvri.f`, `cosetbgh.f` | Merged |
| S1c-3 | `xstella6_mesa` driver and post-processing | 7 `FILES_TNR6_MESA` files (7,591 lines): `begradsep.f`, `begtt.f`, `lbol.f`, `stiffbgh.f`, `lbalsw.f`, `tt4strad.f`, `stradsep5tt.f`. All 15 outputs are returned in memory; `SYSTEM(...)` shell calls at `stradsep5tt.f:1286-1300` are omitted. | Merged |
| S1d | `stella_extras` | Standalone post-processor `stella/res/stella_extras.f90` (670 lines), returning 34 outputs in memory (preserving embedded `0x00` bytes on `====> STEP:` headers in `mesa.res`) | Merged ([PR #2193](https://github.com/joshspeagle/SPYRES/pull/2193), `1b8586c3b`) |

Linked but uncalled upstream units (`hypho.f`, `hydxsecl.f`, `hydxsecn.f`, `rad_photo_cross_section.f90`, and `f01brtt.f`) are excluded as uncalled (`not_applicable`).

### Unreachable `StellaError::Unsupported` Branches

Nine `StellaError::Unsupported` return sites guard upstream modes outside the shipped MESA `26.4.1` `ccsn_IIp` run. Zero of these nine branches (`0/9`) are reachable from shipped MESA `26.4.1` inputs; they fail loudly rather than falling back silently and are tracked for follow-up deferral in [`#2197`](https://github.com/joshspeagle/SPYRES/issues/2197):

- `evesn2.rs` (`run_eve2`, 3 sites): `|Kadapt| != 5`, `RWIND > 0` (interactive stdin prompt), and `STEP > 0` sequence mode.
- `stradio.rs` (`validate_stradio_mode`, 1 site): `StradIO` modes outside `we`, `rm`, and `rc`.
- `begradsep.rs` (`begin`, 2 sites): continuation mode (`StradIO 'cm'`) and `KNadap` modes with `(indop, indfr) != (3, 3)`.
- `stiffbgh.rs` (`vtstif`, 1 site): Jacobian debugger branch (`NSTEP >= NDebug` with `evalja`).
- `lbalsw.rs` (`pribal`, 1 site): `fullgp` (`IPOUT == 0`).
- `stradsep5tt.rs` (`run_xstella6_mesa_with_options`, 1 site): zone-dropping branch at `stradsep5tt.f:1019` (contains upstream typo `hCALLGDEPOS`, `#1759`).

## Fetching Reference Inputs

The opt-in `mesa_stella` bundle (`mesa-stella-v4.tar.zst`, `102` members, `10.54 MB` compressed, `78.21 MB` unpacked; declared in `src/spyres/data/bundles.toml`) stores the unmodified MESA `26.4.1` inputs (`inputs/`, `strad_run/`, `res_inputs/`, `vladsf/`) and per-program reference outputs (`eve2/`, `xronfict/`, `xstella6_mesa/`, `stella_extras/`).

```console
spyres data fetch --bundle mesa_stella
```

Integration tests check `SPYRES_STELLA_BUNDLE` first and otherwise look in `<spyres_data_dir>/mesa_stella`. With `SPYRES_REQUIRE_ZERO_SKIPS=1` (the default), a missing bundle fails the test loudly instead of skipping.

## Running the Four Stages

### Via `cargo test`

```console
# Stage 1 (eve2), Stage 2 (xronfict), sparse LU solver, and 13-module physics oracle
cargo test -p spyres-stella --test eve2 --release
cargo test -p spyres-stella --test xronfict --release
cargo test -p spyres-stella --test m28_solver --release
cargo test -p spyres-stella --test s1c2_physics --release

# Stage 3 (xstella6_mesa): fast checks (5-step smoke, stop-file, OOB guard, post-processing)
cargo test -p spyres-stella --test xstella6 --release

# Stage 3 (xstella6_mesa): full 5,896-step simulation (~21 min release on Linux; #2181)
cargo test -p spyres-stella --test xstella6 --release -- --ignored

# Stage 4 (stella_extras): 34 post-processing outputs and chained tt4strad/lbol check
cargo test -p spyres-stella --test stella_extras --release
```

### Rust API Entrypoints

Each stage exposes an in-memory Rust entrypoint returning `Result<_, StellaError>`:

```rust
use std::path::Path;
use spyres_stella::{
    parse_sn2_eve, run_eve2, run_stella_extras, run_xronfict_all,
    run_xstella6_mesa, run_xstella6_mesa_with_options, StellaExtrasInputs,
    StellaRunInputs, StellaRunOptions,
};

// Stage 1: eve2 (initial model preparation)
let params = parse_sn2_eve(sn2_eve_text)?;
let eve = run_eve2(&params, hyd_text, abn_text)?;

// Stage 2: xronfict (multigroup opacity tables 1..=6, linedata.dump, mesa.ab)
let xronf = run_xronfict_all(
    &eve.mesa_mod,
    &eve.mesa_xni,
    lineatom_text,
    Path::new("path/to/vladsf/yakovlev"),
)?;

// Stage 3: xstella6_mesa (radiation-hydrodynamics run plus tt4strad and lbol)
let inputs = StellaRunInputs {
    strad_1,
    mesa_dat,
    mesa_mod: &eve.mesa_mod,
    mesa_xni: &eve.mesa_xni,
    opacity_tables: [
        &xronf.tables[0].mesa_table,
        &xronf.tables[1].mesa_table,
        &xronf.tables[2].mesa_table,
        &xronf.tables[3].mesa_table,
        &xronf.tables[4].mesa_table,
        &xronf.tables[5].mesa_table,
    ],
    opacity_ab: xronf.tables[5]
        .mesa_ab
        .as_deref()
        .expect("itable 6 emits mesa.ab"),
};
let run = run_xstella6_mesa(&inputs)?;

// Optional step cap, `stop`-file check directory, and post-processing toggle
let capped = run_xstella6_mesa_with_options(
    &inputs,
    &StellaRunOptions {
        max_steps: Some(30),
        run_dir: Some(Path::new("path/to/run_dir")),
        run_postprocess: false,
    },
)?;

// Stage 4: stella_extras (34 post-processing outputs in memory)
let extras = run_stella_extras(&StellaExtrasInputs {
    filestr: "mesa",
    fe2_eta: fe2_eta_text,
    hyd: hyd_text,
    abn: abn_text,
    lbol: std::str::from_utf8(&run.lbol)?,
    swd: std::str::from_utf8(&run.swd)?,
    tt: std::str::from_utf8(&run.tt)?,
    res: &run.res,
})?;
```

When `StellaRunOptions::run_dir` is set, the driver checks every 10 steps for a regular file named `stop` (`stradsep5tt.f:1208-1215`). If present, it sets `NSTMAX = NSTEP`, appends `"found file named stop, so terminating run now"` to `StellaRunOutputs::stdout_lines`, writes the final model snapshot, and returns cleanly.

## Byte-for-Byte Status Against MESA `26.4.1`

Every stage is compared byte-for-byte against stored MESA `26.4.1` (`SDK 26.6.1`, `gfortran 15.2.0`, sequential 1-thread run) outputs in `mesa_stella`:

| Stage | Checked Outputs | Details | Test / PR | Status |
| :--- | :--- | :--- | :--- | :--- |
| `eve2` (S1a) | `5/5` byte-for-byte | `mesa.rho`, `mesa.xni`, `mesa.mod`, `res.tst`, `test.sn2`. Decoded `mesa.mod` floating-point fields are also asserted equal at 0 ULP (`.to_bits()`). | [`eve2.rs`](https://github.com/joshspeagle/SPYRES/blob/main/crates/spyres-stella/tests/eve2.rs) | Merged on `main` |
| `xronfict` (S1b) | `32/32` byte-for-byte | `linedata.dump`, `lines1..6.out`, `mesa_log.1..6`, `testabun1..6.res`, `ronfict1..6.res`, `mesa.1..6`, `mesa.ab`. Decoded table floats and `mesa.ab` `f32` words are also checked at 0 ULP (`.to_bits()`). | [`xronfict.rs`](https://github.com/joshspeagle/SPYRES/blob/main/crates/spyres-stella/tests/xronfict.rs) | Merged on `main` |
| `xstella6_mesa` (S1c-1..3) | `15/15` byte-for-byte (`5,896` steps) | `Tbb1o.res`, `Tbba1o.res`, `log.res`, `hapint.tst`, `mesa.balance`, `mesa.swd`, `mesa.prf`, `mesa.crv`, `mesa.dep`, `mesa.flx`, `mesa.ph`, `mesa.av`, `mesa.tt`, `mesa.lbol`, and `mesa.res`. In `mesa.res`, only two scoped masks apply: the `RUN_TIME(s):` timing line (`#1759`) and the 214 `%B:` zone-400 columns `41..75` tails (`#2178`, `lbalsw.f:1016-1017`). Tracked in [Known Gaps](../benchmarks/known-gaps.md) (`#2181`) and exercised cross-machine on `macos-latest` by the `Strict Cross-Machine STELLA xstella6_mesa (macos-latest)` job in [`.github/workflows/ci.yml`](https://github.com/joshspeagle/SPYRES/blob/main/.github/workflows/ci.yml). | [`xstella6.rs`](https://github.com/joshspeagle/SPYRES/blob/main/crates/spyres-stella/tests/xstella6.rs) | Merged on `main` |
| `stella_extras` (S1d) | `34/34` byte-for-byte | `mesa.lbol_lnuc.txt`, `mesa.inner_boundary.txt`, `mesa.swd.ph`, `mesa.vel_feII`, and 30 `mesa.day*_post_Lbol_max.data` snapshots, including chaining Rust `tt4strad` and `compute_lbol` outputs ([PR #2193](https://github.com/joshspeagle/SPYRES/pull/2193), `1b8586c3b`). | [`stella_extras.rs`](https://github.com/joshspeagle/SPYRES/blob/main/crates/spyres-stella/tests/stella_extras.rs) | Merged on `main` |

Companion unit-oracle tests on `main` cover the S1c-1 sparse solver and utility layer ([`m28_solver.rs`](https://github.com/joshspeagle/SPYRES/blob/main/crates/spyres-stella/tests/m28_solver.rs), 8 tests) and the 13 S1c-2 physics modules at 0 ULP `.to_bits()` plus explicit `Unsupported` and `UpstreamOutOfBounds` checks ([`s1c2_physics.rs`](https://github.com/joshspeagle/SPYRES/blob/main/crates/spyres-stella/tests/s1c2_physics.rs), 2 tests).

## Related Pages

- [Safe Rust Workspace Crates](../reference/rust-crates.md) for the workspace crate summary.
- [Engine Architecture & Splines](../how-it-works/architecture.md) for how bundled codes sit beside the core evolution crates.
- [Declared Known Gaps](../benchmarks/known-gaps.md) for the `#[ignore]` entry covering the full 5,896-step `xstella6_mesa` campaign test (`#2181`).
