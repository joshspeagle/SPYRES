# Upstream Fortran MESA Benchmark Suite (`Wave 1` through `Wave 5`)

This directory contains the native Fortran 2008 benchmark harness comparing
upstream Fortran MESA (`gfortran -O2 -fopenmp`) and reference Fortran kernels
directly against the Safe Rust (`crates/spyres-bench`) and Python/NumPy/JAX
(`src/spyres/bench`) Wave 1 to Wave 5 implementations across identical
thermodynamic inputs, spline grids, Henyey matrices, microphysics tables,
stellar structure profiles, and asteroseismic grids.

21 of the 28 workloads call compiled upstream MESA `r26.4.1` subroutines in
every stage, 3 Wave 1-2 workloads (`auto_diff`, `mtx_tridiag`, `chem_comp`)
call upstream MESA in Stages 0-1 and local Reference Fortran loops in Stages
2-3 (with `fortran_wave1.txt` also reporting 1-thread and 4-thread MESA
`bcyclic_dble_decsolblk` timings separately), 3 Wave 5 workloads
(`w5_diff_rot`, `w5_binary_rlof`, `w5_astero_seism`) mix compiled MESA
helper calls (`hydro_rotation`, `binary_utils`/`binary_tides`, `astero_lib`/
`astero_support`) with standalone Reference Fortran workload loops, and 1
workload (`w5_riemann_rsp2`) calls zero MESA subroutines and is labeled
`Reference Fortran (non-MESA)`.

## Workloads and Four-Stage Ladder

Every workload runs across production zone counts ($N_{\mathrm{zones}} \in
\{128, 1024, 4096\}$ in Waves 1 to 3b; $\{128, 512, 1024\}$ in Waves 4 and 5)
after checking internal Stage 1..3 agreement against Stage 0 (and comparing
$N_{\mathrm{zones}} = 8$ checksums in Waves 1 to 3b against recorded SPYRES
regression snapshots):

### Wave 1 Workloads (`run_wave1_bench`)

1. `auto_diff`: Two-variable second-order forward-mode hyperdual evaluation
   (`auto_diff_real_2var_order2`) vs. fused analytical evaluation and 4-thread
   OpenMP execution.
2. `interp_2d`: 2D bicubic spline construction (`interp_mkbicub_db`) and
   evaluation (`interp_evbicub_db` and direct `fvbicub_db`) on a $64 \times 64$
   $(\log_{10}\rho, \log_{10}T)$ grid.
3. `neu`: Itoh et al. (1996) pair and plasmon thermal neutrino loss rates
   (`neu_get`) with full $(\epsilon_\nu, \partial\epsilon_\nu/\partial T,
   \partial\epsilon_\nu/\partial\rho, \partial\epsilon_\nu/\partial\bar{A},
   \partial\epsilon_\nu/\partial\bar{Z})$ sensitivities.
4. `mtx_tridiag`: $5 \times 5$ block-tridiagonal Henyey linear solver comparing
   MESA's parallel odd-even block cyclic reduction (`bcyclic_dble_decsolblk` on
   1 and 4 OpenMP threads) and pre-allocated block-Thomas factorization/solve.
5. `turb_mlt`: Cox (1968) Mixing-Length Theory (`set_MLT`) using MESA's
   33-component operator-overloaded `auto_diff_real_star_order1` type across 1
   and 4 OpenMP threads.
6. `turb_tdc`: Kuhfuss (1986) 1D Time-Dependent Convection (`set_TDC`) using
   `auto_diff_real_star_order1` across 1 and 4 OpenMP threads.

### Wave 2 Workloads (`run_wave2_bench`)

1. `chem_comp`: 8-isotope (`h1`, `he3`, `he4`, `c12`, `n14`, `o16`, `ne20`,
   `mg24`) composition moment reduction (`basic_composition_info` vs. hoisted
   species properties and 4-thread OpenMP).
2. `ion_fe56`: Potekhin ${}^{56}\mathrm{Fe}$-in-${}^4\mathrm{He}$ effective
   charge interpolation on the $105 \times 30$ Thomas-Fermi-Dirac-Hubbard grid
   (`eval_charge_of_Fe56_in_He4` and direct `interp_evbicub_db` with partials).
3. `ion_4d`: 28-channel 4D $(Z, X, \log_{10}\rho, \log_{10}T)$
   trilinear-over-bicubic mean ionic charge evaluation (`eval_ionization`).
4. `colors_sed`: 3D `Kurucz2003all` cubic Hermite SED synthesis (`1199`
   wavelengths) plus bolometric integration and 7-band `Generic/Johnson` (`B, I,
   J, M, R, U, V`) Vega synthetic photometry.

### Wave 3a Workloads (`run_wave3a_bench`)

1. `eos_ideal`: Analytical multi-species neutral ideal gas plus blackbody
   radiation equation of state (`get_ideal_for_eosdt` / `eval_ideal_eos`) with
   full 26-slot thermodynamic state and $(\ln\rho, \ln T)$ sensitivities.
2. `eos_helm`: Timmes & Swesty (2000) Helmholtz electron-positron-ion-radiation
   equation of state (`get_helm_eos_results`) on the $541 \times 201$
   biquintic free-energy and bicubic pressure-ionization/Coulomb grid.
3. `eos_pc`: Potekhin & Chabrier (2010) non-ideal Coulomb plasma and bcc
   crystallization equation of state (`Get_PC_Results`) with analytical
   Potekhin-Chabrier electron fits (`chemfit` / `elect11`) and linear-mixing
   rule across an 8-isotope mixture.
4. `eos_skye`: Jermyn et al. (2021) `Skye` free-energy automatic-differentiation
   equation of state (`Get_Skye_Results`) with ground-state NIST ionization
   offsets, biquintic/bicubic `HELM` electron-positron interpolation, non-ideal
   liquid/solid mixing, quantum anharmonic vibrational free energy, and smoothed
   latent heat across crystallization.

### Wave 3b Workloads (`run_wave3b_bench`)

1. `eos_4d`: 4D OPAL/SCVH tabulated equation of state (`get_opal_for_eosdt`).
2. `kap_fixed`: Type 1 fixed-metal radiative, conductive, and Compton opacity.
3. `rates_screen`: REACLIB triple-alpha/alpha-capture rate (`r_c12_ag_o16`)
   with extended `screen5` nuclear screening.
4. `net_eval`: 8-isotope `basic.net` nuclear reaction network RHS and Jacobian.
5. `atm_table`: `ATM_TABLE_PHOTOSPHERE` atmosphere surface boundary table.

### Wave 4 Workloads (`run_wave4_bench`)

1. `star_micro_vars`: Per-zone EOS, opacity, neutrino, network, and MLT/Brunt
   microphysics sweep over a initialized MESA star structure (`set_vars`).
2. `star_hydro_eqns`: Coupled 1D Henyey structure residual and $4 \times 4$ block
   Jacobian assembly (`set_hydro_vars`).
3. `star_newton_step`: Single linearize-and-solve block-tridiagonal Henyey
   iteration using MESA's cyclic solver.
4. `star_remesh`: Adaptive mesh spacing function evaluation.
5. `star_evolve_step`: Coupled structure, burn, and mix step
   (`do_struct_burn_mix`) on the initialized star handle.

### Wave 5 Workloads (`run_wave5_bench`)

1. `w5_diff_rot`: Roche distortion (`hydro_rotation::a`) and Spruit-Tayler
   dynamo transport (`log_term_power`).
2. `w5_riemann_rsp2`: Reference Fortran 2008 Lagrangian HLLC / RSP2 / Dziembowski
   pulsation comparator (`eval_riemann_rsp2_workload`, non-MESA).
3. `w5_binary_rlof`: Eggleton Roche lobe (`binary_utils::eval_rlobe`), RLOF
   transfer, and tidal synchronization functions (`binary_tides::f3` / `f4`).
4. `w5_astero_seism`: Acoustic scaling, cubic/combined surface corrections
   (`astero_get_cubic_all_freq_corr` / `astero_get_combined_all_freq_corr`), and
   frequency separation ratios (`astero_support::get_frequency_ratios`).

## Building and Running

Prerequisite: a compiled MESA checkout and initialized MESA SDK. The Makefile
auto-detects both classic `./install` layouts (`$(MESA_DIR)/lib/lib*.a`,
`$(MESA_DIR)/include/*.mod`, and `$(MESA_DIR)/<module>/make/*.mod`) and CMake
build layouts (`$(MESA_DIR)/build/<module>/{lib,include,modules}`), and links
MESA SDK `crmath`, `lapack95`, `lapack`, `blas`, `hdf5`, and `pgplot` helpers
when `MESASDK_ROOT` is set.

```bash
make -C benchmarks/fortran_mesa MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk all
make -C benchmarks/fortran_mesa MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk run
make -C benchmarks/fortran_mesa MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk run_wave2
make -C benchmarks/fortran_mesa MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk run_wave3a
make -C benchmarks/fortran_mesa MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk run_wave3b
make -C benchmarks/fortran_mesa MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk run_wave4
make -C benchmarks/fortran_mesa MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk run_wave5
```

Raw outputs from MESA `r26.4.1` and `mesasdk x86_64-linux-26.6.1` are archived
under `benchmarks/raw/26.4.1/`.

## Module-Level Oracle Generators

Standalone Fortran 2008 reference generators compiled against upstream MESA
`r26.4.1` and the MESA SDK (`CRMATH` math backend) live in subdirectories under
`benchmarks/fortran_mesa/`:

- `math_hex_vectors/`: IEEE-754 bit-exact hex reference vectors for
  `spyres-math` (`make -C benchmarks/fortran_mesa/math_hex_vectors MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk run`).
- `eos_oracles/`: Component and inverse-solver reference tables for
  `spyres-eos` and `spyres.eos` (`DFERMI`, `ALFA`, `HELM`, `ideal`, `PC`,
  `Skye`, `OPAL/SCVH`, `FreeEOS`, `CMS`, and `(P, T)` / `(rho, T)` inversions;
  `make -C benchmarks/fortran_mesa/eos_oracles MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk run`).
- `atm_oracles/`: Surface atmosphere and `#161` outer boundary condition
  reference tables (`t_tau_rel`, `e2`, `paczynski`, `'fixed'`/`'iterated'`/`'varying'`
  `t_tau_atm`, `table`, `table_ab`, `table_blend`, and `irradiated` with
  `skip_partials = .false.`;
  `make -C benchmarks/fortran_mesa/atm_oracles MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk generate clean`).
- `neu_oracles/`: Itoh et al. (1996) 5-channel thermal neutrino loss and
  analytical partial-derivative reference tables (`1,080` IEEE-754 hex + decimal
  rows across `36` thermodynamic/flag states;
  `make -C benchmarks/fortran_mesa/neu_oracles MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk generate clean`).
- `rates_oracles/`: Nuclear reaction rate, `screen5` / `Chugunov` screening,
  Coulomb chemical-potential shift, REACLIB detailed-balance, pycnonuclear
  $3\alpha$, and `weaklib` / `Suzuki2016` reference tables (`185` rows;
  `make -C benchmarks/fortran_mesa/rates_oracles MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk generate clean`).
- `omega_mix_oracles/`: Shellular Roche distortion (`eval_i_rot`, `set1_i_rot`,
  `eval_fp_ft`, `w_div_w_roche_{omega,jrot}`, `roche_a`/`roche_c`,
  `get_rotation_sigmas`) and `real(qp)` angular momentum transport
  (`do_solve_omega_mix` across diffusive shear, pure-$j$ diffusion, $10^{13}$
  stiffness, explicit and nonlinear 3-point implicit torques, adaptive
  substepping, and conservation-error retry) reference tables (`4,758` rows;
  `make -C benchmarks/fortran_mesa/omega_mix_oracles MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk generate clean`).
- `rotmix_oracles/`: One `update_rotation_mixing_info` call captured from an
  instrumented MESA run of `20M_z2m2_high_rotation` (model 2, `1,748` faces,
  Spruit-Tayler time smoothing active): inputs at entry and the rotational
  diffusivities at exit (instrumentation patch and trimming script in the
  directory's `README.md`).
- `net_oracles_516/`: One-zone `net_get` capture for `approx21_cr60_plus_co56.net`
  at the bit-exact `20M_z2m2_high_rotation` model-1 zone-650 state (`#516`,
  `#526`): `eps_nuc` and its derivatives, every `dxdt` with its partials, and the
  full composition Jacobian (`823` rows;
  `make -C benchmarks/fortran_mesa/net_oracles_516 MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk generate clean`).
- `newuoa/`: Powell's `NEWUOA` (`num/private/mod_newuoa.f`): full `CALFUN`
  sequences and returned `X` of six runs through MESA's `libnum` (Chebyquad
  from `num/test/src/test_newuoa.f90` and astero `fast_newuoa`-shaped
  quadratics), direct-call `BIGDEN` cases, and per-run `gcov` counts
  (`make -C benchmarks/fortran_mesa/newuoa MESA_DIR=/path/to/mesa BUILD=/scratch/dir runs coverage`).

## Role Index of All 139 Subdirectories

All 139 tracked subdirectories under `benchmarks/fortran_mesa/` stay at their
current paths so CI, `crates/*/tests/`, `tests/`, `scripts/data/`, and
`spyres trace bisect` keep working without broken path references. Note that
Python **comparator** modules belong under `src/spyres/testing/` while
`benchmarks/fortran_mesa/` holds MESA-side oracle generators, overlays,
declarative recipes, and diagnostic experiments (with release-level MESA build
and hex/pulse capture scripts in `scripts/mesa_reference/`). Built binaries and
modules go into `build/` (ignored by `.gitignore`, or a scratch `BUILD_DIR`).

### 1. Evolution Step Dumps, Routine Replay, Coverage, Declarative Recipes, & Trajectory Experiments (`7` directories)

- `stepdumps/` (`#372`, `#608`, `#684`): MESA `26.4.1` `star_solver` and
  `rsp_step` step-dump overlay (`stepdump_patch.py`), opt-in `XTRA` scalars
  (`xtra_patch.py`), `#684` W1 window snapshots (`snapshot_patch.py`),
  multi-stage `SPYRES_PHASE_TAP` (`phase_tap_patch.py`), overlay runner
  (`run_stepdumps.py`), `windows.toml`, `regenerate_windows.py`, and
  `first_divergence_table.py`.
- `replay/` (`#552`): Live MESA `TDC`, `MLT`, `GETR`, and `EOS` routine capture
  overlay (`replay_patch.py`, `run_capture.py`, `probes.toml`) paired with
  `crates/spyres-replay/`.
- `coverage/`: MESA `26.4.1` `gcov` coverage overlay and runner
  (`build_gcov_overlay.sh`, `run_gcov_cases.py`, `aggregate_gcov.py`,
  `body_lines.py`, `oracle_reach.py`).
- `recipes/`: Declarative TOML oracle and capture recipe manifests (`<id>.toml`,
  validated by `spyres.testing.inventory._oracle_provenance --check-recipes`).
- `binary_rlof_fixture/`: Synthetic point-mass binary RLOF fixture verifier
  (`run_fixture_check.py`) and `instrumented/run_instrumented.py` state tap.
- `ledoux_hb_2m_experiment/` (`#155`): Standalone reproducible `2x2`
  `use_Ledoux_criterion` experiment on `star/hb_2M`
  (`run_ledoux_experiment.py`, `results.json`, `results.csv`; no external repo
  references, kept as standalone diagnostic experiment).
- `terminal_log/` (`#1616`): Captured MESA `26.4.1`
  `extra_terminal_output_file` (`mesa_26_4_1_jdot_ls_check_log1.txt`) for
  `binary/jdot_ls_check`.

### 2. Standalone Microphysics, Math, Interpolation, & Solver Hex Oracles (`74` directories)

Compiled against upstream MESA `r26.4.1` libraries (or recording upstream table
checksums, compiler formatting, and static relocation audits) to emit
deterministic IEEE-754 hex oracles:

- `auto_diff` & operand-order audits (`6`):
  - `auto_diff_r2_oracles/` (`#1523`): Round-2 `libautodiff.a` grid oracles
    (`auto_diff_real_2var_order2` and `auto_diff_real_tdc`).
  - `autodiff_minmax_oracles/`: `auto_diff` `max_self`/`min_self` operand-order
    reference oracles.
  - `autodiff_tdc_minmax_oracles/`: `auto_diff_real_tdc` `max_self`/`min_self`
    operand-order reference oracles.
  - `autodiff_support_int/` (`#1301`): `scripts/autodiff/minmax_operand_order.py`
    output (`int_minmax_operand_order.txt`) and `libgfortran_sources.tsv` for
    `int_int_pow`.
  - `drag_oracle/`: Drag energy and momentum autodiff oracle
    (`gen_drag_oracle.f90`).
  - `minmax_audit/` (`#1301`): Standalone `maxsd`/`minsd` operand-order
    disassembly audit tables (`minmax_reference_instructions.tsv`,
    `minmax_audit.tsv`, `minmax_exact_join.tsv`) pairing MESA `26.4.1` objects
    with Rust `f64::{max,min,clamp}` call sites (complemented on `auto_diff`
    integer overloads by `autodiff_support_int/` and
    `scripts/autodiff/minmax_operand_order.py`; no external repo references,
    kept as reference audit tables).
- `math`, `num`, `mtx`, `utils`, `hdf5io`, & numeric library inventory (`21`):
  - `math_hex_vectors/` (`#165`): IEEE-754 bit-exact math reference vectors.
  - `math_powi_oracles/` (`#165`, `#1377`): Extended `pow_i_` reference oracles.
  - `math_r2_oracles/` (`#1555`): Wide Round-2 `libmath.a` bit-exact oracle
    driver.
  - `libm_inventory/` (`#1301`): Standalone static relocation inventory
    (`gen_inventory.py`, `objdump -r`) of `libm`, `libquadmath`, `libgcc`,
    `libgfortran`, CRMATH, and BLAS/LAPACK symbols imported by MESA `26.4.1`
    reference objects (`imports_raw.tsv`, `curated_status.tsv`,
    `inventory.tsv`, `gaps.tsv`; no external repo references, kept as reference
    inventory).
  - `brent_oracles/`: `num::brent_safe_zero` and `eval_brent_safe_zero`
    reference oracles.
  - `find0_oracles/`: `num::find0` reference oracles.
  - `binary_search_oracles/`: `num::binary_search` reference oracles.
  - `newuoa/`: Powell's `NEWUOA` `CALFUN` sequence, `BIGDEN`, and `gcov`
    oracles.
  - `num_lib_nan_oracles/`: `num_lib` NaN, signed-zero, and `Inf` oracle rows.
  - `num_r2_oracles/`: Round-2-A `num` grid and unit parity hex oracles.
  - `simplex_oracles/`: Nelder-Mead `NM_simplex` and `mod_random` oracle
    driver (`simplex_oracle.f90`).
  - `simplex_op_code_oracles/`: `num::simplex_op_code` reference oracles.
  - `band_multiply_xa_oracles/`: `mtx_lib::band_multiply_xa` reference oracles.
  - `mtx_r2_oracles/`: Round-2-A `libmtx.a` sparse, preconditioner, `DGBSVX`,
    and `bcyclic` oracles.
  - `solver_oracles/`: `star_bcyclic` and `solver_support` reference oracles.
  - `utils_append_oracles/`: `utils_lib` `append_line` and `append_data` byte
    oracles.
  - `utils_dict_oracles/` (`#1109`, `#1119`, `#1377`): `utils` dictionary,
    string, and NaN oracles.
  - `utils_r2_oracles/`: Round-2 `libutils.a` dict, idict, token, NaN, and file
    helper oracles.
  - `hdf5io_oracles/`: `forum` `hdf5io_t` hex oracles on `spyres-hdf5` test
    fixtures (`cases.tsv`).
  - `fortran_format_oracle/`: gfortran edit-descriptor oracle for history
    writers (`dt_intrinsic_error.f90`).
  - `namelist_sections_probe/`: gfortran list-directed namelist reader probe
    for array sections, strides, repeats, null items, `&end`, and syntax
    diagnostics (`#562`).
- `interp_1d` & `interp_2d` (`5`):
  - `interp_1d_r2_oracles/` (`#1588`): Round-2-A `libinterp_1d.a` oracles
    across all 111 routines.
  - `interp_2d_r2_oracles/`: Round-2-A `libinterp_2d.a` oracles across all 81
    routines.
  - `interp2d_zonfind_oracles/` (`#1255`): Deterministic `zonfind_db`,
    `bicub_db`, `bipm_db`, and `akima760_db` exact-knot and cell hex oracles.
  - `interp2d_hint_probe/` (`#1410`): `interp_2d` unset-hint probe
    (`bicub_db_hint_probe.patch`).
  - `fvbicub_fd_probe/` (`#680`): Standalone finite-difference probes
    (`fd_atm.f90`, `fd_ion.f90`) of MESA `26.4.1`'s `fvbicub_db` output showing
    single-precision basis step behavior relative to analytic partials (no
    external repo references; kept as diagnostic probe).
- `eos`, `chem`, `ionization`, `colors`, `kap`, `atm`, & monochromatic opacities (`23`):
  - `chem_oracles/`: `libchem.a` composition and isotope oracle generator.
  - `colors_history_oracle/` (`#1036`): `get_XYZ` and `do_history_colors`
    oracle.
  - `colors_loader_oracles/`: `colors` SED, Vega, filter, and lookup-table
    loader oracles (`fixtures/`).
  - `colors_oracles/`: `colors` parity hex oracles (`fixtures/mini_atm/`).
  - `colors_r2_oracles/`: Wide `libcolors.a` Phase B R2-A IEEE-754 oracle
    driver (`fixtures/`).
  - `eos_oracles/` (`#161`, `#166`): `DFERMI`, `ALFA`, `HELM`, `ideal`, `PC`,
    `Skye`, `OPAL/SCVH`, `FreeEOS`, `CMS`, and `(P, T)` / `(rho, T)` inversion
    oracles.
  - `eos_parity_1161_oracles/` (`#1161`), `eos_parity_1254_oracles/` (`#1254`),
    `eos_parity_1505_oracles/` (`#1505`): Targeted `eos` parity hex oracles.
  - `eos_pgas_ion_oracles/` (`#161`, `#563`): Exact `eos` `pgas` and
    ionization kernel oracles.
  - `eos_r2_oracles/`: EOS Round 2-A reference vectors.
  - `excor7_oracles/` (`#161`): `EXCOR7.data` SHA-256 checksum oracle
    (`generate_excor7_checksum.py`).
  - `ionization_oracles/`, `ionization_r2_oracles/`: `libionization.a` and
    wide-grid/loader/cache Round-2 oracles.
  - `kap_parity_1250_oracles/` (`#1250`), `kap_r2_oracles/`: `kap` parity and
    Round-2 wide-grid oracles.
  - `op_mono_op4stars/`, `op_mono_master_grid/`, `op_mono_hu_kap/`,
    `op_mono_hu_radacc/`, `op_mono_mombarg_kap/` (`#286`): OP monochromatic
    opacity and radiative-acceleration loader and kernel references.
  - `atm_oracles/` (`#161`), `atm_r2_oracles/`: Surface atmosphere and `#161`
    outer boundary condition hex oracles and Round-2 grid oracles.
- `neu`, `rates`, `net`, `turb`, `winds`, `overshoot`, `diffusion`, & `omega_mix` (`19`):
  - `neu_oracles/` (`#161`), `neu_get_oracles/` (`#1153`), `neu_r2_oracles/`
    (`#1560`), `micro_neu_oracles/` (`#161`): Thermal neutrino loss,
    cutoff/validation, Round-2 grid, and `do_neu_for_cell` oracles.
  - `rates_oracles/` (`#161`), `rates_cache_oracles/` (`#1656`),
    `rates_r2_oracles/`, `weak_info_oracles/`: Reaction rate,
    `screen5`/`Chugunov`, `weaklib`/`Suzuki2016`, rate-cache, and
    `eval_weak_reaction_info` oracles.
  - `net_oracles/` (`#161`, `#328`), `net_oracles_516/` (`#516`),
    `net_r2_oracles/` (`#1527`): Nuclear network `net_get` and Round-2 grid
    oracles.
  - `turb_mix_oracles/` (`#155`, `#563`), `turb_tdc_oracles/` (`#321`,
    `#328`), `turb_r2_oracles/` (`#1556`): `set_semiconvection`,
    `set_thermohaline`, `set_TDC`, and wide Round-2 `turb` oracles.
  - `winds_oracles/` (`#159`), `eps_mdot_oracles/` (`#318`, `#328`),
    `overshoot_cb_oracles/`, `diffusion_oracles/` (`#156`),
    `omega_mix_oracles/` (`#158`): Mass-loss, `eps_mdot`, convective overshoot,
    element diffusion, and rotational mixing oracles.

### 3. Stellar Structure (`star`, `binary`, `astero`) Oracles, Initial-State Overlays, & State Taps (`28` directories)

- `star`, `binary`, & `astero` drivers & format oracles (`19`):
  - `star_core_r2_oracles/`, `star_init_r2_oracles/` (`#1590`),
    `star_io_r2_oracles/`, `star_rsp_r2_oracles/` (`#1575`),
    `star_solver_r2_oracles/`, `star_step_r2_oracles/` (`#1574`),
    `star_1177_oracles/` (`#1177`), `rsp_photo_load/` (`#1784`),
    `rsp_step_relax/` (`#1785`, `#1786`),
    `hydro_eqns_oracles/`, `binary_r2_oracles/` (`#1570`),
    `astero_r2_oracles/` (`#1571`): Round-2 and targeted drivers against
    `libstar.a`, `libbinary.a`, and `libastero.a`.
  - `binary_edd_oracle/` (`#1009`), `center_omega_oracle/` (`#1031`),
    `conv_time_scale_oracle/` (`#1030`), `astero_surface_ratios_oracle/`,
    `list_directed_real/` (`#1022`), `star_log_format_oracle/`,
    `rsp_lina_format_oracle/`, `rsp_map_d18_10_oracle/`: Evaluation-order and
    gfortran text/format oracles for `star`, `binary`, `astero`, and `RSP`.
- Initial-state, remesh, & microphysics state overlays/taps (`9`):
  - `zams_1p0_oracle/` (`#360`): `1.0 Msun` ZAMS model-0 `get_zams_model` hex
    oracle.
  - `adjust_mass_oracle/` (`#385`): Standalone `4 Msun` `do_adjust_mass` `h1`
    zone oracle.
  - `relax_154_oracles/` (`#154`): MESA `init.f90` overlay dumping
    `BUILD`/`LOADED`/`FINAL` profiles during `create_initial_model`,
    `make_brown_dwarf`, and pre-MS setups.
  - `rotmix_oracles/` (`#158`): `20M_z2m2_high_rotation` model-2
    `update_rotation_mixing_info` live call fixture (`IN` inputs and `RMX`
    diffusivities).
  - `recycled_omega/` (`#796`): `mesa_omega_tap.patch` (`adjust_mesh.f90`,
    `mesh_adjust.f90`) and `compare_omega_reads.py` for recycled `omega` reads
    in `binary/double_bh`.
  - `eos_ierr_tap/`: `eos_ierr_tap.patch` checking zero `other_eos_results`
    errors in `star/other_physics_hooks`.
  - `sticky_gradr_tap/`: `mesa_sticky_tap.patch` (`turb_info.f90`) recording
    the OpenMP-private `make_gradr_sticky_in_solver_iters` that `set_mlt_vars`
    reads on faces `do1_mlt_2` never set, with tap records for `pisn` and
    `ccsn_IIp`.
  - `rsp_relax_icap_tap/`: `ICAP`/`ICAT` read tap (`apply_tap.py`) for
    `RELAX_ENV`.
  - `interp2d_zonfind_tap/` (`#1255`, `#1270`): `mesa_interp2d_tap.patch`
    measuring runtime `(i, j)` stack-reuse frequencies (`already_zone`,
    `scan_up`, `binsearch`) in `interp_evbicub_db` across module tests and
    `star/test_suite` evolutions (paired with companion standalone hex oracle
    `interp2d_zonfind_oracles/`; no external repo references, kept as runtime
    measurement recipe).

### 4. Asteroseismology, Pulsation (`GYRE` / `ADIPLS`), & Linear Stability (`LINA`) Captures and Oracles (`31` directories)

- `GYRE` & `LINA` (`20`):
  - `gyre_oracles/` (`#170`, Package G0): Standalone `gyre_oracle_driver.f90`
    and instrumented `GYRE` overlays (`taps` + `gcov`/LAPACK reach) across
    MESA `GYRE` calls.
  - `gyre_r2_oracles/` (`#1572`): `GYRE 8.1` Round-2 bit-exact oracle driver.
  - `gyre_g1_vectors/` (`#170` G1), `gyre_g2_vectors/` (`#170` G2),
    `gyre_g4_vectors/` (`#170` G4), `gyre_zgesvx_vectors/`: Numerics-substrate,
    real LAPACK/BLAS, complex LAPACK/BLAS, and `ZGESVX` reference vectors.
  - `gyre_band_oracles/`, `gyre_ext_oracles/`, `gyre_lapack_dsvd_oracles/`
    (`#170`), `gyre_lapack_misc_oracles/`, `gyre_lapack_zeig_oracles/`,
    `gyre_lapack_zsvd_oracles/`, `gyre_minmax_oracle/` (`#1301`),
    `gyre_signed_zero_oracle/` (`#1301`), `gyre_scale_oracles/`,
    `gyre_special_oracles/`, `gyre_tar_oracles/`, `gyre_tidal_oracles/`:
    Targeted `GYRE 8.1` kernel and LAPACK/BLAS reference oracles.
  - `gyre_pulse_data/` (`#170`, Package G3b): `pulse_state_tap.f90`
    (`-Wl,--wrap`) checking `get_gyre_data` inputs plus live call comparators
    (`compare_pulse_live_run.py`, `compare_astero_gyre_run.py`).
  - `lina_dgeev_oracle/` (`#807`): `-Wl,--wrap=dgeev_` (`dgeev_tap_wrap.c`) and
    standalone `replay_dgeev.f90` capturing initial `RSP` linear non-adiabatic
    eigenproblems.
- `ADIPLS`, pulse exports, & astero tracks (`11`):
  - `adipls_oracles/` (`#171`, Package A0): `ADIPLS` `astero_glue_tap.inc`,
    standalone driver, and `crlibm` vs. `libm` reach/mode captures.
  - `adipls_gensr_oracles/`, `adipls_kiner_oracles/`, `adipls_solver_oracles/`:
    Standalone `ADIPLS` `gensr`, `kiner`, and solver-path hex oracles.
  - `adipls_ssm_word7/` (`#171`): Short-summary word-7 unset stack word tap
    (`ssm_write_tap.c`).
  - `adipls_program/`, `adipls_setup_stdout/`, `adipls_text_outputs/`,
    `srdist_redist/` (`#171`): Captured `ADIPLS` standalone program outputs,
    parameter-call stdout, per-case text/SSM captures, and `srdist` mesh
    redistribution outputs.
  - `pulse_export_tap/` (`#491`): `-Wl,--wrap=__pulse_MOD_export_pulse_data`
    dumping `star_info` hex inputs alongside `GYRE`, `FGONG`, and `OSC`
    outputs.
  - `astero_track_tap/` (`#430`): `-Wl,--wrap=__run_star_support_MOD_run1_star`
    preserving per-track `LOGS/history.data` files for `mesa-astero-tracks`.
