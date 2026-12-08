# MESA 26.4.1 `num` Round-2-A Grid & Unit Parity Hex Oracles

Generates `mesa_26_4_1_num_r2_oracles.tsv` by linking directly against
compiled MESA `26.4.1` `libnum.a`, `libmtx.a`, `libauto_diff.a`, `libmath.a`
(`CRMATH`), `libutils.a`, and `libconst.a` (`-march=x86-64 -mtune=generic
-mfpmath=sse -O2 -ffp-contract=off -fprotect-parens -fno-sign-zero
-fno-range-check -fopenmp`).

Every scalar, array element, derivative slot, single-precision word, and quad
word (`real(qp)`) is serialized in big-endian IEEE-754 hexadecimal (`Z8.8`,
`Z16.16`, or 32-char `Z16.16Z16.16`).

## Scope

- **`ACC_SUM`**: All 20 applicable `accurate_sum` routines (`value`,
  `neumaier_sum`, `+`, `-`, `*`, `/`, `<`, `>`, `=`).
- **`ACC_ADR`**: All 24 applicable `accurate_sum_auto_diff_star_order1`
  routines (`value`, `neumaier_sum`, `+`, `-`, `*`, `/`, `<`, `>`, `=`,
  including `mult_acc_rdp` `#1366`).
- **`SEARCH_QSORT`**: `binary_search_sg`, `mod_qsort::{sortp_string,
  sortp_string_index, sortp_dp}`, and `num_lib::{qsort, qsort_string_index}`.
- **`RANDOM_UTILS`**: `mod_random::r8_uniform_01`, `i4_uniform`, `perm_uniform`,
  `num_lib::{get_dp_uniform_01, get_i4_uniform, get_perm_uniform, linear_interp,
  two_piece_linear_coeffs}`.
- **`QUADRATURE_RK`**: `mod_integrate::{integrator, simp38}`, `num_lib::{
  integrate, rk2, rk4}`, `mod_dopri5::{cdopri, contd5}`, `mod_dop853::contd8`,
  and `mod_rosenbrock::{contro3, contro4}`.
- **`ROOT_SOLOUT`**: `mod_root::{do_safe_root, do_safe_root_with_guess}`,
  `num_lib::{safe_root, safe_root_with_guess, safe_root_with_initial_guess}`,
  `mod_solout_root::{do_solout_root, do_solout_brackets}`, and
  `num_lib::{solout_root, solout_root_with_initial_guess,
  look_for_solout_brackets}`.
- **`ODE_EXPLICIT`**: `mod_dopri5::{hinit, dopcor, do_dopri5}`,
  `mod_dop853::{hinit, dp86co, do_dop853}`, and `num_lib::{dopri5, dop853}`.
- **`ROS_IMPLICIT`**: All 7 `*_coeffs`, `calculate_work_sizes`, `roscor`,
  `do_rodas`, `do_{ros2,rose2,ros3p,ros3pl,rodas3,rodas4,rodasp}`,
  `num_lib::{ros2,rose2,ros3p,ros3pl,rodas3,rodas4,rodasp,isolve}` across
  dense, banded, block-tridiagonal, sparse, implicit mass, and option grids.
- **`DECSOL_GLUE`**: `mod_dc_decsol::{decomr, decomc, decsol_done,
  decsolc_done, estrad, slvrad, slvrod}` across `ijob` 1..15, sparse, and
  block-tridiagonal modes.
- **`NEWTON`**: `get_newton_work_sizes`, `newton_work_sizes`, all 12
  `default_*` routines, `do_newton`, `do_newton_wrapper`, and `newton`.
- **`BOBYQA_NEWUOA_SIMPLEX`**: `bobyqa`, `do_BOBYQA`, `BOBYQB`, `ALTMOV`,
  `PRELIM`, `RESCUE`, `TRSBOX`, `UPDATE`, `mod_newuoa::{NEWUOB, BIGLAG, TRSAPP,
  UPDATE}`, `NM_simplex`, and `simplex_info_str`.

## Regeneration

```bash
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
make -C benchmarks/fortran_mesa/num_r2_oracles MESA_DIR="$MESA_DIR" all generate clean
```
