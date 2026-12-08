# MESA 26.4.1 EOS Oracle Driver Reach Summary

Generated from gcov instrumentation (`gcov -b --json-format`) of the `#1505`
MESA 26.4.1 oracle driver (`gen_eos_parity_1505_oracles.f90`, compiled against
MESA r26.4.1 built with `-O0 --coverage`) intersected with the `59/106`
completed cases (`status = "ok"`) of the MESA 26.4.1 `star/test_suite` gcov
census (`240` catalogued `eos` routines).

Coverage runs measure branch and line reach only; bit-exact IEEE-754 reference
vectors in `mesa_26_4_1_eos_parity_1505_oracles.tsv` (`1,442` data rows) come
from MESA 26.4.1 compiled with its standard production flags (`-O2`) and match
the `-O0 --coverage` TSV output byte-for-byte.

## Summary of Promoted `kernel_reference_vectors` Files

All `36` routines across the `5` files promoted to `kernel_reference_vectors`
in `benchmarks/dashboard/port_manifest/eos.toml` (`35` tested directly in
`crates/spyres-eos/tests/eos/parity_1505_oracles.rs` plus
`ocp_liquid_screening_free_energy_correction` tested directly in
`crates/spyres-eos/tests/eos/parity_1254_oracles.rs` and exercised through
`nonideal_corrections` in `parity_1505_oracles.rs`) achieve `100%` line reach
in the oracle driver and `0` uncovered census lines (`uncovered = []`) across
all `59` completed census cases:

| File | Driver Lines | Driver Branches | Census Cases | Census Hit Lines | Uncovered Case Lines |
|---|---:|---:|---:|---:|---:|
| `eos/other/other_eos.f90` | 18/18 | 14/18 | 0/59 | 0 | 0 |
| `eos/private/eos_blend.f90` | 67/67 | 53/54 | 58/59 | 66 | 0 |
| `eos/private/eosdt_support.f90` | 85/85 | 8/8 | 58/59 | 82 | 0 |
| `eos/private/helm_polynomials.f90` | 66/66 | 0/0 | 35/59 | 66 | 0 |
| `eos/private/skye_coulomb_liquid.f90` | 49/49 | 6/6 | 33/59 | 46 | 0 |

## Per-Routine Reach and Oracle Keys for Promoted Files

### `eos/other/other_eos.f90`

Default `other_eos` hooks are disabled across the `59` standard census cases
(`0` census hits); all executable lines in all `3` routines are covered by the
driver. Uncovered compiler branches (`4/18`) in `null_other_eos_component` come
from Fortran array-descriptor checks on `d_dxa_const_TRho = 0`.

| Routine | Driver Lines | Driver Branches | Census Cases | Census Lines | Uncovered | Oracle Row Keys |
|---|---:|---:|---:|---:|---:|---|
| `null_other_eos_component` | 10/10 | 14/18 | 0 | 0 | 0 | `OTHER_CTRL/null_comp/{ch01..ch26,dxa_s1..dxa_s7}` |
| `null_other_eos_frac` | 5/5 | 0/0 | 0 | 0 | 0 | `OTHER_CTRL/null_frac/frac` |
| `null_other_eos_results` | 3/3 | 0/0 | 0 | 0 | 0 | `OTHER_CTRL/null_results/{ch01..ch26,dxa_s1..dxa_s7}` |

### `eos/private/eos_blend.f90`

`58/59` census cases execute `eos_blend`; every census-hit line is covered by the
driver (`0` uncovered). The single untaken compiler branch in `quadrant` (`11/12`)
is the infeasible false edge on line 43 (`p(1) < 0 .and. p(2) < 0`) for finite
inputs after line 41 has handled `p(1) < 0 .and. p(2) >= 0`.

| Routine | Driver Lines | Driver Branches | Census Cases | Census Lines | Uncovered | Oracle Row Keys |
|---|---:|---:|---:|---:|---:|---|
| `is_contained` | 9/9 | 8/8 | 58 | 9 | 0 | `EOS_BLEND/{ccw_1..9,cw_1..9,tri_ccw_0,tri_cw_0,skye_1..4,obl_1..2}/contained` |
| `min_distance_from_point_to_line_segment` | 19/19 | 4/4 | 58 | 19 | 0 | `EOS_BLEND/{ccw_1..9,skye_1..4,obl_1..2}/dist_cont` |
| `min_distance_to_polygon` | 14/14 | 8/8 | 58 | 14 | 0 | `EOS_BLEND/{ccw_1..9,skye_1..4,obl_1..2}/dist_cont` |
| `quadrant` | 6/6 | 11/12 | 58 | 6 | 0 | `EOS_BLEND/{ccw_1..9,cw_1..9,tri_ccw_0,tri_cw_0}/contained` |
| `winding_number` | 19/19 | 22/22 | 58 | 18 | 0 | `EOS_BLEND/{ccw_1..9,cw_1..9,tri_ccw_0,tri_cw_0,skye_1..4,obl_1..2}/contained` |

### `eos/private/eosdt_support.f90`

| Routine | Driver Lines | Driver Branches | Census Cases | Census Lines | Uncovered | Oracle Row Keys |
|---|---:|---:|---:|---:|---:|---|
| `Do_Blend` | 30/30 | 8/8 | 43 | 27 | 0 | `EOS_BLEND/do_blend_quintic/{ch01..ch26,dxa_s1..7_c01..25}`, `EOS_BLEND/do_blend_linear/{ch01..ch26,dxa_s1..7_c01..25}` |
| `Do_EoS_Interpolations` | 55/55 | 0/0 | 58 | 55 | 0 | `DT_INTERP/do_eos_interp/{ch1_3,dfdx_dy_1}` |

### `eos/private/helm_polynomials.f90`

All `22` branchless functions (`psi0`, `psi1`, `psi2`, `dpsi0`, `dpsi1`, `dpsi2`,
`ddpsi0`, `ddpsi1`, `ddpsi2`, `dddpsi0`, `dddpsi1`, `dddpsi2`, `h5`, `xpsi0`,
`xpsi1`, `xdpsi0`, `xdpsi1`, `xddpsi0`, `xddpsi1`, `xdddpsi0`, `xdddpsi1`, `h3`)
have `3/3` driver lines, `0/0` branches, `35/59` census cases, `3` census lines
each, and `0` uncovered census lines.

- Scalar basis keys (`1505` TSV): `HELM_POLY/{z_0,z_neg0,z_0p37,z_1,z_nan,z_pinf}/{psi0_2,dpsi0_2,ddpsi0_2,dddpsi0_2,xpsi01_xd0,xd1_xdd01,xddd01}`
- Tensor keys (`1505` TSV): `HELM_POLY/tensor_h5_h3/h5_h3`

### `eos/private/skye_coulomb_liquid.f90`

| Routine | Driver Lines | Driver Branches | Census Cases | Census Lines | Uncovered | Oracle Row Keys |
|---|---:|---:|---:|---:|---:|---|
| `classical_ocp_liquid_free_energy` | 5/5 | 0/0 | 33 | 5 | 0 | `SKYE_LIQ/classical_ocp/f_{d1,d2,d3a,d3b}` |
| `liquid_mixing_rule_correction` | 23/23 | 6/6 | 33 | 20 | 0 | `SKYE_LIQ/{mix_co,mix_tiny_rs,mix_z0,mix_d1_c12,mix_case_con,mix_case_he_co}/f_{d1,d2,d3a,d3b}` |
| `ocp_liquid_screening_free_energy_correction` | 17/17 | 0/0 | 33 | 17 | 0 | `SKYE_NEG/{ocp_liq_c12,ocp_liq_ge_tiny}/f_{d1,d2,d3a,d3b}` (`1254` TSV) |
| `quantum_ocp_liquid_free_energy_correction` | 4/4 | 0/0 | 33 | 4 | 0 | `SKYE_LIQ/quantum_ocp/f_{d1,d2,d3a,d3b}` |

## Remaining Non-Promoted `eos` Files

The remaining `eos` files stay `partial` or `ported_unchecked` because either
they are not yet bit-identical against MESA, they leave uncovered census lines or
branch paths in the `59`-case run, or remaining `106`-case census files have
not finished:

| File | Driver Lines | Driver Branches | Census Cases | Census Lines | Uncovered |
|---|---:|---:|---:|---:|---:|
| `eos/private/create_EXCOR7_table.f90` | 0/202 | 0/12 | 0 | 0 | 0 |
| `eos/private/create_FSCRliq8_table.f90` | 144/159 | 8/12 | 0 | 0 | 0 |
| `eos/private/eos_ctrls_io.f90` | 249/300 | 43/80 | 59 | 138 | 19 |
| `eos/private/eos_helm_eval.f90` | 137/139 | 50/70 | 7 | 124 | 0 |
| `eos/private/eos_initialize.f90` | 19/21 | 10/24 | 59 | 19 | 0 |
| `eos/private/eoscms_eval.f90` | 319/358 | 183/273 | 0 | 0 | 0 |
| `eos/private/eosde_eval.f90` | 0/38 | 0/16 | 18 | 37 | 37 |
| `eos/private/eosdt_eval.f90` | 636/959 | 448/739 | 59 | 679 | 90 |
| `eos/private/eosdt_load_tables.f90` | 211/316 | 161/280 | 58 | 231 | 20 |
| `eos/private/eospc_eval.f90` | 153/191 | 65/88 | 1 | 19 | 0 |
| `eos/private/eospt_eval.f90` | 127/149 | 74/152 | 2 | 108 | 0 |
| `eos/private/gauss_fermi.f90` | 106/106 | 12/12 | 0 | 0 | 0 |
| `eos/private/helm.f90` | 73/122 | 36/44 | 7 | 75 | 2 |
| `eos/private/helm_alloc.f90` | 227/274 | 92/170 | 59 | 258 | 31 |
| `eos/private/helm_coulomb2.dek` | 159/231 | 7/12 | 7 | 210 | 67 |
| `eos/private/helm_declare_local_variables.dek` | 208/208 | 14/14 | 7 | 208 | 0 |
| `eos/private/helm_electron_positron.dek` | 313/315 | 2/4 | 7 | 313 | 0 |
| `eos/private/helm_gammas.dek` | 144/152 | 4/8 | 7 | 144 | 0 |
| `eos/private/helm_ideal_ions.dek` | 83/119 | 1/2 | 7 | 83 | 0 |
| `eos/private/helm_initialize_local_variables.dek` | 456/456 | 2/2 | 7 | 456 | 0 |
| `eos/private/helm_radiation.dek` | 45/45 | 0/0 | 7 | 45 | 0 |
| `eos/private/helm_store_results.dek` | 393/393 | 0/0 | 7 | 393 | 0 |
| `eos/private/helm_sum_totals.dek` | 91/91 | 2/2 | 7 | 91 | 0 |
| `eos/private/ideal.f90` | 56/56 | 32/36 | 6 | 51 | 0 |
| `eos/private/ion_offset.f90` | 15/15 | 11/12 | 33 | 15 | 0 |
| `eos/private/pc_eos.f90` | 1348/1498 | 233/286 | 0 | 0 | 0 |
| `eos/private/pc_support.f90` | 368/475 | 216/366 | 0 | 0 | 0 |
| `eos/private/skye.f90` | 99/125 | 46/68 | 57 | 99 | 0 |
| `eos/private/skye_coulomb.f90` | 137/138 | 36/46 | 33 | 138 | 1 |
| `eos/private/skye_coulomb_solid.f90` | 89/92 | 29/34 | 33 | 83 | 1 |
| `eos/private/skye_ideal.f90` | 328/328 | 4/4 | 33 | 328 | 0 |
| `eos/private/skye_thermodynamics.f90` | 91/92 | 3/6 | 33 | 92 | 1 |
| `eos/public/eos_def.f90` | 126/133 | 58/70 | 59 | 119 | 0 |
| `eos/public/eos_lib.f90` | 127/210 | 162/438 | 59 | 92 | 26 |
