# MESA 26.4.1 EOS `#1505` Round-1 Parity Hex Oracles

Generates `mesa_26_4_1_eos_parity_1505_oracles.tsv` by linking directly against
compiled MESA `26.4.1` `libeos.a`, `libmath.a` (`CRMATH`), `libauto_diff.a`, and
dependencies (`-march=x86-64 -mtune=generic -mfpmath=sse -O2 -ffp-contract=off
-fprotect-parens -fno-sign-zero -fno-range-check -fopenmp`).

Every scalar and derivative value is recorded as exact 64-bit IEEE-754
big-endian hexadecimal (`Z16.16`).

## Scope

- **`HELM_POLY` / `HELM_EVAL`**: All 22 `helm_polynomials` basis/tensor functions, `setup_td_deltas`, `helmeos2aux`, `Get_HELMEOS_Results`, `get_helm_for_eosdt`, `eos_get_helm_results`, and `eos_convert_helm_results`.
- **`GAUSS_FERMI`**: `dfermi` and `eos_fermi_dirac_integral` (exercising `fdfunc1`, `fdfunc2`, `dqleg020`, `dqlag020` across non-degenerate, transition `eta1 <= 50` and `eta1 > 50`, and relativistic regimes).
- **`IDEAL` / `EOS_BLEND`**: `get_ideal_eos_results`, `get_ideal_for_eosdt`, `get_ideal_alfa` (records deferred `#1273` explicit-rejection checks), `is_contained`, `min_distance_to_polygon` (unit square, triangles, `Get_Skye_alfa` slanted bounds, oblique polygons), and `Do_Blend` (including full 26x7 `d_dxa`).
- **`CMS`**: `Get_CMS_alfa` across all 5 branches per axis, `eval_eosCMS_fixed_X`, `include_radiation`, `get_CMS_for_eosdt`, and `eosDT_get` with `use_CMS = .true.`.
- **`PC`**: `MELANGE9`, `EOSFI8`, `ANHARM8`, `BLIN9`/`BLIN9a`/`BLIN9c`, `ELECT11`/`ELECT11a`/`SOMMERF`, `CHEMFIT`, `pc_support::{get_FITION9, get_FSCRliq8, get_EXCOR7}`, `Get_PC_alfa` (`PC_use_Gamma_limit_instead_of_T` true/false), `Get_PC_Results`, `get_PC_for_eosdt`, and `eosDT_get` with `use_PC = .true.`.
- **`SKYE`**: `skye_coulomb_liquid`, `skye_coulomb_solid`, `skye_coulomb::nonideal_corrections`, `skye_ideal`, `skye_thermodynamics`, `Get_Skye_EOS_Results`, and `get_Skye_for_eosdt`.
- **`EOSDT` / `EOSPT` / `INVERSE` / `OTHER`**: `Get_eosDT_Results`, `Test_one_eosDT_component`, `get_level0_for_eosdt`, `get_other_for_eosdt`, `Get1_eosdt_*`, `Get_FreeEOS_alfa`, `get_opal_scvh_alfa_and_partials`, `Get_eosDT_Table_Filenames`, `Do_EoS_Interpolations`, `eosDT_get_T`, `eosDT_get_Rho`, `do_safe_get_Rho_T`, `Get_eosPT_Results`, `Get_PT_Results_using_DT`, `eosPT_get`, `eosPT_get_T`, `eosPT_eval::{get_T, get_Pgas, do_safe_get_Pgas_T}`, `other_eos::null_other_eos_*`, `num_eos_files_loaded`, and `eos_{get,set}_control_namelist`.

## Regeneration

```bash
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
make -C benchmarks/fortran_mesa/eos_parity_1505_oracles MESA_DIR="$MESA_DIR" all generate clean
```
