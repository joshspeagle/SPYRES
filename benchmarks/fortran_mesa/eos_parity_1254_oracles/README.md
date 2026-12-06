# MESA 26.4.1 EOS `#1254` Parity Hex Oracles

Generates `mesa_26_4_1_eos_parity_1254_oracles.tsv` by linking directly against
compiled MESA `26.4.1` `libeos.a`, `libmath.a` (`CRMATH`), `libauto_diff.a`, and
dependencies (`-march=x86-64 -mtune=generic -mfpmath=sse -O2 -ffp-contract=off
-fprotect-parens -fno-sign-zero -fno-range-check -fopenmp`).

Every scalar and derivative value is recorded as exact 64-bit IEEE-754
big-endian hexadecimal (`Z16.16`).

## Scope

- **`PREZ`**: `math_def::pre_z(iz)` precomputed `Z` powers (`1..=1000` check support).
- **`CORMIX`** (`#886`): `pc_eos::CORMIX` AD-to-AD `pow(GAMImean, P3)` / `pow(1 + GQ, R)` across C/O, H/He, pure C12, `GAME = 1d-12 / 500.0`, `rs = -0.0`.
- **`#1160` (`DECISIONS #108` `maxsd`/`minsd`/`cvttsd2si`)**: `Get_Skye_alfa`, `Get_Skye_alfa_simple`, `Get_HELM_alfa`, `Get_FreeEOS_alfa`, `Get_PC_alfa`, `Get_CMS_alfa`, `helmeos2` / `HelmTable::cell`, `Locate_logQ`, `Locate_logT`, `locate_logRho`, `locate_logT`, `get_EXCOR7`, `FERMI10`, `ocp_solid_screening_free_energy_correction`, `solid_mixing_rule_correction`, `nonideal_corrections`, `pack_for_export`.
- **Unary negation order (`#1254`)**: `-((A * B) / C)` vs `-(A) * B / C` across `compute_F_rad`, `ocp_liquid_screening_free_energy_correction`, `FITION9`, `FSCRliq8`, `FSCRsol8`, `EXCOR7`, `ELECT11b`, `SOMMERF`, `BLIN9b`, `FHARM12`.
- **`#1162`**: `eos_gamma_DE_get` (`rho<=0` / `energy<=0` / `log10E` / `inout`), `ELECT11b`, `SOMMERF`, `FERINV7` (`inout f`), `CHEMFIT`, `BLIN9b` (`inout chi`), `HLfit12` (`inout eta`), `FHARM12`.
- **Callable `eos_lib` helpers (`#1254`)**: `Radiation_Pressure`, `Radiation_Energy`, `eos_gamma_DP_get_ET`, `eos_gamma_DE_get_PT`, `eos_gamma_DT_get_P_energy`, `eos_gamma_PRho_get_T_energy`, `eos_gamma_PT_get_rho_energy`, `eos_gamma_PT_get`, `eos_gamma_DT_get`, `eos_get_helm_results` / `Get_HELM_Results`, `eosDT_get_component` / `Test_one_eosDT_component`, `get_PT_args`, and `get_ideal_alfa` sentinel check.
- **Uninitialised-read diagnostic rows (`DECISIONS #43`, NOT reference values)**: `REC ALFA {skye_lr_nan,skye_lt_nan} skye_simple` (`eos/private/skye.f90:148-166`, `#1272`) and `REC IDEAL_ALFA/*` (`eos/private/ideal.f90:34-48`, `#1273`) capture MESA `26.4.1` uninitialized local/return state and are rejected with explicit errors by SPYRES rather than compared as reference outputs.

## Regeneration

```bash
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
make -C benchmarks/fortran_mesa/eos_parity_1254_oracles MESA_DIR="$MESA_DIR" all generate clean
```
