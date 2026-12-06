# MESA 26.4.1 kap Parity `#1250` Hex Oracle Generator

This directory contains the standalone Fortran oracle driver (`gen_kap_parity_1250_oracles.f90`), build recipe (`Makefile`), and committed IEEE-754 reference table (`mesa_26_4_1_kap_parity_1250_oracles.tsv`) linked directly against compiled upstream Fortran MESA release `26.4.1` (`r26.4.1`, commit `c8c202662922a22b3efefa824473ad615c623afd`, `libkap.a` and dependencies).

## Regenerating

With `MESASDK_ROOT` initialized (`source "$MESASDK_ROOT/bin/mesasdk_init.sh"`) and `MESA_DIR` pointing to a built MESA `26.4.1` checkout:

```bash
make -C benchmarks/fortran_mesa/kap_parity_1250_oracles MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk clean compile generate clean
```

Fatal `mesa_error` / OOB / `int(NaN)` probes (`DECISIONS #43`) can be run individually via `--probe <tag>` (`co_dxc_pinf`, `kapcn_logr_nan`, `eval_logrho_nan`).

## Coverage (`#1250`, `#700`-`#704`, `#1163`, `#1164`, `#1215`, `DECISIONS #108`)

1. `kap_def::get_output_string`: exact outputs and error codes across `[0, 1]`, `-0.0`, `<0`, `>1`, `±Inf`, and `NaN` (`ierr=0`, 3 blank bytes `'   '`).
2. `kap_eval_support::{locate_logR, locate_logT}`: `< 1e-7` top snap, OOB, `NaN`/`±Inf`, and `maxsd`/`minsd` operand order (`log_min_in`, `log_max_in`, `logs(1)`, `logs(n)`).
3. `condint::do_electron_conduction` & `kap_lib::kap_get_elect_cond_opacity`: Potekhin finite/clipped/negative/`NaN` `zbar`, Blouin active & Potekhin fallback.
4. `kap_eval::Compton_Opacity` & `kap_lib::kap_get_compton_opacity`: finite and `NaN` propagation.
5. `kap_eval_fixed::Get1_kap_fixed_metal_Results` & `kap_eval_co::Get1_kap_CO_Results`: linear/cubic X & Z, high-R clipping, `X = NaN` largest-X table path, negative/`NaN` `dXC`/`dXO` `maxsd(x, 0.0)`, `dXC+dXO > dXCO_max`, midline/triangle/quad CO interpolation.
6. `kapcn::kapCN_get` & `kap_aesopus::AESOPUS_get`: `Z = NaN` (`maxsd(minsd(Z, hi), lo)`), `fC`/`X = NaN`/`+Inf`, `Zbase = 0` (`XC = 0` and `XC > 0`), AESOPUS `Z` clip, `XC = 0`, `XO = 0`, `Zbase = NaN`.
7. `kap_eval::{get_kap_Results, get_kap_Results_blend_T, combine_rad_with_conduction}` & `kap_lib::kap_get_radiative_opacity`: `maxsd`/`minsd` blend boundaries, Type 2 `is_bad(dXC)` `ierr=-1`, `get_kap_Results` `NaN` propagation (`#1215`), `combine_rad_with_conduction` `is_bad(kap)` `ierr=-1`, and `OP_a09_nans_removed_by_hand` Compton blend bounds (`load_kap.o:0x6344`).
