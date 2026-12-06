# MESA 26.4.1 EOS Parity `#1161` Hex Oracle Generator

This directory contains the standalone Fortran oracle driver (`gen_eos_parity_1161_oracles.f90`), build recipe (`Makefile`), and committed IEEE-754 reference table (`mesa_26_4_1_eos_parity_1161_oracles.tsv`) linked directly against compiled upstream Fortran MESA release `26.4.1` (`r26.4.1`, commit `c8c202662922a22b3efefa824473ad615c623afd`, `libeos.a` and dependencies).

## Regenerating

With `MESASDK_ROOT` initialized (`source "$MESASDK_ROOT/bin/mesasdk_init.sh"`) and `MESA_DIR` pointing to a built MESA `26.4.1` checkout:

```bash
make -C benchmarks/fortran_mesa/eos_parity_1161_oracles MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk generate clean
```

Fatal `mesa_error` / synthetic load probes can also be run individually via `--probe <tag>` (`get1_x_nan`, `get1_res_x_nan`, `get1_res_z_nan`, `get1_xs0_nz`, `get1_nzs_2`, `check_xeos_nan`).

## Coverage (`#1161`)

1. **`eoscms_eval::include_radiation` (`pow4(T)`)**: Exact `math_lib::pow4(3.33e7)` vs `(t*t)*(t*t)` and full 26-channel `get_CMS_for_eosdt` vectors (`include_radiation = .false.` and `.true.`) at `(rho = 10, T = 3.33e7)` and `(rho = 1, T = 3.33e7)`.
2. **`eosdt_load_tables::Get_eosDT_Table_Filenames::setstr`**: Edge formatting across `[0.095, 0.09999] -> "0*"`, `[0.995, 0.99999] -> "**"`, `-0.005 -> "00"`, and `< -0.005 -> "0*"`.
3. **`Locate_logQ`, `Locate_logT`, and CMS `locate_logT` / `locate_logRho`**: Extreme/overflow/non-finite (`1e19`, `-1e19`, `+Inf`, `-Inf`, `NaN`) handling (`ierr = -1, idx = 1` for DT tables; index clamp `1` for CMS).
4. **HELM / `ion_offset` / `eosPT` / `d_dxa` (`2` vs `26` channels)**:
   - `do_convert_helm_results` leaving `i_phase..i_frac_ideal` untouched (sentinel `-99.0` preserved in `i_frac_HELM`), vs `get_helm_for_eosdt` setting `i_frac_HELM = 1.0`.
   - `ion_offset::compute_ion_offset` returning `NaN` (`0xFFF8000000000000`) when `norm == 0` with active `1 <= Z <= 28` species, vs `0.0` when all species have `Z` outside `1..=28` (`neut`).
   - `eosPT_get` and `Get_eosPT_Results` clamping `X/Z < tiny_fuzz -> 0.0`, clamping `1.0 < X <= 1.0001 -> 1.0`, and rejecting `X > 1.0001` and `NaN`, contrasted with unclamped `eosDT_get` at `Z = 5e-7`.
   - Internal 26-channel `d_dxa(1:26, :)` (`get1_for_eosdt`, `get_helm_for_eosdt`, `get_CMS_for_eosdt`, `Get_PC_Results`, `Get_Skye_EOS_Results`, `get_ideal_eos_results`) vs public `eosDT_get` 2-channel slice (`num_eos_d_dxa_results = 2`).
