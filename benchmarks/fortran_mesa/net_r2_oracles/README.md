# MESA 26.4.1 `net` Phase B Round 2-A Grid Reference Oracles (`#1527`)

Generates `mesa_26_4_1_net_r2_oracles.tsv` by linking directly against
compiled MESA `26.4.1` (`r26.4.1`, commit `c8c202662922a22b3efefa824473ad615c623afd`)
`libnet.a` and dependencies using `CRMATH` (`-march=x86-64 -mtune=generic -mfpmath=sse
-O2 -fopenmp -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check`).

Every floating-point field is recorded as exact 64-bit IEEE-754 big-endian
hexadecimal (`Z16.16`). Scratch data symlinks and `MESA_CACHES_DIR` are kept
strictly under `build/` with `MESA_TEMP_CACHES_DISABLE=1`, never writing into
`$MESA_DIR/data`.

## Phase Separation

Because MESA's `add_isos_and_reactions` mutates global
`rates_def::reverse_reaction_id(:)` for the remainder of a Fortran process
(`net/private/net_initialize.f90:789-931`), `gen_net_r2_oracles.f90` runs all
clean Phase-1 nets (no `add_isos_and_reactions`) before all Phase-2 mutating
nets (`h_burn.net`, `mesa_28.net`, `mesa_45.net`, custom `scratch_range`, and
dynamic REACLIB triple reactions).

## Sections

- **`UTIL`**: `isoB`, `eval_neutrino_Q`, `neutrino_Q`, `clean1`, `clean_up_fractions`, `do_clean1`, `do_clean_up_fractions` (including `-0.0`, `+Inf`, `±qNaN`, `1e-300`, negative edges), and `check_balance` (`basic.net`).
- **`INIT`**: clean Phase-1 standard nets, dynamic handle builder (`net_start_def`, `net_add/remove_*`, `net_set_*`, `do_net_set_*`, `get_*_table`, `ttab`/`logttab`), and Phase-2 `add_isos_and_reactions` nets (`h_burn.net`, `mesa_28.net`, `scratch_range`).
- **`SCREEN`**: `make_screening_tables`, `screen_net` (`extended`, `salpeter`, `chugunov`, `other`, `logTcut` cosine ramp, `sagb_NeNa_MgAl.net`/`co_burn_extras.net`/`pp_extras.net`/`mesa_28.net` combo branches and tiny-raw floors, and custom neutral/proton/charged triple screening). `no_screening` is omitted from the Fortran grid due to upstream `rates/private/screen.f90:55` returning before `sc% logT` is initialized (`[Deferred bug]`), and is tested directly in `net_r2_oracles.rs`.
- **`WEAK`**: `eval_ni56_ec_rate`, `eval_co56_ec_rate`, `eval1_weak_rate` (`do_ecapture=.true.` omitted on `ne20->f20`/`mg24->na24` per `#894` uninitialized `cc_info` upstream), and `get_weaklib_rates`.
- **`DERIVS`**: `set_molar_abundances` edges (`0`, `-0`, `<0`, `1e-300`, `+Inf`, `±qNaN`), wide thermodynamic/composition grids across clean (`cno_extras_o18_to_mg26_plus_fe56.net`, `co_burn_extras.net`, `sagb_NeNa_MgAl.net`) and Phase-2 (`h_burn.net`, `mesa_45.net`) nets covering `net_get_with_Qs`, `net_get_rates_only`, `net_get_symbolic_d_dxdt_dx`, direct `get_derivs`, `do_in_out`, and `do_in_out_neu`.
- **`APPROX21`**: `approx21.net`, `approx21_plus_co56.net`, `approx21_cr60_plus_co56.net`, `get_Qs_rfe56ec`, `net_get_with_Qs`, `approx21_dydt`, `approx21_dfdy`, `approx21_dfdT_dfdRho`, `approx21_eval_PPII_fraction`, `get_approx21_eps_info`, `approx21_d_epsneu_dy`, `approx21_weak_rates`, `approx21_pa_pg_fractions` edge, `approx21_special_reactions` beta-cap edge, `net_get_rates_only`, and `net_get_symbolic_d_dxdt_dx`.
- **`STEPPER`**: `net_pzextr` (`iest = 1..7`, `-0.0` edge), `simpr`, `stifbs`, and `netint` on both diagonal 2x2 (`lin2`) and coupled LU-pivoted 3x3 (`c3`) linear ODEs. `burn_1_zone*` (`net_burn*`) remain excluded under `#740` (`spyres-mtx` `my_getf2`/`my_getrs1` parity) and `spyres-eos` base dependency.

## Regeneration

```bash
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
make -C benchmarks/fortran_mesa/net_r2_oracles MESA_DIR="$MESA_DIR" DIAG_OUT= all generate clean
```
