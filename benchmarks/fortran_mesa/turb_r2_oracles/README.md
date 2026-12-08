# MESA 26.4.1 Wide `turb` Round-2 IEEE-754 Hex Oracles (`#1556`)

This directory generates bit-exact IEEE-754 `Z16.16` hex reference vectors
against compiled MESA 26.4.1 (`libturb.a` + `libauto_diff.a` + `CRMATH`)
covering every option, regime, helper, and IEEE edge value across:

- `turb`: `set_MLT`, `set_TDC`, `set_semiconvection`, `set_thermohaline`
- `mlt`: `calc_MLT` (all 6 options, radiative/convective, optically thin/thick,
  `max_conv_vel` cap, early exits, `DualOrder1<33>` partials, edge inputs)
- `semiconvection`: `calc_semiconvection` (both Langer85 options, `alpha` cap,
  `D <= 0`, `NaN` pass-through, `DualOrder1<33>` partials, edge inputs)
- `thermohaline`: `get_D_thermohaline` (Kippenhahn, TGS11, BGS13 across
  `r_th >= 1`, `0.5 <= r_th < 1`, `r_th < 0.5` NR + fallback, `r_th <= 0`,
  `XH1 > 0` / `XH1 = 0`, driving species, edge inputs)
- `tdc` and `tdc_support`: `get_TDC_solution`, `bracket_plus_Newton_search`,
  `set_Y`, `safe_tanh`, `convert`, `unconvert`, `eval_xis` (with and without
  the enthalpy flux limiter across all 3 piecewise regions), `eval_Af`
  (`J2 > 0`, `J2 == 0`, `J2 < 0` phase branches), `compute_Q`,
  `Q_bisection_search`, `dQdZ_bisection_search`, `Af_bisection_search`

## Regenerating

```bash
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
make -C benchmarks/fortran_mesa/turb_r2_oracles MESA_DIR="$MESA_DIR" all generate clean
```
