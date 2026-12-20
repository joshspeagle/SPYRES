# GYRE MAX/MIN Call-Site Rows (`#1455`)

`gen_gyre_site_oracles.f90` runs the pristine MESA `26.4.1` GYRE build on the `ms.gyre` model of `../gyre_r2_oracles/fixtures/` with NaN values injected, so that the two operand orders of a `MAX` or `MIN` give different results, and writes the exact output bits to `crates/spyres-gyre/tests/data/mesa_26_4_1_gyre_site_rows.tsv`. `crates/spyres-gyre/tests/gyre/site_oracle.rs` rebuilds every row with the port and compares it as text.

| Section | Rows | Site |
| :-- | --: | :-- |
| `DELTA` | 4 | `Delta_p`, and `MAX(As/c_1, 0)` in `Delta_g` (`evol_model_m`), with a NaN `N2` and/or `Gamma_1` at point 40 |
| `FREQ_SCALE` | 4 | `UPPER_DELTA` and `LOWER_DELTA` (`freq_context_m`): `MAX`/`MIN` of a NaN `Delta_p` and a finite `Delta_g` |
| `SNAP` | 7 | `MAX(dx_snap, EPSILON)` of `init_mesa_model` (`mesa_file_m`) for NaN, signed-zero, negative and small `dx_snap`, on a model whose first point and second pair lie closer than `EPSILON` |
| `EPS_FILE` | 12 | `MIN(MAX(omega, omega_min), omega_max)` of the `FILE` (`WOLF`) epsilon partials (`context_m`) for NaN, infinite, signed-zero, tiny and huge `omega` |
| `RESTRICT_MODE`, `RESTRICT_END` | 6, 2 | `get_modes` with `restrict_roots` on two `FILE` scans (`fixtures/`) |
| `XREF_MODE`, `XREF_END` | 24, 6 | `MIN(MAX(x_ref, pt_i%x), pt_o%x)` of `wave_t` (`wave_m`): `j_ref` of every mode for NaN, signed-zero and interior `x_ref` (a NaN `x_ref` gives `j_ref = 1`; the reversed order would give `n`) |

Reversing the operand order at the `Delta_g`, `UPPER_DELTA`, `LOWER_DELTA`, `dx_snap`, `FILE`-clamp or `x_ref` site in the Rust port makes the test fail. The order of the `restrict_roots` `MINVAL`/`MAXVAL` (`gyre_mesa_m.fypp:324-331`) cannot be observed: the reductions skip NaN, and the scan is sorted and made unique first (`unique_indices` keeps one of `+0` and `-0`), so either order gives the same extremes. The restricted-search rows therefore use NaN-free scans.

```bash
export MESASDK_ROOT=/path/to/mesasdk          # x86_64-linux-26.6.1
source $MESASDK_ROOT/bin/mesasdk_init.sh
cd benchmarks/fortran_mesa/gyre_site_oracles
make MESA_DIR=/path/to/mesa-26.04.1 generate
```
