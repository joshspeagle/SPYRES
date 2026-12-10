# MESA 26.4.1 GYRE Tidal-Coefficient Reference Oracle

Exact reference outputs for GYRE 8.1's `tidal_coeff_m` and for the `REAL(16)` intrinsics its quad-precision quadrature calls, from a driver linked against MESA `26.4.1`'s `libgyre.a` and the MESA SDK `x86_64-linux-26.6.1` `crmath` math slot. `REAL(16)` `cos`, `sin`, `atan2` and `sqrt` compile to libquadmath `cosq`, `sinq`, `atan2q` and `sqrtq` of the SDK (GCC 15.2.0); the driver passes their arguments through `VOLATILE` copies so that gfortran cannot fold them at compile time. The header records the MESA version, compiler and SDK.

| Kind | Content |
| :--- | :--- |
| `Q` | `x cos(x) sin(x) sqrt(abs(x))` in `REAL(16)` (`Z32.32`): tabulated arguments of both signs and their thirds, up to `1e300` (the multi-precision argument reduction), and quadrature abscissae |
| `A` | `y x atan2(y, x)` in `REAL(16)`: the four quadrants, the axes and ratios beyond `2**120` |
| `X` | `e n m k hansen_X hansen_X_RQ` for `e = 0, 0.05, 0.3, 0.55, 0.8`, `n = -5..-3`, `m = -2..2`, `k = -2..3` |
| `T` | `units e l m k` then `tidal_cbar`, `tidal_Gbar_1`..`4`, `tidal_Gbar_E`, `tidal_Phi_T` and `tidal_dPhi_T` at `x = 0.7`, for `Omega_orb_units = NONE`, `CRITICAL` and `HZ` on an `evol_model_t` with `M_star = 2e33` and `R_star = 7e10` |

The driver runs with `OMP_NUM_THREADS=1`: `orbit_quad_RQ` sums its update loop under an OpenMP reduction, whose order, and so the last bits, depend on the thread count.

## Recipe

```bash
export MESASDK_ROOT=<MESA SDK 26.6.1>
source $MESASDK_ROOT/bin/mesasdk_init.sh
make -C benchmarks/fortran_mesa/gyre_tidal_oracles MESA_DIR=<built MESA 26.4.1> BUILD=<scratch dir> generate
```

The replay test is `crates/spyres-gyre/tests/gyre/tidal_oracle.rs`.
