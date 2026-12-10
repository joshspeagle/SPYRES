# MESA 26.4.1 GYRE TAR Reference Oracle

Exact reference outputs for GYRE 8.1's traditional-approximation code, from a driver linked against MESA `26.4.1`'s `libgyre.a` and the MESA SDK `x86_64-linux-26.6.1` `crmath` math slot (LAPACK95 `LA_STEVR`, LAPACK 3.12.0 `DSTEVR`/`DSTEBZ`/`DLAEBZ`). The header records the MESA version, compiler and SDK.

| Kind | Content |
| :--- | :--- |
| `E` | `q m k lambda`: `tar_eigen_m::lambda(q, m, k)` for `m = -2..2`, `k = 0..3` (gravity modes) on nine values of `q`, skipping `m*q < -10` |
| `R` | `q lambda`: `tar_fit_t%lambda` (`lambda_r_`) of `gyre/gyre/data/tar/tar_fit.m+1.k+0.h5` |
| `C` | `Re q, Im q, Re lambda, Im lambda`: `lambda_c_` of the same fit |
| `A` | `Re z, Im z, Re atan, Im atan`: CRMATH complex `atan` (`atan_c_dp_`) |

Rossby modes (`k < 0`) and gravity modes at `m*q < -10` are not sampled: with these inputs the reference build aborts with `pure Rossby mode encountered` or does not finish within minutes.

## Recipe

```bash
export MESASDK_ROOT=<MESA SDK 26.6.1>
source $MESASDK_ROOT/bin/mesasdk_init.sh
make -C benchmarks/fortran_mesa/gyre_tar_oracles MESA_DIR=<built MESA 26.4.1> BUILD=<scratch dir> generate
```

The replay test is `crates/spyres-gyre/tests/gyre/tar_oracle.rs`.
