

## nrk and nrkm det rows

`nrksw` calls `nrk` and `nrkm` on `y'' = -ak y` with `y(0) = a1` and `y(xe) = cr` over 4 to 6 points, with the left boundary row scaled by `bsc` so the first inversion's `err` is not exactly 1 (otherwise `log10(err)` is 0 and the site at `nrk.d.f:258` / `nrkm.d.f:335` is invisible). Cases 1 to 16 run `nrk` and `nrkm`; cases 17 to 36 run `nrkm` as an initial-value problem (`km = 2`), which takes the `ka == ik` branch to label 234 without the final boundary. Records are `det`, the written entries of `ea(1:ii, 1:3)` (the rest of the `id = 4` leading dimension is uninitialised and not compared), and `y`. Replacing any of the three `libm_log10` sites in `nrk` or the four in `nrkm` by the crlibm `log10` fails a row.

Not covered: `nrkm` with more than one region or `ki > 0`, `ncfac = 1`, `irsdif = 1`, and the error exits (labels 400 to 410).

## Recipe

```bash
source $MESASDK_ROOT/bin/mesasdk_init.sh
make -C benchmarks/fortran_mesa/adipls_gensr_oracles MESA_DIR=/path/to/mesa-26.4.1
```

The replay test is `crates/spyres-adipls/tests/adipls/gensr_oracle.rs`. Singular-matrix and degenerate-mesh branches are not exercised.

`testri` lives in the `adipls` driver object, which references `modmod`, `spcout_adi` and `resdif`; the driver defines empty stubs for them (never called). `lininh` is exercised with `isn = 1` from `x(1)` and `isn = -1` from `x(5)`, the way `shtint` calls it for the surface integration. `eiginh` is run the same two ways (it returns the classification count `icls` through `common /clscon/`). `gravpo` runs with `x(1) = 0` and `x(1) > 0`; `testri` runs the reject (`dsgrcp = 0`) and accept (`dsgrcp = 0.1`) branches with `x(1) > 0` and `x(1) = 0`.

## Intrinsic-function rows

`isweep`, `varsw` and `rotsw` in the driver call `rnmean`, `xlmult`, `sclasl`, `ieigst`, `iclcon`, `varfrq`, `rhskdbh`, `rhskdbsph` and `delta1` on inputs where glibc `pow`, `exp`, `log`, `atan2`, `sin`, `cos` round differently from crlibm, or (for the `**2.` sites) where `pow(x, 2.)` differs from `x * x`. The ADIPLS makefile compiles with no `-O` flag, so gfortran emits a `pow` call for every real-constant power in the reference object. The inputs were found by search and are fixed in the driver. Reverting any one of the `libm_*` call sites listed in the PR, other than those named next, makes a row fail. Among the 21 real-constant squares only 6 are pinned (`rhskdbh` `q**2.`, `rhskdbsph` `freq**2.` and 4 in `delta1`), and the `delta1` `4./3.` literal is pinned. The `delta1` `ci` squares (`adipls_rotation.rs` 513-514) and the `xn` squares (534, 539), `sph` `x**2.` (372), all 5 `delta2` squares, the 4 `delta3` squares and the `delta3` `4./3.` (830) have no row and rest on relocation evidence only. `adipls_solver_oracle.f` has extra `setbcs` cases for the same reason (`dt**an`, `dt**(an+1)`, `dt**(2an+1)`, `(2an+1)**2`).

## Single-precision literal rows

Upstream compares and assigns default-real literals (`el.le.1.e-6`, `aa(3,1).gt.0.1`, `abs(dgm1).lt.1.e-10`), which gfortran widens as the single-precision value. `varsw` cases 19-22 (`varfrq`: `el = 1.d-6`, `aa(3,1) = 0.1000000001d0`, `dgm1` just above `1.d-10`), `rotsw` (`delta1` at `el = 1.d-6`) and `adipls_solver_oracle.f` cases 57-62 (`setbcs`: `el = 1.d-6`, `aa(3,1)` just above `0.1d0`, `an = 1.000000006d-10`) sit between the double and the single value, so replacing any of those `f32` constants by the double literal fails a row.

## Inhomogeneous-term rows

`rhssw` calls `adirhs` with `anres != 0` at points where glibc and crlibm `pow(t, anres)` differ (`adirhs.c.d.f:150`). `adipls_solver_oracle.f` cases 63-66 plus the existing `0 < data(7) < 1`, `ii = 4` cases also run `shtint` with `mdintg = 1` after `setbcs` (three `geninh` regions, `shtint.c.d.f:150` for `t**anres`), recorded as `SHT` and `SHY`. Reverting either `pow` to crlibm fails a row.

## srdist family rows

`srdsw` runs `rseta4` (`iresa4 = 10`) and `resdsc` (both `ndisc` branches) on nine models, each searched so that exactly one `log` site gives a glibc value different from crlibm (one model per site, output bits changed by that site alone). `srdsx` adds happy-path rows for `tstaml`, `resexp` (both expansions), `stcvzb` (point inserted, point too close, no edge, and rows with the edge test exactly at single-precision `1.e-4` and between the single and double `0.99*x(ncb1)+0.01*x(ncb)`), `testcg`, `cont_ccore`, `test_mono`, `cont_rcore` (both `icase`, with and without a discontinuity limit) and `rescale_mesh`; a `resdsc` model puts `x(n)-x(n-1)` between the single and double `1.e-5*x(n)`.

Not covered: the deferred-issue error paths of `stcvzb`, `cont_ccore` and `test_mono` (#1369, #1370, #1371), and the single-precision `1.e-10` in `resexp` (`an(5,n)-3.d0 .gt. 1.e-10`), which cannot be observed because `an(5,n) - 3` lies on the `2**-51` grid and the single and double thresholds fall between the same two grid points. `rescale_mesh` is called with `nout = 4` and `istdpr = 98`: with either not positive upstream evaluates `mod(n-1,nd)` with `nd = 0` (no short-circuit), which traps at `-O0`, so the port returns an explicit error citing the deferred issue (`rescale_mesh_without_print_stride_returns_explicit_error`, #1479).

## delta1, delta2, delta3 rows

`dltsw` runs `delta1` (`el = 2` and `el = 0`), `delta2` (constant `omgrtp`, so `dom(nn) = 0`) and `delta3` on a 40-point model whose inputs sit on values where glibc `pow(v, 2.0)` differs from `v*v`; `dltsn` repeats the calls on 30 four-point models, where one ulp in a single integrand value reaches the output bits. Reverting any of the 20 `pow` calls in the three routines to a product fails a row, as does the single-precision fold of `4./3.` in `delta1` and `delta3`. The `delta3` rows also pin the sign of the NaN at `n = 1` (`cint(1) = 0`), because upstream negates the whole product. The last six of the 30 models are chosen so that glibc `pow` and crlibm `pow` differ at `x**3.` (the `q` of the `as` integral; three models, all four mesh points chosen from the 0.08 percent of `x` where they differ) or at `freq**4.` (`sig` chosen the same way, three models). Replacing either `libm_pow` by `intrinsic_pow` fails a row. `dltsq` adds two NaN rows pinning the operand order of `delta3.d.o`: with `cs(2) = cs(3) = 0` the factor `oms2` is NaN and `om(2)` carries another NaN payload, so the final `mulsd` has two NaN operands and its destination `oms2` decides the bits (offset `+0xe6f`); with NaN `y(1,3)` and `y(2,3)` of different payloads, `t1int + t2int + t3int` and `t4int` are both NaN at the last `addsd`, whose destination is `t4int` (`+0xde5`). Swapping either order fails a row. The driver run links `del3test` (which `delta3` opens for writing) to `/dev/null` in the build directory.

Not covered: `delta2` with `dom(nn) /= 0`, an error path (#1320).

## gm1ker rows

`gmksw` runs `gm1ker` on seven 14-point models and reads back the unformatted record `cs, nn, (x, wrk(1,n))` that it writes to `idsgkr` (a scratch file the driver deletes), plus the persistent `k` of `common/varcon/`. In cases 1 and 2 `x(2)` is the crlibm value of `epsufl**(1/(1+el))` for `el = 6.98`, one ulp below the glibc value, so the `xx >= xlim` test separates the two libms; case 7 puts `el` at `1.d-6`, between the single and double thresholds. The rows cover `ivarf = 1, 2`, `k` reset from 7 and kept at 3, `el = 0`, `el = 1` and the zero branches (`y(1,n)` below `eprufl`, `aa(2,n) = 0`). `elarg` and `npgmkr` are not used by the routine's computation, and the printed output (`npgmkr > 1`) is not covered.

## uhx and sph rows

`uhxsw` calls `uhx` and `sphsw` calls `sph` directly. Each runs `nrk` three times on a linear boundary-value problem with `rhskdbh`/`bckdbh` or `rhskdbsph`/`bckdbsph` as callbacks; the printed `ea` errors reach about `1.e-16` on the second and third passes, so the solves converge. `uhx` has four 24-point models (the surface `x(nn)` is a value where `pow(x, 4.0)` differs from the product, since `bckdbh` evaluates `x2**4.` at the surface, and `aa(5,n)` is scaled so the `x**6.` term of `B` shows); `sph` has six, each with a mesh point where `pow(x, 2.0)` differs from `x*x` (`sl`). `bcsw` also calls `bckdbh` and `bckdbsph` directly at three surface points where `pow(x2, 4.0)` differs from the product. Replacing any `pow` in `rhskdbh`, `bckdbh`, `uhx`, `rhskdbsph` and `sph`'s `sl` by a product fails a row.

Not observable: the `x**3.` in `sph` (`q`, `sph.d.f:58`) is stored in `aq(1,n)` and never used by `rhskdbsph` or `bckdbsph`, so no output depends on it. The driver's stdout carries the routines' own `write(6,*)` diagnostics.
