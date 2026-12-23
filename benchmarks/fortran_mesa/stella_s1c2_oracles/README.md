# MESA 26.4.1 STELLA S1c-2 Reference Oracles

Reference outputs for the 13 STELLA S1c-2 Fortran files (`hapsepnc.f`, `oparon.f`, `volenpumnoint.f`, `gdepos6.f`, `nthnew.f`, `traneq.f`, `eddi.f`, `hcdhaph.f`, `hcdfjrad.f`, `hcdfnrad.f`, `ubv.f`, `obsubvri.f`, and `cosetbgh.f`, `#172`), compiled with MESA SDK `x86_64-linux-26.6.1` (`GNU Fortran (GCC) 15.2.0`) using MESA `26.4.1` (`r26.4.1`)'s fixed-form flags `-c -O2 -ffixed-line-length-132 -w -fno-automatic` (`stella/obj/f90StellaGF.mak:176-185`).

## Files

- `stella_s1c2_oracle.f`: Fortran driver exercising every S1c-2 routine and key upstream branches (including `-fno-automatic` persistence in `VOLEN` and `DIFJAC`/`DIFMAT`, `oparon.f:119-123` `Tp + 2*DTp`, `traneq.f:153-175` `Ncnd < 0`, `Feau` observer frame and `tretL` paths, and `SMOOTH` peak adjustment).
- `Makefile`: Compiles the unmodified MESA `26.4.1` `.f` sources into a scratch `BUILD` directory without writing under `MESA_DIR`.
- `mesa_26_4_1_stella_s1c2.hex`: IEEE-754 binary64 bit patterns (`Z16.16`) read directly via `include_str!` by `crates/spyres-stella/tests/s1c2_physics.rs`.

## Recipe

```bash
source $MESASDK_ROOT/bin/mesasdk_init.sh
make -C benchmarks/fortran_mesa/stella_s1c2_oracles MESA_DIR=/path/to/mesa-26.4.1 BUILD=build
```
