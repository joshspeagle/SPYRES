# gfortran Edit-Descriptor Oracle for the RSP LINA and Work Files

MESA `26.4.1` writes the RSP linear-analysis and work-integral text files with
these numeric edit descriptors:

| file | descriptors | upstream |
| :--- | :--- | :--- |
| `LINA_work<J>.data` | `I3`, `e15.8` | `star/private/rsp_lina.f90:1096-1101` |
| `LINA_eigen<J>.data` | `I3`, `e15.6`, `e15.8` | `star/private/rsp_lina.f90:1137-1142` |
| `LINA_period_growth.data` | `I3`, `e16.5` | `star/private/rsp_build.f90:240-243` |
| `RSP_work_filename` | `I3`, `F7.4`, `d16.10` | `star/private/rsp.f90:891-894` |

`gen_rsp_lina_format_oracle.f90` writes 46 binary64 values through `e15.8`,
`e15.6`, `e16.5`, `d16.10` and `F7.4`. Each row of `expected.txt` holds the
value's IEEE-754 bits as 16 hex digits, a space, then the five fields, each
followed by `|`. No MESA routine is called: the oracle is the formatted output
of the MESA SDK compiler (SDK `x86_64-linux-26.6.1`), built with the flags MESA
compiles `star` with (`utils/makefile_header:131-132,158`).

What the rows show:

- a finite value is `0.` and `d` correctly rounded digits, then `E+ee`/`E-ee`
  (`D` for `d16.10`) up to exponent 99 and `+eee`/`-eee` with no letter beyond;
- a negative `d16.10` value drops the optional leading zero
  (`-.1500000000D+01`), because the full form needs 17 columns;
- zero of either sign is unsigned (`-fno-sign-zero`), and so is an `F7.4`
  value that rounds to zero (`-1d-5` gives ` 0.0000`);
- an `F7.4` value too wide for the field is `*******`;
- NaN is `NaN`; infinities are `Infinity`/`-Infinity`, or `Inf`/`-Inf` in
  `F7.4`.

The Rust writers (`write_gfortran_ed` and `write_gfortran_f` in
`crates/spyres-star/src/rsp/lina_io.rs`) are checked against every row by
`lina_and_work_formats_match_gfortran_for_every_oracle_row`.

```bash
make MESASDK_ROOT=<sdk> check   # rebuild and compare with expected.txt
```
