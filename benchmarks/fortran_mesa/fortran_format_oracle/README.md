# gfortran Edit-Descriptor Oracle for the History Writers

MESA `26.4.1` writes every history value with a format string taken from the
inlist, one value per write with `advance='no'`
(`binary/private/binary_history.f90:138-140, 430-437`; the star history
writer does the same with `star_history_dbl_format` and its integer and text
companions). Any Fortran format a user puts in `history_dbl_format`,
`history_int_format` or `history_txt_format` is therefore interpreted by the
MESA SDK's gfortran.

`gen_fortran_format_oracle.f90` writes a grid of values through 67 format
strings the way those writers do: 37 real formats (E, ES, EN, D, F, G with
and without exponent widths, scale factors `kP`, `SP`, `nX`, character
strings, repeat counts and nested groups, overflowing widths, `F0.d`, `Z`,
`O` and `B` on the binary64 pattern, and the tabs `T`, `TL` and `TR`)
over 56 binary64 values (zeros of both signs, subnormals, extremes, decimal
ties, the boundaries of `G` editing, NaN and infinities), 21 integer formats
(`I`, `G`, `SP`, `B`, `O` and `Z` with and without minimum digits, and tabs)
over 9 values, 6 character formats over 4 strings and 3 logical formats over
both values. Each row of `expected.txt` holds a kind letter (`R`, `I`, `A`,
`L`), the format index, the value (IEEE-754 bits as 16 hex digits for reals,
the decimal value for integers, the item index for strings and logicals),
then the written bytes between `|` marks.

`dt_intrinsic_error.f90` writes a real, an integer and a string with the
runtime format `(dt'x'(1,2))`. libgfortran stops each run with an error;
`expected_dt_error.txt` keeps the item kind and the `Fortran runtime error:`
line of each.

No MESA routine is called: the oracle is the formatted output of the MESA SDK
compiler (GNU Fortran, SDK `x86_64-linux-26.6.1`), built with the flags MESA
compiles `star` and `binary` with (`utils/makefile_header:131-132,158`),
including `-fno-sign-zero`.

The Rust interpreter (`crates/spyres-utils/src/fortran_format.rs`) is checked
against every row by `every_oracle_row_matches_gfortran` and against the
runtime error by `dt_on_an_intrinsic_type_is_gfortrans_runtime_error`.

## Regenerate

```bash
MESASDK_ROOT=/path/to/mesasdk make -C benchmarks/fortran_mesa/fortran_format_oracle run clean
```

`make check` compares a fresh run with `expected.txt` and
`expected_dt_error.txt` byte for byte.
