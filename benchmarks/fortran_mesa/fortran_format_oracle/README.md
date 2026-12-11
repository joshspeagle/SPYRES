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

## Whole WRITE statements

ADIPLS and the MESA `utils` writers issue whole `WRITE` statements: several
items under one format, with format reversion, `/` and `:`, Hollerith `nH`
descriptors, and list-directed `write(unit, *)`. `gen_write_cases.py` holds
66 formatted cases and 55 list-directed cases and generates both
`gen_fortran_write_oracle.f90` and the matching Rust item table
`crates/spyres-utils/src/fortran_write_cases.rs`. The formatted cases cover
reversion to the start of the format and to the last top-level group with its
repeat count, the scale factor that carries over items and reversion, records
ended by `/` and by reversion, the colon, statements without items,
positioning that no later character follows (which does not lengthen the
record), overwriting with `T` and `TL`, Hollerith strings with blanks and
quotes, and negative zero in `F`, `E`, `D` and `G`. The list-directed cases
cover default integers, `double precision` values on both sides of every
`G` boundary, zeros of both signs, subnormals, extremes, NaN and infinities,
logicals, and the separators between character and other items.

Each case writes one `WRITE` to a scratch file, then prints a line
`C <kind> <index> <number of records>` and every record between `|` marks.
The program is built twice: with `-std=legacy -w`, the flags ADIPLS is
compiled with (`adipls/make/makefile_adipls`, where a negative value that
prints as zero keeps its sign), into `expected_write_sign_zero.txt`, and with
`-fno-sign-zero` added, as MESA compiles its own modules, into
`expected_write_no_sign_zero.txt`. The two files differ only in the rows of
negative zero. `crates/spyres-utils/src/fortran_write.rs` is checked against
every row of both.

## Regenerate

```bash
MESASDK_ROOT=/path/to/mesasdk make -C benchmarks/fortran_mesa/fortran_format_oracle run clean
```

`make check` compares a fresh run with `expected.txt` and
`expected_dt_error.txt` byte for byte. For the whole-`WRITE` oracle, after
editing the case lists:

```bash
python gen_write_cases.py
rustfmt --edition 2021 ../../../crates/spyres-utils/src/fortran_write_cases.rs
MESASDK_ROOT=/path/to/mesasdk make run-write clean
```

`make check-write` compares fresh runs with both expected files.
