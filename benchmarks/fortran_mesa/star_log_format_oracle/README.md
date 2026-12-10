# gfortran Oracle for the Star History and Profile Column Formats

MESA `26.4.1` writes every column of `history.data` and `profileN.data` with
three formats whose defaults are set in `star/defaults/controls.defaults`:

```fortran
star_history_dbl_format = '(1pes40.16e3, 1x)'   ! also profile_dbl_format
star_history_int_format = '(i40, 1x)'           ! also profile_int_format
star_history_txt_format = '(a40, 1x)'           ! also profile_txt_format
```

`gen_star_log_format_oracle.f90` writes 46 binary64 values, 7 integers and 6
strings through exactly these descriptors with `advance='no'`, as `do_val`,
`do_int_val`, `do_name` and `write_val` (`star/private/history.f90:584-595,
1166-1236`) and `do_val`, `do_integer`, `do_string`, `do_extra_col`,
`do_col` and `do_abundance_col` (`star/private/profile.f90:724-941`) do. Each
row of `expected.txt` is a key (`D` and the value's IEEE-754 bits as 16 hex
digits, `I` and the integer, or `A` and the string length as three digits),
one blank, then the 41 bytes the format writes. No MESA routine is called:
the oracle is the formatted output of the MESA SDK compiler (GNU Fortran
15.2.0, SDK `x86_64-linux-26.6.1`) built with the flags MESA compiles `star`
with (`utils/makefile_header:131-132,158`).

What the rows show:

- a finite value is 17 significant digits, correctly rounded, with a
  three-digit exponent, right-justified in 40 columns and followed by a blank;
- zero of either sign is `0.0000000000000000E+000` (`-fno-sign-zero`);
- a NaN of either sign is `NaN`, and infinities are `Infinity` and
  `-Infinity`, right-justified (what `do_extra_col` and `do_abundance_col`
  write, since they do not replace bad values);
- a string longer than 40 characters is cut to its leftmost 40.

The Rust formatters (`crates/spyres-star/src/io/report/format.rs`) are checked
against every row by `test_star_log_formats_match_gfortran_for_every_oracle_row`.

## Regenerate

```bash
MESASDK_ROOT=/path/to/mesasdk make -C benchmarks/fortran_mesa/star_log_format_oracle run clean
```

`make check` compares a fresh run with `expected.txt` byte for byte.
