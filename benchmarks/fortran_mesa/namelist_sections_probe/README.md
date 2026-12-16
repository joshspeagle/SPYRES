# gfortran Fortran Namelist Sections and List-Directed Oracle (`#562`)

No MESA routine is called: `probe_namelist_sections.f90` records the exact
behavior of GNU Fortran's `libgfortran` namelist reader (`GNU Fortran (GCC)
15.2.0`, MESA SDK `x86_64-linux-26.6.1`) across 27 cases covering array
sections (`a(:) = 5`, `a(3:) = 1, 2`, `x(2:3) = 5`, `c(2,:) = 7, 8`,
`a(2:5:2)`, negative strides `a(5:2:-1)`, `z(0:3)` 0-based arrays), unsubscripted
leading-element assignment, repeat counts (`3*4`), null slots (`, 2`, `2*, 9`,
`a = /`), whitespace separators (`a = 1 2 3 /`), `&end` terminators, quoted `&`
literals, multi-line continuations with `!` comments, and runtime error cases
(`a(3) = 1, 2`, `a(2:3) = 1, 2, 3`, `a(4:2) = 1`, `a(4:2) =`, bare `&`).

Because MESA `26.4.1` compiles `run.f90` with `-std=f2008`
(`utils/makefile_header:140, 236`), point-element continuation `a(3) = 1, 2`
returns `iostat = 5010` under MESA's compiler flags, whereas open-upper section
`a(3:) = 1, 2` returns `iostat = 0` and assigns `a(3)` and `a(4)` (`-std=gnu`
also accepts `a(3) = 1, 2`).

Regenerate or check against `expected_output.txt` with:

```sh
MESASDK_ROOT=/path/to/mesasdk make -C benchmarks/fortran_mesa/namelist_sections_probe run clean
MESASDK_ROOT=/path/to/mesasdk make -C benchmarks/fortran_mesa/namelist_sections_probe check clean
```

`crates/spyres-schema/tests/schema/main.rs` validates `spyres_schema::namelist`
directly against `expected_output.txt`.
