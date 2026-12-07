# Fortran min/max operand-order audit (`#1301`)

Two tables relating `f64::max`, `f64::min` and `f64::clamp` call sites under `crates/*/src` to the
`maxsd`/`minsd` instructions that the MESA `26.4.1` reference build executes for the Fortran `max`/`min`
they port. They are an audit aid, not a verified mapping.

## Files

- `minmax_reference_instructions.tsv`: one row per scalar `maxsd`, `minsd`, `maxpd` or compare-and-branch
  `max`/`min` found in the reference objects: upstream `file:line`, object, symbol and offset, AT&T
  instruction (`op src,dst`), operand class, and the Fortran statement.
- `minmax_audit.tsv`: one row per Rust call site: Rust `file:line`, crate, method, strict-path flag, Rust text,
  the matched upstream `file:line`, match score, confidence and basis, and the matched instruction with its
  operand class and the helper that reproduces it.

## Method

1. The reference objects (`lib/*.a` and `make/*.o` of the MESA `26.4.1` build, gfortran 15.2.0, `-O2 -ggdb`)
   are disassembled with `objdump -dl`. The DWARF line tables attach each instruction to a Fortran line.
2. Rust sites are located with a temporary `clippy` `disallowed-methods` list for the three methods.
3. Each Rust site is joined to the nearest cited upstream statement (token and constant overlap), falling back
   to a module-wide search. `confidence` is `high` when the Rust text and the Fortran statement share the same
   operands and constants, `medium` for partial overlap, `low` for a weak or module-wide guess, and `none`
   when nothing matched. Gyre has no object files in the build and is not covered.

## Operand order

For `maxsd src,dst` and `minsd src,dst` the result lands in `dst` and, if either operand is NaN or both are
zero, equals `src`. `f_max_mesa(dst, src)` and `f_min_mesa(dst, src)` in `spyres_math` take the arguments in
that order. A constant or memory `src` fixes the order. Register-to-register rows need dataflow reading and
`clamp` is two instructions (`min(max())`), so those rows are not resolved by the table.

## Limits

The join is heuristic. Only rows of confidence `high` whose Rust and Fortran text were read side by side were
changed (see the PR). Medium, low and none rows, register-to-register rows and sites with several
instructions on one statement remain unreviewed.
