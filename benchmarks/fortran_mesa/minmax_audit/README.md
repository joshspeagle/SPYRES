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

## Exact join (`minmax_exact_join.tsv`)

A second pass keyed on the upstream `file:line` citations that the Rust code carries. Rust line numbers in that
file are those of the commit named in its header. For each `f64::max`/`min`/`clamp` call site (1,574 including
test code, 1,173 outside test code):

1. Upstream citations are collected from the enclosing function and its doc block (tier `fn`) or, failing that,
   from anywhere in the file (tier `file`). Each citation range selects the Fortran statements that contain
   `max(`/`min(` and have reference instructions.
2. One statement is chosen by token and numeric-constant overlap with the Rust line, with a unique best score.
   Both operands of the Rust call must then be supported by the statement (a literal operand must appear in it;
   an expression operand must share an identifier).
3. The number of Rust calls of that method must equal the number of binary `max`/`min` operations in the
   statement, with no other Rust site claiming the same statement.
4. Operand order comes from the instruction. A constant (`rip`) source fixes the constant as the source. A memory
   source is a plain load, so the other operand is the destination. For register-to-register instructions a
   backward walk over the object disassembly (stopping at calls, jump targets and unconditional jumps) classifies
   each register as constant, memory load or computed. The classes must separate the two Rust operands (constant,
   plain element, computed expression) without ambiguity, and every instruction of that statement must agree.

Classes in the `class` column: `determined` (order resolved; `applied` is `yes` where the call was rewritten),
`order-undetermined`, `ambiguous-statement`, `no-overlap`, `no-citation`, `citation-without-minmax`,
`op-count-mismatch`, `stmt-matched-by-several-sites`, `arg-mismatch`, `compare-branch`, `vectorized`, `clamp`,
`no-instruction-of-type`, `call-parse-failed`, `test-code`. Most Rust min/max sites do not cite an upstream
statement that contains a `max`/`min`: many are reductions, clamps or guards with no Fortran counterpart.
