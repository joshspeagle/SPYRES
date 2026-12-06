# Per-Issue Decisions (`notes/decisions/`)

Starting after `DECISIONS #112` (`#1279`), [`../DECISIONS.md`](../DECISIONS.md)
is frozen at entries `#1`–`#112` (including `#108` items `1–14`). All new
architectural, workflow, tolerance, and numerical decisions, amendments to
earlier entries, and new `#108` reference-build compiler-emulation items live
here as one Markdown file per GitHub issue (`notes/decisions/<issue>.md`) so
parallel pull requests never collide on shared indices, counters, or file tails.

## Naming & Layout Rules

1. **Filename (`<issue>.md`):** Use the positive GitHub issue number with a
   `.md` suffix (for example, `1279.md`). Keep `README.md` as this directory's
   contract. Only `.md` files matching `README.md` or `<issue>.md` may sit
   under `notes/decisions/`.
2. **Scope:** Each file records either:
   - a **new decision** (choices affecting behaviour, public API shape,
     tolerances, array layout, dependencies, or workflow) or an **amendment**
     to a frozen entry `#1`–`#112` in [`../DECISIONS.md`](../DECISIONS.md);
   - a **new `#108` compiler-emulation item** under the `DECISIONS #43`/`#83`
     reference-build evaluation exception (SSE2 `maxsd`/`minsd`/`addsd` operand
     order, signed wrap, `cvttsd2si` overflow behavior, or explicit NaN bit
     patterns measured on MESA `26.4.1`).
3. **Content & Hygiene:** Keep each entry concise (about 20 lines for the core
   decision and rationale; file lists and full test logs belong in the commit
   body and pull request). Cite exact MESA `26.4.1` `<module>/private/<file>.f90:<line>`
   or glibc `2.39` references where applicable, include old value, new value,
   and source for any numeric expectation change, and keep zero prose
   em-dashes (`\u2014`) or machine-specific paths (`test_docs_snippets.py`
   enforces hygiene and source citations on `notes/decisions/*.md`).
4. **Frozen Index Updates:** Routine new decisions and `#108` emulation items do
   **not** edit `notes/DECISIONS.md`. Only if a PR explicitly amends or
   supersedes a frozen entry `#1`–`#112` should it add a cross-reference note
   to that entry's `## Index` row in `notes/DECISIONS.md` (or move a
   superseded `#1`–`#112` entry unchanged to
   [`../archive/DECISIONS-archive.md`](../archive/DECISIONS-archive.md)).

## Template: Decision or Amendment

```markdown
# Decision #<issue>: <Short Title>

- **Date**: YYYY-MM-DD (<approval / issue context>)
- **Scope**: <New decision | Amends DECISIONS #N>
- **Decision**: <Concise statement of what was decided and its scope.>
- **Why**: <Evidence, measurements, and motivation.>
- **Alternatives Rejected**:
  - *<Alternative 1>*: <Why rejected.>
```

## Template: `#108` Reference-Build Compiler Emulation Item

```markdown
# `#108` Compiler Emulation (#<issue>): <Crate / Module & Mechanism>

- **Date**: YYYY-MM-DD (confirmed on MESA `26.4.1` `<object.o>`)
- **Scope**: Compiler emulation (`DECISIONS #108`, `#43`/`#83` exception; `#<issue>`)
- **Decision**: <Exact crate/module files, `file:line`, instruction operand order or NaN bits, and reference oracle TSV/test path.>
- **Why**: <Measured disassembly and `0 ULP` parity rationale.>
- **Alternatives Rejected**:
  - *<Alternative 1>*: <Why rejected.>
```
