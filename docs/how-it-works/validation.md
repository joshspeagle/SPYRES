# Strict Validation & Harness

`SPYRES` validates every physics module and evolutionary trajectory against stored MESA release `26.4.1` runs rather than self-generated baselines.

## 1. Strict Mode vs. Fast Mode

All Rust physics crates execute one source implementation across two runtime numerics modes:

- **`"strict"` (default)**: Evaluates transcendental math via vendored `crlibm 1.0beta4` matching `CRMATH 1.2`, forbids hardware fused multiply-add contraction, and preserves upstream operation order. Only `"strict"` satisfies MESA `26.4.1` reference gates.
- **`"fast"`**: Uses standard `f64` intrinsics and FMA for speed and is checked against `"strict"` tolerances.

## 2. Three Numerical Parity Levels

1. **Level 1 (Deterministic reproducibility)**: Checks that `"strict"` runs match bit-for-bit across architectures (`x86_64` and `aarch64`) and across `1` vs. `4` `rayon` threads.
2. **Level 2 (Hexadecimal kernel oracles)**: Compares kernel outputs bit-for-bit (`0 ULP`) against exact IEEE-754 hexadecimal reference vectors (`mesa-module-hex-v1`). See [Kernel Scorecards](../benchmarks/kernel-scorecards.md) and the [Coverage Map](../benchmarks/coverage-map.md).
3. **Level 3 (106-case full-history harness)**: Runs unmodified MESA `26.4.1` inlists across `90 star`, `8 binary`, and `8 astero` test-suite cases (with `MESA_SKIP_OPTIONAL=t`). One part (`star/make_pre_ccsn_13bvn` part 6) starts from MESA `26.4.1`'s regenerated model because upstream fails from the shipped file.

## 3. Strict Harness Verdict Definitions

The 106-case harness assigns one verdict per case in `notes/audit/case_table.md`:

- **`pass`**: Unmodified inlists run in `"strict"` mode to MESA's termination condition with exact per-stage step counts. Every full-history column, row, part, and non-provenance header scalar is bit-identical to MESA `26.4.1`, and artifacts match byte-for-byte.
- **`tolerance pass`**: Steps reach MESA's stop condition within numeric tolerances, but at least one bit differs from the full MESA history.
- **`fail`**: Run terminates early, hits a step-count mismatch, raises an undeclared error, or exceeds history tolerances.

Profiles (`profile*.data`), binary restarts (`.photo`), and final saved `.mod` models are not yet compared inside the 106-case harness and stay tracked separately. Check [Declared Known Gaps](../benchmarks/known-gaps.md), [Per-Case Status History](../benchmarks/case-status-history.md), and the [Tolerance & Discrepancy Ledger](../benchmarks/tolerance-and-discrepancy-ledger.md) for active items.

## 4. Diagnostic Commands

If a strict run diverges from MESA `26.4.1`, run the CLI diagnostics before inspecting source code:

```bash
# 1. Verify MESA 26.4.1 physics and test bundles
spyres data verify --include-test-inputs

# 2. Stream a single case and inspect step histories
spyres trace star/1M_pre_ms_to_wd

# 3. Run the 106-case trajectory harness and check the generated table
spyres harness table --check

# 4. Compare two ASCII .mod files at binary64 precision
spyres diff mod reference.mod candidate.mod
```

Automated CI additionally runs `known_gaps_gate`, `module_hex_gate`, and `diff_mesa_defaults.py --check --enforce` on every change. See [Troubleshooting](../guides/troubleshooting.md) for matching solver step dumps (`mesa-stepdumps-v3`) to specific divergence mechanisms.
