# How SPYRES Works

`SPYRES` separates Python user orchestration from a Safe Rust simulation core so one codebase provides fast CPU execution and reproducible numerics.

```mermaid
flowchart LR
    Step1["1. Configure & Load Models (schema, data, StarModel)"] --> Step2["2. Evaluate Microphysics (eos, kap, net, neu, turb, dual AD)"]
    Step2 --> Step3["3. Solve Structure & Remesh (Henyey Thomas / bcyclic, H211b, HLLC)"]
    Step3 --> Step4["4. Check Against MESA 26.4.1 (Levels 1-3, hex probes, case table)"]
```

## Reading Order

- **[Engine Architecture & Splines](architecture.md)**: Crate layout, `PyO3` NumPy bindings, forward-mode dual numbers, 1D/2D spline stencils, and `"strict"` vs. `"fast"` math.
- **[Solvers, Remeshing & Hydrodynamics](solvers-and-remeshing.md)**: Coupled 3-cell Henyey Jacobians, backtracking, adaptive remeshing, mass adjustment, `H211b` timesteps, `HLLC` Riemann shocks, and `RSP`/`RSP2` pulsation.
- **[Strict Validation & Harness](validation.md)**: The three numerical correspondence levels, 106-case bit-identical verdict rules, and diagnostic CLI tools.

For physical equations behind each module, see [Physics Concepts](../concepts/index.md). For runtime flags and thread configuration, see [Performance & Numerics](../guides/performance-and-numerics.md).
