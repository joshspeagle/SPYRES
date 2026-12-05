# SPYRES: Stellar Physics in pYthon and Rust for Evolution Simulations

**SPYRES** ports [MESA](https://docs.mesastar.org) release `26.4.1` (Zenodo record `19722306`) to Safe Rust (`crates/`) with a Python front end (`src/spyres/`). Every physics crate enforces `#![forbid(unsafe_code)]` except the vendored `crlibm` FFI wrapper `spyres-crlibm-sys`. You run single stars, interacting binaries, and microphysics kernels from Python on CPU without Fortran compilation.

<!-- BEGIN GENERATED DASHBOARD SUMMARY -->
!!! info "Development Status Toward MESA `26.4.1` Targets (`v0.1.0`)"
    `SPYRES` is measured against **MESA release `26.4.1`** ([#140](https://github.com/joshspeagle/SPYRES/issues/140)). Current script-generated status: **31.1%** of `star`/`star_data`/`binary`/`astero` upstream lines ported (`1.1%` with MESA reference evidence in `port_manifest.toml`; routine-level evidence is in `notes/audit/routine_table.md`), **106 / 106** end-to-end test-suite cases passing acceptance (`pass`, bit-identical in `notes/audit/case_table.md`; `0` tolerance pass, `0` declared gaps, `0` unmeasured pre-strict, `0` undeclared failures), **84.3%** Rust / **90.2%** Python line coverage, and **36 / 69** `#140` packages closed. See the [Live Progress & Verification Dashboard](benchmarks/progress-dashboard.md) for per-module, per-crate, and per-phase tables.
<!-- END GENERATED DASHBOARD SUMMARY -->

---

## Documentation Map

<div class="spyres-card" markdown="1">

### Starting with SPYRES
Learn what `SPYRES` computes, check release scope, install from source, and run five short CPU examples.

- [What SPYRES Does](start/what-it-does.md) | [Is SPYRES Right for Your Work?](start/is-it-right.md) | [Installation & Data Setup](start/install.md) | [5-Minute Quickstart](start/quickstart.md) | [Core Principles & Array Layout](start/principles.md)

</div>

<div class="spyres-card" markdown="1">

### Physics Concepts
Read equation-level explanations of stellar interiors, microphysics, convection, interacting binaries, and stellar oscillations.

- [Concepts Overview](concepts/index.md) | [Stellar Structure](concepts/stellar-structure.md) | [Equations of State](concepts/equations-of-state.md) | [Opacities & Atmospheres](concepts/opacities-and-atmospheres.md) | [Nuclear Burning](concepts/nuclear-burning.md) | [Mixing & Rotation](concepts/mixing-and-rotation.md) | [Binaries](concepts/binaries.md) | [Asteroseismology](concepts/asteroseismology.md)

</div>

<div class="spyres-card" markdown="1">

### User Guides
Run MESA namelists, attach custom hooks, tune CPU threads, plot outputs, and diagnose numerical discrepancies.

- [Guides Overview](guides/index.md) | [Inlists & Models](guides/inlists-and-models.md) | [Custom Physics Hooks](guides/custom-physics-hooks.md) | [Plotting](guides/plotting.md) | [Performance & Numerics](guides/performance-and-numerics.md) | [Troubleshooting](guides/troubleshooting.md)

</div>

<div class="spyres-card" markdown="1">

### How SPYRES Works
Inspect the Safe Rust solver pipeline, automatic differentiation, remeshing, and the three-level verification harness.

- [Architecture Overview](how-it-works/index.md) | [Engine Architecture & Splines](how-it-works/architecture.md) | [Solvers, Remeshing & Hydrodynamics](how-it-works/solvers-and-remeshing.md) | [Strict Validation & Harness](how-it-works/validation.md)

</div>

<div class="spyres-card" markdown="1">

### Verification, Reference & Design
Inspect automated MESA `26.4.1` comparisons, Python API references, glossary terms, citations, and documentation rules.

- [Progress Dashboard](benchmarks/progress-dashboard.md) | [Benchmark Overview](benchmarks/overview.md) | [Tolerance Ledger](benchmarks/tolerance-and-discrepancy-ledger.md) | [API Reference](reference/api/index.md)
- [Glossary](reference/glossary.md) | [Notation](reference/notation.md) | [Defaults](reference/defaults.md) | [Citing SPYRES](reference/citing.md) | [Visual Brand](design/brand.md) | [Writing Guide](writing.md)

</div>

---

## 12-Line Python Quickstart

This CPU example loads a $1\,M_\odot$, $Z = 0.02$ Zero-Age Main Sequence star, advances 10 steps, and solves one Henyey linear step:

```python
from spyres import mtx, star

model = star.StarModel.from_zams(initial_mass=1.0, initial_z=0.02)
model.evolve(max_steps=10, use_bcyclic=True)
row = model.history_row()
print(
    f"Age={row.star_age:.2e} yr, log10(L/Lsun)={row.log_l:.4f}, "
    f"log10(Tc)={row.log_center_t:.4f}, X_c={row.center_h1:.6f}"
)
sys_eq = model.eval_equations(include_chem=False)
dx = mtx.solve_block_tridiagonal(
    sys_eq.lblk, sys_eq.dblk, sys_eq.ublk, sys_eq.equ, method="bcyclic"
)
print(
    f"Henyey residual norm = {float((sys_eq.equ**2).sum() ** 0.5):.3e}, step shape = {dx.shape}"
)
```

![Internal convective structure of a 4 Msun ZAMS star and 8-mass ZAMS Hertzsprung-Russell diagram](assets/figures/wave4_star_structure_evolution.png)

*Figure 1: Generated on CPU by `scripts/docs/figures/build_docs_figures.py` (`wave4.py`, default release `"strict"` build, run date `2026-12-05`). Left: $4\,M_\odot$, $Z = 0.02$ Zero-Age Main Sequence radiative gradient ($\nabla_{\mathrm{rad}}$, blue dashed), adiabatic gradient ($\nabla_{\mathrm{ad}}$, dark dotted), Safe Rust actual gradient ($\nabla_T$, solid ember-orange), and warm shaded convective core ($\nabla_{\mathrm{rad}} > \nabla_{\mathrm{ad}}$). Right: 8-mass $Z = 0.02$ ZAMS locus ($M_\star \in [0.51, 15.0]\,M_\odot$, solid ember-orange with circular markers) in the Hertzsprung-Russell diagram.*

---

## License & Citation

`SPYRES` uses the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** because its scope covers `GYRE` and `ForUM`. Its equations, algorithms, test cases, and microphysics tables derive from MESA release `26.4.1`. See [Citing SPYRES & MESA](reference/citing.md) and [Bibliography](reference/bibliography.md) for BibTeX entries, DOIs, and software citation metadata.
