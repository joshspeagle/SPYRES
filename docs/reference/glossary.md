# Glossary & Conventions

This reference defines the core terms, staggered grid indices, and floating-point precision modes used across `SPYRES`. See [Physical Notation & Units](notation.md) for CGS constants and physics symbols.

---

## 1. Core Terminology

- **Bit-identical (`0 ULP`)**: Floating-point outputs matching upstream MESA `26.4.1` bit for bit across IEEE-754 `float64` words.
- **Diagnostic run**: Any evolution run executed with `allow_unsupported_controls=True`, unported hooks, or `"fast"` mode. Diagnostic runs indicate solver state and never count as validation passes.
- **`"fast"` mode**: Arithmetic mode using platform `std` `f64` intrinsics and fused multiply-add instructions. Validated only against `"strict"` mode.
- **Fortran MESA baseline (`26.4.1`)**: Upstream MESA release `26.4.1` (Zenodo `19722306`) serving as the sole external physics and history reference.
- **Henyey solver**: Coupled Newton-Raphson solver for the 1D stellar structure, energy, and chemical equations using block-tridiagonal Jacobians.
- **Implicit Function Theorem (IFT) tangent**: Exact analytical derivative of a converged implicit root computed without finite differences or graph unrolling.
- **`"strict"` mode**: Default arithmetic mode using `crlibm 1.0beta4` (`CRMATH 1.2`) without fused multiply-add contraction. Preserves upstream evaluation order across CPUs and thread counts.
- **`thomas` vs. `bcyclic`**: Sequential block-Thomas elimination (`thomas`) or parallel odd-even cyclic reduction (`bcyclic`) in `spyres.mtx`.

---

## 2. Index and Memory-Order Contract

Every `SPYRES` module shares one indexing and memory-layout contract bridging Fortran MESA (`1`-based, column-major) and Safe Rust or NumPy (`0`-based, C-contiguous row-major).

1. **Radial direction (`k = 0` photosphere to `k = nz - 1` center)**:
   - Index `k = 0` is the outer photospheric zone (`q[0] = 1.0`, matching Fortran `k = 1`).
   - Index `k = nz - 1` is the central core zone (`q[nz - 1] = dq[nz - 1]`, matching Fortran `k = s% nz`).
   - Keeping surface-to-center order aligns optical depth ($\tau$), atmospheric boundary rows, and `GYRE` or `FGONG` exports without stride reversal.
2. **Staggered cell vs. face alignment**:
   - Outer face `k` bounds the outer surface of cell `k`.
   - Intensive thermodynamic and composition fields ($\rho_k, T_k, P_k, \kappa_k, \epsilon_{\mathrm{nuc},k}, X_{k,i}, dq_k$) live at cell center `k`.
   - Extensive and flux quantities ($m_k, q_k, r_k, L_k, \nabla_{\mathrm{rad},k}, \nabla_{T,k}, v_{\mathrm{conv},k}, N^2_k, \Omega_k$) live on outer face `k`.
3. **Row-major 2D arrays**:
   - Radial zone index `k` is always the leading dimension.
   - Composition arrays `xa` have shape `(nz, n_species)`, and Henyey Jacobian blocks `(L, D, U)` have shape `(nz, n_var, n_var)`.

---

## 3. Three-Level Numerics Contract (`strict` vs. `fast`)

All Rust physics crates route elementary math and multiply-add operations through `spyres-math` under one of two run-level `NumericsMode` settings. For configuration helpers and solver defaults, see [Defaults & Configuration](defaults.md).

- **`"strict"` (default)**: Evaluates elementary functions via vendored `crlibm 1.0beta4` (`CRMATH 1.2`) with no fused multiply-add contraction and upstream operation order.
  - **Level 1**: Outputs are bit-identical across `x86_64` and `aarch64` machines and across `1` and `4` threads.
  - **Level 2**: Kernel outputs match exact 16-digit hexadecimal MESA `26.4.1` reference vectors where evaluation order aligns.
  - **Level 3**: Uncapped evolutions match MESA `26.4.1` histories across every column, row, part, and non-provenance header scalar, plus declared artifacts.
  - **Tolerance pass**: Runs within declared [manifest bounds](../benchmarks/tolerance-and-discrepancy-ledger.md) are tracked separately while non-identical cases move toward `0 ULP`.
- **`"fast"`**: Evaluates the same Rust physics source with platform `std` `f64` intrinsics and `mul_add`, and is checked only against `"strict"`. See [Validation](../how-it-works/validation.md) for CI gates.
