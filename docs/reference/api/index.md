# Python & PyO3 API Reference

`SPYRES` exposes a Python (`numpy.float64`) public interface backed by compiled Safe Rust workspace crates (`spyres._rust`, enforcing `#![forbid(unsafe_code)]` across the workspace except the vendored `crlibm` wrapper `spyres-crlibm-sys`). Native Rust crate documentation lives on [Safe Rust Crates](../rust-crates.md).

---

## Domain API Reference Map

The user-facing Python and PyO3 API is organized into ten domain pages plus an internal testing and benchmark API page:

| Reference Page | Python Subpackages | Primary Classes & Functions |
| :--- | :--- | :--- |
| **[1D Stellar Structure & Evolution](star.md)** | `spyres.star` | `StarModel`, `HenyeySolverReport`, `EvolveStepReport`, `HistoryRow`, `parse_inlist_bundle`, `run_test_suite_case`, atomic diffusion, shellular rotation, HLLC Riemann hydrodynamics, `RSP2` turbulent pulsation, and `GYRE`/`FGONG`/`OSC` exporters |
| **[Interacting Binaries & Accretors](binary.md)** | `spyres.binary` | `BinarySystem`, `eval_rlobe`, `eval_ritter_mdot_thin`, `eval_kolb_mdot_thick`, Eggleton Roche-lobe geometry, Kerr BH ISCO spin & Eddington accretion, orbital $\dot{J}$, and Hut tidal evolution |
| **[Asteroseismology & Optimization](astero.md)** | `spyres.astero` | Acoustic radius/depth profiles, $\Delta\nu$ and $\nu_{\max}$ scaling relations, $\Delta\Pi_1$ period spacing, He II/BCZ glitch depths, 5 surface corrections (`BG14`, `Kjeldsen2008`, `Sonoi2015`), separation ratios, $\chi^2$, and Nelder-Mead/Powell/grid optimizers |
| **[Equations of State](eos.md)** | `spyres.eos` | 7-component EOS (`Ideal`, `HELM`, `PC`, `Skye`, `FreeEOS`, `OPAL/SCVH`, `CMS`), $C^2$ quintic polygonal blending (`eos_dt_get`), and $(P_{\mathrm{gas}}, T)$ root-finding inversions (`eos_pt_get`) |
| **[Opacity, Atmospheres & Photometry](opacity-atm-colors.md)** | `spyres.kap`, `spyres.atm`, `spyres.colors` | Radiative (`OPAL`/`OP`/`AESOPUS`), conductive, and Compton opacities; Eddington/Krishna-Swamy/irradiated and tabulated model atmospheres; 3D cubic Hermite Kurucz SED synthesis and synthetic filter photometry |
| **[Nuclear Networks, Rates & Neutrinos](nuclear.md)** | `spyres.chem`, `spyres.ionization`, `spyres.neu`, `spyres.rates`, `spyres.net` | 347 built-in reference nuclides and 10 solar abundance scales; partial ionization and $\mathrm{Fe}^{56}$ in $\mathrm{He}^4$ charge states; Itoh 5-channel thermal neutrinos; 317 MESA catalog reactions, REACLIB rates, and plasma screening; `basic.net`/`approx21.net` RHS, analytical Jacobians, and 1-zone stiff burners |
| **[Foundational Numerics & Convection](numerics.md)** | `spyres.constants`, `spyres.math`, `spyres.utils`, `spyres.auto_diff`, `spyres.interp_1d`, `spyres.interp_2d`, `spyres.mtx`, `spyres.num`, `spyres.turb` | Physical constants; IEEE-754 elementary intrinsics; dual and hyperdual automatic differentiation; 1D/2D monotonic and bicubic splines; dense, banded, and `bcyclic` block-tridiagonal solvers; root finders and Rosenbrock/RK integrators; `MLT`, `TDC`, semiconvection, and thermohaline mixing |
| **[I/O, Schemas & Plotting](io-plotting.md)** | `spyres.schema`, `spyres.data`, `spyres.plotting` | `.defaults` and `&namelist` parsers; `.safetensors` memory-mapped loaders and `SHA-256` manifest checks; HR, Kippenhahn, échelle, and binary RLOF plotting |
| **[Public Python Extras API](extras.md)** | `spyres.extras` | Draft base classes (`StarExtras`, `BinaryExtras`, `AsteroExtras`), read-only `FieldReadable` (`get(name)`), `HOOK_REGISTRY`, and validated `pkg.mod:factory` loader (`load_handler`) |
| **[Internal Testing & Benchmarks](internal-testing-bench.md)** | `spyres.testing`, `spyres.bench` | Upstream `test_output` reference comparators (`spyres.testing.compare.reference_output`), MESA `26.4.1` history harness (`spyres.testing.compare.history_compare`), step-dump/phase-tap tools, dashboard checks, and kernel benchmark harnesses |

## Python Subpackage Index

- **`_rust`**: Compiled Safe Rust PyO3 extension (`spyres._rust`), the canonical engine behind every Python wrapper.
- **`astero`**: Asteroseismology and optimization ([page](astero.md)).
- **`atm`**: Model atmospheres and T-tau relations ([page](opacity-atm-colors.md)).
- **`auto_diff`**: Forward-mode dual and hyperdual numbers ([page](numerics.md)).
- **`bench`**: Internal benchmark harnesses ([page](internal-testing-bench.md)).
- **`binary`**: Interacting binaries and accretors ([page](binary.md)).
- **`chem`**: Nuclide catalog, solar abundances and composition moments ([page](nuclear.md)).
- **`colors`**: Synthetic photometry and SED synthesis ([page](opacity-atm-colors.md)).
- **`constants`**: Physical constants ([page](numerics.md)).
- **`data`**: Safetensors loaders and checksum checks ([page](io-plotting.md)).
- **`eos`**: Equations of state ([page](eos.md)).
- **`extras`**: Public Python extras base classes and handler loader (draft, `#2003`) ([page](extras.md)).
- **`interp_1d`**: 1D monotonic and piecewise-cubic interpolation ([page](numerics.md)).
- **`interp_2d`**: 2D bicubic and Akima interpolation ([page](numerics.md)).
- **`ionization`**: Partial ionization and effective ionic charges ([page](nuclear.md)).
- **`kap`**: Radiative, conductive and Compton opacities ([page](opacity-atm-colors.md)).
- **`math`**: Run-level numerics modes and elementary intrinsics ([page](numerics.md)).
- **`mtx`**: Dense, banded and block-tridiagonal linear solvers ([page](numerics.md)).
- **`net`**: Nuclear reaction networks and 1-zone burners ([page](nuclear.md)).
- **`neu`**: Thermal neutrino loss rates ([page](nuclear.md)).
- **`num`**: Root finders, quadrature and stiff ODE integrators ([page](numerics.md)).
- **`plotting`**: Stellar and binary plotting ([page](io-plotting.md)).
- **`rates`**: Thermonuclear rates and plasma screening ([page](nuclear.md)).
- **`schema`**: `.defaults` and `&namelist` parsers ([page](io-plotting.md)).
- **`star`**: 1D stellar structure and evolution ([page](star.md)).
- **`testing`**: Internal reference comparators and the history harness ([page](internal-testing-bench.md)).
- **`turb`**: Turbulent convection and mixing ([page](numerics.md)).
- **`utils`**: Array helpers, finiteness guards and checkpoint codec ([page](numerics.md)).

---

## Top-Level Package Exports (`spyres`)

::: spyres
    options:
      members:
        - enable_float64
        - get_numerics_mode
        - set_numerics_mode
        - numerics_mode_context
        - __version__

---

## CPU Numerics Dispatch (`spyres._dispatch`)

Public wrappers default to CPU execution (`backend="rust"`) in hardware-independent `"strict"` mode (`get_numerics_mode`, `set_numerics_mode`, `numerics_mode_context`). Experimental JAX engine twins remain deferred until `v0.5.0`; see [Performance & Numerics](../../guides/performance-and-numerics.md) for switching between `"strict"` and `"fast"` modes on CPU.

```python
import numpy as np
import spyres

# NumPy arrays resolve to the canonical Safe Rust CPU engine
print("Default backend:", spyres.resolve_backend("auto", np.array([1.0, 2.0])))
print("Active mode:    ", spyres.get_numerics_mode())
with spyres.numerics_mode_context("fast") as mode:
    print("Scoped mode:    ", mode)
```

::: spyres._dispatch

---

## Command-Line Interface (`spyres.cli`)

The installed `spyres` console script dispatches subcommands such as `spyres data fetch`, `spyres data verify`, `spyres data status`, `spyres data clean-cache`, `spyres trace` (`--photo`, `--final-model`, `--keep-artifacts`), `spyres diff` (`mod`, `history`, `artifacts`, `restart`), `spyres plot`, and `spyres --version`. Maintainer commands (`spyres harness` with `--numerics-mode {strict,fast}` and `--allow-unsupported-controls`, `spyres dashboard`, `spyres trace bisect`, and `spyres diff history --batch-dir`) require the `[dev]` extra, which only works from a source checkout (`pip install -e '.[dev]'`) because built wheels exclude the maintainer-only subpackages and repository manifests.

::: spyres.cli
