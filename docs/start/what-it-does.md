# What SPYRES Does

`SPYRES` brings MESA release `26.4.1` stellar evolution, microphysics kernels, binary orbital evolution, and asteroseismic analysis into Safe Rust and Python. You import `spyres` directly in Python scripts or notebooks without compiling per-run Fortran work directories.

## Two Engines

SPYRES aims for all of the physics of MESA, but better. Two engines serve that aim:

| | `mesa-26.4.1` | `spyres` |
| :--- | :--- | :--- |
| **Status** | Released | In development for `v0.3.0` |
| **Purpose** | Reproduce MESA `26.4.1` exactly, its bugs included | Give the same physics more correctly, more robustly and faster at equal accuracy |
| **Relation to MESA** | Bit-identical on the test suite | MESA's physics is the default; each departure needs a reason and evidence |

This page describes the released engine. The [design page](../design/spyres-engine-v030.md) explains how the new engine is built and judged.

## Side-by-Side Workflow for MESA Users

| Task | Upstream Fortran MESA | SPYRES (Safe Rust & Python) |
| :--- | :--- | :--- |
| **Build a run** | Copy `$MESA_DIR/star/work`, edit `makefile`, run `./mk` | Import `spyres` in Python without per-run compilation |
| **Configure controls** | Edit `inlist`, `&star_job`, `&controls`, `&binary_controls` | Call `StarModel.from_zams` / `set_evolve_controls` or parse namelists with `spyres.schema` |
| **Load or save models** | Set `load_saved_model = .true.` or `save_model_filename` | Call `StarModel.from_mod_file` and `model.write_mod_file` |
| **Binary restarts** | Write compiler-dependent `photos/` files | Save `FMPHOTO2` byte buffers (`to_photo_bytes` / `from_photo_bytes`) or read/write MESA `26.4.1` `.photo` checkpoints |
| **Custom physics hooks** | Edit `src/run_star_extras.f90` and recompile | Loop over `model.evolve_step()` in Python or attach Rust `StarExtras` / `BinaryExtras` hooks |
| **Diagnostic plots** | Launch X11 `PGSTAR` (`&pgstar`) windows | Render `matplotlib` figures from arrays via `spyres.plotting` |
| **Sensitivities** | Run finite differences or 33-slot `auto_diff` | Read analytical dual and hyperdual partial derivatives directly |

## Core Subpackages

- **1D and binary evolution**: Initialize `ZAMS`, `pre-MS`, or `.mod` stars in `spyres.star` and coupled donor-accretor binaries in `spyres.binary`. See [Stellar Structure](../concepts/stellar-structure.md) and [Binaries](../concepts/binaries.md).
- **Microphysics kernels**: Evaluate equations of state (`eos`), opacities (`kap`), atmospheres (`atm`), and photometry (`colors`). Compute nuclides (`chem`, `ionization`), rates (`rates`, `net`), neutrinos (`neu`), and mixing (`turb`).
- **Linear solvers and splines**: Solve Henyey block systems using sequential Thomas or parallel `bcyclic` methods (`mtx`). Also run ODE solvers (`num`), evaluate `1D`/`2D` splines (`interp_1d`, `interp_2d`), and propagate duals (`auto_diff`).
- **Asteroseismology and diagnostics**: Compute global seismic scalings, glitch depths, surface corrections, separation ratios, and `GYRE`/`FGONG`/`OSC` exports in `spyres.astero`, and plot tracks with `spyres.plotting`.

## Command-Line Utilities

The `spyres` CLI supports bundle management and verification workflows from a terminal:

- `spyres data`: Download, checksum-verify, inspect, and clean binary physics tables (`FMHELM01`, `FMKAP001`/`FMKAP002`, `FMDTRW01`, `FMCMSR01`, raw `rates_data`), `.safetensors` fixtures, and MESA `26.4.1` test bundles.
- `spyres trace`: Stream MESA-formatted `LOGS/history.data` logs while running a single star, binary, or astero test case.
- `spyres harness`: Execute the 106-case reference suite or regenerate `notes/audit/case_table.md`.
- `spyres diff mod`: Compare ASCII `.mod` files byte-for-byte or in IEEE-754 double precision.
- `spyres dashboard`: Generate or validate the port manifest and progress tables.
- `spyres plot`: Render MESA comparison and radial profile figures.

Continue to [Inlists & Models](../guides/inlists-and-models.md), [Custom Physics Hooks](../guides/custom-physics-hooks.md), or the [5-Minute Quickstart](quickstart.md).
