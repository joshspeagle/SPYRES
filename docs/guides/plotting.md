# Plotting and Diagnostics

MESA's `PGSTAR` relies on `PGPLOT` and X11 windows during evolution. `SPYRES` replaces those windows with headless `matplotlib` builders in `spyres.plotting` and `spyres.colors`.

Every builder returns `(fig, ax)` or `(fig, axes)` so you can annotate panels or export 300 dpi PNG and vector PDF files. All documentation figure standards follow [Brand & Drawing Rules](../design/brand.md#drawing-rules).

## Apply the Journal Plot Style

To apply the global publication style (`mesa_rc_params`), call `plotting.use_mesa_plot_style()`. Use `plotting.figsize` for single-column, double-column, or grid dimensions in inches.

```python
from spyres import plotting

plotting.use_mesa_plot_style()
rc = plotting.mesa_rc_params()
print(
    f"Single-column figsize = {plotting.figsize('single')}, "
    f"Double-column figsize = {plotting.figsize('double')}, "
    f"xtick.direction = {rc['xtick.direction']!r}"
)
```

## Plot HR, Central `T_c-rho_c`, and Kippenhahn Tracks

Three builders cover core single-star structure and evolutionary tracks:

- **`plotting.plot_hr_diagram`:** Plots $\log_{10}(L/L_\odot)$ against inverted $\log_{10}(T_{\mathrm{eff}}/\mathrm{K})$, with optional color mapping by a scalar such as $X_c$.
- **`plotting.plot_tc_rhoc_diagram`:** Plots $\log_{10}(T_c/\mathrm{K})$ against $\log_{10}(\rho_c/\mathrm{g\,cm^{-3}})$ with reference hydrogen, helium, and carbon ignition curves.
- **`plotting.plot_kippenhahn`:** Shades mixing zones and nuclear energy generation $\log_{10}(\epsilon_{\mathrm{nuc}})$ in mass coordinates $m/M_\odot$ against age (`Myr`).

```python
import matplotlib.pyplot as plt
import numpy as np
from spyres import plotting, star

model = star.StarModel.from_zams(initial_mass=2.0, initial_z=0.02)
n_steps, n_grid = 5, 80
q_grid = np.linspace(0.01, 1.0, n_grid)

ages_myr, log_teff, log_l, log_rhoc, log_tc, xc = [], [], [], [], [], []
mass_grid = q_grid * 2.0
mix_grid = np.zeros((n_grid, n_steps))
eps_grid = np.zeros((n_grid, n_steps))

for i in range(n_steps):
    if i > 0:
        model.evolve_step(do_remesh=False, use_bcyclic=True)
    row = model.history_row()
    ages_myr.append(row.star_age * 1.0e-6)
    log_teff.append(row.log_teff)
    log_l.append(row.log_l)
    log_rhoc.append(row.log_center_rho)
    log_tc.append(row.log_center_t)
    xc.append(row.center_h1)

    q_inc = np.asarray(model.q)[::-1]
    mix_grid[:, i] = np.interp(q_grid, q_inc, np.asarray(model.mixing_type)[::-1])
    eps_grid[:, i] = np.log10(
        np.maximum(np.interp(q_grid, q_inc, np.asarray(model.eps_nuc)[::-1]), 1.0)
    )

fig1, _ = plotting.plot_hr_diagram(np.array(log_teff), np.array(log_l), color_val=np.array(xc))
plt.close(fig1)

fig2, _ = plotting.plot_tc_rhoc_diagram(np.array(log_rhoc), np.array(log_tc))
plt.close(fig2)

fig3, _ = plotting.plot_kippenhahn(
    np.array(ages_myr), mass_grid, mix_grid, eps_nuc_grid=eps_grid
)
plt.close(fig3)
print("Rendered HR, Tc-rhoc, and Kippenhahn diagnostic figures.")
```

## Plot Asteroseismology and Synthetic Photometry

Use `spyres.plotting`, `spyres.astero`, and `spyres.colors` for oscillation diagnostics and Kurucz photometry:

- **`plotting.plot_propagation_diagram`:** Plots Brunt-Vaisala buoyancy frequency $N(r)$ and Lamb acoustic frequencies $S_\ell(r)$ against fractional radius $r/R_\star$.
- **`plotting.plot_echelle_diagram`:** Plots mode frequencies $\nu_{n\ell}$ against $\nu_{n\ell} \bmod \Delta\nu$, comparing uncorrected and surface-corrected modes (`astero.eval_surface_correction`).
- **`plotting.plot_separation_ratios`:** Plots 5-point core-probing frequency ratios $r_{010}(\nu)$ and $r_{02}(\nu)$ with error bars.
- **`colors.eval_sed` and `colors.eval_colors`:** Computes Kurucz (2003) emergent surface spectra and synthetic Johnson `UBVRIJM` magnitudes.

See [Asteroseismology](../concepts/asteroseismology.md) and [Opacities and Atmospheres](../concepts/opacities-and-atmospheres.md) for physical definitions.

```python
import matplotlib.pyplot as plt
import numpy as np
from spyres import astero, colors, plotting, star

model = star.StarModel.from_zams(initial_mass=1.0, initial_z=0.02)
r_cm = np.asarray(model.r)
cs_cm_s = np.asarray(model.csound)

# 1. Asteroseismic propagation, surface correction, echelle, and ratio plots
fig_prop, _ = plotting.plot_propagation_diagram(
    r_cm / r_cm[0], np.asarray(model.brunt_n2), cs_cm_s, r_cm, nu_max_uhz=3090.0
)
plt.close(fig_prop)

orders = np.arange(17, 23, dtype=np.float64)
l0_obs = 135.0 * (orders + 1.44)
l1_obs = 135.0 * (orders + 0.50 + 1.42)
l2_obs = l0_obs - 9.0
sigs = np.full_like(l0_obs, 0.2)

n_ord = np.arange(14, 26, dtype=np.float64)
nu_mod = 135.0 * (n_ord + 1.45)
inertia = 1.0e-7 * np.exp((3100.0 - nu_mod) / 1000.0)
sigma = np.full_like(nu_mod, 0.15)
nu_obs = nu_mod - 1.2 * ((nu_mod / 3090.0) ** 3) / inertia
corr = astero.eval_surface_correction(
    "combined", nu_obs, sigma, nu_mod, inertia, nu_max=3090.0
)
chi2_corr = astero.eval_astero_chi2(
    nu_obs, sigma, corr["nu_corrected"], [], [], []
)["chi2_frequencies"]

fig_ech, _ = plotting.plot_echelle_diagram(
    l0_obs, sigs, delta_nu=135.0, model_freqs_uncorr=l0_obs + 3.0, model_freqs_corr=l0_obs + 0.1
)
plt.close(fig_ech)

r010 = astero.eval_ratios_r01_r10(l0_obs, sigs, l1_obs, sigs)
r02, sig_r02 = astero.eval_ratios_r02(l0_obs, sigs, l1_obs, sigs, l2_obs, sigs)
fig_rat, _ = plotting.plot_separation_ratios(
    l0_obs[1:-1],
    r010["r01"],
    r010["sig_r01"],
    r010_model=r010["r01"],
    freqs_r02=l0_obs[1:],
    r02_obs=r02,
    r02_sigmas=sig_r02,
    r02_model=r02,
)
plt.close(fig_rat)

# 2. Synthetic Kurucz SED and Johnson UBVRIJM photometry
wave_aa, flux_cgs = colors.eval_sed(
    teff=float(model.teff),
    log_g=4.44,
    metallicity=0.0,
    r=float(r_cm[0]),
)
mags_vega = colors.eval_colors(
    teff=float(model.teff),
    log_g=4.44,
    metallicity=0.0,
    r=float(r_cm[0]),
    mag_system="Vega",
)
print(
    f"chi^2={chi2_corr:.2e}, SED bins={len(wave_aa)}, "
    f"V={float(mags_vega[2]):.3f} mag, B-V={float(mags_vega[1] - mags_vega[2]):.3f} mag"
)
```

![Synthetic Kurucz SED and Johnson filter curves](../assets/figures/colors_kurucz_sed_johnson.png)

*Figure 1: Left shows Kurucz (2003) spectra at $T_{\mathrm{eff}} = 5920\,\mathrm{K}$ ($[\mathrm{M/H}] = 0.0$) and $5770\,\mathrm{K}$ ($[\mathrm{M/H}] = -0.4$). Johnson $B$, $V$, and $R$ filter passbands are overlaid. Right shows Safe Rust $(B - V)$ indices across $T_{\mathrm{eff}} \in [5760, 5990]\,\mathrm{K}$ at $\log g = 4.25$. Generated by `scripts/docs/figures/build_docs_figures.py` (`wave2.py`) with default options on 2026-12-05.*

## Render Saved `PGSTAR`, `PGBINARY`, and `Grid` Panels

File-based builders in `spyres.plotting` read saved `history.data`, `binary_history.data`, `profileN.data`, and MESA guide curves without recomputing physics. Any comparison panel annotates the candidate run alongside the reference source.

| Workflow | Python Entry Points | CLI Subcommand |
| :--- | :--- | :--- |
| Case vs MESA reference | `plot_case_comparison` | `spyres plot compare <case> --out <png>` |
| Kippenhahn and RTI | `plot_history_kippenhahn`, `plot_profile_kippenhahn`, `plot_rti_history` | `spyres plot kipp` / `spyres plot rti` |
| Radial profiles | `plot_trho_profile`, `plot_power_profile`, `plot_abundance_profile`, `plot_mixing_profile`, `plot_dynamo_profile`, `plot_network_chart`, `plot_production_profile` | `spyres plot profile <file> --panel <name>` |
| Tracks, CMD, text summary | `plot_history_track`, `plot_dpg_dnu`, `plot_color_magnitude`, `plot_text_summary` | `spyres plot track` / `cmd` / `text-summary` |
| `Grid<N>` layouts | `plot_pgstar_grid`, `render_case_panels` | `spyres plot grid --inlist <file>` |
| Binary `pgbinary` panels | `plot_pgbinary_orbit`, `plot_pgbinary_star`, `plot_pgbinary_summary_history`, `plot_pgbinary_panels` | `spyres plot binary --binary-history <file>` |

Run saved-output and live-watch workflows from the terminal with `spyres plot`:

```bash
spyres plot compare 1.3M_ms_high_Z --out compare_1.3M.png
spyres plot compare evolve_both_stars --spyres-dir out_binary/ --out compare_bin.png
spyres plot profile LOGS/profile1.data --panel trho --out trho_profile1.png
spyres plot profile LOGS/profile1.data --panel dynamo --out dynamo_profile1.png
spyres plot kipp --history LOGS/history.data --yaxis mass --show-luminosities --out kipp.png
spyres plot track LOGS/history.data --preset dPg_dnu --out dpg_dnu.png
spyres plot cmd LOGS/history.data --x1 abs_mag_B --x2 abs_mag_V --y abs_mag_V --out cmd.png
spyres plot binary --binary-history binary_history.data --out pgbinary_panels.png
spyres plot grid --inlist inlist_pgstar --history LOGS/history.data --profile LOGS/profile1.data --out grid1.png
spyres plot watch LOGS/ --out-dir live_frames/ --panels HR,TRho,Text_Summary1 --poll-interval 1.0
```

Call the Python builders directly when you want to inspect or customize `(fig, ax)` objects:

```python
import matplotlib.pyplot as plt
from spyres import plotting
from spyres.testing.harness import _reference_paths

ref_star = _reference_paths.resolve_full_reference_history_path(
    "star", "1.3M_ms_high_Z"
)
ref_bin = _reference_paths.resolve_full_reference_history_path(
    "binary", "evolve_both_stars"
)
assert ref_star is not None and ref_bin is not None

fig_cmp, axes_cmp = plotting.plot_case_comparison(
    "1.3M_ms_high_Z",
    suite="star",
    spyres_history=ref_star,
    mesa_history=ref_star,
)
plt.close(fig_cmp)

fig_kipp, _ = plotting.plot_history_kippenhahn(
    ref_star, xaxis="star_age", yaxis="q", log_xaxis=True
)
plt.close(fig_kipp)

fig_trk, _ = plotting.plot_history_track(
    ref_star, preset="HR", ref_history_path=ref_star
)
plt.close(fig_trk)

fig_ts, _ = plotting.plot_text_summary(ref_star)
plt.close(fig_ts)

fig_orb, _ = plotting.plot_pgbinary_orbit(ref_bin)
plt.close(fig_orb)

fig_sum, _ = plotting.plot_pgbinary_summary_history(
    ref_bin, mesa_binary_history=ref_bin
)
plt.close(fig_sum)
print("Rendered comparison, Kippenhahn, track, text-summary, orbit, and binary summary figures:", axes_cmp.shape)
```

Two file-column rules apply to saved diagnostics:

- **Binary eccentricity fallback:** If `eccentricity` is omitted, `plot_pgbinary_orbit` recovers Keplerian eccentricity from `J_orb`, `star_1_mass`, `star_2_mass`, and `binary_separation` (`binary/private/binary_utils.f90:190-191`). If both are missing, it raises `MissingOrbitColumnsError`, and `plot_pgbinary_panels` leaves the orbit cell unplotted.
- **Inlist-driven rendering:** `plotting.render_case_panels` renders every panel enabled in `&pgstar` or `&pgbinary` and records `rendered`, `partial`, `unavailable`, or `unsupported` status per `PanelResult`. Pass `strict=True` to raise `PanelUnavailableError` when required columns are absent.

## Stream Live Evolution Frames

To render figures during evolution without X11, attach `plotting.LiveEvolutionPlotter` as an `extras` object or poll `LOGS/` with `plotting.watch_logs`. Each frame writes atomically through a temporary file rename and closes its Matplotlib figure in a `finally` block.

```python
import pathlib
import shutil
import tempfile
from spyres import plotting
from spyres.testing.harness import _reference_paths

ref_star = _reference_paths.resolve_full_reference_history_path(
    "star", "1.3M_ms_high_Z"
)
assert ref_star is not None

with tempfile.TemporaryDirectory() as tmp:
    logs_dir = pathlib.Path(tmp) / "LOGS"
    out_dir = pathlib.Path(tmp) / "frames"
    logs_dir.mkdir(parents=True)
    shutil.copyfile(ref_star, logs_dir / "history.data")

    plotter = plotting.LiveEvolutionPlotter(
        out_dir,
        logs_dir=logs_dir,
        panels=("HR", "TRho", "Text_Summary1"),
        file_cnt=1,
        dpi=100,
    )
    assert plotter.extras_finish_step({"model_number": 1}) == "keep_going"
    print(f"Emitted {len(plotter.frames)} live frame(s), latest={plotter.frames[0].latest_path.name}")
```

For the full mapping of upstream `pgstar.defaults`, `pgbinary.defaults`, and `astero_pgstar.defaults` panels, see [PGSTAR Coverage](../benchmarks/pgstar-coverage.md) and [I/O, Plotting, and Benchmark API](../reference/api/io-plotting.md).
