# MESA I-VI Comparison-Figure Roadmap (`#173`)

`SPYRES` tracks future validation figures spanning the six MESA instrument papers under [Issue #173](https://github.com/joshspeagle/SPYRES/issues/173) and [Issue #140](https://github.com/joshspeagle/SPYRES/issues/140). Each added figure must run canonical Rust `"strict"` code on unmodified MESA `26.4.1` inlists. It must also overplot MESA `26.4.1` reference outputs from the same case.

## Removal of the Pre-Audit Synthetic Atlas (`#142`)

An earlier `18`-figure gallery and its synthetic numerical landmark table were removed in `#142`. Several single-kernel panels evaluated `eos`, `kap`, `turb`, `auto_diff`, or ZAMS endpoints. However, the evolutionary tracks, giant-planet histories, `dedt` residuals, and cooling delays plotted static arrays or closed-form curves. None ran evolutionary steps or compared against MESA outputs. Keeping synthetic figures without `"Schematic"` labels or MESA `26.4.1` references (`notes/audit/case_table.md`) would misstate current capabilities.

---

## Planned MESA `26.4.1` Overplot Deliverables (`#173`)

Candidate MESA I-VI overplot figures await diagnostic figure builders tracked under `#173`. See [Live Progress Dashboard](progress-dashboard.md), [Declared Known Gaps](known-gaps.md), and [Port Coverage Map](coverage-map.md) for current case and routine status:

| Instrument Paper | Planned Real-Data Overplot Diagnostics | Related `#140` / `#173` Scope | Current Kernel & Data Status |
| :--- | :--- | :--- | :--- |
| **MESA I** ([Paxton et al. 2011](https://doi.org/10.1088/0067-0049/192/1/3)) | EOS/kap $(\log_{10}\rho, \log_{10} T)$ regime maps; $1\,M_\odot$ HR and $(\log_{10}\rho_c, \log_{10} T_c)$ tracks; Kippenhahn evolution | `#151`-`#155`, `#161`, `#173` | Pointwise `eos.get_pc_alfa`, `kap`, and ZAMS catalog evaluate locally; saved-output HR and Kippenhahn builders plot `history.data` / `profileN.data` runs |
| **MESA II** ([Paxton et al. 2013](https://doi.org/10.1088/0067-0049/208/1/4)) | Irradiated giant-planet contraction; solar/red-giant $\Delta P_1$ mixed modes; $15\,M_\odot$ Spruit-Tayler dynamo; CCSN infall profiles | `#152`, `#158`, `#170`, `#171`, `#173` | `astero` scaling/ratios, `ADIPLS` mode solver, and `star` wind/rotation formulas run locally; see [Module Scorecard](module-scorecard.md) for GYRE/routine status |
| **MESA III** ([Paxton et al. 2015](https://doi.org/10.1088/0067-0049/220/1/15)) | Binary RLOF tracks (`double_bh`, `star_plus_point_mass`); weak Urca shells; HLLC shock and Duffell RTI mixing | `#152`, `#160`, `#161`, `#173` | Pointwise RLOF rates, Kerr spin, and HLLC Riemann face fluxes run alongside `spyres plot binary` and `spyres plot rti` builders |
| **MESA IV** ([Paxton et al. 2018](https://doi.org/10.3847/1538-4365/aaa5a8)) | Convective premixing core boundaries; Burgers diffusion and radiative levitation; `RSP` Petersen period ratios and nonlinear light curves | `#155`, `#156`, `#161`, `#173` | Pointwise diffusion/crystallization and saved-output `RSP` diagnostics run in `spyres.star`; monochromatic `op_radacc` routine comparison is tracked on [Module Scorecard](module-scorecard.md) |
| **MESA V** ([Paxton et al. 2019](https://doi.org/10.3847/1538-4365/ab2241)) | `RSP` work integrals; time-centered `dedt` energy conservation residuals vs. `eps_grav`; $0.6\,M_\odot$ WD crystallization and ${}^{22}\mathrm{Ne}$ cooling delays | `#152`, `#156`, `#161`, `#173` | `Skye`/`PC` EOS and `RSP` flux diagnostics run locally alongside `notes/audit/case_table.md` and [Module Scorecard](module-scorecard.md) |
| **MESA VI** ([Jermyn et al. 2023](https://doi.org/10.3847/1538-4365/acae8d)) | Steady Cox MLT vs. `TDC` transient convergence; `DualOrder1` forward-AD accuracy vs. finite differences; `Skye` crystallization profiles | `#155`, `#157`, `#173` | Local `turb.set_mlt`/`set_tdc`, `auto_diff.DualOrder1`, and `eos.eval_skye_eos_zones` evaluate locally alongside `notes/audit/case_table.md` |

---

## Inspecting Real MESA `26.4.1` Reference Histories for Overplots

Future validation builders under `#173` compare Rust `"strict"` logs against committed MESA `26.4.1` histories. Use `spyres.testing.compare.history_types` and `spyres.testing.compare.history_compare` instead of static arrays:

```python
from spyres.testing.compare import history_types
from spyres.testing.harness import case_manifest

hist_path = (
    case_manifest.repo_root()
    / "tests"
    / "fixtures"
    / "golden"
    / "star_test"
    / "history.data"
)
tbl = history_types.load_history_file(hist_path)
assert tbl.mesa_version_number == "r26.4.1"
print(
    f"Loaded {hist_path.name} ({tbl.mesa_version_number}): "
    f"{tbl.num_rows} rows, final log_L={float(tbl.columns['log_L'][-1]):.6f}"
)
```
