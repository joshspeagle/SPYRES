# Custom Physics Hooks

In Fortran MESA, customizing a run requires editing `run_star_extras.f90` or `run_binary_extras.f90` and recompiling. In `SPYRES`, you write standard Python loops or Rust traits around `StarModel`, `BinarySystem`, and standalone microphysics modules without recompiling.

## Replace `extras_check_model` and `extras_finish_step`

Step evolution in a Python loop around `model.evolve_step`. Inspect profile arrays (`t`, `rho`, `xa`, `brunt_n2`) or `history_row()`, and break on your stopping rule.

```python
import numpy as np
from spyres import constants, star

model = star.StarModel.from_zams(initial_mass=2.0, initial_z=0.02)
model.set_evolve_controls(mesh_delta_coeff=1.0, varcontrol_target=1.0e-4)

extra_history = []
for step in range(1, 10):
    report = model.evolve_step(do_remesh=False, use_bcyclic=True)
    row = model.history_row()

    # Custom diagnostic: mass-weighted mean sound speed and convective core mass
    dm = np.asarray(model.dm)
    cs_mean = float(np.sum(dm * np.asarray(model.csound)) / model.mstar)
    conv_mask = np.asarray(model.gradr) > np.asarray(model.grada)
    m_conv_core_msun = (
        float(np.asarray(model.m)[conv_mask].max() / constants.MSUN)
        if np.any(conv_mask)
        else 0.0
    )
    extra_history.append(
        {
            "step": step,
            "age_yr": row.star_age,
            "cs_mean_cm_s": cs_mean,
            "m_conv_core_msun": m_conv_core_msun,
        }
    )

    # Custom stopping condition: stop once central hydrogen drops by 5e-5
    if row.center_h1 < 0.70 - 5.0e-5:
        print(
            f"Custom termination triggered at step {step}: "
            f"age={row.star_age:.3e} yr, X_c={row.center_h1:.6f}, "
            f"M_cc={m_conv_core_msun:.3f} Msun"
        )
        break
```

## Control Mixing and Step Sub-Stages

To override mixing or boundary logic per step, drive each sub-stage on `StarModel` directly:

1. Call `save_old_values()`, `save_start_values()`, and `record_start_of_step_energy_integrals()` to snapshot the step state (`star/private/evolve.f90:427-436`).
2. Call `update_mixing(dt, ...)` to update convective boundaries and overshoot diffusivities.
3. Call `do_conv_premix(max_iters=10)` or `add_predictive_mixing(...)` for convective premixing or predictive mixing helpers (see [Known Gaps](../benchmarks/known-gaps.md)).
4. Call `step_struct_burn_mix(dt, ...)` to run a coupled Henyey step and obtain a `HenyeySolverReport`.
5. Call `set_primary_state(...)` and `eval_hydro_vars()` whenever you modify `lnd`, `ln_t`, `ln_r`, `lum`, `dq`, or `xa` manually.

```python
from spyres import star

mix_model = star.StarModel.from_zams(initial_mass=1.0, initial_z=0.02)

# Save start-of-step state and apply exponential core overshooting (f = 0.016)
mix_model.save_old_values()
mix_model.save_start_values()
mix_model.record_start_of_step_energy_integrals()
n_conv_bdy = mix_model.update_mixing(
    dt=1.0e5 * 3.15576e7,
    overshoot_f=0.016,
    overshoot_f0=0.004,
    scheme="exponential",
)
henyey_rep = mix_model.step_struct_burn_mix(
    dt=1.0e5 * 3.15576e7,
    op_split_burn=False,
    use_bcyclic=True,
    overshoot_f=0.016,
    overshoot_f0=0.004,
)
print(
    f"Custom step converged={henyey_rep.converged} in {henyey_rep.iterations} Newton iterations "
    f"(max_res={henyey_rep.max_residual:.2e}, conv boundaries={n_conv_bdy})"
)
```

## Evaluate Microphysics Hooks Directly

You can invoke EOS, opacity, atmosphere, neutrino, nuclear network, and convection routines standalone on CPU for custom tables or sensitivity sweeps.

### Equation of State (`eos_dt_get`, `eos_pt_get`)

Evaluate thermodynamic variables from $(\rho, T)$ with `eos.eos_dt_get`, or invert $(P_{\mathrm{gas}}, T)$ back to density with `eos.eos_pt_get`. See [Equations of State](../concepts/equations-of-state.md) for regime blending details.

```python
import numpy as np
from spyres import chem, eos

cids = (chem.get_nuclide_index("c12"), chem.get_nuclide_index("o16"))
xa_co = np.array([0.50, 0.50], dtype=np.float64)
dt_out = eos.eos_dt_get(
    rho=1.0e6, temp=1.0e7, chem_id=cids, xa=xa_co, use_skye=True, backend="rust"
)
pgas_target = float(np.exp(dt_out.res[eos.I_LN_PGAS]))
pt_out = eos.eos_pt_get(
    pgas=pgas_target,
    temp=1.0e7,
    chem_id=cids,
    xa=xa_co,
    use_skye=True,
    backend="rust",
)
print(f"Recovered log10(rho) = {pt_out.log10_rho:.12f}")
```

### Opacity, Atmospheres, and Thermal Neutrinos (`kap_get`, `atm.eval_table`, `neu_get`)

Compute composite Rosseland opacities, tabulated photosphere boundary conditions, and thermal neutrino cooling rates directly with analytical derivatives. See [Opacities and Atmospheres](../concepts/opacities-and-atmospheres.md).

```python
import numpy as np
from spyres import atm, constants, kap, net, neu

info_kap = net.get_net_info("basic.net")
xa_solar = np.array(
    [0.70, 3.0e-5, 0.28, 0.0034, 0.001, 0.0096, 0.002, 0.0039702],
    dtype=np.float64,
)
kap_out = kap.kap_get(
    np.asarray(info_kap.chem_id), xa_solar, log_rho=-5.0, log_t=6.0, zbase=0.02
)
surf = atm.eval_table(
    luminosity=constants.LSUN,
    r=constants.RSUN,
    m=constants.MSUN,
    cgrav=constants.STANDARD_CGRAV,
    table_id=atm.ATM_TABLE_PHOTOSPHERE,
    z=0.0179,
    skip_partials=False,
    teff=5777.0,
)
res_neu = neu.neu_get(
    t=1.0e9,
    log10_t=9.0,
    rho=1.0e6,
    log10_rho=6.0,
    abar=12.0,
    zbar=6.0,
    backend="rust",
)
print(
    f"kappa={kap_out.kap:.4e} cm^2/g, lnT_surf={surf.ln_t:.4f}, "
    f"d_eps_neu/dT={res_neu.total.d_t:.4e}"
)
```

### Mixing-Length and Time-Dependent Convection (`turb.set_mlt`, `turb.set_tdc`)

Call `turb.set_mlt` for steady mixing-length temperature gradients or `turb.set_tdc` for Kuhfuss (1986) time-dependent convection. See [Mixing and Rotation](../concepts/mixing-and-rotation.md).

```python
from spyres import turb

mlt_out = turb.set_mlt(
    turb.MltParams(option=turb.MltOption.COX, mixing_length_alpha=2.0),
    turb.MltInputs(
        chi_t=1.0,
        chi_rho=1.0,
        cp=2.0e8,
        grav=2.7e4,
        lambda_=1.5e9,
        rho=1.0e-5,
        p=1.0e8,
        t=1.0e5,
        opacity=1.0,
        gradr=0.45,
        grada=0.40,
        gradl=0.40,
    ),
    backend="rust",
)
tdc_out = turb.set_tdc(
    turb.TdcParams(mixing_length_alpha=2.0, dt=15.0, conv_vel_start=1.0e4),
    turb.TdcInputs(
        chi_t=1.0,
        chi_rho=1.0,
        gradr=0.45,
        r=7.0e10,
        p=1.0e8,
        t=1.0e5,
        rho=1.0e-5,
        dv=1.0e15,
        cp=2.0e8,
        opacity=1.0,
        scale_height=1.5e9,
        gradl=0.40,
        grada=0.40,
        eq_div_w=1.0e-1,
        grav=2.7e4,
        energy=1.0e13,
    ),
)
print(f"MLT gradT={mlt_out.grad_t:.4f}, TDC gradT={tdc_out.output.grad_t:.4f}")
```

### Scale Nuclear Reaction Rates (`rate_factors` and `weak_rate_factor`)

To vary individual nuclear reaction rates, pass a `rate_factors` array matching `net_info.num_reactions` to `net.eval_net`, `net.burn_1_zone`, or `net.burn_1_zone_const_p`. Pass `weak_rate_factor` to scale all weak rates together. See [Nuclear Burning](../concepts/nuclear-burning.md).

```python
import numpy as np
from spyres import chem, net

net_info = net.get_net_info("basic.net")
idx_cag = net_info.reaction_names.index("r_c12_ag_o16")

xa_burn = np.array([0.0, 0.0, 0.50, 0.25, 0.0, 0.25, 0.0, 0.0], dtype=np.float64)
comp = chem.get_composition_info(net_info.chem_id, xa_burn)

for scale_cag in (0.5, 1.0, 2.0):
    factors = np.ones(net_info.num_reactions, dtype=np.float64)
    factors[idx_cag] = scale_cag

    out = net.eval_net(
        "basic.net",
        x=xa_burn,
        temp=2.2e8,
        rho=1.0e4,
        abar=float(comp.abar),
        zbar=float(comp.zbar),
        z2bar=float(comp.z2bar),
        ye=float(comp.ye),
        rate_factors=factors,
    )
    print(
        f"12C(a,g)16O factor = {scale_cag:.1f}x: "
        f"eps_nuc = {out.eps_nuc:.4e} erg/g/s, dX(16O)/dt = {out.dxdt[5]:.4e} s^-1"
    )
```

## Replace `run_binary_extras.f90` (`BinaryExtras` and Orbital Loops)

In Safe Rust (`spyres_binary`), implement `BinaryExtras` to supply custom winds (`other_wind_msun_yr`) or stopping rules (`finish_step`). Pass that trait into `BinarySystem::step_with_extras` or `BinarySystem::try_step_with_extras`.

```rust
use spyres_binary::{BinaryExtras, BinaryExtrasAction, BinarySystem};
use spyres_star::{StarError, StarModel};

struct ConstantWindExtras {
    mdot_msun_yr: f64,
    max_steps: usize,
}

impl BinaryExtras for ConstantWindExtras {
    fn other_wind_msun_yr(
        &mut self,
        _star: &StarModel,
        _star_idx: usize,
        ignore_rlof_flag: bool,
    ) -> Result<Option<f64>, StarError> {
        if ignore_rlof_flag {
            return Ok(Some(0.0));
        }
        Ok(Some(-self.mdot_msun_yr))
    }

    fn finish_step(&mut self, binary: &mut BinarySystem) -> BinaryExtrasAction {
        if binary.model_number >= self.max_steps {
            BinaryExtrasAction::Terminate(String::from("MaxStepsReached"))
        } else {
            BinaryExtrasAction::KeepGoing
        }
    }
}
```

From Python, step `binary.BinarySystem` inside a loop and inspect orbital parameters or evaluate standalone Roche-lobe and RLOF kernels (`binary.eval_rlobe`, `binary.eval_ritter_mdot_thin`). See [Binaries](../concepts/binaries.md) and [Binary API](../reference/api/binary.md).

```python
from spyres import binary, constants, star

donor = star.StarModel.from_zams(initial_mass=2.0, initial_z=0.02)
sys_bin = binary.BinarySystem.from_point_mass(
    donor,
    companion_mass_msun=5.0,
    initial_period_days=1.5,
    eccentricity=0.05,
    is_black_hole=True,
    initial_bh_spin=0.2,
)
dt_taken, retries = sys_bin.step(100.0 * constants.SECYER)

rl_d = binary.eval_rlobe(
    2.0 * constants.MSUN, 1.4 * constants.MSUN, 6.5 * constants.RSUN, backend="rust"
)
mdot_thin = binary.eval_ritter_mdot_thin(
    2.0 * constants.MSUN,
    1.4 * constants.MSUN,
    1.001 * rl_d,
    rl_d,
    2.0e-7,
    2.5e5,
    6500.0,
    0.61,
    backend="rust",
)
print(
    f"step={sys_bin.model_number}, dt={dt_taken / constants.SECYER:.1f} yr, "
    f"P={sys_bin.period / 86400.0:.4f} d, retries={retries}, "
    f"R_L={rl_d / constants.RSUN:.2f} Rsun, mdot_thin={mdot_thin:.2e} g/s"
)
```
