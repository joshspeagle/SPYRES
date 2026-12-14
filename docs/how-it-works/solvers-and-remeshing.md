# Solvers, Remeshing & Hydrodynamics

This page covers how `SPYRES` discretizes and advances 1D stars on CPU. Read [Stellar Structure](../concepts/stellar-structure.md) first for the physical conservation equations.

## 1. Staggered Grid and Coupled Henyey Solver

`StarModel` orders $\mathrm{nz}$ Lagrangian shells from surface (`k = 0`) to center (`k = nz - 1`). Shell masses satisfy $\Delta q_k = dm_k / M_\star$. Thermodynamic states ($\ln\rho_k$, $\ln T_k$, $X_{j,k}$) live at cell centers. Radius ($\ln r_k$), luminosity ($L_k$), velocity ($u_k$), and mixing fluxes live at outer faces.

- **Pre-step density reset**: Before each step (unless `u_flag` or `RSP_flag` is set), `set_rho_to_dm_div_dv_for_new_step` updates $\rho_k = dm_k / [\frac{4}{3}\pi(r_k^3 - r_{k+1}^3)]$. It sweeps outward from the core once on the first try (`star/private/evolve.f90:1854-1857`, `star/private/star_utils.f90:606-632`) so retries restore the reset density.
- **3-cell Jacobian (`StarAdOrder1`)**: `eval_equations` assembles the lower ($\mathbf{L}_k$), diagonal ($\mathbf{D}_k$), and upper ($\mathbf{U}_k$) blocks of $\mathbf{L}_k\,\delta\tilde{\mathbf{x}}_{k-1} + \mathbf{D}_k\,\delta\tilde{\mathbf{x}}_k + \mathbf{U}_k\,\delta\tilde{\mathbf{x}}_{k+1} = -\mathbf{F}_k$. It propagates derivatives with a 24-slot 3-cell dual stencil (`m1`, `00`, `p1`).
- **Energy forms (`eps_grav`, `hydro_energy`)**: Non-nuclear neutrino losses time-center when `non_nuc_neu_start` is active (`star/private/hydro_energy.f90:243`). Where `eos_frac_pc > 0`, `eps_grav` blends between base $(P,\rho,T)$ and Potekhin-Chabrier entropy forms using start-of-step $\Gamma$ (`star/private/eps_grav.f90:85-100`).
- **Backtracking and norms (`do_solver_work`)**: `solve_henyey_step` scales updates, enforces `Bdomain` bounds ($w_k \ge 0$, $\alpha_{\mathrm{RTI},k} \ge 0$), and backtracks (`adjust_correction`). It follows `max_tries` retry schedules and checks `sizequ` and `sizeB` norms (`star/private/star_solver.f90`, `star/private/solver_support.f90`).

## 2. Initialization, Remeshing, and Mass Adjustment

### Model Initialization Pathways

- **ZAMS catalog (`StarModel.from_zams`)**: Interpolates $Z = 0.02$ Zero-Age Main Sequence anchors (`0.51`, `1.0`, `2.0`, `3.0`, `4.0`, `5.0`, `10.0`, `15.0` $M_\odot$).
- **Pre-main-sequence polytropes (`StarModel.from_pre_ms`)**: Integrates hydrostatic balance outward from $T_c$ and solves for $\rho_c$ matching $M_\star$ (`star/private/pre_ms_model.f90`).
- **Upstream `.mod` and binary `.photo`**: `from_mod_file` and `from_mod_str` read ASCII `.mod` snapshots. `from_photo_bytes` restores internal `FMPHOTO2` (`v31`) buffers, while `photo_mesa` (`read_star_photo`, `trace_star_photo_restart`) reads and writes MESA `26.4.1` binary `.photo` files.

### Adaptive Remeshing and 3-Region Mass Adjustment

1. **Adaptive remesh (`do_adjust_mesh`, `remesh_split_merge`)**: Evaluates up to 50 repaired mesh functions (`P_function`, `T_function1`, `he4`, nuclear gradients, and `OtherMeshFunctionsHook`). It places cell faces and remaps abundances, temperature, kinetic energy, and angular momentum (`star/private/adjust_mesh.f90`). Split-merge AMR runs when `use_split_merge_amr` is active.
2. **Mass loss and accretion (`do_adjust_mass_step`)**: Applies super-Eddington wind caps (`max_wind`) and partitions three Lagrangian regions (`revise_q_and_dq`). It sets accreted composition (`get_xa_for_accretion`), remaps angular momentum (`set_omega_adjust_mass`), and adds `eps_mdot` (`star/private/adjust_mass.f90`).
3. **Stop conditions and `max_age` clipping (`do_check_limits`)**: Updates all 13 `phase_of_evolution` states (`star/private/star_utils.f90:2910-2969`). It also triggers target-hitting redos (`dt -> 0.5 * dt`) and applies graded `max_age` timestep clipping (`star/private/evolve.f90:1829-1929, 2079-2143`).

## 3. Energy Balance, Retries, and H211b Timesteps

After each converged step, `update_step_energy_conservation` audits total energy across internal, `Quad`-precision gravitational and kinetic, rotational, and turbulent terms (`star/private/evolve.f90:1101-1373`). Step sources (`adjust_mass`, `conv_premix`, `phase_separation`, `element_diffusion`, `op_split_burn`) combine with solve fluxes so `error_in_energy_conservation` catches leaks loudly.

Accepted steps smooth relative state changes over 5 points into $v_{c,n} = \|\delta\mathbf{x}_{\mathrm{smooth}}\|$. They then apply the Söderlind & Wang (2006) `H211b` ($b = 4$) digital filter (`star/private/timestep.f90`):

$$\frac{\Delta t_{n+1}}{\Delta t_n} = \left(\frac{v_{\mathrm{target}}}{v_{c,n}}\right)^{1/b} \left(\frac{v_{\mathrm{target}}}{v_{c,n-1}}\right)^{1/b} \left(\frac{\Delta t_n}{\Delta t_{n-1}}\right)^{-1/(2b)}.$$

## 4. HLLC Riemann Hydrodynamics and Radial Pulsation (`RSP`, `RSP2`)

- **Well-balanced spherical HLLC (`eval_riemann_profile`)**: Adds hydrostatic gravitational jumps $\Delta P_{\mathrm{grav}} = \frac{1}{2}(dm_k + dm_{k-1}) g_k / (4\pi r_k^2)$ to face pressures. Static profiles maintain zero contact velocity to machine precision ($\le 10^{-16}$). Coupled velocity `u_flag` and Duffell (2016) `RTI` mixing integrate directly into `StarAdOrder1` (`riemann_ad.rs`, `hydro_rti.rs`).
- **Standalone `RSP` and Henyey `RSP2`**: Implements static envelopes (`STAH`, `RELAX_ENV`), linear non-adiabatic `LINA` modes, and 5-equation nonlinear `HYD` cycles. Henyey `RSP2` evolves turbulent kinetic energy $e_t = w_k^2$ with optional quintic flux limiting (`star/private/hydro_rsp2.f90`, `star/private/hydro_rsp2_support.f90`). `remesh_for_rsp2` maps hydrostatic stars onto the anchor-temperature `RSP2` grid via Steffen (1990) monotonic splines.

=== "Python (Safe Rust CPU)"

    ```python
    import numpy as np
    from spyres import mtx, star

    # 1. Load a 4.0 Msun, Z = 0.02 ZAMS star and evolve 20 steps on CPU
    model = star.StarModel.from_zams(initial_mass=4.0, initial_z=0.02)
    reports = model.evolve(
        max_steps=20,
        do_remesh=False,
        op_split_burn=False,
        use_bcyclic=True,
        max_age=1.0e5,
    )
    row = model.history_row()
    print(f"Age = {row.star_age:.2e} yr, log10(L/Lsun) = {row.log_l:.4f}")

    # 2. Assemble the Henyey Jacobian and solve one Newton step with bcyclic
    sys_eq = model.eval_equations(include_chem=False)
    dx = mtx.solve_block_tridiagonal(
        sys_eq.lblk, sys_eq.dblk, sys_eq.ublk, sys_eq.equ, method="bcyclic"
    )
    assert dx.shape == np.asarray(sys_eq.equ).shape
    ```

=== "Safe Rust (`crates/spyres-star`)"

    ```rust
    use spyres_star::{
        StarControls, StarJobControls, extract_history_row, load_zams_model,
        star_evolve,
    };

    fn main() {
        let controls = StarControls {
            initial_mass: 4.0,
            initial_z: 0.02,
            max_age: 1.0e5,
            ..StarControls::default()
        };
        let mut model =
            load_zams_model(controls, StarJobControls::default()).unwrap();
        let reports =
            star_evolve(&mut model, 20, false, false, true).unwrap();
        let row = extract_history_row(&model).unwrap();
        println!("Steps = {}, log10(Tc) = {:.4}", reports.len(), row.log_center_t);
    }
    ```
