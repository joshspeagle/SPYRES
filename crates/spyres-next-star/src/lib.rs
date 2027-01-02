// SPDX-License-Identifier: GPL-3.0-or-later
//! The first real star on the clean-slate `spyres` engine (`v0.3.0` lab,
//! `#2222`).
//!
//! A main-sequence star evolved from a captured frozen-engine model with
//! oracle microphysics and new-engine numerics, written against the
//! engine interfaces (`docs/design/spyres-engine-interfaces.md`). The
//! crate began as a copy of the toy star (`spyres-next-toy`) with its
//! analytic physics replaced.
//!
//! | Module | Contents | Engine trait | Status |
//! | :-- | :-- | :-- | :-- |
//! | microphysics | frozen EOS, opacity, neutrinos (`spyres-next-micro`) | `Eos`, `Opacity`, `Neutrino` | borrowed (oracle) |
//! | [`network`] | compiled network (`spyres-next-net`, `#2228`; `basic.net` run so far), backward-Euler split burn | `BurnIntegrator` | rates borrowed; integration new |
//! | [`species`] | species table from the network: names, integer `A`, `Z`, indices read by name | - | new |
//! | [`atm`] | grey Eddington `T(tau)` with fixed opacity at the centre of cell 0 | - | new; MESA `T_tau`/`Eddington`/`fixed` equivalent |
//! | [`mlt`] | Henyey mixing-length theory, Schwarzschild or Ledoux criterion | kernel | new |
//! | [`physics`] | Lagrangian hydrostatic structure rows, total-energy form | `Physics`, `RowContributor` | new |
//! | [`burn`], [`mixing`] | split burning and convective mixing (no `D` floor by default) | `BurnCoupling`, `Transport` | new |
//! | [`mixstages`], [`mixinfo`], [`overshoot`], [`glitches`] | MESA's mixing table: convective boundaries, exponential or step overshooting, glitch removal and `min_D_mix` (off by default) | in [`mixing`] | new; checked against the frozen routines |
//! | [`gradt_excess`] | MESA's MLT++ (`okay_to_reduce_gradT_excess`, off by default): the boost fraction from the start model, held per try, and the reduced superadiabatic excess at each face | in [`physics`] | new; checked against MESA probe values |
//! | [`ledoux`], [`ledoux_term`] | MESA's smoothed Ledoux composition term, held per try | in [`mixing`] | new |
//! | mesh | none: the starting mesh is kept (`FixedMesh`) | `Mesh` | **missing** |
//! | [`time`] | backward Euler, MESA-like varcontrol controller or a dt schedule, Newton policies, Lie splitting | `Integrator`, `Controller`, ... | new |
//! | winds | none | - | **missing** (MESA runs Reimers, about 1e-12 Msun/yr here) |
//! | [`run`] | evolution from a captured start state, history output | | |
//! | [`snap`] | plain-number encoding of component memory for restart snapshots | `Component::snapshot` | new |

#![forbid(unsafe_code)]
#![allow(clippy::many_single_char_names)]
#![allow(clippy::manual_midpoint)]

pub mod accretion;
pub mod accuracy;
pub mod adjust_net;
pub mod alpha_mlt;
pub mod amr;
pub mod atm;
pub mod binary_diag;
pub mod block_solve;
pub mod burn;
pub mod cgrav;
pub mod compose;
pub mod consts;
pub mod conv_speed;
mod dense;
pub mod diag;
pub mod dual;
pub mod edge;
pub mod element_diffusion;
pub mod eps_mdot;
pub mod error;
pub mod extend_net;
pub mod extra_heat;
pub mod glitches;
pub mod gradt_excess;
pub mod gravity_darkening;
pub mod hooks;
pub mod init_initial_model;
pub mod init_mod;
pub mod init_prems;
pub mod init_zams;
pub mod irradiation;
pub mod ledoux;
pub mod ledoux_term;
pub mod linear;
pub mod mesa_limits;
pub mod mesa_plan;
pub mod mix_heat;
pub mod mixinfo;
pub mod mixing;
pub mod mixstages;
pub mod mlt;
pub mod model_build;
pub mod network;
pub mod not_reached;
pub mod omega_mix;
pub mod omega_step;
pub mod opsplit;
pub mod overshoot;
pub mod phase_separation;
pub mod photosphere;
pub mod physics;
pub mod predictive;
pub mod predictive_trial;
pub mod premix;
pub mod premix_cells;
pub mod prems_relax;
pub mod pulse_atm;
pub mod receipts;
pub mod recipe;
pub mod refine;
pub mod relax;
pub mod relax_core;
pub mod relax_omega;
pub mod relax_ops;
pub mod relax_profiles;
pub mod relax_surface;
pub mod remesh;
pub mod report;
pub mod response;
pub mod riemann;
pub mod rotation;
pub mod rotation_coeffs;
pub mod rotation_follow;
pub mod rotation_hook;
pub mod rotation_mass;
pub mod rotation_mesh;
pub mod rotation_relax;
pub mod rotation_run;
pub mod rotation_surface;
pub mod rowmicro;
pub mod rti;
pub mod run;
pub mod safeguards;
pub mod sig_limit;
pub mod snap;
pub mod species;
pub mod sticky;
pub mod stops;
pub mod surface;
pub mod surface_irradiated;
pub mod surface_solve;
pub mod surface_table;
pub mod tdc;
pub mod tdc_hold;
pub mod time;
pub mod velocity;
pub mod wind_mesh;
pub mod winds;
pub mod write_mod;
pub mod xa_limits;

pub use error::ToyError as StarError;
pub use recipe::{StarConfig, StarRecipe};

/// What this recipe leaves out or simplifies whatever the settings; the
/// run record writes these after the lines of [`missing`] that depend on
/// the run's settings.
pub const MISSING: &[&str] = &[
    "composition: burn and mixing coupled implicitly, then the structure (Lie split); MESA couples all in one Newton",
    "burn: backward Euler at rho, T extrapolated linearly from the previous step (start-of-step on the first); eps_nuc in the structure solve at the iterate",
    "mixing: diffusion D = D_MLT implicit, split",
    "network: species and their count from the network (species.rs); compose::SIZES (4 to 29 and 80) use fixed-size kernels and any other count dispatches to solve_dyn",
    "stops: xa_central_lower_limit (h1), log_L_upper_limit, stop_near_zams/Lnuc_div_L_zams_limit and the step count; Teff_lower_limit and other MESA stop conditions are not implemented",
];

/// Steps of MESA's mesh plan and remap (`star/private/mesh_plan.f90`,
/// `mesh_adjust.f90`) that the remesher does differently and that no
/// control names; listed when the run remeshes.
pub const REMESH_MISSING: &[&str] = &[
    "mesh: a cell splits only above 1.5 times its target (and into at most two); MESA splits once the target is below 0.99 of the cell (okay_to_split1, mesh_plan.f90:464-522), so its cells stay at or below the target. On 16M MESA's threshold halves the cells at the core edge (0.026 to 0.013 Msun) for 20% more zones and 26% more wall time, and moves the core mass at Xc 0.5/0.3/0.1/0.025 from -0.35/-0.52/-0.41/-0.07% to -0.31/-0.30/-0.55/-0.49% of MESA's and the age by 0.05 to 0.08 points towards it",
    "remap: luminosity at the new faces of a split cell linear in mass between the parent's faces; MESA interpolates L over all old faces and L_center with a piecewise-monotone cubic in q (interp_pm, do_L, mesh_adjust.f90:698-754)",
    "remap: D_mix is not carried to the new faces (the next step computes it from the state); MESA interpolates it with interp_pm (mesh_adjust.f90:233-244). The convective speed mlt_vc, read by TDC, is carried as MESA carries it (interp_pm, centre 0, non-negative, mesh_adjust.f90:245-248, 812-871), in mass from the surface where MESA takes its fraction q, and copied, not interpolated, at the outer face of every kept, split or merged cell",
    "remap: T of every split or merged cell solved from its energy; MESA keeps the averaged ln T in cells with eta_old >= -1e-6 (do1_lnT, mesh_adjust.f90:38, 1403-1411)",
];

fn scheme_eta(w: &winds::WindControls, scheme: winds::WindScheme) -> f64 {
    match scheme {
        winds::WindScheme::None | winds::WindScheme::Other => 0.0,
        winds::WindScheme::Reimers => w.reimers_scaling_factor,
        winds::WindScheme::Blocker => w.blocker_scaling_factor,
        winds::WindScheme::Vink => w.vink_scaling_factor,
        winds::WindScheme::Nieuwenhuijzen => w.nieuwenhuijzen_scaling_factor,
        winds::WindScheme::DeJager => w.de_jager_scaling_factor,
        winds::WindScheme::VanLoon => w.van_loon_scaling_factor,
        winds::WindScheme::Bjorklund => w.bjorklund_scaling_factor,
        winds::WindScheme::Dutch => w.dutch_scaling_factor,
    }
}

fn describe_winds(cfg: &StarConfig) -> String {
    if !cfg.has_active_winds() {
        return "winds: none in this run".to_owned();
    }
    let w = cfg.effective_winds();
    format!(
        "winds: RGB {:?} (eta {}), AGB {:?} (eta {}, switch {:e}), \
         blend Teff {}..{} K, lost from a thick outer layer of fixed \
         composition by rescaling its cells (wind_mesh); no mass-change \
         term in eps_grav",
        w.cool_wind_rgb_scheme,
        scheme_eta(&w, w.cool_wind_rgb_scheme),
        w.cool_wind_agb_scheme,
        scheme_eta(&w, w.cool_wind_agb_scheme),
        w.rgb_to_agb_wind_switch,
        w.cool_wind_full_on_t,
        w.hot_wind_full_on_t
    )
}

/// What this run leaves out or simplifies: the lines that depend on its
/// settings (mesh, winds, step rule, surface, convection), then
/// [`MISSING`].
#[must_use]
pub fn missing(cfg: &StarConfig) -> Vec<String> {
    let mut out = Vec::new();
    out.push(if !cfg.remesh {
        "mesh: no remeshing in this run (MESA remeshes every step)".to_owned()
    } else if cfg.remesh_once {
        "mesh: remeshed at the first step only (MESA remeshes every step)".to_owned()
    } else if cfg.mesh_burn.is_some() {
        "mesh: the remesher uses MESA's mesh functions and its burning-gradient factors of delta by category with their smoothing, without the convective-boundary merge block (a composition-difference block instead); the outer cell and the two inner cells are left alone (MESA leaves none; its centre and surface cell limits act on the targets when set)".to_owned()
    } else {
        "mesh: the remesher uses MESA's mesh functions with a burning-gradient reduction of delta on the total eps_nuc (one factor, three smoothing passes) instead of MESA's by category, without the convective-boundary merge block (a composition-difference block instead); the outer cell and the two inner cells are left alone (MESA leaves none; its centre and surface cell limits act on the targets when set)".to_owned()
    });
    if cfg.remesh {
        // Steps of MESA's remap that no control names (`#2225`).
        out.extend(REMESH_MISSING.iter().map(|m| (*m).to_owned()));
    }
    out.push(describe_winds(cfg));
    out.push(if cfg.mesa_limits {
        "timestep: MESA's timestep limits as transcribed (mesa_limits); limits not transcribed must be off".to_owned()
    } else {
        format!(
            "timestep: lab controller (varcontrol target {}), not MESA's timestep limits",
            cfg.varcontrol_target
        )
    });
    for g in &cfg.not_reached {
        // A missing feature the case turns on later (`#2225`).
        out.push(format!(
            "not reached: {} ({}); the run stops with an error once {:?}",
            g.control, g.lacks, g.reach
        ));
    }
    if cfg.mesa_limits {
        // MESA's limits that this run leaves out by decision (`#2226`),
        // with the value the run's controls set; the one list of what is
        // not applied.
        for e in cfg.mesa_controls.entries() {
            if let crate::mesa_limits::LimitClass::NotApplied(why) = e.class {
                out.push(format!(
                    "timestep: MESA limit not applied: {} = {} ({why})",
                    e.name, e.value
                ));
            }
        }
    }
    out.push(if let crate::surface::Surface::TTau(_) = cfg.surface {
        format!("surface: MESA's {} at the surface face with the half-cell offsets (tau_factor >= 1; below 1 not implemented)", cfg.surface.describe())
    } else if cfg.surface_half_cell {
        "surface: grey Eddington at the centre of cell 0; MESA applies T_tau at the face plus a half-cell correction".to_owned()
    } else {
        "surface: grey Eddington at tau = 2/3 (photosphere); MESA applies T_tau at the face plus a half-cell correction".to_owned()
    });
    let criterion = match cfg.conv.criterion {
        crate::mlt::Criterion::Schwarzschild => {
            cfg.conv.schwarzschild_small_d_limit.map_or_else(
                || "Schwarzschild criterion without remove_small_D_limit (MESA's default 1e-6)".to_owned(),
                |l| format!("Schwarzschild criterion, remove_small_D_limit {l:e}"),
            )
        }
        crate::mlt::Criterion::Ledoux(l) => format!(
            "Ledoux criterion with MESA's composition term (smoothed over {} cells where |B| >= {}; alpha_semiconvection {}, thermohaline_coeff {} ({:?}); no mass corrections)",
            cfg.ledoux_smoothing.num_cells,
            cfg.ledoux_smoothing.threshold,
            l.alpha_semiconvection,
            l.thermohaline_coeff,
            l.thermohaline
        ),
    };
    let mlt = mlt_line(cfg, &criterion);
    out.push(format!(
        "convection: {mlt}; {}; {}",
        if cfg.glitches.is_some() {
            "MESA's remove_mixing_glitches"
        } else if cfg.remove_singletons {
            "mixing singletons removed on the face coefficients (lab), MESA's other glitch removal not done"
        } else {
            "no mixing-glitch removal (MESA removes singletons and other glitches by default)"
        },
        if cfg.overshoot.is_on() {
            format!(
                "MESA's overshooting with {} parameter set(s) (no overshoot_brunt_B_max, no mass ramp)",
                cfg.overshoot.sets.len()
            )
        } else {
            "no overshooting (MESA's default)".to_owned()
        }
    ));
    out.push(cfg.min_d_mix.map_or_else(
        || "mixing floor: none (MESA's default set_min_D_mix = .false.)".to_owned(),
        |m| format!(
            "mixing floor: MESA's set_min_D_mix, D >= {:e} cm^2/s; set_min_D_mix_below_Tmax and set_min_D_mix_in_H_He not ported",
            m.min_d_mix
        ),
    ));
    out.push(match cfg.energy_form {
        crate::physics::EnergyForm::TotalEnergy => "energy: MESA's dedt total-energy form (face work and potential; the start-energy source is written on its own line)".to_owned(),
        crate::physics::EnergyForm::LocalWork => "energy: cell-centred P dV (LocalWork; the start-energy source is written on its own line)".to_owned(),
        crate::physics::EnergyForm::EpsGrav => "energy: MESA's eps_grav form, -T c_P ((1 - grad_ad chi_T) dlnT/dt - grad_ad chi_rho dln rho/dt), without the latent-heat and composition terms (relaxes only)".to_owned(),
    });
    if cfg.accrete_total_energy
        && cfg.energy_form != crate::physics::EnergyForm::TotalEnergy
    {
        out.push("energy: while a step adds mass, MESA's dedt total-energy form in place of the asked form (departure: the local forms lose part of the compression heating of the gas added; the steps it applied to are counted at the end; STAR_ACCRETE_EPS_GRAV=1 keeps the asked form)".to_owned());
    }
    out.extend(MISSING.iter().map(|m| (*m).to_owned()));
    out
}

/// The convection line's MLT option, with the criterion `criterion`.
fn mlt_line(cfg: &StarConfig, criterion: &str) -> String {
    match cfg.conv.option {
        crate::mlt::MltOption::Henyey => {
            format!("Henyey MLT, {criterion} (MESA's default MLT_option is TDC)")
        }
        crate::mlt::MltOption::Cox => format!("Cox MLT, {criterion}"),
        crate::mlt::MltOption::Ml1 => format!("ML1 MLT, {criterion}"),
        crate::mlt::MltOption::Ml2 => format!("ML2 MLT, {criterion}"),
        crate::mlt::MltOption::Mihalas => format!("Mihalas MLT, {criterion}"),
        crate::mlt::MltOption::Radiative => {
            "MLT_option 'none': radiative gradient, no convective mixing"
                .to_owned()
        }
        crate::mlt::MltOption::Tdc(_) => format!(
            "time-dependent convection (Cox where MESA falls back), {criterion}; no TDC_alpha_Pt, TDC_alpha_M, turbulent energy or speed cap; diagnostic outputs without the start speeds take Cox"
        ),
    }
}
