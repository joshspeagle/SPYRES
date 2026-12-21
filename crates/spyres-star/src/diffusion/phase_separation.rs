// SPDX-License-Identifier: GPL-3.0-or-later
//! White-dwarf crystallization chemical phase separation ported from MESA
//! `26.4.1` `star/private/phase_separation.f90` (Blouin et al. 2021a,b C/O and
//! O/Ne phase diagrams, constant-`Pgas` EOS updates with
//! `Skye_use_ion_offsets = .false.`, outward mixing by Ledoux/Brunt-B or
//! mean-molecular-weight stability, and `eps_phase_separation` energy release).
//!
//! Note: MESA `26.4.1` `star/private/phase_separation.f90` (400 lines) provides
//! only the two-component Blouin `'CO'` and `'ONe'` diagrams; three-component
//! Medin-Cumming phase tables are absent from upstream `26.4.1`.

use spyres_chem::NuclideCatalog;
use spyres_const::{CRAD, FOUR_PI};
use spyres_eos::{eos_dt_get, I_LN_PGAS, I_PHASE};
use spyres_utils::is_bad;

use crate::controls::error_layout::StarError;
use crate::micro::micro::{
    builtin_helm_table, do_eos_fix_pgas_range, eval_kap_for_range,
};
use crate::state::model::StarModel;
use crate::state::star_ad::{StarAdExt, StarAdOrder1};

/// EOS phase boundary (`0.9`) separating liquid (`<= 0.9`) and solid (`> 0.9`)
/// zones (`star/private/phase_separation.f90:34`).
pub const EOS_PHASE_BOUNDARY: f64 = 0.9;

/// Evaluates the Blouin et al. (2021a) oxygen mass-fraction enrichment
/// $\Delta X_{\mathrm{O}}$ upon crystallization of a C/O mixture
/// (`star/private/phase_separation.f90:269-299`).
#[must_use]
pub fn blouin_delta_xo(x_in: f64) -> f64 {
    let mut xo = (x_in / 16.0) / (x_in / 16.0 + (1.0 - x_in) / 12.0);

    let a0 = 0.0;
    let a1 = -0.311540;
    let a2 = 2.114743;
    let a3 = -1.661095;
    let a4 = -1.406005;
    let a5 = 1.263897;

    let dxo = a0
        + a1 * xo
        + a2 * xo * xo
        + a3 * xo * xo * xo
        + a4 * xo * xo * xo * xo
        + a5 * xo * xo * xo * xo * xo;

    xo += dxo;
    let x_new = 16.0 * xo / (16.0 * xo + 12.0 * (1.0 - xo));
    x_new - x_in
}

/// Evaluates the Blouin et al. (2021b) neon mass-fraction enrichment
/// $\Delta X_{\mathrm{Ne}}$ upon crystallization of an O/Ne mixture
/// (`star/private/phase_separation.f90:301-331`).
#[must_use]
pub fn blouin_delta_xne(x_in: f64) -> f64 {
    let mut xne = (x_in / 20.0) / (x_in / 20.0 + (1.0 - x_in) / 16.0);

    let a0 = 0.0;
    let a1 = -0.120299;
    let a2 = 1.304399;
    let a3 = -1.722625;
    let a4 = 0.393996;
    let a5 = 0.144529;

    let dxne = a0
        + a1 * xne
        + a2 * xne * xne
        + a3 * xne * xne * xne
        + a4 * xne * xne * xne * xne
        + a5 * xne * xne * xne * xne * xne;

    xne += dxne;
    let x_new = 20.0 * xne / (20.0 * xne + 16.0 * (1.0 - xne));
    x_new - x_in
}

/// Evaluates the solid-phase heavy-species mass-fraction enrichment
/// $\Delta X_{\mathrm{heavy}}$ for either `'CO'` (`is_one_mixture = false`)
/// or `'ONe'` (`is_one_mixture = true`), matching
/// `star/private/phase_separation.f90:269-331`.
#[must_use]
pub fn eval_phase_separation_shift(x_heavy: f64, is_one_mixture: bool) -> f64 {
    if is_one_mixture {
        blouin_delta_xne(x_heavy)
    } else {
        blouin_delta_xo(x_heavy)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PhaseComponents {
    Co,
    ONe,
}

/// Executes one crystallization phase-separation step on `model` over timestep
/// `dt` (s), matching `star/private/phase_separation.f90:38-267`.
///
/// Updates `model.xa`, `model.lnd`, `model.rho`, thermodynamic/opacity arrays,
/// `model.aux.crystal_core_boundary_mass`, `model.aux.phase_sep_mixing_mass`,
/// and `model.aux.eps_phase_separation`.
///
/// # Errors
///
/// Returns [`StarError::InvalidInput`] for an unrecognized
/// `phase_separation_option`, missing required CO/ONe isotopes, or any of the
/// upstream out-of-bounds/uninitialized boundary conditions tracked in `#271`,
/// and [`StarError::MicrophysicsError`] if constant-`Pgas` EOS, opacity, or
/// Brunt-B evaluation fails.
pub fn do_phase_separation_step(
    model: &mut StarModel,
    dt: f64,
) -> Result<(), StarError> {
    let opt = model.controls.phase_separation_option.trim_end_matches(' ');
    let components = match opt {
        "CO" => PhaseComponents::Co,
        "ONe" => PhaseComponents::ONe,
        other => {
            return Err(StarError::InvalidInput(format!(
                "invalid phase_separation_option '{other}' (expected 'CO' or 'ONe')"
            )));
        }
    };
    do_2component_phase_separation(model, dt, components)
}

#[allow(clippy::too_many_lines)]
fn do_2component_phase_separation(
    model: &mut StarModel,
    dt: f64,
    components: PhaseComponents,
) -> Result<(), StarError> {
    let nz = model.nz;
    let species = model.species;

    model.aux.phase_sep_mixing_mass = -1.0;
    model.aux.eps_phase_separation.resize(nz, 0.0);
    model.aux.eps_phase_separation.fill(0.0);

    if nz == 0 {
        return Err(StarError::InvalidInput(
            "phase_separation reached upstream out-of-bounds phase(0) read \
             (nz == 0; tracked under #271)"
                .into(),
        ));
    }

    if model.eos_res[nz - 1][I_PHASE] < EOS_PHASE_BOUNDARY {
        model.aux.crystal_core_boundary_mass = 0.0;
        return Ok(());
    }

    let catalog = NuclideCatalog::builtin_ref();
    let find_iso = |name: &str| -> Option<usize> {
        catalog
            .get_by_name(name)
            .and_then(|iso| model.net_iso.get(iso.chem_id).copied().flatten())
    };

    // Guard #271: require only the two isotopes for the active component pair
    // rather than unconditionally indexing all three (c12, o16, ne20).
    let (idx_light, idx_heavy) = match components {
        PhaseComponents::Co => {
            let ic12 = find_iso("c12").ok_or_else(|| {
                StarError::InvalidInput(
                    "phase_separation option 'CO' requires c12 in the network (#271)"
                        .into(),
                )
            })?;
            let io16 = find_iso("o16").ok_or_else(|| {
                StarError::InvalidInput(
                    "phase_separation option 'CO' requires o16 in the network (#271)"
                        .into(),
                )
            })?;
            (ic12, io16)
        }
        PhaseComponents::ONe => {
            let io16 = find_iso("o16").ok_or_else(|| {
                StarError::InvalidInput(
                    "phase_separation option 'ONe' requires o16 in the network (#271)"
                        .into(),
                )
            })?;
            let ine20 = find_iso("ne20").ok_or_else(|| {
                StarError::InvalidInput(
                    "phase_separation option 'ONe' requires ne20 in the network (#271)"
                        .into(),
                )
            })?;
            (io16, ine20)
        }
    };

    // Locate liquid-to-solid crystallization front k_bound
    // (phase_separation.f90:79-85; guarded against phase(0) and k_bound == -1 per #271).
    let mut k_bound: Option<usize> = None;
    for k in (1..nz).rev() {
        if model.eos_res[k - 1][I_PHASE] <= EOS_PHASE_BOUNDARY
            && model.eos_res[k][I_PHASE] > EOS_PHASE_BOUNDARY
        {
            k_bound = Some(k);
            break;
        }
    }
    let Some(k_bound) = k_bound else {
        return Err(StarError::InvalidInput(
            "phase_separation reached upstream OOB boundary condition \
             (no liquid-solid phase transition found or surface zone is \
             crystallized; tracked under #271)"
                .into(),
        ));
    };

    let x_light = model.xa[k_bound * species + idx_light];
    let x_heavy = model.xa[k_bound * species + idx_heavy];
    match components {
        PhaseComponents::Co => {
            if x_heavy + x_light < 0.9 {
                return Ok(());
            }
        }
        PhaseComponents::ONe => {
            if x_heavy + x_light < 0.8 {
                return Ok(());
            }
        }
    }

    // Locate starting zone kstart just outside prior crystal_core_boundary_mass
    // (phase_separation.f90:100-106; guarded against uninitialized kstart per #271).
    let pad = model.controls.mix_wind.min_dq * model.m[0] * 0.5;
    let mut kstart: Option<usize> = None;
    for k in (0..nz).rev() {
        if model.m[k] > model.aux.crystal_core_boundary_mass + pad {
            kstart = Some(k);
            break;
        }
    }
    let Some(kstart) = kstart else {
        return Err(StarError::InvalidInput(
            "phase_separation could not locate crystallization start zone \
             kstart above crystal_core_boundary_mass (#271)"
                .into(),
        ));
    };

    // Evaluate phase-separation energy with Skye_use_ion_offsets temporarily
    // disabled (phase_separation.f90:110-139), restoring unconditionally.
    let save_skye_ion_offsets = model.eos_config.skye.skye_use_ion_offsets;
    model.with_internal_eos_config_diff(
        "phase_separation:skye_use_ion_offsets:l110",
        "star/private/phase_separation.f90:110-139",
        |e| e.skye.skye_use_ion_offsets = false,
    );

    let result = (|| -> Result<(), StarError> {
        if model.aux.mixing.unsmoothed_brunt_b.len() != nz {
            model.aux.mixing.resize(nz);
        }
        if model.brunt_b.len() != nz {
            model.brunt_b.resize(nz, 0.0);
        }

        update_model_range(model, 0, nz - 1, false)?;
        let energy_before = model.energy.clone();

        for k in (0..=kstart).rev() {
            if model.eos_res[k][I_PHASE] <= EOS_PHASE_BOUNDARY {
                // Upstream reads `s% m(k+1)` (`phase_separation.f90:121`),
                // which is out of bounds when the innermost zone has
                // `phase == eos_phase_boundary` exactly (#271).
                if k + 1 >= nz {
                    return Err(StarError::InvalidInput(
                        "phase_separation reached upstream out-of-bounds \
                         m(nz+1) read (innermost zone has phase == 0.9; \
                         tracked under #271)"
                            .into(),
                    ));
                }
                model.aux.crystal_core_boundary_mass = model.m[k + 1];
                break;
            }
            if k == 0 {
                return Err(StarError::InvalidInput(
                    "phase_separation reached surface zone k=0 in move_one_zone (#271)"
                        .into(),
                ));
            }

            move_one_zone(model, k, components, idx_light, idx_heavy)?;
            mix_outward(model, k - 1, 0)?;
        }

        update_model_range(model, 0, nz - 1, false)?;

        // `phase_separation.f90:135-137` divides by `dt` unconditionally.
        for k in 0..nz {
            model.aux.eps_phase_separation[k] =
                (energy_before[k] - model.energy[k]) / dt;
        }
        Ok(())
    })();

    model.with_internal_eos_config_diff(
        "phase_separation:skye_use_ion_offsets:restore",
        "star/private/phase_separation.f90:110-139",
        |e| e.skye.skye_use_ion_offsets = save_skye_ion_offsets,
    );
    // `s% need_to_setvars = .true.` after the restore, inside the
    // `k_bound > 0` branch (`star/private/phase_separation.f90:138-139`).
    if result.is_ok() {
        model.aux.need_to_setvars = true;
    }
    result
}

fn move_one_zone(
    model: &mut StarModel,
    k: usize,
    components: PhaseComponents,
    idx_light: usize,
    idx_heavy: usize,
) -> Result<(), StarError> {
    let species = model.species;
    let nz = model.nz;

    let x_heavy_raw = model.xa[k * species + idx_heavy];
    let x_light_raw = model.xa[k * species + idx_light];
    let xfac = x_heavy_raw + x_light_raw;
    let x_heavy = x_heavy_raw / xfac;
    let x_light = x_light_raw / xfac;

    let dx_heavy = match components {
        PhaseComponents::Co => blouin_delta_xo(x_heavy),
        PhaseComponents::ONe => blouin_delta_xne(x_heavy),
    };

    model.xa[k * species + idx_heavy] = xfac * (x_heavy + dx_heavy);
    model.xa[k * species + idx_light] = xfac * (x_light - dx_heavy);

    let x_light_above = model.xa[(k - 1) * species + idx_light];
    let x_heavy_above = model.xa[(k - 1) * species + idx_heavy];
    let dx_above = (xfac * dx_heavy * model.dq[k]) / model.dq[k - 1];
    model.xa[(k - 1) * species + idx_light] = x_light_above + dx_above;
    model.xa[(k - 1) * species + idx_heavy] = x_heavy_above - dx_above;

    update_model_range(model, k - 1, nz - 1, true)
}

fn mix_outward(
    model: &mut StarModel,
    kbot: usize,
    min_mix_zones: usize,
) -> Result<(), StarError> {
    let species = model.species;
    let use_brunt = model.controls.diffusion.phase_separation_mixing_use_brunt;
    let mut avg_xa = vec![0.0_f64; species];

    if kbot < min_mix_zones {
        return Err(StarError::InvalidInput(
            "phase_separation mix_outward kbot < min_mix_zones (#271)".into(),
        ));
    }
    let mut last_ktop = kbot - min_mix_zones;

    for k in (0..=(kbot - min_mix_zones)).rev() {
        let ktop = k;
        last_ktop = ktop;

        if model.m[ktop] > model.aux.phase_sep_mixing_mass {
            model.aux.phase_sep_mixing_mass = model.m[ktop];
        }

        let mut mass = 0.0;
        for kk in ktop..=kbot {
            mass += model.dm[kk];
        }
        for l in 0..species {
            let mut acc = 0.0;
            for kk in ktop..=kbot {
                acc += model.dm[kk] * model.xa[kk * species + l];
            }
            avg_xa[l] = acc / mass;
        }
        for kk in ktop..=kbot {
            for l in 0..species {
                model.xa[kk * species + l] = avg_xa[l];
            }
        }

        // Guard #271: upstream calls `update_model_(s, ktop - 1, ktop + 1, ...)`
        // and accesses `mu(ktop - 1)`, which is out-of-bounds if `ktop == 0`.
        if ktop == 0 {
            return Err(StarError::InvalidInput(
                "phase_separation mix_outward reached surface zone ktop == 0 \
                 (upstream OOB ktop - 1 = 0; tracked under #271)"
                    .into(),
            ));
        }

        update_model_range(model, ktop - 1, ktop + 1, use_brunt)?;

        if use_brunt {
            let b_term = model.aux.mixing.unsmoothed_brunt_b[ktop];
            let grada = model.aux.mixing.grada_face[ktop];
            let gradr = model.gradr[ktop];
            if b_term + grada - gradr > 0.0 {
                break;
            }
        } else if model.mu[ktop] >= model.mu[ktop - 1] {
            break;
        }
    }

    update_model_range(model, last_ktop, kbot + 1, true)
}

/// Refreshes constant-`Pgas` EOS (`fix_Pgas = .true.`), `set_micro_vars` face
/// fields (`csound_start`, `P_face_ad`) and opacities, optional Brassard Brunt-B
/// (`brunt.f90:74-105, 231-315`) storing `aux.mixing.unsmoothed_brunt_b` and
/// applying `threshold_smoothing` to `model.brunt_b`, then MLT over interior
/// faces `kc_t + 1..=kc_b` through [`crate::hydro::vars::set_mlt_vars_range`]
/// (`star/private/phase_separation.f90:333-398`).
fn update_model_range(
    model: &mut StarModel,
    kc_t: usize,
    kc_b: usize,
    do_brunt: bool,
) -> Result<(), StarError> {
    let nz = model.nz;
    let species = model.species;
    if nz == 0 || kc_b >= nz {
        return Err(StarError::InvalidInput(format!(
            "update_model_range out-of-bounds range ({kc_t}..={kc_b}) for \
             nz={nz} (tracked under #271 / #169)"
        )));
    }
    if kc_t > kc_b {
        return Ok(());
    }

    // 1. Constant-(Pgas, T) EOS solve over kc_t..=kc_b via shared `micro.rs`
    //    helper (`phase_separation.f90:355-361`, `micro.f90:321-545`).
    do_eos_fix_pgas_range(model, kc_t, kc_b)?;

    // 2. Micro-variable face refresh (`set_micro_vars` with `skip_eos = .true.`,
    //    `skip_net = .true.`, `skip_neu = .true.`, `skip_kap = .false.` in
    //    `phase_separation.f90:365-370`, `micro.f90:84-103`, `micro.f90:548-664`).
    if model.aux.csound_start.len() != nz {
        model.aux.csound_start.resize(nz, 0.0);
    }
    if model.aux.p_face_ad.len() != nz {
        model.aux.p_face_ad.resize(nz, StarAdOrder1::ZERO);
    }
    for k in kc_t..=kc_b {
        if model.aux.csound_start[k] < 0.0 {
            model.aux.csound_start[k] = model.csound[k];
        }
        if !model.controls.u_flag {
            model.aux.p_face_ad[k].val = if k == 0 {
                model.peos[0]
            } else {
                let alfa = model.dq[k - 1] / (model.dq[k - 1] + model.dq[k]);
                let beta = 1.0 - alfa;
                alfa * model.peos[k] + beta * model.peos[k - 1]
            };
        }
    }
    // `set_micro_vars` runs the OP mono setup before the opacities
    // (`star/private/micro.f90:104-149`).
    crate::micro::op_mono::prepare_op_mono(model)?;
    eval_kap_for_range(model, kc_t, kc_b)?;

    // 3. Brassard Brunt-B (`brunt.f90:74-105, 231-315`) storing
    //    `unsmoothed_brunt_b` and applying `threshold_smoothing` across `0..nz`.
    if do_brunt {
        if !model.controls.calculate_brunt_b {
            return Err(StarError::InvalidInput(String::from(
                "phase separation requires calculate_Brunt_B = .true. \
                 (`star/private/phase_separation.f90:375-377`)",
            )));
        }
        if model.aux.mixing.unsmoothed_brunt_b.len() != nz {
            model.aux.mixing.resize(nz);
        }
        if model.brunt_b.len() != nz {
            model.brunt_b.resize(nz, 0.0);
        }
        let ht = builtin_helm_table()?;
        for k in kc_t..=kc_b {
            if k == 0 {
                model.aux.mixing.unsmoothed_brunt_b[0] = 0.0;
                model.brunt_b[0] = 0.0;
                continue;
            }
            let alfa = model.dq[k - 1] / (model.dq[k - 1] + model.dq[k]);
            let beta = 1.0 - alfa;
            let t_face = alfa * model.t[k] + beta * model.t[k - 1];
            let rho_face = alfa * model.rho[k] + beta * model.rho[k - 1];
            let chi_t_face = alfa * model.chi_t[k] + beta * model.chi_t[k - 1];
            let chi_rho_face =
                alfa * model.chi_rho[k] + beta * model.chi_rho[k - 1];
            let log_t_face = spyres_math::log10(t_face);
            let log_rho_face = spyres_math::log10(rho_face);
            if is_bad(log_t_face) || is_bad(log_rho_face) {
                return Err(StarError::MicrophysicsError(format!(
                    "phase_separation brunt_B non-finite face state at face {k} \
                     (logT={log_t_face}, logRho={log_rho_face})"
                )));
            }
            let prad_face =
                ((((CRAD * t_face) * t_face) * t_face) * t_face) / 3.0;

            let xa_k = &model.xa[k * species..(k + 1) * species];
            let xa_km1 = &model.xa[(k - 1) * species..k * species];

            let out1 = eos_dt_get(
                ht,
                rho_face,
                t_face,
                &model.chem_id,
                xa_k,
                &model.eos_config,
            )
            .map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "phase_separation brunt_B EOS(k) failed at face {k}: {e}"
                ))
            })?;
            let lnp1 = spyres_math::log(
                prad_face + spyres_math::exp(out1.res[I_LN_PGAS]),
            );

            let out2 = eos_dt_get(
                ht,
                rho_face,
                t_face,
                &model.chem_id,
                xa_km1,
                &model.eos_config,
            )
            .map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "phase_separation brunt_B EOS(k-1) failed at face {k}: {e}"
                ))
            })?;
            let lnp2 = spyres_math::log(
                prad_face + spyres_math::exp(out2.res[I_LN_PGAS]),
            );

            let mut delta_lnp = model.ln_peos[k - 1] - model.ln_peos[k];
            if delta_lnp > -1.0e-50 {
                let p_point = alfa * model.peos[k] + beta * model.peos[k - 1];
                let dlnp_dm = -model.cgrav[k] * model.m[k]
                    / (FOUR_PI * spyres_math::pow4(model.r[k]) * p_point);
                delta_lnp = dlnp_dm * model.dm_bar[k];
            }

            let mut b_k = (lnp1 - lnp2) / delta_lnp / chi_t_face;
            if model.controls.use_mass_corrections
                && model.aux.mass_correction.len() == nz
            {
                let delta_ln_mbar =
                    spyres_math::log(model.aux.mass_correction[k - 1])
                        - spyres_math::log(model.aux.mass_correction[k]);
                b_k -= chi_rho_face * delta_ln_mbar / delta_lnp / chi_t_face;
            }
            if !b_k.is_finite() {
                return Err(StarError::MicrophysicsError(format!(
                    "non-finite unsmoothed_brunt_B at face {k}"
                )));
            }
            model.aux.mixing.unsmoothed_brunt_b[k] = b_k;
            model.brunt_b[k] = b_k;
        }
        let ns = model.controls.mix_wind.num_cells_for_smooth_brunt_b;
        if ns > 0 {
            let thresh = model.controls.mix_wind.threshold_for_smooth_brunt_b;
            let mut work = vec![0.0_f64; nz];
            crate::mix::mixing_state::threshold_smoothing(
                &mut model.brunt_b[..nz],
                thresh,
                ns,
                false,
                &mut work,
            );
        }
    }

    // 4. MLT for interior faces (`phase_separation.f90:385-394`): upstream sets
    //    `kf_t = kc_t`, `kf_b = kc_b + 1` and calls
    //    `set_mlt_vars(s, kf_t+1, kf_b-1, ierr)`, i.e. faces `kc_t+1..kc_b`,
    //    which applies `gradr_factor` and the `mlt_use_rotation_correction`
    //    gate inside `do1_mlt_2` (`turb_info.f90:121-134`).
    crate::hydro::vars::set_mlt_vars_range(model, kc_t + 1, kc_b)
}

/// Compatibility entry point executing real MESA `26.4.1` two-component phase
/// separation for `'CO'` (`is_one_mixture = false`) or `'ONe'`
/// (`is_one_mixture = true`) and returning `eps_phase_separation`.
///
/// # Errors
///
/// Propagates any [`StarError`] from [`do_phase_separation_step`].
pub fn do_phase_separation(
    model: &mut StarModel,
    dt: f64,
    _gamma_crystallization: f64,
    is_one_mixture: bool,
) -> Result<Vec<f64>, StarError> {
    let saved_opt = model.controls.phase_separation_option.clone();
    let next_opt = if is_one_mixture {
        String::from("ONe")
    } else {
        String::from("CO")
    };
    model.with_internal_controls_diff(
        "phase_separation:phase_separation_option",
        "star/private/phase_separation.f90",
        |c| c.phase_separation_option = next_opt,
    );
    let res = do_phase_separation_step(model, dt);
    model.with_internal_controls_diff(
        "phase_separation:phase_separation_option:restore",
        "star/private/phase_separation.f90",
        |c| c.phase_separation_option = saved_opt,
    );
    res?;
    Ok(model.aux.eps_phase_separation.clone())
}
