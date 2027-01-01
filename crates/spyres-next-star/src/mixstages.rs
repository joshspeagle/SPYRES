// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's mixing table (`set_mixing_info`, `star/private/mix_info.f90:
//! 157-246`) as [`ConvectiveMixing`] builds it (`#2225`, P3a): the table of
//! a state ([`mix_table`]) and the stages that are on, in MESA's order
//! (glitch removal, convective boundaries and overshooting, the
//! `min_D_mix` floor).

use spyres_next_engine::error::EngineError;
use spyres_next_engine::state::{Derived, State};
use spyres_next_num::{MathPolicy, Real};

use crate::consts::{FOUR_PI, M_SUN};
use crate::glitches::ye;
use crate::mixinfo::MixTable;
use crate::mixing::{ConvectiveMixing, FaceMix};
use crate::overshoot::OvershootSet;
use crate::physics::face_masses;
use crate::sig_limit::{locate_mixing_boundaries, MixBdy};

pub(crate) fn mix_error(message: String) -> EngineError {
    EngineError::Component {
        component: "star-convective-mixing",
        message,
    }
}

impl ConvectiveMixing {
    /// Whether the face coefficients come from MESA's mixing table:
    /// with the glitch removal, overshooting or the `min_D_mix` floor on.
    pub(crate) fn table_on(&self) -> bool {
        self.glitches.is_some()
            || self.overshoot.is_on()
            || self.min_d_mix.is_some()
            || self.predictive.is_some()
            || self.t_mix_limit > 0.0
            || self.prune_bad_cz_min_hp_height > 0.0
            || self.rotation_hook.is_some()
            || self.gradt_fraction_slot.is_some()
            || self.rti_ctl.is_some()
    }

    /// The mixing table after MESA's stages of `set_mixing_info`
    /// (`star/private/mix_info.f90:157-246`) that are on: the glitch
    /// removal, the convective boundaries, `add_predictive_mixing` (over
    /// the step `dt`), the boundaries again and `add_overshooting`, and
    /// `set_min_D_mix`, in MESA's order, with the mixing regions located
    /// before the overshooting (`locate_mixing_boundaries`), with
    /// `do_mix_envelope` after the glitch removal, and the rotational
    /// coefficients last ([`crate::rotation_hook`]). Not done: RTI. The last
    /// entry is the core's overshooting where [`crate::edge`] sets it.
    pub(crate) fn mixing_table<P: MathPolicy>(
        &self,
        state: &State,
        derived: &Derived,
        prof: &[FaceMix<P>],
        glc: &[f64],
        dt: f64,
        out_conv_bdy_loc: Option<&mut Vec<usize>>,
    ) -> Result<(MixTable, Vec<MixBdy>, Option<OvershootSet>), EngineError>
    {
        self.overshoot.check().map_err(mix_error)?;
        if self.species.len() != state.x.n_species() {
            return Err(mix_error(format!(
                "the mixing table needs (A, Z) of each of the {} species ({} given)",
                state.x.n_species(),
                self.species.len()
            )));
        }
        if self.glitches.is_some() && self.remove_singletons {
            return Err(mix_error(
                "the glitch removal and the lab's singleton removal on the coefficients are exclusive".into(),
            ));
        }
        let mut t = mix_table::<P>(
            state,
            derived,
            prof,
            glc,
            (self.conv.alpha, &self.alpha_face),
            (&self.species, &self.cgrav_face),
        );
        // MESA sets the surface face in its mixing-length pass, before the
        // table's stages (`turb_info.f90:138-141`).
        if self.surface_no_mixing {
            t.set_surface_no_mixing();
        }
        if let Some(g) = &self.glitches {
            t.remove_glitches(g).map_err(mix_error)?;
        }
        // `do_mix_envelope` follows the glitch removal (`mix_info.f90:184`).
        t.mix_envelope::<P>(self.t_mix_limit);
        // MESA sets the boundaries' places inside their cells for every
        // table, before predictive mixing and overshooting
        // (`mix_info.f90:193-196`); without either they enter only the
        // boundary masses (`set_cz_bdy_mass`, the `mass_conv_core`
        // column).
        t.set_cz_boundary_info().map_err(mix_error)?;
        // `prune_bad_cz_min_Hp_height` (`mix_info.f90:675-690`); `NetOut` is
        // not available at mixing-table time, so the burn-region temperature/
        // composition guard protects convective burning cores.
        t.prune_bad_cz(
            self.prune_bad_cz_min_hp_height,
            self.prune_bad_cz_min_log_eps_nuc,
            &self.overshoot.burn,
            &[],
        );
        if let Some(p) = &self.predictive {
            let b = t.locate_convection_boundaries(&self.overshoot.burn);
            p.run::<P>(
                &mut t,
                &b,
                state,
                derived,
                self.conv,
                (&self.alpha_face, &self.gradr_face),
                &self.species,
                dt,
                self.edge_hydrogen(state).is_some(),
            )?;
        }
        self.record_boundaries(&t.class, dt);
        // MESA locates the mixing regions here, after predictive mixing
        // and before overshooting (`mix_info.f90:220-224`); the second
        // limit on the coefficients reads them ([`crate::sig_limit`]).
        let bdys = locate_mixing_boundaries(&t.class);
        // With the core's edge inside a cell ([`crate::edge`]) the
        // overshooting of that core is set there, from this parameter set.
        let mut core_set = None;
        if self.overshoot.is_on() {
            let b = t.locate_convection_boundaries(&self.overshoot.burn);
            if let Some(loc_out) = out_conv_bdy_loc {
                loc_out.clone_from(&b.loc);
            }
            let other = self.other_overshoot.as_ref().map(|s| &s.0);
            if self.edge_hydrogen(state).is_some() {
                core_set = crate::overshoot::core_set(&t, &b, &self.overshoot);
                crate::overshoot::add_overshooting_outside_core_with::<P>(
                    &mut t,
                    &b,
                    &self.overshoot,
                    other,
                )
            } else {
                crate::overshoot::add_overshooting_with::<P>(
                    &mut t,
                    &b,
                    &self.overshoot,
                    other,
                )
            }
            .map_err(mix_error)?;
        } else if let Some(loc_out) = out_conv_bdy_loc {
            let b = t.locate_convection_boundaries(&self.overshoot.burn);
            loc_out.clone_from(&b.loc);
        }
        if let Some(md) = &self.min_d_mix {
            let nz = state.n_zones();
            let x: Vec<f64> = (0..state.x.n_species())
                .map(|sp| state.x.get(sp, nz - 1))
                .collect();
            t.apply_min_d_mix(md, ye(&x, &self.species), M_SUN);
        }
        // The rotational coefficients and their `D_mix`, after the floors
        // (`mix_info.f90:281-299`).
        if let Some(h) = &self.rotation_hook {
            let rot = self.rotation.as_ref().ok_or_else(|| {
                mix_error("rotation mixing without rotation".into())
            })?;
            h.apply::<P>(&mut t, state, derived, rot, glc, dt)
                .map_err(mix_error)?;
        }
        // RTI composition mixing (`mix_info.f90:2398-2413`). `eta_RTI` must
        // be formed at the start of the step/try before mixing (`mix_info.f90:82-87`).
        if let Some(ctl) = &self.rti_ctl {
            let slot = self.rti_eta_slot.as_ref().ok_or_else(|| {
                mix_error(
                    "RTI mixing enabled without rti_eta_slot wired".into(),
                )
            })?;
            let eta = slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            if eta.len() != state.n_zones() {
                return Err(mix_error(format!(
                    "RTI eta_RTI length {} does not match state n_zones {} \
                     (must be formed at step start before mixing)",
                    eta.len(),
                    state.n_zones()
                )));
            }
            for k in 1..state.n_zones() {
                let m_k = t.m[k] + t.m_center;
                let d_rti = crate::rti::d_rti_for_mix(m_k, eta[k], ctl);
                if d_rti > 0.0 {
                    t.d[k] += d_rti;
                    let f = FOUR_PI * t.r[k] * t.r[k] * t.rho[k];
                    t.cdc[k] = f * f * t.d[k];
                }
            }
        }
        Ok((t, bdys, core_set))
    }
}

/// MESA's mixing table of `state` (`#2225`, P3a): the face profile `prof`
/// (from [`face_profile_with`]) with the composition term `glc` (empty:
/// zero), the mixing-length parameter `alpha` (which gives the mixing
/// length, `turb_info.f90:286`), the case's `alpha_mlt` per face
/// `alpha_face` (empty: `alpha` everywhere; read by the table's later
/// stages only, [`crate::alpha_mlt`]) and the mass and charge
/// numbers `(A, Z)` of each species `species` (state order; `X` and `Y`
/// sum the species of charge 1 and 2 as MESA's `basic_composition_info`
/// does, `chem/public/chem_lib.f90:204-218`). `cdc = D (4 pi r^2
/// rho_face)^2` with the face density of the profile. The coefficients
/// are formed from `D`, as MESA's are, so a table no stage changes gives
/// the plain path's coefficients bit for bit.
#[must_use]
pub fn mix_table<P: MathPolicy>(
    state: &State,
    derived: &Derived,
    prof: &[FaceMix<P>],
    glc: &[f64],
    (alpha, alpha_face): (f64, &[f64]),
    (species, cgrav): (&[(f64, f64)], &[f64]),
) -> MixTable {
    let nz = state.n_zones();
    let m = face_masses(&state.dm);
    let xmstar = m[0];
    let r: Vec<f64> = state.ln_r.iter().map(|v| P::exp(*v)).collect();
    let rho: Vec<f64> = state.ln_rho.iter().map(|v| P::exp(*v)).collect();
    let ga = &derived.eos.grad_ad.val;
    // The face `grad_ad` of the mixing-length kernel
    // ([`crate::physics::face_mixing`]); face 1 stands in for 0.
    let grada: Vec<f64> = (0..nz)
        .map(|k| {
            let kk = k.max(1).min(nz - 1);
            let (dmo, dmi) = (state.dm[kk - 1], state.dm[kk]);
            dmi / (dmo + dmi) * ga[kk - 1] + dmo / (dmo + dmi) * ga[kk]
        })
        .collect();
    let sum_charge = |z: f64| -> Vec<f64> {
        (0..nz)
            .map(|k| {
                let mut v = 0.0;
                for (sp, (_, zz)) in species.iter().enumerate() {
                    #[allow(clippy::float_cmp)]
                    if *zz == z {
                        v += state.x.get(sp, k);
                    }
                }
                v
            })
            .collect()
    };
    let mut t = MixTable {
        d: prof.iter().map(|p| p.1.d_mix.val()).collect(),
        cdc: vec![0.0; nz],
        conv_vel: prof.iter().map(|p| p.1.v_c.val()).collect(),
        class: prof.iter().map(|p| p.2).collect(),
        floor_only: Vec::new(),
        cz_bdy_dq: vec![0.0; nz],
        gradr: prof.iter().map(|p| p.1.grad_rad.val()).collect(),
        grad_t: prof.iter().map(|p| p.1.grad_t.val()).collect(),
        grad_l: (0..nz)
            .map(|k| grada[k] + glc.get(k).copied().unwrap_or(0.0))
            .collect(),
        grada,
        scale_height: prof.iter().map(|p| p.1.h_p.val()).collect(),
        mixing_length: prof.iter().map(|p| alpha * p.1.h_p.val()).collect(),
        alpha_mlt: if alpha_face.is_empty() {
            vec![alpha; nz]
        } else {
            alpha_face.to_vec()
        },
        // MESA's `grav = cgrav m / r^2` with `m = M_center + q xmstar`.
        grav: (0..nz)
            .map(|k| {
                crate::cgrav::at(cgrav, k) * (m[k] + state.inner.m)
                    / (r[k] * r[k])
            })
            .collect(),
        q: m.iter().map(|v| v / xmstar).collect(),
        dq: state.dm.iter().map(|v| v / xmstar).collect(),
        r,
        rho,
        ln_t: state.ln_t.clone(),
        peos: derived.eos.ln_p.val.iter().map(|v| P::exp(*v)).collect(),
        ln_peos: derived.eos.ln_p.val.clone(),
        ln_d: state.ln_rho.clone(),
        // MESA's `s% m(k)` includes `M_center` (read by `set_mass_conv_core`
        // at `report.f90:465` and glitch mass limits).
        m: m.iter().map(|v| v + state.inner.m).collect(),
        x: sum_charge(1.0),
        y: sum_charge(2.0),
        cgrav: cgrav.to_vec(),
        m_center: state.inner.m,
        xmstar,
        r_center: 0.0,
        mixing_length_alpha: alpha,
    };
    for k in 0..nz {
        let f = FOUR_PI * t.r[k] * t.r[k] * prof[k].0;
        t.cdc[k] = f * f * t.d[k];
    }
    t
}
