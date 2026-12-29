// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's rotation information on the faces (`set_rotation_info`,
//! `star/private/hydro_rotation.f90:537-586` at `26.4.1`; `#2225`, rotation
//! slice S1): from each face's specific angular momentum `j_rot`, the
//! ratio `w = omega / omega_crit` of the Roche model, the specific moment
//! of inertia `i_rot`, the angular velocity `omega = j_rot / i_rot`, and the
//! distortion factors `fp` (on the gravity term of the momentum equation)
//! and `ft` (on the radiative gradient) with the polar and equatorial
//! radii (Fabry, Marchant & Sana 2022, Eqs. A.2-A.12; Paxton et al. 2019,
//! `ApJS` 243, 10).
//!
//! MESA holds `fp` and `ft` through the structure solve: its solver's
//! `set_vars` passes `skip_rotation` (`solver_support.f90:832`), and with
//! `w_div_wc_flag` off (the default) they carry no partials
//! (`hydro_rotation.f90:799-802`). [`HeldRotation`] is that held value;
//! the structure rows read it ([`crate::physics::StarStructure::rotation`]).
//!
//! State: `j_rot` is the only rotation quantity a state carries; `w`,
//! `i_rot` and `omega = j_rot / i_rot` are formed from it where they are
//! read. MESA keeps `omega` and `w_div_w_crit_roche` as arrays, but every
//! place that sets them after a change of mesh, mass or model forms them
//! from `j_rot` in the same order (`w` from `r`, `m` and `j_rot`, then
//! `i_rot`, then `omega`): the remesh (`mesh_adjust.f90:2096-2103`,
//! `adjust_mesh_split_merge.f90:165-172`), the mass change
//! (`adjust_mass.f90:1462, 1566`), reading a model (`read_model.f90:115`)
//! and the start of a step (`use_xh_to_update_i_rot`, `evolve.f90:343`).
//! Within a step MESA holds `w` through the structure solve
//! (`set_rotation_info(s, .true.)`, `hydro_vars.f90:541`), which
//! [`HeldRotation`] does here; `omega` is an unknown only inside
//! `solve_omega_mix` (`solve_omega_mix.f90:236`), which sets `j_rot` from
//! it at its end (`:288-290`).
//!
//! Scope: a single star with MESA's own fits. `use_other_eval_i_rot`,
//! `use_other_eval_fp_ft` and a binary's tidal deformation are not here,
//! and `simple_i_rot_flag` is.
//!
//! Upstream evaluates `eval_fp_ft` and `eval_i_rot` in its automatic-
//! differentiation types, whose division forms the value as `x * (1/y)`
//! (`auto_diff_real_1var_order1_module.f90:1074-1080`, `2var:1214-1223`)
//! and whose division by a constant `c` as `(1/c) * x`; the values here
//! follow that order, so that they are MESA's bit for bit.

use spyres_next_num::MathPolicy;

/// Exponent of `log(1 - w^5.626)` (`hydro_rotation.f90:51`).
pub const LOG_TERM_POWER: f64 = 5.626;

const TWO_THIRDS: f64 = 2.0 / 3.0;
const ONE_SIXTH: f64 = 1.0 / 6.0;

fn p2(x: f64) -> f64 {
    x * x
}
fn p4(x: f64) -> f64 {
    x * x * x * x
}
fn p6(x: f64) -> f64 {
    x * x * x * x * x * x
}

/// The controls of the rotation information.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotationControls {
    /// `w_div_wcrit_max` (default `0.89`).
    pub w_max: f64,
    /// `w_div_wcrit_max2` (default `0.90`).
    pub w_max2: f64,
    /// `w_div_wc_flag` (default off): the smooth cap of `w` between
    /// `w_max` and `w_max2`; off, `w` is clipped at `w_max`.
    pub w_div_wc_flag: bool,
    /// `simple_i_rot_flag` (default off): `i_rot = (2/3) r^2`.
    pub simple_i_rot: bool,
}

impl Default for RotationControls {
    fn default() -> Self {
        Self {
            w_max: 0.89,
            w_max2: 0.90,
            w_div_wc_flag: false,
            simple_i_rot: false,
        }
    }
}

/// `C(w)` of the Roche model (`hydro_rotation.f90:907-914`).
fn roche_c(o2: f64, o4: f64, o6: f64, lt: f64) -> f64 {
    1.0 + (17.0 / 60.0) * o2 + 0.4010 * o4 - 0.8606 * o6 - 0.9305 * lt
}

/// `A(w)` of the Roche model (`hydro_rotation.f90:890-896`).
fn roche_a(o4: f64, o6: f64, lt: f64) -> f64 {
    1.0 + 0.3293 * o4 - 0.4926 * o6 - 0.5560 * lt
}

/// `sigmoid` (`hydro_rotation.f90:916-920`).
fn sigmoid<P: MathPolicy>(x: f64, xmax1: f64, xmax2: f64) -> f64 {
    2.0 * (xmax2 - xmax1)
        / (1.0 + P::exp(-2.0 * (x.abs() - xmax1) / (xmax2 - xmax1)))
        - xmax2
        + 2.0 * xmax1
}

/// The dimensionless `j / sqrt(G m r_psi) = (2/3) w C(w) / A(w)`.
fn dimless_j<P: MathPolicy>(w: f64) -> f64 {
    let (w2, w4, w6) = (p2(w), p4(w), p6(w));
    let lt = P::ln(1.0 - P::pow(w, LOG_TERM_POWER));
    TWO_THIRDS * w * roche_c(w2, w4, w6, lt) / roche_a(w4, w6, lt)
}

/// `w_div_w_roche_jrot` (`hydro_rotation.f90:111-179`): `w` of a face of
/// specific angular momentum `jrot` (cm^2 s^-1), volume-equivalent radius
/// `rpsi` (cm) and enclosed mass `m` (g), by bisection to `1e-6`, under the
/// gravitational constant `cgrav` (cgs).
#[must_use]
pub fn w_of_j<P: MathPolicy>(
    rpsi: f64,
    m: f64,
    jrot: f64,
    cgrav: f64,
    c: &RotationControls,
) -> f64 {
    if jrot == 0.0 {
        return 0.0;
    }
    let mut dimless = jrot.abs() / (cgrav * m * rpsi).sqrt();
    let mut wr;
    if c.w_div_wc_flag {
        let lim1 = dimless_j::<P>(c.w_max);
        let lim2 = dimless_j::<P>(c.w_max2);
        wr = c.w_max2;
        if dimless.abs() > lim1 {
            dimless = sigmoid::<P>(dimless.abs(), lim1, lim2);
        }
    } else {
        wr = c.w_max;
        if dimless > dimless_j::<P>(wr) {
            return wr;
        }
    }
    let (mut hi, mut lo) = (wr, 0.0_f64);
    while hi - lo > 1.0e-6 {
        wr = 0.5 * (hi + lo);
        if dimless > dimless_j::<P>(wr) {
            lo = wr;
        } else {
            hi = wr;
        }
    }
    let w = 0.5 * (hi + lo);
    if jrot < 0.0 {
        -w
    } else {
        w
    }
}

/// `rpsi_from_re_factor` (`hydro_rotation.f90:874-880`, Fabry et al. 2022
/// eq. A.2).
fn rpsi_from_re(o2: f64, o4: f64, o6: f64) -> f64 {
    1.0 - ONE_SIXTH * o2 + 0.02025 * o4 - 0.03870 * o6
}

/// `pow(w, 2/3) rpsi_from_re_factor(w^2, w^4, w^6)`: the dimensionless
/// `r_psi (omega^2 / G m)^(1/3)` of `w`.
fn dimless_rpsi<P: MathPolicy>(w: f64) -> f64 {
    P::pow(w, TWO_THIRDS) * rpsi_from_re(p2(w), p4(w), p6(w))
}

/// `w_div_w_roche_omega` (`hydro_rotation.f90:56-108`): `w` of a face of
/// angular velocity `omega` (rad s^-1), volume-equivalent radius `rpsi`
/// (cm) and enclosed mass `m` (g), by bisection to `1e-6`, under the
/// gravitational constant `cgrav` (cgs) (`#2225`, rotation slice S2 step 6).
#[must_use]
pub fn w_of_omega<P: MathPolicy>(
    rpsi: f64,
    m: f64,
    omega: f64,
    cgrav: f64,
    c: &RotationControls,
) -> f64 {
    if omega == 0.0 {
        return 0.0;
    }
    let mut dimless =
        rpsi * P::pow(omega.abs(), TWO_THIRDS) / P::pow(cgrav * m, 1.0 / 3.0);
    let mut wr;
    if c.w_div_wc_flag {
        let lim1 = dimless_rpsi::<P>(c.w_max);
        let lim2 = dimless_rpsi::<P>(c.w_max2);
        wr = c.w_max2;
        if dimless.abs() > lim1 {
            dimless = sigmoid::<P>(dimless.abs(), lim1, lim2);
        }
    } else {
        wr = c.w_max;
        if dimless > dimless_rpsi::<P>(wr) {
            return wr;
        }
    }
    let (mut hi, mut lo) = (wr, 0.0_f64);
    while hi - lo > 1.0e-6 {
        wr = 0.5 * (hi + lo);
        if dimless > dimless_rpsi::<P>(wr) {
            lo = wr;
        } else {
            hi = wr;
        }
    }
    let w = 0.5 * (hi + lo);
    if omega < 0.0 {
        -w
    } else {
        w
    }
}

/// `eval_i_rot` (`hydro_rotation.f90:181-226`): the specific moment of
/// inertia (cm^2) of a face of radius `r` (cm) at `w`.
#[must_use]
pub fn i_rot<P: MathPolicy>(r: f64, w: f64, simple: bool) -> f64 {
    if simple {
        return TWO_THIRDS * r * r;
    }
    let (w2, w4, w6) = (p2(w), p4(w), p6(w));
    let lg = P::ln(1.0 - w4);
    // `w2/6d0` and `w2/5d0` of the AD type: `(1/c) * w2`.
    let re = r * (1.0 + (1.0 / 6.0) * w2 - 0.000_250_7 * w4 + 0.06075 * w6);
    let b = 1.0 + (1.0 / 5.0) * w2
        - 0.2735 * w4
        - 0.4327 * w6
        - ((3.0 / 2.0) * 0.5583) * lg;
    let a = 1.0 - 0.1076 * w4 - 0.2336 * w6 - 0.5583 * lg;
    TWO_THIRDS * (re * re) * b * (1.0 / a)
}

/// `eval_fp_ft` of a single star (`hydro_rotation.f90:748-806`): `(fp, ft,
/// r_polar, r_equatorial)` of a face of radius `r` (cm) at `w`.
#[must_use]
pub fn fp_ft<P: MathPolicy>(r: f64, w: f64) -> (f64, f64, f64, f64) {
    let w = w.abs();
    let (w2, w4, w6) = (p2(w), p4(w), p6(w));
    let lt = P::ln(1.0 - P::pow(w, LOG_TERM_POWER));
    let a = 1.0 + 0.3293 * w4 - 0.4926 * w6 - 0.5560 * lt;
    let inv_a = 1.0 / a;
    let fp = (1.0 - TWO_THIRDS * w2 - 0.2133 * w4 - 0.1068 * w6) * inv_a;
    let ft = (1.0 - 0.07955 * w4 - 0.2322 * w6) * inv_a;
    let r_eq = r * (1.0 + ONE_SIXTH * w2 - 0.005_124 * w4 + 0.06562 * w6);
    // `min(r_eq/(1 + 0.5 w2), r)`, `max(r, r_eq)`: gfortran's operand order.
    let pol = r_eq / (1.0 + 0.5 * w2);
    let r_polar = if pol < r { pol } else { r };
    let r_equatorial = if r > r_eq { r } else { r_eq };
    (fp, ft, r_polar, r_equatorial)
}

/// The rotation information of every face.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RotationInfo {
    /// `w_div_w_crit_roche`.
    pub w: Vec<f64>,
    /// `i_rot` (cm^2).
    pub i_rot: Vec<f64>,
    /// `omega` (rad s^-1).
    pub omega: Vec<f64>,
    /// `fp_rot`.
    pub fp: Vec<f64>,
    /// `ft_rot`.
    pub ft: Vec<f64>,
    /// `r_polar` (cm).
    pub r_polar: Vec<f64>,
    /// `r_equatorial` (cm).
    pub r_equatorial: Vec<f64>,
}

impl RotationInfo {
    /// `set_rotation_info` (`hydro_rotation.f90:537-586`) on faces of
    /// radius `r` (cm), enclosed mass `m` (g, the inner boundary's mass
    /// included) and specific angular momentum `j_rot` (cm^2 s^-1), under
    /// `cgrav`: `set_i_rot` (`w` from `j_rot`, then `i_rot`), `set_omega`,
    /// then `eval_fp_ft` per face.
    #[must_use]
    pub fn form<P: MathPolicy>(
        r: &[f64],
        m: &[f64],
        j_rot: &[f64],
        cgrav: f64,
        c: &RotationControls,
    ) -> Self {
        let nz = r.len();
        let mut out = Self {
            w: Vec::with_capacity(nz),
            i_rot: Vec::with_capacity(nz),
            omega: Vec::with_capacity(nz),
            fp: Vec::with_capacity(nz),
            ft: Vec::with_capacity(nz),
            r_polar: Vec::with_capacity(nz),
            r_equatorial: Vec::with_capacity(nz),
        };
        for k in 0..nz {
            let w = w_of_j::<P>(r[k], m[k], j_rot[k], cgrav, c);
            let ir = i_rot::<P>(r[k], w, c.simple_i_rot);
            let (fp, ft, rp, re) = fp_ft::<P>(r[k], w);
            out.w.push(w);
            out.i_rot.push(ir);
            out.omega.push(j_rot[k] / ir);
            out.fp.push(fp);
            out.ft.push(ft);
            out.r_polar.push(rp);
            out.r_equatorial.push(re);
        }
        out
    }
}

/// Rotation in the structure equations (`#2225`, rotation slice S1b).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StructureRotation {
    /// How `w`, `fp` and `ft` are formed.
    pub controls: RotationControls,
    /// `use_gravity_rotation_correction` (default on): `fp` multiplies
    /// gravity in `expected_HSE_grav_term` (`hydro_momentum.f90:351-352`),
    /// which both the momentum row and the temperature row read
    /// (`eval_dlnPdm_qhse`, `hydro_temperature.f90:409`).
    pub gravity_correction: bool,
    /// `mlt_use_rotation_correction` (default on): `ft / fp` multiplies the
    /// radiative gradient's factor (`turb_info.f90:125-134`), at every face
    /// the mixing-length theory evaluates ([`crate::mlt::FaceIn::gradr_factor`]).
    pub mlt_correction: bool,
}

impl Default for StructureRotation {
    fn default() -> Self {
        Self {
            controls: RotationControls::default(),
            gravity_correction: true,
            mlt_correction: true,
        }
    }
}

/// `fp_rot` and `ft_rot` per face, held through one try's structure
/// solve.
///
/// MESA forms them on the state of each try just before the solve. In
/// `do_step_part2` the try does its mass change (`evolve.f90:590`), then,
/// with `premix_omega` on (the default, `j_rot_flag` off), half of the
/// step's angular momentum mixing, `do_solve_omega_mix(s, 0.5*dt)`
/// (`evolve.f90:649`), and then `set_rotation_info(s, .false.)`
/// (`evolve.f90:651`): `w` by bisection from the mixed `j_rot` at the
/// try's radii, then `fp` and `ft` from `w`. Later `set_vars` calls before
/// the solve form them again from the same `w` and radii, so with the
/// same values, and the solve holds them. `set_i_rot` and `set_omega` in
/// `solve_omega_mix.f90:71-72` and, after the solve, in
/// `struct_burn_mix.f90:239-240` re-form `w`, `i_rot` and `omega` but not
/// `fp` and `ft`. A retry starts again from the restored start state, so
/// the held values are formed again, on the retry's own state, in the
/// same order. The caller forms them on the try's state after the mass
/// change and after the first half of the angular momentum mixing.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HeldRotation {
    /// `fp_rot` per face.
    pub fp: Vec<f64>,
    /// `ft_rot` per face.
    pub ft: Vec<f64>,
}

impl HeldRotation {
    /// The held factors of a try whose faces have `ln r` (ln cm), enclosed
    /// mass `m` (g) and specific angular momentum `j_rot` (cm^2 s^-1),
    /// under gravitational constant `cgrav`.
    ///
    /// # Errors
    ///
    /// `w_div_wc_flag`, whose path is not in (MESA then forms `fp` and
    /// `ft` again inside the solve, with their partials in `w`,
    /// `hydro_vars.f90:539`); inputs of different lengths.
    pub fn form<P: MathPolicy>(
        rot: &StructureRotation,
        ln_r: &[f64],
        m: &[f64],
        j_rot: &[f64],
        cgrav: f64,
    ) -> Result<Self, String> {
        if rot.controls.w_div_wc_flag {
            return Err("w_div_wc_flag: fp_rot and ft_rot formed inside \
                        the solve with partials in w are not ported"
                .into());
        }
        let nz = ln_r.len();
        if m.len() != nz || j_rot.len() != nz {
            return Err(format!(
                "rotation: {nz} radii, {} masses, {} j_rot",
                m.len(),
                j_rot.len()
            ));
        }
        let r: Vec<f64> = ln_r.iter().map(|v| P::exp(*v)).collect();
        let info = RotationInfo::form::<P>(&r, m, j_rot, cgrav, &rot.controls);
        Ok(Self {
            fp: info.fp,
            ft: info.ft,
        })
    }

    /// `ft_rot / fp_rot` per face, the factor on the radiative gradient
    /// (`turb_info.f90:126`, with MESA's default `gradr_factor = 1`); the
    /// automatic-differentiation division forms it as `ft * (1 / fp)`.
    ///
    /// # Errors
    ///
    /// A factor that is not finite (MESA: `is_bad_num(gradr_factor)`,
    /// `turb_info.f90:130-133`).
    pub fn gradr_factor(&self) -> Result<Vec<f64>, String> {
        self.fp
            .iter()
            .zip(&self.ft)
            .enumerate()
            .map(|(k, (fp, ft))| {
                let g = ft * (1.0 / fp);
                if g.is_finite() {
                    Ok(g)
                } else {
                    Err(format!("rotation: gradr factor {g} at face {k}"))
                }
            })
            .collect()
    }
}

/// The factor on the radiative gradient per face of `state` for a
/// component that evaluates the mixing-length theory outside the structure
/// solve (the mixing, predictive mixing), formed on `state` itself
/// ([`HeldRotation::form`], [`HeldRotation::gradr_factor`]); empty without
/// rotation or with `mlt_use_rotation_correction` off.
///
/// MESA's mixing reads `fp_rot` and `ft_rot` as the last `set_vars` before
/// `okay_to_set_mixing_info` is cleared formed them (`evolve.f90:593-632`):
/// from `w` of the remeshed `j_rot` and radii (`mesh_adjust.f90:2099`; at
/// the start of the step `use_xh_to_update_i_rot`, `evolve.f90:343`), as
/// the mass change does not form `w` again.
///
/// # Errors
///
/// Rotation without `j_rot` on `state`, `j_rot` without rotation, or
/// [`HeldRotation::form`]'s errors.
pub fn gradr_factors<P: MathPolicy>(
    rot: Option<&StructureRotation>,
    state: &spyres_next_engine::state::State,
) -> Result<Vec<f64>, String> {
    match (rot, state.j_rot.as_deref()) {
        (None, None) => Ok(Vec::new()),
        (None, Some(_)) => {
            Err("the state carries j_rot but the mixing has no rotation".into())
        }
        (Some(_), None) => {
            Err("rotation is on but the state carries no j_rot".into())
        }
        (Some(r), Some(_)) if !r.mlt_correction => Ok(Vec::new()),
        (Some(r), Some(j)) => HeldRotation::form::<P>(
            r,
            &state.ln_r,
            &enclosed_masses(state),
            j,
            crate::consts::G,
        )?
        .gradr_factor(),
    }
}

/// MESA's `s% m` per face of `state`: the mass inside the face, the inner
/// boundary's `M_center` included (`m(k) = M_center + q(k) xmstar`), which
/// `w_div_w_roche_jrot` reads (`hydro_rotation.f90:55-97`; `#2225`).
#[must_use]
pub fn enclosed_masses(state: &spyres_next_engine::state::State) -> Vec<f64> {
    let mc = state.inner.m;
    let mut m = crate::physics::face_masses(&state.dm);
    for v in &mut m {
        *v += mc;
    }
    m
}

/// MESA's `s% omega` of `state` (rad s^-1, `nz`, surface first):
/// `j_rot / i_rot`, with `w` and `i_rot` formed from `j_rot` on the
/// state's radii and enclosed masses (`set_i_rot`, `set_omega`,
/// `hydro_rotation.f90:360-397`), as `write_model` writes it
/// (`write_model.f90:199-201`). `None` when the state carries no `j_rot`.
#[must_use]
pub fn state_omega<P: MathPolicy>(
    state: &spyres_next_engine::state::State,
    controls: &RotationControls,
) -> Option<Vec<f64>> {
    let j_rot = state.j_rot.as_deref()?;
    let r: Vec<f64> = state.ln_r.iter().map(|&l| P::exp(l)).collect();
    let info = RotationInfo::form::<P>(
        &r,
        &enclosed_masses(state),
        j_rot,
        crate::consts::G,
        controls,
    );
    Some(info.omega)
}

/// The mixing's factor on the radiative gradient, formed on the state that
/// enters a try's mass change and read by the mixing after it (`#2225`,
/// rotation slice S2 step 1a).
///
/// MESA's mixing reads `fp_rot` and `ft_rot` formed from the stored
/// `w_div_w_crit_roche` (`set_rotation_info(s, .true.)` in
/// `set_hydro_vars`, `hydro_vars.f90:539-541`, called by
/// `set_vars_if_needed` at `evolve.f90:593` before `set_mixing_info` at
/// `:629`). The mass change (`do_adjust_mass`, `evolve.f90:590`) does not
/// store `w` (`set1_irot` keeps it local, `adjust_mass.f90:1232-1258`), so
/// `w` is the one formed before it: after a remesh by `adjust1_omega`
/// (`mesh_adjust.f90:2099`), otherwise by `use_xh_to_update_i_rot` at the
/// start of the step (`evolve.f90:343`). `fp` and `ft` depend on `w` alone
/// (`eval_fp_ft`, `hydro_rotation.f90:748-806`), so the factors are those
/// of the state entering the mass change, cell by cell. This engine's
/// mixing runs after the mass change ([`crate::time::LieSplitting`]), so
/// the mesh forms them there ([`MixingRotationRecord::record`]) and the
/// mixing reads them ([`MixingRotationRecord::read`]).
///
/// After a remesh the state entering the mass change carries the `j_rot`
/// of [`crate::rotation_mass::adjust_omega`], and the record forms `w` on
/// it at the new radii and masses, by the same bisection that
/// `adjust1_omega` uses to set the stored `w` (`mesh_adjust.f90:2099`).
///
/// The record is formed again on every try, keyed by the try's age, step
/// and cell count, and cleared when the try ends (accepted or rejected):
/// a record from another try is an error, never a value.
#[derive(Debug, Clone, Default)]
pub struct MixingRotationRecord(
    std::sync::Arc<std::sync::Mutex<Option<GradrRecord>>>,
);

/// The factors of one try ([`MixingRotationRecord`]).
#[derive(Debug, Clone, PartialEq)]
struct GradrRecord {
    age: u64,
    dt: u64,
    nz: usize,
    gradr: Vec<f64>,
}

impl MixingRotationRecord {
    /// Forms the factors of `state`, the try's state entering its mass
    /// change, under `rot` ([`gradr_factors`]), and keeps them for the try.
    ///
    /// # Errors
    ///
    /// As [`gradr_factors`]; a poisoned lock.
    pub fn record<P: MathPolicy>(
        &self,
        rot: &StructureRotation,
        state: &spyres_next_engine::state::State,
    ) -> Result<(), String> {
        let gradr = gradr_factors::<P>(Some(rot), state)?;
        let mut g = self
            .0
            .lock()
            .map_err(|_| "rotation record: poisoned lock")?;
        *g = Some(GradrRecord {
            age: state.age.to_bits(),
            dt: state.dt.to_bits(),
            nz: state.n_zones(),
            gradr,
        });
        Ok(())
    }

    /// The factors recorded for the try of `state`; `None` when the try
    /// made no mass change.
    ///
    /// # Errors
    ///
    /// A record of another try (age, step or cell count differ); a
    /// poisoned lock.
    pub fn read(
        &self,
        state: &spyres_next_engine::state::State,
    ) -> Result<Option<Vec<f64>>, String> {
        let g = self
            .0
            .lock()
            .map_err(|_| "rotation record: poisoned lock")?;
        match g.as_ref() {
            None => Ok(None),
            Some(r)
                if r.age == state.age.to_bits()
                    && r.dt == state.dt.to_bits()
                    && r.nz == state.n_zones() =>
            {
                Ok(Some(r.gradr.clone()))
            }
            Some(r) => Err(format!(
                "rotation record of another try (age {:e}, dt {:e}, {} cells) \
                 read by the try at age {:e}, dt {:e}, {} cells",
                f64::from_bits(r.age),
                f64::from_bits(r.dt),
                r.nz,
                state.age,
                state.dt,
                state.n_zones()
            )),
        }
    }

    /// Drops the record (the try ended).
    pub fn clear(&self) {
        if let Ok(mut g) = self.0.lock() {
            *g = None;
        }
    }
}

/// Rotation in the mesh component: how `j_rot` crosses a try's mass change
/// ([`crate::rotation_mass`]) and the mixing's factors recorded before it
/// ([`MixingRotationRecord`]).
#[derive(Debug, Clone, Default)]
pub struct MeshRotation {
    /// How `w`, `fp` and `ft` are formed, and the corrections on.
    pub structure: StructureRotation,
    /// `adjust_J_lost`'s controls.
    pub j_lost: crate::rotation_mass::JLostControls,
    /// Shared with the mixing.
    pub record: MixingRotationRecord,
    /// The try's `s% adjust_J_q`, shared with the timestep limits.
    pub adjust_j_q: TryAdjustJq,
    /// The angular momentum the try's mass change took out, shared with
    /// the run.
    pub ledger: JLedger,
    /// `omega_function_weight` of the omega mesh function
    /// ([`crate::rotation_mesh`]); `0`: off.
    pub omega_function_weight: f64,
}

/// Total angular momentum of `state` (g cm^2 s^-1), MESA's
/// `total_angular_momentum` (`star_utils.f90:1838-1846`):
/// `sum dm_bar j_rot` over the faces, with MESA's point masses `dm_bar`
/// (`set_dm_bar`: half the outer cell at the surface, the mean of the two
/// cells inside, and half the cell above plus the whole innermost cell at
/// the centre); `0` without `j_rot`.
#[must_use]
pub fn total_angular_momentum(state: &spyres_next_engine::state::State) -> f64 {
    let Some(j) = state.j_rot.as_deref() else {
        return 0.0;
    };
    let dm = &state.dm;
    let nz = dm.len().min(j.len());
    let mut total = 0.0;
    for k in 0..nz {
        let dm_bar = if k == 0 {
            0.5 * dm[0]
        } else if k + 1 == nz {
            0.5 * dm[k - 1] + dm[k]
        } else {
            0.5 * (dm[k - 1] + dm[k])
        };
        total += dm_bar * j[k];
    }
    total
}

/// The angular momentum a step's mass change took out of the star
/// (g cm^2 s^-1, [`crate::rotation_mass::JMassChange::j_lost`]): the mesh
/// adds each try's loss and keeps it for the step it accepts, dropping a
/// rejected try's; the run reads the accepted step's with
/// [`JLedger::take_step`], so that `J_start - J_lost - J_end` measures
/// what the step did to the total that it should not have.
#[derive(Debug, Clone, Default)]
pub struct JLedger(std::sync::Arc<std::sync::Mutex<(f64, f64)>>);

impl JLedger {
    /// Adds `lost` to the current try's loss.
    pub fn add_try(&self, lost: f64) {
        if let Ok(mut g) = self.0.lock() {
            g.0 += lost;
        }
    }

    /// The current try ended: kept for its step when `accepted`, dropped
    /// otherwise.
    pub fn end_try(&self, accepted: bool) {
        if let Ok(mut g) = self.0.lock() {
            if accepted {
                g.1 = g.0;
            }
            g.0 = 0.0;
        }
    }

    /// The last accepted step's loss, which it clears.
    #[must_use]
    pub fn take_step(&self) -> f64 {
        self.0
            .lock()
            .map_or(f64::NAN, |mut g| std::mem::replace(&mut g.1, 0.0))
    }

    /// Restores the last accepted step's loss after a step-level retry.
    pub fn restore_step(&self, lost: f64) {
        if let Ok(mut g) = self.0.lock() {
            g.1 = lost;
        }
    }
}

/// `s% adjust_J_q` of the current try, which `adjust_J_lost` writes in the
/// try's mass change (`adjust_mass.f90:1493, 1515, 1547`) and the
/// `adjust_J_q` timestep limit reads at the end of the same try
/// (`check_adjust_J_q`, `timestep.f90:1941-1958`; `#2225`, rotation slice
/// S2 step 1b).
///
/// MESA keeps the value between tries and steps, but its only reader acts
/// only with `do_adjust_J_lost` and `mstar_dot < 0` (`timestep.f90:1950`),
/// and then the try's own mass change ran `adjust_J_lost`, which set it
/// (`mass_lost > 0`). So the value read is always the try's own, and a
/// restart has nothing to carry. Here the mesh keeps it per try, keyed by
/// the try's age and step, and clears it when the try ends (accepted or
/// rejected): a value from another try is an error, never read.
#[derive(Debug, Clone, Default)]
pub struct TryAdjustJq(std::sync::Arc<std::sync::Mutex<Option<JqEntry>>>);

/// One try's mass change as the `adjust_J_q` limit reads it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct JqEntry {
    age: u64,
    dt: u64,
    delta_m: f64,
    adjust_j_q: Option<f64>,
}

impl TryAdjustJq {
    /// Keeps, for the try of `state`, its mass change `delta_m` (g) and
    /// the `adjust_J_q` it set (`None`: `do_adjust_J_lost` off).
    pub fn set(
        &self,
        state: &spyres_next_engine::state::State,
        delta_m: f64,
        adjust_j_q: Option<f64>,
    ) {
        if let Ok(mut g) = self.0.lock() {
            *g = Some(JqEntry {
                age: state.age.to_bits(),
                dt: state.dt.to_bits(),
                delta_m,
                adjust_j_q,
            });
        }
    }

    /// `(delta_m, adjust_J_q)` of the try of `state`; `None` when the try
    /// made no mass change.
    ///
    /// # Errors
    ///
    /// A value of another try; a poisoned lock.
    pub fn get(
        &self,
        state: &spyres_next_engine::state::State,
    ) -> Result<Option<(f64, Option<f64>)>, String> {
        let g = self.0.lock().map_err(|_| "adjust_J_q: poisoned lock")?;
        match g.as_ref() {
            None => Ok(None),
            Some(e)
                if e.age == state.age.to_bits()
                    && e.dt == state.dt.to_bits() =>
            {
                Ok(Some((e.delta_m, e.adjust_j_q)))
            }
            Some(e) => Err(format!(
                "adjust_J_q of another try (age {:e}, dt {:e}) read by the \
                 try at age {:e}, dt {:e}",
                f64::from_bits(e.age),
                f64::from_bits(e.dt),
                state.age,
                state.dt
            )),
        }
    }

    /// Drops the value (the try ended).
    pub fn clear(&self) {
        if let Ok(mut g) = self.0.lock() {
            *g = None;
        }
    }
}

/// Gives rotation `rot` to the structure, the mixing, the mesh and the
/// timestep limits, with `adjust_J_lost` controls `j_lost`; the mesh and
/// the mixing share one [`MixingRotationRecord`], the mesh and the limits
/// one [`TryAdjustJq`]. Returns the mesh's [`JLedger`].
pub fn install(
    comps: &mut spyres_next_engine::Components<
        spyres_next_num::Exact,
        crate::StarRecipe,
    >,
    rot: StructureRotation,
    j_lost: crate::rotation_mass::JLostControls,
) -> JLedger {
    let record = MixingRotationRecord::default();
    let ledger = JLedger::default();
    let adjust_j_q = TryAdjustJq::default();
    comps.limits.adjust_j_q = Some(adjust_j_q.clone());
    comps.physics.rotation = Some(rot);
    comps.transport.rotation = Some(rot);
    comps.transport.rotation_record = Some(record.clone());
    comps.mesh.rotation = Some(MeshRotation {
        structure: rot,
        j_lost,
        record,
        adjust_j_q,
        ledger: ledger.clone(),
        omega_function_weight: 0.0,
    });
    ledger
}
