// SPDX-License-Identifier: GPL-3.0-only
//! GYRE `context_t` (`context/context_m.fypp`), the state types
//! (`context/state_m.fypp`) and the context-dependent frequency scales and
//! shifts (`common/freq_context_m.fypp`). Rotation models are in
//! [`crate::rot`], the model-only frequency scales in [`crate::freq`].

use std::sync::atomic::{AtomicBool, Ordering};

use crate::atmos::{eval_atmos_coeffs_isothrm, eval_atmos_coeffs_unno};
use crate::atmos_cutoff::eval_atmos_cutoff_freqs;
use crate::constants::GyreConstants;
use crate::crmath::exp_c;
use crate::fcomplex::Cplx;
use crate::forum::sort_indices;
use crate::freq::{freq_scale_, freq_scale_evol_model_, freq_scale_model_};
use crate::grid::{Grid, Point};
use crate::interp::{CubicInterp, Interp};
use crate::model::{idx, EvolModel, ListReader};
use crate::par::{ModePar, OscPar, RotPar};
use crate::rot::RotModel;
use crate::GyreError;
use spyres_math::{f_div_mesa, f_max_mesa, f_min_mesa};

/// `state_rt` (`state_m.fypp:30-32`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct StateR {
    /// Component `omega`.
    pub omega: f64,
}

/// `state_ct` (`state_m.fypp:34-37`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct StateC {
    /// Component `omega`.
    pub omega: Cplx,
    /// Component `omega_r`.
    pub omega_r: f64,
}

/// `MODEL_DEPS_SOURCE`, `FILE_DEPS_SOURCE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DepsSource {
    Model,
    File,
}

/// `MODEL_OMEGA_ROT_SOURCE`, `UNIFORM_OMEGA_ROT_SOURCE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OmegaRotSource {
    Model,
    Uniform,
}

/// `context_t`: model, end points, azimuthal order and rotation model.
#[derive(Debug, Clone)]
pub struct Context<'a> {
    /// The model `ml`.
    pub ml: &'a EvolModel,
    /// Constants (`constants_m`, `math_m`).
    pub k: &'a GyreConstants,
    /// Inner point `pt_i`.
    pub pt_i: Point,
    /// Outer point `pt_o`.
    pub pt_o: Point,
    /// Azimuthal order `m`.
    pub m: i32,
    /// Harmonic degree `l` of the `md_p` the context was built from, which
    /// upstream's `freq_scale(units, cx, md_p, os_p)` receives again.
    l: i32,
    /// `os_p%outer_bound` and `os_p%outer_bound_cutoff`, likewise.
    outer_bound: String,
    outer_bound_cutoff: String,
    rt: RotModel,
    omega_rot_source: OmegaRotSource,
    omega_rot_: f64,
    deps_source: DepsSource,
    complex_lambda: bool,
    ci_eps_rho: Option<CubicInterp<Cplx>>,
    ci_eps_t: Option<CubicInterp<Cplx>>,
}

/// `eval_cutoff_freqs` warns once (`freq_context_m.fypp:230`, `SAVE`).
static CUTOFF_WARNED: AtomicBool = AtomicBool::new(false);

impl<'a> Context<'a> {
    /// `context_t(ml, gr, md_p, os_p, rt_p)` (`context_m.fypp:100-146`).
    ///
    /// # Errors
    ///
    /// [`GyreError::Unported`] for `coriolis_method = 'TAR'`;
    /// [`GyreError::Abort`] for invalid options; errors of reading the
    /// epsilon-partials file.
    pub fn new(
        ml: &'a EvolModel,
        k: &'a GyreConstants,
        gr: &Grid,
        md_p: &ModePar,
        os_p: &OscPar,
        rt_p: &RotPar,
    ) -> Result<Self, GyreError> {
        let rt = RotModel::new(md_p, rt_p)?;
        let (omega_rot_source, omega_rot_) =
            match rt_p.omega_rot_source.as_str() {
                "MODEL" => (OmegaRotSource::Model, 0.0),
                "UNIFORM" => (
                    OmegaRotSource::Uniform,
                    rt_p.omega_rot
                        / freq_scale_model_(&rt_p.omega_rot_units, ml, k)?,
                ),
                _ => return Err(GyreError::Abort("invalid Omega_rot_source")),
            };
        let (deps_source, ci_eps_rho, ci_eps_t) =
            match os_p.deps_source.as_str() {
                "MODEL" => (DepsSource::Model, None, None),
                "FILE" => {
                    let (a, b) = read_deps_(ml, os_p, k)?;
                    (DepsSource::File, Some(a), Some(b))
                }
                _ => return Err(GyreError::Abort("invalid deps_source")),
            };
        Ok(Self {
            ml,
            k,
            pt_i: gr.pt_i(),
            pt_o: gr.pt_o(),
            m: md_p.m,
            l: md_p.l,
            outer_bound: os_p.outer_bound.clone(),
            outer_bound_cutoff: os_p.outer_bound_cutoff.clone(),
            rt,
            omega_rot_source,
            omega_rot_,
            deps_source,
            complex_lambda: rt_p.complex_lambda,
            ci_eps_rho,
            ci_eps_t,
        })
    }

    /// `model()` (`context_m.fypp:150-163`).
    #[must_use]
    pub fn model(&self) -> &'a EvolModel {
        self.ml
    }

    /// `point_i()` (`context_m.fypp:167-180`).
    #[must_use]
    pub fn point_i(&self) -> Point {
        self.pt_i
    }

    /// `point_o()` (`context_m.fypp:184-197`).
    #[must_use]
    pub fn point_o(&self) -> Point {
        self.pt_o
    }

    /// `omega_c(Omega_rot, st)` for a real state (`omega_c_r_`).
    #[must_use]
    pub fn omega_c_r(&self, omega_rot: f64, omega: f64) -> f64 {
        omega - f64::from(self.m) * omega_rot
    }

    /// `omega_c(Omega_rot, st)` for a complex state (`omega_c_c_`,
    /// `context_m.fypp:220-248`) without `use_omega_r`:
    /// `st%omega - m*Omega_rot`.
    #[must_use]
    pub fn omega_c_c(&self, omega_rot: f64, omega: Cplx) -> Cplx {
        omega - Cplx::from_real(f64::from(self.m) * omega_rot)
    }

    /// `omega_c_c_` with `use_omega_r = .TRUE.`: `st%omega_r - m*Omega_rot`.
    #[must_use]
    pub fn omega_c_c_use_omega_r(&self, omega_rot: f64, omega_r: f64) -> Cplx {
        Cplx::from_real(omega_r - f64::from(self.m) * omega_rot)
    }

    /// `lambda(Omega_rot, st)` for a real state (`lambda_r_`,
    /// `context_m.fypp:252-267`).
    #[must_use]
    pub fn lambda_r(&self, omega_rot: f64, omega: f64) -> f64 {
        self.rt.lambda(omega_rot, Cplx::from_real(omega)).re
    }

    /// `lambda(Omega_rot, st)` for a complex state (`lambda_c_`,
    /// `context_m.fypp:271-294`).
    #[must_use]
    pub fn lambda_c_st(&self, omega_rot: f64, st: &StateC) -> Cplx {
        if self.complex_lambda {
            self.rt.lambda(omega_rot, st.omega)
        } else {
            self.rt.lambda(omega_rot, Cplx::from_real(st.omega_r))
        }
    }

    /// [`Self::lambda_c_st`] without a state. Only the null rotation model
    /// can be built and its `lambda` does not read the frequency, so the
    /// state is not needed; a rotation model that reads it must use
    /// [`Self::lambda_c_st`].
    ///
    /// # Errors
    ///
    /// None for the null rotation model.
    pub fn lambda_c(&self, omega_rot: f64) -> Result<Cplx, GyreError> {
        Ok(self.lambda_c_st(omega_rot, &StateC::default()))
    }

    /// `l_e(Omega_rot, st)` for a real state (`l_e_r_`,
    /// `context_m.fypp:298-313`).
    #[must_use]
    pub fn l_e_r(&self, omega_rot: f64, omega: f64) -> f64 {
        self.rt.l_e(omega_rot, Cplx::from_real(omega)).re
    }

    /// `l_e(Omega_rot, st)` for a complex state (`l_e_c_`,
    /// `context_m.fypp:317-340`).
    #[must_use]
    pub fn l_e_c_st(&self, omega_rot: f64, st: &StateC) -> Cplx {
        if self.complex_lambda {
            self.rt.l_e(omega_rot, st.omega)
        } else {
            self.rt.l_e(omega_rot, Cplx::from_real(st.omega_r))
        }
    }

    /// [`Self::l_e_c_st`] without a state (see [`Self::lambda_c`]).
    ///
    /// # Errors
    ///
    /// None for the null rotation model.
    pub fn l_e_c(&self, omega_rot: f64) -> Result<Cplx, GyreError> {
        Ok(self.l_e_c_st(omega_rot, &StateC::default()))
    }

    /// `Omega_rot(pt)` (`context_m.fypp:344-372`).
    ///
    /// # Errors
    ///
    /// Model interpolation errors.
    pub fn omega_rot(&self, pt: Point) -> Result<f64, GyreError> {
        match self.omega_rot_source {
            OmegaRotSource::Model => self.ml.coeff(idx::OMEGA_ROT, pt),
            OmegaRotSource::Uniform => Ok(self.omega_rot_),
        }
    }

    /// `set_Omega_rot(Omega_rot)` (`context_m.fypp:376-391`).
    pub fn set_omega_rot(&mut self, omega_rot: f64) {
        self.omega_rot_ = omega_rot;
    }

    /// The `FILE_DEPS_SOURCE` evaluation of `eps_rho`/`eps_T`
    /// (`context_m.fypp:421-437`): the spline value at `omega` clamped to
    /// the table.
    fn eps_from_file(
        ci: &CubicInterp<Cplx>,
        omega: f64,
    ) -> Result<Cplx, GyreError> {
        let omega_min = ci.get_x_min();
        let omega_max = ci.get_x_max();
        // MIN(MAX(st%omega_r, omega_min), omega_max) (context_m.fypp:424-426):
        // `maxsd omega_min,omega_r` then `minsd omega_max` (context_m.o
        // eps_t_c_+0xa2/+0xa8, eps_rho_c_+0x9e/+0xa4, eps_t_r_+0xa1/+0xa7,
        // eps_rho_r_+0x9d/+0xa3)
        let omega = f_min_mesa(f_max_mesa(omega, omega_min), omega_max);
        ci.eval_f(omega)
    }

    fn file_interp(
        ci: Option<&CubicInterp<Cplx>>,
    ) -> Result<&CubicInterp<Cplx>, GyreError> {
        ci.ok_or(GyreError::Abort("invalid deps_source"))
    }

    /// `eps_rho(st, pt)` for a real state (`eps_rho_r_`,
    /// `context_m.fypp:398-444`); the complex table value is assigned to a
    /// real, which keeps its real part.
    ///
    /// # Errors
    ///
    /// Model interpolation errors.
    pub fn eps_rho_r(&self, st: &StateR, pt: Point) -> Result<f64, GyreError> {
        match self.deps_source {
            DepsSource::Model => self.ml.coeff(idx::EPS_RHO, pt),
            DepsSource::File => Ok(Self::eps_from_file(
                Self::file_interp(self.ci_eps_rho.as_ref())?,
                st.omega,
            )?
            .re),
        }
    }

    /// `eps_T(st, pt)` for a real state (`eps_t_r_`).
    ///
    /// # Errors
    ///
    /// Model interpolation errors.
    pub fn eps_t_r(&self, st: &StateR, pt: Point) -> Result<f64, GyreError> {
        match self.deps_source {
            DepsSource::Model => self.ml.coeff(idx::EPS_T, pt),
            DepsSource::File => Ok(Self::eps_from_file(
                Self::file_interp(self.ci_eps_t.as_ref())?,
                st.omega,
            )?
            .re),
        }
    }

    /// Error unless `eps_rho`/`eps_T` can be evaluated without `st%omega_r`
    /// (model source). A FILE source interpolates at `st%omega_r`
    /// (`context_m.fypp:426`), which the state-less callers do not carry.
    ///
    /// # Errors
    ///
    /// [`GyreError::Abort`] for a FILE `deps_source`.
    pub fn require_state_free_eps(&self) -> Result<(), GyreError> {
        match self.deps_source {
            DepsSource::Model => Ok(()),
            DepsSource::File => Err(GyreError::Abort(
                "deps_source FILE needs st%omega_r: not threaded through the nonadiabatic build",
            )),
        }
    }

    /// `eps_rho(st, pt)` for a complex state (`eps_rho_c_`); the table is
    /// clamped at `st%omega_r`.
    ///
    /// # Errors
    ///
    /// Model interpolation errors.
    pub fn eps_rho_c_st(
        &self,
        st: &StateC,
        pt: Point,
    ) -> Result<Cplx, GyreError> {
        match self.deps_source {
            DepsSource::Model => {
                Ok(Cplx::from_real(self.ml.coeff(idx::EPS_RHO, pt)?))
            }
            DepsSource::File => Self::eps_from_file(
                Self::file_interp(self.ci_eps_rho.as_ref())?,
                st.omega_r,
            ),
        }
    }

    /// `eps_T(st, pt)` for a complex state (`eps_t_c_`).
    ///
    /// # Errors
    ///
    /// Model interpolation errors.
    pub fn eps_t_c_st(
        &self,
        st: &StateC,
        pt: Point,
    ) -> Result<Cplx, GyreError> {
        match self.deps_source {
            DepsSource::Model => {
                Ok(Cplx::from_real(self.ml.coeff(idx::EPS_T, pt)?))
            }
            DepsSource::File => Self::eps_from_file(
                Self::file_interp(self.ci_eps_t.as_ref())?,
                st.omega_r,
            ),
        }
    }

    /// [`Self::eps_rho_c_st`] for the model source, which does not read the
    /// state.
    ///
    /// # Errors
    ///
    /// Model interpolation errors; [`GyreError::Abort`] for a file source,
    /// which needs the state.
    pub fn eps_rho_c(&self, pt: Point) -> Result<Cplx, GyreError> {
        match self.deps_source {
            DepsSource::Model => self.eps_rho_c_st(&StateC::default(), pt),
            DepsSource::File => Err(GyreError::Abort(
                "eps_rho_c needs a state: use eps_rho_c_st",
            )),
        }
    }

    /// [`Self::eps_t_c_st`] for the model source (see [`Self::eps_rho_c`]).
    ///
    /// # Errors
    ///
    /// As [`Self::eps_rho_c`].
    pub fn eps_t_c(&self, pt: Point) -> Result<Cplx, GyreError> {
        match self.deps_source {
            DepsSource::Model => self.eps_t_c_st(&StateC::default(), pt),
            DepsSource::File => {
                Err(GyreError::Abort("eps_t_c needs a state: use eps_t_c_st"))
            }
        }
    }

    /// `freq_scale(units, cx, md_p, os_p)` (`freq_context_m.fypp:64-111`,
    /// then `freq_scale_evol_context_`, `freq_m.fypp`). `md_p` and `os_p`
    /// are the ones the context was built from.
    ///
    /// # Errors
    ///
    /// [`GyreError::Abort`] for invalid units or an outer boundary with no
    /// cutoff frequencies; model errors.
    pub fn freq_scale(&self, units: &str) -> Result<f64, GyreError> {
        let twopi = self.k.math.twopi;
        let l = f64::from(self.l);
        let lambda = l * (l + 1.0);
        match units {
            "ACOUSTIC_DELTA" => {
                Ok(1.0 / (twopi * self.ml.delta_p(self.pt_i.x, self.pt_o.x)?))
            }
            "GRAVITY_DELTA" => Ok(1.0
                / (twopi
                    * self.ml.delta_g(self.pt_i.x, self.pt_o.x, lambda)?)),
            "UPPER_DELTA" => {
                let dp = self.ml.delta_p(self.pt_i.x, self.pt_o.x)?;
                let dg = self.ml.delta_g(self.pt_i.x, self.pt_o.x, lambda)?;
                // maxsd dg,dp (freq_context_m.o freq_scale_context_+0x115)
                Ok(1.0 / (twopi * f_max_mesa(dp, dg)))
            }
            "LOWER_DELTA" => {
                let dp = self.ml.delta_p(self.pt_i.x, self.pt_o.x)?;
                let dg = self.ml.delta_g(self.pt_i.x, self.pt_o.x, lambda)?;
                // minsd dg,dp (freq_context_m.o freq_scale_context_+0x25d)
                Ok(1.0 / (twopi * f_min_mesa(dp, dg)))
            }
            // `-l*(l+1)/(2*m*Omega_rot)` parses as `-(l*(l+1)/(...))`:
            // freq_context_m.o freq_scale_context_+0x89c..0x8a0 divides and
            // then flips the sign bit (xorpd), so the l = 0, m = 0 quotient
            // 0/0 (default NaN, sign set) comes out as +NaN. The negation is
            // done on the bits so the compiler cannot move it into the
            // dividend (#1572).
            // `f_div_mesa` matches x86 `divsd` (0/0 -> -NaN) and keeps LLVM
            // from folding `neg_bits` into the dividend (#1572).
            "ROSSBY_I" => Ok(neg_bits(f_div_mesa(
                f64::from(self.l * (self.l + 1)),
                2.0 * f64::from(self.m) * self.omega_rot(self.pt_i)?,
            ))),
            "ROSSBY_O" => Ok(neg_bits(f_div_mesa(
                f64::from(self.l * (self.l + 1)),
                2.0 * f64::from(self.m) * self.omega_rot(self.pt_o)?,
            ))),
            // freq_scale_evol_context_ (freq_context_m.fypp:115-142)
            "ACOUSTIC_CUTOFF" => {
                let (_, hi) = self.eval_cutoff_freqs(self.pt_o)?;
                Ok(1.0 / hi)
            }
            "GRAVITY_CUTOFF" => {
                let (lo, _) = self.eval_cutoff_freqs(self.pt_o)?;
                Ok(1.0 / lo)
            }
            _ => freq_scale_evol_model_(units, self.ml, self.k),
        }
    }

    /// `freq_shift(frame, cx, md_p)` (`freq_context_m.fypp:146-178`).
    ///
    /// # Errors
    ///
    /// [`GyreError::Abort`] for an invalid frame; model errors.
    pub fn freq_shift(&self, frame: &str) -> Result<f64, GyreError> {
        match frame {
            "INERTIAL" => Ok(0.0),
            // Upstream bug reproduced: #1360 (freq_context_m.fypp:169);
            // the COROT_O case also uses pt_i.
            "COROT_I" | "COROT_O" => {
                Ok(-(f64::from(self.m) * self.omega_rot(self.pt_i)?))
            }
            _ => Err(GyreError::Abort("Invalid frequency frame")),
        }
    }

    /// `eval_cutoff_freqs(ml, pt, md_p, os_p, lo, hi)`
    /// (`freq_context_m.fypp:182-246`).
    fn eval_cutoff_freqs(&self, pt: Point) -> Result<(f64, f64), GyreError> {
        let outer_bound = if self.outer_bound_cutoff.is_empty() {
            self.outer_bound.as_str()
        } else {
            self.outer_bound_cutoff.as_str()
        };
        let l = f64::from(self.l);
        let lambda = l * (l + 1.0);
        let (v, a_s, c_1, gamma_1) = match outer_bound {
            "VACUUM" => {
                return Err(GyreError::Abort(
                    "Cutoff frequencies cannot be evaluated for VACUUM outer boundary condition",
                ))
            }
            "DZIEM" => {
                return Err(GyreError::Abort(
                    "Cutoff frequencies cannot be evaluated for DZIEM outer boundary condition",
                ))
            }
            "ISOTHERMAL" | "JCD" => eval_atmos_coeffs_isothrm(self.ml, pt)?,
            "UNNO" => eval_atmos_coeffs_unno(self.ml, pt)?,
            _ => return Err(GyreError::Abort("Invalid outer_bound")),
        };
        let out = eval_atmos_cutoff_freqs(v, a_s, c_1, gamma_1, lambda)?;
        if !CUTOFF_WARNED.swap(true, Ordering::Relaxed) {
            crate::warn::warn(
                "gyre/gyre/src/common/freq_context_m.fypp",
                238,
                "WARNING: cutoff frequencies do not account for rotation effects",
            );
        }
        Ok(out)
    }
}

/// `read_deps_(ml, os_p, ci_eps_rho, ci_eps_T)` (`context_m.fypp:451-471`).
///
/// # Errors
///
/// [`GyreError::Abort`] for an invalid `deps_file_format` or an unreadable
/// file; interpolation errors.
/// Unary minus as gfortran emits it (`xorpd` with the sign mask): flips the
/// sign bit of every value, NaN included.
fn neg_bits(x: f64) -> f64 {
    f64::from_bits(x.to_bits() ^ 0x8000_0000_0000_0000)
}

fn read_deps_(
    ml: &EvolModel,
    os_p: &OscPar,
    k: &GyreConstants,
) -> Result<(CubicInterp<Cplx>, CubicInterp<Cplx>), GyreError> {
    match os_p.deps_file_format.as_str() {
        "WOLF" => read_deps_wolf_(ml, os_p, k),
        _ => Err(GyreError::Abort("invalid deps_file_format")),
    }
}

/// `read_deps_wolf_(ml, os_p, ci_eps_rho, ci_eps_T)`
/// (`context_m.fypp:475-569`): epsilon partials in the format of Wolf,
/// Townsend & Bildsten (2018). The `eps_T` table uses `A_phase` upstream
/// (`context_m.fypp:550`), which is reproduced (#1361).
fn read_deps_wolf_(
    ml: &EvolModel,
    os_p: &OscPar,
    k: &GyreConstants,
) -> Result<(CubicInterp<Cplx>, CubicInterp<Cplx>), GyreError> {
    let text = std::fs::read_to_string(&os_p.deps_file)
        .map_err(|_| GyreError::Abort("cannot open deps_file"))?;
    let parse = |t: &str| {
        t.replace(['d', 'D'], "e")
            .parse::<f64>()
            .map_err(|_| GyreError::Abort("invalid real in deps_file"))
    };
    // Open the file and skip the header line; count lines
    let mut rd = ListReader::new(&text);
    rd.skip_record();
    let n = rd.records_left();
    let mut rd = ListReader::new(&text);
    rd.skip_record();
    let mut period = Vec::with_capacity(n);
    let mut a_norm = Vec::with_capacity(n);
    let mut b_norm = Vec::with_capacity(n);
    let mut a_phase = Vec::with_capacity(n);
    for _ in 0..n {
        let it = rd.read_items(5)?;
        period.push(parse(it[0])?);
        a_norm.push(parse(it[1])?);
        b_norm.push(parse(it[2])?);
        a_phase.push(parse(it[3])?);
        // B_phase (it[4]) is read and negated upstream but never used.
        parse(it[4])?;
    }
    // Convert periods to dimensionless frequencies
    let hz = freq_scale_model_("HZ", ml, k)?;
    let omega: Vec<f64> = period.iter().map(|&p| 1.0 / (p * hz)).collect();
    // Reverse the phase sign (Wolf et al assume exp(i omega t))
    let a_phase: Vec<f64> = a_phase.iter().map(|&p| -p).collect();
    // Calculate complex eps_* terms
    let i_unit = Cplx::new(0.0, 1.0);
    let phase = |j: usize| exp_c(i_unit * Cplx::from_real(a_phase[j]));
    let eps_rho: Vec<Cplx> = (0..n)
        .map(|j| Cplx::real_mul(a_norm[j], phase(j)))
        .collect();
    // Upstream bug reproduced: #1361 (context_m.fypp:550, A_phase for eps_T).
    let eps_t: Vec<Cplx> = (0..n)
        .map(|j| Cplx::real_mul(b_norm[j], phase(j)))
        .collect();
    // Sort in order of increasing omega
    let j: Vec<usize> = sort_indices(&omega, false)
        .iter()
        .map(|&i| usize::try_from(i - 1).unwrap_or(0))
        .collect();
    let omega: Vec<f64> = j.iter().map(|&i| omega[i]).collect();
    let eps_rho: Vec<Cplx> = j.iter().map(|&i| eps_rho[i]).collect();
    let eps_t: Vec<Cplx> = j.iter().map(|&i| eps_t[i]).collect();
    // Set up interpolating functions
    Ok((
        CubicInterp::new_eval_derivs(&omega, &eps_rho, "SPLINE", None, None)?,
        CubicInterp::new_eval_derivs(&omega, &eps_t, "SPLINE", None, None)?,
    ))
}

/// `freq_scale_(units)` for callers that have no model.
///
/// # Errors
///
/// [`GyreError::Abort`] for invalid units.
pub fn freq_scale_plain(units: &str) -> Result<f64, GyreError> {
    freq_scale_(units)
}
