// SPDX-License-Identifier: GPL-3.0-or-later
//! TDC inputs at the faces of a captured `1.3M_ms_high_Z` window (`#2225`,
//! P4, marks e and f), for the engine kernel and the frozen reference alike.
//!
//! The capture holds the start state of each step's first solver call and
//! the microphysics there (`AUX`). A face's inputs are rebuilt as MESA's
//! `set_mlt_vars` forms them for MESA's default controls: cell values
//! averaged with the mass weights `alfa = dq(k-1) / (dq(k-1) + dq(k))`,
//! `gradr` and `gradT` as captured at the face, `gradL = grada` at the face
//! (`use_Ledoux_criterion = .false.`), `Hp = min(P / (rho g),
//! sqrt(P / G) / rho)`, no change of volume, no `Eq / w` and no enthalpy
//! flux limiter, the captured `mlt_vc` as the starting speed and the
//! residual scale `max(|L(k)|, 1e-3 max L)` of the first iteration
//! (`turb_support.f90:320-327`). The rebuilt inputs are close to MESA's,
//! not equal to them; the comparisons that use them compare two kernels on
//! the same inputs.

#![allow(dead_code)]

use std::path::PathBuf;

use spyres_next_capture::Capture;
use spyres_next_num::{Exact, Real};
use spyres_next_star::dual::Dual;
use spyres_next_star::tdc::{TdcControls, TdcFace, TdcStep};
use spyres_turb::tdc_dual::TdcLift;
use spyres_turb::{TdcInputs, TdcParams};

/// Directory of one captured window, from `SPYRES_TDC_CAPTURE`.
pub const CAPTURE_VAR: &str = "SPYRES_TDC_CAPTURE";

/// `standard_cgrav` (cm^3 g^-1 s^-2).
pub const CGRAV: f64 = 6.674_30e-8;

/// MESA's defaults for the case: `mixing_length_alpha = 2`, the TDC alphas
/// of `controls.defaults` and `include_mlt_corr_to_TDC = .true.`.
pub const CONTROLS: TdcControls = TdcControls {
    alpha: 2.0,
    alpha_d: 1.0,
    alpha_r: 0.0,
    alpha_pt: 0.0,
    alpha_c: 1.0,
    alpha_s: 1.0,
    include_mlt_corr: true,
    use_flux_limiter: false,
};

/// The capture directory. Unset, the test fails, as the project's rule on
/// missing test inputs asks (`SPYRES_REQUIRE_ZERO_SKIPS`, on unless set to
/// `0`); with `SPYRES_REQUIRE_ZERO_SKIPS=0` it says so and is skipped.
pub fn capture_dir(what: &str) -> Option<PathBuf> {
    if let Ok(dir) = std::env::var(CAPTURE_VAR) {
        return Some(PathBuf::from(dir));
    }
    let skip =
        std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
    assert!(
        skip,
        "{CAPTURE_VAR} unset: {what} cannot run; set it to a captured \
         1.3M_ms_high_Z window, or SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
    );
    println!("SKIPPED: {CAPTURE_VAR} unset, {what} not run");
    None
}

/// The inputs at one face, as plain numbers.
#[derive(Debug, Clone, Copy)]
pub struct Inputs {
    pub k: TdcControls,
    pub step: TdcStep,
    pub chi_t: f64,
    pub chi_rho: f64,
    pub gradr: f64,
    pub r: f64,
    pub p: f64,
    pub t: f64,
    pub rho: f64,
    pub cp: f64,
    pub kap: f64,
    pub hp: f64,
    pub grada: f64,
    pub grav: f64,
    pub m: f64,
    /// Luminosity at the face (erg s^-1), for the Henyey kernel's timing.
    pub l: f64,
    /// The captured `gradT` at the face, for the reconstruction check.
    pub captured_grad_t: f64,
}

impl Inputs {
    /// The engine kernel's arguments.
    pub fn ours<R: Real>(&self) -> TdcFace<R> {
        let c = R::cst;
        TdcFace {
            chi_t: c(self.chi_t),
            chi_rho: c(self.chi_rho),
            gradr: c(self.gradr),
            r: c(self.r),
            p: c(self.p),
            t: c(self.t),
            rho: c(self.rho),
            dv: c(0.0),
            cp: c(self.cp),
            kap: c(self.kap),
            hp: c(self.hp),
            gradl: c(self.grada),
            grada: c(self.grada),
            eq_div_w: c(0.0),
            grav: c(self.grav),
            energy: c(0.0),
            m: self.m,
            cgrav: CGRAV,
        }
    }

    /// The frozen reference's arguments.
    pub fn frozen<T: TdcLift>(&self) -> (TdcParams, TdcInputs<T>) {
        let k = self.k;
        let c = T::from_f64;
        (
            TdcParams {
                conv_vel_start: self.step.vc_start,
                mixing_length_alpha: k.alpha,
                tdc_alpha_d: k.alpha_d,
                tdc_alpha_r: k.alpha_r,
                tdc_alpha_pt: k.alpha_pt,
                tdc_alpha_c: k.alpha_c,
                tdc_alpha_s: k.alpha_s,
                dt: self.step.dt,
                cgrav: CGRAV,
                m: self.m,
                scale: self.step.scale,
                max_conv_vel: self.step.max_conv_vel,
                include_mlt_corr_to_tdc: k.include_mlt_corr,
                use_tdc_enthalpy_flux_limiter: k.use_flux_limiter,
            },
            TdcInputs {
                chi_t: c(self.chi_t),
                chi_rho: c(self.chi_rho),
                gradr: c(self.gradr),
                r: c(self.r),
                p: c(self.p),
                t: c(self.t),
                rho: c(self.rho),
                dv: c(0.0),
                cp: c(self.cp),
                opacity: c(self.kap),
                scale_height: c(self.hp),
                gradl: c(self.grada),
                grada: c(self.grada),
                eq_div_w: c(0.0),
                grav: c(self.grav),
                energy: c(0.0),
            },
        )
    }
}

fn exp(x: f64) -> f64 {
    Dual::<Exact, 0>::cst(x).exp().v
}

fn sqrt(x: f64) -> f64 {
    Dual::<Exact, 0>::cst(x).sqrt().v
}

/// The inputs at every interior face of every captured call, grouped by
/// call.
///
/// # Panics
///
/// When the capture cannot be read or lacks per-zone records or the
/// structure variables `lnd, lnT, lnR, L` in the first slots.
pub fn faces(dir: &std::path::Path) -> Vec<Vec<Inputs>> {
    faces_where(dir, false)
        .into_iter()
        .map(|(c, _)| c)
        .collect()
}

/// [`faces`] with each call's hydrogen-1 mass fraction per cell (surface
/// first), over the calls that hold per-zone records (a capture may list
/// retried calls without them).
///
/// # Panics
///
/// As [`faces`], and when the capture's variables hold no `h1`.
#[allow(dead_code)] // used by some of the files that include this module
pub fn faces_and_h1(dir: &std::path::Path) -> Vec<(Vec<Inputs>, Vec<f64>)> {
    faces_where(dir, true)
}

fn faces_where(
    dir: &std::path::Path,
    skip_zoneless: bool,
) -> Vec<(Vec<Inputs>, Vec<f64>)> {
    let cap = Capture::open(dir).expect("capture");
    let mut out = Vec::new();
    for e in &cap.manifest.snapshots {
        let s = cap.snapshot(e.star, e.model, e.call).expect("snapshot");
        if skip_zoneless && s.call.zones.as_ref().is_none_or(|z| z.nz == 0) {
            continue;
        }
        assert_eq!(
            s.names.variables[..4],
            ["lnd", "lnT", "lnR", "L"],
            "structure slots"
        );
        let z = s.call.zones.as_ref().expect("zones");
        let aux = s.aux().expect("aux");
        let (nz, w) = (z.nz, s.names.nvar_hydro + s.names.species);
        let col = |k: usize, j: usize| z.state[k * w + j];
        let l_max = (0..nz).map(|k| col(k, 3)).fold(f64::MIN, f64::max);
        let mut m = vec![0.0; nz + 1];
        for k in (0..nz).rev() {
            m[k] = m[k + 1] + z.dm[k];
        }
        let mut call = Vec::with_capacity(nz);
        for k in 1..nz {
            let a = z.dm[k - 1] / (z.dm[k - 1] + z.dm[k]);
            let fc = |x: &[f64]| a * x[k] + (1.0 - a) * x[k - 1];
            let cell =
                |j: usize| a * exp(col(k, j)) + (1.0 - a) * exp(col(k - 1, j));
            let (rho, t, p) = (cell(0), cell(1), fc(&aux.p_eos));
            let r = exp(col(k, 2));
            let grav = CGRAV * m[k] / (r * r);
            let hp = (p / (rho * grav)).min(sqrt(p / CGRAV) / rho);
            call.push(Inputs {
                k: CONTROLS,
                step: TdcStep {
                    dt: s.call.dt,
                    vc_start: aux.mlt_vc[k],
                    scale: col(k, 3).abs().max(1e-3 * l_max),
                    max_conv_vel: 1e99,
                    prefer_rad: false,
                },
                chi_t: fc(&aux.chi_t),
                chi_rho: fc(&aux.chi_rho),
                gradr: aux.grad_r[k],
                r,
                p,
                t,
                rho,
                cp: fc(&aux.cp),
                kap: fc(&aux.opacity),
                hp,
                grada: fc(&aux.grad_a),
                grav,
                m: m[k],
                l: col(k, 3),
                captured_grad_t: aux.grad_t[k],
            });
        }
        let h1 = if skip_zoneless {
            let j = s
                .names
                .variables
                .iter()
                .position(|v| v == "h1")
                .expect("h1 among the captured variables");
            (0..nz).map(|k| col(k, j)).collect()
        } else {
            Vec::new()
        };
        out.push((call, h1));
    }
    out
}

/// A seeded generator (`splitmix64`).
pub struct Rng(pub u64);

impl Rng {
    /// Uniform on `[0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        #[allow(clippy::cast_precision_loss)]
        let u = (z >> 11) as f64 / (1u64 << 53) as f64;
        u
    }

    /// Uniform on `[-1, 1)`.
    pub fn sym(&mut self) -> f64 {
        2.0 * self.uniform() - 1.0
    }

    /// `10^x` with `x` uniform on `[lo, hi)`.
    pub fn decades(&mut self, lo: f64, hi: f64) -> f64 {
        let x = lo + (hi - lo) * self.uniform();
        exp(x * std::f64::consts::LN_10)
    }
}

/// `x` perturbed around a captured face: the starting speed (zero a
/// quarter of the time, else moved over four decades either way), the step
/// over three decades, `gradr` by up to half (moving faces across the
/// convective boundary), and the thermodynamic inputs by up to a tenth.
pub fn perturb(x: &Inputs, g: &mut Rng) -> Inputs {
    let mut y = *x;
    y.step.vc_start = if g.uniform() < 0.25 {
        0.0
    } else if x.step.vc_start > 0.0 {
        x.step.vc_start * g.decades(-4.0, 4.0)
    } else {
        g.decades(-2.0, 6.0)
    };
    y.step.dt *= g.decades(-3.0, 3.0);
    y.gradr *= 1.0 + 0.5 * g.sym();
    for v in [
        &mut y.t,
        &mut y.rho,
        &mut y.p,
        &mut y.kap,
        &mut y.cp,
        &mut y.grada,
    ] {
        *v *= 1.0 + 0.1 * g.sym();
    }
    y.chi_t *= 1.0 + 0.05 * g.sym();
    y.chi_rho *= 1.0 + 0.05 * g.sym();
    y
}

/// `x` moved far from the captured faces to reach the solver's other
/// paths: steps of `1e-12` to 1 of the captured one, starting speeds of
/// `1e2` to `1e7` cm/s, `gradr` by up to half, and radiative damping
/// `TDC_alpha_R` in `[0, 2)` half of the time (the case's default is 0).
pub fn perturb_wide(x: &Inputs, g: &mut Rng) -> Inputs {
    let mut y = *x;
    y.step.vc_start = g.decades(2.0, 7.0);
    y.step.dt *= g.decades(-12.0, 0.0);
    y.gradr *= 1.0 + 0.5 * g.sym();
    if g.uniform() < 0.5 {
        y.k.alpha_r = 2.0 * g.uniform();
    }
    y
}
