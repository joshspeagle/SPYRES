// SPDX-License-Identifier: GPL-3.0-only
//! GYRE `mode_t` classification (`mode/mode_m.fypp`) and radial BVP `Wave`
//! reconstruction (`rad/rad_bvp_m.fypp`).

use crate::context::StateC;
use crate::crmath::abs_c;
use crate::ext_complex::ExtC;
use crate::fcomplex::Cplx;
use crate::grid::Grid;
use crate::integ::integral;
use crate::model::idx;
use crate::rad::{GyreTap, RadBvp};
use crate::search::find_turn;
use crate::GyreError;

use super::Wave;

/// `find_turn_parfait_(ml, gr, omega, l, j_i, x_i)` (`mode_m.fypp:321-348`):
/// the first grid point with `x > 0`, as a 1-based index and abscissa. The
/// `parfait_model_t` argument is not read and the crate has no such model.
///
/// # Errors
///
/// [`GyreError::Abort`] when no point has `x > 0`: upstream leaves `j_i` and
/// `x_i` unset on that path.
// Deferred: #1395 (unset j_i and x_i when no point has x > 0)
pub fn find_turn_parfait(gr: &Grid) -> Result<(usize, f64), GyreError> {
    for (j, p) in gr.pt.iter().enumerate() {
        if p.x > 0.0 {
            return Ok((j + 1, p.x));
        }
    }
    Err(GyreError::Abort(
        "find_turn_parfait_: no grid point has x > 0 (outputs unset upstream)",
    ))
}

/// `mode_t`: a wave with its classification.
#[derive(Debug, Clone)]
pub struct Mode<'a> {
    /// The normalised wave.
    pub wave: Wave<'a>,
    /// `n_pg`.
    pub n_pg: i32,
    /// `n_p`.
    pub n_p: i32,
    /// `n_g`.
    pub n_g: i32,
}

/// `count_windings_(y_1, y_2, n_c, n_a)` (`mode_m.fypp:255-317`).
fn count_windings(y_1: &[f64], y_2: &[f64]) -> (i32, i32) {
    let (mut n_c, mut n_a) = (0, 0);
    for j in 0..y_1.len().saturating_sub(1) {
        if y_1[j] >= 0.0 && y_1[j + 1] < 0.0 {
            let y_2_cross =
                y_2[j] - y_1[j] * (y_2[j + 1] - y_2[j]) / (y_1[j + 1] - y_1[j]);
            if y_2_cross >= 0.0 {
                n_a += 1;
            } else {
                n_c += 1;
            }
        } else if y_1[j] <= 0.0 && y_1[j + 1] > 0.0 {
            let y_2_cross =
                y_2[j] - y_1[j] * (y_2[j + 1] - y_2[j]) / (y_1[j + 1] - y_1[j]);
            if y_2_cross <= 0.0 {
                n_a += 1;
            } else {
                n_c += 1;
            }
        }
    }
    (n_c, n_a)
}

impl<'a> Mode<'a> {
    /// `mode_t(wv)` (`mode_m.fypp:79-112`).
    ///
    /// # Errors
    ///
    /// Eigenfunction, model, or turning-point errors during classification.
    pub fn new(wv: Wave<'a>) -> Result<Self, GyreError> {
        let mut wave = wv;
        let y_1_ref = wave.y_i(1, wave.j_ref);
        let f_phase = if abs_c(y_1_ref) > f64::MIN_POSITIVE {
            y_1_ref.conj().div_real(abs_c(y_1_ref))
        } else {
            Cplx::from_real(1.0)
        };
        wave.scl = wave.scl.div_real(wave.e().sqrt()) * f_phase;
        let mut md = Self {
            wave,
            n_pg: 0,
            n_p: 0,
            n_g: 0,
        };
        md.classify()?;
        Ok(md)
    }

    /// `classify_()` (`mode_m.fypp:116-251`).
    fn classify(&mut self) -> Result<(), GyreError> {
        let n = self.wave.n;
        if self.wave.l == 0 {
            let y_1: Vec<f64> =
                (1..=n).map(|j| self.wave.y_i(1, j).re).collect();
            let y_2: Vec<f64> =
                (1..=n).map(|j| self.wave.y_i(2, j).re).collect();
            let mut j_i = n;
            for j in 2..n {
                let (a, b, c) = (y_1[j - 2], y_1[j - 1], y_1[j]);
                if (b >= a && c >= b) || (b <= a && c <= b) {
                    j_i = j;
                    break;
                }
            }
            let (n_c, n_a) = count_windings(&y_1[j_i - 1..], &y_2[j_i - 1..]);
            self.n_p = n_a + n_c + 1;
            self.n_g = 0;
            self.n_pg = self.n_p - self.n_g;
        } else if self.wave.l == 1 && self.wave.os_p.alpha_grv != 0.0 {
            let mut y_1 = Vec::with_capacity(n);
            let mut y_2 = Vec::with_capacity(n);
            for j in 1..=n {
                y_1.push(self.wave.yt_1(j)?.re);
                y_2.push(self.wave.yt_2(j).re);
            }
            // `select type (ml)` (`mode/mode_m.fypp:184-191`): the port's
            // context holds an `EvolModel` (`evol_model_t`), so the
            // `class default` arm is the one taken; the `parfait_model_t`
            // arm (`find_turn_parfait`) needs a PARFAIT model, which is not
            // a model type of the port (`#170`).
            let (j_turn, _) = find_turn(
                self.wave.cx,
                &self.wave.gr,
                self.wave.omega.re,
                &self.wave.nm_p,
                &self.wave.os_p,
            )?;
            let j_i = j_turn + 1;
            let j_o = if y_1[n - 1] == 0.0 { n - 1 } else { n };
            let (n_c, n_a) = if j_i <= j_o {
                count_windings(&y_1[j_i - 1..j_o], &y_2[j_i - 1..j_o])
            } else {
                (0, 0)
            };
            self.n_p = n_a;
            self.n_g = n_c;
            self.n_pg = if self.n_p >= self.n_g {
                self.n_p - self.n_g + 1
            } else {
                self.n_p - self.n_g
            };
        } else {
            let y_1: Vec<f64> =
                (1..=n).map(|j| self.wave.y_i(1, j).re).collect();
            let y_2: Vec<f64> = (1..=n)
                .map(|j| (self.wave.y_i(2, j) + self.wave.y_i(3, j)).re)
                .collect();
            let j_i = if self.wave.os_p.inner_bound == "ZERO_R" {
                2
            } else {
                1
            };
            let (n_c, n_a) = count_windings(&y_1[j_i - 1..], &y_2[j_i - 1..]);
            self.n_p = n_a;
            self.n_g = n_c;
            self.n_pg = self.n_p - self.n_g;
        }
        Ok(())
    }

    /// `E_norm()`.
    ///
    /// # Errors
    ///
    /// As [`Wave::e_norm`].
    pub fn e_norm(&self) -> Result<f64, GyreError> {
        self.wave.e_norm()
    }

    /// `freq(units)`.
    ///
    /// # Errors
    ///
    /// As [`Wave::freq`].
    pub fn freq(&self, units: &str) -> Result<Cplx, GyreError> {
        self.wave.freq(units)
    }
}

/// `wave_t(bp, st, id)` for the radial BVP (`wave_t_hom_`,
/// `gyre/gyre/src/rad/rad_bvp_m.fypp:152-184`).
///
/// # Errors
///
/// Component and wave construction errors.
pub fn rad_wave_hom<'a>(
    bp: &mut RadBvp<'a>,
    omega: f64,
    id: i32,
    tap: &mut dyn GyreTap,
) -> Result<Wave<'a>, GyreError> {
    bp.build(omega, true, tap)?;
    bp.factor()?;
    let y = bp.soln_vec_hom()?;
    rad_wave_canonical(bp, omega, y, id)
}

/// `wave_t(bp, st, z_i, z_o, id)` for the radial BVP (`wave_t_inhom_`,
/// `gyre/gyre/src/rad/rad_bvp_m.fypp:188-225`).
///
/// # Errors
///
/// Component and wave construction errors.
///
/// # Panics
///
/// When `z_i` or `z_o` has the wrong length (`CHECK_BOUNDS`).
pub fn rad_wave_inhom<'a>(
    bp: &mut RadBvp<'a>,
    omega: f64,
    z_i: &[f64],
    z_o: &[f64],
    id: i32,
    tap: &mut dyn GyreTap,
) -> Result<Wave<'a>, GyreError> {
    assert_eq!(z_i.len(), bp.n_i(), "CHECK_BOUNDS(SIZE(z_i), n_i)");
    assert_eq!(z_o.len(), bp.n_o(), "CHECK_BOUNDS(SIZE(z_o), n_o)");
    bp.build(omega, true, tap)?;
    bp.factor()?;
    let y = bp.soln_vec_inhom(z_i, z_o)?;
    rad_wave_canonical(bp, omega, y, id)
}

/// Conversion to canonical form (`trans_vars(..., from=.FALSE.)`), then
/// `wave_t_y_`.
fn rad_wave_canonical<'a>(
    bp: &RadBvp<'a>,
    omega: f64,
    mut y: Vec<f64>,
    id: i32,
) -> Result<Wave<'a>, GyreError> {
    for j in 0..bp.n() {
        let yj = bp.tr.trans_vars_to([y[2 * j], y[2 * j + 1]], j, omega)?;
        y[2 * j] = yj[0];
        y[2 * j + 1] = yj[1];
    }
    rad_wave_y(bp, omega, &y, id)
}

/// `wave_t_y_(bp, st, y, id)` for the radial BVP
/// (`gyre/gyre/src/rad/rad_bvp_m.fypp:229-339`).
///
/// # Errors
///
/// Model, quasi-adiabatic evaluation and wave construction errors.
///
/// # Panics
///
/// When `y` is not `2 n` long (`CHECK_BOUNDS`).
pub fn rad_wave_y<'a>(
    bp: &RadBvp<'a>,
    omega: f64,
    y: &[f64],
    id: i32,
) -> Result<Wave<'a>, GyreError> {
    let n = bp.n();
    assert_eq!(y.len(), 2 * n, "CHECK_BOUNDS(SHAPE(y), (n_e, n))");
    let cx = bp.cx;
    let ml = cx.ml;
    let mut c_1 = vec![0.0; n];
    let mut y_4 = vec![0.0; n];
    let mut deul_phi = vec![0.0; n];
    for j in 0..n {
        let pt = bp.gr.pt[j];
        let u = ml.coeff(idx::U, pt)?;
        c_1[j] = ml.coeff(idx::C_1, pt)?;
        y_4[j] = -u * y[2 * j];
        deul_phi[j] = if pt.x != 0.0 {
            y_4[j] / (c_1[j] * pt.x)
        } else {
            0.0
        };
    }
    let mut eul_phi = vec![0.0_f64; n];
    let s_i = bp.gr.s_i();
    for s in s_i..=bp.gr.s_o() {
        let j_i = bp.gr.j_s_i(s);
        let j_o = bp.gr.j_s_o(s);
        let x_seg: Vec<f64> =
            bp.gr.pt[j_i - 1..j_o].iter().map(|p| p.x).collect();
        let seg_int = integral(&x_seg, &deul_phi[j_i - 1..j_o]);
        let offset = if s > s_i { eul_phi[j_i - 2] } else { 0.0 };
        for (k, &v) in seg_int.iter().enumerate() {
            eul_phi[j_i - 1 + k] = v + offset;
        }
    }
    let (e_n, y4_n) = (eul_phi[n - 1], y_4[n - 1]);
    for v in &mut eul_phi {
        *v = *v - e_n - y4_n;
    }
    // y_g(1:2,:) = y; y_g(3,:) = y_3 = c_1*eul_phi; y_g(4,:) = y_4
    let mut y_g = vec![0.0; 4 * n];
    for j in 0..n {
        y_g[4 * j] = y[2 * j];
        y_g[4 * j + 1] = y[2 * j + 1];
        y_g[4 * j + 2] = c_1[j] * eul_phi[j];
        y_g[4 * j + 3] = y_4[j];
    }
    // st_c = state_ct(CMPLX(st%omega, KIND=RD), st%omega)
    let st_c = StateC {
        omega: Cplx::from_real(omega),
        omega_r: omega,
    };
    let y_c = if let Some(qe) = &bp.qe {
        // `gyre/gyre/src/rad/rad_bvp_m.fypp:320`
        qe.y_qad(cx, &st_c, &y_g)?
    } else {
        let mut y_c = vec![Cplx::from_real(0.0); 6 * n];
        for j in 0..n {
            for r in 0..4 {
                y_c[6 * j + r] = Cplx::from_real(y_g[4 * j + r]);
            }
        }
        y_c
    };
    let discrim = ExtC::from_extr(bp.det()?);
    Wave::new(
        st_c.omega, y_c, discrim, cx, &bp.gr, &bp.md_p, &bp.nm_p, &bp.os_p, id,
    )
}
