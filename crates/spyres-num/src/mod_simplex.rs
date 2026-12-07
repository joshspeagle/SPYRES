//! Nelder-Mead search as in `num/private/mod_simplex.f90`: `do_simplex`
//! with its internal procedures `set_initial_simplex`, `get_val`,
//! `reflect`, `expand`, `contract`, `ARS`, `get_point_for_ars` and
//! `shrink`, plus `NM_simplex` and `simplex_info_str` of `num_simplex.dek`.
//!
//! `simplex(n, n+1)` is column-major with leading dimension `n`. All the
//! internal procedures share the host's `ierr`, as upstream: a failing
//! `shrink` only ends that loop and leaves `ierr` set while the search goes
//! on (`mod_simplex.f90`, `shrink`). On the early returns upstream leaves
//! `f_final` unset (reading it is an explicit error); `x_final` is untouched.

#![allow(clippy::manual_midpoint, clippy::assign_op_pattern)]

use crate::mod_random::r8_uniform_01;
use crate::NumError;
use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_math::pow;

/// Operation code passed to Nelder-Mead simplex callbacks
/// (`num/public/num_def.f90:38-44`, `num/public/num_simplex.dek:75-146`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SimplexOp {
    /// Initial vertex evaluation (`simplex_initial = 1`, `"initial"`).
    Initial = 1,
    /// Reflection step (`simplex_reflect = 2`, `"reflect"`).
    Reflect = 2,
    /// Expansion step (`simplex_expand = 3`, `"expand"`).
    Expand = 3,
    /// Inside contraction step (`simplex_inside = 4`, `"inside"`).
    Inside = 4,
    /// Outside contraction step (`simplex_outside = 5`, `"outside"`).
    Outside = 5,
    /// Adaptive random search step (`simplex_random = 6`, `"random"`).
    Random = 6,
    /// Full simplex shrink step (`simplex_shrink = 7`, `"shrink"`).
    Shrink = 7,
}

impl SimplexOp {
    /// The operation for an upstream op code (`num_def.f90:38-44`), or
    /// `None` outside `1..=7`.
    #[must_use]
    pub const fn from_code(code: i32) -> Option<Self> {
        match code {
            SIMPLEX_INITIAL => Some(Self::Initial),
            SIMPLEX_REFLECT => Some(Self::Reflect),
            SIMPLEX_EXPAND => Some(Self::Expand),
            SIMPLEX_INSIDE => Some(Self::Inside),
            SIMPLEX_OUTSIDE => Some(Self::Outside),
            SIMPLEX_RANDOM => Some(Self::Random),
            SIMPLEX_SHRINK => Some(Self::Shrink),
            _ => None,
        }
    }

    /// Canonical upstream MESA string label (`simplex_info_str`,
    /// `num/public/num_simplex.dek:113-146`).
    #[must_use]
    pub const fn info_str(self) -> &'static str {
        match self {
            Self::Initial => "initial",
            Self::Reflect => "reflect",
            Self::Expand => "expand",
            Self::Inside => "inside",
            Self::Outside => "outside",
            Self::Random => "random",
            Self::Shrink => "shrink",
        }
    }

    /// Parses a MESA `simplex_op_code` label (`num/public/num_simplex.dek:75-110`).
    ///
    /// Reproduces upstream Fortran semantics: assigns `StrLowCase(info_str)`
    /// (`utils/public/utils_lib.f90:839-848`) to `character (len=64) :: option`
    /// (truncating beyond 64 bytes and right-padding shorter strings with
    /// ASCII spaces), then compares `option` against the 7 canonical labels.
    /// Thus only trailing ASCII spaces (`' '`, `0x20`) within the 64-byte
    /// window are ignored; leading spaces, tabs, newlines, carriage returns,
    /// and non-space bytes are preserved and return `None` (`ierr = -1`).
    #[must_use]
    pub fn from_info_str(s: &str) -> Option<Self> {
        const VARIANTS: [SimplexOp; 7] = [
            SimplexOp::Initial,
            SimplexOp::Reflect,
            SimplexOp::Expand,
            SimplexOp::Inside,
            SimplexOp::Outside,
            SimplexOp::Random,
            SimplexOp::Shrink,
        ];
        let bytes = s.as_bytes();
        let mut option = &bytes[..bytes.len().min(64)];
        while let Some((&b' ', rest)) = option.split_last() {
            option = rest;
        }
        VARIANTS
            .into_iter()
            .find(|op| option.eq_ignore_ascii_case(op.info_str().as_bytes()))
    }
}

/// `simplex_initial` (`num_def.f90:38`).
pub const SIMPLEX_INITIAL: i32 = 1;
/// `simplex_reflect`.
pub const SIMPLEX_REFLECT: i32 = 2;
/// `simplex_expand`.
pub const SIMPLEX_EXPAND: i32 = 3;
/// `simplex_inside`.
pub const SIMPLEX_INSIDE: i32 = 4;
/// `simplex_outside`.
pub const SIMPLEX_OUTSIDE: i32 = 5;
/// `simplex_random`.
pub const SIMPLEX_RANDOM: i32 = 6;
/// `simplex_shrink`.
pub const SIMPLEX_SHRINK: i32 = 7;

/// `fcn` of `num_simplex_fcn.dek`: `(n, x, op_code, ierr) -> f`.
pub type SimplexFcn<'a> = dyn FnMut(usize, &[f64], i32, &mut i32) -> f64 + 'a;

/// Inputs of `do_simplex` that upstream passes by value.
#[derive(Debug, Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
pub struct SimplexSetup<'a> {
    /// Number of dimensions.
    pub n: usize,
    /// Lower bounds `(n)`.
    pub x_lower: &'a [f64],
    /// Upper bounds `(n)`.
    pub x_upper: &'a [f64],
    /// First point `(n)`.
    pub x_first: &'a [f64],
    /// Use the caller's `simplex` and `f` as the starting simplex.
    pub start_from_given_simplex_and_f: bool,
    /// Absolute tolerance on `x`.
    pub x_atol: f64,
    /// Relative tolerance on `x`.
    pub x_rtol: f64,
    /// Iteration limit.
    pub iter_max: i32,
    /// Function-call limit.
    pub fcn_calls_max: i32,
    /// Power of `1/f` weighting the centroid (0 for equal weights).
    pub centroid_weight_power: f64,
    /// Return `1e99` outside `[x_lower, x_upper]` without calling `fcn`.
    pub enforce_bounds: bool,
    /// Try random points when contraction fails.
    pub adaptive_random_search: bool,
    /// Reflection coefficient.
    pub alpha: f64,
    /// Expansion coefficient.
    pub beta: f64,
    /// Contraction coefficient.
    pub gamma: f64,
    /// Shrink coefficient.
    pub delta: f64,
}

/// Outputs of `do_simplex`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SimplexResult {
    /// Best value found; `None` on the returns where upstream leaves
    /// `f_final` unset (read it through [`SimplexResult::f_final`]).
    f_final: Option<f64>,
    /// Iterations.
    pub num_iters: i32,
    /// Function calls.
    pub num_fcn_calls: i32,
    /// Function calls of the adaptive random search.
    pub num_fcn_calls_for_ars: i32,
    /// Accepted random points.
    pub num_accepted_for_ars: i32,
    /// Error code.
    pub ierr: i32,
}

impl SimplexResult {
    /// `f_final`.
    ///
    /// # Errors
    ///
    /// [`NumError::InvalidParameter`] when upstream leaves `f_final` unset:
    /// every return with `ierr /= 0` (#169).
    pub fn f_final(&self) -> Result<f64, NumError> {
        self.f_final.ok_or(NumError::InvalidParameter(
            "do_simplex: f_final is unset upstream when ierr /= 0 (#169)",
        ))
    }
}

struct Nm<'a, 'b> {
    s: &'b SimplexSetup<'a>,
    fcn: &'b mut SimplexFcn<'b>,
    simplex: &'b mut [f64],
    f: &'b mut [f64],
    seed: &'b mut i32,
    c: Vec<f64>,
    x_reflect: Vec<f64>,
    x_expand: Vec<f64>,
    x_contract: Vec<f64>,
    x_ars: Vec<f64>,
    f_reflect: f64,
    f_expand: f64,
    f_contract: f64,
    f_ars: f64,
    r: SimplexResult,
}

impl Nm<'_, '_> {
    fn sx(&self, i: usize, j: usize) -> f64 {
        self.simplex[(i - 1) + (j - 1) * self.s.n]
    }
    fn col(&self, j: usize) -> Vec<f64> {
        let n = self.s.n;
        self.simplex[(j - 1) * n..j * n].to_vec()
    }

    /// `get_val`: out of bounds gives `1d99` with `ierr = 0` and no call.
    fn get_val(&mut self, x: &[f64], op_code: i32) -> f64 {
        let n = self.s.n;
        self.r.ierr = 0;
        if self.s.enforce_bounds {
            for i in 1..=n {
                if x[i - 1] > self.s.x_upper[i - 1]
                    || x[i - 1] < self.s.x_lower[i - 1]
                {
                    return 1.0e99;
                }
            }
        }
        self.r.num_fcn_calls += 1;
        let mut ierr = 0;
        let v = (self.fcn)(n, x, op_code, &mut ierr);
        self.r.ierr = ierr;
        v
    }

    fn set_initial_simplex(&mut self) {
        let n = self.s.n;
        self.r.ierr = 0;
        for i in 1..=n {
            self.simplex[(i - 1) + n * n] = self.s.x_first[i - 1];
        }
        let x = self.col(n + 1);
        self.f[n] = self.get_val(&x, SIMPLEX_INITIAL);
        if self.r.ierr != 0 {
            return;
        }
        for j in 1..=n {
            for i in 1..=n {
                self.simplex[(i - 1) + (j - 1) * n] = self.s.x_first[i - 1];
            }
            let (xu, xl, xf) = (
                self.s.x_upper[j - 1],
                self.s.x_lower[j - 1],
                self.s.x_first[j - 1],
            );
            let d = (j - 1) + (j - 1) * n;
            if xu - xf < xf - xl {
                self.simplex[d] = xf - 0.25 * (xu - xl);
            } else {
                self.simplex[d] = xf + 0.25 * (xu - xl);
            }
            let mut okay = false;
            for _k in 1..=20 {
                let x = self.col(j);
                self.f[j - 1] = self.get_val(&x, SIMPLEX_INITIAL);
                if self.r.ierr == 0 {
                    okay = true;
                    break;
                }
                self.r.ierr = 0;
                self.simplex[d] = 0.5 * (self.simplex[d] + xf);
                if (self.simplex[d] - xf).abs() < 1.0e-12 * (1.0 + xf.abs()) {
                    break;
                }
            }
            if !okay {
                self.r.ierr = -1;
                return;
            }
        }
    }

    fn reflect(&mut self, h: usize) {
        let n = self.s.n;
        self.r.ierr = 0;
        for i in 1..=n {
            self.x_reflect[i - 1] =
                self.c[i - 1] + self.s.alpha * (self.c[i - 1] - self.sx(i, h));
        }
        let x = self.x_reflect.clone();
        self.f_reflect = self.get_val(&x, SIMPLEX_REFLECT);
    }

    fn expand(&mut self) {
        let n = self.s.n;
        self.r.ierr = 0;
        for i in 1..=n {
            self.x_expand[i - 1] = self.c[i - 1]
                + self.s.beta * (self.x_reflect[i - 1] - self.c[i - 1]);
        }
        let x = self.x_expand.clone();
        self.f_expand = self.get_val(&x, SIMPLEX_EXPAND);
    }

    fn contract(&mut self, h: usize) {
        let n = self.s.n;
        self.r.ierr = 0;
        let op_code;
        if self.f_reflect < self.f[h - 1] {
            op_code = SIMPLEX_OUTSIDE;
            for i in 1..=n {
                self.x_contract[i - 1] = self.c[i - 1]
                    + self.s.gamma * (self.x_reflect[i - 1] - self.c[i - 1]);
            }
        } else {
            op_code = SIMPLEX_INSIDE;
            for i in 1..=n {
                self.x_contract[i - 1] = self.c[i - 1]
                    + self.s.gamma * (self.sx(i, h) - self.c[i - 1]);
            }
        }
        let x = self.x_contract.clone();
        self.f_contract = self.get_val(&x, op_code);
    }

    fn get_point_for_ars(&mut self) -> Result<(), NumError> {
        let n = self.s.n;
        self.r.ierr = 0;
        for i in 1..=n {
            let rand01 = r8_uniform_01(self.seed)?;
            self.x_ars[i - 1] = self.s.x_lower[i - 1]
                + rand01 * (self.s.x_upper[i - 1] - self.s.x_lower[i - 1]);
        }
        self.r.num_fcn_calls_for_ars += 1;
        let x = self.x_ars.clone();
        self.f_ars = self.get_val(&x, SIMPLEX_RANDOM);
        Ok(())
    }

    fn ars(&mut self, h: usize) -> Result<(), NumError> {
        let n = self.s.n;
        self.r.ierr = 0;
        for _k in 1..=100 {
            if self.r.num_fcn_calls > self.s.fcn_calls_max {
                break;
            }
            self.get_point_for_ars()?;
            if self.r.ierr != 0 {
                return Ok(());
            }
            if self.f_ars <= self.f[h - 1] {
                for i in 1..=n {
                    self.simplex[(i - 1) + (h - 1) * n] = self.x_ars[i - 1];
                }
                self.f[h - 1] = self.f_ars;
                self.r.num_accepted_for_ars += 1;
                return Ok(());
            }
        }
        Ok(())
    }

    fn shrink(&mut self, l: usize) {
        let n = self.s.n;
        for j in 1..=(n + 1) {
            if j == l {
                continue;
            }
            for i in 1..=n {
                let xl = self.sx(i, l);
                let xj = self.sx(i, j);
                self.simplex[(i - 1) + (j - 1) * n] =
                    xl + self.s.delta * (xj - xl);
            }
            let x = self.col(j);
            self.f[j - 1] = self.get_val(&x, SIMPLEX_SHRINK);
            if self.r.ierr != 0 {
                return;
            }
        }
    }
}

/// `do_simplex` (`mod_simplex.f90`): Nelder-Mead minimization. `simplex`
/// is `(n, n+1)` and `f` is `(n+1)`, both updated in place; `x_final(n)`
/// gets the best vertex. A zero `seed` in the random search, where upstream
/// stops, is an explicit error (#660).
///
/// # Errors
///
/// [`NumError::InvalidParameter`] for a zero seed.
#[allow(clippy::too_many_lines)]
pub fn do_simplex(
    setup: &SimplexSetup<'_>,
    x_final: &mut [f64],
    simplex: &mut [f64],
    f: &mut [f64],
    seed: &mut i32,
    fcn: &mut SimplexFcn<'_>,
) -> Result<SimplexResult, NumError> {
    let n = setup.n;
    let mut nm = Nm {
        s: setup,
        fcn,
        simplex,
        f,
        seed,
        c: vec![0.0; n],
        x_reflect: vec![0.0; n],
        x_expand: vec![0.0; n],
        x_contract: vec![0.0; n],
        x_ars: vec![0.0; n],
        f_reflect: 0.0,
        f_expand: 0.0,
        f_contract: 0.0,
        f_ars: 0.0,
        r: SimplexResult::default(),
    };
    if !setup.start_from_given_simplex_and_f {
        nm.set_initial_simplex();
        if nm.r.ierr != 0 {
            return Ok(nm.r);
        }
    }
    let l;
    loop {
        nm.r.num_iters += 1;
        let mut h = 1_usize;
        let mut lo = 1_usize;
        for j in 2..=(n + 1) {
            if nm.f[j - 1] > nm.f[h - 1] {
                h = j;
            }
            if nm.f[j - 1] < nm.f[lo - 1] {
                lo = j;
            }
        }
        let mut s = 0_usize;
        for j in 1..=(n + 1) {
            if j == h {
                continue;
            }
            if s == 0 || nm.f[j - 1] > nm.f[s - 1] {
                s = j;
            }
        }
        let mut term_val_x = 0.0_f64;
        for j in 1..=(n + 1) {
            if j == lo {
                continue;
            }
            for i in 1..=n {
                let term1 = (nm.sx(i, j) - nm.sx(i, lo)).abs()
                    / (setup.x_atol
                        + setup.x_rtol
                            // maxsd |s(i,j)|, |s(i,l)| (`__mod_simplex_MOD_do_simplex+0x100f`); a NaN
                            // operand makes the numerator NaN as well, so the order is
                            // not observable here.
                            * f_max_mesa(
                                nm.sx(i, j).abs(),
                                nm.sx(i, lo).abs(),
                            ));
                if term1 > term_val_x {
                    term_val_x = term1;
                }
            }
        }
        if term_val_x <= 1.0 {
            l = lo;
            break;
        }
        if nm.r.num_iters > setup.iter_max
            || nm.r.num_fcn_calls > setup.fcn_calls_max
        {
            l = lo;
            break;
        }
        nm.c[..n].fill(0.0);
        let mut sum_weight = 0.0_f64;
        for j in 1..=(n + 1) {
            if j == h {
                continue;
            }
            let weight = if setup.centroid_weight_power == 0.0 {
                1.0
            } else {
                let w = 1.0 / nm.f[j - 1];
                if setup.centroid_weight_power == 1.0 {
                    w
                } else {
                    pow(w, setup.centroid_weight_power)
                }
            };
            for i in 1..=n {
                nm.c[i - 1] += nm.sx(i, j) * weight;
            }
            sum_weight += weight;
        }
        for i in 1..=n {
            nm.c[i - 1] /= sum_weight;
        }
        nm.reflect(h);
        if nm.r.ierr != 0 {
            return Ok(nm.r);
        }
        if nm.f_reflect < nm.f[s - 1] {
            for i in 1..=n {
                nm.simplex[(i - 1) + (h - 1) * n] = nm.x_reflect[i - 1];
            }
            nm.f[h - 1] = nm.f_reflect;
            if nm.f_reflect < nm.f[lo - 1] {
                nm.expand();
                if nm.r.ierr != 0 {
                    return Ok(nm.r);
                }
                if nm.f_expand < nm.f[lo - 1] {
                    for i in 1..=n {
                        nm.simplex[(i - 1) + (h - 1) * n] = nm.x_expand[i - 1];
                    }
                    nm.f[h - 1] = nm.f_expand;
                }
            }
        } else {
            nm.contract(h);
            if nm.r.ierr != 0 {
                return Ok(nm.r);
            }
            // minsd f_reflect, f(h) (`__mod_simplex_MOD_do_simplex+0x160b`)
            if nm.f_contract < f_min_mesa(nm.f_reflect, nm.f[h - 1]) {
                for i in 1..=n {
                    nm.simplex[(i - 1) + (h - 1) * n] = nm.x_contract[i - 1];
                }
                nm.f[h - 1] = nm.f_contract;
            } else if setup.adaptive_random_search {
                nm.ars(h)?;
                if nm.r.ierr != 0 {
                    return Ok(nm.r);
                }
            } else {
                nm.shrink(lo);
            }
        }
    }
    nm.r.f_final = Some(nm.f[l - 1]);
    for i in 1..=n {
        x_final[i - 1] = nm.sx(i, l);
    }
    Ok(nm.r)
}

/// `NM_simplex` (`num_simplex.dek`): forwards to [`do_simplex`].
///
/// # Errors
///
/// As [`do_simplex`].
pub fn nm_simplex_entry(
    setup: &SimplexSetup<'_>,
    x_final: &mut [f64],
    smplx: &mut [f64],
    f: &mut [f64],
    seed: &mut i32,
    fcn: &mut SimplexFcn<'_>,
) -> Result<SimplexResult, NumError> {
    do_simplex(setup, x_final, smplx, f, seed, fcn)
}

/// `simplex_info_str` (`num_simplex.dek`): the label of an op code and
/// `ierr` (`-1` with an empty label for an unknown code).
#[must_use]
pub fn simplex_info_str(op_code: i32) -> (&'static str, i32) {
    match op_code {
        SIMPLEX_INITIAL => ("initial", 0),
        SIMPLEX_REFLECT => ("reflect", 0),
        SIMPLEX_EXPAND => ("expand", 0),
        SIMPLEX_INSIDE => ("inside", 0),
        SIMPLEX_OUTSIDE => ("outside", 0),
        SIMPLEX_RANDOM => ("random", 0),
        SIMPLEX_SHRINK => ("shrink", 0),
        _ => ("", -1),
    }
}
