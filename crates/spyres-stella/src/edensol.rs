// SPDX-License-Identifier: GPL-3.0-or-later
//! Electron-density Newton/fallback solver from `stella/vladsf/edensol.f`
//! (`#172`).
//!
//! Because fixed-form STELLA `.f` files compile with `-fno-automatic`, `eden`
//! persists across calls as a warm start (`edensol.f:20-24,32`; `#2141`) and
//! `nucmass` is initialized once on the first call.

#![allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::approx_constant,
    clippy::missing_panics_doc
)]

use spyres_math::crlibm::exp_rn;
use spyres_math::powi_f90;

use crate::error::StellaError;
use crate::sahaeqn::sahaeqn;
use crate::setnucms::setnucms;
use crate::xronf_math::tablsort;

/// Persistent `-fno-automatic` state for `edensol` (`edensol.f:6,11-12,20-24`).
#[derive(Debug, Clone)]
pub struct EdensolState {
    init: bool,
    eden: f64,
    nucmass: [f64; 99],
}

impl Default for EdensolState {
    fn default() -> Self {
        Self {
            init: true,
            eden: 0.0,
            nucmass: [0.0; 99],
        }
    }
}

impl EdensolState {
    /// Solve for electron density `eden` (cm^-3) at `(rho, temp, abundx)`
    /// (`stella/vladsf/edensol.f:1-235`).
    ///
    /// # Errors
    /// Returns [`StellaError::Convergence`] if upstream reaches `STOP 320`.
    #[allow(clippy::too_many_lines)]
    pub fn edensol(
        &mut self,
        rho: f64,
        temp: f64,
        abundx: &[f64; 99],
        maxiter: usize,
        acc: f64,
        numelems: usize,
    ) -> Result<f64, StellaError> {
        const BC: f64 = 1.380_626e-16;
        const DELTA: f64 = 1.0e-05;
        const DELTAP1: f64 = 1.0 + DELTA;

        if self.init {
            setnucms(&mut self.nucmass);
            self.init = false;
            self.eden = 0.0;
        }

        let mut indexv = [0_i32; 99];
        tablsort(abundx, &mut indexv, -1);

        let mut dennuc = 0.0;
        for &idx in &indexv[..numelems] {
            let iz = idx as usize - 1;
            dennuc += rho * abundx[iz] / self.nucmass[iz];
        }
        if self.eden < 1.0e-05 {
            self.eden = dennuc;
        }

        let mut frac = [0.0_f64; 7];
        let mut partition = [0.0_f64; 7];
        let eval_dlned = |eden: f64,
                          nucmass: &[f64; 99],
                          frac: &mut [f64; 7],
                          partition: &mut [f64; 7]|
         -> f64 {
            let press = BC * temp * (eden + dennuc);
            let mut edz = 0.0;
            let mut dedzded = 0.0;
            for &idx in &indexv[..numelems] {
                let iz_i32 = idx;
                let iz = idx as usize - 1;
                if abundx[iz] > 0.0 {
                    let ionmax = (iz + 2).min(6);
                    let dentot = rho * abundx[iz] / nucmass[iz];
                    let i1 = sahaeqn(
                        1, true, press, temp, eden, iz_i32, 6, frac, partition,
                    );
                    for (k, &fk) in frac[1..=ionmax].iter().enumerate() {
                        let i = i32::try_from(k + 1).expect("k fits");
                        edz += fk * dentot * f64::from(i + i1 - 2);
                    }
                    let dpress = BC * temp * eden * DELTA;
                    let i1p = sahaeqn(
                        1,
                        true,
                        press + dpress,
                        temp,
                        eden * DELTAP1,
                        iz_i32,
                        6,
                        frac,
                        partition,
                    );
                    for (k, &fk) in frac[1..=ionmax].iter().enumerate() {
                        let i = i32::try_from(k + 1).expect("k fits");
                        dedzded += fk * dentot * f64::from(i + i1p - 2);
                    }
                }
            }
            dedzded = (dedzded - edz) / (DELTA * eden);
            let chrgxs = edz - eden;
            let dchrdlne = eden * dedzded - eden;
            -chrgxs / dchrdlne
        };

        for _ in 0..maxiter {
            let dlned =
                eval_dlned(self.eden, &self.nucmass, &mut frac, &mut partition);
            let next = self.eden * exp_rn(dlned.min(2.302_585_1));
            self.eden = next.max(0.1 * self.eden);
            if dlned.abs() < acc {
                return Ok(self.eden);
            }
        }

        // Fallback bracketed search (`edensol.f:63-225`).
        let nitmax = maxiter;
        let mut dlned =
            eval_dlned(self.eden, &self.nucmass, &mut frac, &mut partition);
        let mut ifail = 1_i32;
        let mut ian = 0_i32;
        let mut itq = 0usize;
        let mut ast = 0.0_f64;

        if dlned < 0.0 {
            while dlned < 0.0 && itq < nitmax {
                // `10.**(min(-12+ian,-1))` evaluates in `REAL*4`
                // (`edensol.f:93,127`; #2147).
                let p = (-12 + ian).min(-1);
                ast = f64::from(powi_f90(10.0_f64, p) as f32) * self.eden;
                self.eden -= ast;
                dlned = eval_dlned(
                    self.eden,
                    &self.nucmass,
                    &mut frac,
                    &mut partition,
                );
                ian += 1;
                itq += 1;
            }
        } else if dlned > 0.0 {
            while dlned > 0.0 && itq < nitmax {
                // `10.**(min(-12+ian,-1))` evaluates in `REAL*4`
                // (`edensol.f:93,127`; #2147).
                let p = (-12 + ian).min(-1);
                ast = f64::from(powi_f90(10.0_f64, p) as f32) * self.eden;
                self.eden += ast;
                dlned = eval_dlned(
                    self.eden,
                    &self.nucmass,
                    &mut frac,
                    &mut partition,
                );
                ian += 1;
                itq += 1;
            }
        } else {
            ifail = 0;
        }

        let mut errest = dlned.abs();
        while (ast.abs() > acc * self.eden.abs()
            || (itq > 2 && dlned.abs() < errest && itq < nitmax))
            && ifail != 0
        {
            errest = dlned.abs();
            ast = 0.5 * ast.abs().copysign(dlned);
            self.eden += ast;
            dlned =
                eval_dlned(self.eden, &self.nucmass, &mut frac, &mut partition);
            itq += 1;
        }

        if dlned.abs() >= errest {
            self.eden -= ast;
            let _ =
                eval_dlned(self.eden, &self.nucmass, &mut frac, &mut partition);
            ifail = 0;
        }
        if ast.abs() <= acc * self.eden.abs() {
            ifail = 0;
        }
        if ifail != 0 {
            return Err(StellaError::Convergence(format!(
                "stop in edensol.trf IFAIL={ifail}"
            )));
        }
        Ok(self.eden)
    }
}
