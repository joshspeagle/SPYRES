// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's removal of mixing glitches and its `min_D_mix` floor on the
//! mixing table (`#2225`, P3a).
//!
//! `set_mixing_info` (`star/private/mix_info.f90:157-173`) runs, when
//! `remove_mixing_glitches` is set (MESA's default), in this order:
//! `remove_tiny_mixing` (`:969-994`), `remove_mixing_singletons`
//! (`:999-1076`), the gap closures for convection, thermohaline mixing
//! (`:1079-1176`), `remove_thermohaline_dropouts` (`:1179-1237`), the gap
//! closure for semiconvection and `remove_embedded_semiconvection`
//! (`:1240-1341`). After the boundaries and the overshooting it applies
//! `set_min_D_mix` (`:238-246`). Each function here transcribes its
//! routine in MESA's order of operations, on [`MixTable`].
//!
//! A face MESA switches to radiative (`set_use_gradr`, `switch_to_radiative`
//! in `star/private/turb_info.f90:388-397`) also loses its mixing length,
//! which the overshooting reads afterwards, and its `gradT` becomes `gradr`
//! (the table's `grad_t`, which the element diffusion reads); that reset
//! does not reach the structure equations, which evaluate their own
//! convection at every iterate.
//!
//! The face table's entry 0 (the surface face, which this crate does not
//! evaluate) stands in face 1's values, as in [`crate::mixing`].

use crate::consts::FOUR_PI;
use crate::mixinfo::MixTable;
use crate::mlt::MixClass;

/// The controls of `remove_mixing_glitches`, with MESA's defaults
/// (`star/defaults/controls.defaults:3582-3669`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Glitches {
    /// `clip_D_limit` (cm^2 s^-1, default 0).
    pub clip_d_limit: f64,
    /// `okay_to_remove_mixing_singleton` (default on).
    pub remove_singleton: bool,
    /// `min_convective_gap` (scale heights, default -1: off).
    pub min_convective_gap: f64,
    /// `min_thermohaline_gap` (default -1: off).
    pub min_thermohaline_gap: f64,
    /// `min_thermohaline_dropout` (default -1: off).
    pub min_thermohaline_dropout: f64,
    /// `max_dropout_gradL_sub_grada` (default `1e-3`).
    pub max_dropout_gradl_sub_grada: f64,
    /// `min_semiconvection_gap` (default -1: off).
    pub min_semiconvection_gap: f64,
    /// `remove_embedded_semiconvection` (default off).
    pub remove_embedded_semiconvection: bool,
}

impl Default for Glitches {
    fn default() -> Self {
        Self {
            clip_d_limit: 0.0,
            remove_singleton: true,
            min_convective_gap: -1.0,
            min_thermohaline_gap: -1.0,
            min_thermohaline_dropout: -1.0,
            max_dropout_gradl_sub_grada: 1e-3,
            min_semiconvection_gap: -1.0,
            remove_embedded_semiconvection: false,
        }
    }
}

/// `set_min_D_mix` and its limits, with MESA's defaults
/// (`star/defaults/controls.defaults:3698-3741`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MinDMix {
    /// `min_D_mix` (cm^2 s^-1, default `1e3`).
    pub min_d_mix: f64,
    /// `mass_lower_limit_for_min_D_mix` (Msun, default 0).
    pub mass_lower_msun: f64,
    /// `mass_upper_limit_for_min_D_mix` (Msun, default `1e99`).
    pub mass_upper_msun: f64,
    /// `min_center_Ye_for_min_D_mix` (default 0.47).
    pub min_center_ye: f64,
}

impl Default for MinDMix {
    fn default() -> Self {
        Self {
            min_d_mix: 1e3,
            mass_lower_msun: 0.0,
            mass_upper_msun: 1e99,
            min_center_ye: 0.47,
        }
    }
}

impl MixTable {
    fn unmix(&mut self, k: usize) {
        self.cdc[k] = 0.0;
        self.d[k] = 0.0;
        self.conv_vel[k] = 0.0;
        self.class[k] = MixClass::None;
    }

    /// `switch_to_radiative` as it touches the table, then [`Self::unmix`].
    fn switch_to_radiative(&mut self, k: usize) {
        self.mixing_length[k] = 0.0;
        self.grad_t[k] = self.gradr[k];
        self.unmix(k);
    }

    fn copy_face(&mut self, to: usize, from: usize) {
        self.cdc[to] = self.cdc[from];
        self.d[to] = self.d[from];
        self.conv_vel[to] = self.conv_vel[from];
        self.class[to] = self.class[from];
    }

    /// `remove_mixing_glitches` with the controls `g`, every stage in
    /// MESA's order (`star/private/mix_info.f90:157-173`).
    ///
    /// # Errors
    ///
    /// Returns a message for fewer than 3 faces, where MESA's singleton
    /// removal reads outside its arrays (`mix_info.f90:1038-1074`).
    pub fn remove_glitches(&mut self, g: &Glitches) -> Result<(), String> {
        if self.nz() < 3 {
            return Err(format!(
                "remove_mixing_glitches needs 3 faces, the table has {}",
                self.nz()
            ));
        }
        self.remove_tiny_mixing(g.clip_d_limit);
        self.remove_mixing_singletons(g.remove_singleton);
        self.close_gaps(MixClass::Convective, g.min_convective_gap);
        self.close_gaps(MixClass::Thermohaline, g.min_thermohaline_gap);
        self.remove_thermohaline_dropouts(
            g.min_thermohaline_dropout,
            g.max_dropout_gradl_sub_grada,
        );
        self.close_gaps(MixClass::Semiconvective, g.min_semiconvection_gap);
        if g.remove_embedded_semiconvection {
            self.remove_embedded_semiconvection();
        }
        Ok(())
    }

    /// `remove_tiny_mixing` (`star/private/mix_info.f90:969-994`).
    pub fn remove_tiny_mixing(&mut self, clip_d_limit: f64) {
        for k in 0..self.nz() {
            if self.d[k] < clip_d_limit {
                self.unmix(k);
            }
        }
    }

    /// `remove_mixing_singletons` (`star/private/mix_info.f90:999-1076`),
    /// in place: an unmixed face between mixed ones takes the mean of
    /// their `cdc` (and the `D` and velocity that follow from it), a mixed
    /// face between unmixed ones is switched to radiative when
    /// `remove_singleton`; the end faces compare with their one neighbour.
    #[allow(clippy::float_cmp)]
    pub fn remove_mixing_singletons(&mut self, remove_singleton: bool) {
        let nz = self.nz();
        for k in 1..nz - 1 {
            if self.cdc[k] == 0.0 {
                if self.cdc[k - 1] != 0.0 && self.cdc[k + 1] != 0.0 {
                    self.cdc[k] = (self.cdc[k - 1] + self.cdc[k + 1]) / 2.0;
                    let f = FOUR_PI * self.r[k] * self.r[k] * self.rho[k];
                    self.d[k] = self.cdc[k] / (f * f);
                    let lambda = self.alpha_mlt[k]
                        * (self.scale_height[k - 1] + self.scale_height[k + 1])
                        / 2.0;
                    self.conv_vel[k] = 3.0 * self.d[k] / lambda;
                    self.class[k] = self.class[k - 1].max(self.class[k + 1]);
                }
            } else if remove_singleton
                && self.cdc[k - 1] == 0.0
                && self.cdc[k + 1] == 0.0
            {
                self.switch_to_radiative(k);
            }
        }
        if self.cdc[0] == 0.0 {
            if self.cdc[1] != 0.0 {
                self.copy_face(0, 1);
            }
        } else if self.cdc[1] == 0.0 {
            self.switch_to_radiative(0);
        }
        let k = nz - 1;
        if self.cdc[k] == 0.0 {
            if self.cdc[k - 1] != 0.0 {
                self.copy_face(k, k - 1);
            }
        } else if self.cdc[k - 1] == 0.0 {
            self.switch_to_radiative(k);
        }
    }

    /// `close_gaps` (`star/private/mix_info.f90:1112-1176`): a gap of less
    /// than `min_gap` pressure scale heights between two regions of class
    /// `class` is filled; nothing when `min_gap < 0`.
    pub fn close_gaps(&mut self, class: MixClass, min_gap: f64) {
        let nz = self.nz();
        if min_gap < 0.0 || nz < 3 {
            return;
        }
        let mut in_region = self.class[nz - 1] == class;
        let mut rbot = 0.0;
        let mut kbot = nz - 1;
        for k in (1..nz - 1).rev() {
            if in_region {
                if self.class[k] != class {
                    kbot = k + 1;
                    rbot = self.r[kbot];
                    in_region = false;
                }
            } else if self.class[k] == class {
                let ktop = k;
                let rtop = self.r[ktop];
                let hp = self.peos[ktop] / (self.rho[ktop] * self.grav[ktop]);
                if rtop - rbot < hp * min_gap {
                    if kbot < nz - 1 {
                        let cdc = (self.cdc[ktop] + self.cdc[kbot]) / 2.0;
                        let d = (self.d[ktop] + self.d[kbot]) / 2.0;
                        let vc =
                            (self.conv_vel[ktop] + self.conv_vel[kbot]) / 2.0;
                        for j in ktop + 1..kbot {
                            self.cdc[j] = cdc;
                            self.d[j] = d;
                            self.conv_vel[j] = vc;
                            self.class[j] = class;
                        }
                    } else {
                        for j in ktop + 1..=kbot {
                            self.cdc[j] = self.cdc[ktop];
                            self.d[j] = self.d[ktop];
                            self.conv_vel[j] = self.conv_vel[ktop];
                            self.class[j] = class;
                        }
                    }
                }
                in_region = true;
            }
        }
    }

    /// `remove_thermohaline_dropouts` (`star/private/mix_info.f90:1179-
    /// 1237`): an unmixed gap of less than `min_dropout` scale heights
    /// between thermohaline faces, where `gradL - grada_face` stays at or
    /// below `max_gradl_sub_grada`, takes `cdc`, `D` and the velocity
    /// interpolated in `q` between its two neighbours.
    pub fn remove_thermohaline_dropouts(
        &mut self,
        min_dropout: f64,
        max_gradl_sub_grada: f64,
    ) {
        let nz = self.nz();
        if nz < 4 {
            return;
        }
        let mut rbot = self.r[nz - 1];
        let mut kbot = nz - 2;
        let mut in_region = self.class[kbot] == MixClass::None;
        let mut all_small = false;
        for k in (1..nz - 2).rev() {
            if in_region {
                if self.class[k] == MixClass::None {
                    if self.grad_l[k] - self.grada[k] > max_gradl_sub_grada {
                        all_small = false;
                    }
                } else {
                    let ktop = k + 1;
                    let rtop = self.r[ktop];
                    let hp =
                        self.peos[ktop] / (self.rho[ktop] * self.grav[ktop]);
                    let q_upper = self.q[ktop - 1];
                    let q_lower = self.q[kbot + 1];
                    if rtop - rbot < hp * min_dropout
                        && self.class[ktop - 1] == MixClass::Thermohaline
                        && self.class[kbot + 1] == MixClass::Thermohaline
                        && q_upper - q_lower > 1e-20
                        && all_small
                    {
                        for j in ktop..=kbot {
                            let alfa =
                                (self.q[j] - q_lower) / (q_upper - q_lower);
                            let beta = 1.0 - alfa;
                            self.cdc[j] = alfa * self.cdc[ktop - 1]
                                + beta * self.cdc[kbot + 1];
                            self.d[j] = alfa * self.d[ktop - 1]
                                + beta * self.d[kbot + 1];
                            self.conv_vel[j] = alfa * self.conv_vel[ktop - 1]
                                + beta * self.conv_vel[kbot + 1];
                            self.class[j] = MixClass::Thermohaline;
                        }
                    }
                    in_region = false;
                }
            } else if self.class[k] == MixClass::None {
                kbot = k;
                rbot = self.r[kbot];
                in_region = true;
                all_small =
                    self.grad_l[k] - self.grada[k] <= max_gradl_sub_grada;
            }
        }
    }

    /// `remove_embedded_semiconvection` (`star/private/mix_info.f90:1240-
    /// 1341`): inside each region of convective and semiconvective faces,
    /// semiconvective runs below the outer edges become convective with
    /// the `D` and velocity of the face above them.
    pub fn remove_embedded_semiconvection(&mut self) {
        let nz = self.nz();
        if nz < 3 {
            return;
        }
        let check = |c: MixClass| {
            c == MixClass::Semiconvective || c == MixClass::Convective
        };
        let mut in_region = check(self.class[nz - 1]);
        let mut kbot = nz - 1;
        for k in (1..nz - 1).rev() {
            if in_region {
                if !check(self.class[k]) {
                    in_region = false;
                    self.clean_embedded_region(k + 1, kbot);
                }
            } else if check(self.class[k]) {
                kbot = k;
                in_region = true;
            }
        }
        if in_region {
            self.clean_embedded_region(0, kbot);
        }
    }

    /// One region of [`Self::remove_embedded_semiconvection`]
    /// (`clean_region`, `star/private/mix_info.f90:1270-1339`).
    fn clean_embedded_region(&mut self, mut ktop: usize, mut kbot: usize) {
        use MixClass::{Convective, Semiconvective};
        for c in [Convective, Semiconvective] {
            while self.class[ktop] == c {
                ktop += 1;
                if ktop >= kbot {
                    return;
                }
            }
        }
        for c in [Convective, Semiconvective] {
            while self.class[kbot] == c {
                if kbot == 0 {
                    return;
                }
                kbot -= 1;
                if ktop >= kbot {
                    return;
                }
            }
        }
        let mut kbot1 = kbot;
        while kbot1 > ktop {
            while self.class[kbot1] == Convective {
                kbot1 -= 1;
                if kbot1 <= ktop {
                    return;
                }
            }
            let mut ktop1 = kbot1;
            while self.class[ktop1] == Semiconvective {
                ktop1 -= 1;
                if ktop1 <= ktop {
                    return;
                }
            }
            let (d, vc) = (self.d[ktop1], self.conv_vel[ktop1]);
            for j in ktop1 + 1..=kbot1 {
                self.d[j] = d;
                self.class[j] = Convective;
                self.conv_vel[j] = vc;
            }
            kbot1 = ktop1;
        }
    }

    /// `set_min_D_mix` (`star/private/mix_info.f90:238-246`) with the
    /// central `Ye` of the model `center_ye` and the solar mass `msun`
    /// (g): faces with `D` below the floor, inside the mass limits, get
    /// the floor and the class `minimum_mixing`. `cdc` is left alone, as
    /// in MESA: the composition solve reads `D`.
    pub fn apply_min_d_mix(&mut self, s: &MinDMix, center_ye: f64, msun: f64) {
        if center_ye < s.min_center_ye {
            return;
        }
        self.floor_only = vec![false; self.nz()];
        for k in 0..self.nz() {
            if self.d[k] >= s.min_d_mix {
                continue;
            }
            if self.m[k] > s.mass_upper_msun * msun {
                continue;
            }
            if self.m[k] < s.mass_lower_msun * msun {
                continue;
            }
            self.d[k] = s.min_d_mix;
            self.floor_only[k] = self.class[k] == MixClass::None;
            self.class[k] = MixClass::Minimum;
        }
    }
}

/// MESA's `ye` of one cell from its mass fractions `x` and the mass and
/// charge numbers `(A, Z)` of each species, in MESA's operations
/// (`basic_composition_info`, `chem/public/chem_lib.f90:204-230`):
/// `ye = zbar / abar` with `abar = sum(x) / sum(x/A)` and
/// `zbar = sum(x/A Z) abar`.
#[must_use]
pub fn ye(x: &[f64], species: &[(f64, f64)]) -> f64 {
    // `sum(x)`, `sum(y)` and `sum(y z)` with `y = x / A`.
    let (mut sum_x, mut sum_y, mut sum_charge) = (0.0, 0.0, 0.0);
    for (xi, (a, z)) in x.iter().zip(species) {
        let y = xi / a;
        sum_x += xi;
        sum_y += y;
        sum_charge += y * z;
    }
    let abar = sum_x / sum_y;
    let zbar = sum_charge * abar;
    zbar / abar
}
