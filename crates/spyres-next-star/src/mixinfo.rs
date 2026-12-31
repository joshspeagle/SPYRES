// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's mixing information on a per-face table (`#2225`, P3a).
//!
//! MESA turns the mixing-length results of each face into the diffusion
//! coefficients of the composition solve in `set_mixing_info`
//! (`star/private/mix_info.f90:48-387`): it removes mixing glitches
//! (`remove_mixing_glitches = .true.` by default), extends an envelope
//! convection zone to the surface below `T_mix_limit`, locates the
//! convective boundaries, adds predictive mixing and overshooting there,
//! and applies the floors of `set_min_D_mix`. This module holds the table
//! ([`MixTable`]) and the location of the convective boundaries, each a
//! transcription of MESA's routine in its order of operations; the
//! overshooting is in [`crate::overshoot`]. The glitch removal and the
//! floors come in a later change, and predictive mixing (P3b) will be one
//! more stage between the two boundary searches.
//!
//! Indices are MESA's minus one: cell `k` and its outer face `k`, the
//! surface first; face `nz - 1` is the outer face of the central cell.
//! Faces with MESA's `cdc == 0` are unmixed; `cdc = (4 pi r^2 rho_f)^2 D`
//! (g^2 s^-1).

use crate::mlt::MixClass;

/// The mixing state of every face and the cell data the stages read.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MixTable {
    // Per face, written by the stages.
    /// Diffusion coefficient `D_mix` (cm^2 s^-1).
    pub d: Vec<f64>,
    /// `cdc` (g^2 s^-1).
    pub cdc: Vec<f64>,
    /// Convective velocity `conv_vel` (cm s^-1).
    pub conv_vel: Vec<f64>,
    /// Mixing type `mixing_type`.
    pub class: Vec<MixClass>,
    /// Faces the `min_D_mix` floor mixed that had `no_mixing` before it
    /// (empty until the floor is applied).
    pub floor_only: Vec<bool>,
    /// Fraction of cell `k`'s `dq` above the convective boundary inside
    /// it (`cz_bdy_dq`).
    pub cz_bdy_dq: Vec<f64>,
    // Per face, from the mixing-length results.
    /// Radiative gradient `gradr`.
    pub gradr: Vec<f64>,
    /// Temperature gradient `gradT` from the convection, set to `gradr`
    /// where a face is switched to radiative (`switch_to_radiative`,
    /// `star/private/turb_info.f90:389-399`).
    pub grad_t: Vec<f64>,
    /// Ledoux gradient `gradL` (`grada_face + gradL_composition_term`).
    pub grad_l: Vec<f64>,
    /// Adiabatic gradient at the face `grada_face`.
    pub grada: Vec<f64>,
    /// Pressure scale height `scale_height` (cm).
    pub scale_height: Vec<f64>,
    /// Mixing length `mlt_mixing_length` (cm).
    pub mixing_length: Vec<f64>,
    /// Mixing-length parameter `alpha_mlt`.
    pub alpha_mlt: Vec<f64>,
    // Per cell or face, the structure.
    /// Radius of face `k` (cm).
    pub r: Vec<f64>,
    /// Cell density (g cm^-3).
    pub rho: Vec<f64>,
    /// Cell `ln T`.
    pub ln_t: Vec<f64>,
    /// Cell EOS pressure (dyn cm^-2).
    pub peos: Vec<f64>,
    /// Cell `ln P_eos`.
    pub ln_peos: Vec<f64>,
    /// Cell `ln rho`.
    pub ln_d: Vec<f64>,
    /// Gravity at face `k`, `G m / r^2` (cm s^-2).
    pub grav: Vec<f64>,
    /// `q` of face `k` (mass fraction of `xmstar` inside it).
    pub q: Vec<f64>,
    /// Cell `dq`.
    pub dq: Vec<f64>,
    /// Mass inside face `k` (g).
    pub m: Vec<f64>,
    /// Cell hydrogen mass fraction.
    pub x: Vec<f64>,
    /// Cell helium mass fraction.
    pub y: Vec<f64>,
    // Scalars.
    /// Gravitational constant of each face (cgs; MESA's `cgrav(k)`,
    /// [`crate::cgrav`]); empty: [`crate::consts::G`] at every face.
    pub cgrav: Vec<f64>,
    /// Mass below the inner boundary `M_center` (g).
    pub m_center: f64,
    /// Mass above the inner boundary `xmstar` (g).
    pub xmstar: f64,
    /// Radius of the inner boundary `R_center` (cm).
    pub r_center: f64,
    /// `mixing_length_alpha`.
    pub mixing_length_alpha: f64,
}

/// MESA's convective boundaries (`conv_bdy_*`, `top_conv_bdy`,
/// `burn_*_conv_region`), innermost first.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ConvBoundaries {
    /// `conv_bdy_loc`: the face index of each boundary (0-based; MESA's
    /// minus one).
    pub loc: Vec<usize>,
    /// `conv_bdy_q`.
    pub q: Vec<f64>,
    /// `top_conv_bdy`.
    pub top: Vec<bool>,
    /// `burn_h_conv_region`.
    pub burn_h: Vec<bool>,
    /// `burn_he_conv_region`.
    pub burn_he: Vec<bool>,
    /// `burn_z_conv_region`.
    pub burn_z: Vec<bool>,
}

impl ConvBoundaries {
    /// Number of boundaries (`num_conv_boundaries`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.loc.len()
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.loc.is_empty()
    }

    fn push_bottom(&mut self, loc: usize, q: f64) {
        self.loc.push(loc);
        self.q.push(q);
        self.top.push(false);
        self.burn_h.push(false);
        self.burn_he.push(false);
        self.burn_z.push(false);
    }
}

/// Burning classes of convection zones (`burn_*_mix_region_logT`,
/// `max_Y_for_burn_z_mix_region`, `max_X_for_burn_he_mix_region`, MESA's
/// defaults `star/defaults/controls.defaults:2840-2859`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurnRegions {
    /// `burn_z_mix_region_logT`.
    pub z_log_t: f64,
    /// `burn_he_mix_region_logT`.
    pub he_log_t: f64,
    /// `burn_h_mix_region_logT`.
    pub h_log_t: f64,
    /// `max_Y_for_burn_z_mix_region`.
    pub max_y_for_z: f64,
    /// `max_X_for_burn_he_mix_region`.
    pub max_x_for_he: f64,
}

impl Default for BurnRegions {
    fn default() -> Self {
        Self {
            z_log_t: 8.7,
            he_log_t: 7.7,
            h_log_t: 6.7,
            max_y_for_z: 1e-4,
            max_x_for_he: 1e-4,
        }
    }
}

impl MixTable {
    /// Number of cells.
    #[must_use]
    pub fn nz(&self) -> usize {
        self.dq.len()
    }

    /// `mlt_make_surface_no_mixing` (`star/private/turb_info.f90:138-141`,
    /// `set_no_mixing` at `:291-330`): the surface face (entry 0, MESA's
    /// face 1) does not mix. Its mixing type becomes `no_mixing` and its
    /// `D_mix`, `cdc`, convective speed and `gradL` become 0; `gradr`,
    /// `grada`, the scale height and the mixing length keep the values the
    /// mixing-length theory gives there, as in MESA.
    pub fn set_surface_no_mixing(&mut self) {
        if self.nz() == 0 {
            return;
        }
        self.class[0] = MixClass::None;
        self.d[0] = 0.0;
        self.cdc[0] = 0.0;
        self.conv_vel[0] = 0.0;
        self.grad_l[0] = 0.0;
    }

    /// `do_mix_envelope` (`star/private/mix_info.f90:1344-1384`), on when
    /// `t_mix_limit > 0` (K): from the outermost cell with `T >=
    /// t_mix_limit` (the centre when none), the innermost convective face
    /// at or above it, `i`, and the face of largest `cdc` in `0..=i`, `j`
    /// (the first on ties, gfortran's `maxloc`); faces `0..=i` take face
    /// `j`'s `conv_vel`, `cdc` and `D_mix` and become convective. Nothing
    /// changes without a convective face there. `T` is `exp(ln T)` of the
    /// cell, MESA's `s% T(k)`.
    pub fn mix_envelope<P: spyres_next_num::MathPolicy>(
        &mut self,
        t_mix_limit: f64,
    ) {
        // MESA returns when T_mix_limit <= 0 (:1353); a NaN goes on there
        // and finds no cell (every comparison false).
        if t_mix_limit <= 0.0 {
            return;
        }
        let nz = self.nz();
        if nz == 0 {
            return;
        }
        let j = (0..nz)
            .find(|&k| P::exp(self.ln_t[k]) >= t_mix_limit)
            .unwrap_or(nz - 1);
        let Some(i) = (0..=j)
            .rev()
            .find(|&k| self.class[k] == MixClass::Convective)
        else {
            return;
        };
        // gfortran's maxloc skips NaN entries (1 when every one is NaN).
        let mut j = (0..=i).find(|&k| !self.cdc[k].is_nan()).unwrap_or(0);
        for k in j + 1..=i {
            if self.cdc[k] > self.cdc[j] {
                j = k;
            }
        }
        let (vc, cdc, d) = (self.conv_vel[j], self.cdc[j], self.d[j]);
        for k in 0..=i {
            self.conv_vel[k] = vc;
            self.cdc[k] = cdc;
            self.d[k] = d;
            self.class[k] = MixClass::Convective;
        }
    }

    /// `set_cz_boundary_info` (`star/private/mix_info.f90:428-469`): the
    /// position of each convective or semiconvective boundary inside the
    /// cell above it, from the zero of `gradL - gradr` (or `grada -
    /// gradr`) between the two faces.
    ///
    /// # Errors
    ///
    /// Returns a message when the zero falls outside the cell (MESA's
    /// `mesa_error`, `mix_info.f90:458-464`).
    pub fn set_cz_boundary_info(&mut self) -> Result<(), String> {
        let nz = self.nz();
        self.cz_bdy_dq = vec![0.0; nz];
        for k in 1..nz {
            let (mt1, mt2) = (self.class[k - 1], self.class[k]);
            if mt1 == mt2 {
                continue;
            }
            let (dg0, dg1) =
                if mt2 == MixClass::Convective || mt1 == MixClass::Convective {
                    (
                        self.grad_l[k - 1] - self.gradr[k - 1],
                        self.grad_l[k] - self.gradr[k],
                    )
                } else if mt2 == MixClass::Semiconvective
                    || mt1 == MixClass::Semiconvective
                {
                    (
                        self.grada[k - 1] - self.gradr[k - 1],
                        self.grada[k] - self.gradr[k],
                    )
                } else {
                    continue;
                };
            if dg0 * dg1 >= 0.0 {
                continue;
            }
            let v = find0(0.0, dg0, self.dq[k - 1], dg1);
            if !(0.0..=self.dq[k - 1]).contains(&v) {
                return Err(format!(
                    "bad cz_bdy_dq {v} in cell {k} of dq {}",
                    self.dq[k - 1]
                ));
            }
            self.cz_bdy_dq[k - 1] = v;
        }
        Ok(())
    }

    /// `set_cz_bdy_mass` (`star/private/mix_info.f90:472-515`): the bottom
    /// and top masses (g) of each convective region, innermost first, at
    /// most `max_num_mixing_regions = 100` regions
    /// (`star_data/public/star_data_def.inc:359`). A boundary sits at
    /// `M_center + (q - cz_bdy_dq) xmstar` of the first face of the other
    /// type, so it carries the boundary's place inside its cell; a region
    /// open at the centre starts at `M_center`, one open at the surface
    /// ends at `mstar = M_center + xmstar`.
    #[must_use]
    pub fn cz_bdy_mass(&self) -> (Vec<f64>, Vec<f64>) {
        const MAX_REGIONS: usize = 100;
        let nz = self.nz();
        let mstar = self.m_center + self.xmstar;
        let (mut bot, mut top) = (Vec::new(), Vec::new());
        let mut in_region = self.class[nz - 1] == MixClass::Convective;
        if in_region {
            bot.push(self.m_center);
            top.push(mstar);
        }
        for k in (1..nz - 1).rev() {
            let at = || {
                self.m_center + (self.q[k] - self.cz_bdy_dq[k]) * self.xmstar
            };
            if in_region {
                if self.class[k] != MixClass::Convective {
                    if let Some(t) = top.last_mut() {
                        *t = at();
                    }
                    in_region = false;
                }
            } else if self.class[k] == MixClass::Convective {
                // Past the cap MESA keeps writing the top of the last
                // region it counted.
                if bot.len() < MAX_REGIONS {
                    bot.push(at());
                    top.push(mstar);
                }
                in_region = true;
            }
        }
        if in_region {
            if let Some(t) = top.last_mut() {
                *t = mstar;
            }
        }
        (bot, top)
    }

    /// The mass (g) above the bottom of the outermost convective region:
    /// `mstar` less the bottom that [`MixTable::cz_bdy_mass`] gives that
    /// region (`M_center` for a region open at the centre), counting any
    /// region past MESA's cap of 100; zero without a convective region.
    /// This crate's own history column `mass_conv_env` (`#2225`), not one
    /// of MESA's: MESA's nearest are the largest regions' `conv_mx1` and
    /// `conv_mx2` (`star/private/report.f90:596-650`).
    #[must_use]
    pub fn mass_conv_env(&self) -> f64 {
        let nz = self.nz();
        let mstar = self.m_center + self.xmstar;
        let Some(mut k) =
            (1..nz).find(|&k| self.class[k] == MixClass::Convective)
        else {
            return 0.0;
        };
        while k + 1 < nz && self.class[k + 1] == MixClass::Convective {
            k += 1;
        }
        let bot = if k == nz - 1 {
            self.m_center
        } else {
            self.m_center + (self.q[k] - self.cz_bdy_dq[k]) * self.xmstar
        };
        mstar - bot
    }

    /// MESA's `conv_mx1_top`, `conv_mx1_bot`, `conv_mx2_top` and
    /// `conv_mx2_bot` (fractions of the star's mass; `find_conv_mx_regions`,
    /// `star/private/report.f90:595-648`): `q - cz_bdy_dq` at the top and
    /// bottom face of the largest and second-largest convective mixing
    /// region by summed `dq`, zero where there is none. The regions are
    /// `get_mixing_regions`' (`report.f90:1389-1417`): runs of one mixing
    /// type from the surface face inwards, the last run always ending at
    /// the innermost face, at most 100.
    #[must_use]
    pub fn conv_mx(&self) -> [f64; 4] {
        const MAX_REGIONS: usize = 100;
        let nz = self.nz();
        let mut regions: Vec<(MixClass, usize, usize)> = Vec::new();
        if nz >= 2 {
            let mut cur = self.class[0];
            let mut top = 0;
            for (k, &next) in self.class.iter().enumerate().take(nz).skip(1) {
                let prev = cur;
                cur = next;
                if cur == prev && k + 1 < nz {
                    continue;
                }
                if prev != MixClass::None {
                    let bottom = if k + 1 == nz { k } else { k - 1 };
                    regions.push((prev, top, bottom));
                    if regions.len() == MAX_REGIONS {
                        break;
                    }
                }
                top = k;
            }
        }
        let (mut mx1, mut mx2) = (None, None);
        let (mut dq1, mut dq2) = (0.0, 0.0);
        for &(class, top, bottom) in &regions {
            if class != MixClass::Convective {
                continue;
            }
            let dq: f64 = self.dq[top..=bottom].iter().sum();
            if dq > dq1 {
                (dq2, mx2) = (dq1, mx1);
                (dq1, mx1) = (dq, Some((top, bottom)));
            } else if dq > dq2 {
                (dq2, mx2) = (dq, Some((top, bottom)));
            }
        }
        let at = |k: usize| self.q[k] - self.cz_bdy_dq[k];
        let pair = |r: Option<(usize, usize)>| {
            r.map_or((0.0, 0.0), |(t, b)| (at(t), at(b)))
        };
        let ((t1, b1), (t2, b2)) = (pair(mx1), pair(mx2));
        [t1, b1, t2, b2]
    }

    /// MESA's `mass_conv_core` (g; `set_mass_conv_core`,
    /// `star/private/report.f90:456-475`): the top of the first convective
    /// region ([`MixTable::cz_bdy_mass`]) whose bottom is within
    /// `gap_dq_limit * xmstar` of the inner face, extended over every
    /// following region separated from it by less than that gap
    /// (`conv_core_gap_dq_limit`, default 0); zero without such a region.
    #[must_use]
    pub fn mass_conv_core(&self, gap_dq_limit: f64) -> f64 {
        let (bot, top) = self.cz_bdy_mass();
        let dm_limit = gap_dq_limit * self.xmstar;
        let inner = self.m[self.nz() - 1];
        let Some(j) = bot.iter().position(|b| *b <= inner + dm_limit) else {
            return 0.0;
        };
        let mut core = top[j];
        for k in j + 1..bot.len() {
            if bot[k] - top[k - 1] >= dm_limit {
                break;
            }
            core = top[k];
        }
        core
    }

    /// `prune_bad_cz_min_Hp_height` (`star/private/mix_info.f90:675-690`):
    /// clears convective zones whose radial extent `dr / Hp` is below
    /// `min_hp_height` when burning is negligible and no interior cell is
    /// `MixClass::Thermohaline`.
    ///
    /// When `eps_nuc` has length `nz`, checks `max(eps_nuc[k..=k_bot]) <
    /// 10^min_log_eps_nuc` directly; when empty, protects any region whose
    /// peak temperature and composition match [`BurnRegions`].
    ///
    /// Returns the number of pruned zones.
    pub fn prune_bad_cz(
        &mut self,
        min_hp_height: f64,
        min_log_eps_nuc: f64,
        burn: &BurnRegions,
        eps_nuc: &[f64],
    ) -> usize {
        if min_hp_height.is_nan() || min_hp_height <= 0.0 {
            return 0;
        }
        let nz = self.nz();
        if nz < 2 {
            return 0;
        }
        let eps_limit = spyres_math::pow(10.0_f64, min_log_eps_nuc);
        let mut pruned = 0_usize;
        let mut in_region = self.class[nz - 1] == MixClass::Convective;
        let mut k_bot = nz - 1;
        for k in (1..nz - 1).rev() {
            if in_region {
                if self.class[k] != MixClass::Convective {
                    if self.prune_one_cz(
                        k,
                        k_bot,
                        min_hp_height,
                        eps_limit,
                        burn,
                        eps_nuc,
                    ) {
                        pruned += 1;
                    }
                    in_region = false;
                }
            } else if self.class[k] == MixClass::Convective {
                k_bot = k + 1;
                in_region = true;
            }
        }
        if in_region
            && self.prune_one_cz(
                0,
                k_bot,
                min_hp_height,
                eps_limit,
                burn,
                eps_nuc,
            )
        {
            pruned += 1;
        }
        pruned
    }

    fn prune_one_cz(
        &mut self,
        k: usize,
        k_bot: usize,
        min_hp_height: f64,
        eps_limit: f64,
        burn: &BurnRegions,
        eps_nuc: &[f64],
    ) -> bool {
        let nz = self.nz();
        let dr = self.r[k] - self.r[k_bot];
        let hp = 0.5 * (self.scale_height[k_bot] + self.scale_height[k]);
        if hp.is_nan() || hp <= 0.0 || dr / hp >= min_hp_height {
            return false;
        }
        if (k + 1..k_bot).any(|kk| self.class[kk] == MixClass::Thermohaline) {
            return false;
        }
        let suppress = if eps_nuc.len() == nz {
            let max_eps = (k..=k_bot)
                .map(|kk| eps_nuc[kk])
                .fold(f64::NEG_INFINITY, f64::max);
            max_eps < eps_limit
        } else {
            let mut max_log_t = -1e99_f64;
            let mut max_x = 0.0_f64;
            let mut max_y = 0.0_f64;
            for kk in k..=(k_bot + 1).min(nz - 1) {
                max_log_t = max_log_t.max(self.t_log10(kk));
                max_x = max_x.max(self.x[kk]);
                max_y = max_y.max(self.y[kk]);
            }
            let burning = (max_log_t > burn.z_log_t
                && max_y < burn.max_y_for_z)
                || (max_log_t > burn.he_log_t && max_x < burn.max_x_for_he)
                || max_log_t > burn.h_log_t;
            !burning
        };
        if !suppress {
            return false;
        }
        for kk in k..=k_bot {
            self.grad_t[kk] = self.gradr[kk];
            self.cdc[kk] = 0.0;
            self.d[kk] = 0.0;
            self.conv_vel[kk] = 0.0;
            self.class[kk] = MixClass::None;
        }
        true
    }

    /// `locate_convection_boundaries` (`star/private/mix_info.f90:532-
    /// 788`). Call [`Self::prune_bad_cz`] first when
    /// `prune_bad_cz_min_Hp_height > 0`.
    #[must_use]
    pub fn locate_convection_boundaries(
        &self,
        burn: &BurnRegions,
    ) -> ConvBoundaries {
        let nz = self.nz();
        let mut b = ConvBoundaries::default();
        let mut in_region = self.class[nz - 1] == MixClass::Convective;
        let mut k_bot = nz - 1;
        for k in (1..nz - 1).rev() {
            if in_region {
                if self.class[k] != MixClass::Convective {
                    self.end_of_convective_region(&mut b, k, k_bot, burn);
                    in_region = false;
                }
            } else if self.class[k] == MixClass::Convective {
                k_bot = k + 1;
                b.push_bottom(k_bot, self.q[k] - self.cz_bdy_dq[k]);
                in_region = true;
            }
        }
        if in_region {
            self.end_of_convective_region(&mut b, 0, k_bot, burn);
        }
        b
    }

    fn end_of_convective_region(
        &self,
        b: &mut ConvBoundaries,
        k: usize,
        k_bot: usize,
        burn: &BurnRegions,
    ) {
        let nz = self.nz();
        let mut max_log_t = -1e99;
        let mut max_x = 0.0;
        let mut max_y = 0.0;
        for kk in k..=(k_bot + 1).min(nz - 1) {
            let lt = self.t_log10(kk);
            if lt > max_log_t {
                max_log_t = lt;
            }
            if self.x[kk] > max_x {
                max_x = self.x[kk];
            }
            if self.y[kk] > max_y {
                max_y = self.y[kk];
            }
        }
        b.loc.push(k);
        b.q.push(if k == 0 {
            1.0
        } else {
            self.q[k] - self.cz_bdy_dq[k]
        });
        b.top.push(true);
        b.burn_h.push(false);
        b.burn_he.push(false);
        b.burn_z.push(false);
        let i = b.len() - 1;
        let mark = |v: &mut Vec<bool>| {
            v[i] = true;
            if i > 0 {
                v[i - 1] = true;
            }
        };
        if max_log_t > burn.z_log_t && max_y < burn.max_y_for_z {
            mark(&mut b.burn_z);
        } else if max_log_t > burn.he_log_t && max_x < burn.max_x_for_he {
            mark(&mut b.burn_he);
        } else if max_log_t > burn.h_log_t {
            mark(&mut b.burn_h);
        }
    }

    /// MESA's `lnT(k)/ln10` (`const_def.f90:54`).
    fn t_log10(&self, k: usize) -> f64 {
        self.ln_t[k] / 2.302_585_092_994_045_5
    }
}

/// The places and kinds of MESA's convective boundaries from the face
/// classes `class` alone (surface first, `nz` faces): the `conv_bdy_loc`
/// (0-based) and `top_conv_bdy` of [`MixTable::locate_convection_boundaries`]
/// (`star/private/mix_info.f90:532-788`, without pruning), innermost
/// first, for the remesher's `convective_bdy` mesh function (`#2225`).
#[must_use]
pub fn convective_boundary_faces(
    class: &[MixClass],
) -> (Vec<usize>, Vec<bool>) {
    let nz = class.len();
    let (mut loc, mut top) = (Vec::new(), Vec::new());
    if nz < 2 {
        return (loc, top);
    }
    let conv = |k: usize| class[k] == MixClass::Convective;
    let mut in_region = conv(nz - 1);
    for k in (1..nz - 1).rev() {
        if in_region && !conv(k) {
            loc.push(k);
            top.push(true);
            in_region = false;
        } else if !in_region && conv(k) {
            loc.push(k + 1);
            top.push(false);
            in_region = true;
        }
    }
    if in_region {
        loc.push(0);
        top.push(true);
    }
    (loc, top)
}

/// MESA's `find0(xx1, yy1, xx2, yy2)` (`num/public/num_lib.f90:517-
/// 534`): the zero of the line through `(xx1, yy1)` and `(xx2, yy2)`,
/// held between `xx1` and `xx2` when `yy1` and `yy2` differ in sign.
#[allow(clippy::manual_midpoint, clippy::float_cmp)]
#[must_use]
pub fn find0(xx1: f64, yy1: f64, xx2: f64, yy2: f64) -> f64 {
    let a = (xx1 * yy2) - (xx2 * yy1);
    let b = yy2 - yy1;
    let mut x = if (a.abs() >= b.abs() * 1e99
        && ((yy1 >= 0.0 && yy2 <= 0.0) || (yy1 <= 0.0 && yy2 >= 0.0)))
        || b == 0.0
    {
        0.5 * (xx1 + xx2)
    } else {
        a / b
    };
    if yy1 * yy2 <= 0.0 {
        let hi = if xx1 > xx2 { xx1 } else { xx2 };
        let lo = if xx1 < xx2 { xx1 } else { xx2 };
        if x > hi {
            x = hi;
        }
        if x < lo {
            x = lo;
        }
    }
    x
}

/// `two_piece_linear_coeffs` (`num/public/num_lib.f90:580-613`) for
/// `x0 < x1 < x2`.
///
/// # Errors
///
/// Returns a message when the abscissae do not increase.
pub fn two_piece_linear_coeffs(
    x: f64,
    x0: f64,
    x1: f64,
    x2: f64,
) -> Result<[f64; 3], String> {
    let clip = |v: f64| {
        // `min(1d0, max(0d0, v))`.
        let v = if v > 0.0 { v } else { 0.0 };
        if v < 1.0 {
            v
        } else {
            1.0
        }
    };
    if !(x0 < x1 && x1 < x2) {
        return Err("two_piece_linear_coeffs: abscissae not increasing".into());
    }
    Ok(if x <= x0 {
        [1.0, 0.0, 0.0]
    } else if x >= x2 {
        [0.0, 0.0, 1.0]
    } else if x <= x1 {
        let a1 = clip((x - x0) / (x1 - x0));
        [1.0 - a1, a1, 0.0]
    } else {
        let a2 = clip((x - x1) / (x2 - x1));
        [0.0, 1.0 - a2, a2]
    })
}

#[cfg(test)]
mod tests {
    use super::{BurnRegions, MixTable};
    use crate::mlt::MixClass;

    fn sample_table(nz: usize) -> MixTable {
        MixTable {
            d: vec![0.0; nz],
            cdc: vec![0.0; nz],
            conv_vel: vec![0.0; nz],
            class: vec![MixClass::None; nz],
            floor_only: Vec::new(),
            cz_bdy_dq: vec![0.0; nz],
            gradr: vec![0.4; nz],
            grad_t: vec![0.25; nz],
            grad_l: vec![0.3; nz],
            grada: vec![0.3; nz],
            scale_height: vec![1.0e8; nz],
            mixing_length: vec![2.0e8; nz],
            alpha_mlt: vec![2.0; nz],
            r: (0..nz).map(|k| 1.0e10 - k as f64 * 5.0e6).collect(),
            rho: vec![1.0e-5; nz],
            ln_t: vec![5.0 * core::f64::consts::LN_10; nz],
            peos: vec![1.0e8; nz],
            ln_peos: vec![8.0 * core::f64::consts::LN_10; nz],
            ln_d: vec![-5.0 * core::f64::consts::LN_10; nz],
            grav: vec![1.0e5; nz],
            q: vec![1.0; nz],
            dq: vec![0.1; nz],
            m: vec![1.0e33; nz],
            x: vec![0.7; nz],
            y: vec![0.28; nz],
            cgrav: Vec::new(),
            m_center: 0.0,
            xmstar: 1.0e33,
            r_center: 0.0,
            mixing_length_alpha: 2.0,
        }
    }

    #[test]
    fn prune_bad_cz_clears_thin_nonburning_zone_and_keeps_burning_or_thick() {
        let burn = BurnRegions::default();
        // Thin zone: k=2..=4 has boundary span k=1..=5, dr = 2e7, Hp = 1e8
        // -> dr/Hp = 0.2.
        let mut t = sample_table(8);
        for k in 2..=4 {
            t.class[k] = MixClass::Convective;
            t.d[k] = 1.0e10;
            t.cdc[k] = 1.0e30;
            t.conv_vel[k] = 1.0e5;
            t.grad_t[k] = 0.2;
        }
        // Threshold 0.25 > dr/Hp = 0.2 -> pruned (including radiative k=1,5).
        assert_eq!(t.prune_bad_cz(0.25, -99.0, &burn, &[0.0; 8]), 1);
        for k in 1..=4 {
            assert_eq!(t.class[k], MixClass::None);
            assert_eq!(t.d[k], 0.0);
            assert_eq!(t.cdc[k], 0.0);
            assert_eq!(t.conv_vel[k], 0.0);
            assert_eq!(t.grad_t[k], t.gradr[k]);
        }
        // Burning protects the zone even when dr/Hp < min_hp_height.
        let mut t2 = sample_table(8);
        for k in 2..=4 {
            t2.class[k] = MixClass::Convective;
        }
        let mut eps = [0.0; 8];
        eps[3] = 1.0e-5;
        assert_eq!(t2.prune_bad_cz(0.5, -10.0, &burn, &eps), 0);
        assert_eq!(t2.class[3], MixClass::Convective);
    }
}
