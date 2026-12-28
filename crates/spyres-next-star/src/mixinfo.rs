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
    /// Gravitational constant (cgs).
    pub cgrav: f64,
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
        cz_bdy_mass_from_classes(
            self.m_center,
            self.xmstar,
            &self.q,
            &self.class,
            &self.cz_bdy_dq,
        )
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
        mass_conv_env_from_classes(
            self.m_center,
            self.xmstar,
            &self.q,
            &self.class,
            &self.cz_bdy_dq,
        )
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
        conv_mx_from_classes(&self.q, &self.dq, &self.class, &self.cz_bdy_dq)
    }

    /// MESA's `mass_conv_core` (g; `set_mass_conv_core`,
    /// `star/private/report.f90:456-475`): the top of the first convective
    /// region ([`MixTable::cz_bdy_mass`]) whose bottom is within
    /// `gap_dq_limit * xmstar` of the inner face, extended over every
    /// following region separated from it by less than that gap
    /// (`conv_core_gap_dq_limit`, default 0); zero without such a region.
    #[must_use]
    pub fn mass_conv_core(&self, gap_dq_limit: f64) -> f64 {
        mass_conv_core_from_classes(
            self.m_center,
            self.xmstar,
            &self.q,
            &self.class,
            &self.cz_bdy_dq,
            gap_dq_limit,
        )
    }

    /// `locate_convection_boundaries` (`star/private/mix_info.f90:532-
    /// 788`) with MESA's default `prune_bad_cz_min_Hp_height = 0` (no
    /// pruning; there is no setting for it here), so the burning rates
    /// values), so the burning rates it would read are not needed.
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

/// Convective-zone bottom and top masses (g), innermost first
/// (`MixTable::cz_bdy_mass`, `report.f90:456-475`).
#[must_use]
pub fn cz_bdy_mass_from_classes(
    m_center: f64,
    xmstar: f64,
    q: &[f64],
    class: &[MixClass],
    cz_bdy_dq: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    const MAX_REGIONS: usize = 100;
    let nz = class.len();
    let mstar = m_center + xmstar;
    let (mut bot, mut top) = (Vec::new(), Vec::new());
    if nz == 0 {
        return (bot, top);
    }
    let mut in_region = class[nz - 1] == MixClass::Convective;
    if in_region {
        bot.push(m_center);
        top.push(mstar);
    }
    for k in (1..nz - 1).rev() {
        let at = || m_center + (q[k] - cz_bdy_dq[k]) * xmstar;
        if in_region {
            if class[k] != MixClass::Convective {
                if let Some(t) = top.last_mut() {
                    *t = at();
                }
                in_region = false;
            }
        } else if class[k] == MixClass::Convective {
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

/// Mass (g) above the bottom of the outermost convective region
/// (`MixTable::mass_conv_env`).
#[must_use]
pub fn mass_conv_env_from_classes(
    m_center: f64,
    xmstar: f64,
    q: &[f64],
    class: &[MixClass],
    cz_bdy_dq: &[f64],
) -> f64 {
    let nz = class.len();
    if nz < 2 {
        return 0.0;
    }
    let mstar = m_center + xmstar;
    let Some(mut k) = (1..nz).find(|&k| class[k] == MixClass::Convective)
    else {
        return 0.0;
    };
    while k + 1 < nz && class[k + 1] == MixClass::Convective {
        k += 1;
    }
    let bot = if k == nz - 1 {
        m_center
    } else {
        m_center + (q[k] - cz_bdy_dq[k]) * xmstar
    };
    mstar - bot
}

/// MESA's `mass_conv_core` (g; `set_mass_conv_core`, `report.f90:456-475`).
#[must_use]
pub fn mass_conv_core_from_classes(
    m_center: f64,
    xmstar: f64,
    q: &[f64],
    class: &[MixClass],
    cz_bdy_dq: &[f64],
    gap_dq_limit: f64,
) -> f64 {
    let nz = class.len();
    if nz == 0 {
        return 0.0;
    }
    let (bot, top) =
        cz_bdy_mass_from_classes(m_center, xmstar, q, class, cz_bdy_dq);
    let dm_limit = gap_dq_limit * xmstar;
    let inner = m_center + q[nz - 1] * xmstar;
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

/// MESA's `conv_mx1_top`, `conv_mx1_bot`, `conv_mx2_top`, `conv_mx2_bot`
/// (fractions of the star's mass; `find_conv_mx_regions`,
/// `report.f90:596-650`) computed directly from face mass coordinates `q`,
/// cell mass fractions `dq`, face mixing classes `class`, and boundary
/// offsets `cz_bdy_dq`.
#[must_use]
pub fn conv_mx_from_classes(
    q: &[f64],
    dq: &[f64],
    class: &[MixClass],
    cz_bdy_dq: &[f64],
) -> [f64; 4] {
    const MAX_REGIONS: usize = 100;
    let nz = class.len();
    let mut regions: Vec<(MixClass, usize, usize)> = Vec::new();
    if nz >= 2 {
        let mut cur = class[0];
        let mut top = 0;
        for (k, &next) in class.iter().enumerate().take(nz).skip(1) {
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
    for &(cls, top, bottom) in &regions {
        if cls != MixClass::Convective {
            continue;
        }
        let region_dq: f64 = dq[top..=bottom].iter().sum();
        if region_dq > dq1 {
            (dq2, mx2) = (dq1, mx1);
            (dq1, mx1) = (region_dq, Some((top, bottom)));
        } else if region_dq > dq2 {
            (dq2, mx2) = (region_dq, Some((top, bottom)));
        }
    }
    let at = |k: usize| q[k] - cz_bdy_dq[k];
    let pair = |r: Option<(usize, usize)>| {
        r.map_or((0.0, 0.0), |(t, b)| (at(t), at(b)))
    };
    let ((t1, b1), (t2, b2)) = (pair(mx1), pair(mx2));
    [t1, b1, t2, b2]
}

#[cfg(test)]
mod tests {
    use super::conv_mx_from_classes;
    use crate::mlt::MixClass::{Convective, None};

    #[test]
    fn conv_mx_from_classes_orders_two_largest_convective_regions() {
        let q = [1.0, 0.9, 0.7, 0.5, 0.3, 0.1];
        let dq = [0.1, 0.2, 0.2, 0.2, 0.2, 0.1];
        let cz_bdy_dq = [0.0; 6];
        // Smaller inner shell (k=4, last run closes at innermost face k=5)
        // and larger outer CZ (k=1..=2, dq=0.4).
        let class = [None, Convective, Convective, None, Convective, None];
        let mx = conv_mx_from_classes(&q, &dq, &class, &cz_bdy_dq);
        assert_eq!(mx, [0.9, 0.7, 0.3, 0.1]);
        // Radiative star yields all zeros.
        assert_eq!(
            conv_mx_from_classes(&q, &dq, &[None; 6], &cz_bdy_dq),
            [0.0; 4]
        );
    }
}
