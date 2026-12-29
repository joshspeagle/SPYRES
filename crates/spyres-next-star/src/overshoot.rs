// SPDX-License-Identifier: GPL-3.0-or-later
//! Convective overshooting at the boundaries of convection zones
//! (`#2225`, P3a): MESA's exponential and step schemes, chosen per
//! boundary by zone type, location and side (`add_overshooting`,
//! `star/private/overshoot.f90`, with `overshoot_exp.f90`,
//! `overshoot_step.f90` and `overshoot_utils.f90`).
//!
//! At a convective boundary at radius `r_cb` with pressure scale height
//! `H_P` there (limited by the size of the zone), the scheme starts at
//! `r_ob = r_cb -+ f0 H_P` inside the zone, takes the mixing-length `D_ob`
//! and `v_ob` interpolated there, and sets beyond it
//!
//! - exponential: `D = (D0 + Delta0 D_ob) exp(-2 dr / (f H_P))`,
//! - step: `D = D0 + Delta0 D_ob` while `dr < f H_P`, zero beyond,
//!
//! with `dr = |r - r_ob|`, until `D < overshoot_D_min`, where the boundary
//! position inside the cell is moved to the zero of `D - D_min`. A face
//! outside the convection zone takes the overshoot `D` only where it
//! exceeds the face's own; faces inside the zone (beyond `r_ob`) take it
//! unconditionally.
//!
//! When the face loop stops before it has left the zone (`D` already below
//! `overshoot_D_min` at `r_ob`), MESA unmixes the rest of the zone from the
//! stopping face to the boundary cell (`s%cdc(k:k_cb:dk) = 0` and the
//! three lines after it, `overshoot.f90:294-301`); the range is empty when
//! the loop ran past `k_cb`. This is done here too.
//!
//! Not ported (MESA's defaults keep them off): `overshoot_brunt_B_max`,
//! `overshoot_mass_full_on/off`, the `'other'` scheme.
//!
//! The kernels are generic in the math policy (`exp`, `pow`) so a test can
//! compare them with the frozen engine bit for bit.

use spyres_next_num::MathPolicy;

use crate::consts::FOUR_PI;
use crate::mixinfo::{
    find0, two_piece_linear_coeffs, BurnRegions, ConvBoundaries, MixTable,
};
use crate::mlt::MixClass;

/// `overshoot_scheme`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scheme {
    /// `'none'`: matching boundaries get no overshoot and no later set is
    /// tried.
    None,
    /// `'exponential'`.
    Exponential,
    /// `'step'`.
    Step,
    /// `'other'`: evaluated by [`crate::hooks::OtherOvershootRule`].
    Other,
}

/// `overshoot_zone_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZoneType {
    /// `'burn_H'`.
    BurnH,
    /// `'burn_He'`.
    BurnHe,
    /// `'burn_Z'`.
    BurnZ,
    /// `'nonburn'`.
    Nonburn,
    /// `'any'`.
    Any,
}

/// `overshoot_zone_loc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZoneLoc {
    /// `'core'`.
    Core,
    /// `'shell'`.
    Shell,
    /// `'any'`.
    Any,
}

/// `overshoot_bdy_loc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BdyLoc {
    /// `'bottom'`.
    Bottom,
    /// `'top'`.
    Top,
    /// `'any'`.
    Any,
}

/// One overshoot parameter set (`overshoot_*(j)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OvershootSet {
    /// `overshoot_scheme(j)`.
    pub scheme: Scheme,
    /// `overshoot_zone_type(j)`.
    pub zone_type: ZoneType,
    /// `overshoot_zone_loc(j)`.
    pub zone_loc: ZoneLoc,
    /// `overshoot_bdy_loc(j)`.
    pub bdy_loc: BdyLoc,
    /// `overshoot_f(j)` (scale heights).
    pub f: f64,
    /// `overshoot_f0(j)` (scale heights).
    pub f0: f64,
    /// `overshoot_D0(j)` (cm^2 s^-1, default 0).
    pub d0: f64,
    /// `overshoot_Delta0(j)` (default 1).
    pub delta0: f64,
}

// `overshoot_mass_full_on/off(j)` (default 0, no mass ramp) have no field:
// a case that sets them is refused by the case reader.

/// Overshoot controls with MESA's defaults
/// (`star/defaults/controls.defaults:2702-2826`).
#[derive(Debug, Clone, PartialEq)]
pub struct Overshoot {
    /// The parameter sets, in MESA's order; the first that matches a
    /// boundary is used.
    pub sets: Vec<OvershootSet>,
    /// `overshoot_D_min` (cm^2 s^-1, default `1e-2`).
    pub d_min: f64,
    /// `min_overshoot_q` (default 0).
    pub min_q: f64,
    /// `limit_overshoot_Hp_using_size_of_convection_zone` (default on).
    pub limit_hp_by_zone: bool,
    /// `overshoot_alpha` (default -1: the mixing-length `alpha`).
    pub overshoot_alpha: f64,
    /// Burning classes of convection zones, for the zone types.
    pub burn: BurnRegions,
}

impl Default for Overshoot {
    fn default() -> Self {
        Self {
            sets: Vec::new(),
            d_min: 1e-2,
            min_q: 0.0,
            limit_hp_by_zone: true,
            overshoot_alpha: -1.0,
            burn: BurnRegions::default(),
        }
    }
}

impl Overshoot {
    /// Whether any set is given (otherwise the mixing takes its plain
    /// path).
    #[must_use]
    pub fn is_on(&self) -> bool {
        !self.sets.is_empty()
    }

    /// Refuses settings MESA rejects at run time.
    ///
    /// # Errors
    ///
    /// Returns a message for a scheme with `f <= 0` or `f0 <= 0`
    /// (`overshoot_exp.f90:57-62`, `overshoot_step.f90:57-62`).
    pub fn check(&self) -> Result<(), String> {
        for (j, s) in self.sets.iter().enumerate() {
            let bad = match s.scheme {
                Scheme::None => false,
                Scheme::Other => {
                    !(s.f.is_finite() && s.f >= 0.0)
                        || !(s.f0.is_finite() && s.f0 > 0.0)
                }
                Scheme::Exponential | Scheme::Step => {
                    !(s.f.is_finite() && s.f > 0.0)
                        || !(s.f0.is_finite() && s.f0 > 0.0)
                }
            };
            if bad {
                return Err(format!(
                    "overshoot set {}: f and f0 must be finite and > 0",
                    j + 1
                ));
            }
        }
        Ok(())
    }
}

/// The cell of boundary `i` (`eval_conv_bdy_k`, `overshoot_utils.f90:
/// 16-41`): the face for a top boundary, the face above for a bottom.
fn conv_bdy_k(
    t: &MixTable,
    b: &ConvBoundaries,
    i: usize,
) -> Result<usize, String> {
    let nz = t.nz();
    let k = if b.top[i] {
        Some(b.loc[i])
    } else {
        b.loc[i].checked_sub(1)
    };
    match k {
        Some(k) if k + 1 < nz => Ok(k),
        _ => Err(format!("invalid cell for convective boundary {}", i + 1)),
    }
}

/// Radius of boundary `i` (`eval_conv_bdy_r`, `overshoot_utils.f90:44-
/// 79`), from `cz_bdy_dq` by volume.
fn conv_bdy_r<P: MathPolicy>(
    t: &MixTable,
    b: &ConvBoundaries,
    i: usize,
) -> Result<f64, String> {
    let k = conv_bdy_k(t, b, i)?;
    let w = t.cz_bdy_dq[k] / t.dq[k];
    if !(0.0..=1.0).contains(&w) {
        return Err(format!(
            "invalid weight {w} for convective boundary {}",
            i + 1
        ));
    }
    let (ri, ro) = (t.r[k + 1], t.r[k]);
    Ok(P::pow(
        w * ri * ri * ri + (1.0 - w) * ro * ro * ro,
        1.0 / 3.0,
    ))
}

/// Pressure scale height at boundary `i` (`eval_conv_bdy_Hp`,
/// `overshoot_utils.f90:82-201`).
fn conv_bdy_hp<P: MathPolicy>(
    t: &MixTable,
    b: &ConvBoundaries,
    o: &Overshoot,
    i: usize,
) -> Result<f64, String> {
    let k = conv_bdy_k(t, b, i)?;
    let r = conv_bdy_r::<P>(t, b, i)?;
    // MESA reads `dq(k-1)` here; at the outermost cell that is outside
    // the array, with no defined value (`#169`).
    let k_o = k.checked_sub(1).ok_or_else(|| {
        format!("convective boundary {} in the outer cell", i + 1)
    })?;
    let (k_m, k_i) = (k, k + 1);
    let x0 = t.dq[k_o] / 2.0;
    let x1 = t.dq[k_o] + t.dq[k_m] / 2.0;
    let x2 = t.dq[k_o] + t.dq[k_m] + t.dq[k_i] / 2.0;
    let x = t.dq[k_o] + t.cz_bdy_dq[k];
    let [a0, a1, a2] = two_piece_linear_coeffs(x, x0, x1, x2)?;
    let p =
        P::exp(a0 * t.ln_peos[k_o] + a1 * t.ln_peos[k_m] + a2 * t.ln_peos[k_i]);
    let rho = P::exp(a0 * t.ln_d[k_o] + a1 * t.ln_d[k_m] + a2 * t.ln_d[k_i]);
    let mut hp = p
        / (rho
            * crate::cgrav::at(&t.cgrav, k)
            * (t.m_center + t.xmstar * b.q[i])
            / (r * r));
    if o.limit_hp_by_zone {
        let (r_top, r_bot) = if b.top[i] {
            let r_bot = if i == 0 {
                t.r_center
            } else {
                if b.top[i - 1] {
                    return Err(format!(
                        "double top boundary in overshoot; i={}",
                        i + 1
                    ));
                }
                t.r[b.loc[i - 1]]
            };
            (t.r[k], r_bot)
        } else {
            let r_top = if i + 1 == b.len() {
                t.r[0]
            } else {
                if !b.top[i + 1] {
                    return Err(format!(
                        "double bottom boundary in overshoot; i={}",
                        i + 1
                    ));
                }
                t.r[b.loc[i + 1]]
            };
            (r_top, t.r[k + 1])
        };
        let dr = r_top - r_bot;
        if o.overshoot_alpha > 0.0 {
            if o.overshoot_alpha * hp > dr {
                hp = dr / o.overshoot_alpha;
            }
        } else if t.alpha_mlt[k] * hp > dr {
            hp = dr / t.mixing_length_alpha;
        }
    }
    Ok(hp)
}

/// Where overshooting starts (`eval_over_bdy_params`, `overshoot_utils.
/// f90:204-374`): the cell `k` whose faces bracket `r_ob`, `r_ob`, and the
/// diffusion coefficient and velocity interpolated there.
fn over_bdy_params<P: MathPolicy>(
    t: &MixTable,
    b: &ConvBoundaries,
    o: &Overshoot,
    i: usize,
    f0: f64,
) -> Result<(usize, f64, f64, f64), String> {
    let nz = t.nz();
    let k_cb = conv_bdy_k(t, b, i)?;
    let r_cb = conv_bdy_r::<P>(t, b, i)?;
    let hp_cb = conv_bdy_hp::<P>(t, b, o, i)?;
    let mut k;
    let mut r;
    if b.top[i] {
        r = r_cb - f0 * hp_cb;
        if r <= t.r[nz - 1] {
            r = t.r[nz - 1];
            k = nz - 2;
        } else {
            k = k_cb;
            while k < nz - 1 {
                if t.r[k + 1] <= r {
                    break;
                }
                k += 1;
            }
        }
    } else {
        r = r_cb + f0 * hp_cb;
        if r >= t.r[0] {
            r = t.r[0];
            k = 0;
        } else {
            k = k_cb;
            loop {
                if t.r[k] > r || k == 0 {
                    break;
                }
                k -= 1;
            }
        }
    }
    if k + 1 >= nz || !(t.r[k + 1] <= r && t.r[k] >= r) {
        return Err(format!("r_ob not bracketed at boundary {}", i + 1));
    }
    let rk3 = t.r[k] * t.r[k] * t.r[k];
    let rkp1_3 = t.r[k + 1] * t.r[k + 1] * t.r[k + 1];
    let r3 = r * r * r;
    let mut w = (rk3 - r3) / (rk3 - rkp1_3);
    let lambda = (1.0 - w) * t.mixing_length[k] + w * t.mixing_length[k + 1];
    let (v0, v1) = (t.conv_vel[k], t.conv_vel[k + 1]);
    #[allow(clippy::float_cmp)]
    let vc = if v0 != 0.0 && v1 != 0.0 {
        (1.0 - w) * v0 + w * v1
    } else if v0 != 0.0 && v1 == 0.0 {
        let rcb3 = r_cb * r_cb * r_cb;
        w = if t.r[k] == r_cb {
            0.0
        } else {
            (rk3 - r3) / (rk3 - rcb3)
        };
        (1.0 - w) * v0
    } else if v0 == 0.0 && v1 != 0.0 {
        let rcb3 = r_cb * r_cb * r_cb;
        w = if t.r[k + 1] == r_cb {
            0.0
        } else {
            (rcb3 - r3) / (rcb3 - rkp1_3)
        };
        w * v1
    } else {
        0.0
    };
    Ok((k, r, vc * lambda / 3.0, vc))
}

/// Faces walked away from a zone, with `D` (cm^2 s^-1) and `vc`
/// (cm s^-1) at each.
type Profile = (Vec<usize>, Vec<f64>, Vec<f64>);

/// The overshoot profile of set `s` at boundary `i`
/// (`eval_overshoot_exp`, `eval_overshoot_step`): the face range
/// `k_a..=k_b` walked away from the zone and `D`, `vc` on it.
fn profile<P: MathPolicy>(
    t: &MixTable,
    b: &ConvBoundaries,
    o: &Overshoot,
    i: usize,
    s: &OvershootSet,
    other: Option<&crate::hooks::OtherOvershootRule>,
) -> Result<Profile, String> {
    let nz = t.nz();
    let hp_cb = conv_bdy_hp::<P>(t, b, o, i)?;
    let (k_ob, r_ob, d_ob, vc_ob) = over_bdy_params::<P>(t, b, o, i, s.f0)?;
    let outward = b.top[i];
    if s.scheme == Scheme::Other {
        let rule = other.ok_or_else(|| {
            "overshoot_scheme = 'other' requires \
             StarHooks::other_overshooting_scheme"
                .to_owned()
        })?;
        let r_cb = conv_bdy_r::<P>(t, b, i)?;
        let view = crate::hooks::OtherOvershootView {
            r_cb,
            hp_cb,
            k_ob,
            r_ob,
            d_ob,
            vc_ob,
            outward,
            r: &t.r,
            set: *s,
            d_min: o.d_min,
        };
        return rule(&view);
    }
    let faces: Vec<usize> = if outward {
        (0..=k_ob).rev().collect()
    } else {
        (k_ob + 1..nz).collect()
    };
    let mut ks = Vec::new();
    let mut d = Vec::new();
    let mut vc = Vec::new();
    for k in faces {
        let r = t.r[k];
        let dr = if outward { r - r_ob } else { r_ob - r };
        let factor = match s.scheme {
            Scheme::Exponential => {
                if s.f > 0.0 {
                    P::exp(-2.0 * dr / (s.f * hp_cb))
                } else {
                    0.0
                }
            }
            Scheme::Step => {
                if dr < s.f * hp_cb {
                    1.0
                } else {
                    0.0
                }
            }
            Scheme::None | Scheme::Other => 0.0,
        };
        let dk = (s.d0 + s.delta0 * d_ob) * factor;
        #[allow(clippy::float_cmp)]
        let vk = if d_ob == 0.0 {
            0.0
        } else {
            (s.d0 / d_ob + s.delta0) * vc_ob * factor
        };
        ks.push(k);
        d.push(dk);
        vc.push(vk);
        if dk < o.d_min {
            break;
        }
    }
    Ok((ks, d, vc))
}

fn matches(
    s: &OvershootSet,
    b: &ConvBoundaries,
    i: usize,
    r_center: f64,
) -> bool {
    let zone_type = match s.zone_type {
        ZoneType::BurnH => b.burn_h[i],
        ZoneType::BurnHe => b.burn_he[i],
        ZoneType::BurnZ => b.burn_z[i],
        ZoneType::Nonburn => !(b.burn_h[i] || b.burn_he[i] || b.burn_z[i]),
        ZoneType::Any => true,
    };
    #[allow(clippy::float_cmp)]
    let is_core = i == 0 && r_center == 0.0 && b.top[i];
    let zone_loc = match s.zone_loc {
        ZoneLoc::Core => is_core,
        ZoneLoc::Shell => !is_core,
        ZoneLoc::Any => true,
    };
    let bdy_loc = match s.bdy_loc {
        BdyLoc::Bottom => !b.top[i],
        BdyLoc::Top => b.top[i],
        BdyLoc::Any => true,
    };
    zone_type && zone_loc && bdy_loc
}

/// The parameter set of the top of a central convection zone, as
/// [`add_overshooting`] picks it; `None` where it adds nothing there.
#[must_use]
pub fn core_set(
    t: &MixTable,
    b: &ConvBoundaries,
    o: &Overshoot,
) -> Option<OvershootSet> {
    if !has_core(t, b) || b.q[0] < o.min_q {
        return None;
    }
    let s = o.sets.iter().find(|s| matches(s, b, 0, t.r_center))?;
    (s.scheme != Scheme::None).then_some(*s)
}

/// Whether boundary 0 is the top of a central convection zone.
fn has_core(t: &MixTable, b: &ConvBoundaries) -> bool {
    #[allow(clippy::float_cmp)]
    let centre = t.r_center == 0.0;
    !b.is_empty() && b.top[0] && centre
}

/// [`add_overshooting`] at every boundary but the top of the central zone,
/// whose overshooting [`crate::edge`] sets.
///
/// # Errors
///
/// As [`add_overshooting`].
pub fn add_overshooting_outside_core<P: MathPolicy>(
    t: &mut MixTable,
    b: &ConvBoundaries,
    o: &Overshoot,
) -> Result<(), String> {
    add_overshooting_outside_core_with::<P>(t, b, o, None)
}

/// As [`add_overshooting_outside_core`], passing an optional custom callback
/// for [`Scheme::Other`].
///
/// # Errors
///
/// As [`add_overshooting`].
pub fn add_overshooting_outside_core_with<P: MathPolicy>(
    t: &mut MixTable,
    b: &ConvBoundaries,
    o: &Overshoot,
    other: Option<&crate::hooks::OtherOvershootRule>,
) -> Result<(), String> {
    let first = usize::from(has_core(t, b));
    add_from::<P>(t, b, o, first, other)
}

/// `add_overshooting` (`star/private/overshoot.f90:17-327`) on the table
/// and its convective boundaries, in place.
///
/// # Errors
///
/// Returns MESA's errors: an invalid boundary cell or weight, `r_ob` not
/// bracketed, an overshoot boundary outside its cell, or a non-finite
/// `D_mix` afterwards; and a read outside the arrays that MESA would make
/// at a boundary in the outer cell.
pub fn add_overshooting<P: MathPolicy>(
    t: &mut MixTable,
    b: &ConvBoundaries,
    o: &Overshoot,
) -> Result<(), String> {
    add_overshooting_with::<P>(t, b, o, None)
}

/// As [`add_overshooting`], passing an optional custom callback for
/// [`Scheme::Other`].
///
/// # Errors
///
/// As [`add_overshooting`].
pub fn add_overshooting_with<P: MathPolicy>(
    t: &mut MixTable,
    b: &ConvBoundaries,
    o: &Overshoot,
    other: Option<&crate::hooks::OtherOvershootRule>,
) -> Result<(), String> {
    add_from::<P>(t, b, o, 0, other)
}

/// [`add_overshooting`] at the boundaries from `first` on.
fn add_from<P: MathPolicy>(
    t: &mut MixTable,
    b: &ConvBoundaries,
    o: &Overshoot,
    first: usize,
    other: Option<&crate::hooks::OtherOvershootRule>,
) -> Result<(), String> {
    for i in first..b.len() {
        if b.q[i] < o.min_q || b.loc[i] == 0 {
            continue;
        }
        for s in &o.sets {
            if !matches(s, b, i, t.r_center) {
                continue;
            }
            if s.scheme == Scheme::None {
                break;
            }
            let k_cb = conv_bdy_k(t, b, i)?;
            let (ks, d, vc) = profile::<P>(t, b, o, i, s, other)?;
            let top = b.top[i];
            let r_cb = conv_bdy_r::<P>(t, b, i)?;
            // MESA's loop index after `face_loop`: the face it exited at,
            // or one past `k_b` when it ran to the end.
            let mut k_end = None;
            for (n, &k) in ks.iter().enumerate() {
                if d[n] < o.d_min {
                    if top {
                        if t.d[k + 1] > o.d_min {
                            let v = find0(
                                0.0,
                                d[n] - o.d_min,
                                t.dq[k],
                                t.d[k + 1] - o.d_min,
                            );
                            if !(0.0..=t.dq[k]).contains(&v) {
                                return Err(format!("invalid overshoot boundary {v} in cell {k}"));
                            }
                            t.cz_bdy_dq[k] = v;
                        }
                    } else if t.d[k - 1] > o.d_min {
                        let v = find0(
                            0.0,
                            t.d[k - 1] - o.d_min,
                            t.dq[k - 1],
                            d[n] - o.d_min,
                        );
                        if !(0.0..=t.dq[k - 1]).contains(&v) {
                            return Err(format!(
                                "invalid overshoot boundary {v} in cell {}",
                                k - 1
                            ));
                        }
                        t.cz_bdy_dq[k - 1] = v;
                    }
                    k_end = Some(k);
                    break;
                }
                let rho = if k > 0 {
                    (t.dq[k - 1] * t.rho[k] + t.dq[k] * t.rho[k - 1])
                        / (t.dq[k - 1] + t.dq[k])
                } else {
                    t.rho[k]
                };
                let cdc = (FOUR_PI * t.r[k] * t.r[k] * rho)
                    * (FOUR_PI * t.r[k] * t.r[k] * rho)
                    * d[n];
                // `r(k)*dk >= r_cb*dk`: the face lies inside the zone.
                let inside = if top { t.r[k] <= r_cb } else { t.r[k] >= r_cb };
                if inside {
                    t.cdc[k] = cdc;
                    t.d[k] = d[n];
                    t.conv_vel[k] = vc[n];
                } else if d[n] > t.d[k] {
                    t.cdc[k] = cdc;
                    t.d[k] = d[n];
                    t.conv_vel[k] = vc[n];
                    t.class[k] = MixClass::Overshoot;
                }
            }
            // `s%cdc(k:k_cb:dk) = 0` and the rest (`overshoot.f90:294-301`).
            // A loop that ran to the end leaves `k = k_b + dk`, beyond
            // `k_cb`: nothing to do.
            if let Some(k) = k_end {
                let range: Vec<usize> = if top {
                    if k >= k_cb {
                        (k_cb..=k).collect()
                    } else {
                        Vec::new()
                    }
                } else if k <= k_cb {
                    (k..=k_cb).collect()
                } else {
                    Vec::new()
                };
                for j in range {
                    t.cdc[j] = 0.0;
                    t.d[j] = 0.0;
                    t.conv_vel[j] = 0.0;
                    t.class[j] = MixClass::None;
                }
            }
            break;
        }
    }
    if let Some(k) = t.d.iter().position(|v| !v.is_finite()) {
        return Err(format!(
            "bad D_mix {} at face {k} after overshooting",
            t.d[k]
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{BdyLoc, Overshoot, OvershootSet, Scheme, ZoneLoc, ZoneType};

    #[test]
    fn overshoot_check_rejects_nan_f_and_f0() {
        let base = OvershootSet {
            scheme: Scheme::Exponential,
            zone_type: ZoneType::BurnH,
            zone_loc: ZoneLoc::Core,
            bdy_loc: BdyLoc::Top,
            f: 0.01,
            f0: 0.005,
            d0: 0.0,
            delta0: 1.0,
        };
        let o_f = Overshoot {
            sets: vec![OvershootSet {
                f: f64::NAN,
                ..base
            }],
            ..Overshoot::default()
        };
        assert!(o_f.check().is_err());
        let o_f0 = Overshoot {
            sets: vec![OvershootSet {
                f0: f64::NAN,
                ..base
            }],
            ..Overshoot::default()
        };
        assert!(o_f0.check().is_err());
    }

    #[test]
    fn other_scheme_calls_custom_callback_and_errors_without_hook() {
        let s = OvershootSet {
            scheme: Scheme::Other,
            zone_type: ZoneType::Any,
            zone_loc: ZoneLoc::Any,
            bdy_loc: BdyLoc::Any,
            f: 0.0,
            f0: 0.005,
            d0: 0.0,
            delta0: 1.0,
        };
        let o = Overshoot {
            sets: vec![s],
            ..Overshoot::default()
        };
        // `f == 0` is allowed for `Scheme::Other` (`f0 > 0` still required).
        assert!(o.check().is_ok());
        // Direct call to `profile` without a hook errors cleanly.
        let mut t = crate::mixinfo::MixTable {
            d: vec![0.0; 6],
            cdc: vec![0.0; 6],
            conv_vel: vec![0.0, 0.0, 0.0, 1.0e4, 1.0e4, 1.0e4],
            class: vec![crate::mlt::MixClass::None; 6],
            floor_only: vec![false; 6],
            cz_bdy_dq: vec![0.5 / 6.0; 6],
            gradr: vec![0.3; 6],
            grad_t: vec![0.3; 6],
            grad_l: vec![0.3; 6],
            grada: vec![0.3; 6],
            scale_height: vec![1.0e9; 6],
            mixing_length: vec![1.0e9; 6],
            alpha_mlt: vec![1.5; 6],
            r: vec![6.0e10, 5.0e10, 4.0e10, 3.0e10, 2.0e10, 1.0e10],
            rho: vec![1.0; 6],
            ln_t: vec![16.0; 6],
            ln_d: vec![0.0; 6],
            ln_peos: vec![30.0; 6],
            dq: vec![1.0 / 6.0; 6],
            q: vec![1.0, 5.0 / 6.0, 4.0 / 6.0, 3.0 / 6.0, 2.0 / 6.0, 1.0 / 6.0],
            m: vec![6.0e32, 5.0e32, 4.0e32, 3.0e32, 2.0e32, 1.0e32],
            x: vec![0.7; 6],
            y: vec![0.28; 6],
            m_center: 0.0,
            r_center: 0.0,
            xmstar: 6.0e32,
            cgrav: Vec::new(),
            mixing_length_alpha: 1.5,
            ..Default::default()
        };
        t.class[3] = crate::mlt::MixClass::Convective;
        t.class[4] = crate::mlt::MixClass::Convective;
        t.class[5] = crate::mlt::MixClass::Convective;
        let b = t.locate_convection_boundaries(&o.burn);
        let err = super::add_overshooting_with::<spyres_next_num::Exact>(
            &mut t, &b, &o, None,
        )
        .expect_err("must error without hook");
        assert!(err.contains("other_overshooting_scheme"), "{err}");
        let called =
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = std::sync::Arc::clone(&called);
        let hook: crate::hooks::OtherOvershootRule =
            std::sync::Arc::new(move |v| {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
                Ok((vec![v.k_ob], vec![1.0e10], vec![1.0e3]))
            });
        super::add_overshooting_with::<spyres_next_num::Exact>(
            &mut t,
            &b,
            &o,
            Some(&hook),
        )
        .expect("hook succeeds");
        assert!(called.load(std::sync::atomic::Ordering::Relaxed));
    }
}
