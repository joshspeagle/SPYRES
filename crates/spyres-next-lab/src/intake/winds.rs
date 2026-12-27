// SPDX-License-Identifier: GPL-3.0-or-later
//! The wind schemes and their factors (`#2225`, the 12M keys, patch B).
//!
//! MESA picks a hot scheme above `cool_wind_full_on_T`, a cool one below
//! `hot_wind_full_on_T` (the AGB one when the centre has `h1 < 0.01` and
//! `he4 < RGB_to_AGB_wind_switch`), blends between them, and multiplies
//! each scheme by its own factor (`star/private/winds.f90:150-190,
//! 314-406`). The engine evaluates the same join and kernels
//! (`spyres_next_star::winds::eval_mdot`), then the `T_center` gates
//! (`winds.f90:248-262`). Every scheme but `other` is honoured; `other`
//! needs the case's `other_wind` hook and is refused by name, as is a
//! name MESA does not know (`winds.f90:399-403` stops the run).
//!
//! A factor is honoured where a set scheme reads it and inert where none
//! does. `Dutch_wind_lowT_scheme` is read only by a `Dutch` scheme with a
//! non-zero `Dutch_scaling_factor` (`winds.f90:350-361, 574-593`).
//!
//! The join takes `L_phot` and `Teff` as MESA does: with `tau_factor >= 1`
//! (the engine has no other) MESA's photosphere is the outer face
//! (`get_phot_info`, `star_utils.f90:1149-1151`), and the join forms
//! `max(1, L(1))`, its black-body `Teff`, `L_phot * Lsun` and `R1` in
//! MESA's order (`spyres_next_star::run::wind_mass_rate`).

use spyres_next_star::recipe::StarConfig;
use spyres_next_star::winds::{DutchLowTScheme, WindScheme};

use super::table::Values;
use super::Class;

/// The three scheme controls.
const SCHEMES: [&str; 3] = [
    "cool_wind_rgb_scheme",
    "cool_wind_agb_scheme",
    "hot_wind_scheme",
];

/// Each factor and the scheme that reads it.
const FACTORS: [(&str, WindScheme); 8] = [
    ("reimers_scaling_factor", WindScheme::Reimers),
    ("blocker_scaling_factor", WindScheme::Blocker),
    ("vink_scaling_factor", WindScheme::Vink),
    ("de_jager_scaling_factor", WindScheme::DeJager),
    ("van_loon_scaling_factor", WindScheme::VanLoon),
    ("nieuwenhuijzen_scaling_factor", WindScheme::Nieuwenhuijzen),
    ("bjorklund_scaling_factor", WindScheme::Bjorklund),
    ("dutch_scaling_factor", WindScheme::Dutch),
];

/// Every control this module classifies.
pub(crate) const KEYS: &[&str] = &[
    "cool_wind_rgb_scheme",
    "cool_wind_agb_scheme",
    "hot_wind_scheme",
    "rgb_to_agb_wind_switch",
    "reimers_scaling_factor",
    "blocker_scaling_factor",
    "vink_scaling_factor",
    "de_jager_scaling_factor",
    "van_loon_scaling_factor",
    "nieuwenhuijzen_scaling_factor",
    "bjorklund_scaling_factor",
    "dutch_scaling_factor",
    "dutch_wind_lowt_scheme",
    "max_t_center_for_any_mass_loss",
    "max_t_center_for_full_mass_loss",
    "mass_change",
    "super_eddington_scaling_factor",
    "super_eddington_wind_ledd_factor",
    "max_wind",
];

const FACE: &str = "; from MESA's photosphere, which is the outer face with \
                    tau_factor >= 1 (star_utils.f90:1149-1151), L_phot and \
                    Teff as MESA forms them (evolve.f90:427, \
                    winds.f90:81-84)";

fn word(v: &dyn Values, name: &str) -> String {
    match v.get("controls", name, 1) {
        Some(spyres_schema::ControlValue::String(s)) => s.trim().to_owned(),
        _ => String::new(),
    }
}

fn number(v: &dyn Values, name: &str) -> Result<f64, Class> {
    #[allow(clippy::cast_precision_loss)]
    match v.get("controls", name, 1) {
        Some(spyres_schema::ControlValue::Float(x)) if x.is_finite() => Ok(x),
        Some(spyres_schema::ControlValue::Integer(i)) => Ok(i as f64),
        _ => Err(Class::Refused {
            key: name.to_owned(),
            why: format!("{name} has no finite number"),
        }),
    }
}

/// The scheme of each of [`SCHEMES`], or the refusal of the first that
/// the engine does not evaluate.
fn schemes(v: &dyn Values) -> Result<[WindScheme; 3], Class> {
    let mut out = [WindScheme::None; 3];
    for (slot, key) in out.iter_mut().zip(SCHEMES) {
        let w = word(v, key);
        *slot = match WindScheme::parse_name(&w) {
            Some(WindScheme::Other) => {
                return Err(Class::Refused {
                    key: key.to_owned(),
                    why: "'other' runs the case's other_wind hook \
                          (winds.f90:319-345), which the engine lacks"
                        .to_owned(),
                })
            }
            Some(s) => s,
            None => {
                return Err(Class::Refused {
                    key: key.to_owned(),
                    why: format!(
                        "'{w}' is not a MESA wind scheme; MESA stops the run \
                         (winds.f90:399-403)"
                    ),
                })
            }
        };
    }
    if v.get("controls", "use_other_wind", 1)
        == Some(spyres_schema::ControlValue::Logical(true))
        && out.iter().any(|s| *s != WindScheme::None)
    {
        return Err(Class::Refused {
            key: "use_other_wind".to_owned(),
            why: "use_other_wind replaces every set scheme with the case's \
                  other_wind hook (winds.f90:319-345), which the engine lacks"
                .to_owned(),
        });
    }
    Ok(out)
}

/// Sets every wind scheme control of `cfg` from `v`, then classifies
/// `name` (one of [`KEYS`]).
pub(crate) fn classify(
    name: &str,
    v: &dyn Values,
    cfg: &mut StarConfig,
) -> Class {
    match set(v, cfg) {
        Ok(used) => class_of(name, v, cfg, used),
        Err(c) => match &c {
            // Only the controls of the refused scheme carry the refusal;
            // the rest wait on it.
            Class::Refused { key, .. } if key == name => c,
            Class::Refused { key, .. } => Class::Refused {
                key: key.clone(),
                why: format!("the wind cannot be set up: {key} is refused"),
            },
            _ => c,
        },
    }
}

fn set(v: &dyn Values, cfg: &mut StarConfig) -> Result<[WindScheme; 3], Class> {
    let [rgb, agb, hot] = schemes(v)?;
    let w = &mut cfg.winds;
    w.cool_wind_rgb_scheme = rgb;
    w.cool_wind_agb_scheme = agb;
    w.hot_wind_scheme = hot;
    w.rgb_to_agb_wind_switch = number(v, "rgb_to_agb_wind_switch")?;
    w.reimers_scaling_factor = number(v, "reimers_scaling_factor")?;
    w.blocker_scaling_factor = number(v, "blocker_scaling_factor")?;
    w.vink_scaling_factor = number(v, "vink_scaling_factor")?;
    w.de_jager_scaling_factor = number(v, "de_jager_scaling_factor")?;
    w.van_loon_scaling_factor = number(v, "van_loon_scaling_factor")?;
    w.nieuwenhuijzen_scaling_factor =
        number(v, "nieuwenhuijzen_scaling_factor")?;
    w.bjorklund_scaling_factor = number(v, "bjorklund_scaling_factor")?;
    w.dutch_scaling_factor = number(v, "dutch_scaling_factor")?;
    w.dutch_wind_lowt_scheme =
        DutchLowTScheme::parse_name(&word(v, "dutch_wind_lowt_scheme"))
            .unwrap_or(DutchLowTScheme::Unknown);
    w.max_t_center_for_any_mass_loss =
        number(v, "max_t_center_for_any_mass_loss")?;
    w.max_t_center_for_full_mass_loss =
        number(v, "max_t_center_for_full_mass_loss")?;
    w.mass_change = number(v, "mass_change")?;
    w.super_eddington_scaling_factor =
        number(v, "super_eddington_scaling_factor")?;
    w.super_eddington_wind_ledd_factor =
        number(v, "super_eddington_wind_ledd_factor")?;
    w.max_wind = number(v, "max_wind")?;
    // As before this patch: the RGB Reimers factor is also kept in
    // `reimers_eta`, which `effective_winds` reads only with both cool
    // schemes unset, so it changes nothing here.
    cfg.reimers_eta = if rgb == WindScheme::Reimers {
        cfg.winds.reimers_scaling_factor
    } else {
        0.0
    };
    Ok([rgb, agb, hot])
}

fn label(s: WindScheme) -> &'static str {
    match s {
        WindScheme::None => "none",
        WindScheme::Reimers => "Reimers",
        WindScheme::Blocker => "Blocker",
        WindScheme::Vink => "Vink",
        WindScheme::Nieuwenhuijzen => "Nieuwenhuijzen",
        WindScheme::DeJager => "de Jager",
        WindScheme::VanLoon => "van Loon",
        WindScheme::Bjorklund => "Bjorklund",
        WindScheme::Dutch => "Dutch",
        WindScheme::Other => "other",
    }
}

fn class_of(
    name: &str,
    v: &dyn Values,
    cfg: &StarConfig,
    used: [WindScheme; 3],
) -> Class {
    let w = &cfg.winds;
    let any = used.iter().any(|s| *s != WindScheme::None);
    let dutch = used.contains(&WindScheme::Dutch);
    match name {
        "cool_wind_rgb_scheme" | "cool_wind_agb_scheme" | "hot_wind_scheme" => {
            let i = SCHEMES.iter().position(|k| *k == name).unwrap_or(0);
            let s = used[i];
            if s == WindScheme::None {
                Class::Honoured(format!("no {} wind", ["RGB", "AGB", "hot"][i]))
            } else {
                Class::Honoured(format!(
                    "{} wind (winds.f90:150-190, 314-406){FACE}",
                    label(s)
                ))
            }
        }
        "rgb_to_agb_wind_switch" => {
            if used[0] == used[1] {
                Class::Inert("chooses between the RGB and AGB schemes, which are the same (winds.f90:163-171)")
            } else {
                Class::Honoured(format!(
                    "AGB scheme when central h1 < 0.01 and he4 < {:e} (winds.f90:163)",
                    w.rgb_to_agb_wind_switch
                ))
            }
        }
        "dutch_wind_lowt_scheme" => {
            if !dutch || w.dutch_scaling_factor == 0.0 {
                Class::Inert("read only by a Dutch scheme with a non-zero Dutch_scaling_factor (winds.f90:350-361, 574-593)")
            } else if w.dutch_wind_lowt_scheme == DutchLowTScheme::Unknown {
                Class::Honoured(format!(
                    "'{}' is not a low-T Dutch scheme: MESA gives zero wind below 1.1e4 K (winds.f90:587-591), as the engine does",
                    word(v, "dutch_wind_lowt_scheme")
                ))
            } else {
                Class::Honoured("the low-T branch of the Dutch wind (winds.f90:574-593)".to_owned())
            }
        }
        "max_t_center_for_any_mass_loss" | "max_t_center_for_full_mass_loss" => {
            if any {
                Class::Honoured(format!(
                    "wind cut off above T_center {:e} K and tapered above {:e} K, from the start of the step (winds.f90:248-262){FACE}",
                    w.max_t_center_for_any_mass_loss, w.max_t_center_for_full_mass_loss
                ))
            } else {
                Class::Inert("gates the scheme winds, and no scheme is set (winds.f90:248-262)")
            }
        }
        "super_eddington_scaling_factor" => {
            if w.super_eddington_scaling_factor > 0.0 {
                Class::Honoured(format!(
                    "super-Eddington wind {:e} (L/{:e} - prev_Ledd)/(v_esc^2/2) where L/{:e} > prev_Ledd, taken over the other rates as MESA does (winds.f90:92-102, 637-658; adjust_mass.f90:41-48); prev_Ledd is eval_Ledd of the start state to surf_avg_tau = 100 (star_utils.f90:1771-1796), formed before the step's remesh, where MESA forms it after{FACE}",
                    w.super_eddington_scaling_factor,
                    w.super_eddington_wind_ledd_factor,
                    w.super_eddington_wind_ledd_factor
                ))
            } else {
                Class::Honoured("off at this value (winds.f90:647)".to_owned())
            }
        }
        "super_eddington_wind_ledd_factor" => {
            if w.super_eddington_scaling_factor > 0.0 {
                Class::Honoured(format!(
                    "the super-Eddington wind starts where L/{:e} > prev_Ledd (winds.f90:650-651)",
                    w.super_eddington_wind_ledd_factor
                ))
            } else {
                Class::Inert("read only with super_eddington_scaling_factor > 0 (winds.f90:647-650)")
            }
        }
        "max_wind" => {
            let any_loss = any
                || w.mass_change < 0.0
                || w.super_eddington_scaling_factor > 0.0;
            if w.max_wind <= 0.0 {
                Class::Honoured("off at this value (winds.f90:248)".to_owned())
            } else if any_loss {
                Class::Honoured(format!(
                    "mass loss capped at {:e} Msun/yr, before the T_center taper (winds.f90:248-252), and the super-Eddington wind with it (adjust_mass.f90:43-45)",
                    w.max_wind
                ))
            } else {
                Class::Inert("caps the mass loss, and the case sets none (winds.f90:248-252)")
            }
        }
        "mass_change" => Class::Honoured(format!(
            "{:e} Msun/yr, taken where it exceeds the scheme winds' loss (accretion: where they give none), from the surface composition, as MESA's single star with accrete_same_as_surface (winds.f90:133-141){FACE}",
            w.mass_change
        )),
        _ => match FACTORS.iter().find(|(k, _)| *k == name) {
            Some((_, s)) if used.contains(s) => Class::Honoured(format!(
                "factor of the {} wind (winds.f90:314-406)",
                label(*s)
            )),
            Some(_) => Class::Inert("the factor of a wind scheme the case does not set (winds.f90:314-406)"),
            None => Class::Refused {
                key: name.to_owned(),
                why: "not a wind control".to_owned(),
            },
        },
    }
}
