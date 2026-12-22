// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of `star/test_suite/ccsn_IIp/src/run_star_extras.f90` and
//! `star/test_suite/ccsn_IIp/src/stella/stella.inc` (`#1834`).

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use spyres_const::{CLIGHT, LN10, M_SUN, PI, SECYER};
use spyres_interp1d::{interp_pm, interp_values};
use spyres_star::state::aux_hooks::StarModelHookHandle;
use spyres_star::state::core_boundaries::compute_core_masses;
use spyres_star::state::star_utils_ext::do_boxcar_mixing;
use spyres_star::{ExtrasDirective, StarError, StarExtras, StarModel};

use crate::star_core_collapse::{
    alpha_mlt_handle, fdiv, fortran_sum, iso_slot_1based,
};

/// Uninitialized Fortran `real(dp)` bit pattern under gfortran
/// `-finit-real=snan` (`utils/makefile_header:132`, `#1491`).
const INIT_REAL_SNAN_BITS: u64 = 0x7FF4_0000_0000_0000;
const H1_LIMIT: f64 = 0.1;
/// Lodders 2009 na/n (`star/test_suite/ccsn_IIp/src/stella/stella.inc:345`).
const F_NA23: f64 = 0.044_538_489_161_177;
/// Lodders 2009 al/n (`star/test_suite/ccsn_IIp/src/stella/stella.inc:346`).
const F_AL27: f64 = 0.076_659_495_850_443_9;
/// Minimum abundance floor in STELLA `.abn` output (`stella.inc:372`).
const MINX: f64 = 1.0e-30;

const STELLA_ISOTOPES: &[&str] = &[
    "h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24", "si28", "s32",
    "ar36", "ca40", "ti44", "cr48", "cr60", "fe52", "fe54", "fe56", "co56",
    "ni56",
];

/// Parsed `&stella` parameters from `inlist_stella` (`stella.inc:2-41`).
#[derive(Debug, Clone)]
pub struct StellaParams {
    /// Model number triggering intermediate STELLA output.
    pub save_stella_data_for_model_number: i64,
    /// Emit STELLA `.hyd`/`.abn` files when part 5 terminates.
    pub save_stella_data_when_terminate: bool,
    /// Output filename stem (`<stem>.hyd`, `<stem>.abn`).
    pub save_stella_data_filename: String,
    /// Total output zones including `stella_nz_extra`.
    pub stella_num_points: usize,
    /// Extra outer CSM wind zones.
    pub stella_nz_extra: usize,
    /// Minimum surface `log10(rho)` (`g cm^-3`).
    pub stella_min_surf_logrho: f64,
    /// Velocity floor (`cm s^-1`).
    pub stella_min_velocity: f64,
    /// Inner mass cut (`M_sun`).
    pub stella_skip_inner_dm: f64,
    /// Inner velocity cut (`cm s^-1`).
    pub stella_skip_inner_v_limit: f64,
    /// Duration of CSM wind (`yr`).
    pub stella_mdot_years_for_wind: f64,
    /// CSM mass-loss rate (`M_sun yr^-1`).
    pub stella_mdot_for_wind: f64,
    /// CSM wind velocity (`km s^-1`).
    pub stella_v_wind: f64,
    /// Include column headers in `.hyd` and `.abn`.
    pub stella_show_headers: bool,
}

impl Default for StellaParams {
    fn default() -> Self {
        Self {
            save_stella_data_for_model_number: 0,
            save_stella_data_when_terminate: true,
            save_stella_data_filename: String::from("mesa"),
            stella_num_points: 400,
            stella_nz_extra: 0,
            stella_min_surf_logrho: -100.0,
            stella_min_velocity: 0.0,
            stella_skip_inner_dm: 0.0,
            stella_skip_inner_v_limit: 5.0e7,
            stella_mdot_years_for_wind: 1.0,
            stella_mdot_for_wind: 0.25,
            stella_v_wind: 10.0,
            stella_show_headers: false,
        }
    }
}

fn parse_nml_bool(raw: &str, key: &str) -> Result<bool, StarError> {
    let low = raw.trim().to_ascii_lowercase();
    match low.as_str() {
        ".true." | "t" => Ok(true),
        ".false." | "f" => Ok(false),
        _ => Err(StarError::InvalidInput(format!(
            "&stella {key}: invalid bool '{raw}'"
        ))),
    }
}

fn parse_nml_str(raw: &str) -> String {
    let s = raw.trim();
    if s.len() >= 2
        && ((s.starts_with('\'') && s.ends_with('\''))
            || (s.starts_with('"') && s.ends_with('"')))
    {
        s[1..s.len() - 1].to_owned()
    } else {
        s.to_owned()
    }
}

fn parse_nml_f64(raw: &str, key: &str) -> Result<f64, StarError> {
    let norm = raw.trim().replace(['D', 'd'], "e");
    norm.parse::<f64>().map_err(|e| {
        StarError::InvalidInput(format!(
            "&stella {key}: invalid float '{raw}': {e}"
        ))
    })
}

fn parse_nml_i64(raw: &str, key: &str) -> Result<i64, StarError> {
    raw.trim().parse::<i64>().map_err(|e| {
        StarError::InvalidInput(format!(
            "&stella {key}: invalid int '{raw}': {e}"
        ))
    })
}

/// Parses `&stella` from `case_dir/inlist_stella` into `params`
/// (`star/test_suite/ccsn_IIp/src/stella/stella.inc:2-41`).
///
/// # Errors
/// Returns [`StarError::IoError`] or [`StarError::InvalidInput`] on missing
/// file, missing namelist, malformed lines, or unknown control names.
#[allow(clippy::too_many_lines)]
pub fn read_inlist_stella_into(
    case_dir: &Path,
    params: &mut StellaParams,
) -> Result<(), StarError> {
    let nml_path = case_dir.join("inlist_stella");
    let raw = fs::read_to_string(&nml_path).map_err(|e| {
        StarError::IoError(format!(
            "failed to read {}: {e}",
            nml_path.display()
        ))
    })?;
    let mut in_nml = false;
    let mut found = false;
    for raw_line in raw.lines() {
        let code = raw_line.split('!').next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        let low = code.to_ascii_lowercase();
        if !in_nml {
            if low.starts_with("&stella") {
                in_nml = true;
                found = true;
            }
            continue;
        }
        if low == "/" || low.starts_with('/') {
            break;
        }
        let Some((k, v)) = code.split_once('=') else {
            return Err(StarError::InvalidInput(format!(
                "Malformed &stella line: '{code}'"
            )));
        };
        let key_low = k.trim().to_ascii_lowercase();
        let val_str = v.trim().trim_end_matches(',').trim();
        match key_low.as_str() {
            "save_stella_data_for_model_number" => {
                params.save_stella_data_for_model_number =
                    parse_nml_i64(val_str, &key_low)?;
            }
            "save_stella_data_when_terminate" => {
                params.save_stella_data_when_terminate =
                    parse_nml_bool(val_str, &key_low)?;
            }
            "save_stella_data_filename" => {
                params.save_stella_data_filename = parse_nml_str(val_str);
            }
            "stella_num_points" => {
                let n = parse_nml_i64(val_str, &key_low)?;
                params.stella_num_points =
                    usize::try_from(n).map_err(|_| {
                        StarError::InvalidInput(format!(
                            "&stella stella_num_points must be >= 0, got {n}"
                        ))
                    })?;
            }
            "stella_nz_extra" => {
                let n = parse_nml_i64(val_str, &key_low)?;
                params.stella_nz_extra = usize::try_from(n).map_err(|_| {
                    StarError::InvalidInput(format!(
                        "&stella stella_nz_extra must be >= 0, got {n}"
                    ))
                })?;
            }
            "stella_min_surf_logrho" => {
                params.stella_min_surf_logrho =
                    parse_nml_f64(val_str, &key_low)?;
            }
            "stella_min_velocity" => {
                params.stella_min_velocity = parse_nml_f64(val_str, &key_low)?;
            }
            "stella_skip_inner_dm" => {
                params.stella_skip_inner_dm = parse_nml_f64(val_str, &key_low)?;
            }
            "stella_skip_inner_v_limit" => {
                params.stella_skip_inner_v_limit =
                    parse_nml_f64(val_str, &key_low)?;
            }
            "stella_mdot_years_for_wind" => {
                params.stella_mdot_years_for_wind =
                    parse_nml_f64(val_str, &key_low)?;
            }
            "stella_mdot_for_wind" => {
                params.stella_mdot_for_wind = parse_nml_f64(val_str, &key_low)?;
            }
            "stella_v_wind" => {
                params.stella_v_wind = parse_nml_f64(val_str, &key_low)?;
            }
            "stella_show_headers" => {
                params.stella_show_headers = parse_nml_bool(val_str, &key_low)?;
            }
            _ => {
                return Err(StarError::InvalidInput(format!(
                    "Unknown &stella control: '{}'",
                    k.trim()
                )));
            }
        }
    }
    if !found {
        return Err(StarError::InvalidInput(format!(
            "Missing &stella namelist in {}",
            nml_path.display()
        )));
    }
    Ok(())
}

/// Formats `v` matching GNU Fortran `1PEw.d` with `-fno-sign-zero`.
#[must_use]
pub fn fortran_1pe(v: f64, width: usize, digits: usize) -> String {
    let body = if v.is_nan() {
        String::from("NaN")
    } else if v.is_infinite() {
        let s = if v.is_sign_positive() {
            "Infinity"
        } else {
            "-Infinity"
        };
        if s.len() <= width {
            String::from(s)
        } else if v.is_sign_positive() {
            String::from("Inf")
        } else {
            String::from("-Inf")
        }
    } else {
        let val = if v == 0.0 { 0.0 } else { v };
        let sci = format!("{val:.digits$e}");
        let Some((mant, ep)) = sci.split_once('e') else {
            return "*".repeat(width);
        };
        let exp: i32 = ep.parse().unwrap_or(0);
        let mag = exp.unsigned_abs();
        let sign = if exp < 0 { '-' } else { '+' };
        if mag <= 99 {
            format!("{mant}E{sign}{mag:02}")
        } else if mag <= 999 {
            format!("{mant}{sign}{mag:03}")
        } else {
            return "*".repeat(width);
        }
    };
    if body.len() > width {
        "*".repeat(width)
    } else {
        format!("{body:>width$}")
    }
}

fn interp1_pm(
    model_ks: &[f64],
    interp_ks: &[f64],
    v_old: &[f64],
) -> Result<Vec<f64>, StarError> {
    let coeffs = interp_pm(model_ks, v_old).map_err(|e| {
        StarError::InvalidInput(format!(
            "write_stella_files failed in interpolate_vector: {e:?}"
        ))
    })?;
    interp_values(model_ks, &coeffs, interp_ks).map_err(|e| {
        StarError::InvalidInput(format!(
            "write_stella_files failed in interpolate_vector: {e:?}"
        ))
    })
}

fn model_u_vec(model: &StarModel) -> Result<Vec<f64>, StarError> {
    let Some(i_u) = model.layout.i_u else {
        return Err(StarError::InvalidInput(String::from(
            "ccsn_IIp: model has no i_u velocity variable in layout",
        )));
    };
    let nvar = model.layout.nvar_hydro;
    let nz = model.nz;
    if model.xh.len() < nz * nvar {
        return Err(StarError::InvalidInput(String::from(
            "ccsn_IIp: xh buffer shorter than nz * nvar_hydro",
        )));
    }
    Ok((0..nz).map(|k| model.xh[k * nvar + i_u]).collect())
}

#[allow(clippy::similar_names)]
fn normalize_stella_zone_abundances(
    iso_out: &[Option<Vec<f64>>; 20],
    zone_idx: usize,
) -> Result<[f64; 22], StarError> {
    // Index order: 0..19 matches STELLA_ISOTOPES (with fe56 forced 0.0),
    // 20 = na23, 21 = al27.
    let get = |idx: usize| -> f64 {
        iso_out[idx].as_ref().map_or(0.0, |v| v[zone_idx])
    };
    let h1 = get(0);
    let he3 = get(1);
    let he4 = get(2);
    let c12 = get(3);
    let n14_raw = get(4);
    let o16 = get(5);
    let ne20 = get(6);
    let mg24 = get(7);
    let si28 = get(8);
    let s32 = get(9);
    let ar36 = get(10);
    let ca40 = get(11);
    let ti44 = get(12);
    let cr48 = get(13);
    let cr60 = get(14);
    let fe52 = get(15);
    let fe54 = get(16);
    let fe56 = 0.0_f64; // stella.inc:396-399
    let co56 = get(18);
    let ni56 = get(19);
    let na23 = F_NA23 * n14_raw;
    let al27 = F_AL27 * n14_raw;
    let n14 = n14_raw - na23 - al27;

    let raw = [
        h1, he3, he4, c12, n14, o16, ne20, mg24, si28, s32, ar36, ca40, ti44,
        cr48, cr60, fe52, fe54, fe56, co56, ni56, na23, al27,
    ];
    let xsum = h1
        + he3
        + he4
        + c12
        + n14
        + o16
        + ne20
        + na23
        + mg24
        + al27
        + si28
        + s32
        + ar36
        + ca40
        + ti44
        + cr48
        + cr60
        + fe52
        + fe54
        + fe56
        + co56
        + ni56;
    if !(0.9..=1.1).contains(&xsum) || !xsum.is_finite() {
        return Err(StarError::InvalidInput(format!(
            "stop 'write_stella_files': bad raw xsum at zone {}: {xsum}",
            zone_idx + 1
        )));
    }
    let mut out = [0.0_f64; 22];
    for i in 0..22 {
        out[i] = raw[i] / xsum;
    }
    let xsum2 = out[0]
        + out[1]
        + out[2]
        + out[3]
        + out[4]
        + out[5]
        + out[6]
        + out[20]
        + out[7]
        + out[21]
        + out[8]
        + out[9]
        + out[10]
        + out[11]
        + out[12]
        + out[13]
        + out[14]
        + out[15]
        + out[16]
        + out[17]
        + out[18]
        + out[19];
    if !(0.9999..=1.0001).contains(&xsum2) {
        return Err(StarError::InvalidInput(format!(
            "stop 'write_stella_files': bad renormalized xsum at zone {}: \
             {xsum2}",
            zone_idx + 1
        )));
    }
    Ok(out)
}

fn format_abn_line(
    zone_idx: usize,
    mass_msun: f64,
    dm_msun: f64,
    r_cm: f64,
    norm: &[f64; 22],
) -> String {
    let mut line = format!("{zone_idx:4}");
    for v in [mass_msun, dm_msun, r_cm] {
        line.push_str(&fortran_1pe(v, 13, 6));
    }
    let cols_14 = [
        norm[0],
        norm[1] + norm[2],
        norm[3],
        norm[4],
        norm[5],
        norm[6],
        norm[20],
        norm[7],
        norm[21],
        norm[8],
        norm[9],
        norm[10],
        norm[11],
        norm[15] + norm[16] + norm[17],
        MINX,
        norm[18] + norm[19],
    ];
    for v in cols_14 {
        let clamped = if v > MINX { v } else { MINX };
        line.push_str(&fortran_1pe(clamped, 14, 6));
    }
    line
}

/// Writes `<fname>.hyd` and `<fname>.abn` into `case_dir`, matching
/// `star/test_suite/ccsn_IIp/src/stella/stella.inc:58-646`.
///
/// # Errors
/// Returns [`StarError`] on missing `ni56`/`co56`, interpolation failures,
/// abundance normalization checks, or I/O errors.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub fn write_stella_files(
    model: &StarModel,
    case_dir: &Path,
    params: &StellaParams,
) -> Result<(), StarError> {
    let nz = model.nz;
    let species = model.species;
    let u_arr = if model.controls.u_flag {
        model_u_vec(model)?
    } else {
        vec![0.0; nz]
    };
    let n = params.stella_num_points - params.stella_nz_extra;
    let m_center_star = model.m_center;
    let r_center_star = model.r_center;
    let radius_wind = if params.stella_nz_extra > 0 {
        model.r[0]
            + params.stella_v_wind
                * 1.0e5
                * params.stella_mdot_years_for_wind
                * SECYER
    } else {
        0.0
    };

    let mut k_center = nz;
    for k in (1..=nz).rev() {
        if model.m[k - 1] >= m_center_star + params.stella_skip_inner_dm * M_SUN
        {
            k_center = k;
            break;
        }
    }
    for k in (1..=k_center).rev() {
        if u_arr[k - 1] > params.stella_skip_inner_v_limit {
            k_center = k;
            break;
        }
    }
    let mut k_surf = 1_usize;
    let min_lnd = params.stella_min_surf_logrho * LN10;
    for k in 1..=k_center {
        if model.lnd[k - 1] >= min_lnd {
            k_surf = k;
            break;
        }
    }

    let i_ni56 = iso_slot_1based(model, "ni56");
    let i_co56 = iso_slot_1based(model, "co56");
    if i_ni56 == 0 || i_co56 == 0 {
        return Err(StarError::InvalidInput(String::from(
            "write_stella_files: ni56 and co56 must be present in net",
        )));
    }
    let tot_ni56 = fortran_sum(
        (0..k_center).map(|k| model.dm[k] * model.xa[k * species + i_ni56 - 1]),
    );
    let tot_co56 = fortran_sum(
        (0..k_center).map(|k| model.dm[k] * model.xa[k * species + i_co56 - 1]),
    );

    let nz_mod = k_center - k_surf + 1;
    let model_ks: Vec<f64> = (1..=nz_mod).map(|k| k as f64).collect();
    let kout = 10_usize;
    let di = ((nz_mod as f64) - (kout as f64)) / ((n as f64) - (kout as f64));
    let mut interp_ks = Vec::with_capacity(n);
    for k in 1..=(n - kout) {
        interp_ks.push(1.0 + ((k - 1) as f64) * di);
    }
    for _ in (n - kout + 1)..=n {
        let last = interp_ks.last().copied().unwrap_or(1.0);
        interp_ks.push(last + 1.0);
    }

    let mut mmid = vec![0.0_f64; nz];
    let mut rmid = vec![0.0_f64; nz];
    let mut taumid = vec![0.0_f64; nz];
    for k in 0..(nz - 1) {
        mmid[k] = f64::midpoint(model.m[k], model.m[k + 1]);
        rmid[k] = f64::midpoint(model.r[k], model.r[k + 1]);
        taumid[k] = f64::midpoint(model.tau[k], model.tau[k + 1]);
    }
    mmid[nz - 1] = f64::midpoint(model.m[nz - 1], m_center_star);
    rmid[nz - 1] = f64::midpoint(model.r[nz - 1], r_center_star);
    taumid[nz - 1] = model.tau[nz - 1];

    let rev_idx: Vec<usize> = (1..=nz_mod).map(|k| k_center - k).collect();
    let sample =
        |arr: &[f64]| -> Vec<f64> { rev_idx.iter().map(|&j| arr[j]).collect() };
    let mmid_out = interp1_pm(&model_ks, &interp_ks, &sample(&mmid))?;
    let rmid_out = interp1_pm(&model_ks, &interp_ks, &sample(&rmid))?;
    let u_out = interp1_pm(&model_ks, &interp_ks, &sample(&u_arr))?;
    let rho_out = interp1_pm(&model_ks, &interp_ks, &sample(&model.rho))?;
    let peos_slice: Vec<f64> =
        (0..nz).map(|k| model.pgas[k] + model.prad[k]).collect();
    let pressure_out = interp1_pm(&model_ks, &interp_ks, &sample(&peos_slice))?;
    let temperature_out = interp1_pm(&model_ks, &interp_ks, &sample(&model.t))?;
    let energy_out = interp1_pm(&model_ks, &interp_ks, &sample(&model.energy))?;
    let entropy_out =
        interp1_pm(&model_ks, &interp_ks, &sample(&model.entropy))?;
    let opacity_out =
        interp1_pm(&model_ks, &interp_ks, &sample(&model.opacity))?;
    let tau_out = interp1_pm(&model_ks, &interp_ks, &sample(&taumid))?;
    let v_cs_vals: Vec<f64> =
        (0..nz).map(|k| fdiv(u_arr[k], model.csound[k])).collect();
    let v_div_csound_out =
        interp1_pm(&model_ks, &interp_ks, &sample(&v_cs_vals))?;

    let mut iso_out: [Option<Vec<f64>>; 20] = Default::default();
    for (idx, &name) in STELLA_ISOTOPES.iter().enumerate() {
        let slot = iso_slot_1based(model, name);
        if slot > 0 {
            let col: Vec<f64> = rev_idx
                .iter()
                .map(|&j| model.xa[j * species + slot - 1])
                .collect();
            iso_out[idx] = Some(interp1_pm(&model_ks, &interp_ks, &col)?);
        }
    }

    let (m_center, r_center) = if k_center == nz {
        (m_center_star, r_center_star)
    } else {
        (model.m[k_center], model.r[k_center])
    };
    let rho_center = model.rho[k_center - 1];

    let mut hyd_lines = Vec::new();
    let mut abn_lines = Vec::new();
    if params.stella_show_headers {
        hyd_lines.push(String::from(
            "               n      mass IB        R IB           rho IB",
        ));
    }
    hyd_lines.push(format!(
        "{}{:5}   {}   {}   {}",
        fortran_1pe(0.0, 12, 6),
        n + params.stella_nz_extra,
        fortran_1pe(m_center / M_SUN, 12, 6),
        fortran_1pe(r_center, 12, 6),
        fortran_1pe(rho_center, 12, 6),
    ));
    if params.stella_show_headers {
        let mut h = String::new();
        for lbl in [
            "mass (Msun)",
            "radius (cm)",
            "density",
            "temperature",
            "velocity (cm/s)",
            "pressure",
            " ",
            "energy",
            "entropy",
            "opacity",
            "tau",
            "v_div_csound",
        ] {
            let _ = write!(h, "{lbl:>24}");
        }
        hyd_lines.push(h);
        let mut a = String::new();
        for lbl in ["mass", "dm", "r"] {
            let _ = write!(a, "{lbl:>13}");
        }
        for lbl in [
            "h", "he", "c", "n", "o", "ne", "na", "mg", "al", "si", "s", "ar",
            "ca", "fe", "", "co+ni",
        ] {
            let _ = write!(a, "{lbl:>14}");
        }
        abn_lines.push(a);
    }

    let mut total_co56 = 0.0_f64;
    let mut total_ni56 = 0.0_f64;
    let mut mass = m_center;
    for (i, &mass_cur) in mmid_out.iter().enumerate().take(n) {
        let m_prev = mass;
        mass = mass_cur;
        let dm = mass - m_prev;
        let norm = normalize_stella_zone_abundances(&iso_out, i)?;
        total_co56 += norm[18] * dm;
        total_ni56 += norm[19] * dm;
        if !(total_co56 + total_ni56).is_finite() {
            return Err(StarError::InvalidInput(format!(
                "stop 'write_stella_files': bad total_co56+total_ni56 at zone \
                 {}",
                i + 1
            )));
        }
    }

    let f = fdiv(tot_co56 + tot_ni56, total_co56 + total_ni56);
    for i in 0..n {
        let c_i = iso_out[18].as_ref().map_or(0.0, |v| v[i]);
        let n_i = iso_out[19].as_ref().map_or(0.0, |v| v[i]);
        if let Some(ref mut o16_arr) = iso_out[5] {
            let o_new = o16_arr[i] - (f - 1.0) * (c_i + n_i);
            if !(0.0..=10.0).contains(&o_new) {
                return Err(StarError::InvalidInput(format!(
                    "stop 'write_stella_files': bad renormalized o16 at zone \
                     {}: {o_new}",
                    i + 1
                )));
            }
            o16_arr[i] = o_new;
        }
        if let Some(ref mut co56_arr) = iso_out[18] {
            co56_arr[i] = f * c_i;
        }
        if let Some(ref mut ni56_arr) = iso_out[19] {
            ni56_arr[i] = f * n_i;
        }
    }

    let mut r = 0.0_f64;
    let mut temperature = 0.0_f64;
    let mut pressure = 0.0_f64;
    let mut last_norm = [0.0_f64; 22];
    mass = m_center;
    for (i, &mass_cur) in mmid_out.iter().enumerate().take(n) {
        let m_prev = mass;
        mass = mass_cur;
        let dm = mass - m_prev;
        r = rmid_out[i];
        let density = rho_out[i];
        temperature = temperature_out[i];
        let velocity = if params.stella_min_velocity > u_out[i] {
            params.stella_min_velocity
        } else {
            u_out[i]
        };
        pressure = pressure_out[i];
        let vals = [
            mass / M_SUN,
            r,
            density,
            temperature,
            velocity,
            pressure,
            0.0,
            energy_out[i],
            entropy_out[i],
            opacity_out[i],
            tau_out[i],
            v_div_csound_out[i],
        ];
        let mut hline = format!("{:4}", i + 1);
        for v in vals {
            hline.push_str(&fortran_1pe(v, 24, 16));
        }
        hyd_lines.push(hline);

        last_norm = normalize_stella_zone_abundances(&iso_out, i)?;
        abn_lines.push(format_abn_line(
            i + 1,
            mass / M_SUN,
            dm / M_SUN,
            r,
            &last_norm,
        ));
    }

    if params.stella_nz_extra > 0 && radius_wind > r {
        let velocity = params.stella_v_wind * 1.0e5;
        let k_wind = params.stella_mdot_for_wind * M_SUN
            / SECYER
            / (4.0 * PI * velocity);
        let dr = (radius_wind - r) / ((params.stella_nz_extra - 1) as f64);
        for i in 1..=params.stella_nz_extra {
            let r_inner = r;
            r = r_inner + dr;
            let vol =
                4.0 * PI / 3.0 * (r * r * r - r_inner * r_inner * r_inner);
            let density = k_wind / (r * r);
            let dm = vol * density;
            mass += dm;
            let vals = [
                mass / M_SUN,
                r,
                density,
                temperature,
                velocity,
                pressure,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ];
            let mut hline = format!("{:4}", n + i);
            for v in vals {
                hline.push_str(&fortran_1pe(v, 24, 16));
            }
            hyd_lines.push(hline);
            abn_lines.push(format_abn_line(
                n + i,
                mass / M_SUN,
                dm / M_SUN,
                r,
                &last_norm,
            ));
        }
    }

    let hyd_path =
        case_dir.join(format!("{}.hyd", params.save_stella_data_filename));
    let abn_path =
        case_dir.join(format!("{}.abn", params.save_stella_data_filename));
    fs::write(&hyd_path, format!("{}\n", hyd_lines.join("\n"))).map_err(
        |e| {
            StarError::IoError(format!(
                "failed to write {}: {e}",
                hyd_path.display()
            ))
        },
    )?;
    fs::write(&abn_path, format!("{}\n", abn_lines.join("\n"))).map_err(
        |e| {
            StarError::IoError(format!(
                "failed to write {}: {e}",
                abn_path.display()
            ))
        },
    )?;
    Ok(())
}

/// Port of `set_nico_mass` (`star/test_suite/ccsn_IIp/src/run_star_extras.f90:193-381`)
/// mutating species-major `xa` `(species, nz)` in place and returning revised
/// `56Ni` mass in `M_sun`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on missing `o16`, invalid mass bounds,
/// or failed check mass.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn set_nico_mass_arrays(
    xa: &mut [Vec<f64>],
    dm: &[f64],
    m_arr: &[f64],
    i_o16_1: usize,
    i_ni56_1: usize,
    i_co56_1: usize,
    new_ni: f64,
    m_center: f64,
    he_core_mass: f64,
    x_ni_mass_start: f64,
    x_ni_mass_end: f64,
    u_flag: bool,
    u_arr: Option<&[f64]>,
    min_cntr_u: f64,
    final_call: bool,
    stella_skip_inner_dm: f64,
    stella_skip_inner_v_limit: f64,
) -> Result<f64, StarError> {
    if i_o16_1 == 0 {
        return Err(StarError::InvalidInput(String::from(
            "need to have o16 in net for set_nico_mass",
        )));
    }
    let species = xa.len();
    let nz = dm.len();
    let (o16, ni56, co56) = (i_o16_1 - 1, i_ni56_1 - 1, i_co56_1 - 1);

    for k in 0..nz {
        for row in xa.iter_mut() {
            row[k] = row[k].clamp(0.0, 1.0);
        }
        let xsum = fortran_sum(xa.iter().map(|row| row[k]));
        if (xsum - 1.0).abs() > 1.0e-12 {
            for row in xa.iter_mut() {
                row[k] /= xsum;
            }
        }
    }

    let mut min_m = x_ni_mass_start * M_SUN + m_center;
    let mut max_m = x_ni_mass_end * M_SUN + he_core_mass * M_SUN;
    if u_flag {
        let u = u_arr.ok_or_else(|| {
            StarError::InvalidInput(String::from("missing u array for u_flag"))
        })?;
        for k in (0..nz).rev() {
            if u[k] > min_cntr_u && m_arr[k] > min_m {
                min_m = m_arr[k];
                break;
            }
        }
    }

    if max_m > 0.0 {
        for k in 0..nz {
            xa[o16][k] = xa[o16][k] + xa[ni56][k] + xa[co56][k];
            xa[co56][k] = 0.0;
            xa[ni56][k] = 0.0;
        }
        max_m = max_m.min(m_arr[0]);
        if min_m < 0.0 {
            min_m = max_m - new_ni * M_SUN;
            let mut mp1 = m_arr[0];
            for k in 0..nz {
                let m00 = mp1;
                mp1 = m00 - dm[k];
                if mp1 >= max_m {
                    continue;
                }
                if m00 <= max_m && mp1 >= min_m {
                    for row in xa.iter_mut() {
                        row[k] = 0.0;
                    }
                    xa[ni56][k] = 1.0;
                } else {
                    let dm_ov = m00.min(max_m) - mp1.max(min_m);
                    let f_rem = (1.0 - dm_ov / dm[k]).clamp(0.0, 1.0);
                    for row in xa.iter_mut() {
                        row[k] *= f_rem;
                    }
                    xa[ni56][k] = 0.0;
                    let rem = fortran_sum(xa.iter().map(|row| row[k]));
                    xa[ni56][k] = 1.0 - rem;
                }
            }
        } else {
            min_m = min_m.max(m_center);
            if min_m >= max_m {
                return Err(StarError::InvalidInput(String::from(
                    "set_nico_mass: min_m >= max_m",
                )));
            }
            let new_ni_frac = new_ni * M_SUN / (max_m - min_m);
            let mut mp1 = m_arr[0];
            for k in 0..nz {
                let m00 = mp1;
                mp1 = m00 - dm[k];
                if m00 <= min_m {
                    break;
                }
                if mp1 >= max_m {
                    continue;
                }
                let dm_ov = if m00 <= max_m && mp1 >= min_m {
                    dm[k]
                } else {
                    m00.min(max_m) - mp1.max(min_m)
                };
                xa[ni56][k] = 0.0;
                let mut jmax = 0_usize;
                for j in 1..species {
                    if xa[j][k] > xa[jmax][k] {
                        jmax = j;
                    }
                }
                if xa[jmax][k] < new_ni_frac {
                    return Err(StarError::InvalidInput(String::from(
                        "set_nico_mass: too much ni for cell",
                    )));
                }
                xa[ni56][k] = new_ni_frac * dm_ov / dm[k];
                xa[jmax][k] -= xa[ni56][k];
            }
        }
        let mass_ni56 =
            fortran_sum((0..nz).map(|k| dm[k] * xa[ni56][k])) / M_SUN;
        if (mass_ni56 - new_ni).abs() > 1.0e-6 * new_ni {
            return Err(StarError::InvalidInput(String::from(
                "set_nico_mass: bad new ni",
            )));
        }
        return Ok(mass_ni56);
    }

    for k in 0..nz {
        for row in xa.iter_mut() {
            row[k] = row[k].clamp(0.0, 1.0);
        }
        let xsum = fortran_sum(xa.iter().map(|row| row[k]));
        if (xsum - 1.0).abs() > 1.0e-12 {
            for row in xa.iter_mut() {
                row[k] /= xsum;
            }
        }
    }

    let mut kcut = nz;
    if final_call && stella_skip_inner_dm > 0.0 {
        let mcut = m_center + stella_skip_inner_dm * M_SUN;
        for k in (0..nz).rev() {
            let v_ok = if stella_skip_inner_v_limit < 0.0 {
                true
            } else {
                let u = u_arr.ok_or_else(|| {
                    StarError::InvalidInput(String::from("missing u array"))
                })?;
                u[k] >= stella_skip_inner_v_limit
            };
            if m_arr[k] >= mcut && v_ok {
                kcut = k + 1;
                break;
            }
        }
    }

    for k in 0..nz {
        xa[ni56][k] += xa[co56][k];
        xa[co56][k] = 0.0;
    }
    let mass_ni56 = fortran_sum((0..kcut).map(|k| dm[k] * xa[ni56][k])) / M_SUN;
    let mass_co56 = fortran_sum((0..kcut).map(|k| dm[k] * xa[co56][k])) / M_SUN;
    let old_nico = mass_ni56 + mass_co56;
    if new_ni < 0.0 {
        return Err(StarError::InvalidInput(String::from(
            "bad mass set_nico_mass",
        )));
    }
    let alfa_nico = fdiv(new_ni, old_nico);
    for k in 0..kcut {
        let xo16 = xa[o16][k];
        let cell_nico_frac = xa[ni56][k] + xa[co56][k];
        let new_xnico = alfa_nico * cell_nico_frac;
        let dxnico = new_xnico - cell_nico_frac;
        xa[co56][k] = 0.0;
        xa[ni56][k] = new_xnico;
        if dxnico <= xo16 {
            xa[o16][k] = xo16 - dxnico;
        } else {
            let mut jmax = 0_usize;
            for j in 1..species {
                if xa[j][k] > xa[jmax][k] {
                    jmax = j;
                }
            }
            xa[jmax][k] -= dxnico;
            if xa[jmax][k] <= 0.0 {
                return Err(StarError::InvalidInput(String::from(
                    "failed in set_nico_mass",
                )));
            }
        }
    }
    let check_ni56 =
        fortran_sum((0..kcut).map(|k| dm[k] * xa[ni56][k])) / M_SUN;
    if (check_ni56 - new_ni).abs() > 1.0e-10 * new_ni.max(1.0e-10) {
        return Err(StarError::InvalidInput(String::from(
            "bad check mass in set_nico_mass",
        )));
    }
    Ok(new_ni)
}

/// Guards magnetar injection (`ccsn_IIp/src/run_star_extras.f90:1038-1065`,
/// deferred `#245`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `x_ctrl[54] > 0.0`.
pub fn enable_magnetar(model: &StarModel) -> Result<(), StarError> {
    let l_center = model.controls.x_ctrl.get(54).copied().unwrap_or(0.0);
    if l_center <= 0.0 {
        return Ok(());
    }
    Err(StarError::InvalidInput(String::from(
        "ccsn_IIp: enable_magnetar (:1040, 1050-1062) branches on an \
         uninitialized local age_days when x_ctrl(55) > 0 (#245, #169)",
    )))
}

/// Evaluates `adjust_v_center` in `cm s^-1` (`ccsn_IIp/src/run_star_extras.f90:928-938`).
#[must_use]
pub fn compute_adjusted_v_center(model: &StarModel) -> f64 {
    let nz = model.nz;
    let r_c = model.r_center;
    let dt = model.dt;
    let mut v_c =
        model.v_center - model.cgrav[nz - 1] * model.m_center / (r_c * r_c);
    let x0 = model.controls.x_ctrl.first().copied().unwrap_or(0.0);
    v_c = v_c.max(-x0 * CLIGHT);
    if let Some(lim) = model.controls.center_r_lower_limit {
        if r_c + v_c * dt < lim {
            v_c = (lim - r_c) / dt;
        }
    }
    v_c
}

/// Handler for `star/ccsn_IIp` covering low-density wind, `alpha_mlt`,
/// `56Ni`/`56Co` rescaling, shock `stop_m`, RTI check, photo records, and
/// STELLA export.
#[derive(Debug, Clone)]
pub struct CcsnIIpExtras {
    /// Parsed `&stella` configuration.
    pub stella_params: StellaParams,
    initial_nico: f64,
    initial_m_center: f64,
    initial_he_core_mass: f64,
    initial_mass: f64,
    initial_time: f64,
    start_m: f64,
    stop_m: f64,
    max_mass_h: f64,
    case_dir: Option<PathBuf>,
}

impl Default for CcsnIIpExtras {
    fn default() -> Self {
        Self::new()
    }
}

impl CcsnIIpExtras {
    /// Constructs a new [`CcsnIIpExtras`] handler with module-level `-finit-real=snan`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            stella_params: StellaParams::default(),
            initial_nico: 0.0,
            initial_m_center: 0.0,
            initial_he_core_mass: 0.0,
            initial_mass: 0.0,
            initial_time: 0.0,
            start_m: f64::from_bits(INIT_REAL_SNAN_BITS),
            stop_m: 0.0,
            max_mass_h: -1.0,
            case_dir: None,
        }
    }

    fn species_major_xa(model: &StarModel) -> Vec<Vec<f64>> {
        let (nz, species) = (model.nz, model.species);
        (0..species)
            .map(|j| (0..nz).map(|k| model.xa[k * species + j]).collect())
            .collect()
    }

    fn write_species_major_xa(model: &mut StarModel, xa: &[Vec<f64>]) {
        let (nz, species) = (model.nz, model.species);
        for k in 0..nz {
            for j in 0..species {
                model.xa[k * species + j] = xa[j][k];
            }
        }
    }

    /// Computes `(start_m, stop_m)` in `M_sun` for shock parts `1..=5`
    /// (`ccsn_IIp/src/run_star_extras.f90:484-614`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if a required isotope is absent,
    /// `stop_m` cannot be found, or `start_m > stop_m`.
    #[allow(clippy::too_many_lines)]
    pub fn find_stop_m(
        &self,
        model: &StarModel,
    ) -> Result<(f64, f64), StarError> {
        let xa_row = |name: &str| -> Result<Vec<f64>, StarError> {
            let slot = iso_slot_1based(model, name);
            if slot == 0 {
                return Err(StarError::InvalidInput(format!(
                    "ccsn_IIp: find_stop_m: {name} not in net"
                )));
            }
            let j = slot - 1;
            let species = model.species;
            Ok((0..model.nz).map(|k| model.xa[k * species + j]).collect())
        };
        let nz = model.nz;
        let m_center = model.m_center;
        let star_mass = model.mstar / M_SUN;
        let xc = &model.controls.x_ctrl;
        let part = model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        let mut start_m =
            spyres_star::io::report::summaries::eval_shock_info(model)
                .mass_msun;
        if start_m == 0.0 {
            let u_arr = model_u_vec(model)?;
            let mut k_max = 0_usize;
            for k in 1..nz {
                if u_arr[k] > u_arr[k_max] {
                    k_max = k;
                }
            }
            start_m = model.m[k_max] / M_SUN;
            if start_m >= 2.0 * m_center / M_SUN {
                start_m = m_center / M_SUN;
            }
        }
        let force_stop = xc.get(97).copied().unwrap_or(0.0);
        let default_stop = xc.get(98).copied().unwrap_or(0.0);
        let below_surf = xc.get(15).copied().unwrap_or(0.0);
        let mut stop_m = 0.0_f64;
        if force_stop > 0.0 {
            stop_m = force_stop;
        } else if part == 1 {
            let (xa_o16, xa_he4) = (xa_row("o16")?, xa_row("he4")?);
            for k in 0..nz {
                if xa_o16[k] > xa_he4[k] {
                    let m_k = model.m[k];
                    stop_m = (0.15 * m_center + 0.85 * m_k) / M_SUN;
                    if stop_m <= start_m {
                        stop_m = (0.05 * m_center + 0.95 * m_k) / M_SUN;
                        if stop_m <= start_m {
                            stop_m = (0.01 * m_center + 0.99 * m_k) / M_SUN;
                            if stop_m <= start_m {
                                stop_m = 1.001 * start_m;
                            }
                        }
                    }
                    break;
                }
            }
            if stop_m == 0.0 {
                if default_stop <= 0.0 {
                    return Err(StarError::InvalidInput(String::from(
                        "failed to find stop_m",
                    )));
                }
                stop_m = default_stop;
            }
        } else if part == 2 {
            let (xa_h1, xa_he4, xa_o16) =
                (xa_row("h1")?, xa_row("he4")?, xa_row("o16")?);
            let mut k1: Option<usize> = None;
            for k in 0..nz {
                if xa_he4[k] > xa_h1[k] {
                    k1 = Some(k);
                    break;
                }
            }
            if let Some(k_he) = k1 {
                for k in (k_he + 1)..nz {
                    if xa_o16[k] > xa_he4[k] {
                        let f_he = xc.get(6).copied().unwrap_or(0.0);
                        stop_m = ((1.0 - f_he) * model.m[k]
                            + f_he * model.m[k_he])
                            / M_SUN;
                        break;
                    }
                }
            }
            if stop_m == 0.0 {
                if default_stop <= 0.0 {
                    return Err(StarError::InvalidInput(String::from(
                        "failed to find stop_m",
                    )));
                }
                stop_m = default_stop;
            }
        } else if part == 3 {
            let (xa_h1, xa_he4) = (xa_row("h1")?, xa_row("he4")?);
            for k in 0..nz {
                if xa_he4[k] > xa_h1[k] {
                    stop_m =
                        0.95 * model.m[k] / M_SUN + 0.05 * (star_mass - 0.1);
                    break;
                }
            }
            if stop_m == 0.0 {
                return Err(StarError::InvalidInput(String::from(
                    "failed to find stop_m",
                )));
            }
        } else if part == 4 || (part == 5 && below_surf > 0.0) {
            stop_m = star_mass - below_surf;
        }
        if below_surf > 0.0 {
            stop_m = stop_m.min(star_mass - below_surf);
        }
        if start_m > stop_m && stop_m > 0.0 {
            return Err(StarError::InvalidInput(String::from(
                "extras_startup: start_m > stop_m",
            )));
        }
        Ok((start_m, stop_m))
    }

    /// Evaluates `check_rti` (`:764-789`), preserving upstream's double
    /// `net_iso(net_iso(ih1))` lookup (`#246`, `#169`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] on out-of-bounds double lookup,
    /// missing `h1` limit, or failed RTI mixing check.
    pub fn check_rti(&self, model: &StarModel) -> Result<f64, StarError> {
        let h1_slot = iso_slot_1based(model, "h1");
        if h1_slot == 0 {
            return Err(StarError::InvalidInput(String::from(
                "ccsn_IIp: check_rti (:775) net_iso(ih1)=0 out of bounds for \
                 double net_iso lookup (#246, #169)",
            )));
        }
        // `StarModel::net_iso` maps 1-based `chem_id` directly to 0-based
        // species index (`crates/spyres-star/src/state/model.rs:588-597`), so
        // Fortran `net_iso(net_iso(ih1))` indexes `h1_slot` and adds 1.
        let Some(second_slot) =
            model.net_iso.get(h1_slot).copied().flatten().map(|j| j + 1)
        else {
            return Err(StarError::InvalidInput(format!(
                "ccsn_IIp: check_rti (:775) double lookup \
                 net_iso(net_iso(ih1)) out of 1..{} (#246, #169)",
                model.species
            )));
        };
        if second_slot == 0 || second_slot > model.species {
            return Err(StarError::InvalidInput(format!(
                "ccsn_IIp: check_rti (:775) double lookup \
                 net_iso(net_iso(ih1))={second_slot} out of 1..{} (#246, #169)",
                model.species
            )));
        }
        let mut h1_mass = -1.0_f64;
        for k in 0..(model.nz - 1) {
            if model.m[k] >= self.max_mass_h
                && model.m[k + 1] <= self.max_mass_h
            {
                h1_mass = model.xa[k * model.species + second_slot - 1];
                break;
            }
        }
        if h1_mass < 0.0 {
            return Err(StarError::InvalidInput(String::from(
                "Error: Could not find h1 limit",
            )));
        }
        if h1_mass < H1_LIMIT * 2.0 {
            return Err(StarError::InvalidInput(String::from(
                "Error: RTI mxiing did not seem to work",
            )));
        }
        Ok(h1_mass)
    }

    fn call_set_nico(
        &self,
        model: &StarModel,
        xa: &mut [Vec<f64>],
        new_ni: f64,
        final_call: bool,
    ) -> Result<f64, StarError> {
        let u_opt = if model.controls.u_flag {
            Some(model_u_vec(model)?)
        } else {
            None
        };
        let xc = &model.controls.x_ctrl;
        set_nico_mass_arrays(
            xa,
            &model.dm[..model.nz],
            &model.m[..model.nz],
            iso_slot_1based(model, "o16"),
            iso_slot_1based(model, "ni56"),
            iso_slot_1based(model, "co56"),
            new_ni,
            model.m_center,
            compute_core_masses(model).he_core_mass,
            xc.get(34).copied().unwrap_or(0.0),
            xc.get(35).copied().unwrap_or(0.0),
            model.controls.u_flag,
            u_opt.as_deref(),
            xc.get(36).copied().unwrap_or(0.0),
            final_call,
            self.stella_params.stella_skip_inner_dm,
            self.stella_params.stella_skip_inner_v_limit,
        )
    }
}

impl StarExtras for CcsnIIpExtras {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        self.case_dir = Some(case_dir.to_path_buf());
    }

    fn other_alpha_mlt_handle(&self) -> Option<StarModelHookHandle> {
        Some(alpha_mlt_handle())
    }

    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        self.start_m = f64::from_bits(INIT_REAL_SNAN_BITS);
        self.stop_m = f64::from_bits(INIT_REAL_SNAN_BITS);
        self.max_mass_h = -1.0;
        let case_dir = self.case_dir.as_deref().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "ccsn_IIp: set_staged_case_dir must be called before \
                 extras_controls to read inlist_stella",
            ))
        })?;
        read_inlist_stella_into(case_dir, &mut self.stella_params)?;
        spyres_star::inlist::runner::install_star_aux_hooks(self, model);
        Ok(())
    }

    fn other_photo_read(
        &mut self,
        model: &mut StarModel,
        records: &[Vec<u8>],
    ) -> Result<(), StarError> {
        if records.len() != 2
            || records[0].len() != 40
            || records[1].len() != 28
        {
            return Err(StarError::InvalidInput(format!(
                "ccsn_IIp: expected 2 photo records (40 and 28 bytes), got {}",
                records.len()
            )));
        }
        let rd = |s: &[u8]| -> f64 {
            let mut b = [0_u8; 8];
            b.copy_from_slice(s);
            f64::from_le_bytes(b)
        };
        self.initial_nico = rd(&records[0][0..8]);
        self.initial_m_center = rd(&records[0][8..16]);
        self.initial_mass = rd(&records[0][16..24]);
        self.initial_time = rd(&records[0][24..32]);
        self.initial_he_core_mass = rd(&records[0][32..40]);
        self.start_m = rd(&records[1][0..8]);
        self.stop_m = rd(&records[1][8..16]);
        let mut bi = [0_u8; 4];
        bi.copy_from_slice(&records[1][16..20]);
        let inlist_part = i64::from(i32::from_le_bytes(bi));
        self.max_mass_h = rd(&records[1][20..28]);
        let expected_part =
            model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        if inlist_part != expected_part {
            return Err(StarError::InvalidInput(format!(
                "ccsn_IIp: photo was saved for inlist part {inlist_part}, \
                 expected {expected_part}"
            )));
        }
        Ok(())
    }

    fn other_photo_write(
        &self,
        model: &StarModel,
    ) -> Result<Vec<Vec<u8>>, StarError> {
        let mut r0 = Vec::with_capacity(40);
        for v in [
            self.initial_nico,
            self.initial_m_center,
            self.initial_mass,
            self.initial_time,
            self.initial_he_core_mass,
        ] {
            r0.extend_from_slice(&v.to_le_bytes());
        }
        let part = model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        let mut r1 = Vec::with_capacity(28);
        r1.extend_from_slice(&self.start_m.to_le_bytes());
        r1.extend_from_slice(&self.stop_m.to_le_bytes());
        let part_i32 = i32::try_from(part).map_err(|_| {
            StarError::InvalidInput(format!(
                "ccsn_IIp: part {part} does not fit in i32 photo record"
            ))
        })?;
        r1.extend_from_slice(&part_i32.to_le_bytes());
        r1.extend_from_slice(&self.max_mass_h.to_le_bytes());
        Ok(vec![r0, r1])
    }

    fn other_wind(
        &self,
        model: &StarModel,
        _l: f64,
        _ms: f64,
        _r: f64,
        _t: f64,
    ) -> Result<Option<f64>, StarError> {
        let lnd_limit = LN10 * (-14.5);
        let mut msum = 0.0_f64;
        for k in 0..model.nz {
            if model.lnd[k] >= lnd_limit {
                break;
            }
            msum += model.dm[k];
        }
        if msum == 0.0 {
            return Ok(Some(0.0));
        }
        Ok(Some((msum / M_SUN) / (model.dt / SECYER)))
    }

    #[allow(clippy::too_many_lines)]
    fn extras_startup(
        &mut self,
        model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        if iso_slot_1based(model, "o16") == 0
            || iso_slot_1based(model, "he4") == 0
            || iso_slot_1based(model, "h1") == 0
        {
            return Err(StarError::InvalidInput(String::from(
                "missing o16, he4, or h1",
            )));
        }
        if model.eos_config.opal_scvh.log_rho_min_opal_scvh_limit > -12.0 {
            return Err(StarError::InvalidInput(String::from(
                "extras_startup: logRho_min_OPAL_SCVH_limit > -12",
            )));
        }
        let part = model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        if !restart {
            self.initial_nico = 0.0;
            self.stop_m = 0.0;
            self.initial_m_center = model.m_center;
            self.initial_mass = model.mstar / M_SUN;
            self.initial_time = model.time_sec;
            self.initial_he_core_mass = compute_core_masses(model).he_core_mass;
            self.max_mass_h = -1.0;

            if part == -3 {
                if model.controls.mix_wind.total_mass_for_inject_extra_ergs_sec
                    > 0.0
                    && model.controls.v_flag
                {
                    return Err(StarError::InvalidInput(String::from(
                        "ccsn_IIp: extras_startup part -3 zeros s% v(1:nz) \
                         (:430-435), which StarExtras updates do not expose \
                         (#152)",
                    )));
                }
                return Ok(());
            }
            if part == 4 {
                let h1 = iso_slot_1based(model, "h1") - 1;
                for k in 0..model.nz {
                    if model.xa[k * model.species + h1] < H1_LIMIT {
                        self.max_mass_h = model.m[k];
                        break;
                    }
                }
                if self.max_mass_h < 0.0 {
                    return Err(StarError::InvalidInput(String::from(
                        "Error: Could not find h1 limit",
                    )));
                }
            }
            if part == 5
                && model.controls.x_ctrl.get(18).copied().unwrap_or(0.0) > 0.0
            {
                return Err(StarError::InvalidInput(String::from(
                    "ccsn_IIp: add_csm (:616-733) requires in-place hydro/EOS \
                     cell reconstruction (#154)",
                )));
            }

            let m_center_msun = model.m_center / M_SUN;
            let he_core_mass = self.initial_he_core_mass;
            let run_smooth = |m: &mut StarModel,
                              i_start: usize,
                              i_end: usize,
                              i_box: usize,
                              i_iters: usize|
             -> Result<(), StarError> {
                let box_m =
                    m.controls.x_ctrl.get(i_box).copied().unwrap_or(0.0);
                let iters = m
                    .controls
                    .x_integer_ctrl
                    .get(i_iters)
                    .copied()
                    .unwrap_or(0);
                if box_m > 0.0 && iters > 0 {
                    let s =
                        m.controls.x_ctrl.get(i_start).copied().unwrap_or(0.0);
                    let e =
                        m.controls.x_ctrl.get(i_end).copied().unwrap_or(0.0);
                    do_boxcar_mixing(
                        m,
                        s + m_center_msun,
                        e + he_core_mass,
                        box_m,
                        usize::try_from(iters).unwrap_or(0),
                    )?;
                }
                Ok(())
            };
            run_smooth(model, 44, 45, 46, 2)?;
            if iso_slot_1based(model, "ni56") > 0
                && iso_slot_1based(model, "co56") > 0
            {
                let mut xni56 = 0.0_f64;
                let ni_target =
                    model.controls.x_ctrl.get(11).copied().unwrap_or(0.0);
                if ni_target > 0.0 {
                    let mut xa = Self::species_major_xa(model);
                    xni56 =
                        self.call_set_nico(model, &mut xa, ni_target, false)?;
                    Self::write_species_major_xa(model, &xa);
                }
                self.initial_nico = xni56;
            }
            run_smooth(model, 47, 48, 49, 3)?;
            if part == 1 {
                model.aux.cumulative_energy_error = 0.0;
            }
            let (s_m, e_m) = self.find_stop_m(model)?;
            self.start_m = s_m;
            self.stop_m = e_m;
        }
        let below_surf = model.controls.x_ctrl.get(15).copied().unwrap_or(0.0);
        if below_surf > 0.0 {
            self.stop_m = self.stop_m.min(model.mstar / M_SUN - below_surf);
        }
        if self.start_m > self.stop_m && self.stop_m > 0.0 {
            return Err(StarError::InvalidInput(String::from(
                "extras_startup: start_m > stop_m",
            )));
        }
        if self.stop_m > 0.0 {
            let stop_m = self.stop_m;
            model.apply_extras_controls_diff("extras:ccsn_IIp", |c| {
                if c.x_ctrl.len() > 1 {
                    c.x_ctrl[1] = stop_m;
                }
            });
        }
        Ok(())
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        let part = model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        if part == 3 {
            Ok(vec![(String::from("du"), vec![0.0; model.nz])])
        } else {
            Ok(Vec::new())
        }
    }

    fn extras_start_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        if let Err(err) = enable_magnetar(model) {
            return ExtrasDirective::Error(err.to_string());
        }
        let part = model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        let age_days = model.star_age * 365.25;
        let x13 = model.controls.x_ctrl.get(13).copied().unwrap_or(0.0);
        let x31 = model.controls.x_ctrl.get(31).copied().unwrap_or(0.0);
        let x32 = model.controls.x_ctrl.get(32).copied().unwrap_or(0.0);
        let x33 = model.controls.x_ctrl.get(33).copied().unwrap_or(0.0);
        let adj_vc = model
            .controls
            .x_logical_ctrl
            .first()
            .copied()
            .unwrap_or(false)
            && model.dt > 0.0;
        if adj_vc {
            model.v_center = compute_adjusted_v_center(model);
        }
        let turn_off_rti =
            x13 > 0.0 && age_days >= x13 && model.controls.rti_c > 0.0;
        let reset_max_dt = part == 1 && model.model_number >= 1000;
        let adj_lgl = age_days >= x31;
        if reset_max_dt || turn_off_rti || adj_lgl {
            model.apply_extras_controls_diff("extras:ccsn_IIp", |c| {
                if reset_max_dt {
                    c.ts_stop.max_timestep = 0.0;
                }
                if turn_off_rti {
                    c.rti_c = 0.0;
                    c.rti_log_max_boost = 0.0;
                    c.rti_m_full_boost = -1.0;
                    c.rti_m_no_boost = 0.0;
                    c.dedt_rti_diffusion_factor = 1.0;
                    c.composition_rti_diffusion_factor = 1.0;
                }
                if adj_lgl {
                    // Preserves upstream default behavior (#949).
                    c.ts_stop.delta_lgl_limit = x32;
                    c.ts_stop.delta_lgl_hard_limit = x33;
                }
            });
        }
        ExtrasDirective::KeepGoing
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let stop_m_target =
            model.controls.x_ctrl.get(1).copied().unwrap_or(0.0);
        if stop_m_target <= 0.0 {
            return ExtrasDirective::KeepGoing;
        }
        let mut dir = ExtrasDirective::KeepGoing;
        let shock_m =
            spyres_star::io::report::summaries::eval_shock_info(model)
                .mass_msun;
        if shock_m >= stop_m_target {
            // `star/test_suite/ccsn_IIp/src/run_star_extras.f90:967-972` sets
            // `s% termination_code = t_extras_finish_step`.
            eprintln!("extras_finish_step: shock has reached target location");
            dir =
                ExtrasDirective::Terminate(String::from("extras_finish_step"));
            let ni_target =
                model.controls.x_ctrl.get(11).copied().unwrap_or(0.0);
            if iso_slot_1based(model, "ni56") > 0
                && iso_slot_1based(model, "co56") > 0
                && ni_target > 0.0
            {
                let mut xa = Self::species_major_xa(model);
                match self.call_set_nico(model, &mut xa, ni_target, true) {
                    Ok(_) => Self::write_species_major_xa(model, &xa),
                    Err(err) => return ExtrasDirective::Error(err.to_string()),
                }
            }
        }
        let part = model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        if part == 5
            && i64::try_from(model.model_number).unwrap_or(-1)
                == self.stella_params.save_stella_data_for_model_number
        {
            let dir_path =
                self.case_dir.as_deref().unwrap_or_else(|| Path::new("."));
            if let Err(err) =
                write_stella_files(model, dir_path, &self.stella_params)
            {
                return ExtrasDirective::Error(err.to_string());
            }
        }
        dir
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let part = model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        if part == 5 && self.stella_params.save_stella_data_when_terminate {
            let dir_path =
                self.case_dir.as_deref().unwrap_or_else(|| Path::new("."));
            write_stella_files(model, dir_path, &self.stella_params)?;
        }
        if part == 4 && model.controls.rti_flag {
            let _ = self.check_rti(model)?;
        }
        Ok(())
    }
}
