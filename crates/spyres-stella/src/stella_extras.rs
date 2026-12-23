// SPDX-License-Identifier: GPL-3.0-or-later
//! Pure in-memory port of MESA 26.4.1 `stella/res/stella_extras.f90` (`#172`).
//!
//! Reads the Fe II 5169 Sobolev `eta(rho, T)` table, `.hyd`, `.abn`, `.lbol`,
//! `.swd`, `.tt`, and raw `.res` bytes (which contain embedded `0x00` bytes on
//! `====> STEP:` header lines) and returns all 34 formatted outputs in memory.

use std::fmt::Write as _;

use spyres_const::{
    AVO, CLIGHT, CRAD, ME, MSUN, PI, QE, SECDAY, STANDARD_CGRAV,
};
use spyres_interp2d::api::{interp_evbicub_db, interp_mkbicub_db};
use spyres_interp2d::BicubicBc;
use spyres_math::crlibm::{exp_rd, log10_rz};
// gfortran lowers `10**x` directly to glibc `pow`, bypassing `math_lib`.
use spyres_math::glibc::pow;
use spyres_math::powi_f90;

use crate::error::StellaError;
use crate::fortran_fmt::{fmt_a_right, fmt_d, fmt_e, fmt_f, fmt_i};

/// `A_Fe56` (`stella/res/stella_extras.f90:27`).
const A_FE56: f64 = 56.0;
/// `lambda0` in cm (`stella/res/stella_extras.f90:27`).
const LAMBDA0: f64 = 5169.02e-8;
/// Oscillator strength `f` for Fe II 5169 (`stella/res/stella_extras.f90:27`).
const F_OSC: f64 = 0.023;
/// Solar `Z / X` (`stella/res/stella_extras.f90:27`).
const Z_DIV_X_SOLAR: f64 = 0.02293;
/// Sobolev optical depth thresholds (`stella/res/stella_extras.f90:28`).
const TAU_SOB_HI: f64 = 2.0;
const TAU_SOB_MED: f64 = 1.0;
const TAU_SOB_LO: f64 = 0.2;
/// Photosphere optical depth (`stella/res/stella_extras.f90:134`).
const TAUPH: f64 = 2.0 / 3.0;
/// Grid dimensions for `FeII_5169_eta.dat` (`stella/res/stella_extras.f90:29`).
const NUM_LOG_RHOS: usize = 41;
const NUM_LOG_TS: usize = 117;
/// Upstream loop caps (`stella/res/stella_extras.f90:30,178,195,200,320`).
const MAX_LBOL: usize = 10_000;
const MAX_SWD_MODELS: usize = 10_000;
const MAX_TT_HEADER_LINES: usize = 1_000;
const MAX_TT_DATA_LINES: usize = 10_000;
const MAX_RES_SCAN_LINES: usize = 500_000;
/// Number of snapshot columns in `save_day_post_Lbol_max` / `get1_data`.
const NCOL: usize = 36;
/// `ln(10)` matching MESA CRMATH `exp10_` (`math/public/math_lib_crmath.f90:164-190`).
const LN10_CRMATH: f64 = f64::from_bits(0x4002_6bb1_bbb5_5515);

/// Number of `colors` history columns produced by default in `stella_extras`.
///
/// `stella/res/stella_extras.f90:59-70,258-264,378-382` initializes `colors`
/// with an empty inlist via `alloc_colors_handle`
/// (`colors/public/colors_lib.f90:73-77`), which selects the default
/// `use_colors = .false.` (`colors/defaults/colors.defaults:67`), so
/// `how_many_colors_history_columns` returns `0`
/// (`colors/private/colors_history.f90:46-47`). `spyres-colors` is omitted
/// from `spyres-stella`'s default dependencies accordingly.
const N_COLORS_COLS: usize = 0;

/// Epoch schedule passed to `save_day_post_Lbol_max`
/// (`stella/res/stella_extras.f90:477-507`).
pub const DAY_POST_LBOL_MAX_SPECS: [(f64, &str); 30] = [
    (0.1, "000.1"),
    (0.2, "000.2"),
    (0.3, "000.3"),
    (0.4, "000.4"),
    (0.5, "000.5"),
    (0.6, "000.6"),
    (0.7, "000.7"),
    (0.8, "000.8"),
    (0.9, "000.9"),
    (1.0, "001"),
    (2.0, "002"),
    (3.0, "003"),
    (4.0, "004"),
    (5.0, "005"),
    (10.0, "010"),
    (20.0, "020"),
    (30.0, "030"),
    (40.0, "040"),
    (50.0, "050"),
    (60.0, "060"),
    (70.0, "070"),
    (80.0, "080"),
    (90.0, "090"),
    (100.0, "100"),
    (110.0, "110"),
    (120.0, "120"),
    (130.0, "130"),
    (140.0, "140"),
    (150.0, "150"),
    (160.0, "160"),
];

/// Snapshot column headers written by `save_day_post_Lbol_max`
/// (`stella/res/stella_extras.f90:580-616`).
const DAY_COLUMN_HEADERS: [&str; NCOL + 1] = [
    "",
    "mass of cell (g)",
    "cell center m (g)",
    "cell center R (cm)",
    "cell center v (cm/s)",
    "avg density",
    "radiation pressure",
    "avg temperature",
    "radiation temperature",
    "avg opacity",
    "tau",
    "outer edge m (g)",
    "outer edge r (cm)",
    "h1",
    "he3",
    "he4",
    "c12",
    "n14",
    "o16",
    "ne20",
    "na23",
    "mg24",
    "si28",
    "s32",
    "ar36",
    "ca40",
    "ti44",
    "cr48",
    "cr60",
    "fe52",
    "fe54",
    "fe56",
    "co56",
    "ni56",
    "luminosity",
    "n_bar",
    "n_e",
];

/// In-memory inputs for [`run_stella_extras`] (`stella/res/stella_extras.f90`).
#[derive(Debug, Clone, Copy)]
pub struct StellaExtrasInputs<'a> {
    /// Run prefix (`filestr`, default `"mesa"` in `stella/res/stella_extras.f90:140`).
    pub filestr: &'a str,
    /// Contents of `FeII_5169_eta.dat` (`41 x 117` table).
    pub fe2_eta: &'a str,
    /// Contents of `../modmake/<filestr>.hyd`.
    pub hyd: &'a str,
    /// Contents of `../modmake/<filestr>.abn`.
    pub abn: &'a str,
    /// Contents of `<filestr>.lbol`.
    pub lbol: &'a str,
    /// Contents of `<filestr>.swd`.
    pub swd: &'a str,
    /// Contents of `<filestr>.tt`.
    pub tt: &'a str,
    /// Raw bytes of `<filestr>.res` (may contain `0x00` bytes on step banners).
    pub res: &'a [u8],
}

/// In-memory outputs emitted by [`run_stella_extras`] (34 files for `ccsn_IIp`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StellaExtrasOutputs {
    /// `<filestr>.lbol_lnuc.txt`.
    pub lbol_lnuc_txt: String,
    /// `<filestr>.inner_boundary.txt`.
    pub inner_boundary_txt: String,
    /// `<filestr>.swd.ph`.
    pub swd_ph: String,
    /// `<filestr>.vel_feII`.
    pub vel_fe_ii: String,
    /// `(filename, contents)` for each `<filestr>.day<daystr>_post_Lbol_max.data`.
    pub day_profiles: Vec<(String, String)>,
    /// Lines printed to stdout by `stella_extras`.
    pub stdout_lines: Vec<String>,
}

/// Loaded `.abn` and `.swd`/`.res` arrays passed into [`get1_data`] and
/// [`save_day_post_lbol_max`].
#[derive(Debug, Clone)]
pub struct StellaExtrasModel {
    /// Number of zones (`zone` from `.hyd`).
    pub zone: usize,
    /// Number of `.swd` epochs (`num_models`).
    pub num_models: usize,
    /// Inner boundary mass (`m[0]`, Msun).
    pub mass_ib: f64,
    /// Total mass (`m[zone - 1]`, Msun).
    pub star_mass: f64,
    /// Epoch times (days, length `num_models`).
    pub t: Vec<f64>,
    /// Zone masses (`m`, Msun, length `zone`).
    pub m: Vec<f64>,
    /// Zone mass widths (`dm`, Msun, length `zone`).
    pub dm: Vec<f64>,
    /// Hydrogen mass fraction by zone (length `zone`).
    pub h: Vec<f64>,
    /// Helium mass fraction by zone (length `zone`).
    pub he: Vec<f64>,
    /// Carbon mass fraction by zone (length `zone`).
    pub c: Vec<f64>,
    /// Nitrogen mass fraction by zone (length `zone`).
    pub n: Vec<f64>,
    /// Oxygen mass fraction by zone (length `zone`).
    pub o: Vec<f64>,
    /// Neon mass fraction by zone (length `zone`).
    pub ne: Vec<f64>,
    /// Sodium mass fraction by zone (length `zone`).
    pub na: Vec<f64>,
    /// Magnesium mass fraction by zone (length `zone`).
    pub mg: Vec<f64>,
    /// Aluminum mass fraction by zone (length `zone`).
    pub al: Vec<f64>,
    /// Silicon mass fraction by zone (length `zone`).
    pub si: Vec<f64>,
    /// Sulfur mass fraction by zone (length `zone`).
    pub s: Vec<f64>,
    /// Argon mass fraction by zone (length `zone`).
    pub ar: Vec<f64>,
    /// Calcium mass fraction by zone (length `zone`).
    pub ca: Vec<f64>,
    /// Iron mass fraction by zone (length `zone`).
    pub fe: Vec<f64>,
    /// Nickel mass fraction by zone (length `zone`).
    pub ni: Vec<f64>,
    /// Cell-center radius (cm), indexed `nm * zone + j`.
    pub r: Vec<f64>,
    /// Exterior mass coordinate (Msun), indexed `nm * zone + j`.
    pub xm: Vec<f64>,
    /// Cell velocity (`1e8 cm/s`), indexed `nm * zone + j`.
    pub v: Vec<f64>,
    /// Gas temperature (K), indexed `nm * zone + j`.
    pub temp: Vec<f64>,
    /// Radiation temperature (K), indexed `nm * zone + j`.
    pub tempr: Vec<f64>,
    /// Density (g/cm^3), indexed `nm * zone + j`.
    pub den: Vec<f64>,
    /// Opacity (cm^2/g), indexed `nm * zone + j`.
    pub kap: Vec<f64>,
    /// Optical depth from outer boundary, indexed `nm * zone + j`.
    pub tau: Vec<f64>,
    /// Luminosity (erg/s), indexed `nm * zone + j`.
    pub lum: Vec<f64>,
    /// Mean number density `n_bar` (cm^-3), indexed `nm * zone + j`.
    pub n_bar: Vec<f64>,
    /// Electron number density `n_e` (cm^-3), indexed `nm * zone + j`.
    pub n_e: Vec<f64>,
}

/// Base-10 exponential matching MESA CRMATH `exp10_`
/// (`math/public/math_lib_crmath.f90:164-190`) deterministically across platforms.
#[inline]
#[allow(clippy::float_cmp)]
fn exp10_crmath(x: f64) -> f64 {
    if x.is_finite()
        && x == x.floor()
        && (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&x)
    {
        #[allow(clippy::cast_possible_truncation)]
        let ix = x as i32;
        let steps = ix.unsigned_abs().min(400);
        let mut acc = 1.0_f64;
        for _ in 0..steps {
            acc *= 10.0_f64;
        }
        if ix < 0 {
            1.0_f64 / acc
        } else {
            acc
        }
    } else {
        exp_rd(x * LN10_CRMATH)
    }
}

/// Exact `OBS.TIME=` prefix string constructed in
/// `stella/res/stella_extras.f90:301-316`.
#[must_use]
pub fn format_obs_time_prefix(time: f64) -> String {
    #[allow(clippy::cast_possible_truncation)]
    if time < 0.1 {
        let iday = (time * 1.0e2 + 1.0e-6) as i32;
        format!("  OBS.TIME=        0.0{iday}")
    } else if time < 1.0 {
        let iday = (time * 1.0e1 + 1.0e-6) as i32;
        format!("  OBS.TIME=        0.{iday}")
    } else {
        let iday = (time + 1.0e-6) as i32;
        if iday < 10 {
            format!("  OBS.TIME=        {iday}")
        } else if iday < 100 {
            format!("  OBS.TIME=       {iday}")
        } else {
            format!("  OBS.TIME=      {iday}")
        }
    }
}

/// Five-pass in-place Gauss-Seidel 3-point density smoother matching
/// `stella/res/stella_extras.f90:397-404`.
#[must_use]
pub fn smooth_density_in_place(den: &[f64]) -> Vec<f64> {
    let mut smooth = den.to_vec();
    if smooth.len() < 3 {
        return smooth;
    }
    let last = smooth.len() - 1;
    for _ in 0..5 {
        for k in 1..last {
            smooth[k] = (smooth[k - 1] + smooth[k] + smooth[k + 1]) / 3.0;
        }
    }
    smooth
}

/// Linearly interpolates `log10(L_bol)` on `(time_lbol, log_lbol)`
/// (`stella/res/stella_extras.f90:520-533`).
///
/// Upstream quirk (`#2186`): when `time` falls outside `[time_lbol[0],
/// time_lbol[last])` (including `time < time_lbol[0]`), the loop exits
/// without matching and returns `log_lbol[num_lbol - 1]`.
///
/// # Panics
/// Panics if `time_lbol` is empty or differs in length from `log_lbol`.
#[must_use]
pub fn interp_log_lbol(time: f64, time_lbol: &[f64], log_lbol: &[f64]) -> f64 {
    assert!(!time_lbol.is_empty(), "time_lbol must be non-empty");
    assert_eq!(time_lbol.len(), log_lbol.len());
    let num_lbol = time_lbol.len();
    for k in 0..num_lbol - 1 {
        if time_lbol[k] <= time && time < time_lbol[k + 1] {
            let alfa =
                (time_lbol[k + 1] - time) / (time_lbol[k + 1] - time_lbol[k]);
            let beta = 1.0 - alfa;
            return alfa * log_lbol[k] + beta * log_lbol[k + 1];
        }
    }
    // Upstream fallthrough (`stella/res/stella_extras.f90:532`, #2186).
    log_lbol[num_lbol - 1]
}

/// Packs the 36 snapshot columns for zone index `j` (0-based) and epoch index
/// `nm` (0-based), matching `get1_data` (`stella/res/stella_extras.f90:647-668`).
#[must_use]
pub fn get1_data(
    model: &StellaExtrasModel,
    j: usize,
    nm: usize,
) -> [f64; NCOL] {
    let idx = nm * model.zone + j;
    let (m_edge, r_edge, v_edge) = if j + 1 < model.zone {
        (
            f64::midpoint(model.m[j], model.m[j + 1]) * MSUN,
            f64::midpoint(model.r[idx], model.r[idx + 1]),
            f64::midpoint(model.v[idx], model.v[idx + 1]) * 1.0e8,
        )
    } else {
        (model.m[j] * MSUN, model.r[idx], model.v[idx] * 1.0e8)
    };
    let tempr = model.tempr[idx];
    let rad_p = CRAD * powi_f90(tempr, 4) / 3.0;
    [
        model.dm[j] * MSUN,
        model.m[j] * MSUN,
        model.r[idx],
        v_edge,
        model.den[idx],
        rad_p,
        model.temp[idx],
        tempr,
        model.kap[idx],
        model.tau[idx],
        m_edge,
        r_edge,
        model.h[j],
        0.0,
        model.he[j],
        model.c[j],
        model.n[j],
        model.o[j],
        model.ne[j],
        model.na[j],
        model.mg[j],
        model.si[j],
        model.s[j],
        model.ar[j],
        model.ca[j],
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        model.fe[j],
        0.0,
        model.ni[j],
        model.lum[idx],
        model.n_bar[idx],
        model.n_e[idx],
    ]
}

/// Formats one `<filestr>.day<daystr>_post_Lbol_max.data` profile snapshot
/// matching `save_day_post_Lbol_max` (`stella/res/stella_extras.f90:535-645`).
///
/// Returns `Ok(None)` when `t0 < 0.0`, no bracketing epoch pair `[t(nm),
/// t(nm+1)]` exists, or `alfa` falls outside `[0.0, 1.0]`.
///
/// # Errors
/// Returns [`StellaError::Parse`] if `t1 == t2` (which produces `alfa = NaN`
/// upstream) or if `model.zone == 0`.
pub fn save_day_post_lbol_max(
    filestr: &str,
    model: &StellaExtrasModel,
    day: f64,
    t0: f64,
    daystr: &str,
) -> Result<Option<(String, String)>, StellaError> {
    if t0 < 0.0 {
        return Ok(None);
    }
    if model.zone == 0 {
        return Err(StellaError::Parse(
            "save_day_post_lbol_max requires zone > 0".to_string(),
        ));
    }
    let tnm = day + t0;
    let mut found = None;
    if model.num_models >= 2 {
        for nm in 0..model.num_models - 1 {
            let t1 = model.t[nm];
            let t2 = model.t[nm + 1];
            if t1 <= tnm && tnm <= t2 {
                found = Some((nm, nm + 1, t1, t2));
                break;
            }
        }
    }
    let Some((nm1, nm2, t1, t2)) = found else {
        return Ok(None);
    };
    #[allow(clippy::float_cmp)]
    if t2 == t1 {
        return Err(StellaError::Parse(format!(
            "save_day_post_lbol_max encountered duplicate epoch time {t1} for day {day}"
        )));
    }
    let alfa = (t2 - tnm) / (t2 - t1);
    let beta = 1.0 - alfa;
    if !(0.0..=1.0).contains(&alfa) {
        return Ok(None);
    }

    let fname = format!("{filestr}.day{daystr}_post_Lbol_max.data");
    let mut out = String::with_capacity(380_000);
    let _ = writeln!(
        out,
        "{}{}",
        fmt_a_right("days post max Lbol", 20),
        fmt_f(day, 25, 1, 0)
    );
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let zone_i32 = model.zone as i32;
    let _ =
        writeln!(out, "{}{}", fmt_a_right("zones", 20), fmt_i(zone_i32, 25));
    let _ = writeln!(
        out,
        "{}{}{}",
        fmt_a_right("inner boundary mass", 20),
        fmt_e(model.mass_ib * MSUN, 25, 15, 1),
        fmt_e(model.mass_ib, 25, 15, 1)
    );
    let _ = writeln!(
        out,
        "{}{}{}",
        fmt_a_right("total mass", 20),
        fmt_e(model.star_mass * MSUN, 25, 15, 1),
        fmt_e(model.star_mass, 25, 15, 1)
    );
    out.push('\n');
    for hdr in DAY_COLUMN_HEADERS {
        out.push_str(&fmt_a_right(hdr, 25));
    }
    out.push('\n');
    out.push('\n');

    for j in 0..model.zone {
        let d1 = get1_data(model, j, nm1);
        let d2 = get1_data(model, j, nm2);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let j_i32 = (j + 1) as i32;
        out.push_str(&fmt_i(j_i32, 25));
        for k in 0..NCOL {
            out.push_str(&fmt_e(alfa * d1[k] + beta * d2[k], 25, 15, 1));
        }
        out.push('\n');
    }
    Ok(Some((fname, out)))
}

struct Fe2Table {
    log_rhos: Vec<f64>,
    log_ts: Vec<f64>,
    coeffs: Vec<[f64; 4]>,
    ilinx: bool,
    iliny: bool,
}

fn parse_fe2_eta_table(text: &str) -> Result<Fe2Table, StellaError> {
    let mut log_rhos = vec![0.0_f64; NUM_LOG_RHOS];
    let mut log_ts = vec![0.0_f64; NUM_LOG_TS];
    let mut z = vec![0.0_f64; NUM_LOG_RHOS * NUM_LOG_TS];
    let mut tokens = text.split_ascii_whitespace();
    for j in 0..NUM_LOG_RHOS {
        for i in 0..NUM_LOG_TS {
            let density = parse_next_f64(
                &mut tokens,
                "FeII_5169_eta.dat",
                j * NUM_LOG_TS + i + 1,
                "density",
            )?;
            let temperature = parse_next_f64(
                &mut tokens,
                "FeII_5169_eta.dat",
                j * NUM_LOG_TS + i + 1,
                "temperature",
            )?;
            let eta = parse_next_f64(
                &mut tokens,
                "FeII_5169_eta.dat",
                j * NUM_LOG_TS + i + 1,
                "eta",
            )?;
            let log_rho = log10_rz(density);
            log_rhos[j] = log_rho;
            let log_t = log10_rz(temperature);
            if j == 0 {
                log_ts[i] = log_t;
            } else if (log_t - log_ts[i]).abs() > 0.0 {
                return Err(StellaError::Parse(format!(
                    "FeII_5169_eta.dat inconsistent T at (j={}, i={}): {temperature}",
                    j + 1,
                    i + 1
                )));
            }
            z[j * NUM_LOG_TS + i] = eta;
        }
    }
    let bcxmin = vec![0.0_f64; NUM_LOG_TS];
    let bcxmax = vec![0.0_f64; NUM_LOG_TS];
    let bcymin = vec![0.0_f64; NUM_LOG_RHOS];
    let bcymax = vec![0.0_f64; NUM_LOG_RHOS];
    let (coeffs, ilinx, iliny) = interp_mkbicub_db(
        &log_rhos,
        &log_ts,
        &z,
        BicubicBc::NotAKnot,
        &bcxmin,
        BicubicBc::NotAKnot,
        &bcxmax,
        BicubicBc::NotAKnot,
        &bcymin,
        BicubicBc::NotAKnot,
        &bcymax,
    )
    .map_err(|e| StellaError::Parse(format!("interp_mkbicub_db error: {e}")))?;
    Ok(Fe2Table {
        log_rhos,
        log_ts,
        coeffs,
        ilinx,
        iliny,
    })
}

fn parse_hyd_zone(text: &str) -> Result<usize, StellaError> {
    let mut tokens = text.split_ascii_whitespace();
    let _dum = parse_next_f64(&mut tokens, ".hyd", 1, "dum")?;
    let zone = parse_next_i32(&mut tokens, ".hyd", 1, "zone")?;
    let _m_center = parse_next_f64(&mut tokens, ".hyd", 1, "m_center")?;
    let _r_center = parse_next_f64(&mut tokens, ".hyd", 1, "r_center")?;
    usize::try_from(zone)
        .ok()
        .filter(|&z| z >= 2)
        .ok_or_else(|| StellaError::Parse(format!("invalid .hyd zone {zone}")))
}

fn parse_lbol_table(
    text: &str,
) -> Result<(Vec<f64>, Vec<f64>, f64), StellaError> {
    let mut lines = text.lines();
    let _header = lines
        .next()
        .ok_or_else(|| StellaError::Parse("empty .lbol input".to_string()))?;
    let mut time_lbol = Vec::new();
    let mut log_lbol = Vec::new();
    let mut t0 = -99.0_f64;
    let mut log_lbol_max = -99.0_f64;
    for (idx, line) in lines.take(MAX_LBOL).enumerate() {
        let mut tokens = line.split_ascii_whitespace();
        let Some(t_tok) = tokens.next() else {
            continue;
        };
        let t_val = parse_f64_tok(t_tok, ".lbol", idx + 2, "time")?;
        let _skip = parse_next_f64(&mut tokens, ".lbol", idx + 2, "skip")?;
        let logl_val = parse_next_f64(&mut tokens, ".lbol", idx + 2, "logL")?;
        if t_val < 0.0 {
            continue;
        }
        // Upstream off-by-one dedup check (`stella/res/stella_extras.f90:159`, #2188):
        // `num_lbol > 1` skips comparing entry #2 against entry #1.
        if time_lbol.len() > 1 && t_val <= time_lbol[time_lbol.len() - 1] {
            continue;
        }
        time_lbol.push(t_val);
        log_lbol.push(logl_val);
        if logl_val > log_lbol_max {
            log_lbol_max = logl_val;
            t0 = t_val;
        }
    }
    if time_lbol.is_empty() {
        return Err(StellaError::Parse(
            ".lbol contains no non-negative time entries".to_string(),
        ));
    }
    Ok((time_lbol, log_lbol, t0))
}

fn count_swd_models(text: &str, zone: usize) -> usize {
    let mut lines = text.lines();
    let mut num_models = 0usize;
    for _ in 0..MAX_SWD_MODELS {
        let mut full_block = true;
        for _ in 0..zone {
            let Some(line) = lines.next() else {
                full_block = false;
                break;
            };
            if line.split_ascii_whitespace().next().is_none() {
                full_block = false;
                break;
            }
        }
        if !full_block {
            break;
        }
        num_models += 1;
    }
    num_models
}

fn build_lbol_lnuc_txt(
    tt_text: &str,
    time_lbol: &[f64],
    log_lbol: &[f64],
    t0: f64,
) -> Result<String, StellaError> {
    let mut out = String::new();
    let mut lines = tt_text.lines().enumerate();
    let mut scanned = 0usize;
    while scanned < MAX_TT_HEADER_LINES {
        let Some((line_idx, line)) = lines.next() else {
            break;
        };
        scanned += 1;
        if line.trim_end().len() < 7 || !line.starts_with("  time") {
            continue;
        }
        let _ = writeln!(
            out,
            "{}{}{}",
            fmt_a_right("days post max Lbol", 19),
            fmt_a_right("log_Lbol (erg/s)", 19),
            fmt_a_right("log_Lnuc (erg/s)", 19),
        );
        for _ in 0..MAX_TT_DATA_LINES {
            let Some((row_idx, row)) = lines.next() else {
                return Ok(out);
            };
            let mut tokens = row.split_ascii_whitespace();
            let Some(t_tok) = tokens.next() else {
                return Ok(out);
            };
            let time = parse_f64_tok(t_tok, ".tt", row_idx + 1, "time")?;
            let gdepos =
                nth_f64(&mut tokens, 12, ".tt", row_idx + 1, "gdepos")?;
            if time < t0 - 0.2 {
                continue;
            }
            let dum = interp_log_lbol(time, time_lbol, log_lbol);
            let _ = writeln!(
                out,
                "{} {} {}",
                fmt_e(time - t0, 18, 6, 1),
                fmt_e(dum, 18, 6, 1),
                fmt_e(log10_rz(gdepos * 1.0e50), 18, 6, 1),
            );
        }
        let _ = line_idx;
        break;
    }
    Ok(out)
}

#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn load_model(
    hyd_text: &str,
    abn_text: &str,
    swd_text: &str,
    res_bytes: &[u8],
) -> Result<StellaExtrasModel, StellaError> {
    let zone = parse_hyd_zone(hyd_text)?;
    let num_models = count_swd_models(swd_text, zone);
    if num_models == 0 {
        return Err(StellaError::Parse(
            ".swd contains zero full model blocks".to_string(),
        ));
    }

    let mut m = Vec::with_capacity(zone);
    let mut dm = Vec::with_capacity(zone);
    let mut h = Vec::with_capacity(zone);
    let mut he = Vec::with_capacity(zone);
    let mut c = Vec::with_capacity(zone);
    let mut n = Vec::with_capacity(zone);
    let mut o = Vec::with_capacity(zone);
    let mut ne = Vec::with_capacity(zone);
    let mut na = Vec::with_capacity(zone);
    let mut mg = Vec::with_capacity(zone);
    let mut al = Vec::with_capacity(zone);
    let mut si = Vec::with_capacity(zone);
    let mut s = Vec::with_capacity(zone);
    let mut ar = Vec::with_capacity(zone);
    let mut ca = Vec::with_capacity(zone);
    let mut fe = Vec::with_capacity(zone);
    let mut ni = Vec::with_capacity(zone);

    let mut abn_lines = abn_text.lines().enumerate();
    for j in 0..zone {
        let (line_idx, line) = abn_lines.next().ok_or_else(|| {
            StellaError::Parse(format!(
                ".abn ended early at zone {} of {zone}",
                j + 1
            ))
        })?;
        let mut tokens = line.split_ascii_whitespace();
        let idum = parse_next_i32(&mut tokens, ".abn", line_idx + 1, "idum")?;
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let expected_j = (j + 1) as i32;
        if idum != expected_j {
            return Err(StellaError::Parse(format!(
                "error in abn: idum /= j ({idum} /= {expected_j})"
            )));
        }
        m.push(parse_next_f64(&mut tokens, ".abn", line_idx + 1, "m")?);
        dm.push(parse_next_f64(&mut tokens, ".abn", line_idx + 1, "dm")?);
        let _dum = parse_next_f64(&mut tokens, ".abn", line_idx + 1, "dum")?;
        h.push(parse_next_f64(&mut tokens, ".abn", line_idx + 1, "h")?);
        he.push(parse_next_f64(&mut tokens, ".abn", line_idx + 1, "he")?);
        c.push(parse_next_f64(&mut tokens, ".abn", line_idx + 1, "c")?);
        n.push(parse_next_f64(&mut tokens, ".abn", line_idx + 1, "n")?);
        o.push(parse_next_f64(&mut tokens, ".abn", line_idx + 1, "o")?);
        ne.push(parse_next_f64(&mut tokens, ".abn", line_idx + 1, "ne")?);
        na.push(parse_next_f64(&mut tokens, ".abn", line_idx + 1, "na")?);
        mg.push(parse_next_f64(&mut tokens, ".abn", line_idx + 1, "mg")?);
        al.push(parse_next_f64(&mut tokens, ".abn", line_idx + 1, "al")?);
        si.push(parse_next_f64(&mut tokens, ".abn", line_idx + 1, "si")?);
        s.push(parse_next_f64(&mut tokens, ".abn", line_idx + 1, "s")?);
        ar.push(parse_next_f64(&mut tokens, ".abn", line_idx + 1, "ar")?);
        ca.push(parse_next_f64(&mut tokens, ".abn", line_idx + 1, "ca")?);
        fe.push(parse_next_f64(&mut tokens, ".abn", line_idx + 1, "fe")?);
        let _dum2 = parse_next_f64(&mut tokens, ".abn", line_idx + 1, "dum2")?;
        ni.push(parse_next_f64(&mut tokens, ".abn", line_idx + 1, "ni")?);
    }

    let star_mass = m[zone - 1];
    let mass_ib = m[0];
    let total = zone * num_models;
    let mut t = vec![0.0_f64; num_models];
    let mut r = vec![0.0_f64; total];
    let mut xm = vec![0.0_f64; total];
    let mut v = vec![0.0_f64; total];
    let mut temp = vec![0.0_f64; total];
    let mut tempr = vec![0.0_f64; total];
    let mut den = vec![0.0_f64; total];
    let mut kap = vec![0.0_f64; total];
    let tau = vec![0.0_f64; total];
    let mut lum = vec![0.0_f64; total];
    let mut n_bar = vec![0.0_f64; total];
    let mut n_e = vec![0.0_f64; total];

    let mut swd_lines = swd_text.lines().enumerate();
    // Split raw `.res` bytes on `b'\n'` so embedded `0x00` bytes on `====> STEP:`
    // banner lines never trigger UTF-8 decoding failures.
    let mut res_lines = res_bytes.split(|&b| b == b'\n').enumerate();

    for (nm, t_slot) in t.iter_mut().enumerate() {
        let base = nm * zone;
        for j in 0..zone {
            let (line_idx, line) = swd_lines.next().ok_or_else(|| {
                StellaError::Parse(format!(
                    ".swd ended early at model {}, zone {}",
                    nm + 1,
                    j + 1
                ))
            })?;
            let mut tokens = line.split_ascii_whitespace();
            *t_slot = parse_next_f64(&mut tokens, ".swd", line_idx + 1, "t")?;
            let idum =
                parse_next_i32(&mut tokens, ".swd", line_idx + 1, "idum")?;
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_possible_wrap
            )]
            let expected_j = (j + 1) as i32;
            if idum != expected_j {
                return Err(StellaError::Parse(format!(
                    "error in swd: idum /= j ({idum} /= {expected_j})"
                )));
            }
            let idx = base + j;
            let xm_log =
                parse_next_f64(&mut tokens, ".swd", line_idx + 1, "xm")?;
            let r_log = parse_next_f64(&mut tokens, ".swd", line_idx + 1, "r")?;
            v[idx] = parse_next_f64(&mut tokens, ".swd", line_idx + 1, "v")?;
            let temp_log =
                parse_next_f64(&mut tokens, ".swd", line_idx + 1, "temp")?;
            let tempr_log =
                parse_next_f64(&mut tokens, ".swd", line_idx + 1, "tempr")?;
            let den_log =
                parse_next_f64(&mut tokens, ".swd", line_idx + 1, "den")?;
            kap[idx] = nth_f64(&mut tokens, 4, ".swd", line_idx + 1, "kap")?;

            xm[idx] = pow(10.0, xm_log);
            r[idx] = pow(10.0, r_log);
            let t_phys = pow(10.0, temp_log);
            temp[idx] = t_phys;
            tempr[idx] = if tempr_log < 1.0e-6 {
                t_phys
            } else {
                pow(10.0, tempr_log)
            };
            den[idx] = pow(10.0, den_log) * 1.0e-6;
        }

        let test_str = format_obs_time_prefix(*t_slot);
        let needle = test_str.as_bytes();
        let mut matched = false;
        for _ in 0..MAX_RES_SCAN_LINES {
            let Some((_, raw_line)) = res_lines.next() else {
                break;
            };
            let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
            if !line.starts_with(needle) {
                continue;
            }
            // Skip column header line (`stella/res/stella_extras.f90:324`).
            let _ = res_lines.next().ok_or_else(|| {
                StellaError::Parse(format!(
                    ".res ended after '{test_str}' before header line"
                ))
            })?;
            for j in 0..zone {
                let (res_idx, z_raw) = res_lines.next().ok_or_else(|| {
                    StellaError::Parse(format!(
                        ".res ended early in block '{test_str}' at zone {}",
                        j + 1
                    ))
                })?;
                let z_trimmed = z_raw.strip_suffix(b"\r").unwrap_or(z_raw);
                // Blank cols 1..4 so `400-2.15E-06` splits cleanly (`:328`).
                let slice = if z_trimmed.len() >= 4 {
                    &z_trimmed[4..]
                } else {
                    b""
                };
                let z_str = std::str::from_utf8(slice).map_err(|e| {
                    StellaError::Parse(format!(
                        "non-UTF-8 zone row in .res line {}: {e}",
                        res_idx + 1
                    ))
                })?;
                let mut tokens = z_str.split_ascii_whitespace();
                let idx = base + j;
                lum[idx] =
                    nth_f64(&mut tokens, 11, ".res", res_idx + 1, "lum")?;
                let _dum =
                    parse_next_f64(&mut tokens, ".res", res_idx + 1, "cappa")?;
                let _idum =
                    parse_next_i32(&mut tokens, ".res", res_idx + 1, "idum")?;
                n_bar[idx] =
                    parse_next_f64(&mut tokens, ".res", res_idx + 1, "n_bar")?;
                n_e[idx] =
                    parse_next_f64(&mut tokens, ".res", res_idx + 1, "n_e")?;
            }
            matched = true;
            break;
        }
        if !matched {
            return Err(StellaError::Parse(format!(
                ".res did not contain matching header '{test_str}' for model {}",
                nm + 1
            )));
        }
    }

    Ok(StellaExtrasModel {
        zone,
        num_models,
        mass_ib,
        star_mass,
        t,
        m,
        dm,
        h,
        he,
        c,
        n,
        o,
        ne,
        na,
        mg,
        al,
        si,
        s,
        ar,
        ca,
        fe,
        ni,
        r,
        xm,
        v,
        temp,
        tempr,
        den,
        kap,
        tau,
        lum,
        n_bar,
        n_e,
    })
}

/// Runs the `stella/res/stella_extras.f90` post-processor in memory.
///
/// Reproduces all four ruled upstream quirks verbatim:
/// - `#2186`: `interp_log_lbol` returns `log_lbol[num_lbol - 1]` when
///   `time < time_lbol[0]`.
/// - `#2187`: `vel_feII` extrapolates on `k == 2` when `tau_sob` never crosses
///   a threshold and `k_phot == 0`.
/// - `#2188`: `.lbol` dedup uses `num_lbol > 1` rather than `num_lbol >= 1`.
/// - `#2189`: `v_sob_{lo,med}_tau == 0.0` acts as the unset sentinel.
///
/// # Errors
/// Returns [`StellaError::Parse`] on malformed inputs, `idum /= j` mismatches,
/// missing `OBS.TIME=` blocks, or `interp_mkbicub_db` / `interp_evbicub_db`
/// failures (including `#1410` interior-knot `UndefinedUpstream` errors).
#[allow(clippy::too_many_lines)]
pub fn run_stella_extras(
    inputs: &StellaExtrasInputs<'_>,
) -> Result<StellaExtrasOutputs, StellaError> {
    let filestr = if inputs.filestr.is_empty() {
        "mesa"
    } else {
        inputs.filestr
    };
    let table = parse_fe2_eta_table(inputs.fe2_eta)?;
    let (time_lbol, log_lbol, t0) = parse_lbol_table(inputs.lbol)?;
    let lbol_lnuc_txt =
        build_lbol_lnuc_txt(inputs.tt, &time_lbol, &log_lbol, t0)?;
    let mut model = load_model(inputs.hyd, inputs.abn, inputs.swd, inputs.res)?;

    let stdout_lines = vec![
        format!("read {filestr}.hyd"),
        format!("read {filestr}.lbol"),
        format!("read {filestr}.tt"),
        format!("read {filestr}.abn"),
        format!("read {filestr}.swd"),
    ];

    let mut swd_ph = String::new();
    swd_ph.push_str(
        "# photosphere.  mag columns are synthetic color magnitudes from \
         mesa/colors.  see mesa.tt for stella color magnitudes from multiband \
         rad-hydro.\n",
    );
    swd_ph.push_str(&fmt_a_right("k", 4));
    for hdr in [
        "t post max Lbol",
        "radius(cm)",
        "v(km/s)",
        "mass(Msun)",
        "logT",
        "rho",
        "kap",
        "h",
        "he",
        "o",
        "fe",
        "tau_IB",
        "Lbol",
    ] {
        swd_ph.push_str(&fmt_a_right(hdr, 18));
        swd_ph.push(' ');
    }
    debug_assert_eq!(N_COLORS_COLS, 0);
    swd_ph.push_str(&fmt_a_right("T_rad", 18));
    swd_ph.push('\n');

    let mut vel_fe_ii = String::new();
    let _ = writeln!(
        vel_fe_ii,
        "# v where tau Sob for FeII 5169 is (low,medium,high) {}{}{}",
        fmt_f(TAU_SOB_LO, 8, 3, 0),
        fmt_f(TAU_SOB_MED, 8, 3, 0),
        fmt_f(TAU_SOB_HI, 8, 3, 0),
    );
    vel_fe_ii.push_str("     ");
    let vel_headers = [
        "t post max Lbol",
        "v_tau_lo",
        "v_tau_med",
        "v_tau_hi",
        "rho",
        "T",
        "eta",
        "m_tau_lo",
        "r_tau_lo",
        "m_tau_med",
        "r_tau_med",
        "m_tau_hi",
        "r_tau_hi",
    ];
    for (idx, hdr) in vel_headers.iter().enumerate() {
        vel_fe_ii.push_str(&fmt_a_right(hdr, 18));
        if idx + 1 < vel_headers.len() {
            vel_fe_ii.push(' ');
        }
    }
    vel_fe_ii.push('\n');

    let mut inner_boundary_txt = String::new();
    for hdr in ["t-t0", "tau", "rho", "T", "r", "v"] {
        inner_boundary_txt.push_str(&fmt_a_right(hdr, 13));
    }
    inner_boundary_txt.push('\n');

    let zone = model.zone;
    let sob_prefactor = PI * QE * QE / (ME * CLIGHT);
    let rho_lo = table.log_rhos[0];
    let rho_hi = table.log_rhos[NUM_LOG_RHOS - 1];
    let t_lo = table.log_ts[0];
    let t_hi = table.log_ts[NUM_LOG_TS - 1];

    for nm in 0..model.num_models {
        let base = nm * zone;
        let time = model.t[nm];

        let mut sum_tau = 0.0_f64;
        model.tau[base + zone - 1] = sum_tau;
        for j in (1..zone).rev() {
            let idx = base + j;
            sum_tau += model.kap[idx]
                * model.den[idx]
                * (model.r[idx] - model.r[idx - 1]);
            model.tau[idx - 1] = sum_tau;
        }

        let _ = writeln!(
            inner_boundary_txt,
            "{}{}{}{}{}{}",
            fmt_d(time - t0, 13, 4, 1),
            fmt_d(model.tau[base], 13, 4, 1),
            fmt_d(model.den[base], 13, 4, 1),
            fmt_d(model.temp[base], 13, 4, 1),
            fmt_d(model.r[base], 13, 4, 1),
            fmt_d(model.v[base], 13, 4, 1),
        );

        let mut k_phot: i32 = 0;
        if sum_tau >= 1.0 + TAUPH {
            for j in (1..zone).rev() {
                let idx = base + j;
                if model.tau[idx - 1] >= TAUPH {
                    #[allow(
                        clippy::cast_possible_truncation,
                        clippy::cast_possible_wrap
                    )]
                    {
                        k_phot = (j + 1) as i32;
                    }
                    let beta = (TAUPH - model.tau[idx])
                        / (model.tau[idx - 1] - model.tau[idx]);
                    let alfa = 1.0 - beta;
                    let dum = interp_log_lbol(time, &time_lbol, &log_lbol);
                    let lbol = exp10_crmath(dum);
                    let rphot = alfa * model.r[idx] + beta * model.r[idx - 1];
                    let mphot = model.star_mass
                        - (alfa * model.xm[idx] + beta * model.xm[idx - 1]);
                    let log_g = log10_rz(
                        STANDARD_CGRAV * mphot * MSUN / (rphot * rphot),
                    );
                    let log_t = log10_rz(
                        alfa * model.temp[idx] + beta * model.temp[idx - 1],
                    );
                    let xsurf = alfa * model.h[j] + beta * model.h[j - 1];
                    let ysurf = alfa * model.he[j] + beta * model.he[j - 1];
                    let zsurf = (1.0 - (xsurf + ysurf)).clamp(1.0e-99, 1.0);
                    let z_div_x = zsurf / xsurf.max(1.0e-99);
                    let fe_h = log10_rz(z_div_x / Z_DIV_X_SOLAR);
                    let _ = (log_g, fe_h);
                    let v_phot =
                        (alfa * model.v[idx] + beta * model.v[idx - 1]) * 1.0e3;
                    let den_phot =
                        alfa * model.den[idx] + beta * model.den[idx - 1];
                    let kap_phot =
                        alfa * model.kap[idx] + beta * model.kap[idx - 1];
                    let o_phot = alfa * model.o[j] + beta * model.o[j - 1];
                    let fe_phot = alfa * model.fe[j] + beta * model.fe[j - 1];
                    let tr_phot =
                        alfa * model.tempr[idx] + beta * model.tempr[idx - 1];
                    let _ = writeln!(
                        swd_ph,
                        "{}{} {} {} {} {} {} {} {} {} {} {} {} {} {}",
                        fmt_i(k_phot, 5),
                        fmt_e(time - t0, 18, 6, 1),
                        fmt_e(rphot, 18, 6, 1),
                        fmt_e(v_phot, 18, 6, 1),
                        fmt_e(mphot, 18, 6, 1),
                        fmt_e(log_t, 18, 6, 1),
                        fmt_e(den_phot, 18, 6, 1),
                        fmt_e(kap_phot, 18, 6, 1),
                        fmt_e(xsurf, 18, 6, 1),
                        fmt_e(ysurf, 18, 6, 1),
                        fmt_e(o_phot, 18, 6, 1),
                        fmt_e(fe_phot, 18, 6, 1),
                        fmt_e(sum_tau, 18, 6, 1),
                        fmt_e(lbol, 18, 6, 1),
                        fmt_e(tr_phot, 18, 6, 1),
                    );
                    break;
                }
            }
        }

        let smooth = smooth_density_in_place(&model.den[base..base + zone]);
        let mut tau_sob_prev = 0.0_f64;
        let mut v_sob_lo_tau = 0.0_f64;
        let mut m_sob_lo_tau = 0.0_f64;
        let mut r_sob_lo_tau = 0.0_f64;
        let mut v_sob_med_tau = 0.0_f64;
        let mut m_sob_med_tau = 0.0_f64;
        let mut r_sob_med_tau = 0.0_f64;

        for k in (1..zone - 1).rev() {
            let idx = base + k;
            let density = smooth[k];
            let n_fe = density * AVO * model.fe[k] / A_FE56;
            if !n_fe.is_finite() {
                return Err(StellaError::Parse(format!(
                    "non-finite n_Fe at model {}, zone {}",
                    nm + 1,
                    k + 1
                )));
            }
            let log_rho = log10_rz(density).clamp(rho_lo, rho_hi);
            let log_t = log10_rz(model.temp[idx]).clamp(t_lo, t_hi);
            let ev = interp_evbicub_db(
                log_rho,
                log_t,
                &table.log_rhos,
                &table.log_ts,
                table.ilinx,
                table.iliny,
                &table.coeffs,
            )
            .map_err(|e| {
                StellaError::Parse(format!(
                    "interp_evbicub_db failed at (nm={}, k={}, logRho={log_rho}, logT={log_t}): {e}",
                    nm + 1,
                    k + 1
                ))
            })?;
            let eta = ev.f;
            if !eta.is_finite() {
                return Err(StellaError::Parse(format!(
                    "non-finite eta at model {}, zone {}",
                    nm + 1,
                    k + 1
                )));
            }
            let time_sec = time * SECDAY;
            let tau_sob =
                sob_prefactor * n_fe * eta * F_OSC * time_sec * LAMBDA0;

            // Upstream numeric-zero sentinel (`stella/res/stella_extras.f90:438,446`, #2189)
            // and `k == 2` extrapolation (`#2187`).
            #[allow(clippy::float_cmp)]
            if (tau_sob > TAU_SOB_LO || k == 1) && v_sob_lo_tau == 0.0 {
                let alfa =
                    (TAU_SOB_LO - tau_sob_prev) / (tau_sob - tau_sob_prev);
                let beta = 1.0 - alfa;
                v_sob_lo_tau = alfa * model.v[idx] + beta * model.v[idx + 1];
                m_sob_lo_tau = model.star_mass
                    - (alfa * model.xm[idx] + beta * model.xm[idx + 1]);
                r_sob_lo_tau = alfa * model.r[idx] + beta * model.r[idx + 1];
            }
            #[allow(clippy::float_cmp)]
            if (tau_sob > TAU_SOB_MED || k == 1) && v_sob_med_tau == 0.0 {
                let alfa =
                    (TAU_SOB_MED - tau_sob_prev) / (tau_sob - tau_sob_prev);
                let beta = 1.0 - alfa;
                v_sob_med_tau = alfa * model.v[idx] + beta * model.v[idx + 1];
                m_sob_med_tau = model.star_mass
                    - (alfa * model.xm[idx] + beta * model.xm[idx + 1]);
                r_sob_med_tau = alfa * model.r[idx] + beta * model.r[idx + 1];
            }
            if tau_sob > TAU_SOB_HI || k == 1 {
                let alfa =
                    (TAU_SOB_HI - tau_sob_prev) / (tau_sob - tau_sob_prev);
                let beta = 1.0 - alfa;
                let v_sob_hi_tau =
                    alfa * model.v[idx] + beta * model.v[idx + 1];
                let m_sob_hi_tau = model.star_mass
                    - (alfa * model.xm[idx] + beta * model.xm[idx + 1]);
                let r_sob_hi_tau =
                    alfa * model.r[idx] + beta * model.r[idx + 1];
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_possible_wrap
                )]
                let k_1 = (k + 1) as i32;
                if k_1 > k_phot - 10 {
                    let _ = writeln!(
                        vel_fe_ii,
                        "{}{} {} {} {} {} {} {} {} {} {} {} {} {}",
                        fmt_i(k_1, 5),
                        fmt_e(time - t0, 18, 4, 1),
                        fmt_e(v_sob_lo_tau * 1.0e3, 18, 4, 1),
                        fmt_e(v_sob_med_tau * 1.0e3, 18, 4, 1),
                        fmt_e(v_sob_hi_tau * 1.0e3, 18, 4, 1),
                        fmt_e(pow(10.0, log_rho), 18, 4, 1),
                        fmt_e(pow(10.0, log_t), 18, 4, 1),
                        fmt_e(eta, 18, 4, 1),
                        fmt_e(m_sob_lo_tau, 18, 4, 1),
                        fmt_e(r_sob_lo_tau, 18, 4, 1),
                        fmt_e(m_sob_med_tau, 18, 4, 1),
                        fmt_e(r_sob_med_tau, 18, 4, 1),
                        fmt_e(m_sob_hi_tau, 18, 4, 1),
                        fmt_e(r_sob_hi_tau, 18, 4, 1),
                    );
                }
                break;
            }
            tau_sob_prev = tau_sob;
        }
    }

    let mut day_profiles = Vec::with_capacity(DAY_POST_LBOL_MAX_SPECS.len());
    let mut final_stdout = stdout_lines;
    for (day, daystr) in DAY_POST_LBOL_MAX_SPECS {
        if let Some((fname, contents)) =
            save_day_post_lbol_max(filestr, &model, day, t0, daystr)?
        {
            final_stdout.push(format!("write {fname}"));
            day_profiles.push((fname, contents));
        }
    }
    final_stdout.push(format!("write {filestr}.swd.ph"));
    final_stdout.push(format!("write {filestr}.vel_feII"));
    final_stdout.push(format!("write {filestr}.lbol_lnuc.txt"));
    final_stdout.push(format!("write {filestr}.inner_boundary.txt"));
    final_stdout.push("done".to_string());

    Ok(StellaExtrasOutputs {
        lbol_lnuc_txt,
        inner_boundary_txt,
        swd_ph,
        vel_fe_ii,
        day_profiles,
        stdout_lines: final_stdout,
    })
}

fn parse_f64_tok(
    tok: &str,
    label: &str,
    line: usize,
    field: &str,
) -> Result<f64, StellaError> {
    let norm = if tok.contains(['D', 'd']) {
        tok.replace(['D', 'd'], "E")
    } else {
        tok.to_string()
    };
    norm.parse::<f64>().map_err(|e| {
        StellaError::Parse(format!(
            "{label} line {line} bad {field} '{tok}': {e}"
        ))
    })
}

fn parse_next_f64<'a>(
    tokens: &mut impl Iterator<Item = &'a str>,
    label: &str,
    line: usize,
    field: &str,
) -> Result<f64, StellaError> {
    let tok = tokens.next().ok_or_else(|| {
        StellaError::Parse(format!("{label} line {line} missing {field}"))
    })?;
    parse_f64_tok(tok, label, line, field)
}

fn nth_f64<'a>(
    tokens: &mut impl Iterator<Item = &'a str>,
    skip: usize,
    label: &str,
    line: usize,
    field: &str,
) -> Result<f64, StellaError> {
    for _ in 0..skip {
        if tokens.next().is_none() {
            return Err(StellaError::Parse(format!(
                "{label} line {line} too short before {field}"
            )));
        }
    }
    parse_next_f64(tokens, label, line, field)
}

fn parse_next_i32<'a>(
    tokens: &mut impl Iterator<Item = &'a str>,
    label: &str,
    line: usize,
    field: &str,
) -> Result<i32, StellaError> {
    let tok = tokens.next().ok_or_else(|| {
        StellaError::Parse(format!("{label} line {line} missing {field}"))
    })?;
    tok.parse::<i32>().map_err(|e| {
        StellaError::Parse(format!(
            "{label} line {line} bad {field} '{tok}': {e}"
        ))
    })
}
