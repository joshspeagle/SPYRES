// SPDX-License-Identifier: GPL-3.0-or-later
//! Parser and preset rules for `redistrb.c.pruned.in` (`srdist.c.d.f:93-348`).

use std::fs;
use std::path::Path;

use crate::error::AdiplsError;

use super::lexer::{apply_f64, apply_i32, read_list_items};

/// Complete parsed configuration from `redistrb.c.pruned.in` matching
/// `srdist` (`adipls/adipack.c/adiajobs/sr/srdist.c.d.f:93-348`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RedistrbInput {
    /// Target mesh point count (`nn`, default `601`; e.g., `2001` or `2201`).
    pub nn: i32,
    /// Congruent mesh flag (`icnmsh`, default `0`).
    pub icnmsh: i32,
    /// Redistribution preset selector (`icase`, default `0`).
    pub icase: i32,
    /// Convective envelope boundary mesh flag (`icvzbn`, default `0`).
    pub icvzbn: i32,
    /// Gaussian running-mean smoothing width (`nsmth`, set to `9` when
    /// `icase >= 20`).
    pub nsmth: i32,
    /// Discontinuity point count / fraction (`xdisc`, default `0.0`).
    pub xdisc: f64,
    /// Discontinuity distribution width in $\ln x$ (`dlxdsc`).
    pub dlxdsc: f64,
    /// Minimum $d\log\rho / d\log P$ for discontinuity (`dlgrmx`, default `10.0`).
    pub dlgrmx: f64,
    /// Amplitude at base of convection zone (`cacvzb`, default `0.0`).
    pub cacvzb: f64,
    /// Resolved non-negative g-mode mesh weight (`cg`).
    pub cg: f64,
    /// Resolved p-mode minimum resolution test flag (`itstcg`, `1` if input `cg < 0`).
    pub itstcg: i32,
    /// Constant mesh term weight (`cx`).
    pub cx: f64,
    /// Near-surface mesh weight (`ca`).
    pub ca: f64,
    /// `A_4` term weight (`cdgr`).
    pub cdgr: f64,
    /// `Delta A_4` term weight (`cddgr`).
    pub cddgr: f64,
    /// Interior `A` gradient weight (`cdg`).
    pub cdg: f64,
    /// Surface polytrope cutoff (`alphsf`).
    pub alphsf: f64,
    /// Core `A_4 / x^2` offset weight (`adda4`).
    pub adda4: f64,
    /// Minimum `A_4` in convective core (`accrmn`).
    pub accrmn: f64,
    /// Printed mesh output stride (`nout`).
    pub nout: i32,
    /// Innermost non-zero point control (`cn`).
    pub cn: f64,
    /// Reset `U` at innermost non-zero point (`irsu`).
    pub irsu: i32,
    /// Replacement `U` value when `irsu > 0` (`unew`).
    pub unew: f64,
    /// Reset `A_4` near center flag (`iresa4`, e.g., `0` or `10`).
    pub iresa4: i32,
    /// Model count (`nmodel`).
    pub nmodel: i32,
    /// Starting model index (`kmodel`).
    pub kmodel: i32,
    /// Conversion check flag (`itsaml`).
    pub itsaml: i32,
    /// Old expansion flag (`ioldex`).
    pub ioldex: i32,
    /// Input model unit (`idsin`).
    pub idsin: i32,
    /// Output model unit (`idsout`).
    pub idsout: i32,
    /// Signed discontinuity point count (`ndisc`, `srdist.c.d.f:276-281`).
    pub ndisc: i32,
    /// Unsigned discontinuity point count (`ndisca`, `srdist.c.d.f:335-347`).
    pub ndisca: i32,
    /// Whether a statement has set `ndisc` (`icase >= 20` in this or an
    /// earlier parameter input of the same process, `srdist.c.d.f:274-281`).
    pub ndisc_set: bool,
}

impl Default for RedistrbInput {
    fn default() -> Self {
        Self {
            nn: 601,
            icnmsh: 0,
            icase: 0,
            icvzbn: 0,
            nsmth: 0,
            xdisc: 0.0_f64,
            dlxdsc: f64::from(1.0e-3_f32),
            dlgrmx: 10.0_f64,
            cacvzb: 0.0_f64,
            cg: 1.0_f64,
            itstcg: 0,
            cx: f64::from(40.0_f32),
            ca: f64::from(0.01_f32),
            cdgr: 0.0_f64,
            cddgr: 0.0_f64,
            cdg: 0.0_f64,
            alphsf: 0.0_f64,
            adda4: 0.0_f64,
            accrmn: 0.0_f64,
            nout: 100,
            cn: 2.0_f64,
            irsu: 0,
            unew: 3.0_f64,
            iresa4: 0,
            nmodel: 0,
            kmodel: 0,
            itsaml: 0,
            ioldex: 0,
            idsin: 2,
            idsout: 3,
            ndisc: 0,
            ndisca: 0,
            ndisc_set: false,
        }
    }
}

/// Parse a `redistrb.c.pruned.in` file from disk.
///
/// # Errors
/// Returns [`AdiplsError::Io`] on read failure or [`AdiplsError::Parse`] on
/// malformed contents.
pub fn parse_redistrb_pruned_file(
    path: &Path,
) -> Result<RedistrbInput, AdiplsError> {
    let text = fs::read_to_string(path).map_err(|e| AdiplsError::Io {
        path: Some(path.display().to_string()),
        message: e.to_string(),
    })?;
    parse_redistrb_pruned_in(&text)
}

/// Parse the contents of `redistrb.c.pruned.in` and apply `srdist` preset
/// rules (`srdist.c.d.f:217-348`).
///
/// # Errors
/// Returns [`AdiplsError::Parse`] when input ends before the five reads are
/// complete (`end=`, or a run-time error, upstream) or a token is invalid.
pub fn parse_redistrb_pruned_in(
    text: &str,
) -> Result<RedistrbInput, AdiplsError> {
    const KIND: &str = "redistrb.c.pruned.in";
    let lines: Vec<(usize, &str)> =
        text.lines().enumerate().map(|(i, s)| (i + 1, s)).collect();
    let mut cursor = 0_usize;
    let mut cfg = RedistrbInput::default();

    // Each `read(istdin,*)` is list-directed (`srdist.c.d.f:217-233`): it
    // starts a new record, continues onto later records until every item
    // has a value, and ignores the rest of its last record.
    for k in 0..REDISTRB_READS {
        redistrb_read(k, &lines, &mut cursor, &mut cfg, KIND)?;
    }
    // Records after the fifth are never read.

    // Apply `srdist` preset rules (`srdist.c.d.f:241-348`).
    apply_srdist_presets(&mut cfg)?;
    Ok(cfg)
}

/// Number of `read(istdin,*)` statements of one `srdist` parameter input
/// (`srdist.c.d.f:217-233`).
pub(crate) const REDISTRB_READS: usize = 5;

/// The `k`-th (0-based) `read(istdin,*)` of the `srdist` parameter input
/// (`srdist.c.d.f:217, 220, 227, 230, 233`), into `cfg`: a null item leaves
/// its variable as it was.
///
/// # Errors
/// [`AdiplsError::Parse`] at end of input or for a malformed item.
pub(crate) fn redistrb_read(
    k: usize,
    lines: &[(usize, &str)],
    cursor: &mut usize,
    cfg: &mut RedistrbInput,
    kind: &'static str,
) -> Result<(), AdiplsError> {
    match k {
        0 => {
            // `nn, icnmsh` (`srdist.c.d.f:217`)
            let (ln, s) = read_list_items(lines, cursor, 2, kind)?;
            apply_i32(&s, 0, &mut cfg.nn, kind, ln)?;
            apply_i32(&s, 1, &mut cfg.icnmsh, kind, ln)?;
        }
        1 => {
            // `icase, icvzbn, nsmth, xdisc, dlxdsc, dlgrmx, cacvzb` (`:220`)
            let (ln, s) = read_list_items(lines, cursor, 7, kind)?;
            apply_i32(&s, 0, &mut cfg.icase, kind, ln)?;
            apply_i32(&s, 1, &mut cfg.icvzbn, kind, ln)?;
            apply_i32(&s, 2, &mut cfg.nsmth, kind, ln)?;
            apply_f64(&s, 3, &mut cfg.xdisc, kind, ln)?;
            apply_f64(&s, 4, &mut cfg.dlxdsc, kind, ln)?;
            apply_f64(&s, 5, &mut cfg.dlgrmx, kind, ln)?;
            apply_f64(&s, 6, &mut cfg.cacvzb, kind, ln)?;
        }
        2 => {
            // `cg, cx, ca, cdgr, cddgr, cdg, alphsf, adda4, accrmn` (`:227`)
            let (ln, s) = read_list_items(lines, cursor, 9, kind)?;
            apply_f64(&s, 0, &mut cfg.cg, kind, ln)?;
            apply_f64(&s, 1, &mut cfg.cx, kind, ln)?;
            apply_f64(&s, 2, &mut cfg.ca, kind, ln)?;
            apply_f64(&s, 3, &mut cfg.cdgr, kind, ln)?;
            apply_f64(&s, 4, &mut cfg.cddgr, kind, ln)?;
            apply_f64(&s, 5, &mut cfg.cdg, kind, ln)?;
            apply_f64(&s, 6, &mut cfg.alphsf, kind, ln)?;
            apply_f64(&s, 7, &mut cfg.adda4, kind, ln)?;
            apply_f64(&s, 8, &mut cfg.accrmn, kind, ln)?;
        }
        3 => {
            // `nout, cn, irsu, unew, iresa4` (`:230`)
            let (ln, s) = read_list_items(lines, cursor, 5, kind)?;
            apply_i32(&s, 0, &mut cfg.nout, kind, ln)?;
            apply_f64(&s, 1, &mut cfg.cn, kind, ln)?;
            apply_i32(&s, 2, &mut cfg.irsu, kind, ln)?;
            apply_f64(&s, 3, &mut cfg.unew, kind, ln)?;
            apply_i32(&s, 4, &mut cfg.iresa4, kind, ln)?;
        }
        _ => {
            // `nmodel, kmodel, itsaml, ioldex, idsin, idsout` (`:233`)
            let (ln, s) = read_list_items(lines, cursor, 6, kind)?;
            apply_i32(&s, 0, &mut cfg.nmodel, kind, ln)?;
            apply_i32(&s, 1, &mut cfg.kmodel, kind, ln)?;
            apply_i32(&s, 2, &mut cfg.itsaml, kind, ln)?;
            apply_i32(&s, 3, &mut cfg.ioldex, kind, ln)?;
            apply_i32(&s, 4, &mut cfg.idsin, kind, ln)?;
            apply_i32(&s, 5, &mut cfg.idsout, kind, ln)?;
        }
    }
    Ok(())
}

/// The settings `srdist` makes after its parameter reads
/// (`srdist.c.d.f:241-348`).
///
/// # Errors
/// [`AdiplsError::Solver`] when `ndisc` is read (`:336`) without any
/// statement having set it: only `icase >= 20` sets it (`:274-281`), and it
/// is a `save`d integer with no `data` statement, so its value is undefined
/// (#169).
pub(crate) fn apply_srdist_presets(
    cfg: &mut RedistrbInput,
) -> Result<(), AdiplsError> {
    if cfg.icase == 1 {
        cfg.cg = f64::from(0.001_f32);
        cfg.cx = f64::from(0.1_f32);
        cfg.ca = f64::from(0.01_f32);
        cfg.cn = 2.0_f64;
    } else if cfg.icase == 2 {
        cfg.cg = 1.0_f64;
        cfg.cx = 40.0_f64;
        cfg.ca = f64::from(0.01_f32);
        cfg.cn = 2.0_f64;
    } else if cfg.icase == 3 {
        cfg.cg = f64::from(0.05_f32);
        cfg.cx = 1.0_f64;
        cfg.ca = f64::from(0.01_f32);
        cfg.cn = 2.0_f64;
    } else if cfg.icase == 11 {
        cfg.cg = f64::from(0.001_f32);
        cfg.cx = f64::from(0.1_f32);
        cfg.ca = f64::from(0.003_f32);
        cfg.cn = 2.0_f64;
    } else if cfg.icase == 12 {
        cfg.cg = 4.0_f64;
        cfg.cx = 40.0_f64;
        cfg.ca = f64::from(0.01_f32);
        cfg.cn = 2.0_f64;
    } else if cfg.icase >= 20 {
        cfg.nsmth = 9;
        cfg.ndisc_set = true;
        let scaled = if cfg.xdisc.abs() >= 1.0_f64 {
            cfg.xdisc
        } else {
            -(cfg.xdisc.abs() * f64::from(cfg.nn))
        };
        // Real-to-integer assignment truncates (`cvttsd2si`), giving
        // `-2147483648` out of range or for NaN (`srdist.c.d.f:276-280`).
        cfg.ndisc = if scaled.is_nan()
            || scaled >= 2_147_483_648.0_f64
            || scaled < -2_147_483_648.0_f64
        {
            i32::MIN
        } else {
            #[allow(clippy::cast_possible_truncation)]
            {
                scaled as i32
            }
        };
        if cfg.icase < 100 || cfg.ndisc.wrapping_abs() < 60 {
            cfg.ndisc = -60;
        }
        cfg.dlxdsc = f64::from(0.0002_f32);
        if cfg.icase == 21 {
            cfg.cg = f64::from(0.001_f32);
            cfg.cx = 1.0_f64;
            cfg.ca = f64::from(0.005_f32);
            cfg.cdg = f64::from(0.01_f32);
            cfg.cn = 2.0_f64;
        } else if cfg.icase == 22 {
            cfg.cg = 4.0_f64;
            cfg.cx = 40.0_f64;
            cfg.ca = f64::from(0.01_f32);
            cfg.cn = 2.0_f64;
        } else if cfg.icase == 23 {
            cfg.cg = f64::from(0.1_f32);
            cfg.cx = 1.0_f64;
            cfg.ca = f64::from(0.005_f32);
            cfg.cdg = f64::from(0.01_f32);
            cfg.cn = 2.0_f64;
        } else if cfg.icase == 24 {
            cfg.cg = f64::from(0.0001_f32);
            cfg.cx = 5.0_f64;
            cfg.ca = f64::from(0.005_f32);
            cfg.cdg = f64::from(0.01_f32);
            cfg.adda4 = 0.5_f64;
            cfg.cn = 2.0_f64;
        }
    }

    if cfg.nsmth == 0 {
        cfg.cacvzb = 0.0_f64;
    }
    if cfg.cg < 0.0_f64 {
        cfg.itstcg = 1;
        cfg.cg = cfg.cg.abs();
    } else {
        cfg.itstcg = 0;
    }
    if !cfg.ndisc_set {
        return Err(AdiplsError::Solver {
            routine: "srdist",
            message: format!(
                "icase = {} reads ndisc, which only icase >= 20 sets \
                 (srdist.c.d.f:274-281, 336); the saved integer is then \
                 never assigned, which is undefined (#169)",
                cfg.icase
            ),
        });
    }
    // `ndisca = -ndisc` or `ndisc` (`srdist.c.d.f:335-341`); negating
    // `-2147483648` wraps in the reference object's 32-bit `neg`.
    cfg.ndisca = cfg.ndisc.wrapping_abs();
    if cfg.ndisca > 0 && cfg.ndisca < 20 {
        cfg.ndisca = 20;
    }
    Ok(())
}
