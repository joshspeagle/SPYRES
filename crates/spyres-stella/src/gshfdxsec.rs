// SPDX-License-Identifier: GPL-3.0-or-later
//! Verner-Yakovlev-Band-Trzhaskovskaya (1993) photoionization cross sections
//! from `stella/vladsf/gshfdxsec.f` (`#172`).

#![allow(
    clippy::many_single_char_names,
    clippy::struct_field_names,
    clippy::missing_panics_doc
)]

use std::fs;
use std::path::Path;

use spyres_math::crlibm::pow_rn;
use spyres_math::powi_f90;

use crate::error::StellaError;

const N1S: usize = 337;
const N2S: usize = 308;
const N2P: usize = 260;
const N3S: usize = 165;
const N3P: usize = 128;
const N3D: usize = 57;
const N4S: usize = 18;
const NGROUPS: usize = 20;

#[derive(Debug, Clone)]
struct FoFitTable {
    z: Vec<i32>,
    ne: Vec<i32>,
    eth: Vec<f64>,
    e0: Vec<f64>,
    sig0: Vec<f64>,
    ya: Vec<f64>,
    p: Vec<f64>,
    yw: Vec<f64>,
}

#[derive(Debug, Clone)]
struct SoFitTable {
    p_g: [f64; NGROUPS],
    yw_g: [f64; NGROUPS],
    ya_g: [i32; NGROUPS],
    zc_g: [i32; NGROUPS],
    alpha_g: [i32; NGROUPS],
    z0_g: [i32; NGROUPS],
    i0_g: [i32; NGROUPS],
    a_g: [[f64; 6]; NGROUPS],
    b_g: [[f64; 6]; NGROUPS],
    c_g: [[f64; 6]; NGROUPS],
}

/// Persistent `-fno-automatic` state holding loaded `yakovlev/` fit tables
/// (`gshfdxsec.f:42-144`).
#[derive(Debug, Clone, Default)]
pub struct GshfdState {
    tables: Option<LoadedGshfdTables>,
}

#[derive(Debug, Clone)]
struct LoadedGshfdTables {
    s1: FoFitTable,
    s2: FoFitTable,
    p2: FoFitTable,
    s3: FoFitTable,
    p3: FoFitTable,
    d3: FoFitTable,
    s4: FoFitTable,
    so: SoFitTable,
}

fn parse_i32_field(
    line: &str,
    start: usize,
    end: usize,
    ctx: &str,
) -> Result<i32, StellaError> {
    let slice = line.get(start..end).ok_or_else(|| {
        StellaError::Parse(format!("{ctx}: short line for cols {start}..{end}"))
    })?;
    slice.trim().parse::<i32>().map_err(|e| {
        StellaError::Parse(format!("{ctx}: bad int `{slice}`: {e}"))
    })
}

fn parse_f64_field(
    line: &str,
    start: usize,
    end: usize,
    ctx: &str,
) -> Result<f64, StellaError> {
    let slice = line.get(start..end).ok_or_else(|| {
        StellaError::Parse(format!("{ctx}: short line for cols {start}..{end}"))
    })?;
    let trimmed = slice.trim();
    if trimmed.is_empty() {
        return Ok(0.0);
    }
    let norm = trimmed.replace(['d', 'D'], "e");
    norm.parse::<f64>().map_err(|e| {
        StellaError::Parse(format!("{ctx}: bad float `{slice}`: {e}"))
    })
}

/// Parse one first-order Yakovlev fit file (`format(9x,i3,i3,6e10.4)`, 4 header lines).
fn parse_fo_fits(
    text: &str,
    n: usize,
    name: &str,
) -> Result<FoFitTable, StellaError> {
    let mut lines = text.lines().skip(4);
    let mut z = Vec::with_capacity(n);
    let mut ne = Vec::with_capacity(n);
    let mut eth = Vec::with_capacity(n);
    let mut e0 = Vec::with_capacity(n);
    let mut sig0 = Vec::with_capacity(n);
    let mut ya = Vec::with_capacity(n);
    let mut p = Vec::with_capacity(n);
    let mut yw = Vec::with_capacity(n);
    for k in 0..n {
        let line = lines.next().ok_or_else(|| {
            StellaError::Parse(format!("{name}: missing row {}", k + 1))
        })?;
        z.push(parse_i32_field(line, 9, 12, name)?);
        ne.push(parse_i32_field(line, 12, 15, name)?);
        eth.push(parse_f64_field(line, 15, 25, name)?);
        e0.push(parse_f64_field(line, 25, 35, name)?);
        sig0.push(parse_f64_field(line, 35, 45, name)?);
        ya.push(parse_f64_field(line, 45, 55, name)?);
        p.push(parse_f64_field(line, 55, 65, name)?);
        yw.push(parse_f64_field(line, 65, 75, name)?);
    }
    Ok(FoFitTable {
        z,
        ne,
        eth,
        e0,
        sig0,
        ya,
        p,
        yw,
    })
}

/// Parse `yakovlev/second.fit` (6 header lines, 20 groups of 4 lines).
fn parse_so_fits(text: &str) -> Result<SoFitTable, StellaError> {
    let mut lines = text.lines().skip(6);
    let mut p_g = [0.0; NGROUPS];
    let mut yw_g = [0.0; NGROUPS];
    let mut ya_g = [0; NGROUPS];
    let mut zc_g = [0; NGROUPS];
    let mut alpha_g = [0; NGROUPS];
    let mut z0_g = [0; NGROUPS];
    let mut i0_g = [0; NGROUPS];
    let mut a_g = [[0.0; 6]; NGROUPS];
    let mut b_g = [[0.0; 6]; NGROUPS];
    let mut c_g = [[0.0; 6]; NGROUPS];

    let parse_abc = |line: &str, ctx: &str| -> Result<[f64; 6], StellaError> {
        Ok([
            parse_f64_field(line, 6, 17, ctx)?,
            parse_f64_field(line, 19, 29, ctx)?,
            parse_f64_field(line, 31, 41, ctx)?,
            parse_f64_field(line, 43, 53, ctx)?,
            parse_f64_field(line, 55, 65, ctx)?,
            parse_f64_field(line, 67, 77, ctx)?,
        ])
    };

    for ng in 0..NGROUPS {
        let ctx = "second.fit";
        let hdr = lines.next().ok_or_else(|| {
            StellaError::Parse(format!(
                "{ctx}: missing header for group {}",
                ng + 1
            ))
        })?;
        ya_g[ng] = parse_i32_field(hdr, 9, 12, ctx)?;
        p_g[ng] = parse_f64_field(hdr, 21, 26, ctx)?;
        yw_g[ng] = parse_f64_field(hdr, 34, 39, ctx)?;
        zc_g[ng] = parse_i32_field(hdr, 46, 48, ctx)?;
        alpha_g[ng] = parse_i32_field(hdr, 59, 60, ctx)?;
        z0_g[ng] = parse_i32_field(hdr, 70, 72, ctx)?;
        i0_g[ng] = parse_i32_field(hdr, 77, 78, ctx)?;
        let la = lines.next().ok_or_else(|| {
            StellaError::Parse(format!(
                "{ctx}: missing a row for group {}",
                ng + 1
            ))
        })?;
        let lb = lines.next().ok_or_else(|| {
            StellaError::Parse(format!(
                "{ctx}: missing b row for group {}",
                ng + 1
            ))
        })?;
        let lc = lines.next().ok_or_else(|| {
            StellaError::Parse(format!(
                "{ctx}: missing c row for group {}",
                ng + 1
            ))
        })?;
        a_g[ng] = parse_abc(la, ctx)?;
        b_g[ng] = parse_abc(lb, ctx)?;
        c_g[ng] = parse_abc(lc, ctx)?;
    }

    Ok(SoFitTable {
        p_g,
        yw_g,
        ya_g,
        zc_g,
        alpha_g,
        z0_g,
        i0_g,
        a_g,
        b_g,
        c_g,
    })
}

fn load_tables(datadir: &Path) -> Result<LoadedGshfdTables, StellaError> {
    let read = |name: &str| -> Result<String, StellaError> {
        let p = datadir.join(name);
        fs::read_to_string(&p).map_err(|e| {
            StellaError::Io(format!(
                "gshfdxsec: failed to read `{}`: {e}",
                p.display()
            ))
        })
    };
    Ok(LoadedGshfdTables {
        s1: parse_fo_fits(&read("1sfits")?, N1S, "1sfits")?,
        s2: parse_fo_fits(&read("2sfits")?, N2S, "2sfits")?,
        p2: parse_fo_fits(&read("2pfits")?, N2P, "2pfits")?,
        s3: parse_fo_fits(&read("3sfits")?, N3S, "3sfits")?,
        p3: parse_fo_fits(&read("3pfits")?, N3P, "3pfits")?,
        d3: parse_fo_fits(&read("3dfits")?, N3D, "3dfits")?,
        s4: parse_fo_fits(&read("4sfits")?, N4S, "4sfits")?,
        so: parse_so_fits(&read("second.fit")?)?,
    })
}

fn fo_search(
    z: i32,
    ne: i32,
    l_ang: i32,
    tab: &FoFitTable,
    mode: i32,
    x: &[f64],
    sigma: &mut [f64],
) -> Result<Option<f64>, StellaError> {
    for k in 0..tab.z.len() {
        if z == tab.z[k] && ne == tab.ne[k] {
            gshfd_sigma_calc(
                l_ang,
                tab.eth[k],
                tab.p[k],
                tab.e0[k],
                tab.sig0[k],
                tab.yw[k],
                tab.ya[k],
                x,
                sigma,
                mode,
            )?;
            return Ok(Some(tab.eth[k]));
        }
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn gshfd_sigma_calc(
    l_ang: i32,
    eth: f64,
    p: f64,
    e0: f64,
    sig0: f64,
    yw: f64,
    ya: f64,
    x: &[f64],
    sigma: &mut [f64],
    mode: i32,
) -> Result<(), StellaError> {
    const HEV: f64 = 4.135_7e-15;
    const C18: f64 = 2.997_925e+18;
    let hevc18 = HEV * C18;
    let q = 5.5 + f64::from(l_ang) - 0.5 * p;

    let eval = |y: f64| -> f64 {
        1.0e-18 * sig0 * (powi_f90(y - 1.0, 2) + powi_f90(yw, 2))
            / (pow_rn(y, q) * pow_rn(1.0 + (y / ya).sqrt(), p))
    };

    match mode {
        0 => {
            for (xn, sig) in x.iter().zip(sigma.iter_mut()) {
                if *xn >= 1.0 {
                    *sig = eval(*xn * eth / e0);
                }
            }
        }
        1 => {
            for (xn, sig) in x.iter().zip(sigma.iter_mut()) {
                if *xn >= eth {
                    *sig = eval(*xn / e0);
                }
            }
        }
        2 => {
            for (xn, sig) in x.iter().zip(sigma.iter_mut()) {
                let xx = *xn * HEV;
                if xx >= eth {
                    *sig = eval(xx / e0);
                }
            }
        }
        3 => {
            for (xn, sig) in x.iter().zip(sigma.iter_mut()) {
                let xx = hevc18 / *xn;
                if xx >= eth {
                    *sig = eval(xx / e0);
                }
            }
        }
        _ => {
            return Err(StellaError::Parse(format!(
                "gshfdxsec: {mode} is an invalid value for mode parameter"
            )));
        }
    }
    Ok(())
}

fn is_special_3d_ion(z: i32, ne: i32) -> bool {
    (z == 23 && ne == 22)
        || (z == 24 && (ne == 23 || ne == 24))
        || (z == 27 && ne == 26)
        || (z == 28 && ne == 27)
        || (z == 29 && (ne == 28 || ne == 29))
}

impl GshfdState {
    /// Eagerly load `yakovlev/` fit tables from `datadir`.
    ///
    /// # Errors
    /// Returns [`StellaError::Io`] or [`StellaError::Parse`] if any fit file
    /// is missing or malformed.
    pub fn ensure_loaded(&mut self, datadir: &Path) -> Result<(), StellaError> {
        if self.tables.is_none() {
            self.tables = Some(load_tables(datadir)?);
        }
        Ok(())
    }

    /// Evaluate ground-state photoionization cross section (cm^2)
    /// (`stella/vladsf/gshfdxsec.f:9-338`).
    ///
    /// Returns `e_thresh` (eV) and fills `sigma` (same length as `x`).
    ///
    /// # Errors
    /// Returns [`StellaError::Io`] or [`StellaError::Parse`] on missing tables
    /// or invalid quantum numbers / mode.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn gshfdxsec(
        &mut self,
        z: i32,
        ne: i32,
        n_princ: i32,
        l_ang: i32,
        datadir: &Path,
        mode: i32,
        x: &[f64],
        sigma: &mut [f64],
    ) -> Result<f64, StellaError> {
        self.ensure_loaded(datadir)?;
        let tabs = self.tables.as_ref().expect("tables loaded");

        for s in sigma.iter_mut() {
            *s = 0.0;
        }
        if z > 29 || n_princ > 4 || (n_princ == 4 && l_ang > 0) {
            return Ok(0.0);
        }
        let ne_lim = ((n_princ - 1) * n_princ * (2 * n_princ - 1)) / 3
            + 2 * l_ang * l_ang;
        let ne_shell = (ne - ne_lim).min(2 * (2 * l_ang + 1));
        if ne_shell < 1 {
            return Ok(0.0);
        }
        if l_ang > n_princ - 1 {
            return Err(StellaError::Parse(format!(
                "gshfdxsec: bad quantum numbers: n = {n_princ} l = {l_ang}"
            )));
        }

        let ng = if n_princ == 1 {
            if let Some(eth) =
                fo_search(z, ne, l_ang, &tabs.s1, mode, x, sigma)?
            {
                return Ok(eth);
            }
            if ne == 2 {
                1usize
            } else if ne > 10 {
                3
            } else {
                2
            }
        } else if n_princ == 2 && l_ang == 0 {
            if let Some(eth) =
                fo_search(z, ne, l_ang, &tabs.s2, mode, x, sigma)?
            {
                return Ok(eth);
            }
            if ne < 11 {
                4
            } else {
                5
            }
        } else if n_princ == 2 && l_ang == 1 {
            if let Some(eth) =
                fo_search(z, ne, l_ang, &tabs.p2, mode, x, sigma)?
            {
                return Ok(eth);
            }
            if ne < 11 {
                if ne == z {
                    6
                } else {
                    7
                }
            } else {
                8
            }
        } else if n_princ == 3 && l_ang == 0 {
            if let Some(eth) =
                fo_search(z, ne, l_ang, &tabs.s3, mode, x, sigma)?
            {
                return Ok(eth);
            }
            if ne < 19 && (z - ne) < 3 {
                9
            } else if is_special_3d_ion(z, ne) {
                10
            } else if ne > 18 && (z - ne) < 3 {
                11
            } else {
                12
            }
        } else if n_princ == 3 && l_ang == 1 {
            if let Some(eth) =
                fo_search(z, ne, l_ang, &tabs.p3, mode, x, sigma)?
            {
                return Ok(eth);
            }
            if ne < 19 && (z - ne) < 3 {
                13
            } else if is_special_3d_ion(z, ne) {
                14
            } else if ne > 18 && (z - ne) < 3 {
                15
            } else {
                16
            }
        } else if n_princ == 3 && l_ang == 2 {
            if let Some(eth) =
                fo_search(z, ne, l_ang, &tabs.d3, mode, x, sigma)?
            {
                return Ok(eth);
            }
            if is_special_3d_ion(z, ne) {
                17
            } else if (z - ne) < 3 {
                18
            } else {
                19
            }
        } else {
            // n_princ == 4 && l_ang == 0
            if let Some(eth) =
                fo_search(z, ne, l_ang, &tabs.s4, mode, x, sigma)?
            {
                return Ok(eth);
            }
            20
        };

        let g = ng - 1;
        let so = &tabs.so;
        let i = z - ne;
        let ir = f64::from(i - so.i0_g[g]);
        let zr = f64::from(z - so.z0_g[g]);
        let c = &so.c_g[g];
        let a = &so.a_g[g];
        let b = &so.b_g[g];
        let e_thresh = c[0]
            + c[1] * zr
            + c[2] * ir
            + c[3] * powi_f90(zr, 2)
            + c[4] * ir * zr
            + c[5] * powi_f90(ir, 2);

        let zf = f64::from(z);
        let nef = f64::from(ne);
        let scale_num = f64::from(ne_shell)
            * powi_f90(1.0 - f64::from(so.zc_g[g]) / zf, so.alpha_g[g]);
        let (e0, sig0) = if ng == 1 || ng == 6 {
            let e0 = a[0] + a[1] * zf + a[2] * powi_f90(zf, 2);
            let sig0 = scale_num / (b[0] + b[1] * zf + b[2] * powi_f90(zf, 2));
            (e0, sig0)
        } else {
            let e0 = a[0]
                + a[1] * zf
                + a[2] * nef
                + a[3] * powi_f90(zf, 2)
                + a[4] * zf * nef
                + a[5] * powi_f90(nef, 2);
            let sig0 = scale_num
                / (b[0]
                    + b[1] * zf
                    + b[2] * nef
                    + b[3] * powi_f90(zf, 2)
                    + b[4] * zf * nef
                    + b[5] * powi_f90(nef, 2));
            (e0, sig0)
        };
        gshfd_sigma_calc(
            l_ang,
            e_thresh,
            so.p_g[g],
            e0,
            sig0,
            so.yw_g[g],
            f64::from(so.ya_g[g]),
            x,
            sigma,
            mode,
        )?;
        Ok(e_thresh)
    }
}
