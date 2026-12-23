// SPDX-License-Identifier: GPL-3.0-or-later
//! Sobolev line-expansion opacity from `stella/vladsf/lineexpab_cor.f` (`#172`).
//!
//! Reads Kurucz-style `lineatom.dat` on the first run (`readdump = false`),
//! emits unformatted sequential `linedata.dump` matching `writbinr`/`writbini`
//! byte-for-byte (before the `exp(tenlog * gf0)` and `10.0 * wavelen0`
//! conversions), and reads `linedata.dump` on subsequent runs.
//!
//! Omits upstream's unused `fourpi = 12.5637061d+00` (`lineexpab_cor.f:7`;
//! `#2153`).

#![allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::approx_constant,
    clippy::missing_panics_doc,
    clippy::needless_range_loop
)]

use spyres_math::crlibm::exp_rn;
use spyres_math::glibc::{expf, logf};
use spyres_math::powi_f90;

use crate::error::StellaError;
use crate::stradio::{decode_fortran_record, encode_fortran_record};
use crate::xronf_math::{
    dasum, dcopy, icopy, igather, itablsrt, ndexd, ndexs, scopy, sgthr,
    stblsort,
};

/// Raw pre-conversion atomic line list stored in `linedata.dump`
/// (`lineexpab_cor.f:187-228`).
#[derive(Debug, Clone, PartialEq)]
pub struct LineDumpData {
    /// Number of lines `nlines0`.
    pub nlines0: i32,
    /// Lower level energies `abs(elower0)` (cm^-1).
    pub elower0: Vec<f32>,
    /// Upper level energies `abs(eupper0)` (cm^-1).
    pub eupper0: Vec<f32>,
    /// Raw `log10(gf)` values prior to `exp(tenlog * gf0)`.
    pub gf0: Vec<f32>,
    /// 1-based ionization stage `ionstage0`.
    pub ionstage0: Vec<i32>,
    /// Raw wavelengths in nm prior to `10.0 * wavelen0`.
    pub wavelen0: Vec<f32>,
    /// Atomic number `znucline0`.
    pub znucline0: Vec<i32>,
    /// Encoded species `Z.ion` `element0`.
    pub element0: Vec<f32>,
}

/// Precomputed bit-exact line selection, heapsort permutation, and
/// interpolation indices for fixed `(wlgrd, labund)` (`lineexpab_cor.f:253-368`).
#[derive(Debug, Clone)]
struct SortedLinePlan {
    wlgrd: Vec<f64>,
    labund: [bool; 99],
    znucline: Vec<i32>,
    ionstage: Vec<i32>,
    enrindex: Vec<usize>,
    wlindex: Vec<usize>,
    enrwt: Vec<f32>,
    scatx: Vec<f64>,
    enrvec: [f64; 200],
}

/// Persistent `-fno-automatic` state for `lineexpop` (`lineexpab_cor.f:33-55,233-241`).
#[derive(Debug, Clone, Default)]
pub struct LineExpState {
    loaded: bool,
    nlines0: usize,
    elower0: Vec<f32>,
    eupper0: Vec<f32>,
    gf0: Vec<f32>,
    ionstage0: Vec<i32>,
    wavelen0: Vec<f32>,
    znucline0: Vec<i32>,
    element0: Vec<f32>,
    enrmax: f64,
    // Persistent `-fno-automatic` buffer where `enrwt[0]` stays 0.0 because
    // loop 650 starts at `nl = 2` (`lineexpab_cor.f:347-354`).
    cached_plans: Vec<SortedLinePlan>,
    /// Diagnostic lines captured on unit 7 (`lines*.out`).
    pub lines_out: Vec<u8>,
}

fn parse_fixed_f32(
    line: &str,
    start: usize,
    end: usize,
    decimals: i32,
    ctx: &str,
) -> Result<f32, StellaError> {
    let slice = line.get(start..end).ok_or_else(|| {
        StellaError::Parse(format!("{ctx}: short line for cols {start}..{end}"))
    })?;
    let trimmed = slice.trim();
    if trimmed.is_empty() {
        return Ok(0.0);
    }
    let norm = trimmed.replace(['d', 'D'], "e");
    if norm.contains('.') || norm.contains('e') {
        norm.parse::<f32>().map_err(|e| {
            StellaError::Parse(format!("{ctx}: bad float `{slice}`: {e}"))
        })
    } else {
        let v = norm.parse::<f64>().map_err(|e| {
            StellaError::Parse(format!(
                "{ctx}: bad implied float `{slice}`: {e}"
            ))
        })?;
        Ok((v / powi_f90(10.0, decimals)) as f32)
    }
}

/// Parse text `lineatom.dat` into raw [`LineDumpData`] matching
/// `lineexpab_cor.f:207-216`.
///
/// # Errors
/// Returns [`StellaError::Parse`] if the header count or any line record is
/// missing or malformed.
pub fn parse_lineatom_dat(text: &str) -> Result<LineDumpData, StellaError> {
    let mut lines = text.lines();
    let header = lines.next().ok_or_else(|| {
        StellaError::Parse(
            "lineatom.dat: missing line count header".to_string(),
        )
    })?;
    let count_field = header.get(..10).unwrap_or(header).trim();
    let nlines0 = count_field.parse::<i32>().map_err(|e| {
        StellaError::Parse(format!(
            "lineatom.dat: bad line count `{count_field}`: {e}"
        ))
    })?;
    let n = usize::try_from(nlines0).map_err(|_| {
        StellaError::Parse(format!("lineatom.dat: negative count {nlines0}"))
    })?;

    let mut elower0 = Vec::with_capacity(n);
    let mut eupper0 = Vec::with_capacity(n);
    let mut gf0 = Vec::with_capacity(n);
    let mut ionstage0 = Vec::with_capacity(n);
    let mut wavelen0 = Vec::with_capacity(n);
    let mut znucline0 = Vec::with_capacity(n);
    let mut element0 = Vec::with_capacity(n);

    for nl in 0..n {
        let line = lines.next().ok_or_else(|| {
            StellaError::Parse(format!("lineatom.dat: missing row {}", nl + 1))
        })?;
        let ctx = "lineatom.dat";
        // format(f10.4,1x,a4,1x,f7.3,f4.1,f11.3,f4.1,1x,f11.3,f7.2,a8,2x,a8)
        let wl = parse_fixed_f32(line, 0, 10, 4, ctx)?;
        let gf = parse_fixed_f32(line, 16, 23, 3, ctx)?;
        let el = parse_fixed_f32(line, 27, 38, 3, ctx)?.abs();
        let eu = parse_fixed_f32(line, 43, 54, 3, ctx)?.abs();
        let elem = parse_fixed_f32(line, 54, 61, 2, ctx)?;
        #[allow(clippy::cast_possible_truncation)]
        let zn = (elem + 0.001_f32).trunc() as i32;
        #[allow(clippy::cast_possible_truncation)]
        let ion = (100.0_f64 * (f64::from(elem) - f64::from(zn)) + 0.1_f64)
            .trunc() as i32
            + 1;
        wavelen0.push(wl);
        gf0.push(gf);
        elower0.push(el);
        eupper0.push(eu);
        element0.push(elem);
        znucline0.push(zn);
        ionstage0.push(ion);
    }

    Ok(LineDumpData {
        nlines0,
        elower0,
        eupper0,
        gf0,
        ionstage0,
        wavelen0,
        znucline0,
        element0,
    })
}

fn push_f32_rec(out: &mut Vec<u8>, vals: &[f32]) -> Result<(), StellaError> {
    let mut payload = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&encode_fortran_record(&payload)?);
    Ok(())
}

fn push_i32_rec(out: &mut Vec<u8>, vals: &[i32]) -> Result<(), StellaError> {
    let mut payload = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&encode_fortran_record(&payload)?);
    Ok(())
}

fn take_next_record<'a>(
    bytes: &'a [u8],
    pos: &mut usize,
) -> Result<&'a [u8], StellaError> {
    let header = bytes.get(*pos..*pos + 4).ok_or_else(|| {
        StellaError::Io("linedata.dump: truncated record header".to_string())
    })?;
    let len = i32::from_le_bytes([header[0], header[1], header[2], header[3]]);
    let len_u = usize::try_from(len).map_err(|_| {
        StellaError::Io("linedata.dump: negative record length".to_string())
    })?;
    let end = *pos + len_u + 8;
    let slice = bytes.get(*pos..end).ok_or_else(|| {
        StellaError::Io("linedata.dump: truncated record payload".to_string())
    })?;
    *pos = end;
    decode_fortran_record(slice)
}

fn take_f32_vec(
    bytes: &[u8],
    pos: &mut usize,
    n: usize,
) -> Result<Vec<f32>, StellaError> {
    let payload = take_next_record(bytes, pos)?;
    if payload.len() != n * 4 {
        return Err(StellaError::Io(format!(
            "linedata.dump: f32 record len {} != {}",
            payload.len(),
            n * 4
        )));
    }
    let mut out = Vec::with_capacity(n);
    for chunk in payload.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(out)
}

fn take_i32_vec(
    bytes: &[u8],
    pos: &mut usize,
    n: usize,
) -> Result<Vec<i32>, StellaError> {
    let payload = take_next_record(bytes, pos)?;
    if payload.len() != n * 4 {
        return Err(StellaError::Io(format!(
            "linedata.dump: i32 record len {} != {}",
            payload.len(),
            n * 4
        )));
    }
    let mut out = Vec::with_capacity(n);
    for chunk in payload.as_chunks::<4>().0 {
        out.push(i32::from_le_bytes(*chunk));
    }
    Ok(out)
}

/// Serialize [`LineDumpData`] to the exact 8-record unformatted sequential
/// layout written by `lineexpab_cor.f:220-227`.
///
/// # Errors
/// Returns [`StellaError::Io`] if any record exceeds 4-byte marker bounds.
pub fn write_linedata_dump(
    data: &LineDumpData,
) -> Result<Vec<u8>, StellaError> {
    let mut out = Vec::new();
    out.extend_from_slice(&encode_fortran_record(&data.nlines0.to_le_bytes())?);
    push_f32_rec(&mut out, &data.elower0)?;
    push_f32_rec(&mut out, &data.eupper0)?;
    push_f32_rec(&mut out, &data.gf0)?;
    push_i32_rec(&mut out, &data.ionstage0)?;
    push_f32_rec(&mut out, &data.wavelen0)?;
    push_i32_rec(&mut out, &data.znucline0)?;
    push_f32_rec(&mut out, &data.element0)?;
    Ok(out)
}

/// Deserialize [`LineDumpData`] matching `lineexpab_cor.f:187-194`.
///
/// # Errors
/// Returns [`StellaError::Io`] if records are truncated, malformed, or trailing
/// bytes remain.
pub fn read_linedata_dump(bytes: &[u8]) -> Result<LineDumpData, StellaError> {
    let mut pos = 0usize;
    let head_rec = take_next_record(bytes, &mut pos)?;
    if head_rec.len() != 4 {
        return Err(StellaError::Io(
            "linedata.dump: expected 4-byte nlines0 record".to_string(),
        ));
    }
    let nlines0 = i32::from_le_bytes([
        head_rec[0],
        head_rec[1],
        head_rec[2],
        head_rec[3],
    ]);
    let n = usize::try_from(nlines0).map_err(|_| {
        StellaError::Io(format!("linedata.dump: negative nlines0 {nlines0}"))
    })?;
    let elower0 = take_f32_vec(bytes, &mut pos, n)?;
    let eupper0 = take_f32_vec(bytes, &mut pos, n)?;
    let gf0 = take_f32_vec(bytes, &mut pos, n)?;
    let ionstage0 = take_i32_vec(bytes, &mut pos, n)?;
    let wavelen0 = take_f32_vec(bytes, &mut pos, n)?;
    let znucline0 = take_i32_vec(bytes, &mut pos, n)?;
    let element0 = take_f32_vec(bytes, &mut pos, n)?;
    if pos != bytes.len() {
        return Err(StellaError::Io(format!(
            "linedata.dump: trailing bytes ({pos} of {})",
            bytes.len()
        )));
    }
    Ok(LineDumpData {
        nlines0,
        elower0,
        eupper0,
        gf0,
        ionstage0,
        wavelen0,
        znucline0,
        element0,
    })
}

impl LineExpState {
    /// Load line data once from `dump` (if `Some`) or `lineatom_text`,
    /// returning serialized `linedata.dump` bytes when created from text.
    ///
    /// # Errors
    /// Returns [`StellaError::Io`] or [`StellaError::Parse`] on invalid input.
    pub fn ensure_loaded(
        &mut self,
        lineatom_text: Option<&str>,
        linedata_dump: Option<&[u8]>,
    ) -> Result<Option<Vec<u8>>, StellaError> {
        if self.loaded {
            return Ok(None);
        }
        let (mut dump, emitted) = if let Some(raw) = linedata_dump {
            (read_linedata_dump(raw)?, None)
        } else {
            let text = lineatom_text.ok_or_else(|| {
                StellaError::Io(
                    "lineexpop: neither lineatom.dat nor linedata.dump provided"
                        .to_string(),
                )
            })?;
            let parsed = parse_lineatom_dat(text)?;
            let serialized = write_linedata_dump(&parsed)?;
            (parsed, Some(serialized))
        };

        // `lineexpab_cor.f:197-198` (readdump branch).
        for v in &mut dump.elower0 {
            *v = v.abs();
        }
        for v in &mut dump.eupper0 {
            *v = v.abs();
        }

        // Exact unit-7 lines matching gfortran list-directed output (`lines*.out`).
        let msg = format!(
            "  lineexpop: number of lines read in = {:12}\n  lineexpop: uncomment write(7,*) for debugging \n",
            dump.nlines0
        );
        self.lines_out.extend_from_slice(msg.as_bytes());

        let mut enrmax = 0.0_f64;
        for &e in &dump.elower0 {
            let ed = f64::from(e);
            if ed >= enrmax {
                enrmax = ed + 1.0;
            }
        }
        // `lineexpab_cor.f:237-241` (#2148): single-precision `tenlog`, `exp`,
        // and `* 10.0`. Routes through glibc 2.39 `__logf_fma` / `__expf_fma`
        // (`spyres_math::glibc`).
        let tenlog = logf(10.0_f32);
        for gf in &mut dump.gf0 {
            *gf = expf(tenlog * *gf);
        }
        for wl in &mut dump.wavelen0 {
            *wl *= 10.0_f32;
        }

        let n = dump.elower0.len();
        self.nlines0 = n;
        self.elower0 = dump.elower0;
        self.eupper0 = dump.eupper0;
        self.gf0 = dump.gf0;
        self.ionstage0 = dump.ionstage0;
        self.wavelen0 = dump.wavelen0;
        self.znucline0 = dump.znucline0;
        self.element0 = dump.element0;
        self.enrmax = enrmax;
        self.cached_plans.clear();
        self.loaded = true;
        Ok(emitted)
    }

    /// Evaluate Sobolev line-expansion opacity for a single radius (`nradii = 1`,
    /// `nrdim = 1`, matching `opacityt.f:107-108`).
    ///
    /// `iondenz_part` has shape `[99][6]` (`iondenz(1, ii, iz)`), `ionstg1` has
    /// length `99` (1-based first ion stage).
    ///
    /// # Errors
    /// Returns [`StellaError::Convergence`] if `ndexd`/`ndexs` fails.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn lineexpop_single(
        &mut self,
        nwave: usize,
        dlnfreq: &[f64],
        wlgrd: &[f64],
        scatop: &mut [f64],
        opacity: &mut [f64],
        temp: f64,
        dvdravg: f64,
        iondenz_part: &[[f64; 6]; 99],
        ionstg1: &[i32; 99],
    ) -> Result<(), StellaError> {
        const BC: f64 = 1.380_626e-16;
        const H: f64 = 6.626_205e-27;
        const C: f64 = 2.997_925e+10;
        const ESU: f64 = 4.802_98e-10;
        const EMASS: f64 = 9.109_1e-28;
        const PI_LIT: f64 = spyres_const::PI;

        let cross0 = PI_LIT * (ESU / EMASS) * (ESU / C) * 1.0e-08;
        // Match Fortran `real*8 idenz(0:31*99*75)` (`lineexpab_cor.f:29,72-73`)
        // for `nradii = 1`: when `abund[iz] == 0.0`, `ionstg1[iz]` remains `0`
        // and `ii == 0` writes slot `iz * 31` (`idenz[0]` for `iz == 0`, or
        // the trailing slot of element `iz - 1` for `iz > 0`) without wrapping.
        let mut idenz = vec![0.0_f64; 31 * 99 + 1];
        for iz in 0..99 {
            let base = iz * 31;
            let start = ionstg1[iz];
            for ii in 0..6 {
                let stage = usize::try_from(
                    start + i32::try_from(ii).expect("ii in 0..6"),
                )
                .expect("ionstg1 + ii must be non-negative");
                idenz[base + stage] = iondenz_part[iz][ii];
            }
        }
        let hckt = H * C / (BC * temp);

        // Zero `lscat`, `lopac` via `dcopy` idiom (`lineexpab_cor.f:168-175`).
        let mut lscat = vec![0.0_f64; nwave];
        let mut lopac = vec![0.0_f64; nwave];
        if nwave > 1 {
            let zero = [0.0_f64];
            for nf in 1..nwave {
                let mut tmp = [0.0_f64];
                dcopy(&zero, &mut tmp, 1);
                lscat[nf] = tmp[0];
                lopac[nf] = tmp[0];
            }
        }

        let mut labund = [false; 99];
        for iz in 0..99 {
            let mut present = false;
            for ii in 0..6 {
                let val = [iondenz_part[iz][ii]];
                if dasum(&val) > 1.0e-10 {
                    present = true;
                }
            }
            labund[iz] = present;
        }

        let plan_idx = self.cached_plans.iter().position(|p| {
            p.labund == labund
                && p.wlgrd.len() == nwave + 1
                && p.wlgrd
                    .iter()
                    .zip(wlgrd[..=nwave].iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
        });

        if self.nlines0 == 0 {
            return Ok(());
        }
        let plan = if let Some(idx) = plan_idx {
            &self.cached_plans[idx]
        } else {
            let mut nlines = self.nlines0;
            let mut elower = self.elower0.clone();
            let mut eupper = self.eupper0.clone();
            let mut gf = self.gf0.clone();
            let mut ionstage = self.ionstage0.clone();
            let mut wavelen = self.wavelen0.clone();
            let mut znucline = self.znucline0.clone();
            let mut element = self.element0.clone();

            let wlmin = wlgrd[nwave];
            let wlmax = wlgrd[0];
            let nl1 = if f64::from(wavelen[0]) > wlmin {
                1
            } else {
                ndexs(wlmin as f32, &wavelen[..nlines])? + 1
            };
            let nl2 = if f64::from(wavelen[nlines - 1]) < wlmax {
                nlines
            } else {
                ndexs(wlmax as f32, &wavelen[..nlines])?
            };
            if nl1 > 1 {
                for nnl in nl1..=nl2 {
                    let dst = nnl - nl1;
                    let src = nnl - 1;
                    elower[dst] = elower[src];
                    eupper[dst] = eupper[src];
                    gf[dst] = gf[src];
                    ionstage[dst] = ionstage[src];
                    wavelen[dst] = wavelen[src];
                    znucline[dst] = znucline[src];
                    element[dst] = element[src];
                }
                nlines = nl2 - nl1 + 1;
            } else if nl2 < nlines {
                nlines = nl2 - nl1 + 1;
            }

            let mut lteflgx = vec![0_i32; nlines];
            for nl in 0..nlines {
                let iz = znucline[nl] as usize - 1;
                lteflgx[nl] = if labund[iz] { 0 } else { 10 };
            }

            let mut indexv = vec![0_i32; nlines];
            let mut dumvec = vec![0.0_f32; nlines];
            let mut idumvec = vec![0_i32; nlines];
            let mut levindex = vec![0_i32; nlines];

            itablsrt(&lteflgx[..nlines], &mut indexv[..nlines], 1);
            sgthr(nlines, &wavelen, &mut dumvec, &indexv);
            scopy(&dumvec, &mut wavelen, nlines);
            sgthr(nlines, &elower, &mut dumvec, &indexv);
            scopy(&dumvec, &mut elower, nlines);
            igather(nlines, &mut idumvec, &znucline, &indexv);
            icopy(&idumvec, &mut znucline, nlines);
            igather(nlines, &mut idumvec, &ionstage, &indexv);
            icopy(&idumvec, &mut ionstage, nlines);
            igather(nlines, &mut idumvec, &levindex, &indexv);
            icopy(&idumvec, &mut levindex, nlines);
            igather(nlines, &mut idumvec, &lteflgx, &indexv);
            icopy(&idumvec, &mut lteflgx, nlines);
            sgthr(nlines, &gf, &mut dumvec, &indexv);
            scopy(&dumvec, &mut gf, nlines);
            sgthr(nlines, &element, &mut dumvec, &indexv);
            scopy(&dumvec, &mut element, nlines);

            // `lineexpab_cor.f:323-327`.
            let mut nl_cut = nlines;
            for (nl, &flag) in lteflgx[..nlines].iter().enumerate() {
                if flag > 0 {
                    nl_cut = nl;
                    break;
                }
            }
            nlines = nl_cut;
            let mut enrvec = [0.0_f64; 200];
            let denergy = self.enrmax / 199.0;
            for (i, slot) in enrvec.iter_mut().enumerate() {
                *slot = f64::from(i32::try_from(i).expect("i fits")) * denergy;
            }
            let built = if nlines == 0 {
                SortedLinePlan {
                    wlgrd: wlgrd[..=nwave].to_vec(),
                    labund,
                    znucline: Vec::new(),
                    ionstage: Vec::new(),
                    enrindex: Vec::new(),
                    wlindex: Vec::new(),
                    enrwt: Vec::new(),
                    scatx: Vec::new(),
                    enrvec,
                }
            } else {
                stblsort(&elower[..nlines], &mut indexv[..nlines], 1);
                sgthr(nlines, &wavelen, &mut dumvec, &indexv);
                scopy(&dumvec, &mut wavelen, nlines);
                sgthr(nlines, &elower, &mut dumvec, &indexv);
                scopy(&dumvec, &mut elower, nlines);
                igather(nlines, &mut idumvec, &znucline, &indexv);
                icopy(&idumvec, &mut znucline, nlines);
                igather(nlines, &mut idumvec, &ionstage, &indexv);
                icopy(&idumvec, &mut ionstage, nlines);
                sgthr(nlines, &gf, &mut dumvec, &indexv);
                scopy(&dumvec, &mut gf, nlines);
                sgthr(nlines, &element, &mut dumvec, &indexv);
                scopy(&dumvec, &mut element, nlines);

                let mut enrindex = vec![0usize; nlines];
                let mut enrwt = vec![0.0_f32; nlines];
                enrindex[0] = ndexd(f64::from(elower[0]), &enrvec)?.max(1);
                // `lineexpab_cor.f:347-354` (#2149): `enrwt[0]` stays 0.0.
                for nl in 1..nlines {
                    if elower[nl] == elower[nl - 1] {
                        enrindex[nl] = enrindex[nl - 1];
                    } else {
                        enrindex[nl] =
                            ndexd(f64::from(elower[nl]), &enrvec)?.max(1);
                    }
                    enrwt[nl] = ((f64::from(elower[nl])
                        - enrvec[enrindex[nl] - 1])
                        / denergy) as f32;
                }
                let mut wlindex = vec![0usize; nlines];
                let mut scatx = vec![0.0_f64; nlines];
                for nl in 0..nlines {
                    wlindex[nl] =
                        ndexd(f64::from(wavelen[nl]), &wlgrd[..=nwave])?;
                    // `gf(nl) * wavelen(nl)` evaluated in f32
                    // (`lineexpab_cor.f:368`; #2148).
                    scatx[nl] = cross0 * f64::from(gf[nl] * wavelen[nl]);
                }
                znucline.truncate(nlines);
                ionstage.truncate(nlines);
                SortedLinePlan {
                    wlgrd: wlgrd[..=nwave].to_vec(),
                    labund,
                    znucline,
                    ionstage,
                    enrindex,
                    wlindex,
                    enrwt,
                    scatx,
                    enrvec,
                }
            };
            if self.cached_plans.len() >= 16 {
                self.cached_plans.remove(0);
            }
            self.cached_plans.push(built);
            self.cached_plans.last().expect("plan pushed")
        };

        let nlines = plan.znucline.len();
        if nlines == 0 {
            return Ok(());
        }
        let mut expvecx = [0.0_f64; 200];
        for i in 0..200 {
            expvecx[i] = exp_rn(-plan.enrvec[i] * hckt);
        }

        let ndtfac = 128_i32;
        let dtfac = 1.0_f64 / f64::from(ndtfac as f32);
        for nl in 0..nlines {
            let iz =
                usize::try_from(plan.znucline[nl]).expect("znucline >= 1") - 1;
            let io = usize::try_from(plan.ionstage[nl]).expect("ionstage >= 1");
            let idenz_val = idenz[iz * 31 + io];
            // Exact IEEE-754 short-circuit: tausob == 0 => opx == +0.0.
            if idenz_val == 0.0 {
                continue;
            }
            let ne = plan.enrindex[nl];
            let nf = plan.wlindex[nl];
            let wt = f64::from(plan.enrwt[nl]);
            let expterm = wt * expvecx[ne] + (1.0 - wt) * expvecx[ne - 1];
            let tausob = plan.scatx[nl] * expterm * idenz_val / dvdravg;
            let opx = dvdravg
                * (1.0 - powi_f90(1.0 / (1.0 + tausob * dtfac), ndtfac))
                / (dlnfreq[nf - 1] * C);
            lopac[nf - 1] += opx;
        }

        for nw in 0..nwave {
            scatop[nw] += lscat[nw];
            opacity[nw] += lopac[nw];
        }
        Ok(())
    }
}
