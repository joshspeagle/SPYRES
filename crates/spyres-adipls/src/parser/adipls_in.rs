// SPDX-License-Identifier: GPL-3.0-or-later
//! Parser for `adipls.c.pruned.in` (`adipls/adipack.c/adipls/adipls.c.d.f:499-1208`).

use std::fs;
use std::path::Path;

use crate::error::AdiplsError;

use super::lexer::{
    apply_f64, apply_i32, check_no_extra_values, next_line,
    parse_fortran_record, parse_i32_token,
};
use super::{
    AdiFileUnit, AdiplsCstControls, AdiplsDgnControls, AdiplsDsnControls,
    AdiplsInput, AdiplsIntControls, AdiplsModControls, AdiplsOscControls,
    AdiplsOutControls, AdiplsRotControls, CntrdSections,
};

/// Parse an `adipls.c.pruned.in` file from disk.
///
/// # Errors
/// Returns [`AdiplsError::Io`] on read failure or [`AdiplsError::Parse`] on
/// malformed contents.
pub fn parse_adipls_pruned_file(
    path: &Path,
) -> Result<AdiplsInput, AdiplsError> {
    let text = fs::read_to_string(path).map_err(|e| AdiplsError::Io {
        path: Some(path.display().to_string()),
        message: e.to_string(),
    })?;
    parse_adipls_pruned_in(&text)
}

/// Parse the contents of `adipls.c.pruned.in` using exact Fortran
/// `ofiles` + `adipls` record order (`adipls.c.d.f:1065-1204`).
///
/// # Errors
/// Returns [`AdiplsError::Parse`] when required records are missing, `cntrd`
/// selects zero executable sections, or any field fails integer/float parsing.
pub fn parse_adipls_pruned_in(text: &str) -> Result<AdiplsInput, AdiplsError> {
    const KIND: &str = "adipls.c.pruned.in";
    let lines: Vec<(usize, &str)> =
        text.lines().enumerate().map(|(i, s)| (i + 1, s)).collect();
    let mut cursor = 0_usize;
    let input = parse_first_set(&lines, &mut cursor)?;
    for &(lineno, trailing) in &lines[cursor..] {
        if !trailing.trim().is_empty() {
            return Err(AdiplsError::Parse {
                kind: KIND,
                line: lineno,
                message: format!(
                    "unexpected trailing data after cntrd sections: '{trailing}'"
                ),
            });
        }
    }
    Ok(input)
}

/// The standard input of the standalone program as `adipls` reads it
/// (`adipls.c.d.f:1065-1204`): `ofiles`, then the first parameter set,
/// and the next line, which label 6 reads as the next `cntrd`
/// (`read(istdin,'(a)',end=85)`, `:1079`); `None` at end of file.
///
/// # Errors
/// As [`parse_adipls_pruned_in`], without the check for trailing data.
pub fn parse_adipls_pruned_in_first(
    text: &str,
) -> Result<(AdiplsInput, Option<&str>), AdiplsError> {
    let lines: Vec<(usize, &str)> =
        text.lines().enumerate().map(|(i, s)| (i + 1, s)).collect();
    let mut cursor = 0_usize;
    let input = parse_first_set(&lines, &mut cursor)?;
    Ok((input, lines.get(cursor).map(|&(_, l)| l)))
}

fn parse_first_set(
    lines: &[(usize, &str)],
    cursor: &mut usize,
) -> Result<AdiplsInput, AdiplsError> {
    const KIND: &str = "adipls.c.pruned.in";

    let files = parse_ofiles_block(lines, cursor, KIND)?;

    let (cntrd_line, cntrd_str) = next_line(lines, cursor, KIND, "cntrd line")?;
    // `read(istdin,'(a)') cntrd` into `character cntrd*50`
    // (`adipls.c.d.f:24, 1079`): the first 50 characters of the line.
    let cntrd_raw: String = cntrd_str.chars().take(50).collect::<String>();
    let cntrd_raw = cntrd_raw.trim_end().to_owned();
    let cntrd = CntrdSections::from_cntrd(&cntrd_raw);
    if !cntrd.has_executable_section() {
        return Err(AdiplsError::Parse {
            kind: KIND,
            line: cntrd_line,
            message: format!(
                "cntrd '{cntrd_raw}' selects no executable section"
            ),
        });
    }

    let dsn = if cntrd.dsn {
        parse_dsn_section(lines, cursor, KIND)?
    } else {
        AdiplsDsnControls::default()
    };
    let mod_ctrl = if cntrd.model {
        parse_mod_section(lines, cursor, KIND)?
    } else {
        AdiplsModControls::default()
    };
    let osc = if cntrd.osc {
        parse_osc_section(lines, cursor, KIND)?
    } else {
        AdiplsOscControls::default()
    };
    let rot = if cntrd.rot {
        parse_rot_section(lines, cursor, KIND)?
    } else {
        AdiplsRotControls::default()
    };
    let cst = if cntrd.cst {
        parse_cst_section(lines, cursor, KIND)?
    } else {
        AdiplsCstControls::default()
    };
    let int_ctrl = if cntrd.int {
        parse_int_section(lines, cursor, KIND)?
    } else {
        AdiplsIntControls::default()
    };
    let out = if cntrd.out {
        parse_out_section(lines, cursor, KIND)?
    } else {
        AdiplsOutControls::default()
    };
    let dgn = if cntrd.dgn {
        parse_dgn_section(lines, cursor, KIND)?
    } else {
        AdiplsDgnControls::default()
    };

    Ok(AdiplsInput {
        files,
        cntrd_raw,
        cntrd,
        dsn,
        mod_ctrl,
        osc,
        rot,
        cst,
        int_ctrl,
        out,
        dgn,
    })
}

fn parse_ofiles_block(
    lines: &[(usize, &str)],
    cursor: &mut usize,
    kind: &'static str,
) -> Result<Vec<AdiFileUnit>, AdiplsError> {
    // `10 read(istdin,*,end=30) idsin, filein` (`adipls/adipack.c/gensr/ofiles.c.f:61`): a
    // list-directed read takes values across records and ignores the rest
    // of the record where it completes; end of input ends the list
    // (`end=30`), and a null value leaves the variable as the previous read
    // set it.
    let mut files = Vec::new();
    let mut idsin: Option<i32> = None;
    let mut filein: Option<String> = None;
    loop {
        let mut slots: Vec<(usize, Option<String>)> = Vec::new();
        while slots.len() < 2 {
            if *cursor >= lines.len() {
                return Ok(files);
            }
            let (lineno, line) = lines[*cursor];
            *cursor += 1;
            for slot in parse_fortran_record(line, kind, lineno)? {
                slots.push((lineno, slot));
            }
        }
        let (ln0, ref v0) = slots[0];
        if let Some(tok) = v0 {
            idsin = Some(parse_i32_token(tok, kind, ln0)?);
        }
        let (ln1, ref v1) = slots[1];
        if let Some(tok) = v1 {
            filein = Some(tok.clone());
        }
        // Null values on the first read leave the unsaved locals `idsin`,
        // `filein` unset, which is undefined (#169).
        let unit = idsin.ok_or_else(|| AdiplsError::Parse {
            kind,
            line: ln0,
            message: String::from(
                "null unit number on the first ofiles read leaves idsin \
                 unset (adipls/adipack.c/gensr/ofiles.c.f:61), which is undefined (#169)",
            ),
        })?;
        if unit < 0 {
            return Ok(files);
        }
        let raw_path = filein.clone().ok_or_else(|| AdiplsError::Parse {
            kind,
            line: ln1,
            message: String::from(
                "null file name on the first ofiles read leaves filein \
                 unset (adipls/adipack.c/gensr/ofiles.c.f:61), which is undefined (#169)",
            ),
        })?;
        // `if(filein.eq.'0') filein='/dev/null'` (`ofiles.c.f:66-68`).
        let path = if raw_path.trim_end() == "0" {
            filein = Some(String::from("/dev/null"));
            String::from("/dev/null")
        } else {
            raw_path
        };
        files.push(AdiFileUnit { unit, path });
    }
}

fn parse_dsn_section(
    lines: &[(usize, &str)],
    cursor: &mut usize,
    kind: &'static str,
) -> Result<AdiplsDsnControls, AdiplsError> {
    let mut dsn = AdiplsDsnControls::default();
    let (ln, raw) = next_line(lines, cursor, kind, "dsn unit numbers")?;
    let slots = parse_fortran_record(raw, kind, ln)?;
    check_no_extra_values(&slots, 6, kind, ln)?;
    apply_i32(&slots, 0, &mut dsn.idsgsm, kind, ln)?;
    apply_i32(&slots, 1, &mut dsn.idsssm, kind, ln)?;
    apply_i32(&slots, 2, &mut dsn.idsefn, kind, ln)?;
    apply_i32(&slots, 3, &mut dsn.idsrkr, kind, ln)?;
    apply_i32(&slots, 4, &mut dsn.idsgkr, kind, ln)?;
    apply_i32(&slots, 5, &mut dsn.idslog, kind, ln)?;
    Ok(dsn)
}

fn parse_mod_section(
    lines: &[(usize, &str)],
    cursor: &mut usize,
    kind: &'static str,
) -> Result<AdiplsModControls, AdiplsError> {
    let mut mod_ctrl = AdiplsModControls::default();
    let (ln1, raw1) = next_line(lines, cursor, kind, "mod record 1")?;
    let s1 = parse_fortran_record(raw1, kind, ln1)?;
    check_no_extra_values(&s1, 5, kind, ln1)?;
    apply_i32(&s1, 0, &mut mod_ctrl.ifind, kind, ln1)?;
    apply_f64(&s1, 1, &mut mod_ctrl.xmod, kind, ln1)?;
    apply_i32(&s1, 2, &mut mod_ctrl.imlds, kind, ln1)?;
    apply_i32(&s1, 3, &mut mod_ctrl.in_step, kind, ln1)?;
    apply_i32(&s1, 4, &mut mod_ctrl.nprmod, kind, ln1)?;

    let (ln2, raw2) = next_line(lines, cursor, kind, "mod record 2")?;
    let s2 = parse_fortran_record(raw2, kind, ln2)?;
    check_no_extra_values(&s2, 3, kind, ln2)?;
    apply_f64(&s2, 0, &mut mod_ctrl.xtrnct, kind, ln2)?;
    apply_i32(&s2, 1, &mut mod_ctrl.ntrnsf, kind, ln2)?;
    apply_i32(&s2, 2, &mut mod_ctrl.imdmod, kind, ln2)?;
    Ok(mod_ctrl)
}

fn parse_osc_section(
    lines: &[(usize, &str)],
    cursor: &mut usize,
    kind: &'static str,
) -> Result<AdiplsOscControls, AdiplsError> {
    let mut osc = AdiplsOscControls::default();
    let (ln1, raw1) = next_line(lines, cursor, kind, "osc record 1")?;
    let s1 = parse_fortran_record(raw1, kind, ln1)?;
    check_no_extra_values(&s1, 8, kind, ln1)?;
    apply_f64(&s1, 0, &mut osc.el, kind, ln1)?;
    apply_i32(&s1, 1, &mut osc.nsel, kind, ln1)?;
    apply_f64(&s1, 2, &mut osc.els1, kind, ln1)?;
    apply_f64(&s1, 3, &mut osc.dels, kind, ln1)?;
    apply_f64(&s1, 4, &mut osc.dfsig1, kind, ln1)?;
    apply_f64(&s1, 5, &mut osc.dfsig2, kind, ln1)?;
    apply_i32(&s1, 6, &mut osc.nsig1, kind, ln1)?;
    apply_i32(&s1, 7, &mut osc.nsig2, kind, ln1)?;

    let (ln2, raw2) = next_line(lines, cursor, kind, "osc record 2")?;
    let s2 = parse_fortran_record(raw2, kind, ln2)?;
    check_no_extra_values(&s2, 5, kind, ln2)?;
    apply_i32(&s2, 0, &mut osc.itrsig, kind, ln2)?;
    apply_f64(&s2, 1, &mut osc.sig1, kind, ln2)?;
    apply_i32(&s2, 2, &mut osc.istsig, kind, ln2)?;
    apply_i32(&s2, 3, &mut osc.inomd1, kind, ln2)?;
    apply_i32(&s2, 4, &mut osc.itrds, kind, ln2)?;

    let (ln3, raw3) = next_line(lines, cursor, kind, "osc record 3")?;
    let s3 = parse_fortran_record(raw3, kind, ln3)?;
    check_no_extra_values(&s3, 4, kind, ln3)?;
    apply_f64(&s3, 0, &mut osc.dfsig, kind, ln3)?;
    apply_i32(&s3, 1, &mut osc.nsig, kind, ln3)?;
    apply_i32(&s3, 2, &mut osc.iscan, kind, ln3)?;
    apply_f64(&s3, 3, &mut osc.sig2, kind, ln3)?;

    let (ln4, raw4) = next_line(lines, cursor, kind, "osc record 4")?;
    let s4 = parse_fortran_record(raw4, kind, ln4)?;
    check_no_extra_values(&s4, 4, kind, ln4)?;
    apply_f64(&s4, 0, &mut osc.eltrw1, kind, ln4)?;
    apply_f64(&s4, 1, &mut osc.eltrw2, kind, ln4)?;
    apply_f64(&s4, 2, &mut osc.sgtrw1, kind, ln4)?;
    apply_f64(&s4, 3, &mut osc.sgtrw2, kind, ln4)?;
    Ok(osc)
}

fn parse_rot_section(
    lines: &[(usize, &str)],
    cursor: &mut usize,
    kind: &'static str,
) -> Result<AdiplsRotControls, AdiplsError> {
    let mut rot = AdiplsRotControls::default();
    let (ln, raw) = next_line(lines, cursor, kind, "rot record")?;
    let s = parse_fortran_record(raw, kind, ln)?;
    check_no_extra_values(&s, 5, kind, ln)?;
    apply_i32(&s, 0, &mut rot.irotsl, kind, ln)?;
    apply_f64(&s, 1, &mut rot.em, kind, ln)?;
    apply_i32(&s, 2, &mut rot.nsem, kind, ln)?;
    apply_f64(&s, 3, &mut rot.ems1, kind, ln)?;
    apply_f64(&s, 4, &mut rot.dems, kind, ln)?;
    Ok(rot)
}

fn parse_cst_section(
    lines: &[(usize, &str)],
    cursor: &mut usize,
    kind: &'static str,
) -> Result<AdiplsCstControls, AdiplsError> {
    let mut cst = AdiplsCstControls::default();
    let (ln, raw) = next_line(lines, cursor, kind, "cst record")?;
    let s = parse_fortran_record(raw, kind, ln)?;
    check_no_extra_values(&s, 1, kind, ln)?;
    apply_f64(&s, 0, &mut cst.cgrav, kind, ln)?;
    Ok(cst)
}

fn parse_int_section(
    lines: &[(usize, &str)],
    cursor: &mut usize,
    kind: &'static str,
) -> Result<AdiplsIntControls, AdiplsError> {
    let mut int_ctrl = AdiplsIntControls::default();
    let (ln1, raw1) = next_line(lines, cursor, kind, "int record 1")?;
    let s1 = parse_fortran_record(raw1, kind, ln1)?;
    check_no_extra_values(&s1, 4, kind, ln1)?;
    apply_i32(&s1, 0, &mut int_ctrl.iplneq, kind, ln1)?;
    apply_i32(&s1, 1, &mut int_ctrl.iturpr, kind, ln1)?;
    apply_i32(&s1, 2, &mut int_ctrl.icow, kind, ln1)?;
    apply_f64(&s1, 3, &mut int_ctrl.alb, kind, ln1)?;

    let (ln2, raw2) = next_line(lines, cursor, kind, "int record 2")?;
    let s2 = parse_fortran_record(raw2, kind, ln2)?;
    check_no_extra_values(&s2, 4, kind, ln2)?;
    apply_i32(&s2, 0, &mut int_ctrl.istsbc, kind, ln2)?;
    apply_f64(&s2, 1, &mut int_ctrl.fctsbc, kind, ln2)?;
    apply_i32(&s2, 2, &mut int_ctrl.ibotbc, kind, ln2)?;
    apply_f64(&s2, 3, &mut int_ctrl.fcttbc, kind, ln2)?;

    let (ln3, raw3) = next_line(lines, cursor, kind, "int record 3")?;
    let s3 = parse_fortran_record(raw3, kind, ln3)?;
    check_no_extra_values(&s3, 8, kind, ln3)?;
    apply_i32(&s3, 0, &mut int_ctrl.mdintg, kind, ln3)?;
    apply_i32(&s3, 1, &mut int_ctrl.iriche, kind, ln3)?;
    apply_f64(&s3, 2, &mut int_ctrl.xfit, kind, ln3)?;
    apply_f64(&s3, 3, &mut int_ctrl.fcnorm, kind, ln3)?;
    apply_f64(&s3, 4, &mut int_ctrl.eps, kind, ln3)?;
    apply_f64(&s3, 5, &mut int_ctrl.epssol, kind, ln3)?;
    apply_i32(&s3, 6, &mut int_ctrl.itmax, kind, ln3)?;
    apply_f64(&s3, 7, &mut int_ctrl.dsigre, kind, ln3)?;

    let (ln4, raw4) = next_line(lines, cursor, kind, "int record 4")?;
    let s4 = parse_fortran_record(raw4, kind, ln4)?;
    check_no_extra_values(&s4, 6, kind, ln4)?;
    apply_f64(&s4, 0, &mut int_ctrl.fsig, kind, ln4)?;
    apply_f64(&s4, 1, &mut int_ctrl.dsigmx, kind, ln4)?;
    apply_i32(&s4, 2, &mut int_ctrl.irsevn, kind, ln4)?;
    apply_f64(&s4, 3, &mut int_ctrl.xmnevn, kind, ln4)?;
    apply_i32(&s4, 4, &mut int_ctrl.nftmax, kind, ln4)?;
    apply_i32(&s4, 5, &mut int_ctrl.itsord, kind, ln4)?;
    Ok(int_ctrl)
}

fn parse_out_section(
    lines: &[(usize, &str)],
    cursor: &mut usize,
    kind: &'static str,
) -> Result<AdiplsOutControls, AdiplsError> {
    let mut out = AdiplsOutControls::default();
    let (ln1, raw1) = next_line(lines, cursor, kind, "out record 1")?;
    let s1 = parse_fortran_record(raw1, kind, ln1)?;
    check_no_extra_values(&s1, 5, kind, ln1)?;
    apply_i32(&s1, 0, &mut out.istdpr, kind, ln1)?;
    apply_i32(&s1, 1, &mut out.nout, kind, ln1)?;
    apply_i32(&s1, 2, &mut out.nprcen, kind, ln1)?;
    apply_i32(&s1, 3, &mut out.irsord, kind, ln1)?;
    apply_i32(&s1, 4, &mut out.iekinr, kind, ln1)?;

    let (ln2, raw2) = next_line(lines, cursor, kind, "out record 2")?;
    let s2 = parse_fortran_record(raw2, kind, ln2)?;
    check_no_extra_values(&s2, 5, kind, ln2)?;
    apply_i32(&s2, 0, &mut out.iper, kind, ln2)?;
    apply_i32(&s2, 1, &mut out.ivarf, kind, ln2)?;
    apply_i32(&s2, 2, &mut out.kvarf, kind, ln2)?;
    apply_i32(&s2, 3, &mut out.npvarf, kind, ln2)?;
    apply_i32(&s2, 4, &mut out.nfmode, kind, ln2)?;

    let (ln3, raw3) = next_line(lines, cursor, kind, "out record 3")?;
    let s3 = parse_fortran_record(raw3, kind, ln3)?;
    check_no_extra_values(&s3, 5, kind, ln3)?;
    apply_i32(&s3, 0, &mut out.irotkr, kind, ln3)?;
    apply_i32(&s3, 1, &mut out.nprtkr, kind, ln3)?;
    apply_i32(&s3, 2, &mut out.igm1kr, kind, ln3)?;
    apply_i32(&s3, 3, &mut out.npgmkr, kind, ln3)?;
    apply_i32(&s3, 4, &mut out.ispcpr, kind, ln3)?;

    let (ln4, raw4) = next_line(lines, cursor, kind, "out record 4")?;
    let s4 = parse_fortran_record(raw4, kind, ln4)?;
    check_no_extra_values(&s4, 9, kind, ln4)?;
    apply_i32(&s4, 0, &mut out.icaswn, kind, ln4)?;
    apply_f64(&s4, 1, &mut out.sigwn1, kind, ln4)?;
    apply_f64(&s4, 2, &mut out.sigwn2, kind, ln4)?;
    apply_f64(&s4, 3, &mut out.frqwn1, kind, ln4)?;
    apply_f64(&s4, 4, &mut out.frqwn2, kind, ln4)?;
    apply_i32(&s4, 5, &mut out.iorwn1, kind, ln4)?;
    apply_i32(&s4, 6, &mut out.iorwn2, kind, ln4)?;
    apply_f64(&s4, 7, &mut out.frlwn1, kind, ln4)?;
    apply_f64(&s4, 8, &mut out.frlwn2, kind, ln4)?;
    Ok(out)
}

fn parse_dgn_section(
    lines: &[(usize, &str)],
    cursor: &mut usize,
    kind: &'static str,
) -> Result<AdiplsDgnControls, AdiplsError> {
    let mut dgn = AdiplsDgnControls::default();
    let (ln1, raw1) = next_line(lines, cursor, kind, "dgn record 1")?;
    let s1 = parse_fortran_record(raw1, kind, ln1)?;
    check_no_extra_values(&s1, 5, kind, ln1)?;
    apply_i32(&s1, 0, &mut dgn.itssol, kind, ln1)?;
    apply_i32(&s1, 1, &mut dgn.idgtss, kind, ln1)?;
    apply_i32(&s1, 2, &mut dgn.moddet, kind, ln1)?;
    apply_i32(&s1, 3, &mut dgn.iprdet, kind, ln1)?;
    apply_i32(&s1, 4, &mut dgn.npout, kind, ln1)?;

    let (ln2, raw2) = next_line(lines, cursor, kind, "dgn record 2")?;
    let s2 = parse_fortran_record(raw2, kind, ln2)?;
    check_no_extra_values(&s2, 4, kind, ln2)?;
    apply_i32(&s2, 0, &mut dgn.imstsl, kind, ln2)?;
    apply_i32(&s2, 1, &mut dgn.imissl, kind, ln2)?;
    apply_i32(&s2, 2, &mut dgn.imjssl, kind, ln2)?;
    apply_i32(&s2, 3, &mut dgn.idgnrk, kind, ln2)?;
    Ok(dgn)
}
