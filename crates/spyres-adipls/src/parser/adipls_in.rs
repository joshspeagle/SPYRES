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

/// Line cursor over pruned `adipls` standard input (`adipls.c.d.f:1065-1208`).
#[derive(Debug, Clone)]
pub struct PrunedInputCursor<'a> {
    lines: Vec<(usize, &'a str)>,
    cursor: usize,
}

impl<'a> PrunedInputCursor<'a> {
    /// Consume and return the next raw line from standard input (`read(istdin,'(a)')`),
    /// returning `None` at EOF.
    pub fn next_line_raw(&mut self) -> Option<(usize, &'a str)> {
        let item = *self.lines.get(self.cursor)?;
        self.cursor += 1;
        Some(item)
    }

    /// Parse only the `cntrd` selector header for the next `label 6` parameter set.
    pub(crate) fn begin_next_paramset_cntrd(
        &mut self,
    ) -> Option<(String, CntrdSections, bool)> {
        let (_ln, raw_cntrd) = self.next_line_raw()?;
        let cntrd_50: String = raw_cntrd.chars().take(50).collect();
        let cntrd_trimmed = cntrd_50.trim_end().to_owned();
        let cntrd = CntrdSections::from_cntrd(&cntrd_trimmed);
        Some((cntrd_50, cntrd, cntrd.has_executable_section()))
    }

    /// Parse the next parameter set (`label 6`, `adipls.c.d.f:1079-1206`)
    /// updating only the sections enabled by the new `cntrd` and preserving
    /// previously loaded field values when a field has a comma null/`/` or
    /// its section is omitted.
    ///
    /// Returns `Ok(None)` at EOF (`end=85`, `ierr_param = 0`), `Ok(Some((raw_cntrd, false)))`
    /// when `cntrd` selects zero executable sections (`ircmod+ircosc+irccst+ircint+ircout+ircdgn == 0`),
    /// or `Ok(Some((raw_cntrd, true)))` after applying the new sections.
    ///
    /// # Errors
    /// Returns [`AdiplsError::Parse`] if a selected section record is missing or
    /// contains malformed numeric tokens.
    pub fn read_next_paramset(
        &mut self,
        input: &mut AdiplsInput,
    ) -> Result<Option<(String, bool)>, AdiplsError> {
        const KIND: &str = "adipls.c.pruned.in";
        let Some((_ln, raw_cntrd)) = self.next_line_raw() else {
            return Ok(None);
        };
        let cntrd_50: String = raw_cntrd.chars().take(50).collect();
        let cntrd_trimmed = cntrd_50.trim_end().to_owned();
        let cntrd = CntrdSections::from_cntrd(&cntrd_trimmed);
        if !cntrd.has_executable_section() {
            return Ok(Some((cntrd_50, false)));
        }
        input.cntrd_raw = cntrd_trimmed;
        input.cntrd = cntrd;
        read_sections_into(&self.lines, &mut self.cursor, KIND, cntrd, input)?;
        Ok(Some((cntrd_50, true)))
    }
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

/// Parse `ofiles` and the first parameter set, returning the remaining
/// standard-input cursor for parameter-set looping (`go to 6`) and any auxiliary
/// line reads (`set_rotation` / `obsrot_file`).
///
/// # Errors
/// Propagates any error of [`parse_adipls_pruned_in_first`].
pub fn parse_adipls_pruned_stream(
    text: &str,
) -> Result<(AdiplsInput, PrunedInputCursor<'_>), AdiplsError> {
    let lines: Vec<(usize, &str)> =
        text.lines().enumerate().map(|(i, s)| (i + 1, s)).collect();
    let mut cursor = 0_usize;
    let input = parse_first_set(&lines, &mut cursor)?;
    Ok((input, PrunedInputCursor { lines, cursor }))
}

/// Single parameter-section input record in label 6 Fortran read order
/// (`adipls.c.d.f:1100-1208`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParamRecord {
    Dsn,
    Mod1,
    Mod2,
    Osc1,
    Osc2,
    Osc3,
    Osc4,
    Rot,
    Cst,
    Int1,
    Int2,
    Int3,
    Int4,
    Out1,
    Out2,
    Out3,
    Out4,
    Dgn1,
    Dgn2,
}

impl ParamRecord {
    pub(crate) fn for_sections(s: CntrdSections) -> Vec<Self> {
        let mut recs = Vec::new();
        if s.dsn {
            recs.push(Self::Dsn);
        }
        if s.model {
            recs.extend([Self::Mod1, Self::Mod2]);
        }
        if s.osc {
            recs.extend([Self::Osc1, Self::Osc2, Self::Osc3, Self::Osc4]);
        }
        if s.rot {
            recs.push(Self::Rot);
        }
        if s.cst {
            recs.push(Self::Cst);
        }
        if s.int {
            recs.extend([Self::Int1, Self::Int2, Self::Int3, Self::Int4]);
        }
        if s.out {
            recs.extend([Self::Out1, Self::Out2, Self::Out3, Self::Out4]);
        }
        if s.dgn {
            recs.extend([Self::Dgn1, Self::Dgn2]);
        }
        recs
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Dsn => "dsn unit numbers",
            Self::Mod1 => "mod record 1",
            Self::Mod2 => "mod record 2",
            Self::Osc1 => "osc record 1",
            Self::Osc2 => "osc record 2",
            Self::Osc3 => "osc record 3",
            Self::Osc4 => "osc record 4",
            Self::Rot => "rot record",
            Self::Cst => "cst record",
            Self::Int1 => "int record 1",
            Self::Int2 => "int record 2",
            Self::Int3 => "int record 3",
            Self::Int4 => "int record 4",
            Self::Out1 => "out record 1",
            Self::Out2 => "out record 2",
            Self::Out3 => "out record 3",
            Self::Out4 => "out record 4",
            Self::Dgn1 => "dgn record 1",
            Self::Dgn2 => "dgn record 2",
        }
    }

    pub(crate) fn apply_line(
        self,
        ln: usize,
        raw: &str,
        kind: &'static str,
        input: &mut AdiplsInput,
    ) -> Result<(), AdiplsError> {
        let s = parse_fortran_record(raw, kind, ln)?;
        match self {
            Self::Dsn => apply_dsn_record(&s, kind, ln, input),
            Self::Mod1 | Self::Mod2 => self.apply_mod_record(&s, kind, ln, input),
            Self::Osc1 | Self::Osc2 | Self::Osc3 | Self::Osc4 => {
                self.apply_osc_record(&s, kind, ln, input)
            }
            Self::Rot => apply_rot_record(&s, kind, ln, input),
            Self::Cst => {
                check_no_extra_values(&s, 1, kind, ln)?;
                apply_f64(&s, 0, &mut input.cst.cgrav, kind, ln)
            }
            Self::Int1 | Self::Int2 | Self::Int3 | Self::Int4 => {
                self.apply_int_record(&s, kind, ln, input)
            }
            Self::Out1 | Self::Out2 | Self::Out3 | Self::Out4 => {
                self.apply_out_record(&s, kind, ln, input)
            }
            Self::Dgn1 | Self::Dgn2 => self.apply_dgn_record(&s, kind, ln, input),
        }
    }

    fn apply_mod_record(
        self,
        s: &[Option<String>],
        kind: &'static str,
        ln: usize,
        input: &mut AdiplsInput,
    ) -> Result<(), AdiplsError> {
        match self {
            Self::Mod1 => {
                check_no_extra_values(s, 5, kind, ln)?;
                apply_i32(s, 0, &mut input.mod_ctrl.ifind, kind, ln)?;
                apply_f64(s, 1, &mut input.mod_ctrl.xmod, kind, ln)?;
                apply_i32(s, 2, &mut input.mod_ctrl.imlds, kind, ln)?;
                apply_i32(s, 3, &mut input.mod_ctrl.in_step, kind, ln)?;
                apply_i32(s, 4, &mut input.mod_ctrl.nprmod, kind, ln)?;
            }
            Self::Mod2 => {
                check_no_extra_values(s, 3, kind, ln)?;
                apply_f64(s, 0, &mut input.mod_ctrl.xtrnct, kind, ln)?;
                apply_i32(s, 1, &mut input.mod_ctrl.ntrnsf, kind, ln)?;
                apply_i32(s, 2, &mut input.mod_ctrl.imdmod, kind, ln)?;
            }
            _ => unreachable!("non-mod record"),
        }
        Ok(())
    }

    fn apply_osc_record(
        self,
        s: &[Option<String>],
        kind: &'static str,
        ln: usize,
        input: &mut AdiplsInput,
    ) -> Result<(), AdiplsError> {
        match self {
            Self::Osc1 => {
                check_no_extra_values(s, 8, kind, ln)?;
                apply_f64(s, 0, &mut input.osc.el, kind, ln)?;
                apply_i32(s, 1, &mut input.osc.nsel, kind, ln)?;
                apply_f64(s, 2, &mut input.osc.els1, kind, ln)?;
                apply_f64(s, 3, &mut input.osc.dels, kind, ln)?;
                apply_f64(s, 4, &mut input.osc.dfsig1, kind, ln)?;
                apply_f64(s, 5, &mut input.osc.dfsig2, kind, ln)?;
                apply_i32(s, 6, &mut input.osc.nsig1, kind, ln)?;
                apply_i32(s, 7, &mut input.osc.nsig2, kind, ln)?;
            }
            Self::Osc2 => {
                check_no_extra_values(s, 5, kind, ln)?;
                apply_i32(s, 0, &mut input.osc.itrsig, kind, ln)?;
                apply_f64(s, 1, &mut input.osc.sig1, kind, ln)?;
                apply_i32(s, 2, &mut input.osc.istsig, kind, ln)?;
                apply_i32(s, 3, &mut input.osc.inomd1, kind, ln)?;
                apply_i32(s, 4, &mut input.osc.itrds, kind, ln)?;
            }
            Self::Osc3 => {
                check_no_extra_values(s, 4, kind, ln)?;
                apply_f64(s, 0, &mut input.osc.dfsig, kind, ln)?;
                apply_i32(s, 1, &mut input.osc.nsig, kind, ln)?;
                apply_i32(s, 2, &mut input.osc.iscan, kind, ln)?;
                apply_f64(s, 3, &mut input.osc.sig2, kind, ln)?;
            }
            Self::Osc4 => {
                check_no_extra_values(s, 4, kind, ln)?;
                apply_f64(s, 0, &mut input.osc.eltrw1, kind, ln)?;
                apply_f64(s, 1, &mut input.osc.eltrw2, kind, ln)?;
                apply_f64(s, 2, &mut input.osc.sgtrw1, kind, ln)?;
                apply_f64(s, 3, &mut input.osc.sgtrw2, kind, ln)?;
            }
            _ => unreachable!("non-osc record"),
        }
        Ok(())
    }

    fn apply_int_record(
        self,
        s: &[Option<String>],
        kind: &'static str,
        ln: usize,
        input: &mut AdiplsInput,
    ) -> Result<(), AdiplsError> {
        match self {
            Self::Int1 => {
                check_no_extra_values(s, 4, kind, ln)?;
                apply_i32(s, 0, &mut input.int_ctrl.iplneq, kind, ln)?;
                apply_i32(s, 1, &mut input.int_ctrl.iturpr, kind, ln)?;
                apply_i32(s, 2, &mut input.int_ctrl.icow, kind, ln)?;
                apply_f64(s, 3, &mut input.int_ctrl.alb, kind, ln)?;
            }
            Self::Int2 => {
                check_no_extra_values(s, 4, kind, ln)?;
                apply_i32(s, 0, &mut input.int_ctrl.istsbc, kind, ln)?;
                apply_f64(s, 1, &mut input.int_ctrl.fctsbc, kind, ln)?;
                apply_i32(s, 2, &mut input.int_ctrl.ibotbc, kind, ln)?;
                apply_f64(s, 3, &mut input.int_ctrl.fcttbc, kind, ln)?;
            }
            Self::Int3 => {
                check_no_extra_values(s, 8, kind, ln)?;
                apply_i32(s, 0, &mut input.int_ctrl.mdintg, kind, ln)?;
                apply_i32(s, 1, &mut input.int_ctrl.iriche, kind, ln)?;
                apply_f64(s, 2, &mut input.int_ctrl.xfit, kind, ln)?;
                apply_f64(s, 3, &mut input.int_ctrl.fcnorm, kind, ln)?;
                apply_f64(s, 4, &mut input.int_ctrl.eps, kind, ln)?;
                apply_f64(s, 5, &mut input.int_ctrl.epssol, kind, ln)?;
                apply_i32(s, 6, &mut input.int_ctrl.itmax, kind, ln)?;
                apply_f64(s, 7, &mut input.int_ctrl.dsigre, kind, ln)?;
            }
            Self::Int4 => {
                check_no_extra_values(s, 6, kind, ln)?;
                apply_f64(s, 0, &mut input.int_ctrl.fsig, kind, ln)?;
                apply_f64(s, 1, &mut input.int_ctrl.dsigmx, kind, ln)?;
                apply_i32(s, 2, &mut input.int_ctrl.irsevn, kind, ln)?;
                apply_f64(s, 3, &mut input.int_ctrl.xmnevn, kind, ln)?;
                apply_i32(s, 4, &mut input.int_ctrl.nftmax, kind, ln)?;
                apply_i32(s, 5, &mut input.int_ctrl.itsord, kind, ln)?;
            }
            _ => unreachable!("non-int record"),
        }
        Ok(())
    }

    fn apply_out_record(
        self,
        s: &[Option<String>],
        kind: &'static str,
        ln: usize,
        input: &mut AdiplsInput,
    ) -> Result<(), AdiplsError> {
        match self {
            Self::Out1 => {
                check_no_extra_values(s, 5, kind, ln)?;
                apply_i32(s, 0, &mut input.out.istdpr, kind, ln)?;
                apply_i32(s, 1, &mut input.out.nout, kind, ln)?;
                apply_i32(s, 2, &mut input.out.nprcen, kind, ln)?;
                apply_i32(s, 3, &mut input.out.irsord, kind, ln)?;
                apply_i32(s, 4, &mut input.out.iekinr, kind, ln)?;
            }
            Self::Out2 => {
                check_no_extra_values(s, 5, kind, ln)?;
                apply_i32(s, 0, &mut input.out.iper, kind, ln)?;
                apply_i32(s, 1, &mut input.out.ivarf, kind, ln)?;
                apply_i32(s, 2, &mut input.out.kvarf, kind, ln)?;
                apply_i32(s, 3, &mut input.out.npvarf, kind, ln)?;
                apply_i32(s, 4, &mut input.out.nfmode, kind, ln)?;
            }
            Self::Out3 => {
                check_no_extra_values(s, 5, kind, ln)?;
                apply_i32(s, 0, &mut input.out.irotkr, kind, ln)?;
                apply_i32(s, 1, &mut input.out.nprtkr, kind, ln)?;
                apply_i32(s, 2, &mut input.out.igm1kr, kind, ln)?;
                apply_i32(s, 3, &mut input.out.npgmkr, kind, ln)?;
                apply_i32(s, 4, &mut input.out.ispcpr, kind, ln)?;
            }
            Self::Out4 => {
                check_no_extra_values(s, 9, kind, ln)?;
                apply_i32(s, 0, &mut input.out.icaswn, kind, ln)?;
                apply_f64(s, 1, &mut input.out.sigwn1, kind, ln)?;
                apply_f64(s, 2, &mut input.out.sigwn2, kind, ln)?;
                apply_f64(s, 3, &mut input.out.frqwn1, kind, ln)?;
                apply_f64(s, 4, &mut input.out.frqwn2, kind, ln)?;
                apply_i32(s, 5, &mut input.out.iorwn1, kind, ln)?;
                apply_i32(s, 6, &mut input.out.iorwn2, kind, ln)?;
                apply_f64(s, 7, &mut input.out.frlwn1, kind, ln)?;
                apply_f64(s, 8, &mut input.out.frlwn2, kind, ln)?;
            }
            _ => unreachable!("non-out record"),
        }
        Ok(())
    }

    fn apply_dgn_record(
        self,
        s: &[Option<String>],
        kind: &'static str,
        ln: usize,
        input: &mut AdiplsInput,
    ) -> Result<(), AdiplsError> {
        match self {
            Self::Dgn1 => {
                check_no_extra_values(s, 5, kind, ln)?;
                apply_i32(s, 0, &mut input.dgn.itssol, kind, ln)?;
                apply_i32(s, 1, &mut input.dgn.idgtss, kind, ln)?;
                apply_i32(s, 2, &mut input.dgn.moddet, kind, ln)?;
                apply_i32(s, 3, &mut input.dgn.iprdet, kind, ln)?;
                apply_i32(s, 4, &mut input.dgn.npout, kind, ln)?;
            }
            Self::Dgn2 => {
                check_no_extra_values(s, 4, kind, ln)?;
                apply_i32(s, 0, &mut input.dgn.imstsl, kind, ln)?;
                apply_i32(s, 1, &mut input.dgn.imissl, kind, ln)?;
                apply_i32(s, 2, &mut input.dgn.imjssl, kind, ln)?;
                apply_i32(s, 3, &mut input.dgn.idgnrk, kind, ln)?;
            }
            _ => unreachable!("non-dgn record"),
        }
        Ok(())
    }
}

fn apply_dsn_record(
    s: &[Option<String>],
    kind: &'static str,
    ln: usize,
    input: &mut AdiplsInput,
) -> Result<(), AdiplsError> {
    check_no_extra_values(s, 6, kind, ln)?;
    apply_i32(s, 0, &mut input.dsn.idsgsm, kind, ln)?;
    apply_i32(s, 1, &mut input.dsn.idsssm, kind, ln)?;
    apply_i32(s, 2, &mut input.dsn.idsefn, kind, ln)?;
    apply_i32(s, 3, &mut input.dsn.idsrkr, kind, ln)?;
    apply_i32(s, 4, &mut input.dsn.idsgkr, kind, ln)?;
    apply_i32(s, 5, &mut input.dsn.idslog, kind, ln)
}

fn apply_rot_record(
    s: &[Option<String>],
    kind: &'static str,
    ln: usize,
    input: &mut AdiplsInput,
) -> Result<(), AdiplsError> {
    check_no_extra_values(s, 5, kind, ln)?;
    apply_i32(s, 0, &mut input.rot.irotsl, kind, ln)?;
    apply_f64(s, 1, &mut input.rot.em, kind, ln)?;
    apply_i32(s, 2, &mut input.rot.nsem, kind, ln)?;
    apply_f64(s, 3, &mut input.rot.ems1, kind, ln)?;
    apply_f64(s, 4, &mut input.rot.dems, kind, ln)
}

fn read_sections_into(
    lines: &[(usize, &str)],
    cursor: &mut usize,
    kind: &'static str,
    cntrd: CntrdSections,
    input: &mut AdiplsInput,
) -> Result<(), AdiplsError> {
    for rec in ParamRecord::for_sections(cntrd) {
        let (ln, raw) = next_line(lines, cursor, kind, rec.label())?;
        rec.apply_line(ln, raw, kind, input)?;
    }
    Ok(())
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

    let mut input = AdiplsInput {
        files,
        cntrd_raw,
        cntrd,
        dsn: AdiplsDsnControls::default(),
        mod_ctrl: AdiplsModControls::default(),
        osc: AdiplsOscControls::default(),
        rot: AdiplsRotControls::default(),
        cst: AdiplsCstControls::default(),
        int_ctrl: AdiplsIntControls::default(),
        out: AdiplsOutControls::default(),
        dgn: AdiplsDgnControls::default(),
    };
    read_sections_into(lines, cursor, KIND, cntrd, &mut input)?;
    Ok(input)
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
