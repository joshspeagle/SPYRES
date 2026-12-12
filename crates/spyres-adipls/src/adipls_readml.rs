// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of MESA 26.4.1 ADIPLS `readml`, which reads one model
//! from a sequential file of AMDL records and reduces it to the working
//! mesh (`adipls/adipack.c/adipls/readml.n.d.f`, `#171`, `#1301`).
//!
//! Upstream reads an unformatted Fortran file. Here the file is an
//! [`AmdlStream`] of in-memory records with the same sequential position
//! (`read`, `rewind`, end of file), so the `ifind`/`xmod`/`nrd` logic runs
//! unchanged. The `write` diagnostics and the model printout (`nprmod`) go
//! to the print context of the call (`print.rs`); outside one they
//! are dropped. Opening the file (`openf`, `:72-80`) is the caller's, which
//! hands the records over as an [`AmdlStream`] ([`AmdlStream::from_unformatted`]).
//! The model-name argument is unused upstream.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::struct_excessive_bools
)]

use crate::error::AdiplsError;
use crate::print::{fi, fr, istdou, istdpr, wfmt};

/// Single-precision `0.1` promoted to double (`readml.n.d.f:81`).
const SP_0P1: f64 = 0.1_f32 as f64;
/// Single-precision `0.999` promoted to double (`readml.n.d.f:250`).
const SP_0P999: f64 = 0.999_f32 as f64;

/// One unformatted record `nmod, nn, data(8), ((aa1(i,n), i=1,ivarrd), n=1,nn)`.
#[derive(Debug, Clone, PartialEq)]
pub struct AmdlRecord {
    /// Model number (`nmod`).
    pub nmod: i32,
    /// Number of mesh points (`nn`).
    pub nn: usize,
    /// Global model data (`data(8)`).
    pub data: [f64; 8],
    /// Column-major `aa1(ivarrd, nn)` values.
    pub aa1: Vec<f64>,
}

/// Sequential file of [`AmdlRecord`]s with a read position.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AmdlStream {
    /// The records in file order.
    pub records: Vec<AmdlRecord>,
    /// Index of the next record to read.
    pub pos: usize,
}

impl AmdlStream {
    /// The records of an `amdl` file as written by Fortran sequential
    /// unformatted output (4-byte record markers, little-endian), positioned
    /// at the start. Each record is `nmod, nn, data(8)` and the
    /// `ivarrd*nn` values of `aa1`, with `ivarrd` taken from `data(8)` of
    /// the first record as `readml` does (`readml.n.d.f:78-92, 109-110`).
    /// Reading stops at the first record that does not hold that many
    /// values, where upstream's `read(ids, end=90, err=90)` ends.
    ///
    /// # Errors
    /// [`AdiplsError::Io`] when the first record is not a model header
    /// (`readml.n.d.f:78` has no `end=`/`err=` branch).
    pub fn from_unformatted(bytes: &[u8]) -> Result<Self, AdiplsError> {
        let mut r = spyres_utils::fortran_unformatted::RecordReader::new(bytes);
        let mut records = Vec::new();
        let mut ivarrd: Option<usize> = None;
        while !r.at_end() {
            if r.next_record().is_err() {
                break;
            }
            let body = r.raw_record();
            let Some(rec) = parse_amdl_record(body, &mut ivarrd) else {
                break;
            };
            records.push(rec);
        }
        if records.is_empty() {
            return Err(AdiplsError::Io {
                path: None,
                message: "amdl file has no model record (readml.n.d.f:78)"
                    .to_string(),
            });
        }
        Ok(Self { records, pos: 0 })
    }
}

fn parse_amdl_record(
    body: &[u8],
    ivarrd: &mut Option<usize>,
) -> Option<AmdlRecord> {
    let int = |o: usize| -> Option<i32> {
        Some(i32::from_le_bytes(body.get(o..o + 4)?.try_into().ok()?))
    };
    let real = |o: usize| -> Option<f64> {
        Some(f64::from_le_bytes(body.get(o..o + 8)?.try_into().ok()?))
    };
    let nmod = int(0)?;
    let nn = usize::try_from(int(4)?).ok()?;
    let mut data = [0.0_f64; 8];
    for (i, d) in data.iter_mut().enumerate() {
        *d = real(8 + 8 * i)?;
    }
    let ivr = *ivarrd.get_or_insert_with(|| {
        let idata8 = (data[7] + SP_0P1) as i64;
        if idata8 >= 100 {
            9
        } else if idata8 >= 10 {
            7
        } else {
            6
        }
    });
    let mut aa1 = Vec::with_capacity(ivr * nn);
    for k in 0..ivr * nn {
        aa1.push(real(72 + 8 * k)?);
    }
    Some(AmdlRecord {
        nmod,
        nn,
        data,
        aa1,
    })
}

/// Values `readml` keeps between calls (`save`, `data` statements and the
/// `ivar` and `idsp` arguments the caller hands back).
#[derive(Debug, Clone, PartialEq)]
pub struct ReadmlState {
    /// Value of `in` at the last model reduction (`inp`, initially `-1`).
    pub inp: i64,
    /// Number of records read since the last rewind (`nrd`); static common
    /// storage, so zero before the first read.
    pub nrd: i64,
    /// Integer part of `data(8)` of the opened file (`idata8`).
    pub idata8: i64,
    /// Number of variables per point excluding `x` (`ivar`).
    pub ivar: usize,
    /// `ivar + 1`, rows of each stored record (`ivarrd`).
    pub ivarrd: usize,
    /// Unit of the last file read (`idsp`).
    pub idsp: i64,
    /// Flag for `g/(g tilde)` in `aa(6,.)` (`iggt`).
    pub iggt: i32,
    /// The last record read (`aa1` of `common/worksp/`, `nmod`, `data`).
    pub aa1: Vec<f64>,
    /// Number of points of the record held in `aa1`.
    pub nn_read: usize,
    /// Model number of the record held in `aa1` (`nmod`).
    pub nmod: i32,
}

impl Default for ReadmlState {
    fn default() -> Self {
        Self {
            inp: -1,
            nrd: 0,
            idata8: 0,
            ivar: 0,
            ivarrd: 0,
            idsp: 0,
            iggt: 0,
            aa1: Vec::new(),
            nn_read: 0,
            nmod: 0,
        }
    }
}

/// Arguments of [`readml`] that upstream passes by value.
#[derive(Debug, Clone, Copy)]
pub struct ReadmlArgs {
    /// Search mode (`ifind`).
    pub ifind: i32,
    /// Unit of the model file (`ids`).
    pub ids: i64,
    /// Take every `in`-th point (`in`).
    pub in_: i64,
    /// Leading dimension of `aa` (`ia`).
    pub ia: usize,
    /// Richardson-extrapolation flag of `common/cincnt/` (`iriche`).
    pub iriche: i32,
    /// Print every `nn/nprmod`-th point of the model when positive
    /// (`nprmod`, `readml.n.d.f:274-280`).
    pub nprmod: i32,
}

/// `write(istdou, fmt) items`, then `if(istdou.ne.istdpr.and.istdpr.gt.0)
/// write(istdpr, fmt) items`, the pattern of the `readml` messages.
fn ou_pr(
    fmt: &'static str,
    items: &[spyres_utils::fortran_format::FortranValue<'_>],
) -> Result<(), AdiplsError> {
    let (ou, pr) = (istdou(), istdpr());
    wfmt(ou, fmt, items)?;
    if ou != pr && pr > 0 {
        wfmt(pr, fmt, items)?;
    }
    Ok(())
}

/// Format 150 (`readml.n.d.f:299-300`), `10(1h*)` written as the ten
/// characters it produces.
const F150: &str =
    "(//1x,'**********',' model no',i4,' not on d/s',i4,'. last model was no',i4)";

/// Results of [`readml`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadmlOutput {
    /// `1` normally, `2` for a fractional model number with `ifind = 2`,
    /// `-1` on error (`icry`).
    pub icry: i32,
    /// One when a new model was read (`nwmod`).
    pub nwmod: i32,
}

#[derive(Clone, Copy)]
enum Label {
    L2,
    L203,
    L205,
    L210,
    L215,
}

/// `amsun` (`readml.n.d.f:68`).
const AMSUN: f64 = 1.989e33;

/// Format 111 (`readml.n.d.f:295-296`).
const F111: &str =
    "(//' **** Warning in s/r readml. nn reduced from',i5,' to',i5)";

/// Read a model (`readml`,
/// `adipls/adipack.c/adipls/readml.n.d.f:1-302`).
///
/// `xmod` is the model number (reset to the number read when below one),
/// `data` receives `data(8)`, `x(nn)` and `aa(ia, nn)` the reduced mesh and
/// variables, with row 10 holding `g/(g tilde)`, and `nn` the reduced number
/// of points. `iturpr` is `common/cincnt/` and is set to 8 for models that
/// carry `g/(g tilde)`.
///
/// # Errors
///
/// [`AdiplsError::Solver`] when the file is empty at the first read, where
/// upstream's `read(ids)` has no `end=` branch.
pub fn readml(
    a: ReadmlArgs,
    xmod: &mut f64,
    st: &mut ReadmlState,
    stream: &mut AmdlStream,
    iturpr: &mut i32,
    data: &mut [f64; 8],
    x: &mut [f64],
    aa: &mut [f64],
    nn: &mut usize,
) -> Result<ReadmlOutput, AdiplsError> {
    let ReadmlArgs {
        ifind,
        ids,
        in_,
        ia,
        iriche,
        nprmod,
    } = a;
    // readml.n.d.f:72-94
    if ids != st.idsp {
        stream.pos = 0;
        let first = stream.records.first().ok_or_else(|| AdiplsError::Solver {
            routine: "readml",
            message: "model file has no record at the first read (readml.n.d.f:78)".to_string(),
        })?;
        *nn = first.nn;
        *data = first.data;
        st.idata8 = (data[7] + SP_0P1) as i64;
        st.ivar = if st.idata8 >= 100 {
            8
        } else if st.idata8 >= 10 {
            6
        } else {
            5
        };
        st.ivarrd = st.ivar + 1;
        st.idsp = ids;
    }
    // readml.n.d.f:96-103
    let mut icry = 1;
    let mut nwmod = 0;
    let nummod = *xmod as i64;
    let frmod = *xmod - nummod as f64;
    if frmod > 0.0 && ifind == 2 {
        icry = 2;
    }
    let mut label = if ifind == 2 {
        // 201: ids == idsp here, so go to 203
        Label::L203
    } else if ifind == 0 {
        Label::L205
    } else {
        Label::L2
    };
    loop {
        match label {
            Label::L2 => {
                // readml.n.d.f:109-117
                // `end=90, err=90`: format 150, `icry = -1` (`:284-288`).
                let at_90 = |st: &ReadmlState| {
                    ou_pr(
                        F150,
                        &[fi(nummod as i32), fi(ids as i32), fi(st.nrd as i32)],
                    )
                };
                let Some(rec) = stream.records.get(stream.pos) else {
                    at_90(st)?;
                    return Ok(ReadmlOutput { icry: -1, nwmod });
                };
                if rec.aa1.len() < st.ivarrd * rec.nn {
                    at_90(st)?;
                    return Ok(ReadmlOutput { icry: -1, nwmod });
                }
                st.nmod = rec.nmod;
                *nn = rec.nn;
                st.nn_read = rec.nn;
                *data = rec.data;
                st.aa1.clone_from(&rec.aa1);
                stream.pos += 1;
                nwmod = 1;
                st.nrd += 1;
                st.idsp = ids;
                if nummod == 0 || ifind != 2 {
                    label = Label::L215;
                } else {
                    label = Label::L203;
                }
            }
            Label::L203 => {
                label = match st.nrd.cmp(&nummod) {
                    std::cmp::Ordering::Less => Label::L2,
                    std::cmp::Ordering::Equal => Label::L210,
                    std::cmp::Ordering::Greater => Label::L205,
                };
            }
            Label::L205 => {
                stream.pos = 0;
                st.nrd = 0;
                label = Label::L2;
            }
            Label::L210 => {
                if nwmod == 1 {
                    label = Label::L215;
                } else if in_ == st.inp {
                    return Ok(ReadmlOutput { icry, nwmod });
                } else {
                    label = Label::L205;
                }
            }
            Label::L215 => break,
        }
    }
    // readml.n.d.f:140-160
    let nnr0 = *nn;
    let ivar = st.ivar;
    let ivarrd = st.ivarrd;
    let a1 = |i: usize, n: usize| st.aa1[(n - 1) * ivarrd + i - 1];
    let sincen = a1(1, 1) == 0.0;
    let sinsur = data[6] >= 0.0;
    let mut nsin = 0_i64;
    if sincen {
        nsin += 1;
    }
    if sinsur {
        nsin += 1;
    }
    if (st.idata8 / 10) % 10 == 2 {
        st.iggt = 1;
        *iturpr = 8;
        // Format 105 (`:151-153, 292-294`).
        ou_pr(
            "(//' Model contains g/(g tilde) in aa(6,.).'/' Surface value =',1pe13.5/' iturpr reset to 8')",
            &[fr(a1(7, nnr0))],
        )?;
    } else {
        st.iggt = 0;
    }
    // readml.n.d.f:162-244
    st.inp = in_;
    let aai = |i: usize, n: usize| (n - 1) * ia + i - 1;
    if in_ == 1 {
        let nshift = usize::from(iriche == 1 && (nnr0 as i64 - nsin) % 2 != 1);
        let nnr = nnr0;
        if nshift != 0 {
            // Format 111 (`:173-176, 295-296`).
            ou_pr(F111, &[fi(nnr0 as i32), fi((nnr0 - nshift) as i32)])?;
            *nn = nnr0 - nshift;
        }
        if sincen {
            x[0] = a1(1, 1);
            for i in 1..=ivar {
                aa[aai(i, 1)] = a1(i + 1, 1);
            }
            for n in 2..=nnr {
                let n1 = n + nshift;
                // `readml.n.d.f:183-188` (labels 21-22) and `:189-197` (label 25) copy column `nnr + 1`
                // when `nshift = 1`: it is past the record just read, so
                // upstream copies stale `common/worksp/` into `x(nnr)` and
                // `aa(.,nnr)`, beyond the reduced `nn`. Not reproducible;
                // the cell is left as the caller had it
                // (#1493). Upstream reads that cell at adipls.c.d.f:1745
                // after the parity shift; the driver errors on that path
                // (#1464), and a measured reproduction of #1464 must
                // reproduce this copy as well.
                if n1 > nnr {
                    continue;
                }
                x[n - 1] = a1(1, n1);
                for i in 1..=ivar {
                    aa[aai(i, n)] = a1(i + 1, n1);
                }
            }
        } else {
            for n in 1..=nnr {
                let n1 = if n == 1 { 1 } else { n + nshift };
                // See the note on the central-point loop above.
                if n1 > nnr {
                    continue;
                }
                x[n - 1] = a1(1, n1);
                for i in 1..=ivar {
                    aa[aai(i, n)] = a1(i + 1, n1);
                }
            }
        }
    } else {
        let nnr = nnr0 as i64;
        let inn = in_;
        let mut nnn = if sincen {
            (nnr - 2) / inn + 2
        } else {
            (nnr - 1) / inn + 1
        };
        if iriche == 1 && (nnn - nsin) % 2 == 0 {
            // Format 111 (`:213-216`).
            ou_pr(F111, &[fi(nnn as i32), fi((nnn - 1) as i32)])?;
            nnn -= 1;
        }
        *nn = nnn as usize;
        let (mut n1, nstart);
        if sincen {
            x[0] = a1(1, 1);
            for i in 1..=ivar {
                aa[aai(i, 1)] = a1(i + 1, 1);
            }
            n1 = nnr - inn * (nnn - 1);
            nstart = 2;
        } else {
            n1 = nnr - inn * (nnn + 1);
            nstart = 1;
        }
        for n in nstart..=nnn {
            n1 += inn;
            x[n as usize - 1] = a1(1, n1 as usize);
            for i in 1..=ivar {
                aa[aai(i, n as usize)] = a1(i + 1, n1 as usize);
            }
        }
        if n1 != nnr {
            // Format 112 (`:236-241, 297-298`).
            ou_pr(
                "(//' **** error in s/r readml in taking every',i4,'-th point. nnr, nn =',2i5)",
                &[fi(inn as i32), fi(nnr as i32), fi(nnn as i32)],
            )?;
            return Ok(ReadmlOutput { icry: -1, nwmod });
        }
    }
    // readml.n.d.f:248-262
    let nnf = *nn;
    if *iturpr == 1 {
        for n in 1..=nnf {
            let ggt = if x[n - 1] < SP_0P999 {
                1.0_f64
            } else {
                1.0_f64 / (x[n - 1] * x[n - 1] * x[n - 1] * aa[aai(1, n)])
            };
            aa[aai(10, n)] = ggt;
        }
    } else if st.iggt == 1 {
        for n in 1..=nnf {
            aa[aai(10, n)] = aa[aai(6, n)];
        }
    } else {
        for n in 1..=nnf {
            aa[aai(10, n)] = 1.0_f64;
        }
    }
    // readml.n.d.f:266
    if *xmod < 1.0 {
        *xmod = f64::from(st.nmod);
    }
    // `readml.n.d.f:268-272`.
    let fin =
        "(/' Finish reading model with M =',f10.5,' Msun, R =',1pe13.5,' cm'/)";
    let fin_items = [fr(data[0] / AMSUN), fr(data[1])];
    wfmt(istdou(), fin, &fin_items)?;
    if istdpr() > 0 && istdpr() != istdou() {
        wfmt(istdpr(), fin, &fin_items)?;
    }
    // `readml.n.d.f:274-280`, format 128.
    if nprmod > 0 && istdpr() > 0 {
        if ivar < 6 {
            // `aa(6, n)` is not set for `ivar < 6` models: upstream prints
            // whatever the array held (#169).
            return Err(AdiplsError::Solver {
                routine: "readml",
                message: format!(
                    "nprmod > 0 prints aa(1-6,.) of a model with ivar = {ivar}, \
                     whose aa(6,.) readml never set (readml.n.d.f:274-280, #169)"
                ),
            });
        }
        let step = (nnf / nprmod as usize).max(1);
        let mut items = vec![fr(*xmod)];
        items.extend(data.iter().map(|&d| fr(d)));
        for n in (1..=nnf).step_by(step) {
            items.push(fi(n as i32));
            items.push(fr(x[n - 1]));
            for i in 1..=6 {
                items.push(fr(aa[aai(i, n)]));
            }
        }
        wfmt(
            istdpr(),
            "(///' model no',f15.8//' data:',1p8e13.5//' n,x,aa(1-6):'//(i5,0pf10.7,1p6e13.5))",
            &items,
        )?;
    }
    Ok(ReadmlOutput { icry, nwmod })
}
