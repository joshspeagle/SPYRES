// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of MESA 26.4.1 ADIPLS `readml`, which reads one model
//! from a sequential file of AMDL records and reduces it to the working
//! mesh (`adipls/adipack.c/adipls/readml.n.d.f`, `#171`, `#1301`).
//!
//! Upstream reads an unformatted Fortran file. Here the file is an
//! [`AmdlStream`] of in-memory records with the same sequential position
//! (`read`, `rewind`, end of file), so the `ifind`/`xmod`/`nrd` logic runs
//! unchanged. `write` diagnostics, the model printout (`nprmod`) and the
//! unused model-name argument are not reproduced.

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
}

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
                let Some(rec) = stream.records.get(stream.pos) else {
                    return Ok(ReadmlOutput { icry: -1, nwmod });
                };
                if rec.aa1.len() < st.ivarrd * rec.nn {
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
    Ok(ReadmlOutput { icry, nwmod })
}
