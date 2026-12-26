// SPDX-License-Identifier: GPL-3.0-or-later
//! Parser of the frozen engine's solver step dump (`SPYRES_STEPDUMP`).
//!
//! The record layout is the one the frozen `mesa-26.4.1` engine writes
//! (`crates/spyres-star/src/io/stepdump.rs` and the dump sites in
//! `crates/spyres-star/src/solver/henyey.rs`, matching the MESA overlay of
//! `benchmarks/fortran_mesa/stepdumps/`), documented in
//! `docs/design/capture-v1.md`. Every value is the upper-case hexadecimal
//! of its IEEE-754 binary64 bits, so parsing is exact. Zone, iteration and
//! equation indices in the file are 1-based; this module keeps the frozen
//! order and converts zone indices to 0-based (`k = zone - 1`, surface
//! first, the same order as the new engine).
//!
//! Records read:
//!
//! | Record | Fields after `TAG id model` | Stored in |
//! | :-- | :-- | :-- |
//! | `NAMES` | `nvar nvar_hydro species nz name...` | [`Names`] |
//! | `EQNAMES` | `n name...` | [`Names::equations`] |
//! | `CALL` | `dt residual_norm max_residual` (hex), argmax zone and equation | a new [`SolverCall`] |
//! | `STATE` | zone, `xh(1:nvar_hydro)` then `xa(1:species)` | [`ZoneRecords::state`] |
//! | `DM` | zone, cell mass (g) | [`ZoneRecords::dm`] |
//! | `AUX` | zone, the ten [`AUX_COLUMNS`] | [`ZoneRecords::aux`] |
//! | `EQU` | zone, `equ(1:nvar)` | [`ZoneRecords::equ`] |
//! | `CORR`, `NEWTON`, `FOLD`, `TRY`, `RESID` | iteration, scalars | [`Iteration`] |
//! | `XTRA JAC_L/JAC_D/JAC_U` | `model iter i j zone hex decimal` (no star id) | [`FrozenJacobian`] |
//!
//! `RESTART` records are kept in [`StepDump::restarts`]; other `XTRA`
//! records (`MLT_*`, `SCALAR_*`), `RSP` records and unknown tags are
//! counted in [`StepDump::skipped`] and otherwise ignored.

use std::collections::BTreeMap;
use std::io::BufRead;

use crate::error::CaptureError;

/// Column names of the `AUX` record, in file order.
pub const AUX_COLUMNS: [&str; 10] = [
    "Peos", "opacity", "gradT", "gradr", "grada", "eps_nuc", "mlt_vc",
    "chiRho", "chiT", "Cp",
];

/// Solver layout of one star, from its `NAMES` and `EQNAMES` records.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Names {
    /// Solver variable names in frozen slot order (length `nvar`).
    pub variables: Vec<String>,
    /// Equation names in frozen slot order (length `nvar`); row `i` of a
    /// frozen Jacobian block is equation `i`.
    pub equations: Vec<String>,
    /// Structure variables per zone (`nvar_hydro`), the first slots.
    pub nvar_hydro: usize,
    /// Species in the network (the `xa` columns of `STATE`).
    pub species: usize,
    /// Zone count when the `NAMES` record was written.
    pub nz: usize,
}

impl Names {
    /// Solver unknowns per zone (`nvar`): `nvar_hydro`, plus `species` when
    /// composition is solved in the Newton system.
    #[must_use]
    pub fn nvar(&self) -> usize {
        self.variables.len()
    }
}

/// Per-zone records written at the first solver call of a model (at every
/// call with `SPYRES_STEPDUMP_EVERY_CALL`). Arrays are zone-major with zone
/// `k = 0` at the surface.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ZoneRecords {
    /// Number of zones.
    pub nz: usize,
    /// `STATE`: `state[k * width + c]`, `width = nvar_hydro + species`;
    /// columns are the structure variables in frozen slot order, then the
    /// mass fractions in network order.
    pub state: Vec<f64>,
    /// `DM`: cell masses (g).
    pub dm: Vec<f64>,
    /// `AUX`: `aux[k * 10 + c]` with columns [`AUX_COLUMNS`].
    pub aux: Vec<f64>,
    /// `EQU`: residuals `equ[k * equ_width + i]` at the solver call (before
    /// the first linear solve), equation `i` in frozen slot order.
    pub equ: Vec<f64>,
    /// Value width per zone of `EQU` (`nvar`, or `nvar_hydro` for a
    /// hydro-only relax call; `0` when no `EQU` record has been seen).
    pub equ_width: usize,
    /// Whether `EQU` carried only the `nvar_hydro` hydro equations (e.g. a
    /// relax call emitted without a separate `NAMES` header).
    pub hydro_only: bool,
}

/// Jacobian blocks of one Newton iteration as the frozen engine stores
/// them: `blk[k * nvar * nvar + i * nvar + j]`, row `i` the equation and
/// column `j` the variable (frozen slot order), each entry a partial
/// derivative times `x_scale(j, k_var)`.
///
/// `lower` of zone `k` is `d equ(k) / d x(k-1)` (the frozen `lblk`),
/// `upper` is `d equ(k) / d x(k+1)` (`ublk`).
#[derive(Debug, Clone, PartialEq)]
pub struct FrozenJacobian {
    /// Unknowns per zone.
    pub nvar: usize,
    /// Number of zones the arrays are sized for (the largest zone seen).
    pub nz: usize,
    /// Zones (0-based) with a complete set of blocks.
    pub complete_zones: Vec<usize>,
    /// Sub-diagonal blocks.
    pub lower: Vec<f64>,
    /// Diagonal blocks.
    pub diag: Vec<f64>,
    /// Super-diagonal blocks.
    pub upper: Vec<f64>,
}

impl FrozenJacobian {
    /// Index of element `(i, j)` of zone `k`'s block.
    #[must_use]
    pub const fn index(&self, k: usize, i: usize, j: usize) -> usize {
        (k * self.nvar + i) * self.nvar + j
    }

    /// Whether every zone `0..nz` has its full set of blocks.
    #[must_use]
    pub fn is_complete(&self, nz: usize) -> bool {
        self.complete_zones.len() == nz
            && self.complete_zones.iter().copied().eq(0..nz)
    }
}

/// Records of one Newton iteration of a solver call.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Iteration {
    /// Iteration number as written (1-based; `solver_iter`).
    pub iter: usize,
    /// `CORR`: `[correction_norm, max_correction]`.
    pub corr: Option<[f64; 2]>,
    /// `NEWTON`: `[min_corr_coeff, correction_factor, slope]`.
    pub newton: Option<[f64; 3]>,
    /// `FOLD`: `fold`.
    pub fold: Option<f64>,
    /// `TRY`: `(adjust_iter, [alam, coeff, f, f_target])` per line search
    /// trial.
    pub tries: Vec<(usize, [f64; 4])>,
    /// `RESID`: `[coeff, residual_norm, max_residual]`.
    pub resid: Option<[f64; 3]>,
    /// Jacobian blocks going into this iteration's linear solve
    /// (`XTRA JAC_*`), when `SPYRES_STEPDUMP_XTRA_JAC_ZONES` was set.
    pub jacobian: Option<FrozenJacobian>,
}

/// One call of the Newton solver (one try of a step).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SolverCall {
    /// Star id (MESA `s% id`).
    pub star: usize,
    /// Model number being computed (the start state has `model - 1`
    /// accepted steps).
    pub model: u64,
    /// 1-based index of this call among the calls of the same star and
    /// model (retries count up).
    pub call: usize,
    /// Time step of this try (s).
    pub dt: f64,
    /// Residual norm at the call.
    pub residual_norm: f64,
    /// Largest residual at the call.
    pub max_residual: f64,
    /// Per-zone records, when written for this call.
    pub zones: Option<ZoneRecords>,
    /// Newton iterations in order.
    pub iterations: Vec<Iteration>,
}

impl SolverCall {
    /// The iteration numbered `iter`, if recorded.
    #[must_use]
    pub fn iteration(&self, iter: usize) -> Option<&Iteration> {
        self.iterations.iter().find(|it| it.iter == iter)
    }
}

/// A `RESTART id model previous stage` record: the model numbering dropped
/// inside one dumped stage (a relax phase).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Restart {
    /// Star id.
    pub star: usize,
    /// New model number.
    pub model: u64,
    /// Model number before the drop.
    pub previous: u64,
    /// 1-based stage.
    pub stage: usize,
}

/// A parsed step dump.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StepDump {
    /// `#` header lines without the leading `# `.
    pub header: Vec<String>,
    /// Solver layout per star id.
    pub names: BTreeMap<usize, Names>,
    /// Solver calls in file order.
    pub calls: Vec<SolverCall>,
    /// Restarts of the model numbering.
    pub restarts: Vec<Restart>,
    /// Number of `RUN` records (processes that opened the dump).
    pub runs: usize,
    /// Whether a `DONE` record closed the window.
    pub done: bool,
    /// Record tags (or `XTRA` sub-tags) read but not stored, with counts.
    pub skipped: BTreeMap<String, usize>,
}

impl StepDump {
    /// The call `call` (1-based) of `model` for star `star`.
    #[must_use]
    pub fn call(
        &self,
        star: usize,
        model: u64,
        call: usize,
    ) -> Option<&SolverCall> {
        self.calls
            .iter()
            .find(|c| c.star == star && c.model == model && c.call == call)
    }

    /// Parses a dump from a reader, line by line.
    ///
    /// # Errors
    ///
    /// Returns [`CaptureError::Parse`] for a line that does not match its
    /// record layout, a record before its solver call, or zones out of
    /// order, and [`CaptureError::Io`] for a read failure.
    pub fn parse<R: BufRead>(reader: R) -> Result<Self, CaptureError> {
        let mut p = Parser::default();
        for (n, line) in reader.lines().enumerate() {
            let line = line.map_err(|e| CaptureError::Io {
                path: String::from("<step dump>"),
                message: e.to_string(),
            })?;
            p.line(n + 1, &line)
                .map_err(|message| CaptureError::Parse {
                    line: n + 1,
                    message,
                })?;
        }
        p.finish()
    }

    /// Parses a dump held in memory.
    ///
    /// # Errors
    ///
    /// As for [`StepDump::parse`].
    pub fn parse_str(text: &str) -> Result<Self, CaptureError> {
        Self::parse(text.as_bytes())
    }
}

/// Jacobian entries of one zone while parsing.
#[derive(Debug, Clone)]
struct ZoneBlocks {
    blk: [Vec<f64>; 3],
    count: [usize; 3],
}

#[derive(Default)]
struct Parser {
    dump: StepDump,
    /// Jacobian entries per (call index, iteration), by 1-based zone.
    jac: BTreeMap<(usize, usize), BTreeMap<usize, ZoneBlocks>>,
}

type LineResult = Result<(), String>;

fn hex(tok: &str) -> Result<f64, String> {
    if tok.len() != 16 {
        return Err(format!("{tok:?} is not a 16-digit hex value"));
    }
    u64::from_str_radix(tok, 16)
        .map(f64::from_bits)
        .map_err(|_| format!("{tok:?} is not a hex value"))
}

fn int<T: std::str::FromStr>(tok: &str) -> Result<T, String> {
    tok.parse::<T>()
        .map_err(|_| format!("{tok:?} is not an integer"))
}

fn hexes<const N: usize>(toks: &[&str]) -> Result<[f64; N], String> {
    if toks.len() < N {
        return Err(format!("expected {N} values, found {}", toks.len()));
    }
    let mut out = [0.0; N];
    for (o, t) in out.iter_mut().zip(toks) {
        *o = hex(t)?;
    }
    Ok(out)
}

impl Parser {
    fn line(&mut self, _n: usize, line: &str) -> LineResult {
        let line = line.trim_end();
        if line.trim().is_empty() {
            return Ok(());
        }
        if let Some(h) = line.strip_prefix('#') {
            self.dump.header.push(h.trim_start().to_owned());
            return Ok(());
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        match toks[0] {
            "RUN" => self.dump.runs += 1,
            "DONE" => self.dump.done = true,
            "NAMES" => self.names(&toks)?,
            "EQNAMES" => self.eqnames(&toks)?,
            "RESTART" => {
                if toks.len() != 5 {
                    return Err(String::from("RESTART needs 4 fields"));
                }
                self.dump.restarts.push(Restart {
                    star: int(toks[1])?,
                    model: int(toks[2])?,
                    previous: int(toks[3])?,
                    stage: int(toks[4])?,
                });
            }
            "CALL" => self.call(&toks)?,
            "STATE" | "DM" | "AUX" | "EQU" => self.zone(&toks)?,
            "CORR" | "NEWTON" | "FOLD" | "TRY" | "RESID" => {
                self.solver(&toks)?;
            }
            "XTRA" => self.xtra(&toks)?,
            other => self.skip(other),
        }
        Ok(())
    }

    fn skip(&mut self, tag: &str) {
        *self.dump.skipped.entry(tag.to_owned()).or_insert(0) += 1;
    }

    fn names(&mut self, toks: &[&str]) -> LineResult {
        if toks.len() < 6 {
            return Err(String::from("NAMES needs at least 5 fields"));
        }
        let star: usize = int(toks[1])?;
        let nvar: usize = int(toks[2])?;
        let names = &toks[6..];
        if names.len() != nvar {
            return Err(format!(
                "NAMES lists {} variables for nvar {nvar}",
                names.len()
            ));
        }
        let entry = self.dump.names.entry(star).or_default();
        entry.variables = names.iter().map(|s| (*s).to_owned()).collect();
        entry.nvar_hydro = int(toks[3])?;
        entry.species = int(toks[4])?;
        entry.nz = int(toks[5])?;
        if entry.nvar_hydro > nvar {
            return Err(String::from("nvar_hydro exceeds nvar"));
        }
        Ok(())
    }

    fn eqnames(&mut self, toks: &[&str]) -> LineResult {
        if toks.len() < 3 {
            return Err(String::from("EQNAMES needs at least 2 fields"));
        }
        let star: usize = int(toks[1])?;
        let n: usize = int(toks[2])?;
        if toks.len() - 3 != n {
            return Err(format!(
                "EQNAMES lists {} names for {n}",
                toks.len() - 3
            ));
        }
        self.dump.names.entry(star).or_default().equations =
            toks[3..].iter().map(|s| (*s).to_owned()).collect();
        Ok(())
    }

    fn call(&mut self, toks: &[&str]) -> LineResult {
        if toks.len() != 8 {
            return Err(String::from("CALL needs 7 fields"));
        }
        let star: usize = int(toks[1])?;
        let model: u64 = int(toks[2])?;
        let [dt, residual_norm, max_residual] = hexes::<3>(&toks[3..6])?;
        let call = 1 + self
            .dump
            .calls
            .iter()
            .filter(|c| c.star == star && c.model == model)
            .count();
        self.dump.calls.push(SolverCall {
            star,
            model,
            call,
            dt,
            residual_norm,
            max_residual,
            zones: None,
            iterations: Vec::new(),
        });
        Ok(())
    }

    /// Index of the latest call of `star` and `model`.
    fn current(&self, star: usize, model: u64) -> Result<usize, String> {
        self.dump
            .calls
            .iter()
            .rposition(|c| c.star == star && c.model == model)
            .ok_or_else(|| {
                format!("record of star {star} model {model} before its CALL")
            })
    }

    fn widths(&self, star: usize) -> Result<(usize, usize, usize), String> {
        let n = self
            .dump
            .names
            .get(&star)
            .ok_or_else(|| format!("record of star {star} before NAMES"))?;
        Ok((n.nvar_hydro + n.species, n.nvar(), n.nvar_hydro))
    }

    fn zone(&mut self, toks: &[&str]) -> LineResult {
        if toks.len() < 5 {
            return Err(format!("{} needs at least 4 fields", toks[0]));
        }
        let star: usize = int(toks[1])?;
        let model: u64 = int(toks[2])?;
        let zone: usize = int(toks[3])?;
        let (state_w, nvar, nvar_hydro) = self.widths(star)?;
        let ci = self.current(star, model)?;
        let vals = toks[4..]
            .iter()
            .map(|t| hex(t))
            .collect::<Result<Vec<f64>, String>>()?;
        let z = self.dump.calls[ci]
            .zones
            .get_or_insert_with(Default::default);
        let is_state = toks[0] == "STATE";
        let (target, width) = match toks[0] {
            "STATE" => (&mut z.state, state_w),
            "DM" => (&mut z.dm, 1),
            "AUX" => (&mut z.aux, AUX_COLUMNS.len()),
            _ => {
                let expected = if z.equ_width != 0 {
                    z.equ_width
                } else if vals.len() == nvar {
                    z.equ_width = nvar;
                    z.hydro_only = false;
                    nvar
                } else if nvar_hydro > 0
                    && nvar_hydro < nvar
                    && vals.len() == nvar_hydro
                {
                    z.equ_width = nvar_hydro;
                    z.hydro_only = true;
                    nvar_hydro
                } else if nvar_hydro > 0 && nvar_hydro < nvar {
                    return Err(format!(
                        "EQU has {} values, expected {nvar} \
                         (or hydro-only {nvar_hydro})",
                        vals.len()
                    ));
                } else {
                    return Err(format!(
                        "EQU has {} values, expected {nvar}",
                        vals.len()
                    ));
                };
                (&mut z.equ, expected)
            }
        };
        if vals.len() != width {
            return Err(format!(
                "{} has {} values, expected {width}",
                toks[0],
                vals.len()
            ));
        }
        if zone != target.len() / width + 1 {
            return Err(format!(
                "{} zone {zone} out of order (expected {})",
                toks[0],
                target.len() / width + 1
            ));
        }
        target.extend_from_slice(&vals);
        if is_state {
            z.nz += 1;
        }
        Ok(())
    }

    fn solver(&mut self, toks: &[&str]) -> LineResult {
        if toks.len() < 4 {
            return Err(format!("{} needs at least 3 fields", toks[0]));
        }
        let star: usize = int(toks[1])?;
        let model: u64 = int(toks[2])?;
        let iter: usize = int(toks[3])?;
        let ci = self.current(star, model)?;
        let call = &mut self.dump.calls[ci];
        let pos = call.iterations.iter().position(|it| it.iter == iter);
        let it = if let Some(p) = pos {
            &mut call.iterations[p]
        } else {
            call.iterations.push(Iteration {
                iter,
                ..Iteration::default()
            });
            call.iterations.last_mut().ok_or("unreachable")?
        };
        let rest = &toks[4..];
        let expect = |n: usize| -> LineResult {
            if rest.len() == n {
                Ok(())
            } else {
                Err(format!(
                    "{} has {} fields after the iteration, expected {n}",
                    toks[0],
                    rest.len()
                ))
            }
        };
        match toks[0] {
            "CORR" => {
                expect(4)?;
                it.corr = Some(hexes::<2>(rest)?);
            }
            "NEWTON" => {
                expect(3)?;
                it.newton = Some(hexes::<3>(rest)?);
            }
            "FOLD" => {
                expect(1)?;
                it.fold = Some(hex(rest[0])?);
            }
            "TRY" => {
                expect(5)?;
                it.tries.push((int(rest[0])?, hexes::<4>(&rest[1..])?));
            }
            _ => {
                expect(5)?;
                it.resid = Some(hexes::<3>(rest)?);
            }
        }
        Ok(())
    }

    fn xtra(&mut self, toks: &[&str]) -> LineResult {
        let Some(&sub) = toks.get(1) else {
            return Err(String::from("XTRA without a sub-tag"));
        };
        let which = match sub {
            "JAC_L" => 0,
            "JAC_D" => 1,
            "JAC_U" => 2,
            _ => {
                self.skip(&format!("XTRA {sub}"));
                return Ok(());
            }
        };
        if toks.len() != 9 {
            return Err(format!("XTRA {sub} needs 8 fields"));
        }
        let model: u64 = int(toks[2])?;
        let iter: usize = int(toks[3])?;
        let i: usize = int(toks[4])?;
        let j: usize = int(toks[5])?;
        let zone: usize = int(toks[6])?;
        let v = hex(toks[7])?;
        // `XTRA` records carry no star id: they belong to the latest call
        // of this model in file order.
        let ci = self
            .dump
            .calls
            .iter()
            .rposition(|c| c.model == model)
            .ok_or_else(|| {
                format!("XTRA {sub} of model {model} before CALL")
            })?;
        let (_, nvar, _) = self.widths(self.dump.calls[ci].star)?;
        if i == 0 || j == 0 || zone == 0 || i > nvar || j > nvar {
            return Err(format!("XTRA {sub} index ({i}, {j}, {zone}) invalid"));
        }
        let zones = self.jac.entry((ci, iter)).or_default();
        let zb = zones.entry(zone).or_insert_with(|| ZoneBlocks {
            blk: [
                vec![0.0; nvar * nvar],
                vec![0.0; nvar * nvar],
                vec![0.0; nvar * nvar],
            ],
            count: [0; 3],
        });
        zb.blk[which][(i - 1) * nvar + (j - 1)] = v;
        zb.count[which] += 1;
        Ok(())
    }

    fn finish(mut self) -> Result<StepDump, CaptureError> {
        for ((ci, iter), zones) in std::mem::take(&mut self.jac) {
            let call = &self.dump.calls[ci];
            let nvar = self.dump.names[&call.star].nvar();
            let nz_call = call.zones.as_ref().map(|z| z.nz);
            let nz = zones.keys().max().copied().unwrap_or(0);
            let nz = nz_call.map_or(nz, |c| c.max(nz));
            let len = nz * nvar * nvar;
            let mut jac = FrozenJacobian {
                nvar,
                nz,
                complete_zones: Vec::new(),
                lower: vec![0.0; len],
                diag: vec![0.0; len],
                upper: vec![0.0; len],
            };
            let full = nvar * nvar;
            for (zone, zb) in zones {
                let k = zone - 1;
                let base = k * full;
                jac.lower[base..base + full].copy_from_slice(&zb.blk[0]);
                jac.diag[base..base + full].copy_from_slice(&zb.blk[1]);
                jac.upper[base..base + full].copy_from_slice(&zb.blk[2]);
                // The dump writes no lower block at the surface and no
                // upper block at the centre (known only with `nz`).
                let lower_ok = zb.count[0] == if zone > 1 { full } else { 0 };
                let upper_ok =
                    zb.count[2] == full || (zb.count[2] == 0 && zone == nz);
                if zb.count[1] == full && lower_ok && upper_ok {
                    jac.complete_zones.push(k);
                } else if zb.count.iter().any(|&c| c > full) {
                    return Err(CaptureError::Shape(format!(
                        "duplicate Jacobian entries at zone {zone}, \
                         model {}, iteration {iter}",
                        call.model
                    )));
                }
            }
            let calls = &mut self.dump.calls[ci];
            let pos = calls.iterations.iter().position(|it| it.iter == iter);
            let it = if let Some(p) = pos {
                &mut calls.iterations[p]
            } else {
                calls.iterations.push(Iteration {
                    iter,
                    ..Iteration::default()
                });
                calls.iterations.sort_by_key(|it| it.iter);
                let p = calls
                    .iterations
                    .iter()
                    .position(|it| it.iter == iter)
                    .unwrap_or(0);
                &mut calls.iterations[p]
            };
            it.jacobian = Some(jac);
        }
        for call in &self.dump.calls {
            if let Some(z) = &call.zones {
                let (w, nvar, _) =
                    self.widths(call.star).map_err(CaptureError::Missing)?;
                let equ_w = if z.equ_width != 0 { z.equ_width } else { nvar };
                let ok = z.state.len() == z.nz * w
                    && z.dm.len() == z.nz
                    && z.aux.len() == z.nz * AUX_COLUMNS.len()
                    && z.equ.len() == z.nz * equ_w;
                if !ok {
                    return Err(CaptureError::Shape(format!(
                        "star {} model {} call {}: STATE, DM, AUX and EQU \
                         cover different zone counts",
                        call.star, call.model, call.call
                    )));
                }
            }
        }
        Ok(self.dump)
    }
}
