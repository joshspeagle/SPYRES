// SPDX-License-Identifier: GPL-3.0-or-later
//! Opt-in solver step dumps in the record layout of the instrumented MESA
//! 26.4.1 overlay (`benchmarks/fortran_mesa/stepdumps/stepdump_patch.py`,
//! `#372`), so that a SPYRES run can be compared record by record with
//! MESA's.
//!
//! Disabled unless the environment variable `SPYRES_STEPDUMP` names an
//! output file. Records are written for the first `SPYRES_STEPDUMP_STEPS`
//! (default 3) distinct model numbers of each star, from model number
//! `SPYRES_STEPDUMP_FIRST` on when that is set (a window later in the run).
//! `SPYRES_STEPDUMP_NSTARS` (default 1, valid range `1..=16`; panics on invalid
//! values) sets the expected star count (`1..=nstars`): each star stops dumping
//! once it reaches `SPYRES_STEPDUMP_STEPS` models, while `DONE` and window
//! completion wait until every expected star has reached that count.
//!
//! Two optional selectors place the window as the MESA overlay does.
//! `SPYRES_STEPDUMP_OCCURRENCE` (default 1, used with `..._FIRST`) opens
//! the window at the K-th crossing of the first model, since a relax phase
//! restarts the model number. A crossing is either a rise of the model number
//! from below the first model to it or past it, or a restart (the model
//! number drops) that lands at or above it, so the first model of an evolve
//! phase after a relax phase can open a window. `SPYRES_STEPDUMP_STAGE`
//! (1-based, default every stage) dumps only the S-th stage that reaches the
//! solver: each `./rn` stage is a separate MESA process, and the overlay
//! counts the processes that write a `RUN` record. Callers mark a stage boundary with
//! [`begin_stage`]; [`stop_after_window`], [`selected_stage_ended`], and
//! [`stage_dump_complete`] tell the driver nothing later is dumped. Without a
//! stage selector the counters run over the whole trace, as before.
//!
//! A `RESTART id model previous stage` record (SPYRES only; the comparison
//! skips it) is written whenever a star's model number drops within one
//! dumped stage, whether or not the window is open, so a reader can tell
//! that the case restarts its numbering in-process (a relax phase) before or
//! inside the window; `stage` is the 1-based stage as counted for
//! `SPYRES_STEPDUMP_STAGE`. A window that never opens (a first model past
//! the run) turns the dump into a scan of the restarts of a whole run. The
//! header line `# restarts: recorded` marks a dump that writes these
//! records.
//!
//! `SPYRES_STEPDUMP_EVERY_CALL` (any value but empty or `0`) writes the
//! `STATE`, `DM`, `AUX` and `EQU` records at every solver call instead of
//! only at the first call of a model. It matches the every-call MESA overlay
//! of `benchmarks/fortran_mesa/binary_rlof_fixture/instrumented/` (#342).
//!
//! The dump only reads solver state: it changes no value, branch or order of
//! arithmetic.
//!
//! Every floating-point value is written as the upper-case hexadecimal of its
//! IEEE-754 binary64 bits (Fortran `Z16.16`); zone, iteration and equation
//! indices are 1-based, as upstream prints them. The star id follows MESA's
//! `s% id` (1 for a single star or a binary's donor, 2 for its accretor) and
//! is set by the caller with [`with_star_id`].

use std::cell::Cell;
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::sync::{Mutex, OnceLock};

const MAX_IDS: usize = 16;

thread_local! {
    static CURRENT_ID: Cell<usize> = const { Cell::new(1) };
}

/// Which models of which stage a window covers (pure bookkeeping, no I/O).
struct Selector {
    first_model: usize,
    /// `SPYRES_STEPDUMP_FIRST` was set (the window is gated on it).
    first_set: bool,
    /// Window opens at this crossing of `first_model` (a rise to it or a
    /// restart that lands at or above it).
    occurrence: usize,
    /// 1-based stage to dump, or 0 for every stage.
    stage_sel: usize,
    /// Stages that have reached the solver so far.
    run_count: usize,
    /// The current stage has been counted in `run_count`.
    stage_counted: bool,
    prev_model: [Option<usize>; MAX_IDS],
    crossings: [usize; MAX_IDS],
    /// Last model number seen per star in the dumped stages, for `RESTART`.
    last_seen: [Option<usize>; MAX_IDS],
}

impl Selector {
    /// Returns `true` when this stage was just counted as a new process.
    fn count_stage(&mut self) -> bool {
        if self.stage_counted {
            return false;
        }
        self.stage_counted = true;
        self.run_count += 1;
        true
    }

    /// Returns whether a record of `model` for star `slot` lies in the
    /// selected stage and past the opening of the window.
    fn admit(&mut self, slot: usize, model: usize) -> bool {
        if self.stage_sel > 0 && self.run_count != self.stage_sel {
            return false;
        }
        if self.first_set && self.prev_model[slot] != Some(model) {
            // A crossing is a rise from below the first model or a restart
            // (the model number drops) that lands at or above it, as in the
            // MESA overlay (`stepdump_patch.py`).
            if model >= self.first_model
                && self.prev_model[slot]
                    .is_none_or(|p| p < self.first_model || model < p)
            {
                self.crossings[slot] += 1;
            }
            self.prev_model[slot] = Some(model);
        }
        if self.first_set && self.crossings[slot] < self.occurrence {
            return false;
        }
        model >= self.first_model
    }

    /// Returns `true` when `SPYRES_STEPDUMP_STAGE` is set and the current
    /// stage has reached or passed that stage.
    fn selected_stage_ended(&self) -> bool {
        self.stage_sel > 0 && self.run_count >= self.stage_sel
    }

    /// Forgets the model history of every star (a new process).
    fn reset_models(&mut self) {
        self.prev_model = [None; MAX_IDS];
        self.crossings = [0; MAX_IDS];
        self.last_seen = [None; MAX_IDS];
    }

    /// Forgets the last model numbers seen: each stage is its own process,
    /// so a stage starting below the previous one's last model is no
    /// restart.
    fn forget_seen(&mut self) {
        self.last_seen = [None; MAX_IDS];
    }

    /// Returns the previous model number when `model` of star `slot` is a
    /// drop of the numbering (a restart) within a dumped stage.
    fn note_restart(&mut self, slot: usize, model: usize) -> Option<usize> {
        if self.stage_sel > 0 && self.run_count != self.stage_sel {
            return None;
        }
        let prev = self.last_seen[slot];
        if prev == Some(model) {
            return None;
        }
        self.last_seen[slot] = Some(model);
        prev.filter(|&p| model < p)
    }
}

struct DumpState {
    file: File,
    nmax: usize,
    nstars: usize,
    sel: Selector,
    nseen: [usize; MAX_IDS],
    last_model: [Option<usize>; MAX_IDS],
    /// Bitmask of solver schemas (`1 << 0` = Henyey `star_solver`,
    /// `1 << 1` = `RSP` `HYD`) whose `NAMES`/`EQNAMES` headers have already been
    /// emitted for each star slot in this stage, matching Fortran's separate
    /// `sd_named` / `sd_rsp_named` `save` flags.
    named_mask: [u8; MAX_IDS],
    /// Star has had its `nmax` models; nothing more is written for it, as in
    /// the MESA overlay. A relax restarts at model 0, so a later step can
    /// repeat the last dumped model number.
    finished: [bool; MAX_IDS],
    done: bool,
}

impl DumpState {
    fn all_expected_stars_complete(&self) -> bool {
        self.nseen[..self.nstars].iter().all(|&n| n >= self.nmax)
    }

    fn all_recorded_stars_complete(&self) -> bool {
        if !self.all_expected_stars_complete() {
            return false;
        }
        let mut any_recorded = false;
        for &n in &self.nseen {
            if n > 0 {
                any_recorded = true;
                if n < self.nmax {
                    return false;
                }
            }
        }
        any_recorded
    }

    fn is_stage_dump_complete(&self) -> bool {
        self.sel.selected_stage_ended()
            || (self.sel.stage_sel == 0
                && !self.sel.first_set
                && (self.done || self.all_recorded_stars_complete()))
    }

    fn mark_done_if_ready(&mut self) {
        if !self.done && self.all_expected_stars_complete() {
            self.done = true;
            let _ = writeln!(self.file, "DONE");
            let _ = self.file.flush();
        }
    }

    fn record_with(
        &mut self,
        id: usize,
        kind: u8,
        model: usize,
        names: impl FnOnce() -> (Vec<String>, Vec<String>, usize, usize, usize),
        f: impl FnOnce(&mut String, usize, bool),
    ) {
        if id == 0 || id > MAX_IDS {
            return;
        }
        let slot = id - 1;
        let new_stage = self.sel.count_stage();
        if new_stage {
            self.sel.forget_seen();
        }
        if new_stage && self.sel.stage_sel > 0 {
            // A new process: its models are counted afresh.
            self.sel.reset_models();
            self.nseen = [0; MAX_IDS];
            self.last_model = [None; MAX_IDS];
            self.named_mask = [0; MAX_IDS];
            self.finished = [false; MAX_IDS];
        }
        if self.done {
            return;
        }
        if let Some(prev) = self.sel.note_restart(slot, model) {
            let stage = self.sel.run_count;
            let _ = writeln!(self.file, "RESTART {id} {model} {prev} {stage}");
        }
        if !self.sel.admit(slot, model) {
            return;
        }
        let mut new_model = false;
        if !self.finished[slot] && self.last_model[slot] != Some(model) {
            if self.nseen[slot] >= self.nmax {
                self.finished[slot] = true;
            } else {
                self.nseen[slot] += 1;
                self.last_model[slot] = Some(model);
                new_model = true;
            }
        }
        if self.finished[slot] {
            self.mark_done_if_ready();
            return;
        }
        let mut buf = String::new();
        if should_emit_names(&mut self.named_mask, slot, kind) {
            let (vars, equs, nvar_hydro, species, nz) = names();
            let _ = write!(
                buf,
                "NAMES {id} {} {nvar_hydro} {species} {nz}",
                vars.len()
            );
            for v in &vars {
                let _ = write!(buf, " {v}");
            }
            let _ = write!(buf, "\nEQNAMES {id} {}", equs.len());
            for e in &equs {
                let _ = write!(buf, " {e}");
            }
            buf.push('\n');
        }
        f(&mut buf, id, new_model);
        let _ = self.file.write_all(buf.as_bytes());
    }
}

static DUMP: OnceLock<Option<Mutex<DumpState>>> = OnceLock::new();

fn dump() -> Option<&'static Mutex<DumpState>> {
    DUMP.get_or_init(|| {
        let path = std::env::var("SPYRES_STEPDUMP").ok()?;
        if path.trim().is_empty() {
            return None;
        }
        let nmax = std::env::var("SPYRES_STEPDUMP_STEPS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(3);
        let nstars = nstars_from_env();
        let first_env = std::env::var("SPYRES_STEPDUMP_FIRST")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        let first_model = first_env.unwrap_or(0);
        let occurrence = env_count("SPYRES_STEPDUMP_OCCURRENCE", 1).max(1);
        let stage_sel = env_count("SPYRES_STEPDUMP_STAGE", 0);
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path.trim())
            .ok()?;
        let first_text = first_env.map_or_else(
            || String::from("first of the run"),
            |m| m.to_string(),
        );
        let stage_text = if stage_sel == 0 {
            String::from("all")
        } else {
            stage_sel.to_string()
        };
        let _ = writeln!(file, "# first_model: {first_text}");
        let _ = writeln!(file, "# steps_per_star: {nmax}");
        let _ = writeln!(file, "# expected_stars: {nstars}");
        let _ = writeln!(file, "# occurrence: {occurrence}");
        let _ = writeln!(file, "# stage: {stage_text}");
        let _ = writeln!(file, "# restarts: recorded");
        let _ = writeln!(file, "RUN");
        Some(Mutex::new(DumpState {
            file,
            nmax,
            nstars,
            sel: Selector {
                first_model,
                first_set: first_env.is_some(),
                occurrence,
                stage_sel,
                run_count: 0,
                stage_counted: false,
                prev_model: [None; MAX_IDS],
                crossings: [0; MAX_IDS],
                last_seen: [None; MAX_IDS],
            },
            nseen: [0; MAX_IDS],
            last_model: [None; MAX_IDS],
            named_mask: [0; MAX_IDS],
            finished: [false; MAX_IDS],
            done: false,
        }))
    })
    .as_ref()
}

fn env_count(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

fn parse_nstars_value(raw: &str) -> Result<usize, String> {
    let trimmed = raw.trim();
    let n = trimmed.parse::<usize>().map_err(|_| {
        format!(
            "invalid SPYRES_STEPDUMP_NSTARS={raw:?}: \
             expected integer in 1..={MAX_IDS}"
        )
    })?;
    if n == 0 || n > MAX_IDS {
        return Err(format!(
            "invalid SPYRES_STEPDUMP_NSTARS={n}: \
             expected integer in 1..={MAX_IDS}"
        ));
    }
    Ok(n)
}

fn nstars_from_env() -> usize {
    match std::env::var("SPYRES_STEPDUMP_NSTARS") {
        Ok(raw) => {
            parse_nstars_value(&raw).unwrap_or_else(|msg| panic!("{msg}"))
        }
        Err(std::env::VarError::NotPresent) => 1,
        Err(std::env::VarError::NotUnicode(_)) => {
            panic!("invalid SPYRES_STEPDUMP_NSTARS: not valid UTF-8")
        }
    }
}

/// Marks the start of a `./rn` stage (one MESA process). The stage counts
/// toward `SPYRES_STEPDUMP_STAGE` once it reaches the solver, as a MESA
/// process counts once it writes its `RUN` record.
pub fn begin_stage() {
    let Some(mtx) = dump() else { return };
    if let Ok(mut st) = mtx.lock() {
        st.sel.stage_counted = false;
    }
}

/// Returns `true` once the selected stage's window is complete, so the step
/// loop can stop: nothing later is dumped. Always `false` without
/// `SPYRES_STEPDUMP_STAGE`.
#[must_use]
pub fn stop_after_window() -> bool {
    let Some(mtx) = dump() else { return false };
    let Ok(st) = mtx.lock() else { return false };
    st.sel.stage_sel > 0 && st.sel.run_count >= st.sel.stage_sel && st.done
}

/// Returns `true` when the stage that just ended was the selected one,
/// whether or not its window was complete: later stages are not dumped.
#[must_use]
pub fn selected_stage_ended() -> bool {
    let Some(mtx) = dump() else { return false };
    let Ok(st) = mtx.lock() else { return false };
    st.sel.selected_stage_ended()
}

/// Returns `true` when the active step dump needs no later `./rn` stages:
/// either [`selected_stage_ended`] is `true`, or an unselected start-of-run
/// dump (`stage_sel == 0 && !first_set`) has already closed (`done`) or
/// recorded at least `nmax` models for every expected and every recorded star.
#[must_use]
pub fn stage_dump_complete() -> bool {
    let Some(mtx) = dump() else { return false };
    let Ok(st) = mtx.lock() else { return false };
    st.is_stage_dump_complete()
}

/// Returns `true` when `SPYRES_STEPDUMP_EVERY_CALL` asks for the per-zone
/// records at every solver call, not only the first call of a model.
#[must_use]
pub(crate) fn every_call() -> bool {
    static EVERY_CALL: OnceLock<bool> = OnceLock::new();
    *EVERY_CALL.get_or_init(|| {
        std::env::var("SPYRES_STEPDUMP_EVERY_CALL")
            .is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0")
    })
}

/// Returns `true` when `SPYRES_STEPDUMP` is set, so callers can skip
/// assembling record arguments otherwise.
#[must_use]
pub fn active() -> bool {
    dump().is_some()
}

/// Returns the current thread's active MESA `s% id` (`1` by default).
#[must_use]
pub(crate) fn current_star_id() -> usize {
    CURRENT_ID.with(Cell::get)
}

/// Runs `f` with the dump's star id set to `id` (MESA `s% id`).
pub fn with_star_id<R>(id: usize, f: impl FnOnce() -> R) -> R {
    let prev = CURRENT_ID.with(|c| c.replace(id));
    let out = f();
    CURRENT_ID.with(|c| c.set(prev));
    out
}

/// Decides whether a record of `model` is written and passes the open file.
///
/// `f` receives the file, the star id and whether this is the first record
/// of this model for this star. Returns without calling `f` when the dump is
/// off or this star has already had its `SPYRES_STEPDUMP_STEPS` models.
pub fn record(
    model: usize,
    names: impl FnOnce() -> (Vec<String>, Vec<String>, usize, usize, usize),
    f: impl FnOnce(&mut String, usize, bool),
) {
    record_kind(1, model, names, f);
}

/// Variant of [`record`] tagged with a solver schema `kind` (`1` = Henyey
/// `star_solver`, `2` = `RSP` `HYD`) so each schema emits its
/// `NAMES`/`EQNAMES` header once per star slot per stage, matching Fortran.
pub fn record_kind(
    kind: u8,
    model: usize,
    names: impl FnOnce() -> (Vec<String>, Vec<String>, usize, usize, usize),
    f: impl FnOnce(&mut String, usize, bool),
) {
    let Some(mtx) = dump() else { return };
    let id = CURRENT_ID.with(Cell::get);
    let Ok(mut st) = mtx.lock() else { return };
    st.record_with(id, kind, model, names, f);
}

fn should_emit_names(mask: &mut [u8; MAX_IDS], slot: usize, kind: u8) -> bool {
    let bit = 1_u8
        .checked_shl(u32::from(kind.saturating_sub(1)))
        .unwrap_or(0);
    if bit == 0 || (mask[slot] & bit) != 0 {
        return false;
    }
    mask[slot] |= bit;
    true
}

/// Appends ` <hex>` for the IEEE-754 bits of `x` (Fortran `Z16.16`).
pub fn push_hex(buf: &mut String, x: f64) {
    let _ = write!(buf, " {:016X}", x.to_bits());
}

/// Appends one record line: `tag id model`, the integers in `ints`, the
/// values in `vals` as hex, then the integers in `tail`.
pub fn push_line(
    buf: &mut String,
    tag: &str,
    id: usize,
    model: usize,
    ints: &[i64],
    vals: &[f64],
    tail: &[i64],
) {
    let _ = write!(buf, "{tag} {id} {model}");
    for i in ints {
        let _ = write!(buf, " {i}");
    }
    for &v in vals {
        push_hex(buf, v);
    }
    for i in tail {
        let _ = write!(buf, " {i}");
    }
    buf.push('\n');
}

#[cfg(test)]
#[path = "../unit_tests/inline/io_stepdump.rs"]
mod tests;
