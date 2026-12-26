// SPDX-License-Identifier: GPL-3.0-or-later
//! Case hooks (`#2225`): the star's side of a MESA case's
//! `run_star_extras.f90`.
//!
//! A case's extras do one or more of four things: write output, stop the
//! run, change controls or state between steps, and change physics through
//! `other_*` routines. A [`StarHooks`] set is case-side code (it lives
//! outside the library crates, which hold no case names) that declares
//! what the case's extras do and runs the parts this crate can call:
//!
//! - its [`Declaration`] names, for every `x_ctrl`, `x_integer_ctrl`,
//!   `x_logical_ctrl` and `x_character_ctrl` entry the case sets, how the
//!   extras use it ([`ControlUse`], with the upstream `file:line` of each
//!   read), and the outputs MESA writes that the run does not; the case
//!   intake takes these instead of refusing the entries, and the run
//!   record lists what is not written;
//! - [`StarHooks::check_model`] and [`StarHooks::finish_step`] are MESA's
//!   `extras_check_model` and `extras_finish_step`, called after each
//!   accepted step in MESA's order: built-in stop conditions, then
//!   `check_model` if none stopped, then `finish_step` always
//!   (`star/job/run_star_support.f90:211-212, 733-737`);
//! - [`StarHooks::startup`] and [`StarHooks::after_evolve`] are MESA's
//!   `extras_startup`, once before the first step, and
//!   `extras_after_evolve`, once after the last
//!   (`run_star_support.f90:478-480, 880-881`).
//!
//! The engine-level [`spyres_next_engine::extras::Extras`] keeps the
//! per-zone and per-try hooks (`extra_heat`, and its own per-try
//! `check_model` for hooks that need no species or report quantities).

use spyres_next_engine::micro::NetOut;
use spyres_next_engine::state::{Derived, State};

use crate::report::Report;
use crate::run::HistoryRow;
use crate::species::Species;

/// How a case's extras use one `x_*ctrl` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlUse {
    /// Read by the named hook of this set, which reproduces what upstream
    /// does with it.
    Hook(&'static str),
    /// Read only to form output; the text says which output, which the
    /// run does not write.
    OutputOnly(&'static str),
    /// Read by nothing in the case's extras.
    Unread,
}

/// One `x_*ctrl` entry of a case and its use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlDecl {
    /// The entry as the intake names it, lower case: `x_ctrl(2)`.
    pub name: &'static str,
    /// How the extras use it.
    pub usage: ControlUse,
    /// Every upstream read, as `file:line` at MESA `26.4.1` (empty for
    /// [`ControlUse::Unread`]).
    pub reads: &'static str,
}

/// What a case's extras do, as its hook set declares it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Declaration {
    /// SHA-256 (lower-case hex) of the case's `src/run_star_extras.f90` at
    /// MESA `26.4.1`, which the declaration was written from; the intake
    /// refuses the declaration for any other file.
    pub extras_sha256: &'static str,
    /// Every `x_*ctrl` entry the case's inlists set, and any the hooks
    /// read at their default.
    pub controls: &'static [ControlDecl],
    /// Outputs MESA writes for this case that the run does not, each with
    /// its upstream `file:line`.
    pub not_written: &'static [&'static str],
    /// Every upstream `file:line` where the extras ask MESA to redo or
    /// retry a step (`extras_check_model = redo` or `retry`). The hooks
    /// run once per accepted step and can only carry on or stop
    /// ([`StepAction`]); a redo or retry needs a call on each try, before
    /// the step is accepted, which the engine does not make yet, so the
    /// intake refuses a declaration that lists any.
    pub redo_or_retry: &'static [&'static str],
}

impl Declaration {
    /// The declaration of entry `name` (lower case), if any.
    #[must_use]
    pub fn control(&self, name: &str) -> Option<&ControlDecl> {
        self.controls.iter().find(|c| c.name == name)
    }
}

/// What a step hook asks for. There is no redo or retry: the hooks see
/// accepted steps only (see [`Declaration::redo_or_retry`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepAction {
    /// Carry on.
    Continue,
    /// Stop the run after this step, with the reason for the run record.
    Terminate(String),
}

/// What [`StarHooks::check_model`] and [`StarHooks::finish_step`] see:
/// the accepted state, its species, its history row and its report
/// quantities.
#[derive(Debug, Clone, Copy)]
pub struct FinishView<'a> {
    /// The accepted state.
    pub state: &'a State,
    /// Its species, in the order of `state.x`.
    pub species: &'a Species,
    /// Its equation of state and the quantities derived from it.
    pub derived: &'a Derived,
    /// Its nuclear network output.
    pub net: &'a NetOut,
    /// Its history row.
    pub row: &'a HistoryRow,
    /// Its report quantities, formed on demand.
    pub report: &'a Report<'a>,
}

/// What [`StarHooks::startup`] sees: the model the run starts from.
#[derive(Debug, Clone, Copy)]
pub struct StartView<'a> {
    /// The starting state.
    pub state: &'a State,
    /// Its species, in the order of `state.x`.
    pub species: &'a Species,
    /// Its report quantities, formed on demand, without the network's
    /// category powers (the burning powers return an error).
    pub report: &'a Report<'a>,
}

/// What [`StarHooks::after_evolve`] sees: the last state of the run and
/// why the run stopped.
#[derive(Debug, Clone, Copy)]
pub struct EndView<'a> {
    /// The last state: the last accepted step's, or the starting state
    /// when no step was accepted.
    pub state: &'a State,
    /// Its species, in the order of `state.x`.
    pub species: &'a Species,
    /// Its report quantities, formed on demand, without the network's
    /// category powers (the burning powers return an error).
    pub report: &'a Report<'a>,
    /// Why the run stopped, as the run record gives it.
    pub stop: &'a str,
}

/// What [`StarHooks::after_evolve`] reports: the values upstream writes
/// at the end of the run, for the run record, and the lines it prints.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Ending {
    /// Named values, in upstream's order.
    pub values: Vec<(&'static str, f64)>,
    /// The lines upstream prints about them, such as the outcome of its
    /// own check against expected values.
    pub lines: Vec<String>,
}

/// A case's hook set.
pub trait StarHooks {
    /// What the case's extras do.
    fn declaration(&self) -> &Declaration;

    /// MESA's `extras_startup`, once before the first step, on the model
    /// the run starts from (`run_star_support.f90:478-480`, after the
    /// model is loaded and the star-job changes are made).
    ///
    /// # Errors
    /// As [`Self::finish_step`].
    fn startup(&mut self, view: &StartView<'_>) -> Result<(), String> {
        let _ = view;
        Ok(())
    }

    /// MESA's `extras_after_evolve`, once after the evolution loop
    /// however the run stopped (`run_star_support.f90:880-881`); not
    /// called when the run ends with an error.
    ///
    /// # Errors
    /// As [`Self::finish_step`].
    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        let _ = view;
        Ok(None)
    }

    /// MESA's `extras_check_model`, on each accepted step when no built-in
    /// stop condition has ended the run (`run_star_support.f90:211-212`).
    /// Upstream calls it on every converged try, before the timestep
    /// limits judge the try; here it sees only accepted steps, since the
    /// engine's tries are not MESA's. That is enough for a hook that only
    /// stops the run; one that asks for a redo or retry needs the per-try
    /// call, and its declaration is refused until that exists
    /// ([`Declaration::redo_or_retry`]).
    ///
    /// # Errors
    /// As [`Self::finish_step`].
    fn check_model(
        &mut self,
        view: &FinishView<'_>,
    ) -> Result<StepAction, String> {
        let _ = view;
        Ok(StepAction::Continue)
    }

    /// MESA's `extras_finish_step`, after each accepted step, after the
    /// built-in stop conditions and [`Self::check_model`]. `stopping` is
    /// true when one of those has already ended the run: upstream still
    /// calls the hook once and keeps the stop
    /// (`run_star_support.f90:733-737`).
    ///
    /// # Errors
    /// A hook that meets a branch it does not reproduce returns an error
    /// rather than carrying on.
    fn finish_step(
        &mut self,
        view: &FinishView<'_>,
        stopping: bool,
    ) -> Result<StepAction, String> {
        let _ = (view, stopping);
        Ok(StepAction::Continue)
    }
}
