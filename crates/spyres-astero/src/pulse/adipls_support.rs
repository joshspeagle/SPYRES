// SPDX-License-Identifier: GPL-3.0-or-later
//! Upstream `adipls_support` bridge connecting `spyres-star` models and
//! [`AsteroSearchControls`] to the pure-Rust `spyres-adipls` oscillation
//! solver (`astero/private/adipls_support.f90` and
//! `astero/private/astero_support.f90:108-156`).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Instant;

use spyres_adipls::adipls_ofiles::{AdiplsIo, Cofile, UnitWrite};
use spyres_adipls::{
    dfsig_from_delta_nu, fgong_amdl, parse_adipls_pruned_file,
    parse_redistrb_pruned_file, resolve_store_model_flags,
    sig_fac_adipls_support, sig_fac_astero_support, sig_from_nu_uhz,
    spcout_adi as adipls_core_spcout_adi, srdist_parameter_call_records,
    store_amdl, AdiplsCallerFlags, AdiplsControlState, AdiplsError,
    AdiplsInput, AdiplsSolver, AmdlAa, AsteroDefPulseFlags, Csummm,
    DefaultSigoutHandler, FgongModel, NoopTapObserver, ObsSt, RedistrbInput,
    SetAdiplsControlsArgs, SigoutArgs, SigoutHandler, SrdistArrays,
    SrdistState, StoreAmdlOutput, COMGRP_NNMAX, IAA_ARG, IVARMD,
};
use spyres_const::{RSUN, STANDARD_CGRAV};
use spyres_schema::provenance::{
    ControlWriteLog, ProvenanceValue, SourceLocation, WriteKind, WriteRecord,
};
use spyres_star::cached_photosphere_info;
use spyres_star::controls::StarError;
use spyres_star::pulse::pulse::{
    default_fgong_header, get_pulse_data, PulseDataset,
};
use spyres_star::pulse::write::{
    fortran_0pe, write_fgong_data, PulseWriteError, FGONG_IVAR,
};
use spyres_star::state::model::StarModel;

use crate::inlist::controls::AsteroSearchControls;
use crate::pulse::gyre_support::{
    num_string, store_new_oscillation_results, OscResult,
};
use crate::pulse::tap::pulse_tap_write;

/// Callback signature matching `astero_other_procs% other_adipls_mode_info`
/// (`astero/private/adipls_support.f90:176-179`).
pub type AdiplsModeInfoFn = fn(
    i32,
    i32,
    i32,
    f64,
    f64,
    &[f64],
    &[f64],
    usize,
    usize,
) -> Result<(), StarError>;

type SolverMap = Mutex<HashMap<PathBuf, Arc<AdiplsSolver>>>;

fn solver_map() -> &'static SolverMap {
    static SOLVERS: OnceLock<SolverMap> = OnceLock::new();
    SOLVERS.get_or_init(Mutex::default)
}

fn solver_key(case_dir: &Path) -> PathBuf {
    fs::canonicalize(case_dir).unwrap_or_else(|_| case_dir.to_path_buf())
}

/// Start a new astero run in `case_dir`: the next [`AsteroAdipls`] reads
/// `adipls.c.pruned.in` and starts from a fresh solver.
///
/// Upstream is one run per process, so every `save`d value starts fresh
/// (`astero_run_support.f90:120`, `run_adipls(first_time = .true.)`). Within
/// the run, every [`AsteroAdipls`] for the same case directory shares one
/// solver, as the tracks of one search share the `save`d state upstream.
pub(crate) fn begin_adipls_run(case_dir: &Path) {
    solver_map()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .remove(&solver_key(case_dir));
}

/// The solver of the current run in `case_dir`, if one has been set up.
fn current_solver(case_dir: &Path) -> Option<Arc<AdiplsSolver>> {
    solver_map()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&solver_key(case_dir))
        .map(Arc::clone)
}

/// The solver of the current run in `case_dir`, built from `input` when the
/// run has none yet.
///
/// Upstream's `setup_adipls` reads `adipls.c.pruned.in` once, and a later
/// call with `i_paramset = 1` skips the parameter read (`adipls.c.d.f:489`,
/// `init_paramset`), so a changed file mid-run changes nothing. The `save`d
/// state of `signew`, the `f3int` of `delta2`, `iordtr` and the
/// trial-frequency files live on across every model that follows. Calls on
/// one solver must be serialised.
fn process_solver(case_dir: &Path, input: AdiplsInput) -> Arc<AdiplsSolver> {
    let mut map = solver_map().lock().unwrap_or_else(PoisonError::into_inner);
    Arc::clone(
        map.entry(solver_key(case_dir))
            // MESA runs in the case directory, where ADIPLS writes its
            // files (`adipls.c.d.f:1506-1522`); `set_output_root` redirects
            // them with the other per-model outputs.
            .or_insert_with(|| {
                Arc::new(
                    AdiplsSolver::new(input)
                        .with_io_dir(case_dir.to_path_buf()),
                )
            }),
    )
}

/// `iounit_dev_null` of `run_adipls` (`astero/private/adipls_support.f90:367`),
/// the unit `alloc_iounit` returns in the MESA 26.4.1 astero runs.
const ADIPLS_STDOUT_UNIT: i32 = 29;

/// Stateful ADIPLS asteroseismic solver driver matching MESA's
/// `adipls_support` lifecycle (`init`, `store_model_for_adipls`,
/// `do_adipls_get_one_el_info`, `get_one_el_info`).
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct AsteroAdipls {
    solver: Arc<AdiplsSolver>,
    controls: AdiplsControlState,
    case_dir: PathBuf,
    redistrb_input: Option<RedistrbInput>,
    /// `save`d state of `srdist` after its parameter-reading first call.
    srdist_state: Option<SrdistState>,
    /// `common/comgrp/ omgrtp(nnmax)` that `srdist` writes
    /// (`srdist.c.d.f:1087-1091`).
    comgrp_omgrtp: Vec<f64>,
    astero_def_flags: AsteroDefPulseFlags,
    default_add_atmosphere: bool,
    default_do_redistribute_mesh: bool,
    stored_model: Option<StoreAmdlOutput>,
    adipls_irotkr: i32,
    adipls_nprtkr: i32,
    adipls_igm1kr: i32,
    adipls_npgmkr: i32,
    write_fgong_for_each_model: bool,
    fgong_prefix: String,
    fgong_postfix: String,
    model_num_digits: usize,
    astero_results_dir: PathBuf,
    mode_output_dir: PathBuf,
    save_mode_model_number: isize,
    save_mode_filename: String,
    el_to_save: i32,
    order_to_save: i32,
    use_other_adipls_mode_info: bool,
    other_adipls_mode_info: Option<AdiplsModeInfoFn>,
    trace_time_in_oscillation_code: bool,
    last_oscillation_elapsed_sec: Option<f64>,
    total_time_in_oscillation_code: f64,
    write_log: ControlWriteLog,
}

impl AsteroAdipls {
    /// Returns the append-only runtime write log for copied control fields.
    #[must_use]
    pub const fn write_log(&self) -> &ControlWriteLog {
        &self.write_log
    }

    /// Start a new astero run in `case_dir` (upstream `run_adipls` with
    /// `first_time = .true.` at the start of a process): the next
    /// [`Self::init`] starts from a fresh solver, and every later `init` for
    /// the same directory shares it until the next call.
    pub fn begin_run(case_dir: &Path) {
        begin_adipls_run(case_dir);
    }

    /// Initialize [`AsteroAdipls`] from `case_dir/adipls.c.pruned.in` and
    /// `ctrl` (`do_redistribute_mesh = false`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if `ctrl.oscillation_code` is not
    /// `"adipls"` or if `adipls.c.pruned.in` fails parsing, or
    /// [`StarError::IoError`] if `adipls.c.pruned.in` cannot be read.
    pub fn init(
        case_dir: &Path,
        ctrl: &AsteroSearchControls,
    ) -> Result<Self, StarError> {
        Self::init_with_redistribute(case_dir, ctrl, false)
    }

    /// Initialize [`AsteroAdipls`] from `case_dir/adipls.c.pruned.in`, also
    /// parsing `case_dir/redistrb.c.pruned.in` when `do_redistribute_mesh` is
    /// `true` (matching MESA startup parsing in `adipls_support_procs`).
    ///
    /// Runtime mesh redistribution (`redist_mesh = true` during
    /// [`Self::store_model`]) runs `srdist` with these parameters.
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if `ctrl.oscillation_code !=
    /// "adipls"` or either pruned input file fails validation, or
    /// [`StarError::IoError`] if reading a file fails.
    pub fn init_with_redistribute(
        case_dir: &Path,
        ctrl: &AsteroSearchControls,
        do_redistribute_mesh: bool,
    ) -> Result<Self, StarError> {
        if !ctrl.oscillation_code.trim().eq_ignore_ascii_case("adipls") {
            return Err(StarError::InvalidInput(format!(
                "AsteroAdipls::init requires oscillation_code == 'adipls', got '{}'",
                ctrl.oscillation_code
            )));
        }

        let (solver, controls) = Self::setup_adipls(case_dir)?;
        let redistrb_input =
            Self::setup_redist(case_dir, do_redistribute_mesh)?;

        Ok(Self {
            solver,
            controls,
            case_dir: case_dir.to_path_buf(),
            srdist_state: redistrb_input.map(SrdistState::new),
            comgrp_omgrtp: vec![0.0_f64; COMGRP_NNMAX],
            redistrb_input,
            astero_def_flags: AsteroDefPulseFlags {
                add_center_point: ctrl.add_center_point,
                keep_surface_point: ctrl.keep_surface_point,
            },
            default_add_atmosphere: ctrl.add_atmosphere,
            default_do_redistribute_mesh: do_redistribute_mesh,
            stored_model: None,
            adipls_irotkr: ctrl.adipls_irotkr,
            adipls_nprtkr: ctrl.adipls_nprtkr,
            adipls_igm1kr: ctrl.adipls_igm1kr,
            adipls_npgmkr: ctrl.adipls_npgmkr,
            write_fgong_for_each_model: ctrl.write_fgong_for_each_model,
            fgong_prefix: ctrl.fgong_prefix.clone(),
            fgong_postfix: ctrl.fgong_postfix.clone(),
            model_num_digits: ctrl.model_num_digits,
            astero_results_dir: case_dir.join(&ctrl.astero_results_directory),
            mode_output_dir: case_dir.to_path_buf(),
            save_mode_model_number: ctrl.save_mode_model_number,
            save_mode_filename: ctrl.save_mode_filename.clone(),
            el_to_save: ctrl.el_to_save,
            order_to_save: ctrl.order_to_save,
            use_other_adipls_mode_info: false,
            other_adipls_mode_info: None,
            trace_time_in_oscillation_code: ctrl.trace_time_in_oscillation_code,
            last_oscillation_elapsed_sec: None,
            total_time_in_oscillation_code: 0.0,
            write_log: ControlWriteLog::new("stage_1"),
        })
    }

    fn setup_adipls(
        case_dir: &Path,
    ) -> Result<(Arc<AdiplsSolver>, AdiplsControlState), StarError> {
        let solver = if let Some(solver) = current_solver(case_dir) {
            // Not read again (`adipls.c.d.f:489`).
            solver
        } else {
            let adipls_path = case_dir.join("adipls.c.pruned.in");
            let input = parse_adipls_pruned_file(&adipls_path)
                .map_err(map_adipls_err)?;
            process_solver(case_dir, input)
        };
        let controls = AdiplsControlState::from_input(solver.input());
        Ok((solver, controls))
    }

    fn setup_redist(
        case_dir: &Path,
        do_redistribute_mesh: bool,
    ) -> Result<Option<RedistrbInput>, StarError> {
        if do_redistribute_mesh {
            let redistrb_path = case_dir.join("redistrb.c.pruned.in");
            Ok(Some(
                parse_redistrb_pruned_file(&redistrb_path)
                    .map_err(map_adipls_err)?,
            ))
        } else {
            Ok(None)
        }
    }

    /// Configures optional `use_other_adipls_mode_info` callback
    /// (`astero/private/adipls_support.f90:176-179`).
    pub fn set_other_adipls_mode_info(
        &mut self,
        enabled: bool,
        hook: Option<AdiplsModeInfoFn>,
    ) {
        self.use_other_adipls_mode_info = enabled;
        self.other_adipls_mode_info = hook;
    }

    /// Borrow the active [`AdiplsControlState`] (`common/cadr_param/`,
    /// `common/cadi_param/`, `common/coutpt/`).
    #[must_use]
    pub const fn controls(&self) -> &AdiplsControlState {
        &self.controls
    }

    /// Updates [`AdiplsControlState`] matching `set_adipls_controls`
    /// (`astero/private/adipls_support.f90:539-587`).
    #[allow(clippy::too_many_arguments)]
    pub fn set_adipls_controls(
        &mut self,
        el: i32,
        nsel: i32,
        els1: f64,
        dels: f64,
        itrsig: i32,
        iscan: i32,
        sig1: f64,
        sig2: f64,
        dfsig: f64,
        nsig: i32,
        irotkr: i32,
        nprtkr: i32,
        igm1kr: i32,
        npgmkr: i32,
    ) {
        self.controls.apply_controls(&SetAdiplsControlsArgs {
            el,
            nsel,
            els1,
            dels,
            itrsig,
            iscan,
            sig1,
            sig2,
            dfsig,
            nsig,
            irotkr,
            nprtkr,
            igm1kr,
            npgmkr,
        });
    }

    /// Redirects per-model FGONG and eigenfunction output roots (e.g. when
    /// running under an explicit `output_root`).
    pub fn set_output_root(
        &mut self,
        output_root: &Path,
        results_subdir: &str,
    ) {
        self.mode_output_dir = output_root.to_path_buf();
        self.astero_results_dir = output_root.join(results_subdir);
        // ADIPLS's own files (`adipls.c.d.f:1506-1522`) follow.
        self.solver.set_io_dir(output_root.to_path_buf());
    }

    /// Wall-clock duration in seconds of the most recent ADIPLS solver call,
    /// populated on every [`Self::get_one_el_info`] / [`Self::do_adipls_get_one_el_info`].
    #[must_use]
    pub const fn last_oscillation_elapsed_sec(&self) -> Option<f64> {
        self.last_oscillation_elapsed_sec
    }

    /// Cumulative time spent in ADIPLS calls (`total_time_in_oscillation_code`,
    /// `astero/private/adipls_support.f90:405`).
    #[must_use]
    pub const fn total_time_in_oscillation_code(&self) -> f64 {
        self.total_time_in_oscillation_code
    }

    /// Borrow the underlying [`AdiplsInput`] parsed from `adipls.c.pruned.in`.
    #[must_use]
    pub fn input(&self) -> &AdiplsInput {
        self.solver.input()
    }

    /// Borrow the underlying [`AdiplsSolver`].
    #[must_use]
    pub fn solver(&self) -> &AdiplsSolver {
        &self.solver
    }

    /// Borrow the parsed [`RedistrbInput`] when `init_with_redistribute` was
    /// called with `do_redistribute_mesh = true`.
    #[must_use]
    pub const fn redistrb_input(&self) -> Option<&RedistrbInput> {
        self.redistrb_input.as_ref()
    }

    /// Borrow the currently cached [`StoreAmdlOutput`] (`x`, `aa`, `data`), if
    /// [`Self::store_model`] has been run.
    #[must_use]
    pub const fn stored_model(&self) -> Option<&StoreAmdlOutput> {
        self.stored_model.as_ref()
    }

    #[doc(hidden)]
    pub fn set_stored_model(&mut self, stored: StoreAmdlOutput) {
        self.stored_model = Some(stored);
    }

    /// Convert `model` into an ADIPLS AMDL buffer via `pulse_fgong` ->
    /// `fgong_amdl` -> `store_amdl` and cache it (`store_model_for_adipls` in
    /// `astero/private/adipls_support.f90:217-327`).
    ///
    /// Uses `ctrl.add_center_point` and `ctrl.keep_surface_point` from this
    /// instance's [`AsteroDefPulseFlags`] (passing those into
    /// [`resolve_store_model_flags`] to honor `#480` shadowing), and leaves AMDL
    /// rows `6..=9` explicitly uninitialized per `#479`.
    ///
    /// # Errors
    /// Propagates FGONG/AMDL errors and the errors of `redist_amdl`
    /// (`srdist`) when `redist_mesh` is `true`.
    pub fn store_model(
        &mut self,
        model: &StarModel,
        add_atmosphere: bool,
        redist_mesh: bool,
    ) -> Result<&StoreAmdlOutput, StarError> {
        self.store_model_with_caller_flags(
            model,
            self.astero_def_flags.add_center_point,
            self.astero_def_flags.keep_surface_point,
            add_atmosphere,
            redist_mesh,
        )
    }

    /// Variant of [`Self::store_model`] taking explicit caller endpoint flags
    /// (`caller_add_center_point`, `caller_keep_surface_point`) resolved
    /// through [`resolve_store_model_flags`] so `#480` shadowing against
    /// `astero_def` controls can be exercised and verified directly.
    ///
    /// # Errors
    /// Propagates FGONG/AMDL errors and the errors of `redist_amdl`
    /// (`srdist`) when `redist_mesh` is `true`.
    #[allow(clippy::fn_params_excessive_bools)]
    pub fn store_model_with_caller_flags(
        &mut self,
        model: &StarModel,
        caller_add_center_point: bool,
        caller_keep_surface_point: bool,
        add_atmosphere: bool,
        redist_mesh: bool,
    ) -> Result<&StoreAmdlOutput, StarError> {
        let resolved = resolve_store_model_flags(
            AdiplsCallerFlags {
                caller_add_center_point,
                caller_keep_surface_point,
                add_atmosphere,
                do_redistribute_mesh: redist_mesh,
            },
            self.astero_def_flags,
        );
        // `astero/private/adipls_support.f90:237-238`: deallocate old `x`, `aa`.
        self.stored_model = None;

        let PulseDataset::Fgong {
            global: global_data,
            point: point_data,
        } = get_pulse_data(
            model,
            "FGONG",
            resolved.add_center_point,
            resolved.keep_surface_point,
            resolved.add_atmosphere,
        )
        .map_err(|e| map_pulse_err(&e))?
        else {
            unreachable!("FGONG branch returns PulseDataset::Fgong");
        };

        if self.write_fgong_for_each_model {
            fs::create_dir_all(&self.astero_results_dir).map_err(|e| {
                StarError::IoError(format!(
                    "failed creating astero_results_directory '{}': {e}",
                    self.astero_results_dir.display()
                ))
            })?;
            let num_str = num_string(model.model_number, self.model_num_digits);
            let fgong_path = self.astero_results_dir.join(format!(
                "{}{}{}",
                self.fgong_prefix.trim(),
                num_str,
                self.fgong_postfix.trim()
            ));
            let text = write_fgong_data(
                &global_data,
                &point_data,
                &default_fgong_header(),
                model.controls.fgong_ivers,
            )
            .map_err(|e| StarError::InvalidInput(e.to_string()))?;
            fs::write(&fgong_path, text).map_err(|e| {
                StarError::IoError(format!(
                    "failed writing FGONG file '{}': {e}",
                    fgong_path.display()
                ))
            })?;
        }

        let nn = point_data.len();
        let mut flat = Vec::with_capacity(nn * FGONG_IVAR);
        for col in &point_data {
            flat.extend_from_slice(col);
        }

        let fgong_model = FgongModel::new(global_data, FGONG_IVAR, nn, flat)
            .map_err(map_adipls_err)?;

        let input = self.solver.input();
        let fg_amdl = fgong_amdl(input.cst.cgrav, &fgong_model)
            .map_err(map_adipls_err)?;

        // `astero/private/adipls_support.f90:234-235, 287`: local `iriche = 0`
        // and `iturpr = 0`, independent of `adipls.c.pruned.in`.
        let st = store_amdl(fg_amdl.nn, 0, 0, fg_amdl.data, &fg_amdl.aa)
            .map_err(map_adipls_err)?;

        // `astero/private/adipls_support.f90:293`: `redist_amdl`.
        let st = if resolved.do_redistribute_mesh {
            self.redist_amdl(&st)?
        } else {
            st
        };

        Ok(self.stored_model.insert(st))
    }

    /// `redist_amdl` (`astero/private/adipls_support.f90:302-324`): run
    /// `srdist` on the stored model with `nn_new = nn_redist` and replace
    /// `x`, `aa` and `nn` by the redistributed model.
    ///
    /// `aa_new(iaa_arg, nn_new)` is allocated uninitialised upstream and
    /// `srdist` writes rows `1..=ixrot` of points `2..=nn`, rows `1..=5` of
    /// point 1, and computes row 6 from the unset row 6 of the stored model
    /// (#479), so only rows `1..=5` are defined afterwards.
    fn redist_amdl(
        &mut self,
        st: &StoreAmdlOutput,
    ) -> Result<StoreAmdlOutput, StarError> {
        let state = self.srdist_state.as_mut().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "do_redistribute_mesh is set but srdist never read \
                 redistrb.c.pruned.in (setup_redist, \
                 astero/private/adipls_support.f90:463-533); upstream srdist \
                 would read its parameters from an unset unit (#169)",
            ))
        })?;
        // `nn_new = nn_redist` (`adipls_support.f90:311`), the first item
        // of the file (`:498`), which is `nn` of the parameter input.
        let nn_new = usize::try_from(state.cfg.nn).map_err(|_| {
            StarError::InvalidInput(format!(
                "nn_redist = {} allocates no points (adipls_support.f90:312)",
                state.cfg.nn
            ))
        })?;
        let nh0 = st.nn;
        let mut x = st.x.clone();
        let mut aa = vec![f64::NAN; IAA_ARG * nh0];
        for row in 1..=IAA_ARG {
            if st.aa.is_row_set(row).map_err(map_adipls_err)? {
                let vals = st.aa.row(row).map_err(map_adipls_err)?;
                for (n, v) in vals.iter().enumerate() {
                    aa[n * IAA_ARG + row - 1] = *v;
                }
            }
        }
        let mut data = st.data;
        let mut xn = vec![f64::NAN; nn_new];
        let mut an = vec![f64::NAN; IAA_ARG * nn_new];
        let mut nh = nh0;
        let mut nn = nn_new;
        let ierr_param = {
            let mut arrays = SrdistArrays {
                x: &mut x,
                aa: &mut aa,
                data: &mut data,
                xn: &mut xn,
                an: &mut an,
                nh: &mut nh,
                nn: &mut nn,
                ivar: IVARMD,
                iaa: IAA_ARG,
                ian: IAA_ARG,
                // `isprtp = 0` (`adipls_support.f90:512`).
                isprtp: 0,
                omgrtp: &mut self.comgrp_omgrtp,
                // `istdpr` is the `adipls.stdout` unit (`:378-379`), set by
                // `run_srdist` from the solver's `common/cstdio/`.
                istdpr: ADIPLS_STDOUT_UNIT,
                // `i_inout = 0` (`astero/private/adipls_support.f90:354, 315`).
                i_inout: 0,
            };
            self.solver
                .run_srdist(state, &mut arrays)
                .map_err(map_adipls_err)?
        };
        if ierr_param < 0 {
            // `adipls_support.f90:323`, then `mesa_error` at `:294-297`.
            return Err(StarError::InvalidInput(String::from(
                "failed in redist_amdl: srdist returned ierr_param = -1 \
                 (non-monotonic new mesh, srdist.c.d.f:1134-1139)",
            )));
        }
        let mut aa_out = AmdlAa::new_unset(nn);
        for row in 1..=5 {
            let vals: Vec<f64> =
                (0..nn).map(|n| an[n * IAA_ARG + row - 1]).collect();
            aa_out.set_row(row, vals).map_err(map_adipls_err)?;
        }
        xn.truncate(nn);
        Ok(StoreAmdlOutput {
            nn,
            iturpr: st.iturpr,
            data,
            x: xn,
            aa: aa_out,
        })
    }

    /// Evaluate all ADIPLS modes for degree `l` in `[nu1, nu2]` $\mu\mathrm{Hz}$
    /// following `astero/private/astero_support.f90:108-156`, returning results
    /// sorted by ascending `cyclic_freq`.
    ///
    /// Uses `R = RSUN * cached_photosphere_info(model).r_rsun`,
    /// `G = STANDARD_CGRAV`, `M = model.m_grav[0]`, and
    /// `sig_fac_astero_support(R, G, M)`.
    ///
    /// # Errors
    /// Returns [`StarError`] if geometry is invalid,
    /// storing or mesh redistribution (`srdist`) fails, `store_for_adipls = false` before any model was
    /// stored, or ADIPLS fails.
    #[allow(clippy::too_many_arguments)]
    pub fn get_one_el_info(
        &mut self,
        model: &StarModel,
        l: usize,
        nu1: f64,
        nu2: f64,
        iscan: i32,
        delta_nu_model: f64,
        store_for_adipls: bool,
    ) -> Result<Vec<OscResult>, StarError> {
        if model.m_grav.is_empty() {
            return Err(StarError::InvalidInput(String::from(
                "AsteroAdipls::get_one_el_info requires non-empty model.m_grav",
            )));
        }
        let el = i32::try_from(l).map_err(|_| {
            StarError::InvalidInput(format!("degree l={l} overflows i32"))
        })?;
        // `astero/private/astero_support.f90:109` reads cached `s% photosphere_r`.
        let r_cm = RSUN * cached_photosphere_info(model)?.r_rsun;
        let g_cgs = STANDARD_CGRAV;
        let m_g = model.m_grav[0];
        let sig_fac = sig_fac_astero_support(r_cm, g_cgs, m_g);
        // `astero/private/astero_support.f90:134` passes `do_redistribute_mesh`
        // (default `.true.` in `astero_search.defaults:1363`), not `.false.`.
        self.run_adipls_one_el(
            model,
            el,
            nu1,
            nu2,
            iscan,
            sig_fac,
            delta_nu_model,
            self.default_add_atmosphere,
            self.default_do_redistribute_mesh,
            store_for_adipls,
            0,
            1.0,
        )
    }

    /// Direct mirror of `do_adipls_get_one_el_info`
    /// (`astero/private/adipls_support.f90:50-130`) taking explicit `(r_cm,
    /// g_cgs, m_g, add_atmosphere, do_redistribute_mesh, store_for_adipls,
    /// nsel, dels)` and computing `sig_fac_adipls_support(r_cm, g_cgs, m_g)`.
    ///
    /// # Errors
    /// Returns [`StarError`] if arguments are invalid, runtime
    /// `do_redistribute_mesh = true`, storing fails, or ADIPLS fails.
    #[allow(clippy::too_many_arguments)]
    pub fn do_adipls_get_one_el_info(
        &mut self,
        model: &StarModel,
        l: i32,
        nu1: f64,
        nu2: f64,
        iscan: i32,
        r_cm: f64,
        g_cgs: f64,
        m_g: f64,
        delta_nu_model: f64,
        add_atmosphere: bool,
        do_redistribute_mesh: bool,
        store_for_adipls: bool,
        nsel: i32,
        dels: f64,
    ) -> Result<Vec<OscResult>, StarError> {
        self.do_adipls_get_one_el_info_with_save(
            model,
            l,
            nu1,
            nu2,
            iscan,
            r_cm,
            g_cgs,
            m_g,
            delta_nu_model,
            add_atmosphere,
            do_redistribute_mesh,
            store_for_adipls,
            false,
            self.order_to_save,
            &self.save_mode_filename.clone(),
            nsel,
            dels,
        )
    }

    /// Upstream `do_adipls_get_one_el_info` accepting explicit
    /// `(save_mode_info, order_to_save_in, save_mode_filename_in)` controls
    /// (`astero/private/adipls_support.f90:49-164`).
    ///
    /// Note upstream unconditionally overwrites `el_to_save`, `order_to_save`,
    /// and `save_mode_filename` (`adipls_support.f90:97-99`).
    ///
    /// # Errors
    /// Same as [`Self::do_adipls_get_one_el_info`].
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    pub fn do_adipls_get_one_el_info_with_save(
        &mut self,
        model: &StarModel,
        l: i32,
        nu1: f64,
        nu2: f64,
        iscan: i32,
        r_cm: f64,
        g_cgs: f64,
        m_g: f64,
        delta_nu_model: f64,
        add_atmosphere: bool,
        do_redistribute_mesh: bool,
        store_for_adipls: bool,
        save_mode_info: bool,
        order_to_save_in: i32,
        save_mode_filename_in: &str,
        nsel: i32,
        dels: f64,
    ) -> Result<Vec<OscResult>, StarError> {
        let _ = save_mode_info;
        self.do_adipls_get_one_el_info_full(
            model,
            l,
            nu1,
            nu2,
            iscan,
            r_cm,
            g_cgs,
            m_g,
            delta_nu_model,
            self.astero_def_flags.add_center_point,
            self.astero_def_flags.keep_surface_point,
            add_atmosphere,
            do_redistribute_mesh,
            store_for_adipls,
            order_to_save_in,
            save_mode_filename_in,
            nsel,
            dels,
        )
    }

    /// Full 19-argument `do_adipls_get_one_el_info` mirror including caller
    /// `add_center_point` and `keep_surface_point` (forwarded to
    /// [`Self::run_adipls`] and shadowed by `astero_def` inside
    /// `store_model_for_adipls` per `#480`;
    /// `astero/private/adipls_support.f90:49-164`).
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    pub fn do_adipls_get_one_el_info_full(
        &mut self,
        model: &StarModel,
        l: i32,
        nu1: f64,
        nu2: f64,
        iscan: i32,
        r_cm: f64,
        g_cgs: f64,
        m_g: f64,
        delta_nu_model: f64,
        caller_add_center_point: bool,
        caller_keep_surface_point: bool,
        add_atmosphere: bool,
        do_redistribute_mesh: bool,
        store_for_adipls: bool,
        order_to_save_in: i32,
        save_mode_filename_in: &str,
        nsel: i32,
        dels: f64,
    ) -> Result<Vec<OscResult>, StarError> {
        let mn = i64::try_from(model.model_number).ok();
        if self.el_to_save != l {
            let old = ProvenanceValue::Int(i64::from(self.el_to_save));
            self.el_to_save = l;
            self.write_log.record_write(WriteRecord {
                kind: WriteKind::MesaInternalWrite,
                namelist: "astero_search_controls",
                key: "el_to_save",
                subscript: None,
                old_value: Some(old),
                value: ProvenanceValue::Int(i64::from(l)),
                model_number: mn,
                source: SourceLocation::new(
                    "astero/private/adipls_support.f90:97",
                    None,
                    "astero_search_controls",
                ),
                reason: None,
                actor: None,
                site_id: Some("adipls_support:el_to_save:l97"),
            });
        }
        if self.order_to_save != order_to_save_in {
            let old = ProvenanceValue::Int(i64::from(self.order_to_save));
            self.order_to_save = order_to_save_in;
            self.write_log.record_write(WriteRecord {
                kind: WriteKind::MesaInternalWrite,
                namelist: "astero_search_controls",
                key: "order_to_save",
                subscript: None,
                old_value: Some(old),
                value: ProvenanceValue::Int(i64::from(order_to_save_in)),
                model_number: mn,
                source: SourceLocation::new(
                    "astero/private/adipls_support.f90:98",
                    None,
                    "astero_search_controls",
                ),
                reason: None,
                actor: None,
                site_id: Some("adipls_support:order_to_save:l98"),
            });
        }
        if self.save_mode_filename != save_mode_filename_in {
            let old = ProvenanceValue::String(self.save_mode_filename.clone());
            self.save_mode_filename = String::from(save_mode_filename_in);
            self.write_log.record_write(WriteRecord {
                kind: WriteKind::MesaInternalWrite,
                namelist: "astero_search_controls",
                key: "save_mode_filename",
                subscript: None,
                old_value: Some(old),
                value: ProvenanceValue::String(self.save_mode_filename.clone()),
                model_number: mn,
                source: SourceLocation::new(
                    "astero/private/adipls_support.f90:99",
                    None,
                    "astero_search_controls",
                ),
                reason: None,
                actor: None,
                site_id: Some("adipls_support:save_mode_filename:l99"),
            });
        }
        let sig_fac = sig_fac_adipls_support(r_cm, g_cgs, m_g);
        self.run_adipls_one_el_with_caller_flags(
            model,
            l,
            nu1,
            nu2,
            iscan,
            sig_fac,
            delta_nu_model,
            caller_add_center_point,
            caller_keep_surface_point,
            add_atmosphere,
            do_redistribute_mesh,
            store_for_adipls,
            nsel,
            dels,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_adipls_one_el(
        &mut self,
        model: &StarModel,
        l: i32,
        nu1: f64,
        nu2: f64,
        iscan: i32,
        sig_fac: f64,
        delta_nu_model: f64,
        add_atmosphere: bool,
        do_redistribute_mesh: bool,
        store_for_adipls: bool,
        nsel: i32,
        dels: f64,
    ) -> Result<Vec<OscResult>, StarError> {
        let cap_acp = self.astero_def_flags.add_center_point;
        let cap_ksp = self.astero_def_flags.keep_surface_point;
        self.run_adipls_one_el_with_caller_flags(
            model,
            l,
            nu1,
            nu2,
            iscan,
            sig_fac,
            delta_nu_model,
            cap_acp,
            cap_ksp,
            add_atmosphere,
            do_redistribute_mesh,
            store_for_adipls,
            nsel,
            dels,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn run_adipls_one_el_with_caller_flags(
        &mut self,
        model: &StarModel,
        l: i32,
        nu1: f64,
        nu2: f64,
        iscan: i32,
        sig_fac: f64,
        delta_nu_model: f64,
        caller_add_center_point: bool,
        caller_keep_surface_point: bool,
        add_atmosphere: bool,
        do_redistribute_mesh: bool,
        store_for_adipls: bool,
        nsel: i32,
        dels: f64,
    ) -> Result<Vec<OscResult>, StarError> {
        if l < 0 {
            return Err(StarError::InvalidInput(format!(
                "ADIPLS requires degree l >= 0, got {l}"
            )));
        }
        if iscan < 1 {
            return Err(StarError::InvalidInput(format!(
                "ADIPLS requires iscan >= 1, got {iscan}"
            )));
        }
        if !nu1.is_finite() || !nu2.is_finite() || nu2 <= nu1 {
            return Err(StarError::InvalidInput(format!(
                "ADIPLS requires finite frequency bounds with nu2 > nu1, got [{nu1}, {nu2}]"
            )));
        }
        if !sig_fac.is_finite() || sig_fac <= 0.0 {
            return Err(StarError::InvalidInput(format!(
                "ADIPLS invalid sig_fac={sig_fac}"
            )));
        }
        if !delta_nu_model.is_finite() {
            return Err(StarError::InvalidInput(format!(
                "ADIPLS invalid delta_nu_model={delta_nu_model}"
            )));
        }
        let sig1 = sig_from_nu_uhz(sig_fac, nu1);
        let sig2 = sig_from_nu_uhz(sig_fac, nu2);
        let dfsig = dfsig_from_delta_nu(sig_fac, delta_nu_model);

        self.set_adipls_controls(
            l,
            nsel,
            f64::from(l),
            dels,
            1,
            iscan,
            sig1,
            sig2,
            dfsig,
            2,
            self.adipls_irotkr,
            self.adipls_nprtkr,
            self.adipls_igm1kr,
            self.adipls_npgmkr,
        );

        self.run_adipls(
            model,
            false,
            store_for_adipls,
            caller_add_center_point,
            caller_keep_surface_point,
            add_atmosphere,
            do_redistribute_mesh,
        )
    }

    /// Executes `run_adipls` using the currently configured [`AdiplsControlState`]
    /// (`astero/private/adipls_support.f90:330-536`).
    ///
    /// When `first_time == true`, runs `setup_redist` and `setup_adipls`
    /// (`:358-363`) and returns an empty vector.
    ///
    /// # Errors
    /// Propagates setup, FGONG/AMDL export, mesh-redistribution, and solver errors.
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    pub fn run_adipls(
        &mut self,
        model: &StarModel,
        first_time: bool,
        store_model: bool,
        caller_add_center_point: bool,
        caller_keep_surface_point: bool,
        add_atmosphere: bool,
        do_redistribute_mesh: bool,
    ) -> Result<Vec<OscResult>, StarError> {
        if first_time {
            self.stored_model = None;
            let case_dir = self.case_dir.clone();
            begin_adipls_run(&case_dir);
            self.redistrb_input =
                Self::setup_redist(&case_dir, do_redistribute_mesh)?;
            if let Some(cfg) = &self.redistrb_input {
                // The parameter call `srdist(1, ...)` prints with `istdou =
                // istdpr = 6`, the terminal (`adipls_support.f90:508-518`).
                // `i_inout = 0` (`astero/private/adipls_support.f90:511-516`).
                let records = srdist_parameter_call_records(cfg, 6, 6, 0)
                    .map_err(map_adipls_err)?;
                AdiplsIo::new(case_dir.clone())
                    .write_all(&records)
                    .map_err(map_adipls_err)?;
            }
            self.srdist_state = self.redistrb_input.map(SrdistState::new);
            let (solver, controls) = Self::setup_adipls(&case_dir)?;
            self.solver = solver;
            self.controls = controls;
            return Ok(Vec::new());
        }
        // `close(iounit_dev_null)`, `open(unit=iounit_dev_null,
        // file='adipls.stdout')` and `istdou = istdpr = iounit_dev_null`
        // before every call (`adipls_support.f90:365-382`). Unit 29 is the
        // `alloc_iounit` result of the MESA 26.4.1 astero runs, read from a
        // trace of their `write` statements.
        self.solver
            .connect_stdout(ADIPLS_STDOUT_UNIT, "adipls.stdout")
            .map_err(map_adipls_err)?;
        if store_model {
            self.store_model_with_caller_flags(
                model,
                caller_add_center_point,
                caller_keep_surface_point,
                add_atmosphere,
                do_redistribute_mesh,
            )?;
        }

        let stored = self.stored_model.as_ref().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "ADIPLS store_for_adipls = false called before store_model",
            ))
        })?;
        let controls = self.controls;
        let l = controls.cadr_param.el as i32;
        let save_active = model.model_number.cast_signed()
            == self.save_mode_model_number
            && l == self.el_to_save;
        let save_path = resolve_mode_save_path(
            &self.mode_output_dir,
            &self.save_mode_filename,
        );
        let mut itrsig = controls.cadi_param.itrsig;
        let iscan_eff = controls.cadi_param.iscan;
        if iscan_eff > 1 && itrsig > 1 {
            itrsig = 1;
        }
        let inp = self.solver.input();
        let nfmode_now = self.solver.current_nfmode();
        let nfmod1 = nfmode_now / 10;
        let nfmode_lo = nfmode_now % 10;
        let nfmscn = i32::from(
            (iscan_eff > 1 && itrsig != 1 && nfmode_lo > 0)
                || (inp.int_ctrl.itmax == 0 && nfmod1 == 1),
        );
        let other_hook = if self.use_other_adipls_mode_info {
            Some(self.other_adipls_mode_info.ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "use_other_adipls_mode_info = .true. requires an \
                     installed other_adipls_mode_info hook \
                     (astero/private/adipls_support.f90:176-178, #1921)",
                ))
            })?)
        } else {
            None
        };
        let mut handler = AdiplsModeSaveSigoutHandler {
            inner: DefaultSigoutHandler::new(
                inp,
                // `irotkr` restored by `res_adipar(2, ...)` (`adipls.c.d.f:1269-1273`).
                controls.cadi_param.irotkr,
                controls.coutpt.nprtkr,
                controls.coutpt.igm1kr,
                controls.coutpt.npgmkr,
                nfmscn,
                self.solver.setup().nobs_stmx,
            ),
            save_active,
            target_el: self.el_to_save,
            target_order: self.order_to_save,
            save_path,
            other_hook,
            save_err: None,
        };
        let t0 = Instant::now();
        let mut obs = NoopTapObserver;
        let call_out = self
            .solver
            .run_call_with_hooks(
                &controls,
                &stored.x,
                &stored.aa,
                stored.data,
                &mut obs,
                &mut handler,
            )
            .map_err(map_adipls_err)?;
        let elapsed = t0.elapsed().as_secs_f64();
        self.last_oscillation_elapsed_sec = Some(elapsed);
        if self.trace_time_in_oscillation_code {
            self.total_time_in_oscillation_code += elapsed;
            eprintln!("time in adipls: {elapsed:.6} s");
        }
        if let Some(err) = handler.save_err.take() {
            return Err(err);
        }
        if call_out.ierr_param != 0 {
            return Err(StarError::MicrophysicsError(format!(
                "ADIPLS returned non-zero ierr_param={}",
                call_out.ierr_param
            )));
        }

        let mut modes: Vec<OscResult> = handler
            .inner
            .state
            .mode_store
            .records
            .into_iter()
            .map(|m| OscResult {
                el: m.el,
                order: m.order,
                em: m.em,
                inertia: m.inertia,
                cyclic_freq: m.cyclic_freq_uhz,
                growth_rate: m.growth_rate,
            })
            .collect();
        pulse_tap_write("adipls", model.model_number, store_model, &modes);
        modes.sort_by(|a, b| a.cyclic_freq.total_cmp(&b.cyclic_freq));
        Ok(modes)
    }
}

fn resolve_mode_save_path(base_dir: &Path, raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    let rel = if trimmed.is_empty() {
        "save_mode.data"
    } else {
        trimmed
    };
    let p = Path::new(rel);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

struct AdiplsModeSaveSigoutHandler {
    inner: DefaultSigoutHandler,
    save_active: bool,
    target_el: i32,
    target_order: i32,
    save_path: PathBuf,
    other_hook: Option<AdiplsModeInfoFn>,
    save_err: Option<StarError>,
}

impl SigoutHandler for AdiplsModeSaveSigoutHandler {
    fn on_sigout(
        &mut self,
        args: &mut SigoutArgs<'_>,
    ) -> Result<(), AdiplsError> {
        let before = self.inner.state.mode_store.records.len();
        self.inner.on_sigout(args)?;
        if self.save_err.is_some() {
            return Ok(());
        }
        let after = self.inner.state.mode_store.records.len();
        if after <= before {
            return Ok(());
        }
        let rec = &self.inner.state.mode_store.records[after - 1];
        if let Some(hook) = self.other_hook {
            if let Err(err) = hook(
                rec.el,
                rec.order,
                rec.em,
                rec.cyclic_freq_uhz,
                rec.inertia,
                args.x,
                args.y,
                args.nn,
                args.iy,
            ) {
                self.save_err = Some(err);
                return Ok(());
            }
        }
        if !self.save_active {
            return Ok(());
        }
        let mut save_err = None;
        adipls_mode_info(
            rec.el,
            rec.order,
            rec.em,
            rec.cyclic_freq_uhz,
            rec.inertia,
            args.x,
            args.y,
            args.nn,
            args.iy,
            self.target_el,
            self.target_order,
            self.save_active,
            &self.save_path,
            &mut save_err,
        );
        self.save_err = save_err;
        Ok(())
    }

    fn install_delta2(
        &mut self,
        state: spyres_adipls::Delta2State,
    ) -> Option<spyres_adipls::Delta2State> {
        self.inner.install_delta2(state)
    }

    fn take_delta2(&mut self) -> Option<spyres_adipls::Delta2State> {
        self.inner.take_delta2()
    }

    fn install_saved(
        &mut self,
        saved: spyres_adipls::HandlerSaved,
    ) -> Option<spyres_adipls::HandlerSaved> {
        self.inner.install_saved(saved)
    }

    fn install_cofile(&mut self, cofile: &Cofile) {
        self.inner.install_cofile(cofile);
    }

    fn take_unit_writes(&mut self) -> Vec<UnitWrite> {
        self.inner.take_unit_writes()
    }

    fn take_saved(&mut self) -> Option<spyres_adipls::HandlerSaved> {
        self.inner.take_saved()
    }
}

/// Public wrapper forwarding `adipls_get_one_el_info` to
/// [`AsteroAdipls::do_adipls_get_one_el_info_with_save`]
/// (`astero/public/astero_lib.f90:61-87`,
/// `astero/private/adipls_support.f90:49-164`).
///
/// # Errors
/// Propagates ADIPLS validation, model export, and solver errors.
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
pub fn adipls_get_one_el_info(
    driver: &mut AsteroAdipls,
    model: &StarModel,
    l: i32,
    nu1: f64,
    nu2: f64,
    iscan: i32,
    r_cm: f64,
    g_cgs: f64,
    m_g: f64,
    delta_nu_model: f64,
    add_atmosphere: bool,
    do_redistribute_mesh: bool,
    store_for_adipls: bool,
    save_mode_info: bool,
    order_to_save_in: i32,
    save_mode_filename_in: &str,
) -> Result<Vec<OscResult>, StarError> {
    let store_flag = store_for_adipls;
    driver.do_adipls_get_one_el_info_with_save(
        model,
        l,
        nu1,
        nu2,
        iscan,
        r_cm,
        g_cgs,
        m_g,
        delta_nu_model,
        add_atmosphere,
        do_redistribute_mesh,
        store_flag,
        save_mode_info,
        order_to_save_in,
        save_mode_filename_in,
        0,
        1.0,
    )
}

/// Converts ADIPLS mode output buffers via [`spyres_adipls::spcout_adi`], appends
/// the result via [`store_new_oscillation_results`], and invokes
/// `adipls_mode_info` (`astero/private/adipls_support_procs.f90:23-65`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if mode metadata overflows, or
/// [`StarError::IoError`] if saving the matching eigenfunction fails.
#[allow(clippy::too_many_arguments)]
pub fn spcout_adi(
    obs_st: &ObsSt,
    csummm: &Csummm,
    results: &mut Vec<OscResult>,
    x: &[f64],
    y: &[f64],
    nn: usize,
    iy: usize,
    model_number: usize,
    save_mode_model_number: isize,
    el_to_save: i32,
    order_to_save: i32,
    save_path: &Path,
) -> Result<OscResult, StarError> {
    let rec = adipls_core_spcout_adi(obs_st, csummm).map_err(map_adipls_err)?;
    store_new_oscillation_results(
        results,
        rec.el,
        rec.order,
        rec.em,
        rec.inertia,
        rec.cyclic_freq_uhz,
        0.0_f64,
    );
    let stored = *results
        .last()
        .expect("store_new_oscillation_results pushed one entry");
    let save_active = model_number.cast_signed() == save_mode_model_number
        && stored.el == el_to_save;
    let mut save_err = None;
    adipls_mode_info(
        stored.el,
        stored.order,
        stored.em,
        stored.cyclic_freq,
        stored.inertia,
        x,
        y,
        nn,
        iy,
        el_to_save,
        order_to_save,
        save_active,
        save_path,
        &mut save_err,
    );
    if let Some(err) = save_err {
        return Err(err);
    }
    Ok(stored)
}

/// Writes eigenfunction profile to `save_path` when `(el, order)` matches the
/// requested target (`adipls_mode_info`, `astero/private/adipls_support.f90:167-214`).
#[allow(clippy::too_many_arguments)]
fn adipls_mode_info(
    el: i32,
    order: i32,
    em: i32,
    freq: f64,
    inertia: f64,
    x: &[f64],
    y: &[f64],
    nn_in: usize,
    iy: usize,
    target_el: i32,
    target_order: i32,
    save_active: bool,
    save_path: &Path,
    save_err: &mut Option<StarError>,
) {
    if !save_active || save_err.is_some() {
        return;
    }
    if el != target_el || order != target_order {
        return;
    }
    let skip = usize::from(x.first().is_some_and(|v| v.abs() < 1.0e-20));
    let nn = nn_in.min(x.len());
    let mut buf = String::new();
    let _ = writeln!(
        buf,
        "{:>8}{:>8}{:>8}{:>20}{:>20}{:>20}",
        "el", "order", "em", "freq (microHz)", "inertia", "nn"
    );
    let _ = writeln!(
        buf,
        "{:8}{:8}{:8}{:20.10}{}{:20}",
        el,
        order,
        em,
        freq,
        fortran_0pe(inertia, 20, 10, None),
        nn.saturating_sub(skip)
    );
    let _ = writeln!(
        buf,
        "x = r/R;  y_r = xi_r/R;  y_h = xi_h*l*(l+1)/R;  displacement xi normalized to xi_r = R at surface."
    );
    let _ = writeln!(buf, "{:>6}{:>26}{:>26}{:>26}", "i", "x", "y_r", "y_h");
    for idx in skip..nn {
        let base = idx * iy;
        let y_r = y.get(base).copied().unwrap_or(0.0);
        let y_h = if el > 0 {
            y.get(base + 1).copied().unwrap_or(0.0)
        } else {
            0.0
        };
        let _ = writeln!(
            buf,
            "{:6}{}{}{}",
            idx - skip + 1,
            fortran_0pe(x[idx], 26, 16, None),
            fortran_0pe(y_r, 26, 16, None),
            fortran_0pe(y_h, 26, 16, None),
        );
    }
    if let Some(parent) = save_path.parent() {
        if let Err(e) = fs::create_dir_all(parent) {
            *save_err = Some(StarError::IoError(format!(
                "failed creating save_mode_filename parent '{}': {e}",
                parent.display()
            )));
            return;
        }
    }
    if let Err(e) = fs::write(save_path, buf) {
        *save_err = Some(StarError::IoError(format!(
            "failed writing save_mode_filename '{}': {e}",
            save_path.display()
        )));
    }
}

fn map_adipls_err(err: AdiplsError) -> StarError {
    match err {
        AdiplsError::Io { .. } => StarError::IoError(err.to_string()),
        other => StarError::InvalidInput(other.to_string()),
    }
}

/// Preserves the `GyreDataError::Unported -> InvalidInput` and
/// `GyreDataError::Upstream -> MicrophysicsError` split across `PulseWriteError`.
fn map_pulse_err(err: &PulseWriteError) -> StarError {
    match err {
        PulseWriteError::Unsupported(_) => {
            StarError::InvalidInput(err.to_string())
        }
        PulseWriteError::Upstream(_) => {
            StarError::MicrophysicsError(err.to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::AsteroAdipls;
    use crate::inlist::controls::AsteroSearchControls;
    use spyres_adipls::{AmdlAa, StoreAmdlOutput};
    use spyres_star::controls::{StarControls, StarError, StarJobControls};
    use spyres_star::state::model::StarModel;
    use std::sync::atomic::{AtomicU64, Ordering};

    const MINIMAL_ADIPLS_PRUNED_IN: &str = "\
2  'amdl.mesa'
9  'ttt.adipls.prt'
11 'agsm.mesa'
15 'ttt.adipls.ssm'
16 'ttt.adipls.fsm'
-1 ''
mod.osc.cst.int.out
,,,,,,,
,,1,,,,,,,,,,,,,,,,,,,,
   0,3,0,1,,,,,,,
    1,  220,   ,    1,10,,,,,,,,
,2,100,1000,,,,,,,,,,,,
,,,,,,,,,,,,,,,,
6.67430e-8
,,0,,
1,,,,,,,,,,,,,,,
5,0,0.99,,,,,,,,,,,,,,
,,,,,-1,,,,,,,,,,,,,,
9,10,,20,1,,,,,,,,
1,,,,,,,,,,,,,,,
0,,,,6,,,,,,
,,,,,-5000,100,,,,,,,,,,,,,,,,,,,,,,,,
";

    fn test_temp_dir(tag: &str) -> std::path::PathBuf {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spyres_adipls_unit_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn use_other_adipls_mode_info_without_hook_fails_loudly() {
        let dir = test_temp_dir("missing_mode_info");
        std::fs::write(
            dir.join("adipls.c.pruned.in"),
            MINIMAL_ADIPLS_PRUNED_IN,
        )
        .expect("write pruned.in");
        let ctrl = AsteroSearchControls {
            oscillation_code: String::from("adipls"),
            ..AsteroSearchControls::default()
        };
        let mut adipls = AsteroAdipls::init(&dir, &ctrl).expect("init");
        let model = StarModel::new(
            2,
            Vec::new(),
            StarJobControls::default(),
            StarControls::default(),
        );
        adipls.stored_model = Some(StoreAmdlOutput {
            nn: 2,
            iturpr: 0,
            data: [0.0; 8],
            x: vec![0.0, 1.0],
            aa: AmdlAa::new_unset(2),
        });
        adipls.set_other_adipls_mode_info(true, None);
        let err = adipls
            .run_adipls(&model, false, false, false, false, false, false)
            .expect_err("use_other_adipls_mode_info without hook must fail");
        assert!(
            matches!(err, StarError::InvalidInput(_))
                && err.to_string().contains("use_other_adipls_mode_info")
                && err.to_string().contains("#1921"),
            "{err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn do_adipls_get_one_el_info_records_control_write_log_entries() {
        let dir = test_temp_dir("write_log");
        std::fs::write(
            dir.join("adipls.c.pruned.in"),
            MINIMAL_ADIPLS_PRUNED_IN,
        )
        .expect("write pruned.in");
        let ctrl = AsteroSearchControls {
            oscillation_code: String::from("adipls"),
            ..AsteroSearchControls::default()
        };
        let mut adipls = AsteroAdipls::init(&dir, &ctrl).expect("init");
        let model = StarModel::new(
            2,
            Vec::new(),
            StarJobControls::default(),
            StarControls::default(),
        );
        adipls.stored_model = Some(StoreAmdlOutput {
            nn: 2,
            iturpr: 0,
            data: [0.0; 8],
            x: vec![0.0, 1.0],
            aa: AmdlAa::new_unset(2),
        });
        adipls.set_other_adipls_mode_info(true, None);
        let _ = adipls.do_adipls_get_one_el_info_full(
            &model,
            2,
            100.0,
            200.0,
            10,
            6.957e10,
            2.74e4,
            1.988e33,
            135.0,
            false,
            false,
            false,
            false,
            true,
            7,
            "mode_l2_n7.eig",
            0,
            0.0,
        );
        let events = adipls.write_log().events();
        assert_eq!(events.len(), 3);
        assert_eq!(
            events[0].site_id.as_deref(),
            Some("adipls_support:el_to_save:l97")
        );
        assert_eq!(
            events[1].site_id.as_deref(),
            Some("adipls_support:order_to_save:l98")
        );
        assert_eq!(
            events[2].site_id.as_deref(),
            Some("adipls_support:save_mode_filename:l99")
        );
        assert_eq!(adipls.el_to_save, 2);
        assert_eq!(adipls.order_to_save, 7);
        assert_eq!(adipls.save_mode_filename, "mode_l2_n7.eig");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
