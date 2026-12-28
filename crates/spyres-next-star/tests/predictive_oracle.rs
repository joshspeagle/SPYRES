// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle for MESA's predictive mixing (`#2225`, P3b): this crate's search
//! ([`add_predictive_mixing`]) against the frozen engine's transcription
//! (`spyres_star::mix::predictive_mix`, run inside its `set_mixing_info`;
//! `star/private/predictive_mix.f90`), with the trial coefficients made
//! by the frozen engine's microphysics as its `eval_mixing_coeffs` makes
//! them, so that the comparison is of the search alone: the mixed faces,
//! `D`, velocity, class and `cz_bdy_dq`, bit for bit.
//!
//! The model is the frozen 16 Msun ZAMS model with a hydrogen profile
//! laid in, as left by core-hydrogen burning: `X` lowered in the core and
//! rising linearly over the cells outside it, then `set_hydro_vars`.

#![allow(clippy::float_cmp, clippy::too_many_lines)]

mod frozen_table;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use frozen_table::{class_of, table};
use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_const::{MixingType, LN10, SECYER};
use spyres_eos::helm::HelmTable;
use spyres_eos::inverse::eos_dt_get_rho;
use spyres_eos::types::{
    I_CHI_RHO, I_CHI_T, I_CP, I_CV, I_GAMMA1, I_GRAD_AD, I_LN_FREE_E, I_LN_PGAS,
};
use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_num::Exact;
use spyres_next_star::mixinfo::BurnRegions;
use spyres_next_star::mlt::{Convection, Criterion, LedouxMlt, MixClass};
use spyres_next_star::overshoot::{BdyLoc, ZoneType};
use spyres_next_star::predictive::{
    add_predictive_mixing, add_predictive_mixing_outside_core, Exit, LazyRates,
    Outcome, PredZoneLoc, Predictive, PredictiveCells, PredictiveSet, Rates,
    TrialFaces, TrialMix,
};
use spyres_next_star::predictive_trial::LabTrial;
use spyres_next_star::run::Micro;
use spyres_next_star::species::Species;
use spyres_next_star::StarConfig;
use spyres_star::controls::mix_wind::PredictiveParamSet;
use spyres_star::hydro::vars::do1_mlt_2;
use spyres_star::micro::micro::eval_kap_for_range;
use spyres_star::{
    load_zams_model, set_hydro_vars, StarControls, StarJobControls, StarModel,
};

/// The frozen engine's trial coefficients (`eval_mixing_coeffs` with
/// `eval_uniform_xa_eos_kap_range`): EOS at the cell's `P_gas` and `T`
/// (`solve_eos_given_PgasT`, tolerance `1e-8` in `log rho`) writing only
/// MESA's twelve cell fields, opacity, then `do1_mlt_2` with the face's
/// `alpha_mlt` and a zero composition term; on a fresh copy of the model.
struct FrozenTrial {
    base: StarModel,
    calls: usize,
    /// Tolerance of the density in `log rho` (MESA's `1e-8`).
    tol: f64,
    /// The trial begun last, and its faces once made (every cell of the
    /// trial at the first `need`, as MESA evaluates them).
    begun: (usize, usize, Vec<f64>),
    made: Option<TrialFaces>,
}

impl FrozenTrial {
    fn new(base: &StarModel) -> Self {
        Self {
            base: base.clone(),
            calls: 0,
            tol: 1e-8,
            begun: (0, 0, Vec::new()),
            made: None,
        }
    }
}

impl TrialMix for FrozenTrial {
    fn begin(
        &mut self,
        k_top: usize,
        k_bot: usize,
        xa: &[f64],
    ) -> Result<(), String> {
        self.begun = (k_top, k_bot, xa.to_vec());
        self.made = None;
        Ok(())
    }

    fn need(
        &mut self,
        faces: std::ops::RangeInclusive<usize>,
        out: &mut TrialFaces,
    ) -> Result<(), String> {
        if self.made.is_none() {
            let (k_top, k_bot, xa) = self.begun.clone();
            let mut f = TrialFaces::new(self.base.nz);
            self.coeffs(k_top, k_bot, &xa, &mut f)?;
            self.made = Some(f);
        }
        let f = self.made.as_ref().expect("made");
        for k in faces {
            out.d[k] = f.d[k];
            out.vc[k] = f.vc[k];
            out.grada[k] = f.grada[k];
            out.gradr[k] = f.gradr[k];
        }
        Ok(())
    }
}

impl FrozenTrial {
    fn coeffs(
        &mut self,
        k_top: usize,
        k_bot: usize,
        xa: &[f64],
        out: &mut TrialFaces,
    ) -> Result<(), String> {
        self.calls += 1;
        let mut m = self.base.clone();
        let sp = m.species;
        let comp = get_composition_info(
            NuclideCatalog::builtin_ref(),
            &m.chem_id,
            xa,
            true,
        )
        .map_err(|e| e.to_string())?;
        let ht = HelmTable::builtin().map_err(|e| e.to_string())?;
        for k in k_top..=k_bot {
            let inv = eos_dt_get_rho(
                ht,
                &m.chem_id,
                xa,
                m.ln_t[k] / LN10,
                I_LN_PGAS.cast_signed(),
                (m.ln_pgas[k] / LN10) * LN10,
                m.lnd[k] / LN10,
                self.tol,
                self.tol * LN10,
                100,
                &m.eos_config,
            )
            .map_err(|e| e.to_string())?;
            assert!(inv.log10_result >= -25.0);
            let r = &inv.eos;
            m.lnd[k] = inv.log10_result * LN10;
            m.cp[k] = r.res[I_CP];
            m.cv[k] = r.res[I_CV];
            m.gamma1[k] = r.res[I_GAMMA1];
            m.grada[k] = r.res[I_GRAD_AD];
            m.chi_rho[k] = r.res[I_CHI_RHO];
            m.chi_t[k] = r.res[I_CHI_T];
            m.lnfree_e[k] = r.res[I_LN_FREE_E];
            m.eos_d_dlnd[k] = r.d_dlnd;
            m.eos_d_dlnt[k] = r.d_dln_t;
            m.xa[k * sp..(k + 1) * sp].copy_from_slice(xa);
            m.zbar[k] = comp.zbar;
        }
        eval_kap_for_range(&mut m, k_top, k_bot).map_err(|e| e.to_string())?;
        for k in k_top + 1..=k_bot {
            let alpha = m.aux.mixing.alpha_mlt[k];
            do1_mlt_2(&mut m, k, Some(alpha), Some(0.0))
                .map_err(|e| e.to_string())?;
            out.d[k] = m.mlt_d[k];
            out.vc[k] = m.mlt_vc[k];
            out.grada[k] = m.aux.mixing.grada_face[k];
            out.gradr[k] = m.gradr[k];
        }
        Ok(())
    }
}

/// A hydrogen profile laid into the ZAMS model, helium taking up the
/// difference.
#[derive(Debug, Clone, Copy)]
enum Profile {
    /// Core `X = xc`, rising linearly to the envelope value over `n` cells
    /// outside the core (a retreating core's profile).
    Ramp { xc: f64, n: usize },
    /// The ZAMS core, and a band of `n` cells outside it at `X = xb`: the
    /// band's lower opacity keeps it radiative, while mixing it into the
    /// hydrogen-rich core makes it convective, so the zone grows over it.
    Band { xb: f64, n: usize },
    /// The bottom `n` cells of the deepest convective shell of the ZAMS
    /// model at `X = xb`: with less hydrogen they are less opaque and
    /// radiative, so the shell's bottom rises above them, and mixing them
    /// into the shell makes them convective again.
    ShellBand { xb: f64, n: usize },
    /// The top `n` cells of the ZAMS core at `X = xb`, likewise, with
    /// carbon-12 scaled by `fc12` (helium taking up the difference).
    CoreBand { xb: f64, n: usize, fc12: f64 },
}

/// [`build_model`], built once per profile, criterion and step for all
/// the tests of this file (each build takes up to 12 s: a ZAMS load and
/// up to eight `set_hydro_vars`); every caller gets its own copy.
fn model(prof: Profile, ledoux: bool, dt_yr: f64) -> StarModel {
    type Slot = Arc<OnceLock<StarModel>>;
    static BUILT: OnceLock<Mutex<HashMap<String, Slot>>> = OnceLock::new();
    let key = format!("{prof:?} {ledoux} {:016x}", dt_yr.to_bits());
    let slot = Arc::clone(
        BUILT
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .expect("model cache")
            .entry(key)
            .or_default(),
    );
    slot.get_or_init(|| build_model(prof, ledoux, dt_yr))
        .clone()
}

/// The frozen 16 Msun ZAMS model with the profile `prof`, the criterion
/// `ledoux` and the step `dt_yr` (years), predictive mixing off.
fn build_model(prof: Profile, ledoux: bool, dt_yr: f64) -> StarModel {
    let ctrl = StarControls {
        initial_mass: 16.0,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut m = load_zams_model(ctrl, StarJobControls::default())
        .expect("16 Msun ZAMS");
    m.aux.okay_to_set_mlt_vc = true;
    m.dt = dt_yr * SECYER;
    m.override_controls_with("test:predictive_oracle", "case", |c| {
        c.use_ledoux_criterion = ledoux;
    })
    .expect("controls");
    set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    let nz = m.nz;
    let sp = m.species;
    let ih = m.iso_names.iter().position(|n| n == "h1").expect("h1");
    let ihe = m.iso_names.iter().position(|n| n == "he4").expect("he4");
    let ic = m.iso_names.iter().position(|n| n == "c12").expect("c12");
    let x0 = m.xa[ih];
    let zams = m.xa.clone();
    let core_top0 = (0..nz)
        .rev()
        .find(|&k| m.mixing_type[k] != MixingType::ConvectiveMixing)
        .expect("core")
        + 1;
    // The deepest convective zone that does not reach the centre: (top
    // cell, bottom cell).
    let conv = |k: usize| m.mixing_type[k] == MixingType::ConvectiveMixing;
    let shell = (0..nz - 1)
        .rev()
        .skip_while(|&k| conv(k) || !(k + 1..nz).any(|j| !conv(j)))
        .find(|&k| conv(k))
        .map(|bot| {
            let top = (0..=bot).rev().find(|&k| !conv(k)).map_or(0, |k| k + 1);
            (top, bot)
        });
    // The core shrinks as its hydrogen goes; lay the profile against the
    // core of the model it makes until that core stays put.
    let mut last = 0;
    for _ in 0..8 {
        let core_top = (0..nz)
            .rev()
            .find(|&k| m.mixing_type[k] != MixingType::ConvectiveMixing)
            .expect("core")
            + 1;
        if core_top == last {
            break;
        }
        last = core_top;
        m.xa.copy_from_slice(&zams);
        let (lo, hi) = match prof {
            Profile::Ramp { n, .. } => (core_top.saturating_sub(n), nz),
            Profile::Band { n, .. } => (core_top.saturating_sub(n), core_top),
            Profile::ShellBand { n, .. } => {
                let (top, bot) = shell.expect("a convective shell");
                assert!(
                    bot + 1 - top > n,
                    "the shell is thicker than the band"
                );
                (bot + 1 - n, bot + 1)
            }
            Profile::CoreBand { n, .. } => (core_top0, core_top0 + n),
        };
        for k in lo..hi {
            #[allow(clippy::cast_precision_loss)]
            let x = match prof {
                Profile::Ramp { xc, n } => {
                    if k >= core_top {
                        xc
                    } else {
                        xc + (x0 - xc) * ((core_top - k) as f64 / n as f64)
                    }
                }
                Profile::Band { xb, .. }
                | Profile::ShellBand { xb, .. }
                | Profile::CoreBand { xb, .. } => xb,
            };
            let dx = m.xa[k * sp + ih] - x;
            m.xa[k * sp + ih] = x;
            m.xa[k * sp + ihe] += dx;
            if let Profile::CoreBand { fc12, .. } = prof {
                let dc = (fc12 - 1.0) * m.xa[k * sp + ic];
                m.xa[k * sp + ic] += dc;
                m.xa[k * sp + ihe] -= dc;
            }
        }
        set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    }
    m
}

/// One comparison: the model and the parameter set.
#[derive(Debug, Clone, Copy)]
struct Case {
    name: &'static str,
    prof: Profile,
    ledoux: bool,
    zone_loc: &'static str,
    bdy_loc: &'static str,
    superad_thresh: f64,
    avoid_reversal: &'static str,
    limit_ingestion: &'static str,
    ingestion_factor: f64,
    /// The step (years).
    dt_yr: f64,
}

impl Case {
    const fn core_top(name: &'static str, prof: Profile, ledoux: bool) -> Self {
        Self {
            name,
            prof,
            ledoux,
            zone_loc: "core",
            bdy_loc: "top",
            superad_thresh: 0.0,
            avoid_reversal: "",
            limit_ingestion: "",
            ingestion_factor: 0.0,
            dt_yr: 1.0e4,
        }
    }

    fn frozen_set(&self) -> PredictiveParamSet {
        PredictiveParamSet {
            predictive_mix: true,
            zone_type: "any".into(),
            zone_loc: self.zone_loc.into(),
            bdy_loc: self.bdy_loc.into(),
            bdy_q_min: 0.0,
            bdy_q_max: 1.0,
            superad_thresh: self.superad_thresh,
            avoid_reversal: self.avoid_reversal.into(),
            limit_ingestion: self.limit_ingestion.into(),
            ingestion_factor: self.ingestion_factor,
        }
    }

    fn set(&self, iso_names: &[String]) -> PredictiveSet {
        let idx =
            |n: &str| iso_names.iter().position(|x| x == n).expect("species");
        let zone_loc = match self.zone_loc {
            "core" => PredZoneLoc::Core,
            "shell" => PredZoneLoc::Shell,
            "surf" => PredZoneLoc::Surf,
            _ => PredZoneLoc::Any,
        };
        let bdy_loc = match self.bdy_loc {
            "top" => BdyLoc::Top,
            "bottom" => BdyLoc::Bottom,
            _ => BdyLoc::Any,
        };
        let mut s = PredictiveSet::new(ZoneType::Any, zone_loc, bdy_loc);
        s.superad_thresh = self.superad_thresh;
        if !self.avoid_reversal.is_empty() {
            s.avoid_reversal = Some(idx(self.avoid_reversal));
        }
        if !self.limit_ingestion.is_empty() {
            s.limit_ingestion =
                Some((idx(self.limit_ingestion), self.ingestion_factor));
        }
        s
    }
}

/// Asserts `a` and `b` agree bit for bit, naming the first face that
/// does not.
fn same(name: &str, what: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{name}: {what} length");
    let diff: Vec<usize> = (0..a.len())
        .filter(|&k| a[k].to_bits() != b[k].to_bits())
        .collect();
    assert!(
        diff.is_empty(),
        "{name}: {what} differs at {} faces, first {}: {:e} vs {:e}",
        diff.len(),
        diff[0],
        a[diff[0]],
        b[diff[0]]
    );
}

/// The search's cells of the frozen model `m` with its whole-model rates.
fn cells_of(m: &StarModel, ledoux: bool) -> PredictiveCells<'_> {
    let nz = m.nz;
    PredictiveCells {
        dm: &m.dm[..nz],
        xa: &m.xa[..nz * m.species],
        dxdt_nuc: Rates::Given(&m.dxdt_nuc[..nz * m.species]),
        species: m.species,
        dt: m.dt,
        t: &m.t[..nz],
        lum: &m.lum[..nz],
        ledoux,
    }
}

/// Runs both sides; returns (faces made convective by the frozen run,
/// this crate's outcomes).
fn compare(c: &Case) -> (usize, Vec<Outcome>) {
    let (name, ledoux) = (c.name, c.ledoux);
    let off = model(c.prof, ledoux, c.dt_yr);
    let nz = off.nz;
    // The frozen step on a copy with the set switched on, from the same
    // mixing state as this crate's table.
    let mut fm = off.clone();
    let fs = c.frozen_set();
    fm.override_controls_with("test:predictive_oracle", "case", |c| {
        c.mix_wind.predictive_sets[0] = fs;
    })
    .expect("controls");
    spyres_star::mix::mix_info::set_cz_boundary_info(&mut fm)
        .expect("frozen cz_bdy_dq");
    spyres_star::mix::mix_info::locate_convection_boundaries(&mut fm)
        .expect("frozen locate");
    let mut t = table(&off);
    t.set_cz_boundary_info().expect("cz_bdy_dq");
    let b = t.locate_convection_boundaries(&BurnRegions::default());
    same(
        name,
        "cz_bdy_dq before",
        &t.cz_bdy_dq,
        &fm.aux.mixing.cz_bdy_dq[..nz],
    );
    assert_eq!(b.loc, fm.aux.mixing.conv_bdy_loc, "{name}: conv_bdy_loc");
    let before: Vec<MixingType> = fm.mixing_type[..nz].to_vec();
    let cells = cells_of(&off, ledoux);
    let p = Predictive {
        sets: vec![c.set(&off.iso_names)],
        by_name: Vec::new(),
    };
    // The frozen step, this crate's search, and the same search with each
    // cell's rates computed when first read (here copied from the
    // whole-model rates: the same table, from fewer cells) are
    // independent; they run side by side.
    let sp = off.species;
    let lazy = LazyRates::new(nz, sp, |k, out: &mut [f64]| {
        out.copy_from_slice(&off.dxdt_nuc[k * sp..(k + 1) * sp]);
        Ok(())
    });
    let mut t_lazy = table(&off);
    t_lazy.set_cz_boundary_info().expect("cz_bdy_dq");
    let cells_lazy = PredictiveCells {
        dxdt_nuc: Rates::Lazy(&lazy),
        ..cells
    };
    let (outcomes, trial, outcomes_lazy) = std::thread::scope(|sc| {
        let frozen = sc.spawn(|| {
            spyres_star::mix::predictive_mix::add_predictive_mixing(&mut fm)
                .expect("frozen predictive");
        });
        let eager = sc.spawn(|| {
            let mut trial = FrozenTrial::new(&off);
            // Built in the thread: the cells' rates are not shared.
            let cells = cells_of(&off, ledoux);
            let o = add_predictive_mixing(&mut t, &b, &p, &cells, &mut trial)
                .expect(name);
            (o, trial)
        });
        let mut trial_lazy = FrozenTrial::new(&off);
        let outcomes_lazy = add_predictive_mixing(
            &mut t_lazy,
            &b,
            &p,
            &cells_lazy,
            &mut trial_lazy,
        )
        .expect(name);
        frozen.join().expect("frozen step");
        let (outcomes, trial) = eager.join().expect("this crate's search");
        (outcomes, trial, outcomes_lazy)
    });
    assert_eq!(outcomes_lazy, outcomes, "{name}: outcomes with lazy rates");
    same(name, "lazy D_mix", &t_lazy.d, &t.d);
    same(name, "lazy conv_vel", &t_lazy.conv_vel, &t.conv_vel);
    same(name, "lazy cdc", &t_lazy.cdc, &t.cdc);
    same(name, "lazy cz_bdy_dq", &t_lazy.cz_bdy_dq, &t.cz_bdy_dq);
    assert_eq!(t_lazy.class, t.class, "{name}: mixing_type with lazy rates");
    assert!(lazy.computed() < nz, "{name}: lazy rates read every cell");
    same(name, "D_mix", &t.d, &fm.d_mix[..nz]);
    same(name, "conv_vel", &t.conv_vel, &fm.conv_vel[..nz]);
    same(name, "cdc", &t.cdc, &fm.aux.mixing.cdc[..nz]);
    let fc: Vec<MixClass> =
        fm.mixing_type[..nz].iter().map(|x| class_of(*x)).collect();
    assert_eq!(t.class, fc, "{name}: mixing_type");
    same(
        name,
        "cz_bdy_dq",
        &t.cz_bdy_dq,
        &fm.aux.mixing.cz_bdy_dq[..nz],
    );
    let grown = (0..nz)
        .filter(|&k| {
            fm.mixing_type[k] == MixingType::ConvectiveMixing
                && before[k] != MixingType::ConvectiveMixing
        })
        .count();
    eprintln!(
        "{name}: frozen grew {grown} faces; ours {outcomes:?}; {} trials",
        trial.calls
    );
    (grown, outcomes)
}

/// Runs `cases`; asserts each found the core boundary, made as many
/// faces convective as the frozen run, and stopped for `exit`.
fn run(cases: &[(Case, Exit)]) -> usize {
    let mut grew = 0;
    for (c, exit) in cases {
        let (g, o) = compare(c);
        let core: Vec<&Outcome> =
            o.iter().filter(|o| o.boundary == 0).collect();
        assert_eq!(core.len(), 1, "{}: one core boundary", c.name);
        assert_eq!(
            o.iter().map(|o| o.faces).sum::<usize>(),
            g,
            "{}: faces",
            c.name
        );
        assert_eq!(core[0].exit, *exit, "{}: exit", c.name);
        grew += g;
    }
    grew
}

const RAMP: Profile = Profile::Ramp { xc: 0.05, n: 80 };
/// A short ramp from `X = 0.3`, where under the Schwarzschild criterion
/// the first trial already meets a reversal or the ingestion limit.
const SHORT: Profile = Profile::Ramp { xc: 0.3, n: 20 };

#[test]
fn a_core_that_does_not_grow_matches_the_frozen_step() {
    run(&[
        (
            Case::core_top(
                "Schwarzschild, X 0.35 ramp",
                Profile::Ramp { xc: 0.35, n: 40 },
                false,
            ),
            Exit::NonConvective,
        ),
        (
            Case::core_top(
                "Schwarzschild, band X 0.8",
                Profile::Band { xb: 0.8, n: 30 },
                false,
            ),
            Exit::NonConvective,
        ),
    ]);
}

#[test]
fn a_growing_ledoux_core_matches_the_frozen_step_bit_for_bit() {
    let grew = run(&[
        (
            Case::core_top("Ledoux, X 0.05 ramp", RAMP, true),
            Exit::NonConvective,
        ),
        (
            Case::core_top(
                "Ledoux, band X 0.8",
                Profile::Band { xb: 0.8, n: 30 },
                true,
            ),
            Exit::NonConvective,
        ),
    ]);
    assert!(grew > 0, "no case grew the core");
}

#[test]
fn a_superadiabatic_threshold_stops_the_growth_as_in_the_frozen_step() {
    run(&[(
        Case {
            superad_thresh: 0.3,
            ..Case::core_top("Ledoux ramp, threshold 0.3", RAMP, true)
        },
        Exit::Split,
    )]);
}

#[test]
fn reversal_and_ingestion_limits_stop_the_growth_as_in_the_frozen_step() {
    run(&[
        (
            Case {
                avoid_reversal: "h1",
                ..Case::core_top(
                    "Schwarzschild ramp, avoid h1 reversal",
                    SHORT,
                    false,
                )
            },
            Exit::Reversal,
        ),
        (
            Case {
                limit_ingestion: "h1",
                ingestion_factor: 1e-3,
                ..Case::core_top(
                    "Schwarzschild ramp, limit h1 ingestion",
                    SHORT,
                    false,
                )
            },
            Exit::Ingestion,
        ),
    ]);
}

/// The top 100 cells of the ZAMS core at `X = 0.66`: under the
/// Schwarzschild criterion the core grows back over 16 of them, so the
/// limits below stop a growth that has accepted faces.
const CORE_BAND: Profile = Profile::CoreBand {
    xb: 0.66,
    n: 100,
    fc12: 1.0,
};

#[test]
fn reversal_and_ingestion_limits_stop_a_growing_core_after_accepted_faces() {
    let free = Case::core_top("Schwarzschild core band", CORE_BAND, false);
    let grew = run(&[(free, Exit::NonConvective)]);
    assert!(grew > 1, "the free search grew {grew} faces");
    // Ingestion of hydrogen with MESA's limit at factor 1.
    let ingest = run(&[(
        Case {
            name: "Schwarzschild core band, limit h1 ingestion",
            limit_ingestion: "h1",
            ingestion_factor: 1.0,
            ..free
        },
        Exit::Ingestion,
    )]);
    // Carbon-12 doubled in the band, so that mixing it in reverses the
    // core's carbon trend once it outweighs a step's burning.
    let reversal = run(&[(
        Case {
            name: "Schwarzschild core band, twice the c12, avoid c12 reversal",
            prof: Profile::CoreBand {
                xb: 0.66,
                n: 100,
                fc12: 2.0,
            },
            avoid_reversal: "c12",
            dt_yr: 1.0e3,
            ..free
        },
        Exit::Reversal,
    )]);
    for (what, g) in [("ingestion", ingest), ("reversal", reversal)] {
        assert!(
            g > 0 && g < grew,
            "{what}: {g} faces, the free search {grew}"
        );
    }
}

#[test]
fn a_shell_growing_at_its_bottom_matches_the_frozen_step() {
    let c = Case {
        zone_loc: "shell",
        bdy_loc: "bottom",
        ..Case::core_top(
            "Ledoux, shell bottom band X 0.6",
            Profile::ShellBand { xb: 0.6, n: 8 },
            true,
        )
    };
    // `zone_loc = 'shell'` searches only zones that reach neither the
    // centre nor the surface.
    let (g, o) = compare(&c);
    let grown: Vec<&Outcome> = o.iter().filter(|o| o.faces > 0).collect();
    assert_eq!(grown.len(), 1, "one boundary grows: {o:?}");
    assert_eq!(grown[0].faces, g, "faces");
    assert!(g > 0, "the shell did not grow");
    assert_eq!(grown[0].exit, Exit::NonConvective);
}

#[test]
fn sets_for_any_zone_and_boundary_match_the_frozen_step() {
    run(&[(
        Case {
            zone_loc: "any",
            bdy_loc: "any",
            ..Case::core_top("Ledoux ramp, any zone and boundary", RAMP, true)
        },
        Exit::NonConvective,
    )]);
}

/// With the core's edge found elsewhere (`spyres_next_star::edge`), a core
/// set does nothing at the core while a shell set beside it works as when it
/// is the only one.
#[test]
fn a_search_outside_the_core_skips_the_core_and_keeps_the_shell_set() {
    let search = |prof: Profile, sets: &[(PredZoneLoc, BdyLoc)], out: bool| {
        let off = model(prof, true, 1.0e4);
        let cells = cells_of(&off, true);
        let p = Predictive {
            sets: sets
                .iter()
                .map(|(l, b)| PredictiveSet::new(ZoneType::Any, *l, *b))
                .collect(),
            by_name: Vec::new(),
        };
        let mut t = table(&off);
        t.set_cz_boundary_info().expect("cz_bdy_dq");
        let b = t.locate_convection_boundaries(&BurnRegions::default());
        let mut trial = lab_trial(&Case::core_top("both sets", prof, true));
        let run = if out {
            add_predictive_mixing_outside_core
        } else {
            add_predictive_mixing
        };
        let o = run(&mut t, &b, &p, &cells, &mut trial).expect("search");
        let faces: usize = o.iter().map(|o| o.faces).sum();
        (t, faces)
    };
    let core = (PredZoneLoc::Core, BdyLoc::Top);
    let shell = (PredZoneLoc::Shell, BdyLoc::Bottom);
    // A core that grows: searched, and not searched.
    let (_, grown) = search(RAMP, &[core, shell], false);
    assert!(grown > 0, "the core does not grow: the check is empty");
    let (plain, _) = search(RAMP, &[], false);
    let (skipped, _) = search(RAMP, &[core], true);
    same("core skipped", "D_mix", &skipped.d, &plain.d);
    assert_eq!(skipped.class, plain.class);
    // A shell that grows, with the core set listed first.
    let band = Profile::ShellBand { xb: 0.6, n: 8 };
    let (alone, grown) = search(band, &[shell], false);
    assert!(grown > 0, "the shell does not grow: the check is empty");
    let (both, _) = search(band, &[core, shell], true);
    same("shell kept", "D_mix", &both.d, &alone.d);
    same("shell kept", "conv_vel", &both.conv_vel, &alone.conv_vel);
    assert_eq!(both.class, alone.class);
}

/// The species of `basic.net`, the frozen model's network, in state
/// order.
fn basic_names() -> Vec<String> {
    Species::of_net_name("basic.net")
        .expect("basic.net")
        .names()
        .to_vec()
}

/// This crate's state of the frozen model `m` (same cells, the eight
/// species of `basic.net` in state order).
fn lab_state(m: &StarModel) -> State {
    let nz = m.nz;
    let names = basic_names();
    let mut x = SpeciesMajor::zeros(names.len(), nz);
    for (s, name) in names.iter().enumerate() {
        let i = m.iso_names.iter().position(|n| n == name).expect("species");
        for k in 0..nz {
            x.set(s, k, m.xa[k * m.species + i]);
        }
    }
    assert_eq!(
        m.species,
        names.len(),
        "the frozen model's net is basic.net"
    );
    State {
        dm: m.dm[..nz].to_vec(),
        ln_rho: m.lnd[..nz].to_vec(),
        ln_t: m.ln_t[..nz].to_vec(),
        ln_r: m.ln_r[..nz].to_vec(),
        lum: m.lum[..nz].to_vec(),
        x,
        dt: m.dt,
        ..State::default()
    }
}

/// The search with this crate's EOS, opacity and mixing length for the
/// trials, on the frozen model's table, boundaries and burning rates, so
/// that only the trial microphysics differs from the frozen step: the
/// faces made convective agree to within `faces` and `D` at the faces
/// both make convective to within `rel_d`. The density of every mixed
/// cell is converged to round-off in `ln P_gas`.
#[allow(clippy::many_single_char_names)]
fn lab_trials(c: &Case, faces: usize, rel_d: f64) {
    let off = model(c.prof, c.ledoux, c.dt_yr);
    let nz = off.nz;
    let mut fm = off.clone();
    let fs = c.frozen_set();
    fm.override_controls_with("test:predictive_oracle", "case", |cc| {
        cc.mix_wind.predictive_sets[0] = fs;
    })
    .expect("controls");
    spyres_star::mix::mix_info::set_cz_boundary_info(&mut fm)
        .expect("frozen cz_bdy_dq");
    spyres_star::mix::mix_info::locate_convection_boundaries(&mut fm)
        .expect("frozen locate");
    let before: Vec<MixingType> = fm.mixing_type[..nz].to_vec();
    spyres_star::mix::predictive_mix::add_predictive_mixing(&mut fm)
        .expect("frozen predictive");

    let state = lab_state(&off);
    let alpha = off.controls.mixing_length_alpha;
    let mut cfg = StarConfig::new("basic.net", 0.02, alpha);
    cfg.conv = Convection {
        alpha,
        criterion: if c.ledoux {
            Criterion::Ledoux(LedouxMlt::default())
        } else {
            Criterion::Schwarzschild
        },
        schwarzschild_small_d_limit: None,
        ..cfg.conv
    };
    let micro = Micro::new(&cfg).expect("microphysics");
    let (derived, _) = micro.evaluate(&state).expect("microphysics");
    let mut t = table(&off);
    t.set_cz_boundary_info().expect("cz_bdy_dq");
    let b = t.locate_convection_boundaries(&BurnRegions::default());
    let xa = off.xa[..nz * off.species].to_vec();
    let cells = PredictiveCells {
        dm: &off.dm[..nz],
        xa: &xa,
        dxdt_nuc: Rates::Given(&off.dxdt_nuc[..nz * off.species]),
        species: off.species,
        dt: off.dt,
        t: &off.t[..nz],
        lum: &off.lum[..nz],
        ledoux: c.ledoux,
    };
    // The frozen model's species order is the state order (checked in
    // `lab_state` by name).
    for (s, name) in basic_names().iter().enumerate() {
        assert_eq!(&off.iso_names[s], name, "species order");
    }
    let p = Predictive {
        sets: vec![c.set(&off.iso_names)],
        by_name: Vec::new(),
    };
    let eos = micro.eos.fast().expect("fast EOS").clone();
    let mut trial = LabTrial::<Exact>::new(
        &state,
        &derived,
        cfg.conv,
        eos,
        micro.kap.clone(),
    );
    let o = add_predictive_mixing(&mut t, &b, &p, &cells, &mut trial)
        .expect(c.name);
    let frozen: Vec<usize> = (0..nz)
        .filter(|&k| {
            fm.mixing_type[k] == MixingType::ConvectiveMixing
                && before[k] != MixingType::ConvectiveMixing
        })
        .collect();
    let ours: Vec<usize> = (0..nz)
        .filter(|&k| {
            t.class[k] == MixClass::Convective
                && class_of(before[k]) != MixClass::Convective
        })
        .collect();
    let both: Vec<usize> = ours
        .iter()
        .copied()
        .filter(|k| frozen.contains(k))
        .collect();
    let max_rel = both
        .iter()
        .map(|&k| (t.d[k] / fm.d_mix[k] - 1.0).abs())
        .fold(0.0, f64::max);
    eprintln!(
        "{}: frozen {} faces, ours {} ({o:?}); D at {} common faces within {max_rel:.3e}; ln Pgas residual {:.3e}; {} trials",
        c.name,
        frozen.len(),
        ours.len(),
        both.len(),
        trial.max_residual,
        trial.trials
    );
    assert!(
        frozen.len().abs_diff(ours.len()) <= faces,
        "{}: {} faces against the frozen {}",
        c.name,
        ours.len(),
        frozen.len()
    );
    assert!(max_rel <= rel_d, "{}: D within {max_rel:e}", c.name);
    assert!(
        trial.max_residual <= 5e-12,
        "{}: ln Pgas residual {:e}",
        c.name,
        trial.max_residual
    );
}

/// Measured sizes: the same faces in both cases, `D` at them within
/// `1.4e-6` (ramp) and `9.4e-6` (band), with `grad_rad` and `grad_ad` of
/// the trials within `1e-12` of the frozen ones away from the centre.
/// The density tolerance is not the source (the frozen trial at `1e-14`
/// instead of MESA's `1e-8` in `log rho` changes `D` by `1e-11`); the
/// remaining `D` difference is that of the two mixing-length kernels,
/// which this test does not separate (one candidate, not checked: this
/// crate averages `chi_T / chi_rho` to the face where MESA averages
/// `chi_T` and `chi_rho`). The residual in `ln P_gas` is at the scatter
/// of the EOS itself, whose `ln P_gas` moves by up to `1.3e-12` between
/// densities `4e-13` apart in `ln rho` near the root.
#[test]
fn lab_microphysics_in_the_trials_grows_the_core_as_the_frozen_step() {
    lab_trials(
        &Case::core_top("lab trials, Ledoux ramp", RAMP, true),
        0,
        2e-6,
    );
    lab_trials(
        &Case::core_top(
            "lab trials, Ledoux band",
            Profile::Band { xb: 0.8, n: 30 },
            true,
        ),
        0,
        1e-5,
    );
}

/// The search with this crate's trials (as [`lab_trials`]) on case `c`,
/// the trials made on `state` with the `grad_rad` factor `gradr` (empty:
/// none); the table, boundaries and the cells the search reads are the
/// frozen model's in every call. Returns the outcomes, the class of every
/// face and the bits of `D` at every face.
fn lab_search(
    c: &Case,
    state: &State,
    gradr: Vec<f64>,
) -> (Vec<Outcome>, Vec<MixClass>, Vec<u64>) {
    let off = model(c.prof, c.ledoux, c.dt_yr);
    let nz = off.nz;
    let alpha = off.controls.mixing_length_alpha;
    let mut cfg = StarConfig::new("basic.net", 0.02, alpha);
    cfg.conv = Convection {
        alpha,
        criterion: Criterion::Ledoux(LedouxMlt::default()),
        schwarzschild_small_d_limit: None,
        ..cfg.conv
    };
    let micro = Micro::new(&cfg).expect("microphysics");
    // The cell microphysics of the frozen model's own state: the EOS and
    // opacity do not read the luminosity.
    let (derived, _) = micro.evaluate(&lab_state(&off)).expect("micro");
    let mut t = table(&off);
    t.set_cz_boundary_info().expect("cz_bdy_dq");
    let b = t.locate_convection_boundaries(&BurnRegions::default());
    let xa = off.xa[..nz * off.species].to_vec();
    let cells = PredictiveCells {
        dm: &off.dm[..nz],
        xa: &xa,
        dxdt_nuc: Rates::Given(&off.dxdt_nuc[..nz * off.species]),
        species: off.species,
        dt: off.dt,
        t: &off.t[..nz],
        lum: &off.lum[..nz],
        ledoux: c.ledoux,
    };
    let p = Predictive {
        sets: vec![c.set(&off.iso_names)],
        by_name: Vec::new(),
    };
    let eos = micro.eos.fast().expect("fast EOS").clone();
    let mut trial =
        LabTrial::<Exact>::new(state, &derived, cfg.conv, eos, micro.kap)
            .with_gradr_factor(gradr);
    let o = add_predictive_mixing(&mut t, &b, &p, &cells, &mut trial)
        .expect(c.name);
    let d = t.d.iter().map(|v| v.to_bits()).collect();
    (o, t.class, d)
}

/// Predictive mixing with the rotation's `grad_rad` factor (`#2225`, S1b;
/// `ft_rot / fp_rot` in `do1_mlt_2`, `turb_info.f90:125-134`): a factor
/// of `1/2` on the faces outward of 40 cells below the top the plain
/// search reaches stops the core's growth there (measured: top at cell
/// `1795` against `1756`; `2293` with the factor at every face), and the
/// search finds the boundary,
/// classes and `D` of the uncorrected trials made on a state whose face
/// luminosities are halved at those faces, bit for bit (outside the
/// time-dependent kernel the luminosity enters only `grad_rad`, as one
/// factor of its product, and halving is exact, so the two `grad_rad`
/// agree to the bit whatever the order of the product).
#[test]
fn the_trials_grad_rad_factor_moves_the_core_as_an_already_scaled_grad_rad() {
    let c = Case::core_top("lab trials, Ledoux ramp", RAMP, true);
    let off = model(c.prof, c.ledoux, c.dt_yr);
    let state = lab_state(&off);
    let nz = state.n_zones();
    let plain = lab_search(&c, &state, Vec::new());
    assert_eq!(plain.0.len(), 1, "one boundary searched");
    let top = plain.0[0].zone.0;
    let cut = top + 40;
    let g: Vec<f64> =
        (0..nz).map(|k| if k < cut { 0.5 } else { 1.0 }).collect();
    let corrected = lab_search(&c, &state, g.clone());
    let mut halved = state.clone();
    for (l, f) in halved.lum.iter_mut().zip(&g) {
        *l *= f;
    }
    let scaled = lab_search(&c, &halved, Vec::new());
    eprintln!(
        "plain {:?}; corrected {:?}; scaled {:?}",
        plain.0, corrected.0, scaled.0
    );
    let moved = corrected.0[0].zone.0;
    assert!(
        moved > top && corrected.2 != plain.2,
        "the factor moves the boundary inward: top {moved} against {top}"
    );
    assert_eq!(corrected.0, scaled.0, "outcome");
    assert_eq!(corrected.1, scaled.1, "classes");
    assert_eq!(corrected.2, scaled.2, "D bits");
}

/// The old full evaluation of a trial: every cell and face of the trial
/// made at its start, whatever the search then reads (a test wrapper
/// around a lazy [`TrialMix`]).
struct Eager<T: TrialMix> {
    inner: T,
    faces: TrialFaces,
}

impl<T: TrialMix> TrialMix for Eager<T> {
    fn begin(
        &mut self,
        k_top: usize,
        k_bot: usize,
        xa: &[f64],
    ) -> Result<(), String> {
        self.inner.begin(k_top, k_bot, xa)?;
        self.inner.need(k_top + 1..=k_bot, &mut self.faces)
    }

    fn need(
        &mut self,
        faces: std::ops::RangeInclusive<usize>,
        out: &mut TrialFaces,
    ) -> Result<(), String> {
        for k in faces {
            out.d[k] = self.faces.d[k];
            out.vc[k] = self.faces.vc[k];
            out.grada[k] = self.faces.grada[k];
            out.gradr[k] = self.faces.gradr[k];
        }
        Ok(())
    }
}

/// A trial without microphysics: each cell a fixed function of its index
/// and the composition, every face strongly superadiabatic, so that the
/// zone grows until it leaves the model (`OutOfBounds`).
struct Synth {
    k_top: usize,
    xa: Vec<f64>,
    done: Vec<Option<f64>>,
    cells: usize,
}

impl Synth {
    fn cell(&mut self, k: usize) -> f64 {
        let q = k - self.k_top;
        if let Some(v) = self.done[q] {
            return v;
        }
        self.cells += 1;
        #[allow(clippy::cast_precision_loss)]
        let v = 1.0 + 1e-3 * (k as f64).sin() + self.xa[0] * 1e-2;
        self.done[q] = Some(v);
        v
    }
}

impl TrialMix for Synth {
    fn begin(
        &mut self,
        k_top: usize,
        k_bot: usize,
        xa: &[f64],
    ) -> Result<(), String> {
        self.k_top = k_top;
        self.xa = xa.to_vec();
        self.done = vec![None; k_bot - k_top + 1];
        Ok(())
    }

    fn need(
        &mut self,
        faces: std::ops::RangeInclusive<usize>,
        out: &mut TrialFaces,
    ) -> Result<(), String> {
        for k in faces {
            let (a, b) = (self.cell(k - 1), self.cell(k));
            out.grada[k] = 0.3 * a;
            out.gradr[k] = 3.0 * b;
            out.d[k] = a * b;
            out.vc[k] = b - a;
        }
        Ok(())
    }
}

/// Runs the search on the table of case `c` with `lazy` and with the old
/// full evaluation `eager` of the same trials and asserts the two tables
/// and outcomes agree bit for bit; returns the outcomes.
fn lazy_matches_eager(
    c: &Case,
    lazy: &mut dyn TrialMix,
    eager: &mut dyn TrialMix,
) -> Vec<Outcome> {
    let off = model(c.prof, c.ledoux, c.dt_yr);
    let nz = off.nz;
    let cells = PredictiveCells {
        dm: &off.dm[..nz],
        xa: &off.xa[..nz * off.species],
        dxdt_nuc: Rates::Given(&off.dxdt_nuc[..nz * off.species]),
        species: off.species,
        dt: off.dt,
        t: &off.t[..nz],
        lum: &off.lum[..nz],
        ledoux: c.ledoux,
    };
    let p = Predictive {
        sets: vec![c.set(&off.iso_names)],
        by_name: Vec::new(),
    };
    let run = |trial: &mut dyn TrialMix| {
        let mut t = table(&off);
        t.set_cz_boundary_info().expect("cz_bdy_dq");
        let b = t.locate_convection_boundaries(&BurnRegions::default());
        let o =
            add_predictive_mixing(&mut t, &b, &p, &cells, trial).expect(c.name);
        (t, o)
    };
    let (tl, ol) = run(lazy);
    let (te, oe) = run(eager);
    assert_eq!(ol, oe, "{}: outcomes", c.name);
    same(c.name, "D_mix", &tl.d, &te.d);
    same(c.name, "conv_vel", &tl.conv_vel, &te.conv_vel);
    same(c.name, "cdc", &tl.cdc, &te.cdc);
    same(c.name, "cz_bdy_dq", &tl.cz_bdy_dq, &te.cz_bdy_dq);
    same(c.name, "grada", &tl.grada, &te.grada);
    same(c.name, "gradr", &tl.gradr, &te.gradr);
    assert_eq!(tl.class, te.class, "{}: mixing_type", c.name);
    ol
}

/// This crate's trial microphysics on the frozen model of case `c`.
fn lab_trial(c: &Case) -> LabTrial<Exact> {
    let off = model(c.prof, c.ledoux, c.dt_yr);
    let state = lab_state(&off);
    let alpha = off.controls.mixing_length_alpha;
    let mut cfg = StarConfig::new("basic.net", 0.02, alpha);
    cfg.conv = Convection {
        alpha,
        criterion: if c.ledoux {
            Criterion::Ledoux(LedouxMlt::default())
        } else {
            Criterion::Schwarzschild
        },
        schwarzschild_small_d_limit: None,
        ..cfg.conv
    };
    let micro = Micro::new(&cfg).expect("microphysics");
    let (derived, _) = micro.evaluate(&state).expect("microphysics");
    let eos = micro.eos.fast().expect("fast EOS").clone();
    LabTrial::<Exact>::new(&state, &derived, cfg.conv, eos, micro.kap.clone())
}

/// Lazy trials (`#2225`): the search evaluating only the cells of the
/// faces it reads gives the same table, bit for bit, as the old full
/// evaluation of every trial, for every exit, outward (core top) and
/// inward (shell bottom), with back-offs that write several faces; with
/// this crate's microphysics, and with a synthetic trial for the zone
/// that leaves the model.
#[test]
fn lazy_trials_give_the_tables_of_full_trials_for_every_exit() {
    let free = Case::core_top("Schwarzschild core band", CORE_BAND, false);
    let shell = Case {
        zone_loc: "shell",
        bdy_loc: "bottom",
        ..Case::core_top(
            "Ledoux, shell bottom band X 0.6",
            Profile::ShellBand { xb: 0.6, n: 8 },
            true,
        )
    };
    let cases: Vec<(Case, Exit, bool)> = vec![
        (
            Case::core_top(
                "Schwarzschild, X 0.35 ramp",
                Profile::Ramp { xc: 0.35, n: 40 },
                false,
            ),
            Exit::NonConvective,
            false,
        ),
        (free, Exit::NonConvective, true),
        (
            Case::core_top("Ledoux, X 0.05 ramp", RAMP, true),
            Exit::NonConvective,
            true,
        ),
        (
            Case {
                superad_thresh: 0.3,
                ..Case::core_top("Ledoux ramp, threshold 0.3", RAMP, true)
            },
            Exit::Split,
            false,
        ),
        (
            Case {
                name: "Schwarzschild core band, limit h1 ingestion",
                limit_ingestion: "h1",
                ingestion_factor: 1.0,
                ..free
            },
            Exit::Ingestion,
            true,
        ),
        (
            Case {
                name: "Schwarzschild core band, avoid c12 reversal",
                prof: Profile::CoreBand {
                    xb: 0.66,
                    n: 100,
                    fc12: 2.0,
                },
                avoid_reversal: "c12",
                dt_yr: 1.0e3,
                ..free
            },
            Exit::Reversal,
            true,
        ),
        (shell, Exit::NonConvective, true),
    ];
    for (c, exit, grows) in &cases {
        let lazy = &mut lab_trial(c);
        let eager = &mut Eager {
            inner: lab_trial(c),
            faces: TrialFaces::new(model(c.prof, c.ledoux, c.dt_yr).nz),
        };
        let o = lazy_matches_eager(c, lazy, eager);
        let grown: Vec<&Outcome> = o.iter().filter(|o| o.faces > 0).collect();
        let target = if c.bdy_loc == "bottom" {
            grown.first().copied()
        } else {
            o.iter().find(|o| o.boundary == 0)
        }
        .expect("the searched boundary");
        assert_eq!(target.exit, *exit, "{}: exit {o:?}", c.name);
        if *grows {
            assert!(
                target.faces >= 2,
                "{}: {} faces written",
                c.name,
                target.faces
            );
        }
        // A trial that reaches `superad_min` needs every cell; one that
        // stops at the growing face needs two.
        assert!(
            lazy.cells_evaluated <= eager.inner.cells_evaluated
                && (*grows
                    || *exit != Exit::NonConvective
                    || lazy.cells_evaluated == 2),
            "{}: lazy {} cells, full {}",
            c.name,
            lazy.cells_evaluated,
            eager.inner.cells_evaluated
        );
        eprintln!(
            "{}: {o:?}; cells lazy {} full {}",
            c.name, lazy.cells_evaluated, eager.inner.cells_evaluated
        );
    }
    // The zone leaves the model: outward through the surface, inward
    // through the centre.
    for c in [Case::core_top("synthetic, core top", RAMP, false), shell] {
        let nz = model(c.prof, c.ledoux, c.dt_yr).nz;
        let synth = || Synth {
            k_top: 0,
            xa: Vec::new(),
            done: Vec::new(),
            cells: 0,
        };
        let mut eager = Eager {
            inner: synth(),
            faces: TrialFaces::new(nz),
        };
        let o = lazy_matches_eager(&c, &mut synth(), &mut eager);
        assert!(
            o.iter()
                .any(|o| o.exit == Exit::OutOfBounds && o.faces >= 2),
            "{}: {o:?}",
            c.name
        );
    }
}
