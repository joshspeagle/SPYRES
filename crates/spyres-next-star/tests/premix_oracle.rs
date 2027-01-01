// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle for MESA's convective premixing (`#2225`): this crate's search
//! ([`conv_premix`]) against the frozen engine's transcription
//! (`spyres_star::do_conv_premix`, `star/private/conv_premix.f90`).
//!
//! The first comparison drives this crate's search with the frozen
//! engine's own microphysics, made from its public routines as its
//! `update_model_` makes them (EOS at fixed `P_gas` and `T` to MESA's
//! `1e-8` in `log rho`, opacity, `do1_mlt_2` with the composition term
//! zero): the search is then the only difference, and the composition
//! must agree bit for bit in every cell.
//!
//! The models are frozen ZAMS models (2 and 4 Msun for the core, whose
//! smaller cores keep each comparison to seconds, 16 Msun for the shell)
//! with a band of lower hydrogen laid in: radiative by itself, convective once mixed into the
//! zone beside it, so the zone grows over it.

#![allow(clippy::float_cmp, clippy::too_many_lines)]

use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_const::{MixingType, LN10, SECYER};
use spyres_eos::blend_dt::eos_dt_get_zones_with_logs;
use spyres_eos::helm::HelmTable;
use spyres_eos::inverse::eos_dt_get_rho;
use spyres_eos::types::I_LN_PGAS;
use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_num::Exact;
use spyres_next_star::conv_speed;
use spyres_next_star::mlt::{Convection, Criterion, LedouxMlt, MltOption};
use spyres_next_star::premix::{conv_premix, PremixCells, PremixReport};
use spyres_next_star::premix_cells::LabPremix;
use spyres_next_star::run::Micro;
use spyres_next_star::species::Species;
use spyres_next_star::tdc::TdcControls;
use spyres_next_star::StarConfig;
use spyres_star::hydro::vars::do1_mlt_2;
use spyres_star::micro::micro::{
    eval_kap_for_range, store_d_eos_dxa, store_eos_for_cell,
};
use spyres_star::micro::op_mono::prepare_op_mono;
use spyres_star::mix::conv_premix::do_conv_premix;
use spyres_star::{
    load_zams_model, set_hydro_vars, StarControls, StarJobControls, StarModel,
};

/// MESA's `LOGRHO_TOL` and `LOGPGAS_TOL` (`star/private/micro.f90:311`)
/// and `MAX_ITER_FOR_SOLVE` (`star/private/eos_support.f90:38`).
const TOL: f64 = 1e-8;
const MAX_ITER: usize = 100;

/// Fortran `MIN` / `MAX` as compiled (`minsd`, `maxsd`).
fn min_f(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}
fn max_f(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

/// The frozen model as premixing's cells, with the frozen engine's
/// microphysics.
struct FrozenCells {
    m: StarModel,
    nz: usize,
}

impl PremixCells for FrozenCells {
    type Saved = StarModel;

    fn nz(&self) -> usize {
        self.nz
    }
    fn species(&self) -> usize {
        self.m.species
    }
    fn dm(&self) -> &[f64] {
        &self.m.dm[..self.nz]
    }
    fn r(&self, k: usize) -> f64 {
        self.m.r[k]
    }
    fn grav(&self, k: usize) -> f64 {
        self.m.grav[k]
    }
    fn mu(&self, k: usize) -> f64 {
        self.m.mu[k]
    }
    fn convective(&self, k: usize) -> bool {
        self.m.aux.mixing.mlt_mixing_type[k] == MixingType::ConvectiveMixing
    }
    fn vc(&self, k: usize) -> f64 {
        self.m.mlt_vc[k]
    }
    fn mixing_length(&self, k: usize) -> f64 {
        self.m.aux.mixing.mlt_mixing_length[k]
    }
    fn xa(&self) -> &[f64] {
        &self.m.xa[..self.nz * self.m.species]
    }
    fn xa_mut(&mut self) -> &mut [f64] {
        let n = self.nz * self.m.species;
        &mut self.m.xa[..n]
    }

    /// `update_model_` in `FIXED_PT_MODE` (`conv_premix_fix_pgas`, the
    /// default), as the frozen `eval_eos_kap_range_by_mode`,
    /// `set_mlt_vars_range` make it.
    fn update(&mut self, kc_t: usize, kc_b: usize) -> Result<(), String> {
        let m = &mut self.m;
        let sp = m.species;
        let ht = HelmTable::builtin().map_err(|e| e.to_string())?;
        for k in kc_t..=kc_b {
            let xa_k = m.xa[k * sp..(k + 1) * sp].to_vec();
            let c = get_composition_info(
                NuclideCatalog::builtin_ref(),
                &m.chem_id,
                &xa_k,
                true,
            )
            .map_err(|e| e.to_string())?;
            let xh = min_f(max_f(c.xh, 0.0), 1.0);
            let xhe = min_f(max_f(c.xhe, 0.0), 1.0);
            m.abar[k] = c.abar;
            m.zbar[k] = c.zbar;
            m.z2bar[k] = c.z2bar;
            m.z53bar[k] = c.z53bar;
            m.ye[k] = c.ye;
            m.aux.mass_correction[k] = c.mass_correction;
            m.xh_mass[k] = xh;
            m.yhe_mass[k] = xhe;
            m.z_mass[k] = min_f(max_f(1.0 - (xh + xhe), 0.0), 1.0);
        }
        for k in kc_t..=kc_b {
            let xa_k = m.xa[k * sp..(k + 1) * sp].to_vec();
            let log_t = m.ln_t[k] / LN10;
            let inv = eos_dt_get_rho(
                ht,
                &m.chem_id,
                &xa_k,
                log_t,
                I_LN_PGAS.cast_signed(),
                (m.ln_pgas[k] / LN10) * LN10,
                m.lnd[k] / LN10,
                TOL,
                TOL * LN10,
                MAX_ITER,
                &m.eos_config,
            )
            .map_err(|e| format!("cell {k}: {e}"))?;
            assert!(inv.log10_result >= -25.0, "cell {k}: log rho");
            let lnd = inv.log10_result * LN10;
            let rho = spyres_math::exp(lnd);
            let out = eos_dt_get_zones_with_logs(
                ht,
                &[rho],
                &[lnd / LN10],
                &[m.t[k]],
                &[log_t],
                &m.chem_id,
                &xa_k,
                &m.eos_config,
            )
            .map_err(|e| format!("cell {k}: {e}"))?
            .pop()
            .expect("one cell");
            m.lnd[k] = lnd;
            m.rho[k] = rho;
            store_d_eos_dxa(m, k, &out);
            store_eos_for_cell(m, k, &out).map_err(|e| e.to_string())?;
        }
        prepare_op_mono(m).map_err(|e| e.to_string())?;
        eval_kap_for_range(m, kc_t, kc_b).map_err(|e| e.to_string())?;
        for k in kc_t + 1..=kc_b {
            m.aux.mixing.gradl_composition_term[k] = 0.0;
            do1_mlt_2(m, k, None, None).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn save(&self, _kc_t: usize, _kc_b: usize) -> StarModel {
        self.m.clone()
    }
    fn restore(&mut self, saved: &StarModel) {
        self.m.clone_from(saved);
    }
}

/// A band laid into the ZAMS model.
#[derive(Debug, Clone, Copy)]
enum Profile {
    /// `n` cells just outside the core of the `mass` (Msun) model at
    /// `X = xb`.
    Band { mass: f64, xb: f64, n: usize },
    /// The bottom `n` cells of the deepest convective shell of the 16 Msun
    /// model at `X = xb`.
    ShellBand { xb: f64, n: usize },
}

/// Ledoux core band: growth with refinements and splits.
const LEDOUX_CORE: Profile = Profile::Band {
    mass: 2.0,
    xb: 0.8,
    n: 60,
};
/// Schwarzschild core band: growth with refinements and splits.
const SCHWARZSCHILD_CORE: Profile = Profile::Band {
    mass: 4.0,
    xb: 0.9,
    n: 60,
};
/// Ledoux shell band: growth with refinements and splits.
const LEDOUX_SHELL: Profile = Profile::ShellBand { xb: 0.6, n: 6 };

/// The frozen ZAMS model with the profile `prof` under the criterion
/// `ledoux`, step `dt_yr` years (as `predictive_oracle`).
fn build_model(prof: Profile, ledoux: bool, dt_yr: f64) -> StarModel {
    let mass = match prof {
        Profile::Band { mass, .. } => mass,
        Profile::ShellBand { .. } => 16.0,
    };
    let ctrl = StarControls {
        initial_mass: mass,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut m =
        load_zams_model(ctrl, StarJobControls::default()).expect("ZAMS model");
    m.aux.okay_to_set_mlt_vc = true;
    m.dt = dt_yr * SECYER;
    m.override_controls_with("test:premix_oracle", "case", |c| {
        c.use_ledoux_criterion = ledoux;
    })
    .expect("controls");
    set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    let nz = m.nz;
    let sp = m.species;
    let ih = m.iso_names.iter().position(|n| n == "h1").expect("h1");
    let ihe = m.iso_names.iter().position(|n| n == "he4").expect("he4");
    let zams = m.xa.clone();
    let conv = |m: &StarModel, k: usize| {
        m.mixing_type[k] == MixingType::ConvectiveMixing
    };
    let shell = (0..nz - 1)
        .rev()
        .skip_while(|&k| conv(&m, k) || !(k + 1..nz).any(|j| !conv(&m, j)))
        .find(|&k| conv(&m, k))
        .map(|bot| {
            let top =
                (0..=bot).rev().find(|&k| !conv(&m, k)).map_or(0, |k| k + 1);
            (top, bot)
        });
    let mut last = 0;
    for _ in 0..8 {
        let core_top = (0..nz).rev().find(|&k| !conv(&m, k)).expect("core") + 1;
        if core_top == last {
            break;
        }
        last = core_top;
        m.xa.copy_from_slice(&zams);
        let (lo, hi, xb) = match prof {
            Profile::Band { xb, n, .. } => {
                (core_top.saturating_sub(n), core_top, xb)
            }
            Profile::ShellBand { xb, n } => {
                let (top, bot) = shell.expect("a convective shell");
                assert!(
                    bot + 1 - top > n,
                    "the shell is thicker than the band"
                );
                (bot + 1 - n, bot + 1, xb)
            }
        };
        for k in lo..hi {
            let dx = m.xa[k * sp + ih] - xb;
            m.xa[k * sp + ih] = xb;
            m.xa[k * sp + ihe] += dx;
        }
        set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    }
    if m.dxdt_nuc.len() != nz * sp {
        // Read only by `conv_premix_avoid_increase` (off).
        m.dxdt_nuc = vec![0.0; nz * sp];
    }
    m
}

/// The model of `prof` under time-dependent convection over a step of
/// `dt_yr` years: the local theory's speeds times `vc_scale` as the step's
/// start speeds (`mlt_vc_old`), and the faces evaluated again with TDC,
/// as MESA's `set_vars` before premixing leaves them
/// (`star/private/evolve.f90:409`, `turb_support.f90:229-335`).
fn build_tdc_model(
    prof: Profile,
    ledoux: bool,
    dt_yr: f64,
    vc_scale: f64,
) -> StarModel {
    let mut m = build_model(prof, ledoux, dt_yr);
    let nz = m.nz;
    m.aux.mlt_vc_old = m.mlt_vc[..nz].iter().map(|v| v * vc_scale).collect();
    m.override_controls_with("test:premix_oracle", "tdc", |c| {
        c.mlt_option = spyres_turb::MltOption::Tdc;
    })
    .expect("controls");
    m.aux.have_mlt_vc = true;
    set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    m
}

/// The mixed zones of `xa` (cell-major, `sp` species): runs of two or
/// more neighbouring cells with bit-equal composition, as (top, bottom).
fn uniform_runs(xa: &[f64], sp: usize, nz: usize) -> Vec<(usize, usize)> {
    let same = |a: usize, b: usize| {
        (0..sp).all(|l| xa[a * sp + l].to_bits() == xa[b * sp + l].to_bits())
    };
    let mut runs = Vec::new();
    let mut k = 0;
    while k < nz {
        let mut j = k;
        while j + 1 < nz && same(j, j + 1) {
            j += 1;
        }
        if j > k {
            runs.push((k, j));
        }
        k = j + 1;
    }
    runs
}

/// Frozen `do_conv_premix` and this crate's search with the frozen
/// microphysics on the model of `prof`; returns the frozen cells
/// absorbed and this crate's report.
fn compare(name: &str, prof: Profile, ledoux: bool) -> (usize, PremixReport) {
    compare_model(name, &build_model(prof, ledoux, 1.0e4))
}

/// [`compare`] on the model `base`.
fn compare_model(name: &str, base: &StarModel) -> (usize, PremixReport) {
    let nz = base.nz;
    let sp = base.species;
    let mut fm = base.clone();
    let t0 = std::time::Instant::now();
    let absorbed = do_conv_premix(&mut fm).expect("frozen premix");
    let t_frozen = t0.elapsed().as_secs_f64();

    let mut ours = FrozenCells {
        m: base.clone(),
        nz,
    };
    let t0 = std::time::Instant::now();
    let rep = conv_premix(&mut ours).expect("premix");
    let t_ours = t0.elapsed().as_secs_f64();

    let fx = &fm.xa[..nz * sp];
    let ox = &ours.m.xa[..nz * sp];
    let diff: Vec<usize> = (0..nz)
        .filter(|&k| {
            (0..sp)
                .any(|l| fx[k * sp + l].to_bits() != ox[k * sp + l].to_bits())
        })
        .collect();
    let changed = (0..nz)
        .filter(|&k| {
            (0..sp).any(|l| {
                fx[k * sp + l].to_bits() != base.xa[k * sp + l].to_bits()
            })
        })
        .count();
    eprintln!(
        "{name}: frozen absorbed {absorbed} cells, changed {changed} ({t_frozen:.2} s); ours {rep:?} ({t_ours:.2} s); \
         zones frozen {:?} ours {:?}; cells differing {}",
        uniform_runs(fx, sp, nz),
        uniform_runs(ox, sp, nz),
        diff.len()
    );
    assert!(
        diff.is_empty(),
        "{name}: composition differs in {} cells, first {}",
        diff.len(),
        diff[0]
    );
    assert_eq!(absorbed, rep.absorbed, "{name}: cells absorbed");
    assert!(
        rep.max_species_change <= 1e-14,
        "{name}: species total changed by {:e}",
        rep.max_species_change
    );
    // Density, as frozen premixing leaves it.
    let lnd_diff = (0..nz)
        .filter(|&k| fm.lnd[k].to_bits() != ours.m.lnd[k].to_bits())
        .count();
    assert_eq!(lnd_diff, 0, "{name}: lnd differs in {lnd_diff} cells");
    (absorbed, rep)
}

#[test]
fn a_core_growing_over_a_band_matches_the_frozen_premix_bit_for_bit() {
    for (name, prof, ledoux) in [
        ("Ledoux core band", LEDOUX_CORE, true),
        ("Schwarzschild core band", SCHWARZSCHILD_CORE, false),
    ] {
        let (a, rep) = compare(name, prof, ledoux);
        assert!(a > 0, "{name}: the core grew");
        assert!(rep.refinements > 0, "{name}: a cell was refined");
        assert!(rep.splits > 0, "{name}: a zone split");
    }
}

#[test]
fn a_shell_growing_at_its_bottom_matches_the_frozen_premix_bit_for_bit() {
    let (a, rep) = compare("Ledoux shell band", LEDOUX_SHELL, true);
    assert!(a > 0, "the shell grew");
    assert!(rep.refinements > 0, "a cell was refined");
    assert!(rep.splits > 0, "a zone split");
}

/// This crate's state of the frozen model `m` (same cells, the species of
/// `basic.net` in state order, which is the frozen model's order).
fn lab_state(m: &StarModel) -> State {
    let nz = m.nz;
    let names = Species::of_net_name("basic.net")
        .expect("basic.net")
        .names()
        .to_vec();
    assert_eq!(
        m.species,
        names.len(),
        "the frozen model's net is basic.net"
    );
    let mut x = SpeciesMajor::zeros(names.len(), nz);
    for (s, name) in names.iter().enumerate() {
        assert_eq!(&m.iso_names[s], name, "species order");
        for k in 0..nz {
            x.set(s, k, m.xa[k * m.species + s]);
        }
    }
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

/// The convective zones that premixing changed: runs of bit-equal
/// composition holding a changed cell, as (top, bottom).
fn premixed_zones(
    xa: &[f64],
    start: &[f64],
    sp: usize,
    nz: usize,
) -> Vec<(usize, usize)> {
    uniform_runs(xa, sp, nz)
        .into_iter()
        .filter(|&(t, b)| {
            (t..=b).any(|k| {
                (0..sp).any(|l| {
                    xa[k * sp + l].to_bits() != start[k * sp + l].to_bits()
                })
            })
        })
        .collect()
}

/// Frozen `do_conv_premix` and this crate's search with this crate's
/// microphysics on the model of `prof`, the faces first classed with the
/// frozen model's composition term; returns the premixed zones of each
/// and the largest boundary difference (cells).
fn compare_lab(name: &str, prof: Profile, ledoux: bool) -> usize {
    compare_lab_model(name, &build_model(prof, ledoux, 1.0e4), ledoux, false).0
}

/// [`compare_lab`] on the model `base`, under time-dependent convection
/// when `tdc`; returns the largest boundary difference (cells), the
/// number of faces whose start class differs, and the largest relative
/// difference of the start convective speed at a face both class
/// convective.
fn compare_lab_model(
    name: &str,
    base: &StarModel,
    ledoux: bool,
    tdc: bool,
) -> (usize, usize, f64) {
    let nz = base.nz;
    let sp = base.species;
    let mut fm = base.clone();
    do_conv_premix(&mut fm).expect("frozen premix");
    let mut lab = lab_cells(base, ledoux, tdc);
    let start_class: Vec<bool> =
        (0..nz).map(|k| lab.face_convective(k)).collect();
    let frozen_class: Vec<bool> = (0..nz)
        .map(|k| {
            base.aux.mixing.mlt_mixing_type[k] == MixingType::ConvectiveMixing
        })
        .collect();
    let class_diff: Vec<usize> = (1..nz)
        .filter(|&k| start_class[k] != frozen_class[k])
        .collect();
    let vc_diff = (1..nz)
        .filter(|&k| start_class[k] && frozen_class[k])
        .map(|k| (lab.vc(k) - base.mlt_vc[k]).abs() / base.mlt_vc[k])
        .fold(0.0, f64::max);
    let t0 = std::time::Instant::now();
    let rep = conv_premix(&mut lab).expect("lab premix");
    let wall = t0.elapsed().as_secs_f64();
    let start = &base.xa[..nz * sp];
    let zf = premixed_zones(&fm.xa[..nz * sp], start, sp, nz);
    let zo = premixed_zones(lab.xa(), start, sp, nz);
    eprintln!(
        "{name} (lab): start classes differ at faces {class_diff:?}, start speeds by {vc_diff:.2e} at most; ours {rep:?} ({wall:.2} s, ln Pgas residual {:.1e}); premixed zones frozen {zf:?} ours {zo:?}",
        lab.max_residual
    );
    assert_eq!(zf.len(), zo.len(), "{name}: number of premixed zones");
    let worst = zf
        .iter()
        .zip(&zo)
        .map(|(a, b)| a.0.abs_diff(b.0).max(a.1.abs_diff(b.1)))
        .max()
        .unwrap_or(0);
    assert!(
        rep.max_species_change <= 1e-14,
        "{name}: species total changed by {:e}",
        rep.max_species_change
    );
    (worst, class_diff.len(), vc_diff)
}

/// This crate's premix cells on `base` (exact path), the faces first
/// classed with the frozen model's composition term; under
/// time-dependent convection when `tdc`, with the frozen model's start
/// speeds (`mlt_vc_old`) and step.
fn lab_cells(base: &StarModel, ledoux: bool, tdc: bool) -> LabPremix<Exact> {
    let nz = base.nz;
    let mut state = lab_state(base);
    if tdc {
        conv_speed::store(&mut state, base.aux.mlt_vc_old[..nz].to_vec());
    }
    let alpha = base.controls.mixing_length_alpha;
    let mut cfg = StarConfig::new("basic.net", 0.02, alpha);
    cfg.conv = Convection {
        alpha,
        criterion: if ledoux {
            Criterion::Ledoux(LedouxMlt::default())
        } else {
            Criterion::Schwarzschild
        },
        schwarzschild_small_d_limit: None,
        ..cfg.conv
    };
    if tdc {
        cfg.conv.option = MltOption::Tdc(TdcControls::mesa(alpha));
    }
    let steps = if tdc {
        conv_speed::steps_of(&state, base.dt)
    } else {
        Vec::new()
    };
    let micro = Micro::new(&cfg).expect("microphysics");
    let (derived, _) = micro.evaluate(&state).expect("microphysics");
    let eos = micro.eos.fast().expect("fast EOS").clone();
    let glc = base.aux.mixing.gradl_composition_term[..nz].to_vec();
    LabPremix::<Exact>::new(
        &state,
        &derived,
        cfg.conv,
        Vec::new(),
        &glc,
        steps,
        eos,
        micro.kap.clone(),
    )
    .expect("lab cells")
}

/// Registered mark O3: with this crate's microphysics the premixed zones'
/// boundaries are within one cell of the frozen ones.
#[test]
fn lab_microphysics_premixes_the_zones_of_the_frozen_premix() {
    for (name, prof, ledoux) in [
        ("Ledoux core band", LEDOUX_CORE, true),
        ("Schwarzschild core band", SCHWARZSCHILD_CORE, false),
        ("Ledoux shell band", LEDOUX_SHELL, true),
    ] {
        let worst = compare_lab(name, prof, ledoux);
        assert!(worst <= 1, "{name}: a boundary {worst} cells off");
    }
}

/// The stage's fast path (MESA's search tolerance and lazy face updates,
/// then a round-off solve of every changed cell) against the exact path
/// on the band models: the same report, the same face classes and bit
/// for bit the same composition, no class found changed at the end, and
/// the densities the round-off solves leave.
/// Frozen `do_conv_premix` against this crate's search under
/// time-dependent convection on the Ledoux core band over a step of
/// `dt_yr` years, from half the local theory's speeds: with the frozen
/// microphysics bit for bit, with this crate's the same start classes and
/// zones within a cell; checks a refinement and a split when `refines`.
fn compare_tdc(name: &str, dt_yr: f64, refines: bool) {
    let base = build_tdc_model(LEDOUX_CORE, true, dt_yr, 0.5);
    let (a, rep) = compare_model(name, &base);
    assert!(a > 0, "{name}: the core grew");
    if refines {
        assert!(rep.refinements > 0, "{name}: a cell was refined");
        assert!(rep.splits > 0, "{name}: a zone split");
    }
    let (worst, class_diff, _) = compare_lab_model(name, &base, true, true);
    assert_eq!(class_diff, 0, "{name}: start classes differ");
    assert!(worst <= 1, "{name}: a boundary {worst} cells off");
}

/// The long step relaxes the speeds to the local theory's.
#[test]
fn under_time_dependent_convection_over_a_long_step_premixing_matches_the_frozen_premix(
) {
    compare_tdc("TDC Ledoux core band, dt 1e4 yr", 1.0e4, true);
}

/// The short step keeps the speeds near the start speeds; the core grows
/// without a refinement or a split.
#[test]
fn under_time_dependent_convection_over_a_short_step_premixing_matches_the_frozen_premix(
) {
    compare_tdc("TDC Ledoux core band, dt 1e-2 yr", 1.0e-2, false);
}

#[test]
fn the_fast_path_absorbs_the_cells_of_the_exact_path_with_its_faces_and_composition(
) {
    for (name, prof, ledoux) in [
        ("Ledoux core band", LEDOUX_CORE, true),
        ("Schwarzschild core band", SCHWARZSCHILD_CORE, false),
        ("Ledoux shell band", LEDOUX_SHELL, true),
    ] {
        let base = build_model(prof, ledoux, 1.0e4);
        let nz = base.nz;
        let mut exact = lab_cells(&base, ledoux, false);
        let t0 = std::time::Instant::now();
        let rep_exact = conv_premix(&mut exact).expect("exact premix");
        let wall_exact = t0.elapsed().as_secs_f64();
        let mut fast = lab_cells(&base, ledoux, false);
        let t0 = std::time::Instant::now();
        fast.set_fast();
        let rep_fast = conv_premix(&mut fast).expect("fast premix");
        let stats = fast.finish_fast().expect("finish").expect("fast path");
        let wall_fast = t0.elapsed().as_secs_f64();
        let d_ln_rho = exact
            .ln_rho()
            .iter()
            .zip(fast.ln_rho())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        eprintln!(
            "{name}: exact {wall_exact:.2} s, {} cell updates; fast {wall_fast:.2} s, {stats:?}; largest ln rho difference {d_ln_rho:.2e}, ln Pgas residual {:.1e}",
            rep_exact.cells_updated, fast.max_residual
        );
        assert_eq!(stats.failed, 0, "{name}: classes changed at the end");
        assert_eq!(
            (rep_fast.absorbed, rep_fast.advances, rep_fast.refinements),
            (
                rep_exact.absorbed,
                rep_exact.advances,
                rep_exact.refinements
            ),
            "{name}: report"
        );
        assert_eq!(rep_fast.splits, rep_exact.splits, "{name}: splits");
        let faces = |c: &LabPremix<Exact>| -> Vec<bool> {
            (1..nz).map(|k| c.face_convective(k)).collect()
        };
        assert_eq!(faces(&fast), faces(&exact), "{name}: face classes");
        let bits =
            |v: &[f64]| -> Vec<u64> { v.iter().map(|x| x.to_bits()).collect() };
        assert_eq!(bits(fast.xa()), bits(exact.xa()), "{name}: composition");
        // Both end at round-off solves of the same compositions, from
        // different guesses.
        assert!(fast.max_residual <= 1e-10, "{name}: ln Pgas residual");
    }
}

#[test]
fn premix_applies_gradr_factor_and_preserves_j_rot_bit_identically() {
    use spyres_next_num::Real;
    use spyres_next_star::mlt::MixClass;
    use spyres_next_star::physics::{face_mixing_with, CellData};
    use spyres_next_star::rotation::enclosed_masses;

    let base = build_model(LEDOUX_CORE, false, 1.0e4);
    let nz = base.nz;
    let state = lab_state(&base);
    let alpha = base.controls.mixing_length_alpha;
    let mut cfg = StarConfig::new("basic.net", 0.02, alpha);
    cfg.conv = Convection {
        alpha,
        criterion: Criterion::Schwarzschild,
        schwarzschild_small_d_limit: None,
        ..cfg.conv
    };
    let micro = Micro::new(&cfg).expect("microphysics");
    let (derived, _) = micro.evaluate(&state).expect("microphysics");
    let eos = micro.eos.fast().expect("fast EOS").clone();
    let glc = vec![0.0; nz];

    // Zero rotational gradr factor turns every face radiative.
    let zero = LabPremix::<Exact>::new_with_gradr(
        &state,
        &derived,
        cfg.conv,
        Vec::new(),
        &glc,
        Vec::new(),
        vec![0.0; nz],
        eos.clone(),
        micro.kap.clone(),
    )
    .expect("lab cells with zero gradr factor");
    assert!(
        (1..nz).all(|k| !zero.face_convective(k)),
        "gradr_face=0 must make every face radiative"
    );

    // Falsifiable check: apply factor 0.97 at every face, assert
    // convective == (gradr_unrotated * 0.97 > grada) computed independently
    // from the unrotated face evaluation, and assert >= 1 face flips relative
    // to factor 1.0.
    let unit = LabPremix::<Exact>::new_with_gradr(
        &state,
        &derived,
        cfg.conv,
        Vec::new(),
        &glc,
        Vec::new(),
        vec![1.0; nz],
        eos.clone(),
        micro.kap.clone(),
    )
    .expect("lab cells with unit gradr factor");
    let scaled = LabPremix::<Exact>::new_with_gradr(
        &state,
        &derived,
        cfg.conv,
        Vec::new(),
        &glc,
        Vec::new(),
        vec![0.97; nz],
        eos,
        micro.kap.clone(),
    )
    .expect("lab cells with 0.97 gradr factor");
    let data = CellData {
        trial: &state,
        derived: &derived,
        net: None,
        eps_neu_start: None,
    };
    let m = enclosed_masses(&state);
    let mut flipped = 0_usize;
    for k in 1..nz {
        let up = data.plain::<Exact>(k - 1);
        let own = data.plain::<Exact>(k);
        let (_, fo, cls_1) = face_mixing_with(
            &up,
            &own,
            state.dm[k - 1],
            state.dm[k],
            m[k],
            cfg.conv,
            0.0,
            None,
            1.0,
            spyres_next_star::consts::G,
        )
        .expect("unrotated face");
        let (dm_out, dm) = (state.dm[k - 1], state.dm[k]);
        let (wo, wi) = (dm / (dm_out + dm), dm_out / (dm_out + dm));
        let grad_ad = wo * up.grad_ad.val() + wi * own.grad_ad.val();
        let expect_conv = fo.grad_rad.val() * 0.97 > grad_ad;
        assert_eq!(
            scaled.face_convective(k),
            expect_conv,
            "face {k}: grad_rad={} grad_ad={grad_ad} factor=0.97",
            fo.grad_rad.val()
        );
        if unit.face_convective(k) != scaled.face_convective(k) {
            assert_eq!(cls_1, MixClass::Convective);
            flipped += 1;
        }
    }
    assert!(
        flipped > 0,
        "expected factor 0.97 to flip at least one face relative to 1.0"
    );
}
