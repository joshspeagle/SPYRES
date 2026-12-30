// SPDX-License-Identifier: GPL-3.0-or-later
//! General pieces for building a starting model cell by cell, as a case's
//! extras do in MESA before the model is loaded (`#2225`): the density at a
//! given gas pressure and
//! temperature (MESA's own bracketing solve, from the frozen engine's
//! equation of state, which the run's equation of state evaluates), one
//! cell's equation of state and opacity, the temperature gradient at one
//! face, a first `T_tau` surface point, and the
//! [`LoadedModel`] the run then starts from as if it had read the model
//! from a file.
//!
//! The recipe that puts these together for a given case lives with the
//! case's hooks, outside the library.

use spyres_chem::NuclideCatalog;
use spyres_eos::gamma_de::eos_gamma_pt_get_rho_energy;
use spyres_eos::{eos_dt_get_rho, EosConfig, I_LN_PGAS};
use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_eos::FastEos;
use spyres_next_num::{Exact, MathPolicy, Plain, Real};

use crate::consts::{A_RAD, LN10};
use crate::dual::Dual;
use crate::error::ToyError as StarError;
use crate::init_mod::{LoadedModel, ModHeader, StartOverrides};
use crate::mlt::{mlt_criterion, Convection, FaceIn};
use crate::run::Micro;
use crate::species::Species;
use crate::surface::{t_tau_fixed, TTau};

/// The frozen chemical ids of `sp`'s species.
///
/// # Errors
/// When a species is not in the frozen catalog.
pub fn chem_ids(sp: &Species) -> Result<Vec<usize>, StarError> {
    let catalog = NuclideCatalog::builtin_ref();
    sp.names()
        .iter()
        .map(|n| {
            catalog
                .get_by_name(n)
                .map(|e| e.chem_id)
                .ok_or_else(|| StarError::Model(format!("unknown isotope {n}")))
        })
        .collect()
}

/// `log10 rho` at gas pressure `10^log_pgas` (dyn cm^-2), temperature
/// `10^log_t` (K) and mass fractions `xa` (frozen chemical ids
/// `chem_id`, [`chem_ids`]), from `log10 rho = log_rho_guess`: MESA's
/// `solve_eos_given_PgasT` (`star/private/eos_support.f90:315-358`), the
/// bracketing `eosDT_get_Rho` to `1e-11` in `log rho` and `log Pgas`
/// within 100 iterations, under the run's `eosDT` controls `cfg`
/// ([`crate::recipe::StarConfig::eos_config`]).
///
/// # Errors
/// When the root is not found.
pub fn log_rho_at_pgas_t(
    cfg: &EosConfig,
    chem_id: &[usize],
    xa: &[f64],
    log_t: f64,
    log_pgas: f64,
    log_rho_guess: f64,
) -> Result<f64, StarError> {
    const TOL: f64 = 1e-11;
    let ht = FastEos::ht()
        .map_err(|e| StarError::Model(format!("HELM table: {e}")))?;
    let inv = eos_dt_get_rho(
        ht,
        chem_id,
        xa,
        log_t,
        I_LN_PGAS.cast_signed(),
        log_pgas * LN10,
        log_rho_guess,
        TOL,
        TOL * LN10,
        100,
        cfg,
    )
    .map_err(|e| StarError::Model(format!("solve_eos_given_PgasT: {e}")))?;
    Ok(inv.log10_result)
}

/// The mean mass number of mass fractions `xa` of `sp`, `sum x / sum
/// (x / A)` (`basic_composition_info`).
#[must_use]
pub fn abar(sp: &Species, xa: &[f64]) -> f64 {
    let (mut sx, mut sxa) = (0.0, 0.0);
    for (&x, &a) in xa.iter().zip(sp.a()) {
        sx += x;
        sxa += x / a;
    }
    sx / sxa
}

/// `log10 rho` of the `gamma = 5/3` ideal gas of mean mass number `abar`
/// at pressure `p` (dyn cm^-2) and temperature `t` (K)
/// (`eos_gamma_PT_get_rho_energy`, `eos/public/eos_lib.f90:380-389`), the
/// first density guess of MESA's `solve_eos_given_PgasT_auto` (with the
/// gas pressure, `eos_support.f90:365-411`) and of the atmosphere's
/// `eos_proc` (with the total pressure, `atm_support.f90:1176-1225`).
#[must_use]
pub fn log_rho_gamma_guess(abar: f64, p: f64, t: f64) -> f64 {
    Exact::log10(eos_gamma_pt_get_rho_energy(abar, p, t, 5.0 / 3.0).0)
}

/// One cell's equation of state and opacity, values with their partials
/// in the cell's `ln T` at fixed density, as a cell's `do_eos_for_cell`
/// and `do_kap_for_cell` leave them (`star/private/micro.f90`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuildCell {
    /// Temperature (K), MESA's `T(k)`.
    pub t: f64,
    /// Density (g cm^-3), MESA's `rho(k)`.
    pub rho: f64,
    /// `[value, d/d ln T]` of `ln P` (total pressure).
    pub ln_p: [f64; 2],
    /// Of the opacity (cm^2 g^-1).
    pub kap: [f64; 2],
    /// Of `cp` (erg g^-1 K^-1).
    pub cp: [f64; 2],
    /// Of `grad_ad`.
    pub grad_ad: [f64; 2],
    /// Of `chi_rho`.
    pub chi_rho: [f64; 2],
    /// Of `chi_T`.
    pub chi_t: [f64; 2],
}

/// The equation of state and opacity of one cell at `ln rho`, `ln T` and
/// mass fractions `xa` (in `micro`'s species order), with `t` and `rho`
/// the cell's `T` and `rho` as the caller holds them.
///
/// # Errors
/// When the microphysics fails.
pub fn cell_micro(
    micro: &Micro,
    xa: &[f64],
    (ln_rho, ln_t): (f64, f64),
    (t, rho): (f64, f64),
) -> Result<BuildCell, StarError> {
    let mut x = SpeciesMajor::zeros(xa.len(), 1);
    for (s, &v) in xa.iter().enumerate() {
        x.set(s, 0, v);
    }
    let state = State {
        dm: vec![1.0],
        ln_rho: vec![ln_rho],
        ln_t: vec![ln_t],
        ln_r: vec![0.0],
        lum: vec![0.0],
        x,
        ..State::default()
    };
    let (d, _) = micro.evaluate(&state)?;
    let f = |f: &spyres_next_engine::micro::Field| [f.val[0], f.d_ln_t[0]];
    Ok(BuildCell {
        t,
        rho,
        ln_p: f(&d.eos.ln_p),
        kap: f(&d.kap.kap),
        cp: f(&d.eos.cp),
        grad_ad: f(&d.eos.grad_ad),
        chi_rho: f(&d.eos.chi_rho),
        chi_t: f(&d.eos.chi_t),
    })
}

/// `gradT` at the outer face of cell `own` and its partial in `own`'s
/// `ln T` at fixed density: MESA's `set_mlt_vars` for that one face
/// (`star/private/turb_info.f90:40-334`), with the face values of
/// `get_*_face` (`star/private/star_utils.f90:3824-3990`): `own`'s own
/// at the surface face (`out = None`), else weighted
/// `alfa own + beta out` with `alfa = dm_out / (dm_out + dm)` and
/// `beta = 1 - alfa` (`get_face_weights`), and a zero Ledoux composition
/// term. `m` is the mass inside the face (g), `r` its radius (cm) and
/// `lum` its luminosity (erg s^-1).
#[must_use]
pub fn face_grad_t(
    conv: &Convection,
    out: Option<(&BuildCell, f64)>,
    own: &BuildCell,
    dm: f64,
    (m, r, lum): (f64, f64, f64),
) -> (f64, f64) {
    type D = Dual<Exact, 1>;
    let lift = |v: [f64; 2]| D::with_partials(v[0], &[0], &[v[1]]);
    let t_own = D::with_partials(own.t, &[0], &[own.t]);
    let p_own = lift(own.ln_p).exp();
    let face = match out {
        None => FaceIn {
            t: t_own,
            rho: D::cst(own.rho),
            p: p_own,
            kap: lift(own.kap),
            cp: lift(own.cp),
            grad_ad: lift(own.grad_ad),
            chi_rho: lift(own.chi_rho),
            chi_t: lift(own.chi_t),
            m,
            r: D::cst(r),
            lum: D::cst(lum),
            gradr_factor: D::cst(1.0),
            starspot: None,
            thermo: None,
            cgrav: crate::consts::G,
        },
        Some((o, dm_out)) => {
            let alfa = dm_out / (dm_out + dm);
            let beta = 1.0 - alfa;
            let mix = |a: D, b: f64| D::cst(alfa) * a + D::cst(beta * b);
            FaceIn {
                t: mix(t_own, o.t),
                rho: D::cst(alfa * own.rho + beta * o.rho),
                p: mix(p_own, Exact::exp(o.ln_p[0])),
                kap: mix(lift(own.kap), o.kap[0]),
                cp: mix(lift(own.cp), o.cp[0]),
                grad_ad: mix(lift(own.grad_ad), o.grad_ad[0]),
                chi_rho: mix(lift(own.chi_rho), o.chi_rho[0]),
                chi_t: mix(lift(own.chi_t), o.chi_t[0]),
                m,
                r: D::cst(r),
                lum: D::cst(lum),
                gradr_factor: D::cst(1.0),
                starspot: None,
                thermo: None,
                cgrav: crate::consts::G,
            }
        }
    };
    let (f, _) = mlt_criterion(&face, conv, 0.0);
    (f.grad_t.v, f.grad_t.d[0])
}

/// `ln T` and `ln P` at optical depth `tau` of the `T_tau` atmosphere `s`
/// with `'iterated'` opacity, from the opacity `kap_guess`, for surface
/// luminosity `lum` (erg s^-1), radius `r` (cm), mass `m` (g) and mass
/// fractions `xa` (in `micro`'s species order, frozen ids `chem_id`, mean
/// mass number `abar`), before any cell exists: MESA's `star_get_atm_PT`
/// (`star/private/atm_support.f90:37-108, 296-317`) as a case's extras
/// call it to start a model. It is `eval_T_tau_uniform`
/// (`atm/private/atm_t_tau_uniform.f90`): the uniform-opacity atmosphere
/// at an opacity under-corrected by half towards the opacity at its own
/// surface point until two opacities agree to `errtol`, within
/// `max_iters` iterations, with the density there from the `gamma = 5/3`
/// guess and [`log_rho_at_pgas_t`] (`eos_proc`, `atm_support.f90:
/// 1176-1225`) and the opacity of [`cell_micro`] (`kap_proc`).
///
/// # Errors
/// As [`t_tau_fixed`], [`log_rho_at_pgas_t`] and [`cell_micro`]; when the
/// opacity is not positive and finite; after `max_iters` iterations
/// without agreement.
#[allow(clippy::too_many_arguments)]
pub fn t_tau_start(
    micro: &Micro,
    s: &TTau,
    tau: f64,
    (errtol, max_iters): (f64, u32),
    (lum, r, m): (f64, f64, f64),
    kap_guess: f64,
    (chem_id, abar, xa): (&[usize], f64, &[f64]),
) -> Result<(f64, f64), StarError> {
    type F = Plain<Exact>;
    let eval = |kap: f64| {
        t_tau_fixed(s, tau, F::new(lum), F::new(r), m, F::new(kap))
            .map(|pt| (pt.ln_t.val(), pt.ln_p.val()))
            .map_err(|e| StarError::Model(format!("T_tau atmosphere: {e:?}")))
    };
    let mut kap = kap_guess;
    let (mut ln_t, mut ln_p) = eval(kap)?;
    for _ in 0..max_iters {
        let t = Exact::exp(ln_t);
        let p = Exact::exp(ln_p);
        let t2 = t * t;
        let pgas = (p - A_RAD * t2 * t2 / 3.0).max(1e-99);
        let log_rho = log_rho_at_pgas_t(
            micro.eos.eos_config(),
            chem_id,
            xa,
            ln_t / LN10,
            Exact::log10(pgas),
            log_rho_gamma_guess(abar, p, t),
        )?;
        let ln_rho = log_rho * LN10;
        let kap_prev = kap;
        kap = cell_micro(micro, xa, (ln_rho, ln_t), (t, Exact::exp(ln_rho)))?
            .kap[0];
        if !(kap > 0.0 && kap.is_finite()) {
            return Err(StarError::Model(format!(
                "T_tau atmosphere: bad kap {kap}"
            )));
        }
        let err = (kap_prev - kap).abs() / (errtol + errtol * kap);
        if err < 1.0 {
            return Ok((ln_t, ln_p));
        }
        kap = kap_prev + 0.5 * (kap - kap_prev);
        (ln_t, ln_p) = eval(kap)?;
    }
    if max_iters == 0 {
        return Ok((ln_t, ln_p));
    }
    Err(StarError::Model(format!(
        "T_tau atmosphere: no agreement in {max_iters} iterations"
    )))
}

/// Cell values of a model built in memory, surface first (CGS), with the
/// header a saved model would carry.
#[derive(Debug, Clone, PartialEq)]
pub struct BuiltModel {
    /// The header, as the model file would hold it.
    pub header: ModHeader,
    /// Fraction of `xmstar` in each cell.
    pub dq: Vec<f64>,
    /// `ln rho` per cell.
    pub ln_rho: Vec<f64>,
    /// `ln T` per cell.
    pub ln_t: Vec<f64>,
    /// `ln r` at each cell's outer face.
    pub ln_r: Vec<f64>,
    /// Luminosity at each cell's outer face (erg s^-1).
    pub lum: Vec<f64>,
    /// Mass fractions, species-major.
    pub x: SpeciesMajor,
}

impl BuiltModel {
    /// The model as the run starts from it: what
    /// [`crate::init_mod::load_mod_str`] gives for a file holding these
    /// values, with the star-job `overrides` applied in the same order.
    ///
    /// # Errors
    /// As the reader's removal of the centre by temperature.
    pub fn into_loaded(
        self,
        overrides: &StartOverrides,
    ) -> Result<LoadedModel, StarError> {
        let (state, _) = crate::init_mod::assemble_zone_state(
            &self.header,
            self.dq,
            self.ln_rho,
            self.ln_t,
            self.ln_r,
            self.lum,
            None,
            None,
            self.x,
        );
        let mut loaded = LoadedModel {
            cumulative_energy_error: self.header.cumulative_energy_error,
            num_retries: self.header.num_retries,
            dt_next: None,
            prev_dt: None,
            prev_mass_g: None,
            prev_n_shells: None,
            has_mlt_vc: false,
            header: self.header,
            state,
        };
        crate::init_mod::apply_overrides(&mut loaded, overrides);
        crate::init_mod::apply_remove_initial_center(&mut loaded, overrides)?;
        Ok(loaded)
    }
}

#[cfg(test)]
#[cfg(test)]
mod tests {
    use super::*;

    fn species() -> Species {
        Species::new(
            vec!["h1".into(), "he4".into(), "c12".into(), "fe56".into()],
            vec![1.0, 4.0, 12.0, 56.0],
            vec![1.0, 2.0, 6.0, 26.0],
        )
        .expect("species")
    }

    /// With cell masses the writer's derivation keeps exact (no core,
    /// `dq` powers of two, `M = 1 Msun`), writing a built model and
    /// reading it back changes nothing. (`write_mod` writes `xmstar` and
    /// `dq` from the cell masses, where MESA writes them as held; the
    /// case-side test of `make_env` covers a model where that rounds.)
    #[test]
    fn a_built_model_written_and_read_back_is_the_model_the_run_starts_from() {
        let sp = species();
        let nz = 3;
        let mut x = SpeciesMajor::zeros(sp.n(), nz);
        for k in 0..nz {
            x.set(3, k, 1.0);
        }
        let built = BuiltModel {
            header: ModHeader {
                file_type: Some(0),
                m_msun: 1.0,
                initial_z: 0.02,
                n_shells: nz,
                net_name: "test.net".into(),
                species_count: sp.n(),
                l_center: 1e34,
                teff: 1.936e6,
                ..ModHeader::default()
            },
            dq: vec![0.25, 0.25, 0.5],
            ln_rho: vec![-2.373_390_051_425_242_4, 3.1, 15.726_082_757_991_51],
            ln_t: vec![14.476_134_546_818_654, 16.2, 19.056_044_674_476_308],
            ln_r: vec![13.815_000_520_917_444, 13.815, 13.814_040_863_129_776],
            lum: vec![1e34; nz],
            x,
        };
        let ov = StartOverrides::default();
        let loaded = built.into_loaded(&ov).unwrap();
        let mut meta =
            crate::write_mod::ModMeta::new("test.net", loaded.header.initial_z);
        meta.teff = loaded.header.teff;
        let text =
            crate::write_mod::format_mod(&loaded.state, &sp, &meta).unwrap();
        let back = crate::init_mod::load_mod_str(&text, &sp, &ov).unwrap();
        assert_eq!(back, loaded);
    }
}
