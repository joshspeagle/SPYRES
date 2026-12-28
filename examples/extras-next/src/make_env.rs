// SPDX-License-Identifier: GPL-3.0-or-later
//! `make_env`: the envelope model its extras build before the run
//! (`#2225`).
//!
//! With `x_logical_ctrl(1)` set, `extras_controls` calls `create_env`
//! (`src/run_star_extras.f90:52-55, 168-605`), which builds a thin
//! envelope of `x_integer_ctrl(1)` cells above a core, writes it to
//! `start.mod`, and the star job then loads that file. The hook here
//! builds the same model in memory with the library's general pieces
//! ([`spyres_next_star::model_build`]) and hands it to the run, which
//! writes the file and goes on as after reading it.
//!
//! The steps, in upstream's order:
//!
//! 1. cell masses: `dq(1) = 10^x_ctrl(5)` growing by the factor that
//!    makes `nz` cells sum to 1 (`calc_dq_factor`, `:568-603`), then
//!    `normalize_dqs` and `set_qs`, `m = M_center + q xmstar` and
//!    `dm = dq xmstar` (`:254-276`);
//! 2. the composition of accreted matter in every cell
//!    (`change_to_xa_for_accretion`, `:278-279`);
//! 3. the outer radius from `Teff = x_ctrl(3)` and `L = x_ctrl(4) Lsun`
//!    with the Eddington `T(tau)` (`:229-244`), or both in CGS with
//!    `x_logical_ctrl(2)`;
//! 4. a first surface point: the `T_tau` Eddington atmosphere with
//!    `'iterated'` opacity from `kap = 1e-2` and `Pextra_factor = 2`
//!    (`get_initial_guess_for_atm`, `:291-302, 360-388`), and the density
//!    there;
//! 5. the outer cell once from that point, then the surface point again
//!    with the case's own atmosphere, which must be `T_tau` with
//!    `'fixed'` opacity, at the outer cell's opacity (`get_atm`,
//!    `:314-332, 391-426`);
//! 6. every cell inward (`do1_cell`, `:350-358, 429-532`): pressure from
//!    hydrostatic equilibrium, then the temperature that makes
//!    `T_00 = T_m1 - T_face gradT dlnP_face` hold, by Newton steps in
//!    `T_00` stopped once a step is below `1e-4` relative (the last step
//!    is not taken), then the inner radius from the cell's volume.

use spyres_next_star::accretion::AccretionComposition;
use spyres_next_star::hooks::{
    ControlDecl, ControlUse, Declaration, StarHooks,
};
use spyres_next_star::init_mod::{LoadedModel, ModHeader, StartOverrides};
use spyres_next_star::model_build::{
    abar, cell_micro, chem_ids, face_grad_t, log_rho_at_pgas_t,
    log_rho_gamma_guess, t_tau_start, BuildCell, BuiltModel,
};
use spyres_next_star::recipe::StarConfig;
use spyres_next_star::run::Micro;
use spyres_next_star::species::Species;
use spyres_next_star::surface::{t_tau_fixed, TTau, TTauOpacity, TTauRelation};

use spyres_next_engine::state::SpeciesMajor;
use spyres_next_num::{Exact, MathPolicy, Plain, Real};

use crate::stops::{int, logical, real};
use crate::CaseValues;

/// Physical constants as MESA's `const_def` holds them.
use spyres_next_star::consts::{A_RAD, G, LN10, L_SUN, M_SUN, PI, SIGMA_SB};

const fn hook(name: &'static str, reads: &'static str) -> ControlDecl {
    ControlDecl {
        name,
        usage: ControlUse::Hook("start_model"),
        reads,
    }
}

const MAKE_ENV: Declaration = Declaration {
    extras_sha256:
        "6fce96b8e3a7ca04043c35f0701e9c428dc47e4fc3fa52fd2b8fbd3c6854bb8b",
    controls: &[
        hook("x_logical_ctrl(1)", "src/run_star_extras.f90:52"),
        hook("x_integer_ctrl(1)", "src/run_star_extras.f90:195"),
        hook("x_character_ctrl(1)", "src/run_star_extras.f90:199"),
        hook("x_ctrl(1)", "src/run_star_extras.f90:200"),
        hook("x_ctrl(2)", "src/run_star_extras.f90:201"),
        hook("x_ctrl(6)", "src/run_star_extras.f90:220"),
        hook("x_logical_ctrl(2)", "src/run_star_extras.f90:226, 305, 334"),
        hook("x_ctrl(3)", "src/run_star_extras.f90:227, 234"),
        hook("x_ctrl(4)", "src/run_star_extras.f90:228, 230"),
        hook("x_ctrl(5)", "src/run_star_extras.f90:254"),
    ],
    not_written: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
};

/// The values `create_env` reads.
#[derive(Debug, Clone, PartialEq)]
pub struct MakeEnv {
    /// `x_logical_ctrl(1)`: build the model.
    build: bool,
    /// `x_logical_ctrl(2)`: `x_ctrl(3)` and `x_ctrl(4)` are `R` and `L`
    /// in CGS.
    cgs: bool,
    /// `x_character_ctrl(1)`: the network.
    net: String,
    /// `x_integer_ctrl(1)`: the number of cells.
    nz: usize,
    /// `x_ctrl(1)` to `x_ctrl(6)`.
    ctrl: [f64; 6],
    /// The composition of accreted matter.
    accretion: AccretionComposition,
    /// `accrete_same_as_surface` (default true).
    same_as_surface: bool,
    /// `initial_z` (default 0.02), written to the model's header.
    initial_z: f64,
    /// `atm_T_tau_errtol` (default 1e-7) and `atm_T_tau_max_iters`
    /// (default 50) for the first surface point.
    t_tau_iter: (f64, u32),
}

/// A real control with a default other than 0.
fn real_or(
    values: &dyn CaseValues,
    name: &str,
    default: f64,
) -> Result<f64, String> {
    match values.value(name) {
        None => Ok(default),
        Some(v) if v == "(default)" || v == "(unset)" => Ok(default),
        Some(_) => real(values, name),
    }
}

impl MakeEnv {
    /// The values of the case.
    ///
    /// # Errors
    /// When a value cannot be read.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let net = values
            .value("x_character_ctrl(1)")
            .unwrap_or_default()
            .trim()
            .trim_matches(|c| c == '\'' || c == '"')
            .trim()
            .to_owned();
        let mut ctrl = [0.0; 6];
        for (i, c) in ctrl.iter_mut().enumerate() {
            *c = real(values, &format!("x_ctrl({})", i + 1))?;
        }
        let same_as_surface = match values.value("accrete_same_as_surface") {
            None => true,
            Some(v) if v == "(default)" || v == "(unset)" => true,
            Some(_) => logical(values, "accrete_same_as_surface")?,
        };
        let max_iters = match values.value("atm_t_tau_max_iters") {
            None => 50,
            Some(v) if v == "(default)" || v == "(unset)" => 50,
            Some(_) => int(values, "atm_t_tau_max_iters")?,
        };
        Ok(Self {
            build: logical(values, "x_logical_ctrl(1)")?,
            cgs: logical(values, "x_logical_ctrl(2)")?,
            net,
            nz: usize::try_from(int(values, "x_integer_ctrl(1)")?)
                .map_err(|e| format!("x_integer_ctrl(1): {e}"))?,
            ctrl,
            accretion: AccretionComposition::from_controls(&|n| {
                values.value(n)
            })?,
            same_as_surface,
            initial_z: real_or(values, "initial_z", 0.02)?,
            t_tau_iter: (
                real_or(values, "atm_t_tau_errtol", 1e-7)?,
                u32::try_from(max_iters)
                    .map_err(|e| format!("atm_T_tau_max_iters: {e}"))?,
            ),
        })
    }

    /// The model `create_env` builds, before the star job's changes.
    ///
    /// # Errors
    /// When a step fails, or upstream takes a branch not reproduced here.
    // Upstream's names (`T_surf`, `P_surf`, ...) are kept.
    #[allow(
        clippy::too_many_lines,
        clippy::similar_names,
        clippy::many_single_char_names
    )]
    pub fn build(&self, cfg: &StarConfig) -> Result<BuiltModel, String> {
        type F = Plain<Exact>;
        let err = |e: spyres_next_star::error::ToyError| e.to_string();
        let nz = self.nz;
        if nz < 2 {
            return Err(format!("make_env: x_integer_ctrl(1) = {nz} cells"));
        }
        let mut cfg = cfg.clone();
        cfg.set_network(&self.net);
        let sp = Species::of_net_in_dir(
            &cfg.net_name,
            cfg.special_rates.dir.as_deref(),
        )?;
        let micro = Micro::new(&cfg).map_err(err)?;
        let chem_id = chem_ids(&sp).map_err(err)?;
        let x = |i: usize| self.ctrl[i - 1];

        // `:200-220`.
        let mstar = x(1) * M_SUN;
        let xmstar = x(2) * mstar;
        let m_center = mstar - xmstar;
        let tau_factor = x(6);

        // `:226-244`.
        let tau_base = 2.0 / 3.0;
        let (r1, lum, teff_target) = if self.cgs {
            (x(3), x(4), None)
        } else {
            let lum = x(4) * L_SUN;
            let tau_surf = tau_factor * tau_base;
            let teff = x(3);
            let teff4 = pow4(teff);
            let t4 = teff4 * 0.75 * (tau_surf + tau_base);
            let r = Exact::sqrt(lum / (4.0 * PI * SIGMA_SB * t4));
            (r, lum, Some(teff))
        };

        // `:254-276`.
        let dq1 = Exact::exp(x(5) * LN10);
        let dq_factor = calc_dq_factor(nz, dq1)?;
        let (mut q, mut dq) = (vec![0.0; nz], vec![0.0; nz]);
        q[0] = 1.0;
        dq[0] = dq1;
        for k in 1..nz {
            q[k] = q[k - 1] - dq[k - 1];
            dq[k] = dq[k - 1] * dq_factor;
        }
        spyres_next_star::init_prems::normalize_dqs(&mut dq).map_err(err)?;
        spyres_next_star::init_prems::set_qs(&mut q, &dq);
        let m: Vec<f64> = q.iter().map(|&qk| m_center + qk * xmstar).collect();
        let dm: Vec<f64> = dq.iter().map(|&d| d * xmstar).collect();

        // `:278-279`: with `accrete_same_as_surface`, upstream copies the
        // outer cell's composition, which nothing has set yet.
        if self.same_as_surface {
            return Err("make_env: accrete_same_as_surface reads the \
                        composition of a cell not yet set"
                .to_owned());
        }
        let xa = self.accretion.xa(&sp).map_err(err)?;
        let abar = abar(&sp, &xa);

        // `:288-302`: the first surface point.
        let tau_surf = tau_factor * tau_base;
        let teff = Exact::pow(lum / (4.0 * PI * r1 * r1 * SIGMA_SB), 0.25);
        let guess_atm = TTau {
            relation: TTauRelation::Eddington,
            tau_base: TTauRelation::Eddington.tau_base(),
            opacity: TTauOpacity::Iterated {
                errtol: self.t_tau_iter.0,
                max_iters: self.t_tau_iter.1,
            },
            pextra_factor: 2.0,
            tau_factor,
            surface_no_mixing: false,
        };
        let (ln_t_surf, ln_p_surf) = t_tau_start(
            &micro,
            &guess_atm,
            tau_surf,
            self.t_tau_iter,
            (lum, r1, m[0]),
            1e-2,
            (&chem_id, abar, &xa),
        )
        .map_err(err)?;
        // `solve_eos_given_PgasT_auto`: the gamma-law guess at Pgas.
        let (t_surf, p_surf) = (Exact::exp(ln_t_surf), Exact::exp(ln_p_surf));
        let pgas = p_surf - (1.0 / 3.0) * A_RAD * pow4(t_surf);
        let log_rho = log_rho_at_pgas_t(
            micro.eos.eos_config(),
            &chem_id,
            &xa,
            Exact::log10(t_surf),
            Exact::log10(pgas),
            log_rho_gamma_guess(abar, pgas, t_surf),
        )
        .map_err(err)?;
        if let Some(t) = teff_target {
            if (t - teff).abs() > 1e-5 * t {
                // `:305-311` rescales `r(1)`, but `get_atm` then keeps
                // the old `s% Teff`.
                return Err(format!(
                    "make_env: Teff {teff} is not the requested {t}; \
                     upstream's rescaling of r(1) is not reproduced"
                ));
            }
        }

        let env = Envelope {
            micro: &micro,
            chem_id: &chem_id,
            conv: cfg.conv,
            xa: &xa,
            m: &m,
            dm: &dm,
            lum,
        };
        // `:313-332`: the outer cell once, then the case's atmosphere.
        let mut r = vec![0.0; nz];
        r[0] = r1;
        let first = env.do1_cell(0, r1, (t_surf, p_surf, log_rho), None)?;
        let case_atm = cfg
            .surface
            .t_tau()
            .copied()
            .filter(|t| t.opacity == TTauOpacity::Fixed)
            .ok_or(
                "make_env: the case's atmosphere is not T_tau with \
                    'fixed' opacity",
            )?;
        let pt = t_tau_fixed(
            &case_atm,
            tau_surf,
            F::new(lum),
            F::new(r1),
            m[0],
            F::new(first.cell.kap[0]),
        )
        .map_err(|e| format!("make_env: get_atm: {e:?}"))?;
        let (t_surf, p_surf) =
            (Exact::exp(pt.ln_t.val()), Exact::exp(pt.ln_p.val()));
        let pgas = p_surf - (1.0 / 3.0) * A_RAD * pow4(t_surf);
        let log_rho = log_rho_at_pgas_t(
            micro.eos.eos_config(),
            &chem_id,
            &xa,
            Exact::log10(t_surf),
            Exact::log10(pgas),
            first.log_rho,
        )
        .map_err(err)?;

        // `:341-358`: every cell inward.
        let (mut ln_rho, mut ln_t, mut ln_r) =
            (vec![0.0; nz], vec![0.0; nz], vec![0.0; nz]);
        let mut prev: Option<(BuildCell, f64)> = None;
        let mut above = (t_surf, p_surf, log_rho);
        let mut r_center = 0.0;
        for k in 0..nz {
            let c = env.do1_cell(
                k,
                r[k],
                above,
                prev.as_ref().map(|(c, d)| (c, *d)),
            )?;
            if k + 1 < nz {
                r[k + 1] = c.r_inner;
            } else {
                r_center = c.r_inner;
            }
            ln_r[k] = Exact::ln(r[k]);
            ln_rho[k] = Exact::ln(Exact::exp10(c.log_rho));
            ln_t[k] = Exact::ln(c.t);
            above = (c.t, c.p, c.log_rho);
            prev = Some((c.cell, dm[k]));
        }

        let mut xs = SpeciesMajor::zeros(sp.n(), nz);
        for k in 0..nz {
            for (s, &v) in xa.iter().enumerate() {
                xs.set(s, k, v);
            }
        }
        // `:360-366` and the header `star_write_model` writes.
        let header = ModHeader {
            file_type: Some(0),
            m_msun: mstar / M_SUN,
            model_number: 0,
            star_age_yr: 0.0,
            initial_z: self.initial_z,
            n_shells: nz,
            net_name: cfg.net_name.clone(),
            species_count: sp.n(),
            xmstar: Some(xmstar),
            r_center,
            l_center: lum,
            teff,
            ..ModHeader::default()
        };
        Ok(BuiltModel {
            header,
            dq,
            ln_rho,
            ln_t,
            ln_r,
            lum: vec![lum; nz],
            x: xs,
        })
    }
}

/// `x^4` as MESA's `pow4` (`math/private/math_pown.f90:98`).
fn pow4(x: f64) -> f64 {
    x * x * x * x
}

/// `calc_dq_factor` (`src/run_star_extras.f90:568-603`): the ratio `r`
/// with `1 - r = dq1 (1 - r^n)`, by `safe_root_with_guess` from the
/// bracket `[1.01, 1.05]` without Newton steps, to `1e-10`.
fn calc_dq_factor(n: usize, dq1: f64) -> Result<f64, String> {
    let nf = f64::from(u32::try_from(n).map_err(|e| e.to_string())?);
    // `dq_f` (`:545-566`).
    let f = |r: f64| {
        let r_to_n = Exact::pow(r, nf);
        Ok((
            (1.0 - r) - dq1 * (1.0 - r_to_n),
            -1.0 + dq1 * nf * r_to_n / r,
        ))
    };
    spyres_num::safe_root_with_guess(
        f,
        1.08,
        0.0,
        Some(1.01),
        Some(1.05),
        None,
        None,
        0,
        100,
        1e-10,
        1e-10,
    )
    .map(|(x, _)| x)
    .map_err(|e| format!("make_env: calc_dq_factor: {e}"))
}

/// What `do1_cell` needs of the model and its microphysics.
struct Envelope<'a> {
    micro: &'a Micro,
    chem_id: &'a [usize],
    conv: spyres_next_star::mlt::Convection,
    xa: &'a [f64],
    m: &'a [f64],
    dm: &'a [f64],
    lum: f64,
}

/// One cell as `do1_cell` leaves it.
struct CellOut {
    t: f64,
    p: f64,
    log_rho: f64,
    cell: BuildCell,
    /// Radius of the cell's inner face (cm).
    r_inner: f64,
}

impl Envelope<'_> {
    /// `do1_cell` (`src/run_star_extras.f90:429-532`) for cell `k`
    /// (0-based) with outer radius `r_00`, from the values above it
    /// `(T_m1, P_m1, logRho_m1)`, and the cell above with its mass
    /// (`None` at the surface).
    // Upstream's names (`T_00`, `T_m1`, ...) and its `0.5d0*(a + b)`
    // are kept.
    #[allow(clippy::similar_names, clippy::manual_midpoint)]
    fn do1_cell(
        &self,
        k: usize,
        r_00: f64,
        (t_m1, p_m1, log_rho_m1): (f64, f64, f64),
        out: Option<(&BuildCell, f64)>,
    ) -> Result<CellOut, String> {
        const MAX_ITERS: usize = 100;
        let err = |e: spyres_next_star::error::ToyError| {
            format!("make_env: cell {}: {e}", k + 1)
        };
        let grav = -G * self.m[k] / (r_00 * r_00);
        let dm_face = if k > 0 {
            0.5 * (self.dm[k] + self.dm[k - 1])
        } else {
            0.5 * self.dm[k]
        };
        let area = 4.0 * PI * (r_00 * r_00);
        let p_00 = p_m1 - grav * dm_face / area;
        let p_face = 0.5 * (p_m1 + p_00);
        let dlnp_face = (p_m1 - p_00) / p_face;
        let mut t_00 = t_m1;
        let mut iter = 1;
        let (log_rho, cell) = loop {
            let prad = (1.0 / 3.0) * A_RAD * pow4(t_00);
            let pgas = p_00 - prad;
            let log_t = Exact::log10(t_00);
            let log_rho = log_rho_at_pgas_t(
                self.micro.eos.eos_config(),
                self.chem_id,
                self.xa,
                log_t,
                Exact::log10(pgas),
                log_rho_m1,
            )
            .map_err(err)?;
            let cell = cell_micro(
                self.micro,
                self.xa,
                (log_rho * LN10, log_t * LN10),
                (t_00, Exact::exp10(log_rho)),
            )
            .map_err(err)?;
            let (grad_t, d_grad_t_dlnt) = face_grad_t(
                &self.conv,
                out,
                &cell,
                self.dm[k],
                (self.m[k], r_00, self.lum),
            );
            let d_grad_t_dt = d_grad_t_dlnt / t_00;
            let t_face = 0.5 * (t_m1 + t_00);
            let t_expected = t_m1 - t_face * grad_t * dlnp_face;
            let d_t_expected_dt =
                -dlnp_face * (0.5 * grad_t + t_face * d_grad_t_dt);
            let resid = t_expected - t_00;
            let d_resid_dt = d_t_expected_dt - 1.0;
            let dt = -resid / d_resid_dt;
            if (dt / t_00).abs() < 1e-4 {
                break (log_rho, cell);
            }
            if iter == MAX_ITERS {
                return Err(format!(
                    "make_env: failed to find T in cell {}",
                    k + 1
                ));
            }
            t_00 += dt;
            iter += 1;
        };
        let rho_00 = Exact::exp10(log_rho);
        let vol = (4.0 / 3.0) * PI * (r_00 * r_00 * r_00) - self.dm[k] / rho_00;
        let r_inner = Exact::pow(0.75 * vol / PI, 1.0 / 3.0);
        Ok(CellOut {
            t: t_00,
            p: p_00,
            log_rho,
            cell,
            r_inner,
        })
    }
}

impl StarHooks for MakeEnv {
    fn declaration(&self) -> &Declaration {
        &MAKE_ENV
    }

    fn builds_start_model(&self) -> bool {
        self.build
    }

    fn start_model(
        &mut self,
        cfg: &StarConfig,
        overrides: &StartOverrides,
    ) -> Result<Option<LoadedModel>, String> {
        if !self.build {
            return Ok(None);
        }
        let built = self.build(cfg)?;
        built
            .into_loaded(overrides)
            .map(Some)
            .map_err(|e| e.to_string())
    }
}
