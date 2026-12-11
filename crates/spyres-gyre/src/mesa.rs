// SPDX-License-Identifier: GPL-3.0-only
//! The narrow MESA-facing interface, equivalent to GYRE's `gyre_mesa_m`
//! (`gyre/gyre/src/lib/gyre_mesa_m.fypp`): `init`, `set_constant`,
//! `set_model` and `get_modes`.
//!
//! Upstream keeps the parameters and the model in module `SAVE`
//! variables; here they live in one [`GyreMesa`] value. The bracket-search
//! mode counter `id_m` stays process-wide (`search.rs`).

use crate::ad::AdBvp;
use crate::constants::GyreConstants;
use crate::context::Context;
use crate::contour_search_m::contour_search;
use crate::ext_real::ExtR;
use crate::fcomplex::Cplx;
use crate::forum::{maxval, minval};
use crate::grid::Grid;
use crate::grid_refine::refine_grid;
use crate::minmod_search_m::minmod_search;
use crate::mode::Mode;
use crate::model::{read_mesa_model, EvolModel};
use crate::nad::NadBvp;
use crate::par::{
    select_par_1, select_par_v, GridPar, GyrePars, ModePar, ModelPar, NumPar,
    OscPar, RotPar, ScanPar,
};
use crate::prox::prox_search;
use crate::rad::{GyreTap, NoTap, RadBvp};
use crate::search::{bracket_search, build_scan, check_scan, RealBvp};
use crate::GyreError;

/// `[l, n_p, n_g, n_pg, n]` of a mode (the `MODE_AD`/`MODE_NAD` taps).
fn mode_ints(md: &Mode<'_>) -> [i64; 5] {
    [
        i64::from(md.wave.l),
        i64::from(md.n_p),
        i64::from(md.n_g),
        i64::from(md.n_pg),
        i64::try_from(md.wave.n).unwrap_or(i64::MAX),
    ]
}

/// Which parameter sets `get_par` is asked for (the `PRESENT` flags).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ParSel {
    /// `model_par`.
    pub model: bool,
    /// `mode_par`.
    pub mode: bool,
    /// `rot_par`.
    pub rot: bool,
    /// `num_par`.
    pub num: bool,
    /// `grid_par`.
    pub grid: bool,
    /// `scan_par`.
    pub scan: bool,
}

/// GYRE's MESA library state.
#[derive(Debug, Clone)]
pub struct GyreMesa {
    /// Constants (`set_constant`).
    pub constants: GyreConstants,
    /// Parameters read by `init`.
    pub pars: GyrePars,
    model: Option<EvolModel>,
}

impl GyreMesa {
    /// `init(file)` (`gyre_mesa_m.fypp:82-112`) from the input file's text:
    /// `init_math`, then the seven `read_*_par` calls.
    ///
    /// # Errors
    ///
    /// Namelist errors.
    pub fn init(gyre_in: &str) -> Result<Self, GyreError> {
        // `call set_log_level('WARN')` (`lib/gyre_mesa_m.fypp:92`).
        crate::util::set_log_level("WARN")?;
        Ok(Self {
            constants: GyreConstants::new(),
            pars: GyrePars::parse(gyre_in)?,
            model: None,
        })
    }

    /// `set_constant(name, value)` for a real constant.
    ///
    /// # Errors
    ///
    /// Unknown constant names.
    pub fn set_constant(
        &mut self,
        name: &str,
        value: f64,
    ) -> Result<(), GyreError> {
        self.constants.set_real(name, value)
    }

    /// `set_constant(name, value)` for a character constant.
    ///
    /// # Errors
    ///
    /// Unknown constant names.
    pub fn set_constant_str(
        &mut self,
        name: &str,
        value: &str,
    ) -> Result<(), GyreError> {
        self.constants.set_char(name, value)
    }

    /// `set_model(global_data, point_data, version)`
    /// (`gyre_mesa_m.fypp:224-240`). `point_data[k]` holds the columns of
    /// point `k` (`point_data(:, k+1)` upstream).
    ///
    /// # Errors
    ///
    /// Model construction errors.
    pub fn set_model(
        &mut self,
        global_data: &[f64],
        point_data: &[Vec<f64>],
        version: i32,
    ) -> Result<(), GyreError> {
        self.model = None;
        self.model = Some(EvolModel::from_mesa(
            &self.pars.model,
            global_data,
            point_data,
            version,
            &self.constants,
        )?);
        Ok(())
    }

    /// `get_par(model_par, mode_par, osc_par, rot_par, num_par, grid_par,
    /// scan_par)` (`gyre_mesa_m.fypp:137-162`): a copy of the parameter
    /// sets. Upstream guards the `osc_par` copy with `PRESENT(model_par)`
    /// (line 152, a copy-paste slip) and `PRESENT` of an absent optional is
    /// not defined, so `osc` is returned only when `model` is requested.
    #[must_use]
    pub fn get_par(&self, want: ParSel) -> GyrePars {
        let p = &self.pars;
        GyrePars {
            model: if want.model {
                p.model.clone()
            } else {
                ModelPar::default()
            },
            mode: if want.mode {
                p.mode.clone()
            } else {
                Vec::new()
            },
            // Upstream bug reproduced: #1359 (gyre_mesa_m.fypp:152).
            osc: if want.model {
                p.osc.clone()
            } else {
                Vec::new()
            },
            rot: if want.rot { p.rot.clone() } else { Vec::new() },
            num: if want.num { p.num.clone() } else { Vec::new() },
            grid: if want.grid {
                p.grid.clone()
            } else {
                Vec::new()
            },
            scan: if want.scan {
                p.scan.clone()
            } else {
                Vec::new()
            },
        }
    }

    /// `set_par(...)` (`gyre_mesa_m.fypp:166-191`): `None` is an absent
    /// optional argument. Upstream guards the `osc_par` assignment with
    /// `PRESENT(model_par)` (line 181), which is reproduced (#1359); with `model`
    /// present and `osc` absent upstream reads an absent argument, so that
    /// case is an explicit error.
    ///
    /// # Errors
    ///
    /// [`GyreError::Assert`] for `model` present without `osc`.
    #[allow(clippy::too_many_arguments)]
    pub fn set_par(
        &mut self,
        model: Option<ModelPar>,
        mode: Option<Vec<ModePar>>,
        osc: Option<Vec<OscPar>>,
        rot: Option<Vec<RotPar>>,
        num: Option<Vec<NumPar>>,
        grid: Option<Vec<GridPar>>,
        scan: Option<Vec<ScanPar>>,
    ) -> Result<(), GyreError> {
        if let Some(m) = model {
            // Upstream bug reproduced: #1359 (gyre_mesa_m.fypp:181).
            let o = osc.ok_or(GyreError::Assert(
                "set_par: osc_par absent while model_par is present (gyre_mesa_m.fypp:181, #1359)",
            ))?;
            self.pars.model = m;
            self.pars.osc = o;
        }
        if let Some(v) = mode {
            self.pars.mode = v;
        }
        if let Some(v) = rot {
            self.pars.rot = v;
        }
        if let Some(v) = num {
            self.pars.num = v;
        }
        if let Some(v) = grid {
            self.pars.grid = v;
        }
        if let Some(v) = scan {
            self.pars.scan = v;
        }
        Ok(())
    }

    /// `read_model(file)` (`gyre_mesa_m.fypp:195-220`) from the file's
    /// contents; `file` is recorded in the model parameters.
    ///
    /// # Errors
    ///
    /// Errors of `read_mesa_model`.
    pub fn read_model(
        &mut self,
        file: &str,
        contents: &str,
    ) -> Result<(), GyreError> {
        self.model = None;
        self.pars.model.file = file.chars().take(256).collect();
        self.model = Some(read_mesa_model(
            &self.pars.model,
            contents,
            &self.constants,
        )?);
        Ok(())
    }

    /// The current model.
    #[must_use]
    pub fn model(&self) -> Option<&EvolModel> {
        self.model.as_ref()
    }

    /// `get_modes(l, user_sub, ipar, rpar)` (`gyre_mesa_m.fypp:244-482`).
    /// `user_sub` returns the upstream `retcode`, which `gyre_mesa_m` ignores.
    ///
    /// # Errors
    ///
    /// Upstream `ASSERT`/`ABORT`s and the errors of every stage.
    pub fn get_modes(
        &mut self,
        l: i32,
        user_sub: &mut dyn FnMut(&Mode<'_>) -> Result<i32, GyreError>,
    ) -> Result<(), GyreError> {
        self.get_modes_tapped(l, user_sub, &mut NoTap)
    }

    /// [`Self::get_modes`] with an observer of intermediate values.
    ///
    /// # Errors
    ///
    /// As [`Self::get_modes`].
    #[allow(clippy::too_many_lines)]
    pub fn get_modes_tapped(
        &mut self,
        l: i32,
        user_sub: &mut dyn FnMut(&Mode<'_>) -> Result<i32, GyreError>,
        tap: &mut dyn GyreTap,
    ) -> Result<(), GyreError> {
        // gyre_mesa_m.fypp:280 then :284: the model assertion comes first
        let ml = self
            .model
            .as_ref()
            .ok_or(GyreError::Assert("No model provided"))?;
        if self.constants.gyre_dir.is_empty() {
            return Err(GyreError::Assert(
                "The GYRE_DIR environment variable is not set",
            ));
        }
        let k = &self.constants;
        let pars = &self.pars;
        for (i, md_p) in pars.mode.iter().enumerate() {
            if md_p.l != l {
                continue;
            }
            tap.mode_par(md_p.l, i + 1);
            let os_p = select_par_1(&pars.osc, &md_p.tag)?;
            let rt_p = select_par_1(&pars.rot, &md_p.tag)?;
            let nm_p = select_par_1(&pars.num, &md_p.tag)?;
            let gr_p = select_par_1(&pars.grid, &md_p.tag)?;
            let sc_p = select_par_v(&pars.scan, &md_p.tag)?;

            // gr = grid_t(ml_m, gr_p_sel) (grid_scaffold_m.fypp:54-82)
            let mut gr = match gr_p.scaffold_src.as_str() {
                "MODEL" => Grid::nest(&ml.gr, gr_p.x_i, gr_p.x_o),
                "FILE" => Grid::from_file(
                    &gr_p.file,
                    &gr_p.file_format,
                    &ml.gr,
                    gr_p.x_i,
                    gr_p.x_o,
                )?,
                _ => return Err(GyreError::Abort("invalid scaffold_src")),
            };
            let cx = Context::new(ml, k, &gr, md_p, &os_p, &rt_p)?;
            let omega_re = build_scan(&cx, &sc_p, "REAL")?;
            let omega_im = build_scan(&cx, &sc_p, "IMAG")?;
            refine_grid(&mut gr, &cx, &omega_re, &gr_p, &os_p)?;
            tap.grid_scan(&gr, &omega_re);
            let (omega_min, omega_max) = if nm_p.restrict_roots {
                (minval(&omega_re), maxval(&omega_re))
            } else {
                (-f64::MAX, f64::MAX)
            };
            check_scan(&cx, &gr, &omega_re, md_p)?;
            let nonad = os_p.nonadiabatic;
            // Adiabatic modes stored for the nonadiabatic search
            // (omega_ad(:n_ad), id_ad(:n_ad); gyre_mesa_m.fypp:336-340).
            let mut omega_ad: Vec<Cplx> = Vec::new();
            let mut id_ad: Vec<i32> = Vec::new();
            if os_p.adiabatic {
                if md_p.l == 0 && os_p.reduce_order {
                    let mut bp = RadBvp::new(&cx, &gr, md_p, &nm_p, &os_p)?;
                    run_ad_bracket(
                        &mut bp,
                        md_p,
                        &nm_p,
                        &omega_re,
                        omega_min,
                        omega_max,
                        nonad,
                        &mut omega_ad,
                        &mut id_ad,
                        user_sub,
                        tap,
                    )?;
                } else {
                    let mut bp = AdBvp::new(&cx, &gr, md_p, &nm_p, &os_p)?;
                    run_ad_bracket(
                        &mut bp,
                        md_p,
                        &nm_p,
                        &omega_re,
                        omega_min,
                        omega_max,
                        nonad,
                        &mut omega_ad,
                        &mut id_ad,
                        user_sub,
                        tap,
                    )?;
                }
            }
            if nonad {
                let mut bp = NadBvp::new(&cx, &gr, md_p, &nm_p, &os_p)?;
                let mut mode_taps: Vec<(Cplx, [i64; 5])> = Vec::new();
                // process_mode_nad (gyre_mesa_m.fypp:450-470)
                let mut process = |md: &Mode<'_>,
                                   _n_iter: i32,
                                   _chi: ExtR|
                 -> Result<(), GyreError> {
                    mode_taps.push((md.wave.omega, mode_ints(md)));
                    let _retcode = user_sub(md)?;
                    Ok(())
                };
                // gyre/gyre/src/lib/gyre_mesa_m.fypp:371-398
                match nm_p.nad_search.as_str() {
                    "AD" => {
                        if !os_p.adiabatic {
                            return Err(GyreError::Assert(
                                "No adiabatic modes to start from",
                            ));
                        }
                        prox_search(
                            &mut bp,
                            &omega_ad,
                            &id_ad,
                            omega_min,
                            omega_max,
                            &nm_p,
                            tap,
                            &mut process,
                        )?;
                    }
                    "MINMOD" => {
                        if omega_re.len() > 2 {
                            minmod_search(
                                &mut bp,
                                &omega_re,
                                omega_min,
                                omega_max,
                                &nm_p,
                                tap,
                                &mut process,
                            )?;
                        }
                    }
                    "CONTOUR" => {
                        if omega_re.len() > 2 && omega_im.len() > 2 {
                            let i_md = i32::try_from(i + 1).map_err(|_| {
                                GyreError::Abort("too many mode parameters")
                            })?;
                            contour_search(
                                &mut bp,
                                &omega_re,
                                &omega_im,
                                omega_min,
                                omega_max,
                                i_md,
                                &nm_p,
                                tap,
                                &mut process,
                            )?;
                        }
                    }
                    _ => return Err(GyreError::Abort("Invalid nad_start")),
                }
                drop(process);
                for (w, ints) in mode_taps {
                    tap.mode_nad(w, ints);
                }
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn run_ad_bracket<'a, B: RealBvp<'a>>(
    bp: &mut B,
    md_p: &ModePar,
    nm_p: &NumPar,
    omega_re: &[f64],
    omega_min: f64,
    omega_max: f64,
    nonad: bool,
    omega_ad: &mut Vec<Cplx>,
    id_ad: &mut Vec<i32>,
    user_sub: &mut dyn FnMut(&Mode<'_>) -> Result<i32, GyreError>,
    tap: &mut dyn GyreTap,
) -> Result<(), GyreError> {
    match nm_p.ad_search.as_str() {
        "BRACKET" => {
            if omega_re.len() > 2 {
                let n_pg_min = md_p.n_pg_min;
                let n_pg_max = md_p.n_pg_max;
                let mut mode_taps: Vec<(Cplx, [i64; 5])> = Vec::new();
                // process_mode_ad (gyre_mesa_m.fypp:408-446)
                let mut process = |md: &Mode<'_>,
                                   _n_iter: i32,
                                   _chi: ExtR|
                 -> Result<(), GyreError> {
                    if md.n_pg < n_pg_min || md.n_pg > n_pg_max {
                        return Ok(());
                    }
                    mode_taps.push((md.wave.omega, mode_ints(md)));
                    if nonad {
                        omega_ad.push(md.wave.omega);
                        id_ad.push(md.wave.id);
                    } else {
                        let _retcode = user_sub(md)?;
                    }
                    Ok(())
                };
                bracket_search(
                    bp,
                    omega_re,
                    omega_min,
                    omega_max,
                    nm_p,
                    tap,
                    &mut process,
                )?;
                drop(process);
                for (w, ints) in mode_taps {
                    tap.mode_ad(w, ints);
                }
            }
            Ok(())
        }
        _ => Err(GyreError::Abort("Invalid ad_search")),
    }
}
