// SPDX-License-Identifier: GPL-3.0-or-later
//! Clean-slate ADIPLS wrapper reusing pure `spyres-adipls` read-only
//! (`astero/private/adipls_support.f90`, zero frozen crate edits).
//!
//! Converts a [`GyreModel120`] into an [`FgongModel`] (`ivar = 20`,
//! centre-to-surface order), runs `fgong_amdl` -> `store_amdl` ->
//! `AdiplsSolver::run_call_with_hooks`, and returns modes as
//! `spyres_astero::pulse::gyre_support::OscResult`.

use std::path::Path;

use spyres_adipls::{
    dfsig_from_delta_nu, fgong_amdl, parse_adipls_pruned_file,
    parse_adipls_pruned_in, parse_redistrb_pruned_file,
    parse_redistrb_pruned_in, prune_adipls_c_in, set_adipls_controls,
    sig_fac_astero_support, sig_from_nu_uhz, store_amdl, AdiplsControlState,
    AdiplsInput, AdiplsSolver, AmdlAa, DefaultSigoutHandler, FgongModel,
    NoopTapObserver, SrdistArrays, SrdistState, StoreAmdlOutput, COMGRP_NNMAX,
    IAA_ARG, IVARMD,
};
use spyres_astero::eval::mode_scan::scan_bounds_from_targets;
use spyres_astero::inlist::controls::AsteroSearchControls;
use spyres_astero::pulse::gyre_support::OscResult;
use spyres_const::STANDARD_CGRAV;

use crate::gyre::GyreModel120;

/// Number of FGONG variables per zone (`ivar = 20`, so `fgong_amdl` can
/// prepend a centre point if `r[0] > 1e6 cm` without failing dimension checks).
pub const FGONG_IVAR_MIN: usize = 20;

/// Converts a centre-to-surface [`GyreModel120`] into an [`FgongModel`]
/// containing the exact columns `fgong_amdl` reads (`r`, `ln(m/M)`, `P`,
/// `rho`, `gamma1`, and `A* = N^2 * r / g`).
///
/// # Errors
/// Returns an error string for empty models, non-positive total mass/radius,
/// or invalid FGONG dimensions.
pub fn fgong_from_gyre_model_120(
    gm: &GyreModel120,
) -> Result<FgongModel, String> {
    let nn = gm.point_data.len();
    if nn == 0 {
        return Err(
            "cannot build FGONG model from empty GyreModel120".to_owned()
        );
    }
    let m_star = gm.global_data[0];
    let r_phot = gm.global_data[1];
    let l_star = gm.global_data[2];
    if !(m_star.is_finite() && m_star > 0.0) {
        return Err(format!("non-positive M_star={m_star} in GyreModel120"));
    }
    if !(r_phot.is_finite() && r_phot > 0.0) {
        return Err(format!("non-positive R_phot={r_phot} in GyreModel120"));
    }

    // `fgong_amdl` reads `glob[0]=M`, `glob[1]=R`, and checks `glob[10..12]`
    // for explicit central second derivatives (0 => compute internally).
    let mut glob = vec![0.0_f64; 15];
    glob[0] = m_star;
    glob[1] = r_phot;
    glob[2] = l_star;

    let mut var = vec![0.0_f64; FGONG_IVAR_MIN * nn];
    for (j, pt) in gm.point_data.iter().enumerate() {
        if pt.len() < 12 {
            return Err(format!(
                "GyreModel120 row {j} has {} columns, expected >= 12",
                pt.len()
            ));
        }
        let r = pt[0];
        let m_r = pt[1];
        let l_r = pt[2];
        let p = pt[3];
        let t = pt[4];
        let rho = pt[5];
        let grad_t = pt[6];
        let brunt_n2 = pt[7];
        let gamma1 = pt[8];
        let grada = pt[9];
        let kap = pt[11];

        let q = (m_r / m_star).max(1.0e-99);
        let a_ast = if r > 0.0 && m_r > 0.0 {
            let g = STANDARD_CGRAV * m_r / (r * r);
            brunt_n2 * r / g.max(1.0e-99)
        } else {
            0.0
        };

        let base = j * FGONG_IVAR_MIN;
        // 1-based FGONG variables (stored at 0-based `base + (var_idx - 1)`):
        var[base] = r; // 1: radius (cm)
        var[base + 1] = spyres_math::log(q); // 2: ln(m/M)
        var[base + 2] = t; // 3: temperature (K)
        var[base + 3] = p; // 4: pressure (dyn cm^-2)
        var[base + 4] = rho; // 5: density (g cm^-3)
        var[base + 6] = l_r; // 7: luminosity (erg s^-1)
        var[base + 7] = kap; // 8: opacity (cm^2 g^-1)
        var[base + 9] = gamma1; // 10: Gamma_1
        var[base + 10] = grada; // 11: grad_ad
        var[base + 13] = grad_t; // 14: grad_T
        var[base + 14] = a_ast; // 15: A* = N^2 r / g
    }

    FgongModel::new(glob, FGONG_IVAR_MIN, nn, var).map_err(|e| e.to_string())
}

/// Loads an [`AdiplsInput`] from `case_dir`, preferring `adipls.c.pruned.in`
/// and falling back to pruning `adipls.c.in`.
///
/// # Errors
/// Returns an error string when neither file exists or parsing fails.
pub fn load_adipls_input(case_dir: &Path) -> Result<AdiplsInput, String> {
    let pruned = case_dir.join("adipls.c.pruned.in");
    if pruned.is_file() {
        return parse_adipls_pruned_file(&pruned).map_err(|e| e.to_string());
    }
    let raw_path = case_dir.join("adipls.c.in");
    let raw = std::fs::read_to_string(&raw_path).map_err(|e| {
        format!(
            "failed reading ADIPLS input '{}' (and no adipls.c.pruned.in): {e}",
            raw_path.display()
        )
    })?;
    let pruned_text = prune_adipls_c_in(&raw);
    parse_adipls_pruned_in(&pruned_text).map_err(|e| e.to_string())
}

/// Loads a `RedistrbInput` state from `case_dir`, preferring
/// `redistrb.c.pruned.in` and falling back to pruning `redistrb.c.in`.
///
/// # Errors
/// Returns an error string when neither file exists or parsing fails.
pub fn load_redistrb_input(case_dir: &Path) -> Result<SrdistState, String> {
    let pruned = case_dir.join("redistrb.c.pruned.in");
    if pruned.is_file() {
        let inp =
            parse_redistrb_pruned_file(&pruned).map_err(|e| e.to_string())?;
        return Ok(SrdistState::new(inp));
    }
    let raw_path = case_dir.join("redistrb.c.in");
    let raw = std::fs::read_to_string(&raw_path).map_err(|e| {
        format!(
            "failed reading redistrb input '{}' (and no redistrb.c.pruned.in): {e}",
            raw_path.display()
        )
    })?;
    let pruned_text = prune_adipls_c_in(&raw);
    let inp =
        parse_redistrb_pruned_in(&pruned_text).map_err(|e| e.to_string())?;
    Ok(SrdistState::new(inp))
}

/// Clean-slate ADIPLS solver wrapper (`spyres-adipls`, zero `spyres-star`).
#[derive(Debug, Clone)]
pub struct NextAdipls {
    solver: AdiplsSolver,
    controls: AdiplsControlState,
    srdist_state: Option<SrdistState>,
    comgrp_omgrtp: Vec<f64>,
    stored: Option<StoreAmdlOutput>,
    irotkr: i32,
    nprtkr: i32,
    igm1kr: i32,
    npgmkr: i32,
}

impl NextAdipls {
    /// Initializes a fresh ADIPLS solver from `case_dir` and `ctrl`, loading
    /// `redistrb.c.pruned.in` when `ctrl.do_redistribute_mesh` is `true`.
    ///
    /// # Errors
    /// Returns an error string for non-`'adipls'` `oscillation_code` or
    /// invalid input files.
    pub fn init(
        case_dir: &Path,
        ctrl: &AsteroSearchControls,
    ) -> Result<Self, String> {
        if !ctrl.oscillation_code.trim().eq_ignore_ascii_case("adipls") {
            return Err(format!(
                "NextAdipls requires oscillation_code = 'adipls', got '{}'",
                ctrl.oscillation_code
            ));
        }
        let input = load_adipls_input(case_dir)?;
        let controls = AdiplsControlState::from_input(&input);
        let solver =
            AdiplsSolver::new(input).with_io_dir(case_dir.to_path_buf());
        let srdist_state = if ctrl.do_redistribute_mesh {
            Some(load_redistrb_input(case_dir)?)
        } else {
            None
        };
        Ok(Self {
            solver,
            controls,
            srdist_state,
            comgrp_omgrtp: vec![0.0_f64; COMGRP_NNMAX],
            stored: None,
            irotkr: ctrl.adipls_irotkr,
            nprtkr: ctrl.adipls_nprtkr,
            igm1kr: ctrl.adipls_igm1kr,
            npgmkr: ctrl.adipls_npgmkr,
        })
    }

    /// Converts and stores a [`GyreModel120`] as an AMDL model for ADIPLS,
    /// running `srdist` mesh redistribution when configured.
    ///
    /// # Errors
    /// Propagates FGONG/AMDL conversion, `store_amdl`, or `srdist` errors.
    pub fn set_model(&mut self, gm: &GyreModel120) -> Result<(), String> {
        let fgong = fgong_from_gyre_model_120(gm)?;
        let amdl = fgong_amdl(STANDARD_CGRAV, &fgong)
            .map_err(|e| format!("fgong_amdl: {e}"))?;
        let mut stored = store_amdl(
            amdl.nn,
            self.solver.input().int_ctrl.iriche,
            self.solver.input().int_ctrl.iturpr,
            amdl.data,
            &amdl.aa,
        )
        .map_err(|e| format!("store_amdl: {e}"))?;
        if self.srdist_state.is_some() {
            stored = self.redist_amdl(&stored)?;
        }
        self.stored = Some(stored);
        Ok(())
    }

    fn redist_amdl(
        &mut self,
        st: &StoreAmdlOutput,
    ) -> Result<StoreAmdlOutput, String> {
        let mut state = self
            .srdist_state
            .take()
            .ok_or_else(|| "missing srdist state".to_owned())?;
        let nn_new = usize::try_from(state.cfg.nn).map_err(|_| {
            format!("nn_redist = {} allocates no points", state.cfg.nn)
        })?;
        let nh0 = st.nn;
        let mut x = st.x.clone();
        let mut aa = vec![f64::NAN; IAA_ARG * nh0];
        for row in 1..=IAA_ARG {
            if st.aa.is_row_set(row).map_err(|e| e.to_string())? {
                let vals = st.aa.row(row).map_err(|e| e.to_string())?;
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
                isprtp: 0,
                omgrtp: &mut self.comgrp_omgrtp,
                istdpr: 29,
                i_inout: 0,
            };
            self.solver
                .run_srdist(&mut state, &mut arrays)
                .map_err(|e| format!("srdist: {e}"))
        };
        self.srdist_state = Some(state);
        let ierr_param = ierr_param?;
        if ierr_param < 0 {
            return Err(
                "redist_amdl: srdist returned ierr_param = -1 (non-monotonic \
                 new mesh)"
                    .to_owned(),
            );
        }
        let mut aa_out = AmdlAa::new_unset(nn);
        for row in 1..=5 {
            let vals: Vec<f64> =
                (0..nn).map(|n| an[n * IAA_ARG + row - 1]).collect();
            aa_out.set_row(row, vals).map_err(|e| e.to_string())?;
        }
        xn.truncate(nn);
        Ok(StoreAmdlOutput {
            nn,
            iturpr: st.iturpr,
            x: xn,
            aa: aa_out,
            data,
        })
    }

    /// Runs ADIPLS for spherical degree `el` over `[nu1, nu2]` (`uHz`).
    ///
    /// # Errors
    /// Propagates solver setup or call errors.
    #[allow(clippy::too_many_arguments)]
    pub fn get_modes_for_el(
        &mut self,
        el: i32,
        nu1_uhz: f64,
        nu2_uhz: f64,
        iscan: i32,
        delta_nu_uhz: f64,
        r_phot_cm: f64,
        m_star_g: f64,
    ) -> Result<Vec<OscResult>, String> {
        let stored = self.stored.as_ref().ok_or_else(|| {
            "NextAdipls::get_modes_for_el called before set_model".to_owned()
        })?;
        let sig_fac =
            sig_fac_astero_support(r_phot_cm, STANDARD_CGRAV, m_star_g);
        let sig1 = sig_from_nu_uhz(sig_fac, nu1_uhz);
        let sig2 = sig_from_nu_uhz(sig_fac, nu2_uhz);
        let dfsig = dfsig_from_delta_nu(sig_fac, delta_nu_uhz);
        let mut controls = self.controls;
        set_adipls_controls(
            &mut controls,
            el,
            0,
            f64::from(el),
            1.0,
            1,
            iscan,
            sig1,
            sig2,
            dfsig,
            1,
            self.irotkr,
            self.nprtkr,
            self.igm1kr,
            self.npgmkr,
        );
        self.controls = controls;

        let inp = self.solver.input();
        let nfmode_now = self.solver.current_nfmode();
        let nfmod1 = nfmode_now / 10;
        let nfmode_lo = nfmode_now % 10;
        let nfmscn = i32::from(
            (iscan > 1 && nfmode_lo > 0)
                || (inp.int_ctrl.itmax == 0 && nfmod1 == 1),
        );
        let mut handler = DefaultSigoutHandler::new(
            inp,
            controls.cadi_param.irotkr,
            controls.coutpt.nprtkr,
            controls.coutpt.igm1kr,
            controls.coutpt.npgmkr,
            nfmscn,
            self.solver.setup().nobs_stmx,
        );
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
            .map_err(|e| format!("ADIPLS run_call(l={el}): {e}"))?;
        if call_out.ierr_param != 0 {
            return Err(format!(
                "ADIPLS returned non-zero ierr_param={} (l={el})",
                call_out.ierr_param
            ));
        }
        let mut modes: Vec<OscResult> = handler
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
        modes.sort_by(|a, b| a.cyclic_freq.total_cmp(&b.cyclic_freq));
        Ok(modes)
    }

    /// Loads `gm` once and extracts modes for every degree `l` with `nl[l] > 0`
    /// using `ctrl`'s frequency targets and `iscan_factor`.
    ///
    /// # Errors
    /// Propagates model-load or solver errors.
    pub fn freqs(
        &mut self,
        gm: &GyreModel120,
        ctrl: &AsteroSearchControls,
        delta_nu_uhz: f64,
    ) -> Result<[Vec<OscResult>; 4], String> {
        self.set_model(gm)?;
        let m_star_g = gm.global_data[0];
        let r_phot_cm = gm.global_data[1];
        let mut out: [Vec<OscResult>; 4] = Default::default();
        for l in 0..4 {
            if ctrl.nl[l] == 0 {
                continue;
            }
            let (nu1, nu2) = scan_bounds_from_targets(
                &ctrl.freq_target[l],
                ctrl.nu_lower_factor,
                ctrl.nu_upper_factor,
                delta_nu_uhz,
            );
            let iscan = (ctrl.iscan_factor[l] * ctrl.nl[l] as f64)
                .round()
                .max(10.0) as i32;
            let el = i32::try_from(l)
                .map_err(|_| format!("invalid degree l={l}"))?;
            out[l] = self.get_modes_for_el(
                el,
                nu1,
                nu2,
                iscan,
                delta_nu_uhz,
                r_phot_cm,
                m_star_g,
            )?;
        }
        Ok(out)
    }
}
