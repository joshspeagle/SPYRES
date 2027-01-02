// SPDX-License-Identifier: GPL-3.0-or-later
//! Case hooks for MESA `26.4.1` `star/test_suite/relax_composition_j_entropy`
//! (`src/run_star_extras.f90`).
//!
//! - `x_integer_ctrl(1) == 1` (`inlist_create_input`): when `Teff < 8000 K`,
//!   writes `entropy.dat`, `angular_momentum.dat`, `composition.dat`,
//!   `initial_mass.dat`, and `target_vals.dat` into the case directory and
//!   terminates with `"produced files for relax"`.
//! - `x_integer_ctrl(1) == 2` (`inlist_start_relax_composition_j_entropy`):
//!   reads `initial_mass.dat` and `target_vals.dat` on construction and checks
//!   `Teff` and `L(1)` within `±0.5%` on the first model (`extras_check_model`,
//!   `:133-147`).
//! - `x_integer_ctrl(1) == 0` / unset (`inlist_relax_composition_j_entropy`):
//!   runs to `xa_central_lower_limit` with no extra checks.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::consts::{L_SUN, M_SUN, PI, SIGMA_SB};
use spyres_next_star::hooks::{
    CheckVerdict, ControlDecl, ControlUse, Declaration, EndView, Ending,
    FinishView, StarHooks, StepAction,
};

use crate::CaseValues;

const SHA256: &str =
    "c8402e7d51b2de396c24935bf8e7947c30d4bf476032402195eafee6e20099b5";

const TEFF_STOP_K: f64 = 8000.0;
const MATCH_LO: f64 = 0.995;
const MATCH_HI: f64 = 1.005;

const DECL: Declaration = Declaration {
    extras_sha256: SHA256,
    controls: &[ControlDecl {
        name: "x_integer_ctrl(1)",
        usage: ControlUse::Hook("relax_composition_j_entropy"),
        reads: "src/run_star_extras.f90:69, 133, 249",
    }],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[],
};

/// Hook implementation for `star/test_suite/relax_composition_j_entropy`.
#[derive(Debug, Clone)]
pub struct RelaxCompositionJEntropy {
    mode: i64,
    case_dir: Option<PathBuf>,
    initial_mass_msun: Option<f64>,
    target_teff: Option<f64>,
    target_l: Option<f64>,
}

impl RelaxCompositionJEntropy {
    /// Builds the hook from the case intake values.
    ///
    /// When `x_integer_ctrl(1) == 2`, reads `initial_mass.dat` and
    /// `target_vals.dat` from `values.case_dir()`.
    ///
    /// # Errors
    /// Returns an error if `x_integer_ctrl(1)` fails to parse, or (for mode 2)
    /// if `case_dir` is missing or either target file is missing/malformed.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let mode = match values.value("x_integer_ctrl(1)") {
            Some(s) => s.trim().parse::<i64>().map_err(|e| {
                format!(
                    "relax_composition_j_entropy: bad x_integer_ctrl(1) \
                     {s:?}: {e}"
                )
            })?,
            None => 0,
        };
        let case_dir = values.case_dir().map(Path::to_path_buf);
        let (initial_mass_msun, target_teff, target_l) = if mode == 2 {
            let dir = case_dir.as_deref().ok_or_else(|| {
                "relax_composition_j_entropy (mode 2): case directory is \
                 required to read initial_mass.dat and target_vals.dat"
                    .to_owned()
            })?;
            let m = read_one_f64(&dir.join("initial_mass.dat"))?;
            let (teff, lum) = read_two_f64(&dir.join("target_vals.dat"))?;
            (Some(m), Some(teff), Some(lum))
        } else {
            (None, None, None)
        };
        Ok(Self {
            mode,
            case_dir,
            initial_mass_msun,
            target_teff,
            target_l,
        })
    }

    /// Initial mass loaded from `initial_mass.dat` when `mode == 2` (`Msun`).
    #[must_use]
    pub const fn initial_mass_msun(&self) -> Option<f64> {
        self.initial_mass_msun
    }

    fn write_relax_inputs(&self, view: &FinishView<'_>) -> Result<(), String> {
        let dir = self.case_dir.as_deref().ok_or_else(|| {
            "relax_composition_j_entropy (mode 1): case directory is required \
             to write relax input files"
                .to_owned()
        })?;
        let state = view.state;
        let nz = state.n_zones();
        if nz == 0 {
            return Err(
                "relax_composition_j_entropy: state has zero zones".to_owned()
            );
        }
        let entropy = &view.derived.eos.s.val;
        if entropy.len() != nz {
            return Err(format!(
                "relax_composition_j_entropy: entropy len {} != nz {nz}",
                entropy.len()
            ));
        }
        let j_rot = state.j_rot.as_deref().ok_or_else(|| {
            "relax_composition_j_entropy: mode 1 requires rotating j_rot"
                .to_owned()
        })?;
        if j_rot.len() != nz {
            return Err(format!(
                "relax_composition_j_entropy: j_rot len {} != nz {nz}",
                j_rot.len()
            ));
        }
        let xmstar: f64 = state.dm.iter().sum();
        if !(xmstar.is_finite() && xmstar > 0.0) {
            return Err(format!(
                "relax_composition_j_entropy: invalid xmstar {xmstar:e}"
            ));
        }
        let ns = state.x.n_species();
        let teff = 10.0_f64.powf(view.row.log_teff);
        let l_surf = state.lum[0];
        let star_mass = (xmstar + state.inner.m) / M_SUN;

        // `q(k)` is the outer-face mass fraction `(m_face(k) - m_center) /
        // xmstar`, so `1 - q(k)` is enclosed-mass fraction from the center and
        // `1 - (q(k) - dq(k)/2)` is the cell-midpoint fraction from center
        // (`src/run_star_extras.f90:263, 282, 301`).
        let mut q_outer = 1.0_f64;
        let mut ent_txt = format!("{nz}\n");
        let mut am_txt = format!("{nz}\n");
        let mut comp_txt = format!("{nz} {ns}\n");
        for k in 0..nz {
            let dq = state.dm[k] / xmstar;
            let q_mid_from_center = 1.0 - (q_outer - 0.5 * dq);
            let q_face_from_center = 1.0 - q_outer;
            // `derived.eos.s.val` is already `exp(lnS)` in erg g^-1 K^-1,
            // matching MESA's `s% entropy(k) * avo * kerg`.
            let _ = writeln!(
                ent_txt,
                "{q_mid_from_center:.18e} {:.18e}",
                entropy[k]
            );
            let _ =
                writeln!(am_txt, "{q_face_from_center:.18e} {:.18e}", j_rot[k]);
            let _ = write!(comp_txt, "{q_mid_from_center:.18e}");
            for i in 0..ns {
                let _ = write!(comp_txt, " {:.18e}", state.x.get(i, k));
            }
            comp_txt.push('\n');
            q_outer -= dq;
        }
        let mass_txt = format!("{star_mass:.18e}\n");
        let target_txt = format!("{teff:.18e}\n{l_surf:.18e}\n");

        write_checked(&dir.join("entropy.dat"), &ent_txt)?;
        write_checked(&dir.join("angular_momentum.dat"), &am_txt)?;
        write_checked(&dir.join("composition.dat"), &comp_txt)?;
        write_checked(&dir.join("initial_mass.dat"), &mass_txt)?;
        write_checked(&dir.join("target_vals.dat"), &target_txt)?;
        Ok(())
    }
}

fn write_checked(path: &Path, text: &str) -> Result<(), String> {
    std::fs::write(path, text)
        .map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn parse_fortran_f64(tok: &str, path: &Path) -> Result<f64, String> {
    let norm = tok.replace(['D', 'd'], "e");
    let v = norm.parse::<f64>().map_err(|e| {
        format!("failed to parse float {tok:?} in {}: {e}", path.display())
    })?;
    if !v.is_finite() {
        return Err(format!("non-finite float {tok:?} in {}", path.display()));
    }
    Ok(v)
}

fn read_one_f64(path: &Path) -> Result<f64, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let tok = text
        .split_whitespace()
        .next()
        .ok_or_else(|| format!("{} is empty", path.display()))?;
    parse_fortran_f64(tok, path)
}

fn read_two_f64(path: &Path) -> Result<(f64, f64), String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let mut toks = text.split_whitespace();
    let a = toks
        .next()
        .ok_or_else(|| format!("{} missing target_Teff", path.display()))?;
    let b = toks
        .next()
        .ok_or_else(|| format!("{} missing target_L", path.display()))?;
    Ok((parse_fortran_f64(a, path)?, parse_fortran_f64(b, path)?))
}

fn read_target_j_total(dir: &Path, initial_mass_msun: f64) -> Option<f64> {
    let text =
        std::fs::read_to_string(dir.join("angular_momentum.dat")).ok()?;
    let mut lines = text.lines();
    let nz: usize = lines.next()?.trim().parse().ok()?;
    if nz == 0 {
        return None;
    }
    let mut pts = Vec::with_capacity(nz);
    for line in lines.take(nz) {
        let mut toks = line.split_whitespace();
        let q =
            parse_fortran_f64(toks.next()?, Path::new("angular_momentum.dat"))
                .ok()?;
        let j =
            parse_fortran_f64(toks.next()?, Path::new("angular_momentum.dat"))
                .ok()?;
        pts.push((q, j));
    }
    if pts.len() != nz {
        return None;
    }
    // `q` is face-from-center ascending from 0 (surface) to 1 (center),
    // written by `write_relax_inputs`: integrate `j_rot * dm_bar` over `dm`.
    let m_tot = initial_mass_msun * M_SUN;
    let mut dm = Vec::with_capacity(nz);
    for k in 0..nz {
        let q_next = pts.get(k + 1).map_or(1.0, |p| p.0);
        dm.push((q_next - pts[k].0) * m_tot);
    }
    let mut j_tot = 0.0_f64;
    for k in 0..nz {
        let dm_bar = if k == 0 {
            0.5 * dm[0]
        } else {
            f64::midpoint(dm[k - 1], dm[k])
        };
        j_tot += dm_bar * pts[k].1;
    }
    j_tot.is_finite().then_some(j_tot)
}

impl StarHooks for RelaxCompositionJEntropy {
    fn declaration(&self) -> &Declaration {
        &DECL
    }

    fn check_model(
        &mut self,
        view: &FinishView<'_>,
    ) -> Result<StepAction, String> {
        if self.mode != 2 {
            return Ok(StepAction::Continue);
        }
        let target_teff = self.target_teff.ok_or_else(|| {
            "relax_composition_j_entropy (mode 2): target_Teff unset".to_owned()
        })?;
        let target_l = self.target_l.ok_or_else(|| {
            "relax_composition_j_entropy (mode 2): target_L unset".to_owned()
        })?;
        let teff = 10.0_f64.powf(view.row.log_teff);
        let l_surf = view.state.lum[0];
        let teff_ok =
            teff >= target_teff * MATCH_LO && teff <= target_teff * MATCH_HI;
        let lum_ok =
            l_surf >= target_l * MATCH_LO && l_surf <= target_l * MATCH_HI;
        let msg = if teff_ok && lum_ok {
            "Values for Teff and L are within tolerance"
        } else {
            "Relaxed model does not match input"
        };
        Ok(StepAction::Terminate(msg.to_owned()))
    }

    fn finish_step(
        &mut self,
        view: &FinishView<'_>,
        _stopping: bool,
    ) -> Result<StepAction, String> {
        if self.mode == 1 && 10.0_f64.powf(view.row.log_teff) < TEFF_STOP_K {
            self.write_relax_inputs(view)?;
            return Ok(StepAction::Terminate(
                "produced files for relax".to_owned(),
            ));
        }
        Ok(StepAction::Continue)
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        if self.mode != 2 {
            return Ok(None);
        }
        let target_teff = self.target_teff.ok_or_else(|| {
            "relax_composition_j_entropy (mode 2): target_Teff unset".to_owned()
        })?;
        let target_l = self.target_l.ok_or_else(|| {
            "relax_composition_j_entropy (mode 2): target_L unset".to_owned()
        })?;
        let lum = view.state.lum[0];
        let r = <Exact as MathPolicy>::exp(view.state.ln_r[0]);
        let teff = <Exact as MathPolicy>::pow(
            (lum / (4.0 * PI * r * r * SIGMA_SB)).max(0.0),
            0.25,
        );
        let log_l = <Exact as MathPolicy>::log10((lum / L_SUN).max(1.0e-99));
        let target_log_l =
            <Exact as MathPolicy>::log10((target_l / L_SUN).max(1.0e-99));
        let log_teff = <Exact as MathPolicy>::log10(teff.max(1.0e-99));
        let target_log_teff =
            <Exact as MathPolicy>::log10(target_teff.max(1.0e-99));
        let mut values = vec![
            ("log_L", log_l),
            ("target_log_L", target_log_l),
            ("log_Teff", log_teff),
            ("target_log_Teff", target_log_teff),
        ];
        if view.state.j_rot.is_some() {
            let j_tot =
                spyres_next_star::rotation::total_angular_momentum(view.state);
            values.push(("j_total", j_tot));
            if let (Some(dir), Some(m0)) =
                (self.case_dir.as_deref(), self.initial_mass_msun)
            {
                if let Some(tj) = read_target_j_total(dir, m0) {
                    values.push(("target_j_total", tj));
                }
            }
        }
        let teff_ok =
            teff >= target_teff * MATCH_LO && teff <= target_teff * MATCH_HI;
        let lum_ok = lum >= target_l * MATCH_LO && lum <= target_l * MATCH_HI;
        let verdict = if teff_ok && lum_ok {
            CheckVerdict::Passed
        } else {
            CheckVerdict::Failed
        };
        Ok(Some(Ending {
            values,
            lines: Vec::new(),
            verdict,
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;

    use spyres_next_engine::micro::NetOut;
    use spyres_next_engine::state::{Derived, SpeciesMajor, State};
    use spyres_next_star::consts::M_SUN;
    use spyres_next_star::hooks::{FinishView, StarHooks, StepAction};
    use spyres_next_star::report::{Report, ReportControls};
    use spyres_next_star::run::HistoryRow;
    use spyres_next_star::species::Species;

    use super::RelaxCompositionJEntropy;
    use crate::CaseValues;

    struct MapVals {
        map: BTreeMap<String, String>,
        dir: Option<std::path::PathBuf>,
    }

    impl CaseValues for MapVals {
        fn value(&self, name: &str) -> Option<String> {
            self.map.get(name).cloned()
        }
        fn case_dir(&self) -> Option<&Path> {
            self.dir.as_deref()
        }
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "spyres_relax_comp_j_test_{}_{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[test]
    fn mode1_writes_five_files_and_terminates_below_8000k() {
        let dir = temp_dir("mode1");
        let mut map = BTreeMap::new();
        map.insert("x_integer_ctrl(1)".to_owned(), "1".to_owned());
        let vals = MapVals {
            map,
            dir: Some(dir.clone()),
        };
        let mut hook = RelaxCompositionJEntropy::from_values(&vals).expect("h");

        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let ns = sp.n();
        let nz = 3;
        let mut x = SpeciesMajor::zeros(ns, nz);
        for k in 0..nz {
            x.set(sp.h1, k, 0.7 - 0.1 * k as f64);
            x.set(sp.he4, k, 0.3 + 0.1 * k as f64);
        }
        let state = State {
            dm: vec![2.0 * M_SUN, 3.0 * M_SUN, 5.0 * M_SUN],
            lum: vec![1.0e37, 0.8e37, 0.2e37],
            j_rot: Some(vec![1.0e17, 2.0e17, 3.0e17]),
            x,
            ..State::default()
        };
        let mut derived = Derived::default();
        derived.eos.s.val = vec![1.0e9, 2.0e9, 3.0e9];
        let net = NetOut::default();
        let report = Report::new(&state, &sp, &[], ReportControls::default());
        let row_hot = HistoryRow {
            log_teff: 9000.0_f64.log10(),
            ..HistoryRow::default()
        };
        let v_hot = FinishView {
            state: &state,
            species: &sp,
            derived: &derived,
            net: &net,
            row: &row_hot,
            report: &report,
            pulse: None,
            gyre_aux: None,
            drag_energy_total: None,
        };
        assert_eq!(
            hook.finish_step(&v_hot, false).expect("hot"),
            StepAction::Continue
        );
        assert!(!dir.join("entropy.dat").exists());

        let row_cool = HistoryRow {
            log_teff: 7500.0_f64.log10(),
            ..HistoryRow::default()
        };
        let v_cool = FinishView {
            row: &row_cool,
            ..v_hot
        };
        assert_eq!(
            hook.finish_step(&v_cool, false).expect("cool"),
            StepAction::Terminate("produced files for relax".to_owned())
        );

        let ent = std::fs::read_to_string(dir.join("entropy.dat")).unwrap();
        let mut lines = ent.lines();
        assert_eq!(lines.next(), Some("3"));
        let r0: Vec<f64> = lines
            .next()
            .unwrap()
            .split_whitespace()
            .map(|t| t.parse().unwrap())
            .collect();
        // Surface cell dm=2 of 10 -> q_mid_from_center = 0.1
        assert!((r0[0] - 0.1).abs() <= 1.0e-15);
        assert!((r0[1] - 1.0e9).abs() <= 1.0e-6);

        let am =
            std::fs::read_to_string(dir.join("angular_momentum.dat")).unwrap();
        let am0: Vec<f64> = am
            .lines()
            .nth(1)
            .unwrap()
            .split_whitespace()
            .map(|t| t.parse().unwrap())
            .collect();
        assert!(am0[0].abs() <= 1.0e-15);
        assert!((am0[1] - 1.0e17).abs() <= 1.0e2);

        let comp =
            std::fs::read_to_string(dir.join("composition.dat")).unwrap();
        assert_eq!(comp.lines().next(), Some(&format!("3 {ns}")[..]));

        // Mode 2 reads the files written by mode 1 and checks ±0.5% tolerance.
        let mut map2 = BTreeMap::new();
        map2.insert("x_integer_ctrl(1)".to_owned(), "2".to_owned());
        let vals2 = MapVals {
            map: map2,
            dir: Some(dir.clone()),
        };
        let mut hook2 =
            RelaxCompositionJEntropy::from_values(&vals2).expect("mode2");
        assert!((hook2.initial_mass_msun().unwrap() - 10.0).abs() <= 1.0e-14);
        assert_eq!(
            hook2.check_model(&v_cool).expect("match"),
            StepAction::Terminate(
                "Values for Teff and L are within tolerance".to_owned()
            )
        );
        assert_eq!(
            hook2.check_model(&v_hot).expect("mismatch"),
            StepAction::Terminate(
                "Relaxed model does not match input".to_owned()
            )
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mode2_errors_cleanly_when_target_files_missing() {
        let dir = temp_dir("missing");
        let mut map = BTreeMap::new();
        map.insert("x_integer_ctrl(1)".to_owned(), "2".to_owned());
        let vals = MapVals {
            map,
            dir: Some(dir.clone()),
        };
        let err = RelaxCompositionJEntropy::from_values(&vals)
            .expect_err("missing files must error");
        assert!(err.contains("initial_mass.dat"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
