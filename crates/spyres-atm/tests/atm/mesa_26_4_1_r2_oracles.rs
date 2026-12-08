// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact MESA 26.4.1 Round-2 IEEE-754 hex oracle verification for
//! `spyres-atm` (#1557, tracks `#1100`).
//!
//! Consumes 100% of data rows in
//! `benchmarks/fortran_mesa/atm_r2_oracles/mesa_26_4_1_atm_r2_oracles.tsv` under
//! `NumericsMode::Strict` with `MESA_DIR` unset.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use spyres_atm::{
    atm_black_body_t, atm_l, atm_teff, atm_utils_init, build_t_tau_uniform,
    build_t_tau_uniform_with_kap, build_t_tau_varying, create_e2_interpolant,
    eval_e2, eval_e2_with_spline, eval_irradiated, eval_paczynski_gradr,
    eval_t_tau, eval_t_tau_dq_dtau, eval_t_tau_uniform, eval_t_tau_varying,
    eval_table, eval_teff_g, get_t_tau_base, get_table_alfa_beta,
    get_table_base, get_table_values, get_table_values_from, load_atm_table,
    load_table_summary, table_atm_init, AtmEosCallbackResult, AtmError,
    AtmKapCallbackResult, AtmTableInfo, AtmTables, ATM_TABLE_PHOTOSPHERE,
    ATM_TABLE_TAU_100, NUM_RESULTS_FOR_BUILD_ATM,
};
use spyres_eos::{
    I_CHI_RHO, I_CHI_T, I_CP, I_CV, I_ETA, I_GAMMA1, I_GAMMA3, I_GRAD_AD,
    I_LN_E, I_LN_FREE_E, I_LN_PGAS, I_LN_S, I_MU, NUM_EOS_BASIC_RESULTS,
};
use spyres_interp2d::exact::hint_matters;
use spyres_math::{exp, log, log10, pow, with_numerics_mode, NumericsMode};

const ATM_R2_ORACLES: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/atm_r2_oracles/mesa_26_4_1_atm_r2_oracles.tsv"
);

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create(prefix: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "{prefix}_{}_{}",
            std::process::id(),
            seq
        ));
        fs::create_dir_all(&path).expect("create temp atm sandbox");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Clone, Debug)]
struct OracleRow {
    idx: usize,
    kind: String,
    id: String,
    k1: i32,
    k2: i32,
    k3: i32,
    ierr: i32,
    vals: Vec<f64>,
}

fn parse_rows() -> Vec<OracleRow> {
    let mut rows = Vec::new();
    let mut saw_header = false;
    for line in ATM_R2_ORACLES.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if !saw_header {
            saw_header = true;
            assert!(line.starts_with("kind\t"));
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 8, "unexpected TSV column count: {line}");
        let kind = cols[0].to_string();
        let id = cols[1].to_string();
        let k1: i32 = cols[2].parse().expect("k1");
        let k2: i32 = cols[3].parse().expect("k2");
        let k3: i32 = cols[4].parse().expect("k3");
        let ierr: i32 = cols[5].parse().expect("ierr");
        let n_vals: usize = cols[6].parse().expect("n_vals");
        let vals: Vec<f64> = if cols[7] == "-" {
            Vec::new()
        } else {
            cols[7]
                .split(',')
                .map(|tok| {
                    let bits = u64::from_str_radix(tok, 16)
                        .unwrap_or_else(|e| panic!("bad hex {tok:?}: {e}"));
                    f64::from_bits(bits)
                })
                .collect()
        };
        assert_eq!(vals.len(), n_vals, "n_vals mismatch on line {line}");
        rows.push(OracleRow {
            idx: rows.len(),
            kind,
            id,
            k1,
            k2,
            k3,
            ierr,
            vals,
        });
    }
    assert!(!rows.is_empty());
    rows
}

fn table_lookup_hits_unset_hint(id: i32, logg: f64, teff: f64) -> bool {
    let ai = AtmTables::builtin().get_info(id).expect("table info");
    let ng = i32::try_from(ai.ng).expect("ng fits");
    let nt = i32::try_from(ai.nt).expect("nt fits");
    hint_matters(&ai.logg_array, ng, logg, i32::from(ai.iling))
        || hint_matters(&ai.teff_array, nt, teff, i32::from(ai.ilint))
}

fn eval_table_hits_unset_hint(
    l: f64,
    r: f64,
    m: f64,
    cgrav: f64,
    id: i32,
    teff: f64,
) -> bool {
    if l <= 0.0 || r <= 0.0 || m <= 0.0 {
        return false;
    }
    table_lookup_hits_unset_hint(id, log10(cgrav * m / (r * r)), teff)
}

fn assert_bits_exact(label: &str, actual: f64, expected: f64) {
    if expected.is_nan() {
        assert!(
            actual.is_nan(),
            "{label}: expected NaN (0x{:016X}), got {actual:.16e} (0x{:016X})",
            expected.to_bits(),
            actual.to_bits()
        );
        return;
    }
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{label}: actual={actual:.16e} (0x{:016X}) != expected={expected:.16e} (0x{:016X})",
        actual.to_bits(),
        expected.to_bits()
    );
}

struct EosCb {
    eos_ln_p_floor: f64,
    eos_fail_countdown: i32,
}

struct KapCb {
    fail_countdown: i32,
    slow_mode: bool,
    call_count: i32,
}

struct CallbackState {
    eos: EosCb,
    kap: KapCb,
}

impl CallbackState {
    fn new() -> Self {
        Self {
            eos: EosCb {
                eos_ln_p_floor: -1.0e99,
                eos_fail_countdown: -1,
            },
            kap: KapCb {
                fail_countdown: -1,
                slow_mode: false,
                call_count: 0,
            },
        }
    }
}

impl EosCb {
    fn eval(
        &mut self,
        ln_p: f64,
        ln_t: f64,
    ) -> Result<AtmEosCallbackResult, AtmError> {
        const R_SPEC: f64 = 8.314_462_618_153_24e7 / 0.6;
        const ARAD_THIRD: f64 = 7.565_733_250_280_005e-15 / 3.0;

        if self.eos_fail_countdown > 0 {
            self.eos_fail_countdown -= 1;
            if self.eos_fail_countdown == 0 {
                return Err(AtmError::CallbackError {
                    context: "analytic_eos",
                    detail: "countdown".to_string(),
                });
            }
        }
        if ln_p < self.eos_ln_p_floor
            || ln_p.is_nan()
            || ln_t.is_nan()
            || ln_p.abs() > 1.0e300
            || ln_t.abs() > 1.0e300
        {
            return Err(AtmError::CallbackError {
                context: "analytic_eos",
                detail: "bounds".to_string(),
            });
        }
        let p = exp(ln_p);
        let t = exp(ln_t);
        let p_rad = ARAD_THIRD * (t * t * t * t);
        let p_gas = p - p_rad;
        if p_gas <= 1.0e-30 * p || p_gas.is_nan() {
            return Err(AtmError::CallbackError {
                context: "analytic_eos",
                detail: "p_gas".to_string(),
            });
        }
        let rho = p_gas / (R_SPEC * t);
        if rho <= 0.0 || rho.is_nan() {
            return Err(AtmError::CallbackError {
                context: "analytic_eos",
                detail: "rho".to_string(),
            });
        }
        let ln_rho = log(rho);
        let beta_gas = p_gas / p;
        let chi_rho = beta_gas;
        let chi_t = 4.0 - 3.0 * beta_gas;
        let gamma3m1 = (2.0 * (4.0 - 3.0 * beta_gas))
            / (3.0 * beta_gas + 24.0 * (1.0 - beta_gas));
        let gamma1 = beta_gas + gamma3m1 * chi_t;
        let grad_ad = gamma3m1 / gamma1;
        let cv = R_SPEC * (1.5 + 12.0 * (1.0 - beta_gas) / beta_gas);
        let cp = cv + (p * (chi_t * chi_t)) / (rho * t * chi_rho);

        let mut res = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut dres_dln_rho = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut dres_dln_t = [0.0_f64; NUM_EOS_BASIC_RESULTS];

        res[I_LN_PGAS] = log(p_gas);
        res[I_LN_E] = log(cv * t);
        res[I_LN_S] = 1.0;
        res[I_MU] = 0.6;
        res[I_LN_FREE_E] = -0.35;
        res[I_ETA] = -5.0;
        res[I_GRAD_AD] = grad_ad;
        res[I_CHI_RHO] = chi_rho;
        res[I_CHI_T] = chi_t;
        res[I_CP] = cp;
        res[I_CV] = cv;
        res[I_GAMMA1] = gamma1;
        res[I_GAMMA3] = 1.0 + gamma3m1;
        dres_dln_rho[I_LN_PGAS] = 1.0;
        dres_dln_t[I_LN_PGAS] = 1.0;

        Ok(AtmEosCallbackResult {
            ln_rho,
            res,
            dres_dln_rho,
            dres_dln_t,
        })
    }
}

impl KapCb {
    fn eval(
        &mut self,
        ln_rho: f64,
        ln_t: f64,
        _eos: &AtmEosCallbackResult,
    ) -> Result<AtmKapCallbackResult, AtmError> {
        self.call_count += 1;
        if self.fail_countdown > 0 {
            self.fail_countdown -= 1;
            if self.fail_countdown == 0 {
                return Err(AtmError::CallbackError {
                    context: "analytic_kap",
                    detail: "countdown".to_string(),
                });
            }
        }
        if ln_rho.is_nan()
            || ln_t.is_nan()
            || ln_rho.abs() > 1.0e300
            || ln_t.abs() > 1.0e300
        {
            return Err(AtmError::CallbackError {
                context: "analytic_kap",
                detail: "bounds".to_string(),
            });
        }
        if self.slow_mode {
            return Ok(AtmKapCallbackResult {
                kap: 0.35 + 0.05 * f64::from(self.call_count % 2),
                dlnkap_dln_rho: 0.0,
                dlnkap_dln_t: 0.0,
            });
        }
        let rho = exp(ln_rho);
        let t = exp(ln_t);
        let kap_es = 0.34;
        let kap_kr = 1.0e23 * 0.02 * 0.7 * rho * pow(t, -3.5);
        let kap_hminus = 0.05 * pow(rho / 1.0e-7, 0.3) * pow(t / 5000.0, 1.5);
        let k_tot = kap_es + kap_kr + kap_hminus;
        Ok(AtmKapCallbackResult {
            kap: k_tot,
            dlnkap_dln_rho: (kap_kr + 0.3 * kap_hminus) / k_tot,
            dlnkap_dln_t: (-3.5 * kap_kr + 1.5 * kap_hminus) / k_tot,
        })
    }
}

fn table_by_id(tables: &spyres_atm::AtmTables, id: i32) -> &AtmTableInfo {
    tables
        .sets
        .iter()
        .find(|s| s.id == id)
        .unwrap_or_else(|| panic!("unexpected table id {id}"))
}

fn write_synth_tbl(
    path: &std::path::Path,
    log_z_str: &str,
    ib: [usize; 4],
    with_t: bool,
    scale: f64,
) {
    use std::fmt::Write;
    let ts = [3000.0_f64, 4000.0, 5000.0, 6000.0];
    let mut s = String::new();
    writeln!(s, "#Table Version   5").unwrap();
    writeln!(
        s,
        "#[Z/Z_SOLAR]={log_z_str} [A/Fe]= 0.0 GN93     | VALID RANGE:{:4}{:4}{:4}{:4}",
        ib[0], ib[1], ib[2], ib[3]
    )
    .unwrap();
    writeln!(
        s,
        "#Teff(K)| Pgas@  log g = 1.00   log g = 2.00   log g = 3.00   log g = 4.00 "
    )
    .unwrap();
    for (it0, &t) in ts.iter().enumerate() {
        let it = f64::from(u32::try_from(it0 + 1).expect("small it0"));
        write!(s, "{t:15.7E}").unwrap();
        for ig in 1_i32..=4 {
            let v = scale * (1.0e4 + 1.0e3 * f64::from(ig) + 100.0 * it);
            write!(s, "{v:15.7E}").unwrap();
        }
        writeln!(s).unwrap();
    }
    if with_t {
        writeln!(
            s,
            "#Teff(K)|    T@  log g = 1.00   log g = 2.00   log g = 3.00   log g = 4.00 "
        )
        .unwrap();
        for &t in &ts {
            write!(s, "{t:15.7E}").unwrap();
            for ig in 1_i32..=4 {
                let v = t * (1.0 + 0.05 * f64::from(ig));
                write!(s, "{v:15.7E}").unwrap();
            }
            writeln!(s).unwrap();
        }
    }
    fs::write(path, s).expect("write synth tbl");
}

fn write_synth_summary(
    path: &std::path::Path,
    entries: &[(&str, &str, [usize; 4])],
) {
    use std::fmt::Write;
    let mut s = String::new();
    writeln!(s, "synthetic atm summary; Dimensions - nZ, nT, ng").unwrap();
    writeln!(s, "{:2} 4 4", entries.len()).unwrap();
    writeln!(
        s,
        "nZ x 3 lines - Filename, version number, and header line"
    )
    .unwrap();
    for &(fname, log_z_str, ib) in entries {
        writeln!(s, "{fname}").unwrap();
        writeln!(s, "#Table Version   5").unwrap();
        writeln!(
            s,
            "#[Z/Z_SOLAR]={log_z_str} [A/Fe]= 0.0 GN93     | VALID RANGE:{:4}{:4}{:4}{:4}",
            ib[0], ib[1], ib[2], ib[3]
        )
        .unwrap();
    }
    writeln!(s, "Teff_array(1:nT)").unwrap();
    writeln!(s, "   3000   4000   5000   6000").unwrap();
    writeln!(s, "logg_array(1:ng)").unwrap();
    writeln!(s, "   1.00   2.00   3.00   4.00").unwrap();
    fs::write(path, s).expect("write synth summary");
}

fn to_usize(v: i32) -> usize {
    usize::try_from(v).expect("non-negative count")
}

fn idx0(v: i32) -> usize {
    usize::try_from(v - 1).expect("1-based positive index")
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_all_mesa_26_4_1_atm_r2_oracles_0_ulp() {
    with_numerics_mode(NumericsMode::Strict, || {
        let rows = parse_rows();
        let mut consumed = BTreeSet::new();

        // 1. T(tau) relations & base
        for r in &rows {
            match r.kind.as_str() {
                "T_TAU_BASE" => {
                    let got = get_t_tau_base(r.k1).expect("get_t_tau_base");
                    assert_bits_exact(
                        &format!("row {} T_TAU_BASE {}", r.idx, r.id),
                        got,
                        r.vals[0],
                    );
                    consumed.insert(r.idx);
                }
                "T_TAU_DQ" => {
                    let tau = r.vals[0];
                    let got = eval_t_tau_dq_dtau(r.k1, tau);
                    match got {
                        Ok(val) => {
                            assert_eq!(r.ierr, 0);
                            assert_bits_exact(
                                &format!("row {} T_TAU_DQ {}", r.idx, r.id),
                                val,
                                r.vals[1],
                            );
                        }
                        Err(e) => panic!(
                            "row {} T_TAU_DQ {} tau={tau:e} unexpected Err {e:?} (fortran ierr={})",
                            r.idx, r.id, r.ierr
                        ),
                    }
                    consumed.insert(r.idx);
                }
                "T_TAU_EVAL" | "T_TAU_EVAL_EDGE" => {
                    let tau = r.vals[0];
                    let teff = r.vals[1];
                    let got = eval_t_tau(r.k1, tau, teff);
                    match got {
                        Ok(val) => {
                            assert_eq!(r.ierr, 0);
                            assert_bits_exact(
                                &format!("row {} {} {}", r.idx, r.kind, r.id),
                                val,
                                r.vals[2],
                            );
                        }
                        Err(e) => panic!(
                            "row {} {} {} unexpected Err {e:?} (fortran ierr={})",
                            r.idx, r.kind, r.id, r.ierr
                        ),
                    }
                    consumed.insert(r.idx);
                }
                _ => {}
            }
        }

        // 2. atm_utils & atm_lib (create_e2_interpolant, atm_utils_init, eval_e2, eval_teff_g, eval_paczynski_gradr)
        let (e2_x, e2_f) =
            create_e2_interpolant().expect("create_e2_interpolant");
        let tables = atm_utils_init(None, false).expect("atm_utils_init");
        for c in 0..e2_x.len() {
            assert_bits_exact(
                "E2_x builtin == create_e2_interpolant",
                tables.e2_x[c],
                e2_x[c],
            );
            for j in 0..4 {
                assert_bits_exact(
                    "E2_f builtin == create_e2_interpolant",
                    tables.e2_f[c][j],
                    e2_f[c][j],
                );
            }
        }
        for r in &rows {
            match r.kind.as_str() {
                "E2_GRID" | "E2_EDGE" => {
                    let x = r.vals[0];
                    let (v1, s1) = eval_e2(x).expect("eval_e2");
                    let (v2, s2) = eval_e2_with_spline(&e2_x, &e2_f, x)
                        .expect("eval_e2_with_spline");
                    assert_bits_exact(
                        &format!("row {} {} val", r.idx, r.kind),
                        v1,
                        r.vals[1],
                    );
                    assert_bits_exact(
                        &format!("row {} {} slope", r.idx, r.kind),
                        s1,
                        r.vals[2],
                    );
                    assert_bits_exact(
                        &format!("row {} {} spline val", r.idx, r.kind),
                        v2,
                        r.vals[1],
                    );
                    assert_bits_exact(
                        &format!("row {} {} spline slope", r.idx, r.kind),
                        s2,
                        r.vals[2],
                    );
                    consumed.insert(r.idx);
                }
                "ATM_LIB_TG" => {
                    let (l, rad, m, cgrav) =
                        (r.vals[0], r.vals[1], r.vals[2], r.vals[3]);
                    let (teff, g) = eval_teff_g(l, rad, m, cgrav);
                    assert_bits_exact(
                        &format!("row {} eval_teff_g teff", r.idx),
                        teff,
                        r.vals[4],
                    );
                    assert_bits_exact(
                        &format!("row {} eval_teff_g g", r.idx),
                        g,
                        r.vals[5],
                    );
                    let teff_lib = atm_teff(l, rad);
                    assert_bits_exact(
                        &format!("row {} atm_teff", r.idx),
                        teff_lib,
                        r.vals[6],
                    );
                    let l_out = atm_l(teff_lib, rad);
                    assert_bits_exact(
                        &format!("row {} atm_l", r.idx),
                        l_out,
                        r.vals[7],
                    );
                    let tau_bb = if r.k1 > 3 { 0.0 } else { 2.0 / 3.0 };
                    let teff_bb = if r.k1 > 3 { l } else { teff.max(1.0) };
                    let t_bb = atm_black_body_t(tau_bb, teff_bb);
                    assert_bits_exact(
                        &format!("row {} atm_black_body_t", r.idx),
                        t_bb,
                        r.vals[8],
                    );
                    consumed.insert(r.idx);
                }
                "PACZ_GRADR" => {
                    let got = eval_paczynski_gradr(
                        r.vals[0], r.vals[1], r.vals[2], r.vals[3], r.vals[4],
                        r.vals[5], r.vals[6], r.vals[7], r.vals[8],
                    );
                    assert_bits_exact(
                        &format!("row {} eval_paczynski_gradr", r.idx),
                        got,
                        r.vals[9],
                    );
                    consumed.insert(r.idx);
                }
                _ => {}
            }
        }

        // 3. AtmTables::builtin() metadata/splines + get_table_values + atm_table
        let mut guarded_1410_rows: usize = 0;
        for r in &rows {
            match r.kind.as_str() {
                "TBL_BASE" => {
                    let tb = get_table_base(r.k1).expect("get_table_base");
                    assert_bits_exact(
                        &format!("row {} TBL_BASE {}", r.idx, r.id),
                        tb,
                        r.vals[0],
                    );
                    consumed.insert(r.idx);
                }
                "TBL_DIMS" => {
                    let ai = table_by_id(&tables, r.k1);
                    assert_eq!(ai.nz, to_usize(r.k2));
                    assert_eq!(ai.nt, to_usize(r.k3));
                    assert_eq!(ai.ng, to_usize(r.ierr));
                    consumed.insert(r.idx);
                }
                "TBL_ZMETA" => {
                    let ai = table_by_id(&tables, r.k1);
                    let iz = idx0(r.k2);
                    assert_bits_exact(
                        &format!("row {} TBL_ZMETA logZ", r.idx),
                        ai.log_z[iz],
                        r.vals[0],
                    );
                    assert_bits_exact(
                        &format!("row {} TBL_ZMETA alphaFe", r.idx),
                        ai.alpha_fe[iz],
                        r.vals[1],
                    );
                    consumed.insert(r.idx);
                }
                "TBL_GLOG" => {
                    let ai = table_by_id(&tables, r.k1);
                    let ig = idx0(r.k2);
                    assert_bits_exact(
                        &format!("row {} TBL_GLOG logg", r.idx),
                        ai.logg_array[ig],
                        r.vals[0],
                    );
                    assert_bits_exact(
                        &format!("row {} TBL_GLOG Teff_bound", r.idx),
                        ai.teff_bound[ig],
                        r.vals[1],
                    );
                    consumed.insert(r.idx);
                }
                "TBL_TEFF" => {
                    let ai = table_by_id(&tables, r.k1);
                    let it = idx0(r.k2);
                    assert_bits_exact(
                        &format!("row {} TBL_TEFF", r.idx),
                        ai.teff_array[it],
                        r.vals[0],
                    );
                    consumed.insert(r.idx);
                }
                "TBL_SPLINE" => {
                    let ai = table_by_id(&tables, r.k1);
                    let iz = idx0(r.k2);
                    let ig = idx0(r.k3 / 1000);
                    let it = idx0(r.k3 % 1000);
                    let pt = ig * ai.nt + it;
                    for c in 0..4 {
                        assert_bits_exact(
                            &format!("row {} TBL_SPLINE Pgas c={c}", r.idx),
                            ai.pgas_splines[iz][pt][c],
                            r.vals[c],
                        );
                    }
                    if r.k1 != ATM_TABLE_PHOTOSPHERE {
                        for c in 0..4 {
                            assert_bits_exact(
                                &format!("row {} TBL_SPLINE T c={c}", r.idx),
                                ai.temp_splines[iz][pt][c],
                                r.vals[4 + c],
                            );
                        }
                    }
                    consumed.insert(r.idx);
                }
                "GTV_ZWIN" | "GTV_ALL" | "GTV_EDGE" => {
                    let tid = if r.kind == "GTV_ZWIN" {
                        ATM_TABLE_PHOTOSPHERE
                    } else if r.kind == "GTV_EDGE" {
                        ATM_TABLE_TAU_100
                    } else {
                        r.k1
                    };
                    if table_lookup_hits_unset_hint(tid, r.vals[1], r.vals[2]) {
                        let err = get_table_values(
                            tid, r.vals[0], r.vals[1], r.vals[2],
                        )
                        .expect_err("expected #1410 interior-knot UB error");
                        assert!(
                            err.to_string()
                                .contains("undefined upstream behaviour"),
                            "row {} unexpected #1410 error: {err}",
                            r.idx
                        );
                        guarded_1410_rows += 1;
                    } else {
                        let (pg, dpg_t, dpg_g, t, dt_t, dt_g) =
                            get_table_values(
                                tid, r.vals[0], r.vals[1], r.vals[2],
                            )
                            .expect("get_table_values");
                        assert_bits_exact(
                            &format!("row {} GTV pg", r.idx),
                            pg,
                            r.vals[3],
                        );
                        assert_bits_exact(
                            &format!("row {} GTV dpg_t", r.idx),
                            dpg_t,
                            r.vals[4],
                        );
                        assert_bits_exact(
                            &format!("row {} GTV dpg_g", r.idx),
                            dpg_g,
                            r.vals[5],
                        );
                        assert_bits_exact(
                            &format!("row {} GTV t", r.idx),
                            t,
                            r.vals[6],
                        );
                        assert_bits_exact(
                            &format!("row {} GTV dt_t", r.idx),
                            dt_t,
                            r.vals[7],
                        );
                        assert_bits_exact(
                            &format!("row {} GTV dt_g", r.idx),
                            dt_g,
                            r.vals[8],
                        );
                    }
                    consumed.insert(r.idx);
                }
                "GTV_BAD_ID" => {
                    assert!(get_table_values(r.k1, 0.02, 4.0, 5500.0).is_err());
                    consumed.insert(r.idx);
                }
                "ALFA_BETA" => {
                    let (alfa, beta) = get_table_alfa_beta(
                        r.vals[0],
                        r.vals[3],
                        r.vals[1],
                        r.vals[2],
                        spyres_const::STANDARD_CGRAV,
                        ATM_TABLE_PHOTOSPHERE,
                    )
                    .expect("get_table_alfa_beta");
                    assert_bits_exact(
                        &format!("row {} ALFA", r.idx),
                        alfa,
                        r.vals[4],
                    );
                    assert_bits_exact(
                        &format!("row {} BETA", r.idx),
                        beta,
                        r.vals[5],
                    );
                    consumed.insert(r.idx);
                }
                "ALFA_ERR" => {
                    assert!(get_table_alfa_beta(
                        0.0,
                        5772.0,
                        spyres_const::RSUN,
                        spyres_const::MSUN,
                        spyres_const::STANDARD_CGRAV,
                        ATM_TABLE_PHOTOSPHERE,
                    )
                    .is_err());
                    consumed.insert(r.idx);
                }
                "EVAL_TBL" | "EVAL_TBL_ALL" => {
                    let tid = if r.kind == "EVAL_TBL" {
                        ATM_TABLE_PHOTOSPHERE
                    } else {
                        r.k1
                    };
                    let skip = r.kind == "EVAL_TBL" && r.k2 == 2;
                    if eval_table_hits_unset_hint(
                        r.vals[0],
                        r.vals[1],
                        r.vals[2],
                        spyres_const::STANDARD_CGRAV,
                        tid,
                        r.vals[3],
                    ) {
                        let err = eval_table(
                            r.vals[0],
                            r.vals[1],
                            r.vals[2],
                            spyres_const::STANDARD_CGRAV,
                            tid,
                            0.02,
                            skip,
                            r.vals[3],
                        )
                        .expect_err("expected #1410 interior-knot UB error");
                        assert!(
                            err.to_string()
                                .contains("undefined upstream behaviour"),
                            "row {} unexpected #1410 error: {err}",
                            r.idx
                        );
                        guarded_1410_rows += 1;
                    } else {
                        let out = eval_table(
                            r.vals[0],
                            r.vals[1],
                            r.vals[2],
                            spyres_const::STANDARD_CGRAV,
                            tid,
                            0.02,
                            skip,
                            r.vals[3],
                        )
                        .expect("eval_table");
                        assert_bits_exact(
                            &format!("row {} EVAL_TBL ln_t", r.idx),
                            out.ln_t,
                            r.vals[4],
                        );
                        assert_bits_exact(
                            &format!("row {} EVAL_TBL dln_t_dl", r.idx),
                            out.dln_t_dl,
                            r.vals[5],
                        );
                        assert_bits_exact(
                            &format!("row {} EVAL_TBL dln_t_dln_r", r.idx),
                            out.dln_t_dln_r,
                            r.vals[6],
                        );
                        assert_bits_exact(
                            &format!("row {} EVAL_TBL dln_t_dln_m", r.idx),
                            out.dln_t_dln_m,
                            r.vals[7],
                        );
                        assert_bits_exact(
                            &format!("row {} EVAL_TBL dln_t_dln_kap", r.idx),
                            out.dln_t_dln_kap,
                            r.vals[8],
                        );
                        assert_bits_exact(
                            &format!("row {} EVAL_TBL ln_p", r.idx),
                            out.ln_p,
                            r.vals[9],
                        );
                        assert_bits_exact(
                            &format!("row {} EVAL_TBL dln_p_dl", r.idx),
                            out.dln_p_dl,
                            r.vals[10],
                        );
                        assert_bits_exact(
                            &format!("row {} EVAL_TBL dln_p_dln_r", r.idx),
                            out.dln_p_dln_r,
                            r.vals[11],
                        );
                        assert_bits_exact(
                            &format!("row {} EVAL_TBL dln_p_dln_m", r.idx),
                            out.dln_p_dln_m,
                            r.vals[12],
                        );
                        assert_bits_exact(
                            &format!("row {} EVAL_TBL dln_p_dln_kap", r.idx),
                            out.dln_p_dln_kap,
                            r.vals[13],
                        );
                    }
                    consumed.insert(r.idx);
                }
                "EVAL_TBL_ERR" => {
                    assert!(eval_table(
                        spyres_const::LSUN,
                        -1.0,
                        spyres_const::MSUN,
                        spyres_const::STANDARD_CGRAV,
                        ATM_TABLE_PHOTOSPHERE,
                        0.02,
                        true,
                        5772.0,
                    )
                    .is_err());
                    consumed.insert(r.idx);
                }
                _ => {}
            }
        }
        assert!(
            guarded_1410_rows > 0,
            "expected at least one #1410 interior-knot row"
        );

        // 4. T(tau) uniform eval + build (including npts > 100 realloc & solout stop)
        let mut i = 0;
        while i < rows.len() {
            if rows[i].kind == "UNIF_EVAL_1" {
                let r1 = &rows[i];
                let r2 = &rows[i + 1];
                assert_eq!(r2.kind, "UNIF_EVAL_2");
                let skip = r1.k2 == 2;
                let max_iters = if r1.k2 == 1 { 0 } else { 50 };
                // Fortran loop k2=1 used kap_guess=0.35 and emitted kap_out in r1.vals[5].
                let mut cb = CallbackState::new();
                let mut eos = |ln_p: f64, ln_t: f64| cb.eos.eval(ln_p, ln_t);
                let mut kap_cb =
                    |ln_rho: f64, ln_t: f64, e: &AtmEosCallbackResult| {
                        cb.kap.eval(ln_rho, ln_t, e)
                    };
                let kap_guess = 0.35;
                let res = eval_t_tau_uniform(
                    r1.vals[0],
                    r1.vals[1],
                    r1.vals[2],
                    r1.vals[3],
                    spyres_const::STANDARD_CGRAV,
                    kap_guess,
                    r1.vals[4],
                    r1.k1,
                    &mut eos,
                    &mut kap_cb,
                    1.0e-6,
                    max_iters,
                    skip,
                    r1.vals[6],
                )
                .expect("eval_t_tau_uniform");
                assert_bits_exact(
                    &format!("row {} UNIF_EVAL kap", r1.idx),
                    res.kap,
                    r1.vals[5],
                );
                assert_bits_exact(
                    &format!("row {} UNIF_EVAL ln_t", r1.idx),
                    res.ln_t,
                    r1.vals[7],
                );
                assert_bits_exact(
                    &format!("row {} UNIF_EVAL dln_t_dl", r1.idx),
                    res.dln_t_dl,
                    r1.vals[8],
                );
                assert_bits_exact(
                    &format!("row {} UNIF_EVAL dln_t_dln_r", r1.idx),
                    res.dln_t_dln_r,
                    r1.vals[9],
                );
                assert_bits_exact(
                    &format!("row {} UNIF_EVAL dln_t_dln_m", r1.idx),
                    res.dln_t_dln_m,
                    r1.vals[10],
                );
                assert_bits_exact(
                    &format!("row {} UNIF_EVAL dln_t_dln_kap", r1.idx),
                    res.dln_t_dln_kap,
                    r1.vals[11],
                );
                assert_bits_exact(
                    &format!("row {} UNIF_EVAL ln_p", r1.idx),
                    res.ln_p,
                    r1.vals[12],
                );
                assert_bits_exact(
                    &format!("row {} UNIF_EVAL dln_p_dl", r1.idx),
                    res.dln_p_dl,
                    r1.vals[13],
                );
                assert_bits_exact(
                    &format!("row {} UNIF_EVAL dln_p_dln_r", r1.idx),
                    res.dln_p_dln_r,
                    r1.vals[14],
                );
                assert_bits_exact(
                    &format!("row {} UNIF_EVAL dln_p_dln_m", r2.idx),
                    res.dln_p_dln_m,
                    r2.vals[0],
                );
                assert_bits_exact(
                    &format!("row {} UNIF_EVAL dln_p_dln_kap", r2.idx),
                    res.dln_p_dln_kap,
                    r2.vals[1],
                );
                consumed.insert(r1.idx);
                consumed.insert(r2.idx);

                let hdr = &rows[i + 2];
                assert_eq!(hdr.kind, "UNIF_BUILD_HDR");
                let mut cb_b = CallbackState::new();
                let mut eos_b =
                    |ln_p: f64, ln_t: f64| cb_b.eos.eval(ln_p, ln_t);
                let mut kap_build_cb =
                    |ln_rho: f64, ln_t: f64, e: &AtmEosCallbackResult| {
                        cb_b.kap.eval(ln_rho, ln_t, e)
                    };
                let dlogtau = if r1.k2 == 1 { 0.1 } else { 0.02 };
                let prof = if r1.k1 == 1 && r1.k2 == 2 {
                    build_t_tau_uniform_with_kap(
                        r1.vals[0],
                        r1.vals[1],
                        r1.vals[2],
                        r1.vals[6],
                        r1.vals[3],
                        spyres_const::STANDARD_CGRAV,
                        res.kap,
                        r1.vals[4],
                        1.0e-4,
                        r1.k1,
                        &mut eos_b,
                        &mut kap_build_cb,
                        1.0e-5,
                        dlogtau,
                    )
                } else {
                    build_t_tau_uniform(
                        r1.vals[0],
                        r1.vals[1],
                        r1.vals[2],
                        r1.vals[6],
                        r1.vals[3],
                        spyres_const::STANDARD_CGRAV,
                        res.kap,
                        r1.vals[4],
                        1.0e-4,
                        r1.k1,
                        &mut eos_b,
                        1.0e-5,
                        dlogtau,
                    )
                }
                .expect("build_t_tau_uniform");
                assert_eq!(prof.points.len(), to_usize(hdr.k3));
                consumed.insert(hdr.idx);
                let mut j = i + 3;
                while j < rows.len() && rows[j].kind == "UNIF_BUILD_PT" {
                    let pt = &rows[j];
                    let row_idx = idx0(pt.k3);
                    for col in 0..NUM_RESULTS_FOR_BUILD_ATM {
                        assert_bits_exact(
                            &format!(
                                "row {} UNIF_BUILD_PT k={} col={}",
                                pt.idx, pt.k3, col
                            ),
                            prof.points[row_idx][col],
                            pt.vals[col],
                        );
                    }
                    consumed.insert(pt.idx);
                    j += 1;
                }
                i = j;
                continue;
            }
            i += 1;
        }

        for r in &rows {
            match r.kind.as_str() {
                "UNIF_BUILD_ERR" => {
                    let mut cb = CallbackState::new();
                    match r.k1 {
                        1 => cb.eos.eos_ln_p_floor = 7.5,
                        2 => cb.eos.eos_fail_countdown = 1,
                        3 => cb.eos.eos_fail_countdown = 7,
                        other => panic!("unexpected UNIF_BUILD_ERR {other}"),
                    }
                    let mut eos =
                        |ln_p: f64, ln_t: f64| cb.eos.eval(ln_p, ln_t);
                    let got = build_t_tau_uniform(
                        2.0 / 3.0,
                        spyres_const::LSUN,
                        spyres_const::RSUN,
                        5772.0,
                        spyres_const::MSUN,
                        spyres_const::STANDARD_CGRAV,
                        0.35,
                        1.0,
                        1.0e-4,
                        1,
                        &mut eos,
                        1.0e-5,
                        0.1,
                    );
                    if r.ierr != 0 {
                        assert!(got.is_err());
                    } else {
                        assert_eq!(got.unwrap().points.len(), to_usize(r.k2));
                    }
                    consumed.insert(r.idx);
                }
                "UNIF_BUILD_EMPTY" => {
                    let mut cb = CallbackState::new();
                    let mut eos =
                        |ln_p: f64, ln_t: f64| cb.eos.eval(ln_p, ln_t);
                    let prof = build_t_tau_uniform(
                        1.0e-4,
                        spyres_const::LSUN,
                        spyres_const::RSUN,
                        5772.0,
                        spyres_const::MSUN,
                        spyres_const::STANDARD_CGRAV,
                        0.35,
                        1.0,
                        1.0e-3,
                        1,
                        &mut eos,
                        1.0e-5,
                        0.1,
                    )
                    .expect("tau_outer > tau_surf");
                    assert_eq!(prof.points.len(), 0);
                    consumed.insert(r.idx);
                }
                "UNIF_EVAL_ERR" => {
                    let mut cb = CallbackState::new();
                    let mut lv = spyres_const::LSUN;
                    let mut rv = spyres_const::RSUN;
                    let mv = spyres_const::MSUN;
                    let mut tv = 2.0 / 3.0;
                    let mut kap_g = 0.35;
                    match r.k1 {
                        1 => lv = 0.0,
                        2 => rv = -1.0,
                        3 => cb.eos.eos_fail_countdown = 1,
                        4 => cb.kap.fail_countdown = 1,
                        5 => kap_g = f64::from_bits(0x7FF8_0000_0000_0000),
                        6 => tv = -1.0,
                        other => panic!("unexpected UNIF_EVAL_ERR {other}"),
                    }
                    let teff = atm_teff(lv.max(1.0), rv.max(1.0));
                    let mut eos =
                        |ln_p: f64, ln_t: f64| cb.eos.eval(ln_p, ln_t);
                    let mut kap_cb =
                        |ln_rho: f64, ln_t: f64, e: &AtmEosCallbackResult| {
                            cb.kap.eval(ln_rho, ln_t, e)
                        };
                    assert!(eval_t_tau_uniform(
                        tv,
                        lv,
                        rv,
                        mv,
                        spyres_const::STANDARD_CGRAV,
                        kap_g,
                        1.0,
                        1,
                        &mut eos,
                        &mut kap_cb,
                        1.0e-6,
                        20,
                        true,
                        teff,
                    )
                    .is_err());
                    consumed.insert(r.idx);
                }
                _ => {}
            }
        }

        // 5. T(tau) varying eval + build (all 4 relations, retries, npts > 100 realloc, solout stop)
        let mut i = 0;
        while i < rows.len() {
            if rows[i].kind == "VAR_EVAL" {
                let r1 = &rows[i];
                let skip = r1.k2 == 2;
                let mut cb = CallbackState::new();
                let mut eos = |ln_p: f64, ln_t: f64| cb.eos.eval(ln_p, ln_t);
                let mut kap_cb =
                    |ln_rho: f64, ln_t: f64, e: &AtmEosCallbackResult| {
                        cb.kap.eval(ln_rho, ln_t, e)
                    };
                let res = eval_t_tau_varying(
                    r1.vals[0],
                    r1.vals[1],
                    r1.vals[2],
                    r1.vals[3],
                    spyres_const::STANDARD_CGRAV,
                    r1.k1,
                    &mut eos,
                    &mut kap_cb,
                    1.0e-5,
                    500,
                    skip,
                    r1.vals[4],
                )
                .expect("eval_t_tau_varying");
                assert_bits_exact(
                    &format!("row {} VAR_EVAL ln_t", r1.idx),
                    res.ln_t,
                    r1.vals[5],
                );
                assert_bits_exact(
                    &format!("row {} VAR_EVAL dln_t_dl", r1.idx),
                    res.dln_t_dl,
                    r1.vals[6],
                );
                assert_bits_exact(
                    &format!("row {} VAR_EVAL dln_t_dln_r", r1.idx),
                    res.dln_t_dln_r,
                    r1.vals[7],
                );
                assert_bits_exact(
                    &format!("row {} VAR_EVAL dln_t_dln_m", r1.idx),
                    res.dln_t_dln_m,
                    r1.vals[8],
                );
                assert_bits_exact(
                    &format!("row {} VAR_EVAL dln_t_dln_kap", r1.idx),
                    res.dln_t_dln_kap,
                    r1.vals[9],
                );
                assert_bits_exact(
                    &format!("row {} VAR_EVAL ln_p", r1.idx),
                    res.ln_p,
                    r1.vals[10],
                );
                assert_bits_exact(
                    &format!("row {} VAR_EVAL dln_p_dl", r1.idx),
                    res.dln_p_dl,
                    r1.vals[11],
                );
                assert_bits_exact(
                    &format!("row {} VAR_EVAL dln_p_dln_r", r1.idx),
                    res.dln_p_dln_r,
                    r1.vals[12],
                );
                assert_bits_exact(
                    &format!("row {} VAR_EVAL dln_p_dln_m", r1.idx),
                    res.dln_p_dln_m,
                    r1.vals[13],
                );
                assert_bits_exact(
                    &format!("row {} VAR_EVAL dln_p_dln_kap", r1.idx),
                    res.dln_p_dln_kap,
                    r1.vals[14],
                );
                consumed.insert(r1.idx);

                let hdr = &rows[i + 1];
                assert_eq!(hdr.kind, "VAR_BUILD_HDR");
                let mut cb_b = CallbackState::new();
                let mut eos_b =
                    |ln_p: f64, ln_t: f64| cb_b.eos.eval(ln_p, ln_t);
                let mut kap_build_cb =
                    |ln_rho: f64, ln_t: f64, e: &AtmEosCallbackResult| {
                        cb_b.kap.eval(ln_rho, ln_t, e)
                    };
                let dlogtau = if r1.k2 == 1 { 0.1 } else { 0.02 };
                let prof = build_t_tau_varying(
                    r1.vals[0],
                    r1.vals[1],
                    r1.vals[2],
                    r1.vals[4],
                    r1.vals[3],
                    spyres_const::STANDARD_CGRAV,
                    res.ln_p,
                    1.0e-4,
                    r1.k1,
                    &mut eos_b,
                    &mut kap_build_cb,
                    1.0e-5,
                    dlogtau,
                )
                .expect("build_t_tau_varying");
                assert_eq!(prof.points.len(), to_usize(hdr.k3));
                consumed.insert(hdr.idx);
                let mut j = i + 2;
                while j < rows.len() && rows[j].kind == "VAR_BUILD_PT" {
                    let pt = &rows[j];
                    let row_idx = idx0(pt.k3);
                    for col in 0..NUM_RESULTS_FOR_BUILD_ATM {
                        assert_bits_exact(
                            &format!(
                                "row {} VAR_BUILD_PT k={} col={}",
                                pt.idx, pt.k3, col
                            ),
                            prof.points[row_idx][col],
                            pt.vals[col],
                        );
                    }
                    consumed.insert(pt.idx);
                    j += 1;
                }
                i = j;
                continue;
            }
            i += 1;
        }

        for r in &rows {
            match r.kind.as_str() {
                "VAR_EVAL_RETRY" => {
                    let mut cb = CallbackState::new();
                    let mut lv = spyres_const::LSUN;
                    let rv = spyres_const::RSUN;
                    let mv = spyres_const::MSUN;
                    let mut msteps = 500;
                    match r.k1 {
                        1 => cb.eos.eos_ln_p_floor = 3.0,
                        2 => cb.eos.eos_ln_p_floor = 3.6,
                        3 => cb.eos.eos_ln_p_floor = 6.5,
                        4 => lv = -1.0,
                        5 => cb.kap.fail_countdown = 1,
                        6 => msteps = 1,
                        other => panic!("unexpected VAR_EVAL_RETRY {other}"),
                    }
                    let teff = atm_teff(lv.max(1.0), rv);
                    let mut eos =
                        |ln_p: f64, ln_t: f64| cb.eos.eval(ln_p, ln_t);
                    let mut kap_cb =
                        |ln_rho: f64, ln_t: f64, e: &AtmEosCallbackResult| {
                            cb.kap.eval(ln_rho, ln_t, e)
                        };
                    let got = eval_t_tau_varying(
                        2.0 / 3.0,
                        lv,
                        rv,
                        mv,
                        spyres_const::STANDARD_CGRAV,
                        1,
                        &mut eos,
                        &mut kap_cb,
                        1.0e-5,
                        msteps,
                        true,
                        teff,
                    );
                    if r.ierr == 0 {
                        let res = got.expect("VAR_EVAL_RETRY Ok");
                        assert_bits_exact(
                            &format!("row {} VAR_RETRY ln_t", r.idx),
                            res.ln_t,
                            r.vals[0],
                        );
                        assert_bits_exact(
                            &format!("row {} VAR_RETRY ln_p", r.idx),
                            res.ln_p,
                            r.vals[1],
                        );
                    } else {
                        assert!(got.is_err());
                    }
                    consumed.insert(r.idx);
                }
                "VAR_BUILD_ERR" => {
                    let mut cb = CallbackState::new();
                    let mut lv = spyres_const::LSUN;
                    match r.k1 {
                        1 => cb.eos.eos_ln_p_floor = 7.5,
                        2 => lv = 0.0,
                        3 => cb.kap.fail_countdown = 7,
                        4 => cb.kap.fail_countdown = 1,
                        other => panic!("unexpected VAR_BUILD_ERR {other}"),
                    }
                    let mut eos =
                        |ln_p: f64, ln_t: f64| cb.eos.eval(ln_p, ln_t);
                    let mut kap_cb =
                        |ln_rho: f64, ln_t: f64, e: &AtmEosCallbackResult| {
                            cb.kap.eval(ln_rho, ln_t, e)
                        };
                    let got = build_t_tau_varying(
                        2.0 / 3.0,
                        lv,
                        spyres_const::RSUN,
                        5772.0,
                        spyres_const::MSUN,
                        spyres_const::STANDARD_CGRAV,
                        9.469,
                        1.0e-4,
                        1,
                        &mut eos,
                        &mut kap_cb,
                        1.0e-5,
                        0.1,
                    );
                    if r.ierr != 0 {
                        assert!(got.is_err());
                    } else {
                        assert_eq!(got.unwrap().points.len(), to_usize(r.k2));
                    }
                    consumed.insert(r.idx);
                }
                "VAR_BUILD_EMPTY" => {
                    let mut cb = CallbackState::new();
                    let mut eos =
                        |ln_p: f64, ln_t: f64| cb.eos.eval(ln_p, ln_t);
                    let mut kap_cb =
                        |ln_rho: f64, ln_t: f64, e: &AtmEosCallbackResult| {
                            cb.kap.eval(ln_rho, ln_t, e)
                        };
                    let prof = build_t_tau_varying(
                        1.0e-4,
                        spyres_const::LSUN,
                        spyres_const::RSUN,
                        5772.0,
                        spyres_const::MSUN,
                        spyres_const::STANDARD_CGRAV,
                        9.469,
                        1.0e-3,
                        1,
                        &mut eos,
                        &mut kap_cb,
                        1.0e-5,
                        0.1,
                    )
                    .expect("tau_outer > tau_surf");
                    assert_eq!(prof.points.len(), 0);
                    consumed.insert(r.idx);
                }
                "IRRAD" => {
                    let mut cb = CallbackState::new();
                    let mut miters = 100;
                    let skip = r.k1 == 2;
                    match r.k1 {
                        5 => cb.kap.fail_countdown = 1,
                        6 => {
                            cb.kap.slow_mode = true;
                            miters = 1;
                        }
                        7 => miters = 10,
                        _ => {}
                    }
                    let mut eos =
                        |ln_p: f64, ln_t: f64| cb.eos.eval(ln_p, ln_t);
                    let mut kap_cb =
                        |ln_rho: f64, ln_t: f64, e: &AtmEosCallbackResult| {
                            cb.kap.eval(ln_rho, ln_t, e)
                        };
                    let got = eval_irradiated(
                        r.vals[0],
                        r.vals[1],
                        r.vals[2],
                        spyres_const::STANDARD_CGRAV,
                        r.vals[3],
                        r.vals[4],
                        0.02,
                        r.vals[5],
                        r.vals[6],
                        &mut eos,
                        &mut kap_cb,
                        1.0e-7,
                        miters,
                        skip,
                    );
                    if r.ierr == 0 {
                        let res = got.expect("IRRAD Ok");
                        assert_bits_exact(
                            &format!("row {} IRRAD kap", r.idx),
                            res.kap,
                            r.vals[7],
                        );
                        assert_bits_exact(
                            &format!("row {} IRRAD tau", r.idx),
                            res.tau,
                            r.vals[8],
                        );
                        assert_bits_exact(
                            &format!("row {} IRRAD ln_t", r.idx),
                            res.ln_t,
                            r.vals[10],
                        );
                        assert_bits_exact(
                            &format!("row {} IRRAD dln_t_dl", r.idx),
                            res.dln_t_dl,
                            r.vals[11],
                        );
                        assert_bits_exact(
                            &format!("row {} IRRAD dln_t_dln_r", r.idx),
                            res.dln_t_dln_r,
                            r.vals[12],
                        );
                        assert_bits_exact(
                            &format!("row {} IRRAD dln_t_dln_m", r.idx),
                            res.dln_t_dln_m,
                            r.vals[13],
                        );
                        assert_bits_exact(
                            &format!("row {} IRRAD dln_t_dln_kap", r.idx),
                            res.dln_t_dln_kap,
                            r.vals[14],
                        );
                    } else {
                        assert!(got.is_err());
                    }
                    consumed.insert(r.idx);
                }
                _ => {}
            }
        }

        // 6. Synthetic ASCII table_atm_init, load_table_summary & load_atm_table parity (MESA_DIR unset)
        let dir = TempDirGuard::create("spyres_atm_r2_synth");
        let adir = dir.path.join("atm_data");
        fs::create_dir_all(&adir).expect("mkdir atm_data");
        write_synth_tbl(
            &adir.join("s_photo_m20.tbl"),
            "-2.00",
            [2, 3, 4, 4],
            false,
            1.0,
        );
        write_synth_tbl(
            &adir.join("s_photo_p00.tbl"),
            " 0.00",
            [3, 4, 4, 4],
            false,
            1.2,
        );
        write_synth_tbl(
            &adir.join("s_tau100.tbl"),
            " 0.00",
            [4, 4, 4, 4],
            true,
            2.0,
        );
        write_synth_tbl(
            &adir.join("s_tau10.tbl"),
            " 0.00",
            [4, 4, 4, 4],
            true,
            1.5,
        );
        write_synth_tbl(
            &adir.join("s_tau1.tbl"),
            " 0.00",
            [4, 4, 4, 4],
            true,
            1.1,
        );
        write_synth_tbl(
            &adir.join("s_tau1m1.tbl"),
            " 0.00",
            [4, 4, 4, 4],
            true,
            0.8,
        );
        write_synth_tbl(
            &adir.join("s_wd25.tbl"),
            " 0.00",
            [4, 4, 4, 4],
            true,
            5.0,
        );
        write_synth_tbl(
            &adir.join("s_dbwd25.tbl"),
            " 0.00",
            [4, 4, 4, 4],
            true,
            6.0,
        );
        write_synth_summary(
            &adir.join("table_summary.txt"),
            &[
                ("s_photo_m20.tbl", "-2.00", [2, 3, 4, 4]),
                ("s_photo_p00.tbl", " 0.00", [3, 4, 4, 4]),
            ],
        );
        write_synth_summary(
            &adir.join("table100_summary.txt"),
            &[("s_tau100.tbl", " 0.00", [4, 4, 4, 4])],
        );
        write_synth_summary(
            &adir.join("table10_summary.txt"),
            &[("s_tau10.tbl", " 0.00", [4, 4, 4, 4])],
        );
        write_synth_summary(
            &adir.join("table1_summary.txt"),
            &[("s_tau1.tbl", " 0.00", [4, 4, 4, 4])],
        );
        write_synth_summary(
            &adir.join("table1m1_summary.txt"),
            &[("s_tau1m1.tbl", " 0.00", [4, 4, 4, 4])],
        );
        write_synth_summary(
            &adir.join("table_wd_25_summary.txt"),
            &[("s_wd25.tbl", " 0.00", [4, 4, 4, 4])],
        );
        write_synth_summary(
            &adir.join("table_db_wd_25_summary.txt"),
            &[("s_dbwd25.tbl", " 0.00", [4, 4, 4, 4])],
        );

        let mut init_sets =
            table_atm_init(&adir, false).expect("table_atm_init synth");
        assert_eq!(init_sets.len(), 7);
        let s_photo_direct = load_table_summary(
            &adir,
            ATM_TABLE_PHOTOSPHERE,
            "table_summary.txt",
        )
        .expect("load_table_summary photo");
        assert_eq!(s_photo_direct.nz, init_sets[0].0.nz);
        assert_bits_exact(
            "load_table_summary == table_atm_init teff_bound[0]",
            s_photo_direct.teff_bound[0],
            init_sets[0].0.teff_bound[0],
        );

        // Photosphere is index 0 (or find by id)
        let (sum_photo, info_photo) = {
            let pos = init_sets
                .iter()
                .position(|(s, _)| s.id == ATM_TABLE_PHOTOSPHERE)
                .unwrap();
            let (s, i) = &mut init_sets[pos];
            load_atm_table(&adir, s, 0, i).expect("load_atm_table photo z0");
            load_atm_table(&adir, s, 1, i).expect("load_atm_table photo z1");
            (s.clone(), i.clone())
        };
        let info_100 = {
            let pos = init_sets
                .iter()
                .position(|(s, _)| s.id == ATM_TABLE_TAU_100)
                .unwrap();
            let (s, i) = &mut init_sets[pos];
            load_atm_table(&adir, s, 0, i).expect("load_atm_table tau100");
            i.clone()
        };

        for r in &rows {
            match r.kind.as_str() {
                "SYNTH_SUM" => {
                    assert_eq!(
                        f64::from(
                            u32::try_from(sum_photo.nz).expect("small nz")
                        ),
                        r.vals[0]
                    );
                    assert_bits_exact(
                        "SYNTH_SUM teff_bound[0]",
                        sum_photo.teff_bound[0],
                        r.vals[1],
                    );
                    assert_bits_exact(
                        "SYNTH_SUM teff_bound[1]",
                        sum_photo.teff_bound[1],
                        r.vals[2],
                    );
                    assert_bits_exact(
                        "SYNTH_SUM log_z[0]",
                        sum_photo.log_z[0],
                        r.vals[3],
                    );
                    consumed.insert(r.idx);
                }
                "SYNTH_GTV" => {
                    let (ai, z, logg, teff) = if r.id == "photo" {
                        (&info_photo, 0.002, 2.5, 4500.0)
                    } else {
                        (&info_100, 0.02, 2.5, 4500.0)
                    };
                    let (pg, dpg_t, dpg_g, t, dt_t, dt_g) =
                        get_table_values_from(ai, z, logg, teff)
                            .expect("get_table_values_from synth");
                    assert_bits_exact(
                        &format!("SYNTH_GTV {} pg", r.id),
                        pg,
                        r.vals[0],
                    );
                    assert_bits_exact(
                        &format!("SYNTH_GTV {} dpg_t", r.id),
                        dpg_t,
                        r.vals[1],
                    );
                    assert_bits_exact(
                        &format!("SYNTH_GTV {} dpg_g", r.id),
                        dpg_g,
                        r.vals[2],
                    );
                    assert_bits_exact(
                        &format!("SYNTH_GTV {} t", r.id),
                        t,
                        r.vals[3],
                    );
                    assert_bits_exact(
                        &format!("SYNTH_GTV {} dt_t", r.id),
                        dt_t,
                        r.vals[4],
                    );
                    assert_bits_exact(
                        &format!("SYNTH_GTV {} dt_g", r.id),
                        dt_g,
                        r.vals[5],
                    );
                    consumed.insert(r.idx);
                }
                "SYNTH_SPL" => {
                    let ai = if r.id == "photo" {
                        &info_photo
                    } else {
                        &info_100
                    };
                    let ig = idx0(r.k2);
                    let it = idx0(r.k3);
                    let pt = ig * ai.nt + it;
                    for c in 0..4 {
                        assert_bits_exact(
                            &format!("SYNTH_SPL {} c={c}", r.id),
                            ai.pgas_splines[0][pt][c],
                            r.vals[c],
                        );
                    }
                    if r.id == "photo" {
                        for c in 0..4 {
                            assert_bits_exact(
                                &format!("SYNTH_SPL photo z1 c={c}"),
                                ai.pgas_splines[1][pt][c],
                                r.vals[4 + c],
                            );
                        }
                    } else {
                        for c in 0..4 {
                            assert_bits_exact(
                                &format!("SYNTH_SPL tau100 T c={c}"),
                                ai.temp_splines[0][pt][c],
                                r.vals[4 + c],
                            );
                        }
                    }
                    consumed.insert(r.idx);
                }
                _ => {}
            }
        }

        assert_eq!(
            consumed.len(),
            rows.len(),
            "unconsumed oracle rows: {} of {}",
            rows.len() - consumed.len(),
            rows.len()
        );
    });
}
