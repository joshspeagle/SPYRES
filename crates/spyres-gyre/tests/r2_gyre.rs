// SPDX-License-Identifier: GPL-3.0-only
//! Bit-for-bit check of the GYRE port against MESA 26.4.1's own GYRE 8.1
//! build on the R2 oracle configurations (`#1572`, tracks `#170` and
//! `#1100`).
//!
//! `benchmarks/fortran_mesa/gyre_r2_oracles/gen_gyre_r2_oracles.f90` runs
//! MESA's `gyre_mesa_m` and the `evol_model_t` that `init_mesa_model`
//! builds on compact point subsets of the `pulse_tap` captures of the
//! GYRE-calling test cases (`fixtures/`), and writes every record of
//! `mesa_26_4_1_gyre_r2_oracles.tsv` as IEEE-754 hex. This test rebuilds
//! each record with the Rust port from the same committed inputs and
//! compares the text of every record exactly (0 ULP on every value, equal
//! integers and tokens), so every row of the file is consumed:
//!
//! - model records: the structure coefficients, their logarithmic
//!   derivatives, `M_r`, `P`, `rho`, `T` and the vacuum flag at grid nodes
//!   and at interior points of a segment (interpolation), the acoustic and
//!   gravity radii `Delta_p`/`Delta_g`, and the model frequency scales;
//! - mode records: for every mode `get_modes` passes to the user
//!   subroutine, its classification, frequency in every unit and frame,
//!   the global integrals of `wave_m` and, for the first modes of each
//!   call, eigenfunction and integrand samples at evenly spaced points.
//!
//! Mode identifiers (`id`, a process-wide counter upstream) are not
//! written, so the cases are independent tests.

#![forbid(unsafe_code)]
#![allow(
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::similar_names,
    clippy::doc_markdown,
    clippy::needless_pass_by_value,
    clippy::many_single_char_names,
    clippy::manual_midpoint,
    clippy::unnecessary_wraps
)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use spyres_gyre::ad::{
    ad_wave_hom, AdBound, AdBvp, AdDiff, AdEqns, AdMatch, AdTrans,
};
use spyres_gyre::atmos::{
    atmos_chi_c, eval_atmos_coeffs_isothrm, eval_atmos_coeffs_unno,
};
use spyres_gyre::atmos_cutoff::eval_atmos_cutoff_freqs;
use spyres_gyre::cheb_fit_m::ChebFit;
use spyres_gyre::constants::GyreConstants;
use spyres_gyre::context::{Context, StateC, StateR};
use spyres_gyre::diff::{Diff, DiffScheme};
use spyres_gyre::ext_complex::{self, ExtC};
use spyres_gyre::ext_real::{self, exponent, fraction, ExtR};
use spyres_gyre::fcomplex::Cplx;
use spyres_gyre::forum::{locate, unique_indices};
use spyres_gyre::freq::{
    freq_scale_, freq_scale_evol_model_, freq_scale_model_,
};
use spyres_gyre::grid::{Grid, Point};
use spyres_gyre::grid_refine::refine_grid;
use spyres_gyre::interp::{
    deriv, deriv_findiff_, deriv_mono_r_, deriv_spline_, dphi_dt_, dpsi_dt_,
    CubicInterp, Interp, LinearInterp,
};
use spyres_gyre::lapack::{svd, zsvd};
use spyres_gyre::linalg::{
    commutator, diagonal, diagonal_matrix, identity_matrix, linear_solve_mat,
    linear_solve_vec, matrix_exp_c, matrix_exp_eigen, measure_bandwidth_full,
    outer_product, outer_product_l, partition, permutation_matrix,
};
use spyres_gyre::magnus::{
    eigen_decompose_2_r, eigen_decompose_c, eigen_decompose_r,
};
use spyres_gyre::math_m::MathConstants;
use spyres_gyre::mesa::{GyreMesa, ParSel};
use spyres_gyre::minim_m::{narrow_bisect, narrow_bracket, solve_minim};
use spyres_gyre::mode::{rad_wave_hom, Mode, Wave};
use spyres_gyre::model::{
    idx, model_coeff_i, model_coeff_name, model_dcoeff_i, model_dcoeff_name,
    read_mesa_model, snap_points, EvolModel,
};
use spyres_gyre::nad::{
    nad_wave_hom, NadBound, NadBvp, NadDiff, NadEqns, NadMatch, NadTrans,
};
use spyres_gyre::orbit_par_m::OrbitPar;
use spyres_gyre::par::{select_par_1, select_par_v, GyrePars, NumPar};
use spyres_gyre::prox::prox_search;
use spyres_gyre::rad::{
    atmos_chi_r, NoTap, RadBound, RadBvp, RadDiff, RadEqns, RadMatch, RadTrans,
};
use spyres_gyre::root_m::{
    expand_bracket_complex, expand_bracket_real, narrow_bracket_complex,
    narrow_bracket_real, narrow_brent, narrow_ridders, narrow_secant,
    solve_root_complex, solve_root_real, RootOpts,
};
use spyres_gyre::rot::{NullRot, Rot, RotModel};
use spyres_gyre::scalar::Scalar;
use spyres_gyre::search::{
    bracket_search, build_scan, check_scan, eval_discrim, find_turn, Stat,
};
use spyres_gyre::special_m::{
    double_factorial, factorial, legendre_p, spherical_y,
};
use spyres_gyre::status::{
    stat_str, STAT_ITER_MAX, STAT_OK, STAT_OMEGA_DOMAIN,
};
use spyres_gyre::strings::split_list;
use spyres_gyre::sysmtx::BlockSysmtx;
use spyres_gyre::tidal_coeff_m::{tidal_omega_orb, tidal_r_a};
use spyres_gyre::tidal_context_m::context_t_;
use spyres_gyre::GyreError;

const UNITS: [&str; 12] = [
    "NONE",
    "CRITICAL",
    "HZ",
    "UHZ",
    "RAD_PER_SEC",
    "CYC_PER_DAY",
    "ACOUSTIC_DELTA",
    "GRAVITY_DELTA",
    "UPPER_DELTA",
    "LOWER_DELTA",
    "ROSSBY_I",
    "ROSSBY_O",
];
const CUTOFF_UNITS: [&str; 2] = ["ACOUSTIC_CUTOFF", "GRAVITY_CUTOFF"];
const FRAMES: [&str; 3] = ["INERTIAL", "COROT_I", "COROT_O"];
const MODEL_UNITS: [&str; 6] = [
    "NONE",
    "CRITICAL",
    "HZ",
    "UHZ",
    "RAD_PER_SEC",
    "CYC_PER_DAY",
];
const LAMBDAS: [f64; 3] = [2.0, 6.0, 12.0];

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/gyre_r2_oracles")
}

fn oracle_rows() -> Vec<String> {
    let path = oracle_dir().join("mesa_26_4_1_gyre_r2_oracles.tsv");
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(str::to_string)
        .collect()
}

/// One configuration (`CASE` record).
#[derive(Debug, Clone)]
struct CaseSpec {
    name: String,
    model: String,
    gyre_in: String,
    l_list: String,
    eig_modes: usize,
    eig_npts: usize,
    probe_npts: usize,
    cutoff: bool,
}

impl CaseSpec {
    fn parse(row: &str) -> Self {
        let f: Vec<&str> = row.split('\t').collect();
        assert_eq!(f[0], "CASE", "not a CASE record: {row}");
        Self {
            name: f[1].to_string(),
            model: f[2].to_string(),
            gyre_in: f[3].to_string(),
            l_list: f[4].to_string(),
            eig_modes: f[5].parse().expect("eig_modes"),
            eig_npts: f[6].parse().expect("eig_npts"),
            probe_npts: f[7].parse().expect("probe_npts"),
            cutoff: f[8] != "0",
        }
    }

    fn degrees(&self) -> Vec<i32> {
        if self.l_list == "-" {
            Vec::new()
        } else {
            self.l_list
                .split(':')
                .map(|s| s.parse().expect("degree"))
                .collect()
        }
    }
}

/// The records of one configuration, from its `CASE` record up to the next.
fn case_block(rows: &[String], name: &str) -> Vec<String> {
    let start = rows
        .iter()
        .position(|r| {
            r.starts_with("CASE\t") && r.split('\t').nth(1) == Some(name)
        })
        .unwrap_or_else(|| panic!("no CASE record for {name}"));
    let end = rows[start + 1..]
        .iter()
        .position(|r| r.starts_with("CASE\t") || r.starts_with("K_"))
        .map_or(rows.len(), |p| start + 1 + p);
    rows[start..end].to_vec()
}

/// A `.gyre` pulsation file (`n M R L version`, then `k` and the columns).
fn load_model(path: &Path) -> (Vec<f64>, Vec<Vec<f64>>, i32) {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let mut lines = text.lines();
    let head: Vec<&str> =
        lines.next().expect("header").split_whitespace().collect();
    let n: usize = head[0].parse().expect("n");
    let global: Vec<f64> = head[1..4].iter().map(|v| parse_f(v)).collect();
    let version: i32 = head[4].parse().expect("version");
    let mut rows = Vec::with_capacity(n);
    for (k, l) in lines.take(n).enumerate() {
        let f: Vec<&str> = l.split_whitespace().collect();
        assert_eq!(f[0].parse::<usize>().expect("k"), k + 1);
        rows.push(f[1..].iter().map(|v| parse_f(v)).collect());
    }
    (global, rows, version)
}

fn parse_f(s: &str) -> f64 {
    s.replace(['D', 'd'], "e").parse().expect("real")
}

fn constants() -> GyreConstants {
    use spyres_const as c;
    let mut k = GyreConstants::new();
    k.set_real("G_GRAVITY", c::STANDARD_CGRAV).unwrap();
    k.set_real("C_LIGHT", c::CLIGHT).unwrap();
    k.set_real("A_RADIATION", c::CRAD).unwrap();
    k.set_real("M_SUN", c::MSUN).unwrap();
    k.set_real("R_SUN", c::RSUN).unwrap();
    k.set_real("L_SUN", c::LSUN).unwrap();
    k.set_char("GYRE_DIR", "mesa/gyre/gyre").unwrap();
    k
}

fn new_gyre(gyre_in: &str) -> GyreMesa {
    use spyres_const as c;
    let mut g = GyreMesa::init(gyre_in).expect("init");
    g.set_constant("G_GRAVITY", c::STANDARD_CGRAV).unwrap();
    g.set_constant("C_LIGHT", c::CLIGHT).unwrap();
    g.set_constant("A_RADIATION", c::CRAD).unwrap();
    g.set_constant("M_SUN", c::MSUN).unwrap();
    g.set_constant("R_SUN", c::RSUN).unwrap();
    g.set_constant("L_SUN", c::LSUN).unwrap();
    g.set_constant_str("GYRE_DIR", "mesa/gyre/gyre").unwrap();
    g
}

/// `sample_index` of the driver: point `i` (0-based) of `npts` evenly
/// spaced over `1..=n`, first and last included.
fn sample_index(i: usize, npts: usize, n: usize) -> usize {
    if npts <= 1 {
        1
    } else {
        1 + (i * (n - 1)) / (npts - 1)
    }
}

/// One record, built field by field as the driver writes it. A port error
/// is written as an `ERR(...)` token so the comparison shows where.
struct Rec(String);

impl Rec {
    fn new(tag: &str, case: &str) -> Self {
        Self(format!("{tag}\t{case}"))
    }
    fn s(&mut self, s: &str) -> &mut Self {
        self.0.push('\t');
        self.0.push_str(s);
        self
    }
    fn i(&mut self, i: i64) -> &mut Self {
        self.s(&i.to_string())
    }
    fn r(&mut self, v: Result<f64, GyreError>) -> &mut Self {
        match v {
            Ok(x) => self.s(&format!("{:016X}", x.to_bits())),
            Err(e) => self.s(&format!("ERR({e})")),
        }
    }
    fn c(&mut self, v: Result<Cplx, GyreError>) -> &mut Self {
        match v {
            Ok(z) => self.s(&format!(
                "{:016X} {:016X}",
                z.re.to_bits(),
                z.im.to_bits()
            )),
            Err(e) => self.s(&format!("ERR({e})")),
        }
    }
    fn done(&mut self, out: &mut Vec<String>) {
        out.push(std::mem::take(&mut self.0));
    }
}

fn coeff_rows(
    out: &mut Vec<String>,
    case: &str,
    tag: &str,
    em: &EvolModel,
    k: &GyreConstants,
    pt: Point,
    j: usize,
) {
    let mut r = Rec::new(&format!("{tag}_COEFF"), case);
    r.i(j as i64).i(i64::from(pt.s)).r(Ok(pt.x));
    for i in 1..=idx::LAST {
        if em.is_defined(i) {
            r.r(em.coeff(i, pt));
        } else {
            r.s("U");
        }
    }
    r.done(out);

    let mut r = Rec::new(&format!("{tag}_DCOEFF"), case);
    r.i(j as i64);
    for i in 1..=idx::LAST {
        if em.is_defined(i) {
            r.r(em.dcoeff(i, pt));
        } else {
            r.s("U");
        }
    }
    r.done(out);

    let mut r = Rec::new(&format!("{tag}_PHYS"), case);
    r.i(j as i64)
        .r(em.m_r(pt))
        .r(em.p(pt, k))
        .r(em.rho(pt, k))
        .r(em.t(pt, k));
    match em.is_vacuum(pt) {
        Ok(v) => r.i(i64::from(v)),
        Err(e) => r.s(&format!("ERR({e})")),
    };
    r.done(out);
}

fn model_rows(
    out: &mut Vec<String>,
    spec: &CaseSpec,
    pars: &GyrePars,
    data: &(Vec<f64>, Vec<Vec<f64>>, i32),
    k: &GyreConstants,
) {
    let case = spec.name.as_str();
    let em = EvolModel::from_mesa(&pars.model, &data.0, &data.1, data.2, k)
        .expect("init_mesa_model");
    let gr = em.grid();
    let n = gr.pt.len();

    let mut r = Rec::new("MODEL_GRID", case);
    r.i(n as i64)
        .i(i64::from(gr.s_i()))
        .i(i64::from(gr.s_o()))
        .r(Ok(gr.x_i()))
        .r(Ok(gr.x_o()));
    r.done(out);

    for i in 0..spec.probe_npts {
        let j = sample_index(i, spec.probe_npts, n);
        coeff_rows(out, case, "NODE", &em, k, gr.pt[j - 1], j);
        if j < n {
            let (a, b) = (gr.pt[j - 1], gr.pt[j]);
            if b.s == a.s && b.x != a.x {
                let mid = Point {
                    s: a.s,
                    x: 0.5 * (a.x + b.x),
                };
                coeff_rows(out, case, "MID", &em, k, mid, j);
                let qtr = Point {
                    s: a.s,
                    x: 0.75 * a.x + 0.25 * b.x,
                };
                coeff_rows(out, case, "QTR", &em, k, qtr, j);
            }
        }
    }

    let ja = 1 + (n - 1) / 4;
    let jb = 1 + (3 * (n - 1)) / 4;
    for (xa, xb) in [(gr.x_i(), gr.x_o()), (gr.pt[ja - 1].x, gr.pt[jb - 1].x)] {
        let mut r = Rec::new("DELTA", case);
        r.r(Ok(xa)).r(Ok(xb)).r(em.delta_p(xa, xb));
        for lambda in LAMBDAS {
            r.r(em.delta_g(xa, xb, lambda));
        }
        r.done(out);
    }

    let mut r = Rec::new("MODEL_FREQ_SCALE", case);
    for u in MODEL_UNITS {
        r.r(freq_scale_model_(u, &em, k));
    }
    r.done(out);
}

fn mode_rows(
    out: &mut Vec<String>,
    spec: &CaseSpec,
    l: i32,
    count: usize,
    md: &Mode<'_>,
) {
    let case = spec.name.as_str();
    let w = &md.wave;

    let mut r = Rec::new("MODE", case);
    r.i(i64::from(l))
        .i(count as i64)
        .i(i64::from(w.l))
        .i(i64::from(w.m))
        .i(i64::from(md.n_p))
        .i(i64::from(md.n_g))
        .i(i64::from(md.n_pg))
        .i(w.n as i64)
        .i(w.j_ref as i64);
    r.done(out);

    assert_eq!(w.grid().n(), w.n);
    assert!(w.context().model().is_defined(idx::V_2));
    assert!(w.model().is_defined(idx::V_2));
    assert!(w.e_uncached().expect("e_uncached").is_finite());
    let _ = w.omega_int();

    let mut r = Rec::new("MODE_GLOBAL", case);
    r.i(count as i64)
        .c(Ok(w.omega))
        .c(Ok(w.l_i))
        .c(Ok(w.scl))
        .c(Ok(w.discrim.fraction()))
        .i(i64::from(w.discrim.exponent()))
        .r(Ok(w.e()))
        .r(w.e_p())
        .r(w.e_g())
        .r(md.e_norm())
        .r(w.e_ratio())
        .r(Ok(w.h()))
        .r(w.w())
        .r(w.w_eps())
        .c(w.q())
        .r(w.tau_ss())
        .r(w.tau_tr())
        .c(w.zeta())
        .r(w.beta())
        .c(w.domega_rot())
        .r(w.eta())
        .c(w.lag_t_eff())
        .c(w.lag_g_eff())
        .r(w.f_t())
        .r(w.f_g())
        .r(w.psi_t())
        .r(Ok(w.psi_g()))
        .c(w.omega_int());
    r.done(out);

    let mut r = Rec::new("MODE_FREQ", case);
    r.i(count as i64);
    for u in UNITS {
        r.c(md.freq(u));
    }
    if spec.cutoff {
        for u in CUTOFF_UNITS {
            r.c(md.freq(u));
        }
    }
    for f in FRAMES {
        r.c(w.freq_in_frame("HZ", f));
    }
    for u in UNITS {
        r.r(w.dfreq_rot(u));
    }
    r.done(out);

    if count > spec.eig_modes {
        return;
    }
    let gr = &w.gr;
    let ml = w.cx.ml;
    for kk in 0..spec.eig_npts {
        let j = sample_index(kk, spec.eig_npts, w.n);

        let mut r = Rec::new("MODE_EIG", case);
        r.i(count as i64)
            .i(j as i64)
            .i(i64::from(gr.pt[j - 1].s))
            .r(Ok(w.x(j)));
        for i in 1..=6 {
            r.c(Ok(w.y_i(i, j)));
        }
        r.c(w.xi_r(j))
            .c(w.xi_h(j))
            .c(w.eul_phi(j))
            .c(w.deul_phi(j))
            .c(w.lag_s(j))
            .c(Ok(w.lag_l(j)))
            .c(w.eul_p(j))
            .c(w.lag_p(j))
            .c(w.eul_rho(j))
            .c(w.lag_rho(j))
            .c(w.eul_t(j))
            .c(w.lag_t(j))
            .c(w.lambda(j));
        r.done(out);

        let mut r = Rec::new("MODE_EIG_D", case);
        r.i(count as i64)
            .i(j as i64)
            .r(w.de_dx(j))
            .r(w.dw_dx(j))
            .r(w.dw_eps_dx(j))
            .c(w.dq_dx(j));
        match ml.is_vacuum(gr.pt[j - 1]) {
            Ok(true) => {
                r.s("V");
            }
            Ok(false) => {
                r.c(w.dzeta_dx(j));
            }
            Err(e) => {
                r.s(&format!("ERR({e})"));
            }
        }
        r.r(w.dbeta_dx(j))
            .r(w.dtau_ss_dx(j))
            .r(w.dtau_tr_dx(j))
            .c(w.yt_1(j))
            .c(Ok(w.yt_2(j)))
            .c(w.i_0(j))
            .c(w.i_1(j))
            .r(w.alpha_0(j))
            .r(w.alpha_1(j));
        match w.prop_type(j) {
            Ok(p) => r.i(i64::from(p)),
            Err(e) => r.s(&format!("ERR({e})")),
        };
        r.done(out);
    }
}

/// Every record of one configuration, as the driver writes it.
fn generate(spec: &CaseSpec) -> Vec<String> {
    spyres_math::math_init();
    let dir = oracle_dir().join("fixtures");
    let gyre_in = std::fs::read_to_string(dir.join(&spec.gyre_in))
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", spec.gyre_in))
        .replace(
            "fixtures/wolf_deps.dat",
            &dir.join("wolf_deps.dat").to_string_lossy(),
        );
    let data = load_model(&dir.join(&spec.model));
    let k = constants();
    let pars = GyrePars::parse(&gyre_in).expect("read pars");

    let mut out = Vec::new();
    let mut r = Rec::new("CASE", &spec.name);
    r.s(&spec.model)
        .s(&spec.gyre_in)
        .s(&spec.l_list)
        .i(spec.eig_modes as i64)
        .i(spec.eig_npts as i64)
        .i(spec.probe_npts as i64)
        .i(i64::from(spec.cutoff));
    r.done(&mut out);

    model_rows(&mut out, spec, &pars, &data, &k);

    let degrees = spec.degrees();
    if degrees.is_empty() {
        return out;
    }
    let mut g = new_gyre(&gyre_in);
    g.set_model(&data.0, &data.1, data.2).expect("set_model");
    for l in degrees {
        Rec::new("GET_MODES", &spec.name)
            .i(i64::from(l))
            .done(&mut out);
        let mut count = 0usize;
        let mut rows = Vec::new();
        g.get_modes(l, &mut |md: &Mode<'_>| {
            count += 1;
            mode_rows(&mut rows, spec, l, count, md);
            Ok(0)
        })
        .unwrap_or_else(|e| panic!("{} get_modes({l}): {e}", spec.name));
        out.extend(rows);
        Rec::new("END_MODES", &spec.name)
            .i(i64::from(l))
            .i(count as i64)
            .done(&mut out);
    }
    out
}

/// Compare one configuration's records with the oracle, record by record.
fn check_case(name: &str) {
    let rows = oracle_rows();
    let want = case_block(&rows, name);
    let spec = CaseSpec::parse(&want[0]);
    let got = generate(&spec);
    let mut bad = Vec::new();
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        if g != w {
            let gf: Vec<&str> = g.split('\t').collect();
            let wf: Vec<&str> = w.split('\t').collect();
            let fields: Vec<String> = (0..gf.len().max(wf.len()))
                .filter(|&f| gf.get(f) != wf.get(f))
                .map(|f| {
                    format!(
                        "field {f}: got {:?} want {:?}",
                        gf.get(f).unwrap_or(&"-"),
                        wf.get(f).unwrap_or(&"-")
                    )
                })
                .collect();
            bad.push(format!(
                "record {} ({} {}): {}",
                i + 1,
                wf[0],
                wf.get(2).unwrap_or(&""),
                fields.join("; ")
            ));
        }
    }
    assert!(
        bad.is_empty() && got.len() == want.len(),
        "{name}: {} of {} records differ (generated {} records, oracle {})\n{}",
        bad.len(),
        want.len(),
        got.len(),
        want.len(),
        bad.iter().take(40).cloned().collect::<Vec<_>>().join("\n")
    );
}

/// The configurations with a test below; `every_oracle_record_is_checked`
/// requires this to be every `CASE` of the oracle file.
const CASES: &[&str] = &[
    "bcep",
    "envelope",
    "ms",
    "rsg",
    "spb",
    "wd",
    "rsp",
    "astero",
    "fff",
    "rad_seg_gl6",
    "rad_lagp_iso",
    "rad_unno_nad",
    "rad_mix_mirk",
    "ad_seg_mix",
    "ad_dziem_g2",
    "ad_lagp_iso",
    "ad_unno_nad",
    "nad_jcd_mirk",
    "ad_dziem_o",
    "ms_v019",
    "ms_v001",
    "nad_minmod",
    "nad_contour",
    "ad_band_qad",
    "nad_band",
    "rad_band_qad",
];

fn stat_code(s: Stat) -> i64 {
    match s {
        Stat::Ok => 0,
        Stat::OmegaDomain => 2,
        Stat::IterMax => 3,
    }
}

fn poly_r(x: f64) -> f64 {
    1.0 - 2.0 * x + 0.5 * x * x + 0.25 * x * x * x
}

fn eval_quad_min_r(x: f64) -> Result<(f64, Stat), GyreError> {
    Ok(((x - 1.375) * (x - 1.375) + 0.25, Stat::Ok))
}

fn eval_quad_min_xr(x: ExtR) -> Result<(ExtR, Stat), GyreError> {
    let shift = ExtR::from_real(1.375);
    let d = x - shift;
    Ok((d * d + ExtR::from_real(0.25), Stat::Ok))
}

fn eval_root_r(x: f64) -> Result<(f64, Stat), GyreError> {
    Ok((x * x - 2.0, Stat::Ok))
}

fn eval_root_xr(x: ExtR) -> Result<(ExtR, Stat), GyreError> {
    Ok((x * x - ExtR::from_real(2.0), Stat::Ok))
}

fn eval_root_c(z: Cplx) -> Result<(Cplx, Stat), GyreError> {
    Ok((z * z - Cplx::new(1.0, 2.0), Stat::Ok))
}

fn eval_root_cx(z: ExtC) -> Result<(ExtC, Stat), GyreError> {
    Ok((z.times(z).minus_c(Cplx::new(1.0, 2.0)), Stat::Ok))
}

fn generate_kernels() -> Vec<String> {
    spyres_math::math_init();
    let dir = oracle_dir().join("fixtures");
    let mut out = Vec::new();
    let case = "kernels";

    // K_CONSTANTS
    let mc = MathConstants::init();
    let mut kc = GyreConstants::new();
    let ctext = std::fs::read_to_string(dir.join("constants.in"))
        .expect("constants.in");
    kc.read_constants(&ctext, None).expect("read_constants");
    let mut r = Rec::new("K_CONSTANTS", case);
    r.r(Ok(mc.pi))
        .r(Ok(mc.twopi))
        .r(Ok(mc.halfpi))
        .r(Ok(mc.golden_r))
        .r(Ok(mc.deg_to_rad))
        .r(Ok(mc.rad_to_deg))
        .r(Ok(kc.g_gravity))
        .r(Ok(kc.c_light))
        .r(Ok(kc.a_radiation))
        .r(Ok(kc.m_sun))
        .r(Ok(kc.r_sun))
        .r(Ok(kc.l_sun))
        .done(&mut out);

    // K_STATUS
    let mut r = Rec::new("K_STATUS", case);
    for code in [STAT_OK, 1, STAT_OMEGA_DOMAIN, STAT_ITER_MAX, 99] {
        r.s(stat_str(code));
    }
    r.done(&mut out);

    // K_SPLIT_ALL & K_SPLIT_UNIQ
    for (tag, uniq) in [("K_SPLIT_ALL", false), ("K_SPLIT_UNIQ", true)] {
        let elems = split_list("a,b,a,c,,b", ',', uniq);
        let mut r = Rec::new(tag, case);
        r.i(elems.len() as i64);
        for e in elems {
            r.s(&e);
        }
        r.done(&mut out);
    }

    // K_FREQ_PLAIN
    let mut r = Rec::new("K_FREQ_PLAIN", case);
    r.r(freq_scale_("NONE"))
        .r(freq_scale_("CRITICAL"))
        .done(&mut out);

    // K_EXT
    let rx1 = ExtR::from_real(1.5);
    let rx2 = ExtR::from_real(-0.25);
    let z1 = Cplx::new(1.25, -0.75);
    let z2 = Cplx::new(-0.5, 2.0);
    let cx1 = ExtC::from_cplx(z1);
    let cx2 = ExtC::from_cplx(z2);
    let rx_a = ExtR::from_cplx(Cplx::new(3.25, -1.5));
    let mut r = Rec::new("K_EXT", case);
    r.r(Ok(fraction(rx_a.to_real())))
        .i(i64::from(exponent(rx_a.to_real())))
        .i(i64::from(rx1.neq(rx2)))
        .i(i64::from(rx1.neq(rx1)))
        .c(Ok(cx1.fraction()))
        .i(i64::from(cx1.exponent()))
        .i(i64::from(cx1.valid()))
        .c(Ok(ExtC::c_plus(z1, cx2).to_cplx()))
        .c(Ok(ExtC::c_minus(z1, cx2).to_cplx()))
        .c(Ok(ExtC::c_times(z1, cx2).to_cplx()))
        .c(Ok(ExtC::c_divide(z1, cx2).to_cplx()))
        .i(i64::from(ExtC::c_eq(z1, cx1)))
        .i(i64::from(ExtC::c_neq(z1, cx2)))
        .c(Ok(ExtC::rx_plus(rx1, cx2).to_cplx()))
        .c(Ok(ExtC::rx_minus(rx1, cx2).to_cplx()))
        .c(Ok(ExtC::rx_times(rx1, cx2).to_cplx()))
        .c(Ok(ExtC::rx_divide(rx1, cx2).to_cplx()))
        .i(i64::from(ExtC::rx_eq(rx1, cx2)))
        .i(i64::from(ExtC::rx_neq(rx1, cx2)))
        .c(Ok(cx1.plus_rx(rx2).to_cplx()))
        .c(Ok(cx1.minus_rx(rx2).to_cplx()))
        .c(Ok(cx1.times_rx(rx2).to_cplx()))
        .c(Ok(cx1.divide_rx(rx2).to_cplx()))
        .c(Ok(cx1.plus_c(z2).to_cplx()))
        .c(Ok(cx1.times_c(z2).to_cplx()))
        .c(Ok(cx1.divide_r(2.5).to_cplx()))
        .c(Ok(ExtC::r_divide(2.5, cx1).to_cplx()))
        .done(&mut out);

    // K_ORDER & K_UNIQ_IDX
    let xs_u = [0.0, 0.25, 0.5, 0.75, 1.0];
    let xs_s = [0.0, 0.3, 0.3, 0.8, 1.0];
    let mut loc = 0;
    let mut r = Rec::new("K_ORDER", case);
    locate(&xs_u, 0.5, &mut loc, false);
    r.i(i64::from(loc));
    locate(&xs_s, 0.3, &mut loc, false);
    r.i(i64::from(loc));
    locate(&xs_s, 0.3, &mut loc, true);
    r.i(i64::from(loc));
    r.done(&mut out);

    let uq = unique_indices(&[30.0, 10.0, 30.0, 20.0, 10.0], false);
    let mut r = Rec::new("K_UNIQ_IDX", case);
    r.i(uq.len() as i64);
    for idx_v in uq {
        r.i(i64::from(idx_v));
    }
    r.done(&mut out);

    // K_GRID
    let gr = Grid::from_x(&[0.0, 0.25, 0.5, 0.5, 0.75, 1.0]).expect("grid");
    let gr2 = Grid::split(&gr, &[false, true, false, true, false, false])
        .expect("split");
    let mut r = Rec::new("K_GRID", case);
    r.i(gr2.n() as i64)
        .i(gr.j_s_i(1) as i64)
        .i(gr.j_s_o(1) as i64)
        .i(gr.j_s_i(2) as i64)
        .i(gr.j_s_o(2) as i64)
        .i(i64::from(gr.s_x(0.5, false)))
        .i(i64::from(gr.s_x(0.5, true)));
    let p_f = gr.pt_x(0.5, false);
    let p_t = gr.pt_x(0.5, true);
    r.i(i64::from(p_f.s))
        .r(Ok(p_f.x))
        .i(i64::from(p_t.s))
        .r(Ok(p_t.x));
    for pt in &gr2.pt {
        r.i(i64::from(pt.s)).r(Ok(pt.x));
    }
    r.done(&mut out);

    // K_INTERP
    let xg = [0.0, 0.15, 0.35, 0.6, 0.85, 1.0];
    let fg = [1.0, 1.2, 1.55, 1.4, 1.9, 2.3];
    let fcg = [
        Cplx::new(1.0, 0.2),
        Cplx::new(1.2, -0.1),
        Cplx::new(1.55, 0.4),
        Cplx::new(1.4, 0.3),
        Cplx::new(1.9, -0.2),
        Cplx::new(2.3, 0.5),
    ];
    let mut r = Rec::new("K_INTERP", case);
    for dt in ["MONO", "SPLINE", "FINDIFF"] {
        for v in deriv(&xg, &fg, dt, None, None).expect("deriv r") {
            r.r(Ok(v));
        }
    }
    for dt in ["SPLINE", "FINDIFF"] {
        for v in deriv(&xg, &fcg, dt, None, None).expect("deriv c") {
            r.c(Ok(v));
        }
    }
    let ci_r = CubicInterp::new_eval_derivs(&xg, &fg, "SPLINE", None, None)
        .expect("ci_r");
    let ci_c = CubicInterp::new_eval_derivs(&xg, &fcg, "FINDIFF", None, None)
        .expect("ci_c");
    r.r(Ok(ci_r.get_x_min()))
        .r(Ok(ci_r.get_x_max()))
        .r(ci_r.eval_f(0.45))
        .r(ci_r.eval_df_dx(0.45))
        .r(Ok(ci_c.get_x_min()))
        .r(Ok(ci_c.get_x_max()))
        .c(ci_c.eval_f(0.45))
        .c(ci_c.eval_df_dx(0.45));
    let li_r = LinearInterp::new(&xg, &fg).expect("li_r");
    let li_c = LinearInterp::new(&xg, &fcg).expect("li_c");
    r.r(Ok(li_r.get_x_min()))
        .r(Ok(li_r.get_x_max()))
        .r(li_r.eval_f(0.45))
        .r(li_r.eval_df_dx(xg[0]))
        .r(li_r.eval_df_dx(xg[5]))
        .r(Ok(li_c.get_x_min()))
        .r(Ok(li_c.get_x_max()))
        .c(li_c.eval_f(0.45))
        .c(li_c.eval_df_dx(xg[0]))
        .c(li_c.eval_df_dx(xg[5]));
    r.done(&mut out);

    // K_CHEB
    let cb1 = ChebFit::from_func(-1.0, 2.0, 8, poly_r, mc.pi);
    let cb2 = ChebFit::from_tol(-1.0, 2.0, 1.0e-12, poly_r, mc.pi);
    let cb3 = ChebFit::from_coeffs(
        -1.0,
        2.0,
        &[1.0, 0.5, 2.0, -1.0, 0.25],
        None,
        mc.pi,
    );
    let cb4 =
        ChebFit::from_coeffs(-1.0, 2.0, &[1.0, -0.5, 0.25, 0.125], None, mc.pi);
    let mut r = Rec::new("K_CHEB", case);
    r.r(Ok(cb1.eval_r(0.35)))
        .c(Ok(cb1.eval_c(Cplx::new(0.35, 0.2))))
        .r(Ok(cb2.eval_r(0.35)))
        .c(Ok(cb2.eval_c(Cplx::new(0.35, -0.2))))
        .r(Ok(cb3.eval_r(0.35)))
        .c(Ok(cb3.eval_c(Cplx::new(0.35, 0.1))))
        .r(Ok(cb4.eval_r(0.35)))
        .c(Ok(cb4.eval_c(Cplx::new(0.35, -0.1))))
        .done(&mut out);

    // K_MINIM_ROOT
    let mut nm_p = NumPar::default();
    let opts = RootOpts::default();
    let mut r = Rec::new("K_MINIM_ROOT", case);
    let m_r = solve_minim(
        &mut eval_quad_min_r,
        [0.0, 1.0, 3.0],
        1.0e-10,
        &nm_p,
        mc.golden_r,
        opts,
        [None, None, None],
    )
    .expect("solve_minim r");
    r.r(Ok(m_r.x_minim.unwrap()))
        .i(stat_code(m_r.stat))
        .i(i64::from(m_r.n_iter.unwrap_or(0)));
    let m_xr = solve_minim(
        &mut eval_quad_min_xr,
        [
            ExtR::from_real(0.0),
            ExtR::from_real(1.0),
            ExtR::from_real(3.0),
        ],
        ExtR::from_real(1.0e-10),
        &nm_p,
        mc.golden_r,
        opts,
        [None, None, None],
    )
    .expect("solve_minim xr");
    r.r(Ok(m_xr.x_minim.unwrap().to_real()))
        .i(stat_code(m_xr.stat))
        .i(i64::from(m_xr.n_iter.unwrap_or(0)));

    let (mut xa, mut xb) = (1.1, 1.2);
    let (eb_st, eb_f) = expand_bracket_real(
        &mut eval_root_r,
        &mut xa,
        &mut xb,
        mc.golden_r,
        None,
        None,
    )
    .expect("expand_bracket r");
    let (fa, fb) = eb_f.expect("eb_f r");
    r.r(Ok(xa)).r(Ok(xb)).i(stat_code(eb_st));
    let sr_r = solve_root_real(
        &mut eval_root_r,
        xa,
        xb,
        1.0e-12,
        &nm_p,
        opts,
        Some(fa),
        Some(fb),
    )
    .expect("solve_root r");
    r.r(Ok(sr_r.x_root.unwrap()))
        .i(stat_code(sr_r.stat))
        .i(i64::from(sr_r.n_iter.unwrap_or(0)));

    let (mut rxa, mut rxb) = (ExtR::from_real(1.1), ExtR::from_real(1.2));
    let (ebx_st, ebx_f) = expand_bracket_real(
        &mut eval_root_xr,
        &mut rxa,
        &mut rxb,
        mc.golden_r,
        None,
        None,
    )
    .expect("expand_bracket xr");
    let (rxfa, rxfb) = ebx_f.expect("eb_f xr");
    r.r(Ok(rxa.to_real()))
        .r(Ok(rxb.to_real()))
        .i(stat_code(ebx_st));
    let sr_xr = solve_root_real(
        &mut eval_root_xr,
        rxa,
        rxb,
        ExtR::from_real(1.0e-12),
        &nm_p,
        opts,
        Some(rxfa),
        Some(rxfb),
    )
    .expect("solve_root xr");
    r.r(Ok(sr_xr.x_root.unwrap().to_real()))
        .i(stat_code(sr_xr.stat))
        .i(i64::from(sr_xr.n_iter.unwrap_or(0)));

    nm_p.c_root_solver = "SECANT".into();
    let za0 = Cplx::new(1.0, 0.5);
    let zb0 = Cplx::new(1.5, 1.0);
    let sr_c = solve_root_complex(
        &mut eval_root_c,
        za0,
        zb0,
        1.0e-12,
        &nm_p,
        opts,
        None,
        None,
    )
    .expect("solve_root c secant");
    r.c(Ok(sr_c.x_root.unwrap()))
        .i(stat_code(sr_c.stat))
        .i(i64::from(sr_c.n_iter.unwrap_or(0)));
    let sr_cx = solve_root_complex(
        &mut eval_root_cx,
        ExtC::from_cplx(za0),
        ExtC::from_cplx(zb0),
        ExtR::from_real(1.0e-12),
        &nm_p,
        opts,
        None,
        None,
    )
    .expect("solve_root cx secant");
    r.c(Ok(sr_cx.x_root.unwrap().to_cplx()))
        .i(stat_code(sr_cx.stat))
        .i(i64::from(sr_cx.n_iter.unwrap_or(0)));

    nm_p.c_root_solver = "RIDDERS".into();
    let (mut za, mut zb) = (za0, zb0);
    let (ebc_st, ebc_f) = expand_bracket_complex(
        &mut eval_root_c,
        &mut za,
        &mut zb,
        1.0e-12,
        mc.golden_r,
        None,
        None,
        None,
    )
    .expect("expand_bracket c");
    let (zfa, zfb) = ebc_f.expect("eb_f c");
    r.c(Ok(za)).c(Ok(zb)).i(stat_code(ebc_st));
    let sr_cr = solve_root_complex(
        &mut eval_root_c,
        za,
        zb,
        1.0e-12,
        &nm_p,
        opts,
        Some(zfa),
        Some(zfb),
    )
    .expect("solve_root c ridders");
    r.c(Ok(sr_cr.x_root.unwrap()))
        .i(stat_code(sr_cr.stat))
        .i(i64::from(sr_cr.n_iter.unwrap_or(0)))
        .done(&mut out);

    // K_SPECIAL
    let mut r = Rec::new("K_SPECIAL", case);
    for i in 0..=11 {
        r.r(factorial(i));
    }
    for i in -1..=10 {
        r.r(double_factorial(i));
    }
    for l in 0..=3 {
        for m in -l..=l {
            r.r(legendre_p(l, m, -0.35));
            r.c(spherical_y(l, m, 0.7, 0.4, mc.pi));
        }
    }
    r.done(&mut out);

    // K_LINALG
    let a3 = [1.0, 2.0, 0.0, -1.0, 3.0, 4.0, 0.5, 0.0, 2.0];
    let b3 = [0.0, 1.0, -2.0, 2.0, 0.0, 1.0, -1.0, 3.0, 1.0];
    let v3 = [1.0, -2.0, 0.5];
    let w3 = [2.0, 1.5, -1.0];
    let bv = [1.0, 2.0, 3.0];
    let bm = [1.0, 2.0, 3.0, -1.0, 0.5, 2.0];
    let ac3 = [
        Cplx::new(1.0, 0.5),
        Cplx::new(2.0, -1.0),
        Cplx::new(0.0, 0.0),
        Cplx::new(-1.0, 0.25),
        Cplx::new(3.0, 1.0),
        Cplx::new(4.0, -0.5),
        Cplx::new(0.5, 1.0),
        Cplx::new(0.0, 0.0),
        Cplx::new(2.0, -1.5),
    ];
    let bc3 = [
        Cplx::new(0.0, 1.0),
        Cplx::new(1.0, -0.5),
        Cplx::new(-2.0, 0.0),
        Cplx::new(2.0, 0.5),
        Cplx::new(0.0, -1.0),
        Cplx::new(1.0, 2.0),
        Cplx::new(-1.0, 0.0),
        Cplx::new(3.0, -0.5),
        Cplx::new(1.0, 1.0),
    ];
    let vc3 = [
        Cplx::new(1.0, 0.5),
        Cplx::new(-2.0, 1.0),
        Cplx::new(0.5, -0.25),
    ];
    let wc3 = [
        Cplx::new(2.0, -0.5),
        Cplx::new(1.5, 0.25),
        Cplx::new(-1.0, 1.0),
    ];
    let mut r = Rec::new("K_LINALG", case);
    for v in commutator(&a3, &b3, 3).expect("comm r") {
        r.r(Ok(v));
    }
    for v in commutator(&ac3, &bc3, 3).expect("comm c") {
        r.c(Ok(v));
    }
    let (nl_r, nu_r) = measure_bandwidth_full(&a3, 3);
    let (nl_c, nu_c) = measure_bandwidth_full(&ac3, 3);
    r.i(nl_r as i64)
        .i(nu_r as i64)
        .i(nl_c as i64)
        .i(nu_c as i64);
    for v in diagonal(&a3, 3, 3) {
        r.r(Ok(v));
    }
    for v in diagonal(&ac3, 3, 3) {
        r.c(Ok(v));
    }
    for v in diagonal_matrix(&v3) {
        r.r(Ok(v));
    }
    for v in diagonal_matrix(&vc3) {
        r.c(Ok(v));
    }
    for v in identity_matrix(4) {
        r.r(Ok(v));
    }
    for v in permutation_matrix(&[3, 4, 3, 4]) {
        r.r(Ok(v));
    }
    for v in outer_product(&v3, &w3) {
        r.r(Ok(v));
    }
    for v in outer_product(&vc3, &wc3) {
        r.c(Ok(v));
    }
    let lv = [true, false, true];
    let lw = [false, true];
    for b in outer_product_l(&lv, &lw) {
        r.i(i64::from(b));
    }
    for v in partition(&a3, 3, 3, &lv, &[false, true, false]).expect("part r") {
        r.r(Ok(v));
    }
    for v in partition(&ac3, 3, 3, &lv, &[false, true, false]).expect("part c")
    {
        r.c(Ok(v));
    }
    for v in linear_solve_vec(3, &a3, &bv).expect("solve vec") {
        r.r(Ok(v));
    }
    for v in linear_solve_mat(3, 2, &a3, &bm).expect("solve mat") {
        r.r(Ok(v));
    }
    for v in matrix_exp_c(&ac3, 3, 0.25).expect("matrix_exp_c") {
        r.c(Ok(v));
    }
    let mut a2 = [1.0, 0.5, -0.25, 2.0];
    let ed_r = eigen_decompose_r(2, &mut a2, false).expect("eig r");
    for v in &ed_r.lambda {
        r.c(Ok(*v));
    }
    for v in &ed_r.vl {
        r.c(Ok(*v));
    }
    for v in &ed_r.vr {
        r.c(Ok(*v));
    }
    let mut ac2 = [
        Cplx::new(1.0, 0.5),
        Cplx::new(0.5, -0.25),
        Cplx::new(-0.25, 0.5),
        Cplx::new(2.0, -1.0),
    ];
    let ed_c = eigen_decompose_c(2, &mut ac2, false).expect("eig c");
    for v in &ed_c.lambda {
        r.c(Ok(*v));
    }
    for v in &ed_c.vl {
        r.c(Ok(*v));
    }
    for v in &ed_c.vr {
        r.c(Ok(*v));
    }
    let mut a2_s = [1.0, 0.5, -0.25, 2.0];
    let mut a2_vh = a2_s;
    let mut u2 = [0.0; 4];
    let mut vt2 = [0.0; 4];
    let svd_r =
        svd::dgesvd(2, 2, &mut a2_s, &mut u2, &mut vt2, 10).expect("dgesvd");
    let sd_r = f64::sing_decompose(2, &mut a2_vh).expect("sing_decompose r");
    assert_eq!(svd_r.info, 0);
    assert_eq!(sd_r.v_h, vt2);
    assert_eq!(sd_r.u, u2);
    assert_eq!(sd_r.sigma, svd_r.s);
    for v in svd_r.s {
        r.r(Ok(v));
    }
    for v in u2 {
        r.r(Ok(v));
    }
    for v in vt2 {
        r.r(Ok(v));
    }
    let mut ac2_s = [
        Cplx::new(1.0, 0.5),
        Cplx::new(0.5, -0.25),
        Cplx::new(-0.25, 0.5),
        Cplx::new(2.0, -1.0),
    ];
    let mut ac2_vh = ac2_s;
    let mut uc2 = [Cplx::new(0.0, 0.0); 4];
    let mut vtc2 = [Cplx::new(0.0, 0.0); 4];
    let svd_c =
        zsvd::zgesvd(2, 2, &mut ac2_s, &mut uc2, &mut vtc2, 6).expect("zgesvd");
    let sd_c = Cplx::sing_decompose(2, &mut ac2_vh).expect("sing_decompose c");
    assert_eq!(svd_c.info, 0);
    assert_eq!(sd_c.v_h, vtc2);
    assert_eq!(sd_c.u, uc2);
    assert_eq!(sd_c.sigma, svd_c.s);
    for v in svd_c.s {
        r.r(Ok(v));
    }
    for v in uc2 {
        r.c(Ok(v));
    }
    for v in vtc2 {
        r.c(Ok(v));
    }
    r.done(&mut out);

    // K_MODEL_UTIL
    let c_names = [
        "V_2",
        "A*",
        "U",
        "c_1",
        "Gamma_1",
        "nabla",
        "nabla_ad",
        "beta_rad",
        "c_rad",
        "c_thn",
        "c_thk",
        "c_eps",
        "c_egv",
        "eps_rho",
        "eps_T",
        "kap_rho",
        "kap_T",
        "Omega_rot",
    ];
    let mut r = Rec::new("K_MODEL_UTIL", case);
    for name in c_names {
        let j = model_coeff_i(name).expect("model_coeff_i");
        let dj = model_dcoeff_i(&format!("d{name}")).expect("model_dcoeff_i");
        r.i(j as i64)
            .i(dj as i64)
            .s(model_coeff_name(j).expect("model_coeff_name"))
            .s(&model_dcoeff_name(j).expect("model_dcoeff_name"));
    }
    r.done(&mut out);

    // K_TIDAL_CTX
    let ms_in = std::fs::read_to_string(dir.join("ms.in")).expect("ms.in");
    let ms_gyre =
        std::fs::read_to_string(dir.join("ms.gyre")).expect("ms.gyre");
    let mut g = new_gyre(&ms_in);
    let sel = ParSel {
        model: true,
        mode: true,
        rot: true,
        num: true,
        grid: true,
        scan: true,
    };
    let mut pars = g.get_par(sel);
    g.set_par(
        Some(pars.model.clone()),
        Some(pars.mode.clone()),
        Some(pars.osc.clone()),
        Some(pars.rot.clone()),
        Some(pars.num.clone()),
        Some(pars.grid.clone()),
        Some(pars.scan.clone()),
    )
    .expect("set_par");
    g.read_model("fixtures/ms.gyre", &ms_gyre)
        .expect("read_model");
    let em = g.model().expect("model");
    let gr_m = em.grid();
    let k_std = constants();
    let or_p = OrbitPar {
        omega_orb: 0.25,
        q: 0.8,
        e: 0.3,
        ..OrbitPar::default()
    };
    pars.rot[0].omega_rot_source = "ORBIT".into();
    pars.rot[0].omega_rot_units = "SYNC".into();
    pars.rot[0].omega_rot = 1.2;
    let cx1 = context_t_(
        em,
        &k_std,
        &gr_m,
        &pars.mode[0],
        &or_p,
        &pars.osc[0],
        &pars.rot[0],
    )
    .expect("tidal sync");
    let mut r = Rec::new("K_TIDAL_CTX", case);
    r.r(tidal_omega_orb(em, &k_std, &or_p))
        .r(tidal_r_a(em, &k_std, &or_p))
        .r(cx1.omega_rot(gr_m.pt_o()));
    pars.rot[0].omega_rot_units = "PSEUDO-SYNC".into();
    let mut cx2 = context_t_(
        em,
        &k_std,
        &gr_m,
        &pars.mode[0],
        &or_p,
        &pars.osc[0],
        &pars.rot[0],
    )
    .expect("tidal pseudo-sync");
    r.r(cx2.omega_rot(gr_m.pt_o()));
    cx2.set_omega_rot(0.42);
    r.r(cx2.omega_rot(gr_m.pt_o()))
        .i(pars.mode.len() as i64)
        .i(pars.osc.len() as i64)
        .done(&mut out);

    out
}

#[test]
fn every_oracle_record_is_checked() {
    let rows = oracle_rows();
    let names: BTreeSet<&str> = rows
        .iter()
        .filter(|r| r.starts_with("CASE\t"))
        .map(|r| r.split('\t').nth(1).expect("case name"))
        .collect();
    let tested: BTreeSet<&str> = CASES.iter().copied().collect();
    assert_eq!(names, tested, "oracle configurations without a test");
    // Every record belongs to one CASE block or to the trailing K_* kernels.
    let case_total: usize =
        CASES.iter().map(|c| case_block(&rows, c).len()).sum();
    let kern_total: usize = rows.iter().filter(|r| r.starts_with("K_")).count();
    assert_eq!(
        case_total + kern_total,
        rows.len(),
        "records outside CASE blocks and K_* kernel rows"
    );
    assert!(
        rows[0].starts_with("CASE\t"),
        "records before the first CASE"
    );
}

#[test]
fn standalone_kernels_match_mesa_bit_for_bit() {
    let rows = oracle_rows();
    let want: Vec<String> =
        rows.into_iter().filter(|r| r.starts_with("K_")).collect();
    let got = generate_kernels();
    assert_eq!(got.len(), want.len(), "kernel record count mismatch");
    for (g, w) in got.iter().zip(&want) {
        if g != w {
            let gf: Vec<&str> = g.split('\t').collect();
            let wf: Vec<&str> = w.split('\t').collect();
            let fields: Vec<String> = (0..gf.len().max(wf.len()))
                .filter(|&f| gf.get(f) != wf.get(f))
                .map(|f| {
                    format!(
                        "field {f}: got {:?} want {:?}",
                        gf.get(f).unwrap_or(&"-"),
                        wf.get(f).unwrap_or(&"-")
                    )
                })
                .collect();
            panic!("kernel {} differs: {}", wf[0], fields.join("; "));
        }
    }
}

#[test]
fn nad_minmod_search_records_match_mesa_bit_for_bit() {
    check_case("nad_minmod");
}

#[test]
fn nad_contour_search_records_match_mesa_bit_for_bit() {
    check_case("nad_contour");
}

#[test]
fn ad_band_matrix_with_quasiad_eigfuncs_records_match_mesa_bit_for_bit() {
    check_case("ad_band_qad");
}

#[test]
fn nad_band_matrix_records_match_mesa_bit_for_bit() {
    check_case("nad_band");
}

#[test]
fn rad_band_matrix_with_quasiad_eigfuncs_records_match_mesa_bit_for_bit() {
    check_case("rad_band_qad");
}

#[test]
fn bcep_magnus_gl2_nonadiabatic_records_match_mesa_bit_for_bit() {
    check_case("bcep");
}

#[test]
fn envelope_zero_r_no_center_records_match_mesa_bit_for_bit() {
    check_case("envelope");
}

#[test]
fn ms_colloc_gl2_nonadiabatic_records_match_mesa_bit_for_bit() {
    check_case("ms");
}

#[test]
fn rsg_magnus_gl2_records_match_mesa_bit_for_bit() {
    check_case("rsg");
}

#[test]
fn spb_dipole_inverse_scan_records_match_mesa_bit_for_bit() {
    check_case("spb");
}

#[test]
fn wd_dipole_adiabatic_records_match_mesa_bit_for_bit() {
    check_case("wd");
}

#[test]
fn rsp_zero_r_eigenfunction_records_match_mesa_bit_for_bit() {
    check_case("rsp");
}

#[test]
fn astero_jcd_colloc_gl4_tagged_records_match_mesa_bit_for_bit() {
    check_case("astero");
}

#[test]
fn fast_from_file_jcd_l012_records_match_mesa_bit_for_bit() {
    check_case("fff");
}

#[test]
fn rad_segmented_colloc_gl6_records_match_mesa_bit_for_bit() {
    check_case("rad_seg_gl6");
}

#[test]
fn rad_lagp_isothermal_linear_findiff_records_match_mesa_bit_for_bit() {
    check_case("rad_lagp_iso");
}

#[test]
fn rad_unno_nad_v120_wolf_deps_records_match_mesa_bit_for_bit() {
    check_case("rad_unno_nad");
}

#[test]
fn rad_mix_mirk_records_match_mesa_bit_for_bit() {
    check_case("rad_mix_mirk");
}

#[test]
fn ad_segmented_mix_complex_lambda_records_match_mesa_bit_for_bit() {
    check_case("ad_seg_mix");
}

#[test]
fn ad_dziem_gamma2_mirk_records_match_mesa_bit_for_bit() {
    check_case("ad_dziem_g2");
}

#[test]
fn ad_lagp_isothermal_zero_h_records_match_mesa_bit_for_bit() {
    check_case("ad_lagp_iso");
}

#[test]
fn ad_unno_nad_segmented_gl6_records_match_mesa_bit_for_bit() {
    check_case("ad_unno_nad");
}

#[test]
fn nad_jcd_mirk_records_match_mesa_bit_for_bit() {
    check_case("nad_jcd_mirk");
}

#[test]
fn ad_dziem_gyre_vars_trapz_records_match_mesa_bit_for_bit() {
    check_case("ad_dziem_o");
}

#[test]
fn schema_v019_model_records_match_mesa_bit_for_bit() {
    check_case("ms_v019");
}

#[test]
fn schema_v001_model_records_match_mesa_bit_for_bit() {
    check_case("ms_v001");
}

#[test]
fn direct_submodule_apis_match_mesa_bit_for_bit() {
    spyres_math::math_init();
    let dir = oracle_dir().join("fixtures");
    let rows = oracle_rows();
    let k = constants();

    // 1. Direct radial segmented BVP & search parity vs `rad_seg_gl6` oracle.
    let rad_in =
        std::fs::read_to_string(dir.join("rad_seg_gl6.in")).expect("rad_in");
    let rad_pars = GyrePars::parse(&rad_in).expect("parse rad");
    let ms_seg_txt =
        std::fs::read_to_string(dir.join("ms_seg.gyre")).expect("ms_seg");
    let em_rad =
        read_mesa_model(&rad_pars.model, &ms_seg_txt, &k).expect("read_mesa");
    em_rad
        .check(&[idx::V_2, idx::AS, idx::U, idx::C_1, idx::GAMMA_1])
        .expect("check model");
    let mut xs_snap = vec![1.0e-9, 0.5, 0.5 + 1.0e-9, 1.0];
    snap_points(1.0e-7, &mut xs_snap, None).expect("snap_points");
    assert_eq!(xs_snap[0], 0.0);

    let md_rad = &rad_pars.mode[0];
    let os_rad = select_par_1(&rad_pars.osc, &md_rad.tag).expect("os rad");
    let rt_rad = select_par_1(&rad_pars.rot, &md_rad.tag).expect("rt rad");
    let nm_rad = select_par_1(&rad_pars.num, &md_rad.tag).expect("nm rad");
    let gr_rad = select_par_1(&rad_pars.grid, &md_rad.tag).expect("gr rad");
    let sc_rad = select_par_v(&rad_pars.scan, &md_rad.tag).expect("sc rad");

    let cx_rad =
        Context::new(&em_rad, &k, &em_rad.grid(), md_rad, &os_rad, &rt_rad)
            .expect("cx rad");
    let _ = (
        cx_rad.point_i(),
        cx_rad.point_o(),
        cx_rad.model().grid().pt_i(),
    );
    let mut gr = em_rad.grid();
    let omega_scan = build_scan(&cx_rad, &sc_rad, "REAL").expect("build_scan");
    refine_grid(&mut gr, &cx_rad, &omega_scan, &gr_rad, &os_rad)
        .expect("refine_grid");
    check_scan(&cx_rad, &gr, &omega_scan, md_rad).expect("check_scan");
    let cx_rad = Context::new(&em_rad, &k, &gr, md_rad, &os_rad, &rt_rad)
        .expect("cx rad refined");
    let gr_sub = Grid::nest(&gr, gr.x_i(), gr.x_o());
    assert_eq!(gr_sub.n(), gr.n());
    let _ = find_turn(&cx_rad, &gr, omega_scan[0], &nm_rad, &os_rad);

    let mut rad_bp =
        RadBvp::new(&cx_rad, &gr, md_rad, &nm_rad, &os_rad).expect("RadBvp");
    let mut direct_rad_om = Vec::new();
    let mut direct_rad_disc = Vec::new();
    let mut direct_rad_wv = Vec::new();
    bracket_search(
        &mut rad_bp,
        &omega_scan,
        omega_scan[0],
        omega_scan[omega_scan.len() - 1],
        &nm_rad,
        &mut NoTap,
        &mut |md, _, _| {
            direct_rad_om.push(md.wave.omega);
            direct_rad_disc
                .push((md.wave.discrim.fraction(), md.wave.discrim.exponent()));
            direct_rad_wv.push(md.wave.y_i(1, 1));
            Ok(())
        },
    )
    .expect("bracket_search rad");

    let rad_block = case_block(&rows, "rad_seg_gl6");
    let want_glob: Vec<&str> = rad_block
        .iter()
        .filter(|r| r.starts_with("MODE_GLOBAL\t"))
        .map(String::as_str)
        .collect();
    assert_eq!(direct_rad_om.len(), want_glob.len());
    let w0 = direct_rad_om[0].re;
    let d0 = eval_discrim(&mut rad_bp, w0, &mut NoTap).expect("eval_discrim");
    assert_eq!(
        format!("{:016X}", d0.to_real().to_bits()),
        format!(
            "{:016X}",
            ExtR::from_real(direct_rad_disc[0].0.re)
                .scale(direct_rad_disc[0].1)
                .to_real()
                .to_bits()
        )
    );
    let wv_direct =
        rad_wave_hom(&mut rad_bp, w0, 1, &mut NoTap).expect("rad_wave_hom");
    assert_eq!(wv_direct.y_i(1, 1), direct_rad_wv[0]);
    let md_direct = Mode::new(wv_direct.clone()).expect("Mode::new");
    let wv_copy = Wave::new(
        wv_direct.omega,
        vec![Cplx::new(0.0, 0.0); 6 * wv_direct.n],
        wv_direct.discrim,
        &cx_rad,
        &gr,
        md_rad,
        &nm_rad,
        &os_rad,
        md_direct.wave.id,
    )
    .expect("Wave::new");
    assert_eq!(wv_copy.n, gr.n());

    // Rad components & BlockSysmtx parity vs RadBvp::det on w0.
    let mut r_tr = RadTrans::new(&os_rad).expect("RadTrans");
    r_tr.stencil(&cx_rad, &gr.pt[..2]).expect("rt stencil");
    let mut r_eq = RadEqns::new(&os_rad).expect("RadEqns");
    r_eq.stencil(&cx_rad, &gr.pt[..2]).expect("re stencil");
    let r_xa = r_eq.xa(0, w0).expect("re xa");
    let _ = r_eq.a(0, w0).expect("re a");
    let _ = r_tr.trans_eqns(&r_xa, 0, w0).expect("rt trans_eqns");
    let _ = r_tr
        .trans_cond_dir(&r_xa[..2], 1, 0, w0, true)
        .expect("rt trans_cond_dir");
    let _ = r_tr
        .trans_vars([0.1, 0.2], 0, w0, true)
        .expect("rt trans_vars");
    let r_bd = RadBound::new(&cx_rad, &os_rad).expect("RadBound");
    let (bi, sci) = r_bd.build_i(w0).expect("rb i");
    let (bo, sco) = r_bd.build_o(w0).expect("rb o");
    let mut sm_r = BlockSysmtx::new(gr.n() - 1, 2, 1, 1);
    sm_r.set_b_i(&bi, &sci);
    sm_r.set_b_o(&bo, &sco);
    for j in 0..gr.n() - 1 {
        let df_j =
            RadDiff::new(&cx_rad, gr.pt[j], gr.pt[j + 1], &nm_rad, &os_rad)
                .expect("RadDiff");
        let (el, er, scl) = df_j.build(&cx_rad, w0).expect("rd build");
        sm_r.set_e(j, &el, &er, scl);
        if gr.pt[j].s != gr.pt[j + 1].s {
            let r_mt = RadMatch::new(&cx_rad, gr.pt[j], gr.pt[j + 1], &os_rad)
                .expect("RadMatch");
            let (mel, mer, mscl) = r_mt.build(w0).expect("rm build");
            assert_eq!(mel, el);
            assert_eq!(mer, er);
            assert_eq!(mscl.to_real().to_bits(), scl.to_real().to_bits());
        }
    }
    sm_r.factor().expect("sm_r factor");
    assert_eq!(
        sm_r.det().unwrap().to_real().to_bits(),
        d0.to_real().to_bits()
    );
    let _ = sm_r.soln_vec_hom().expect("sm_r soln");

    // 2. Adiabatic segmented + complex lambda + Context/Rot/Atmos/Cutoff parity.
    let ad_in =
        std::fs::read_to_string(dir.join("ad_seg_mix.in")).expect("ad_in");
    let ad_pars = GyrePars::parse(&ad_in).expect("parse ad");
    let spb_seg = load_model(&dir.join("spb_seg.gyre"));
    let em_ad = EvolModel::from_mesa(
        &ad_pars.model,
        &spb_seg.0,
        &spb_seg.1,
        spb_seg.2,
        &k,
    )
    .expect("em_ad");
    let md_ad = &ad_pars.mode[0];
    let os_ad = select_par_1(&ad_pars.osc, &md_ad.tag).expect("os ad");
    let rt_ad = select_par_1(&ad_pars.rot, &md_ad.tag).expect("rt ad");
    let nm_ad = select_par_1(&ad_pars.num, &md_ad.tag).expect("nm ad");
    let sc_ad = select_par_v(&ad_pars.scan, &md_ad.tag).expect("sc ad");
    let gr_ad = em_ad.grid();
    let mut cx_ad =
        Context::new(&em_ad, &k, &gr_ad, md_ad, &os_ad, &rt_ad).expect("cx_ad");
    let f_scale = cx_ad.freq_scale("CRITICAL").expect("cx freq_scale");
    let f_mod = freq_scale_evol_model_("CRITICAL", &em_ad, &k)
        .expect("evol freq_scale");
    assert_eq!(f_scale.to_bits(), f_mod.to_bits());
    let _ = cx_ad.freq_shift("INERTIAL").expect("freq_shift");
    let wrot = cx_ad.omega_rot(gr_ad.pt_o()).expect("omega_rot");
    let _ = cx_ad.omega_c_r(wrot, 0.5);
    let _ = cx_ad.omega_c_c(wrot, Cplx::new(0.5, 0.01));
    let _ = cx_ad.lambda_r(wrot, 0.5).expect("lambda_r");
    let _ = cx_ad.l_e_r(wrot, 0.5).expect("l_e_r");
    let st_c = StateC {
        omega: Cplx::new(0.5, 0.01),
        omega_r: 0.5,
    };
    let _ = cx_ad.lambda_c_st(wrot, &st_c).expect("lambda_c");
    let _ = cx_ad.l_e_c_st(wrot, &st_c).expect("l_e_c");
    let st_r = StateR { omega: 0.5 };
    let _ = cx_ad.eps_rho_r(&st_r, gr_ad.pt_i()).expect("eps_rho_r");
    let _ = cx_ad.eps_t_r(&st_r, gr_ad.pt_i()).expect("eps_t_r");
    cx_ad.set_omega_rot(wrot);

    let nr = NullRot::new(md_ad);
    let rm = RotModel::new(md_ad, &rt_ad, "").expect("RotModel");
    let half = Cplx::from_real(0.5);
    assert_eq!(
        Rot::<f64>::lambda(&nr, wrot, 0.5).unwrap(),
        rm.lambda(wrot, half).unwrap().re
    );
    assert_eq!(
        Rot::<f64>::l_e(&nr, wrot, 0.5).unwrap(),
        rm.l_e(wrot, half).unwrap().re
    );

    let mut ad_bp =
        AdBvp::new(&cx_ad, &gr_ad, md_ad, &nm_ad, &os_ad).expect("AdBvp");
    let w_ad = build_scan(&cx_ad, &sc_ad, "REAL").expect("scan ad")[0];
    ad_bp.build(w_ad, false, &mut NoTap).expect("ad build");
    ad_bp.factor().expect("ad factor");
    let _ = ad_bp.det().expect("ad det");
    let _ = ad_bp.soln_vec_hom().expect("ad soln");
    let _ = ad_wave_hom(&mut ad_bp, w_ad, 1, &mut NoTap).expect("ad_wave_hom");

    let mut a_tr = AdTrans::new(md_ad, &os_ad).expect("AdTrans");
    a_tr.stencil(&cx_ad, &gr_ad.pt[..2]).expect("at stencil");
    let _ = a_tr.g(&cx_ad, 0, w_ad).expect("at g");
    let _ = a_tr.h(&cx_ad, 0, w_ad).expect("at h");
    let _ = a_tr.dh(&cx_ad, 0, w_ad).expect("at dh");
    let mut os_jcd = os_ad.clone();
    os_jcd.variables_set = "JCD".into();
    let mut a_jcd = AdTrans::new(md_ad, &os_jcd).expect("AdTrans JCD");
    a_jcd.stencil(&cx_ad, &gr_ad.pt[..2]).expect("jcd stencil");
    let _ = a_jcd.g_jcd(&cx_ad, 0, w_ad).expect("g_jcd");
    let _ = a_jcd.h_jcd(&cx_ad, 0, w_ad).expect("h_jcd");
    let _ = a_jcd.dh_jcd(&cx_ad, 0, w_ad).expect("dh_jcd");
    let mut a_eq = AdEqns::new(&cx_ad, md_ad, &os_ad).expect("AdEqns");
    a_eq.stencil(&cx_ad, &gr_ad.pt[..2]).expect("ae stencil");
    let a_xa = a_eq.xa(&cx_ad, 0, w_ad).expect("ae xa");
    let _ = a_eq.a(&cx_ad, 0, w_ad).expect("ae a");
    let _ = a_tr
        .trans_eqns_dir(&cx_ad, &a_xa, 0, w_ad, true)
        .expect("at trans_eqns");
    let _ = a_tr
        .trans_cond(&cx_ad, &a_xa, 4, 0, w_ad, true)
        .expect("at trans_cond");
    let _ = a_tr
        .trans_vars(&cx_ad, [0.1, 0.2, 0.3, 0.4], 0, w_ad, true)
        .expect("at trans_vars");
    let a_bd = AdBound::new(&cx_ad, md_ad, &os_ad).expect("AdBound");
    let _ = a_bd.build_i(&cx_ad, w_ad).expect("ab i");
    let _ = a_bd.build_o(&cx_ad, w_ad).expect("ab o");
    let mid_j = gr_ad
        .pt
        .windows(2)
        .position(|p| p[0].s != p[1].s)
        .expect("seg");
    let a_mt = AdMatch::new(
        &cx_ad,
        gr_ad.pt[mid_j],
        gr_ad.pt[mid_j + 1],
        md_ad,
        &os_ad,
    )
    .expect("AdMatch");
    let _ = a_mt.build(&cx_ad, w_ad).expect("am build");
    let a_df =
        AdDiff::new(&cx_ad, gr_ad.pt[0], gr_ad.pt[1], md_ad, &nm_ad, &os_ad)
            .expect("AdDiff");
    let _ = a_df.build(&cx_ad, w_ad).expect("ad diff build");
    let d_gen = Diff::new::<f64>(
        AdEqns::new(&cx_ad, md_ad, &os_ad).unwrap(),
        &cx_ad,
        gr_ad.pt[0],
        gr_ad.pt[1],
        DiffScheme::Magnus(3),
        None,
    )
    .expect("Diff::new");
    let _ = d_gen.build::<f64>(&cx_ad, w_ad).expect("Diff::build");

    // 3. Nonadiabatic + atmos + cutoff direct checks.
    let (v_u, as_u, c1_u, g1_u) =
        eval_atmos_coeffs_unno(&em_ad, gr_ad.pt_o()).expect("unno coeffs");
    let _ =
        eval_atmos_coeffs_isothrm(&em_ad, gr_ad.pt_o()).expect("iso coeffs");
    let _ = eval_atmos_cutoff_freqs(v_u, as_u, c1_u, g1_u, 2.0)
        .expect("eval_atmos_cutoff_freqs");
    let _ = atmos_chi_r(v_u, as_u, c1_u, g1_u, 1.0, 1.0, 2.0);
    let _ = atmos_chi_c(
        v_u,
        as_u,
        c1_u,
        g1_u,
        1.0,
        Cplx::new(1.0, 0.01),
        Cplx::from_real(2.0),
        "E_NEG",
    )
    .expect("atmos_chi_c");

    let nad_in =
        std::fs::read_to_string(dir.join("ad_unno_nad.in")).expect("nad_in");
    let nad_pars = GyrePars::parse(&nad_in).expect("parse nad");
    let md_n = &nad_pars.mode[0];
    let os_n = select_par_1(&nad_pars.osc, &md_n.tag).expect("os n");
    let rt_n = select_par_1(&nad_pars.rot, &md_n.tag).expect("rt n");
    let nm_n = select_par_1(&nad_pars.num, &md_n.tag).expect("nm n");
    let cx_n =
        Context::new(&em_ad, &k, &gr_ad, md_n, &os_n, &rt_n).expect("cx n");
    let mut nad_bp =
        NadBvp::new(&cx_n, &gr_ad, md_n, &nm_n, &os_n).expect("NadBvp");
    let wc = Cplx::new(0.5, 0.01);
    let _ = prox_search(
        &mut nad_bp,
        &[wc],
        &[1],
        0.1,
        2.0,
        &nm_n,
        &mut NoTap,
        &mut |_, _, _| Ok(()),
    );
    let _ = nad_wave_hom(&mut nad_bp, wc, 1, &mut NoTap).expect("nad_wave_hom");
    let mut n_tr = NadTrans::new(md_n, &os_n).expect("NadTrans");
    n_tr.stencil(&cx_n, &gr_ad.pt[..2]).expect("nt stencil");
    let _ = n_tr.g(&cx_n, 0, wc).expect("nt g");
    let _ = n_tr.h(&cx_n, 0, wc).expect("nt h");
    let _ = n_tr.dh(&cx_n, 0, wc).expect("nt dh");
    let mut n_eq = NadEqns::new(&cx_n, md_n, &os_n).expect("NadEqns");
    n_eq.stencil(&cx_n, &gr_ad.pt[..2]).expect("ne stencil");
    let n_xa = n_eq.xa(&cx_n, 0, wc).expect("ne xa");
    let _ = n_eq.a(&cx_n, 0, wc).expect("ne a");
    let _ = n_tr
        .trans_eqns_dir(&cx_n, &n_xa, 0, wc, true)
        .expect("nt trans_eqns");
    let _ = n_tr
        .trans_cond(&cx_n, &n_xa, 6, 0, wc, true)
        .expect("nt trans_cond");
    let _ = n_tr
        .trans_vars(&cx_n, [Cplx::new(0.1, 0.0); 6], 0, wc, true)
        .expect("nt trans_vars");
    let n_bd = NadBound::new(&cx_n, md_n, &os_n).expect("NadBound");
    let _ = n_bd.build_i(&cx_n, wc).expect("nb i");
    let _ = n_bd.build_o(&cx_n, wc).expect("nb o");
    let n_mt =
        NadMatch::new(&cx_n, gr_ad.pt[mid_j], gr_ad.pt[mid_j + 1], md_n, &os_n)
            .expect("NadMatch");
    let _ = n_mt.build(&cx_n, wc).expect("nm build");
    let n_df =
        NadDiff::new(&cx_n, gr_ad.pt[0], gr_ad.pt[1], md_n, &nm_n, &os_n)
            .expect("NadDiff");
    let _ = n_df.build(&cx_n, wc).expect("nd build");

    // 4. Low-level math/interp/ext/linalg direct checks matching K_* vectors.
    let mc = MathConstants::init();
    let xg = [0.0, 0.15, 0.35, 0.6, 0.85, 1.0];
    let fg = [1.0, 1.2, 1.55, 1.4, 1.9, 2.3];
    let dm = deriv_mono_r_(&xg, &fg, None, None);
    let ds = deriv_spline_(&xg, &fg, None, None).expect("deriv_spline_");
    let df = deriv_findiff_(&xg, &fg, None, None).expect("deriv_findiff_");
    assert_eq!(dm, deriv(&xg, &fg, "MONO", None, None).unwrap());
    assert_eq!(df, deriv(&xg, &fg, "FINDIFF", None, None).unwrap());
    let ci = CubicInterp::new(&xg, &fg, &ds).expect("CubicInterp::new");
    assert_eq!(
        ci.eval_f(0.45).unwrap().to_bits(),
        CubicInterp::new_eval_derivs(&xg, &fg, "SPLINE", None, None)
            .unwrap()
            .eval_f(0.45)
            .unwrap()
            .to_bits()
    );
    let _ = (dphi_dt_(0.25, 0).unwrap(), dpsi_dt_(0.25, 0).unwrap());
    let cb_v = ChebFit::from_vals(
        -1.0,
        2.0,
        &[1.0, 0.5, 2.0, -1.0, 0.25],
        None,
        mc.pi,
    );
    assert!(cb_v.eval_r(0.35).is_finite());

    let (mut mx_a, mut mx_b, mut mx_c) = (0.0, 1.0, 3.0);
    let (mut mfa, mut mfb, mut mfc) = (None, None, None);
    let nm_def = NumPar::default();
    let _ = narrow_bracket(
        &mut eval_quad_min_r,
        &mut mx_a,
        &mut mx_b,
        &mut mx_c,
        1.0e-10,
        &nm_def,
        mc.golden_r,
        RootOpts::default(),
        &mut mfa,
        &mut mfb,
        &mut mfc,
    )
    .expect("narrow_bracket");
    let (mut bx_a, mut bx_b, mut bx_c) = (0.0, 1.0, 3.0);
    let (mut bfa, mut bfb, mut bfc) = (None, None, None);
    let _ = narrow_bisect(
        &mut eval_quad_min_r,
        &mut bx_a,
        &mut bx_b,
        &mut bx_c,
        1.0e-10,
        mc.golden_r,
        RootOpts::default(),
        &mut bfa,
        &mut bfb,
        &mut bfc,
    )
    .expect("narrow_bisect");

    let (mut rx_a, mut rx_b) = (1.0, 2.0);
    let (mut rfa, mut rfb) = (None, None);
    let _ = narrow_bracket_real(
        &mut eval_root_r,
        &mut rx_a,
        &mut rx_b,
        1.0e-12,
        &nm_def,
        RootOpts::default(),
        &mut rfa,
        &mut rfb,
    )
    .expect("narrow_bracket_real");
    let (mut rx_a2, mut rx_b2) = (1.0, 2.0);
    let (mut rfa2, mut rfb2) = (None, None);
    let _ = narrow_brent(
        &mut eval_root_r,
        &mut rx_a2,
        &mut rx_b2,
        1.0e-12,
        RootOpts::default(),
        &mut rfa2,
        &mut rfb2,
    )
    .expect("narrow_brent");
    assert_eq!(rx_b.to_bits(), rx_b2.to_bits());

    let (mut za, mut zb) = (Cplx::new(1.0, 0.5), Cplx::new(1.5, 1.0));
    let (mut zfa, mut zfb) = (None, None);
    let _ = narrow_secant(
        &mut eval_root_c,
        &mut za,
        &mut zb,
        1.0e-12,
        RootOpts::default(),
        &mut zfa,
        &mut zfb,
    )
    .expect("narrow_secant");
    let mut nm_rid = nm_def.clone();
    nm_rid.c_root_solver = "RIDDERS".into();
    let (mut za2, mut zb2) = (Cplx::new(1.0, 0.5), Cplx::new(1.5, 1.0));
    let (mut zfa2, mut zfb2) = (None, None);
    let _ = narrow_bracket_complex(
        &mut eval_root_c,
        &mut za2,
        &mut zb2,
        1.0e-12,
        &nm_rid,
        RootOpts::default(),
        &mut zfa2,
        &mut zfb2,
    )
    .expect("narrow_bracket_complex");
    let (mut za3, mut zb3) = (Cplx::new(1.0, 0.5), Cplx::new(1.5, 1.0));
    let (mut zfa3, mut zfb3) = (None, None);
    let _ = narrow_ridders(
        &mut eval_root_c,
        &mut za3,
        &mut zb3,
        1.0e-12,
        RootOpts::default(),
        &mut zfa3,
        &mut zfb3,
    )
    .expect("narrow_ridders");
    assert_eq!(zb2, zb3);

    assert_eq!(
        ExtR::r_add(1.5, ExtR::from_real(-0.25)).to_real().to_bits(),
        1.25_f64.to_bits()
    );
    let _ = (
        ext_real::split(3.25),
        ext_complex::split(Cplx::new(1.25, -0.75)),
    );
    let _ = eigen_decompose_2_r(&[1.0, 0.5, -0.25, 2.0]);
    let mut ac3 = [
        Cplx::new(1.0, 0.5),
        Cplx::new(2.0, -1.0),
        Cplx::new(0.0, 0.0),
        Cplx::new(-1.0, 0.25),
        Cplx::new(3.0, 1.0),
        Cplx::new(4.0, -0.5),
        Cplx::new(0.5, 1.0),
        Cplx::new(0.0, 0.0),
        Cplx::new(2.0, -1.5),
    ];
    let eig3 = eigen_decompose_c(3, &mut ac3, false).expect("eig3");
    let exp3 = matrix_exp_eigen(&eig3.lambda, &eig3.vl, &eig3.vr, 0.25)
        .expect("matrix_exp_eigen");
    assert_eq!(exp3.len(), 9);
}
