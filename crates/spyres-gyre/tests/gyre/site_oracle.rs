// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit check of the `MAX`/`MIN` call sites that GYRE reaches only
//! through a model, against the MESA 26.4.1 GYRE build
//! (`tests/data/mesa_26_4_1_gyre_site_rows.tsv`, written by
//! `benchmarks/fortran_mesa/gyre_site_oracles/gen_gyre_site_oracles.f90`,
//! #1455):
//!
//! - `DELTA`, `FREQ_SCALE`: `Delta_p`, `Delta_g` (`MAX(As/c_1, 0)`) and the
//!   `UPPER_DELTA`/`LOWER_DELTA` scales (`MAX`/`MIN` of `Delta_p` and
//!   `Delta_g`) with a NaN `N2` or `Gamma_1` at one point;
//! - `SNAP`: the `MAX(dx_snap, EPSILON)` floor of `init_mesa_model` with a
//!   NaN, signed-zero or negative `dx_snap` on a model whose first point
//!   and second pair are closer than `EPSILON`;
//! - `EPS_FILE`: the `MIN(MAX(omega, omega_min), omega_max)` clamp of the
//!   `FILE` epsilon partials for NaN, infinite and signed-zero `omega`;
//! - `RESTRICT_MODE`, `RESTRICT_END`: `get_modes` with `restrict_roots` on
//!   scans read from files.
//!
//! Each record is rebuilt with the port and compared as text, so every
//! value is compared by its bits and every row is consumed.

#![allow(clippy::float_cmp, clippy::too_many_lines)]

use std::path::{Path, PathBuf};

use spyres_gyre::constants::GyreConstants;
use spyres_gyre::context::{Context, StateC, StateR};
use spyres_gyre::fcomplex::Cplx;
use spyres_gyre::mesa::{GyreMesa, ParSel};
use spyres_gyre::mode::Mode;
use spyres_gyre::model::EvolModel;
use spyres_gyre::GyreError;

fn driver_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/gyre_site_oracles")
}

fn r2_fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/gyre_r2_oracles/fixtures")
}

type ModelData = (Vec<f64>, Vec<Vec<f64>>, i32);

/// A `.gyre` pulsation file (`n M R L version`, then `k` and the columns),
/// read as the driver's `load_model` reads it.
fn load_model(path: &Path) -> ModelData {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let mut lines = text.lines();
    let head: Vec<&str> =
        lines.next().expect("header").split_whitespace().collect();
    let n: usize = head[0].parse().expect("n");
    let global: Vec<f64> = head[1..4].iter().map(|v| parse_f(v)).collect();
    let version: i32 = head[4].parse().expect("version");
    let rows = lines
        .take(n)
        .enumerate()
        .map(|(k, l)| {
            let f: Vec<&str> = l.split_whitespace().collect();
            assert_eq!(f[0].parse::<usize>().expect("k"), k + 1);
            f[1..].iter().map(|v| parse_f(v)).collect()
        })
        .collect();
    (global, rows, version)
}

fn parse_f(s: &str) -> f64 {
    s.replace(['D', 'd'], "e").parse().expect("real")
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

/// One record, built field by field as the driver writes it; a port error
/// becomes an `ERR(...)` token so the comparison shows where.
struct Rec(String);

impl Rec {
    fn new(tag: &str, id: usize) -> Self {
        Self(format!("{tag}\t{id}"))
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

const QNAN: u64 = 0x7FF8_0000_0000_0000;

fn generate() -> Vec<String> {
    spyres_math::math_init();
    let r2 = r2_fixtures();
    let data = load_model(&r2.join("ms.gyre"));
    let ms_in = std::fs::read_to_string(r2.join("ms.in")).expect("ms.in");
    let g = new_gyre(&ms_in);
    let pars = g.get_par(ParSel {
        model: true,
        mode: true,
        rot: true,
        ..ParSel::default()
    });
    let k: &GyreConstants = &g.constants;
    let model_par = &pars.model;
    let mut md_p = pars.mode[0].clone();
    md_p.l = 1;
    let os_p = &pars.osc[0];
    let rt_p = &pars.rot[0];
    let mut out = Vec::new();

    // DELTA and FREQ_SCALE
    for inj in 0..4 {
        let mut rows = data.1.clone();
        if inj == 1 || inj == 3 {
            rows[39][7] = f64::from_bits(QNAN);
        }
        if inj == 2 || inj == 3 {
            rows[39][8] = f64::from_bits(QNAN);
        }
        let em = EvolModel::from_mesa(model_par, &data.0, &rows, data.2, k)
            .expect("init_mesa_model");
        let gr = em.grid();
        let n = gr.pt.len();
        let mut r = Rec::new("DELTA", inj);
        let (xa, xb) = (gr.pt[0].x, gr.pt[n - 1].x);
        r.r(em.delta_p(xa, xb))
            .r(em.delta_g(xa, xb, 2.0))
            .r(em.delta_g(xa, xb, 6.0));
        let (xa, xb) = (gr.pt[29].x, gr.pt[49].x);
        r.r(em.delta_p(xa, xb)).r(em.delta_g(xa, xb, 2.0));
        r.done(&mut out);

        let cx = Context::new(&em, k, &gr, &md_p, os_p, rt_p).expect("cx");
        let mut r = Rec::new("FREQ_SCALE", inj);
        for u in [
            "ACOUSTIC_DELTA",
            "GRAVITY_DELTA",
            "UPPER_DELTA",
            "LOWER_DELTA",
        ] {
            r.r(cx.freq_scale(u));
        }
        r.done(&mut out);
    }

    // SNAP
    let dx = [
        f64::from_bits(QNAN),
        f64::from_bits(0xFFF8_0000_0000_0000),
        -0.0,
        0.0,
        -1.0,
        1.0e-20,
        1.0e-12,
    ];
    let mut rows = data.1.clone();
    rows[0][0] = 1.0e-17 * data.0[1];
    rows[2][0] = rows[1][0] * (1.0 + 4.0 * f64::EPSILON);
    for (i, &d) in dx.iter().enumerate() {
        let mut ml = model_par.clone();
        ml.dx_snap = d;
        let em = EvolModel::from_mesa(&ml, &data.0, &rows, data.2, k)
            .expect("init_mesa_model");
        let gr = em.grid();
        let n = gr.pt.len();
        let mut r = Rec::new("SNAP", i + 1);
        r.r(Ok(d)).i(i64::try_from(n).expect("point count"));
        for p in &gr.pt[..4] {
            r.i(i64::from(p.s)).r(Ok(p.x));
        }
        r.r(em.delta_p(gr.pt[0].x, gr.pt[n - 1].x));
        r.done(&mut out);
    }

    // EPS_FILE
    let om = [
        f64::from_bits(QNAN),
        f64::from_bits(0xFFF8_0000_0000_0000),
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.0,
        0.0,
        1.0e-300,
        0.1,
        1.0,
        3.0,
        30.0,
        1.0e300,
    ];
    let mut os_f = os_p.clone();
    os_f.deps_source = "FILE".into();
    os_f.deps_file = r2.join("wolf_deps.dat").to_string_lossy().into_owned();
    os_f.deps_file_format = "WOLF".into();
    let em = EvolModel::from_mesa(model_par, &data.0, &data.1, data.2, k)
        .expect("init_mesa_model");
    let gr = em.grid();
    let cx = Context::new(&em, k, &gr, &md_p, &os_f, rt_p).expect("cx");
    let pt = gr.pt[0];
    for (i, &w) in om.iter().enumerate() {
        let st_r = StateR { omega: w };
        let st_c = StateC {
            omega: Cplx::new(w, 0.5),
            omega_r: w,
        };
        let mut r = Rec::new("EPS_FILE", i + 1);
        r.r(Ok(w))
            .r(cx.eps_rho_r(&st_r, pt))
            .r(cx.eps_t_r(&st_r, pt))
            .c(cx.eps_rho_c_st(&st_c, pt))
            .c(cx.eps_t_c_st(&st_c, pt));
        r.done(&mut out);
    }

    // RESTRICT_MODE, RESTRICT_END
    let fix = driver_dir().join("fixtures");
    let restrict_in =
        std::fs::read_to_string(fix.join("restrict.in")).expect("restrict.in");
    let mut g = new_gyre(&restrict_in);
    g.set_model(&data.0, &data.1, data.2).expect("set_model");
    for (i, scan) in ["scan_plain.txt", "scan_part.txt"].iter().enumerate() {
        let id = i + 1;
        let mut sc = g
            .get_par(ParSel {
                scan: true,
                ..ParSel::default()
            })
            .scan;
        sc[0].file = fix.join(scan).to_string_lossy().into_owned();
        g.set_par(None, None, None, None, None, None, Some(sc))
            .expect("set_par");
        let mut count = 0_i64;
        let mut rows = Vec::new();
        g.get_modes(0, &mut |md: &Mode<'_>| {
            count += 1;
            Rec::new("RESTRICT_MODE", id)
                .i(count)
                .i(i64::from(md.n_pg))
                .c(Ok(md.wave.omega))
                .done(&mut rows);
            Ok(0)
        })
        .unwrap_or_else(|e| panic!("get_modes {scan}: {e}"));
        out.extend(rows);
        Rec::new("RESTRICT_END", id).i(count).done(&mut out);
    }

    // XREF: MIN(MAX(x_ref, pt_i%x), pt_o%x) of wave_t (wave_m.fypp:226); a
    // NaN x_ref gives j_ref = 1 in the object order and n reversed. The
    // driver passes model_par so that osc_par is copied (#1359).
    let p = g.get_par(ParSel {
        model: true,
        scan: true,
        ..ParSel::default()
    });
    let mut sc = p.scan;
    sc[0].file = fix.join("scan_plain.txt").to_string_lossy().into_owned();
    let xrefs: [u64; 6] = [
        QNAN,
        0xFFF8_0000_0000_0000,
        0x8000_0000_0000_0000,
        0,
        0x3FE0_0000_0000_0000,
        0x3FF0_0000_0000_0000,
    ];
    for (i, &bits) in xrefs.iter().enumerate() {
        let id = i + 1;
        let mut os = p.osc.clone();
        os[0].x_ref = f64::from_bits(bits);
        g.set_par(
            Some(p.model.clone()),
            None,
            Some(os),
            None,
            None,
            None,
            Some(sc.clone()),
        )
        .expect("set_par");
        let mut count = 0_i64;
        let mut rows = Vec::new();
        g.get_modes(0, &mut |md: &Mode<'_>| {
            count += 1;
            Rec::new("XREF_MODE", id)
                .i(count)
                .i(i64::from(md.n_pg))
                .i(i64::try_from(md.wave.j_ref).expect("j_ref"))
                .c(Ok(md.wave.omega))
                .done(&mut rows);
            Ok(0)
        })
        .unwrap_or_else(|e| panic!("get_modes x_ref {bits:016X}: {e}"));
        out.extend(rows);
        Rec::new("XREF_END", id)
            .r(Ok(f64::from_bits(bits)))
            .i(count)
            .done(&mut out);
    }
    out
}

#[test]
fn site_rows_match_reference_bits() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/mesa_26_4_1_gyre_site_rows.tsv");
    let text = std::fs::read_to_string(&path).expect(
        "rows file (regenerate with the recipe in the driver directory)",
    );
    let want: Vec<&str> = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .collect();
    let got = generate();
    let bad: Vec<String> = got
        .iter()
        .zip(&want)
        .filter(|(g, w)| g != *w)
        .map(|(g, w)| format!("got  {g}\nwant {w}"))
        .collect();
    assert!(
        bad.is_empty() && got.len() == want.len(),
        "{} of {} rows differ (generated {}, reference {})\n{}",
        bad.len(),
        want.len(),
        got.len(),
        want.len(),
        bad.join("\n")
    );
    let count = |tag: &str| {
        want.iter()
            .filter(|l| l.split('\t').next() == Some(tag))
            .count()
    };
    assert_eq!(count("DELTA"), 4);
    assert_eq!(count("FREQ_SCALE"), 4);
    assert_eq!(count("SNAP"), 7);
    assert_eq!(count("EPS_FILE"), 12);
    assert_eq!(count("RESTRICT_MODE"), 6);
    assert_eq!(count("RESTRICT_END"), 2);
    assert_eq!(count("XREF_MODE"), 24);
    assert_eq!(count("XREF_END"), 6);
}
