// SPDX-License-Identifier: GPL-3.0-only
//! Exact bit-for-bit regression tests against frozen `spyres-gyre` (`#4166`).
//!
//! Covers:
//! 1. Same model and settings -> every kept mode matches frozen `spyres-gyre`
//!    bit-for-bit in frequency (`freq("HZ").re`), growth rate
//!    (`freq("HZ").im`), and node counts (`n_p`, `n_g`, `n_pg`).
//! 2. `max_modes = None` and `max_modes = Some(total + 5)` return all modes
//!    bit-for-bit identically to frozen `spyres-gyre`.
//! 3. `max_modes = Some(3)` (the `gyre_in_mesa_spb` `x_integer_ctrl(2) = 3`
//!    setting passed via `GyreMesa::get_modes_limited`) returns exactly the
//!    first 3 modes bit-for-bit identically to the unlimited oracle.

#![forbid(unsafe_code)]

use std::path::PathBuf;

/// Bit-exact mode summary for parity comparison.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ModeBits {
    n_p: i32,
    n_g: i32,
    n_pg: i32,
    freq_re_bits: u64,
    freq_im_bits: u64,
}

fn parse_f(s: &str) -> f64 {
    s.replace(['D', 'd'], "e").parse().expect("real")
}

/// Loads a `.gyre` pulsation file (`n M R L version`, then `k` and 18 cols).
fn load_model(path: &std::path::Path) -> (Vec<f64>, Vec<Vec<f64>>, i32) {
    let text = std::fs::read_to_string(path).expect("read .gyre model");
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

fn histories_dir() -> PathBuf {
    if let Some(v) = std::env::var_os("SPYRES_HISTORIES_DIR") {
        return PathBuf::from(v);
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join(".cache/spyres/mesa_histories");
    }
    panic!("cannot locate mesa_histories (set SPYRES_HISTORIES_DIR)");
}

fn spb_inputs() -> (String, PathBuf) {
    let gin_path = spyres_utils::resolve_mesa_test_inputs_dir()
        .join("star/test_suite/gyre_in_mesa_spb/gyre.in");
    assert!(
        gin_path.is_file(),
        "missing MESA 26.4.1 gyre_in_mesa_spb/gyre.in: {}",
        gin_path.display()
    );
    let model_path = histories_dir().join(
        "runs/star/gyre_in_mesa_spb/pulse_tap/models/\
         gyre_eval_000001_step_0000002.gyre",
    );
    assert!(
        model_path.is_file(),
        "missing gyre_in_mesa_spb pulse_tap model: {}",
        model_path.display()
    );
    let gin = std::fs::read_to_string(&gin_path).expect("read spb gyre.in");
    (gin, model_path)
}

fn run_frozen(
    gyre_in: &str,
    global: &[f64],
    rows: &[Vec<f64>],
    version: i32,
    l: i32,
) -> Vec<ModeBits> {
    use spyres_const as c;
    let mut g = spyres_gyre::mesa::GyreMesa::init(gyre_in).expect("init");
    g.set_constant("G_GRAVITY", c::STANDARD_CGRAV).unwrap();
    g.set_constant("C_LIGHT", c::CLIGHT).unwrap();
    g.set_constant("A_RADIATION", c::CRAD).unwrap();
    g.set_constant("M_SUN", c::MSUN).unwrap();
    g.set_constant("R_SUN", c::RSUN).unwrap();
    g.set_constant("L_SUN", c::LSUN).unwrap();
    g.set_constant_str("GYRE_DIR", "mesa/gyre/gyre").unwrap();
    g.set_model(global, rows, version).expect("set_model");
    let mut out = Vec::new();
    g.get_modes(l, &mut |md| {
        let freq = md.freq("HZ")?;
        out.push(ModeBits {
            n_p: md.n_p,
            n_g: md.n_g,
            n_pg: md.n_pg,
            freq_re_bits: freq.re.to_bits(),
            freq_im_bits: freq.im.to_bits(),
        });
        Ok(0)
    })
    .expect("frozen get_modes");
    out
}

fn run_next(
    gyre_in: &str,
    global: &[f64],
    rows: &[Vec<f64>],
    version: i32,
    l: i32,
    max_modes: Option<usize>,
) -> Vec<ModeBits> {
    use spyres_const as c;
    let mut g = spyres_next_gyre::mesa::GyreMesa::init(gyre_in).expect("init");
    g.set_constant("G_GRAVITY", c::STANDARD_CGRAV).unwrap();
    g.set_constant("C_LIGHT", c::CLIGHT).unwrap();
    g.set_constant("A_RADIATION", c::CRAD).unwrap();
    g.set_constant("M_SUN", c::MSUN).unwrap();
    g.set_constant("R_SUN", c::RSUN).unwrap();
    g.set_constant("L_SUN", c::LSUN).unwrap();
    g.set_constant_str("GYRE_DIR", "mesa/gyre/gyre").unwrap();
    g.set_model(global, rows, version).expect("set_model");
    let mut out = Vec::new();
    g.get_modes_limited(l, max_modes, &mut |md| {
        let freq = md.freq("HZ")?;
        out.push(ModeBits {
            n_p: md.n_p,
            n_g: md.n_g,
            n_pg: md.n_pg,
            freq_re_bits: freq.re.to_bits(),
            freq_im_bits: freq.im.to_bits(),
        });
        Ok(0)
    })
    .expect("next get_modes_limited");
    out
}

#[test]
fn spb_matches_frozen_oracle_bit_for_bit_and_mode_limits() {
    spyres_math::math_init();
    let (gin, model_path) = spb_inputs();
    let (global, rows, version) = load_model(&model_path);

    let oracle = run_frozen(&gin, &global, &rows, version, 1);
    assert!(
        oracle.len() > 3,
        "expected >3 spb modes to test early-stop, got {}",
        oracle.len()
    );

    // max_modes = None returns all modes bit-for-bit identically to oracle.
    let got_none = run_next(&gin, &global, &rows, version, 1, None);
    assert_eq!(
        got_none, oracle,
        "max_modes=None differs from frozen oracle"
    );

    // max_modes > total returns all modes bit-for-bit identically to oracle.
    let over_limit = oracle.len() + 5;
    let got_over = run_next(&gin, &global, &rows, version, 1, Some(over_limit));
    assert_eq!(
        got_over, oracle,
        "max_modes=Some({over_limit}) differs from frozen oracle"
    );

    // max_modes = Some(3) (gyre_in_mesa_spb x_integer_ctrl(2) = 3) returns
    // the exact first 3 modes bit-for-bit identically to the oracle prefix.
    let got_cap3 = run_next(&gin, &global, &rows, version, 1, Some(3));
    assert_eq!(
        got_cap3,
        oracle[..3].to_vec(),
        "max_modes=Some(3) differs from frozen oracle prefix"
    );
}
