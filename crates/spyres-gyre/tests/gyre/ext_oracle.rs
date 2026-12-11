// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of the MESA `26.4.1` GYRE `ext_real_m` and
//! `ext_complex_m` oracle (`benchmarks/fortran_mesa/gyre_ext_oracles/`,
//! driver linked against MESA's compiled `libgyre.a`).
//!
//! Each row carries its operands as (fraction, exponent) pairs, so the
//! replay rebuilds them with `ExtR::raw` / `ExtC::raw` and compares every
//! output fraction bit pattern and exponent exactly. Every row kind the
//! driver writes is consumed; an unknown kind fails the test.

use spyres_gyre::ext_complex::{self, ExtC};
use spyres_gyre::ext_real::{self, ExtR};
use spyres_gyre::fcomplex::Cplx;

const ORACLE_HEX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/gyre_ext_oracles/mesa_26_4_1_gyre_ext.hex"
));

/// Token cursor over one row.
struct Row<'a> {
    toks: Vec<&'a str>,
    pos: usize,
    line: usize,
}

impl<'a> Row<'a> {
    fn next(&mut self) -> &'a str {
        let t = self
            .toks
            .get(self.pos)
            .unwrap_or_else(|| panic!("line {}: row too short", self.line));
        self.pos += 1;
        t
    }
    fn r(&mut self) -> f64 {
        f64::from_bits(u64::from_str_radix(self.next(), 16).expect("hex"))
    }
    fn i(&mut self) -> i32 {
        self.next().parse().expect("integer")
    }
    fn rx(&mut self) -> ExtR {
        let f = self.r();
        ExtR::raw(f, self.i())
    }
    fn z(&mut self) -> Cplx {
        let re = self.r();
        Cplx::new(re, self.r())
    }
    fn cx(&mut self) -> ExtC {
        let f = self.z();
        ExtC::raw(f, self.i())
    }
    fn logicals(&mut self) -> Vec<bool> {
        self.next()
            .chars()
            .map(|c| match c {
                'T' => true,
                'F' => false,
                _ => panic!("line {}: bad logical", self.line),
            })
            .collect()
    }
    fn done(&self) {
        assert_eq!(
            self.pos,
            self.toks.len(),
            "line {}: trailing tokens",
            self.line
        );
    }
}

thread_local! {
    static FAILS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn fail(msg: String) {
    FAILS.with(|f| f.borrow_mut().push(msg));
}

fn check_r(line: usize, what: &str, got: f64, want: f64) {
    if got.to_bits() != want.to_bits() {
        fail(format!(
            "line {line} {what}: got {:016X}, want {:016X}",
            got.to_bits(),
            want.to_bits()
        ));
    }
}

fn check_rx(line: usize, what: &str, got: ExtR, want: ExtR) {
    check_r(line, what, got.f, want.f);
    if got.e != want.e {
        fail(format!(
            "line {line} {what}: exponent got {}, want {}",
            got.e, want.e
        ));
    }
}

fn check_z(line: usize, what: &str, got: Cplx, want: Cplx) {
    check_r(line, what, got.re, want.re);
    check_r(line, what, got.im, want.im);
}

fn check_cx(line: usize, what: &str, got: ExtC, want: ExtC) {
    check_z(line, what, got.f, want.f);
    if got.e != want.e {
        fail(format!(
            "line {line} {what}: exponent got {}, want {}",
            got.e, want.e
        ));
    }
}

/// Operand list the driver builds (`real_operands` / the complex loop) is
/// recovered from the unary rows in order, so `RP`/`CP` slices can be
/// rebuilt.
#[test]
#[allow(clippy::too_many_lines)]
fn ext_real_and_complex_match_libgyre_bit_for_bit() {
    let mut counts = std::collections::BTreeMap::<&str, usize>::new();
    let mut rops: Vec<ExtR> = Vec::new();
    let mut cops: Vec<ExtC> = Vec::new();

    for (idx, raw) in ORACLE_HEX.lines().enumerate() {
        let line = idx + 1;
        let raw = raw.trim();
        if raw.is_empty() || raw.starts_with('#') {
            continue;
        }
        let mut toks = raw.split_whitespace();
        let kind = toks.next().expect("kind");
        let mut row = Row {
            toks: toks.collect(),
            pos: 0,
            line,
        };
        match kind {
            "RR" => {
                let r = row.r();
                check_rx(line, "ext_rt(r)", ExtR::from_real(r), row.rx());
                let (f, e) = ext_real::split(r);
                check_rx(line, "split_", ExtR::raw(f, e), ExtR::from_real(r));
            }
            "RC" => {
                let c = row.z();
                check_rx(line, "ext_rt(c)", ExtR::from_cplx(c), row.rx());
            }
            "RU" => {
                let a = row.rx();
                rops.push(a);
                check_r(line, "real", a.to_real(), row.r());
                check_rx(line, "abs", a.abs(), row.rx());
                check_rx(line, "sqrt", a.sqrt(), row.rx());
                check_rx(line, "neg", a.negate(), row.rx());
                assert_eq!(a.valid(), row.logicals()[0], "line {line} valid");
                check_rx(
                    line,
                    "fraction/exponent",
                    ExtR::raw(a.fraction(), a.exponent()),
                    a,
                );
            }
            "RE" => {
                let a = row.rx();
                check_rx(line, "exp", a.exp(), row.rx());
            }
            "RB" => {
                let a = row.rx();
                let b = row.rx();
                check_rx(line, "plus", a.plus(b), row.rx());
                check_rx(line, "minus", a.minus(b), row.rx());
                check_rx(line, "times", a.times(b), row.rx());
                check_rx(line, "divide", a.divide(b), row.rx());
                let l = row.logicals();
                let got =
                    [a.ext_eq(b), a.neq(b), a.lt(b), a.gt(b), a.le(b), a.ge(b)];
                assert_eq!(got.as_slice(), l.as_slice(), "line {line} compare");
            }
            "RM" => {
                let a = row.rx();
                let b = row.rx();
                check_rx(line, "max", ExtR::max(a, b), row.rx());
                check_rx(line, "min", ExtR::min(a, b), row.rx());
            }
            "RP" => {
                let lo = usize::try_from(row.i()).expect("lo");
                let hi = usize::try_from(row.i()).expect("hi");
                check_rx(
                    line,
                    "product",
                    ext_real::product(&rops[lo - 1..hi]),
                    row.rx(),
                );
            }
            "CC" => {
                let c = row.z();
                check_cx(line, "ext_ct(c)", ExtC::from_cplx(c), row.cx());
                let (f, e) = ext_complex::split(c);
                check_cx(line, "split_", ExtC::raw(f, e), ExtC::from_cplx(c));
            }
            "CR" => {
                let r = row.r();
                check_cx(line, "ext_ct(r)", ExtC::from_real(r), row.cx());
            }
            "CI" => {
                let r = row.r();
                let i = row.r();
                check_cx(line, "ext_ct(r,i)", ExtC::from_parts(r, i), row.cx());
            }
            "CX" => {
                let rx = row.rx();
                check_cx(line, "ext_ct(rx)", ExtC::from_extr(rx), row.cx());
            }
            "CY" => {
                let rx = row.rx();
                let ix = row.rx();
                check_cx(
                    line,
                    "ext_ct(rx,ix)",
                    ExtC::from_extr_parts(rx, ix),
                    row.cx(),
                );
            }
            "CU" => {
                let a = row.cx();
                cops.push(a);
                check_z(line, "cmplx", a.to_cplx(), row.z());
                check_r(line, "real", a.to_real(), row.r());
                check_rx(line, "real_part", a.real_part(), row.rx());
                check_rx(line, "imag_part", a.imag_part(), row.rx());
                check_rx(line, "ext_rt(cx)", a.to_extr(), row.rx());
                check_rx(line, "abs", a.abs(), row.rx());
                check_cx(line, "sqrt", a.sqrt(), row.cx());
                check_cx(line, "conjg", a.conj(), row.cx());
                check_cx(line, "neg", a.negate(), row.cx());
                assert_eq!(a.valid(), row.logicals()[0], "line {line} valid");
            }
            "CE" => {
                let a = row.cx();
                check_cx(line, "exp", a.exp(), row.cx());
            }
            "CB" => {
                let a = row.cx();
                let b = row.cx();
                check_cx(line, "plus", a.plus(b), row.cx());
                check_cx(line, "minus", a.minus(b), row.cx());
                check_cx(line, "times", a.times(b), row.cx());
                check_cx(line, "divide", a.divide(b), row.cx());
                let l = row.logicals();
                assert_eq!(
                    [a.ext_eq(b), a.neq(b)].as_slice(),
                    l.as_slice(),
                    "line {line} compare"
                );
            }
            "CP" => {
                let lo = usize::try_from(row.i()).expect("lo");
                let hi = usize::try_from(row.i()).expect("hi");
                check_cx(
                    line,
                    "product",
                    ext_complex::product(&cops[lo - 1..hi]),
                    row.cx(),
                );
            }
            other => panic!("line {line}: unknown row kind {other}"),
        }
        row.done();
        *counts.entry(kind).or_default() += 1;
    }

    let fails = FAILS.with(|f| f.borrow().clone());
    assert!(
        fails.is_empty(),
        "{} mismatches; first 40:\n{}",
        fails.len(),
        fails
            .iter()
            .take(40)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );

    let expect = [
        ("RR", 18),
        ("RC", 20),
        ("RU", 60),
        ("RE", 18),
        ("RB", 3600),
        ("RM", 3600),
        ("RP", 40),
        ("CC", 20),
        ("CR", 18),
        ("CI", 162),
        ("CX", 60),
        ("CY", 720),
        ("CU", 52),
        ("CE", 22),
        ("CB", 2704),
        ("CP", 36),
    ];
    for (k, n) in expect {
        assert_eq!(counts.get(k).copied().unwrap_or(0), n, "row count for {k}");
    }
    assert_eq!(counts.len(), expect.len(), "row kinds");
}
