// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted branch, kernel, operator, and serde coverage tests for
//! `spyres-autodiff` (`COV3c-1`, Refs #345).

use std::fmt;

use serde::de::{self, DeserializeSeed, SeqAccess, Visitor};
use serde::ser::SerializeTuple;
use serde::{Deserialize, Serialize, Serializer};
use spyres_autodiff::kernels::{
    binary_pow, unary_abs, unary_acos, unary_acosh, unary_acospi, unary_asin,
    unary_asinh, unary_asinpi, unary_atan, unary_atanh, unary_atanpi, unary_cos,
    unary_cosh, unary_cospi, unary_exp, unary_exp10, unary_expm1, unary_log,
    unary_log10, unary_log1p, unary_log2, unary_pow_scalar, unary_powm1,
    unary_pown, unary_rpow_scalar, unary_safe_log, unary_safe_log10,
    unary_safe_sqrt, unary_sign, unary_sin, unary_sinh, unary_sinpi, unary_sqrt,
    unary_tan, unary_tanh, unary_tanpi,
};
use spyres_autodiff::kernels3::{
    unary3_pown, unary3_safe_log, unary3_safe_log10, unary3_safe_sqrt,
};
use spyres_autodiff::{
    arrays_have_nan, AutoDiffReal1VarOrder1, AutoDiffReal2VarOrder1,
    AutoDiffReal2VarOrder2, AutoDiffReal2VarOrder3,
};
use spyres_const::{LN10, PI};
use spyres_math::{
    acos, acosh, asin, asinh, atan, atanh, cos, cosh, cospi, exp, exp10, expm1,
    f_sqrt_mesa, log, log10, log1p, log2, pow, sin, sinh, sinpi, tan, tanh, tanpi,
};

fn pow_u32(base: f64, exp_n: u32) -> f64 {
    let mut out = 1.0;
    for _ in 0..exp_n {
        out *= base;
    }
    out
}

fn assert_near(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

#[test]
fn kernels_smooth_unary_match_finite_differences() {
    type KernelSpec = (&'static str, fn(f64) -> (f64, f64, f64), f64, fn(f64) -> f64);

    let specs: &[KernelSpec] = &[
        ("sqrt", unary_sqrt, 0.7, f_sqrt_mesa),
        ("exp", unary_exp, 0.4, exp),
        ("expm1", unary_expm1, 0.4, expm1),
        ("exp10", unary_exp10, 0.3, exp10),
        ("powm1", unary_powm1, 1.7, |x| 1.0 / x),
        ("log", unary_log, 1.6, log),
        ("log1p", unary_log1p, 0.4, log1p),
        ("log10", unary_log10, 1.6, log10),
        ("log2", unary_log2, 1.6, log2),
        ("sin", unary_sin, 0.6, sin),
        ("cos", unary_cos, 0.6, cos),
        ("tan", unary_tan, 0.4, tan),
        ("sinpi", unary_sinpi, 0.2, sinpi),
        ("cospi", unary_cospi, 0.2, cospi),
        ("tanpi", unary_tanpi, 0.15, tanpi),
        ("sinh", unary_sinh, 0.5, sinh),
        ("cosh", unary_cosh, 0.5, cosh),
        ("tanh", unary_tanh, 0.5, tanh),
        ("asin", unary_asin, 0.4, asin),
        ("acos", unary_acos, 0.4, acos),
        ("atan", unary_atan, 0.6, atan),
        ("asinpi", unary_asinpi, 0.4, |x| asin(x) / PI),
        ("acospi", unary_acospi, 0.4, |x| acos(x) / PI),
        ("atanpi", unary_atanpi, 0.6, |x| atan(x) / PI),
        ("asinh", unary_asinh, 0.7, asinh),
        ("acosh", unary_acosh, 1.7, acosh),
        ("atanh", unary_atanh, 0.4, atanh),
    ];

    let step_h = 1.0e-5;
    for &(name, kernel, x_val, ref_fn) in specs {
        let (f_val, d1_val, d2_val) = kernel(x_val);
        let f_plus = ref_fn(x_val + step_h);
        let f_zero = ref_fn(x_val);
        let f_minus = ref_fn(x_val - step_h);
        let fd1 = (f_plus - f_minus) / (2.0 * step_h);
        let fd2 = (f_plus - 2.0 * f_zero + f_minus) / (step_h * step_h);
        assert_near(f_val, f_zero, 1.0e-13, &format!("{name}.val"));
        assert_near(d1_val, fd1, 1.0e-7, &format!("{name}.d1"));
        assert_near(d2_val, fd2, 1.0e-5, &format!("{name}.d2"));
    }

    let (pf, pd1, pd2) = unary_pow_scalar(1.7, 2.5);
    assert_near(pf, pow(1.7, 2.5), 1.0e-13, "pow_scalar.val");
    assert_near(pd1, 2.5 * pow(1.7, 1.5), 1.0e-12, "pow_scalar.d1");
    assert_near(pd2, 2.5 * 1.5 * pow(1.7, 0.5), 1.0e-12, "pow_scalar.d2");

    let base = 2.3_f64;
    let expo = 1.4_f64;
    let (rf, rd1, rd2) = unary_rpow_scalar(base, expo);
    let ln_b = log(base);
    assert_near(rf, pow(base, expo), 1.0e-13, "rpow_scalar.val");
    assert_near(rd1, rf * ln_b, 1.0e-12, "rpow_scalar.d1");
    assert_near(rd2, rf * ln_b * ln_b, 1.0e-12, "rpow_scalar.d2");
}

#[test]
fn kernels_sign_and_abs_handle_signed_inputs() {
    assert_eq!(unary_sign(2.5), (1.0, 0.0, 0.0));
    assert_eq!(unary_sign(-2.5), (-1.0, 0.0, 0.0));
    assert_eq!(unary_abs(2.5), (2.5, 1.0, 0.0));
    assert_eq!(unary_abs(-2.5), (2.5, -1.0, 0.0));
}

#[test]
fn kernels_safe_sqrt_branches_cover_positive_nonpositive_and_nan() {
    let (v, d1, d2) = unary_safe_sqrt(2.25);
    assert_near(v, 1.5, 1.0e-14, "safe_sqrt(+).val");
    assert_near(d1, 1.0 / 3.0, 1.0e-14, "safe_sqrt(+).d1");
    assert_near(d2, -0.25 / (2.25 * 1.5), 1.0e-14, "safe_sqrt(+).d2");

    assert_eq!(unary_safe_sqrt(0.0), (0.0, 0.0, 0.0));
    assert_eq!(unary_safe_sqrt(-1.0), (0.0, 0.0, 0.0));

    let (vn, d1n, d2n) = unary_safe_sqrt(f64::NAN);
    assert!(vn.is_nan() && d1n.is_nan() && d2n.is_nan());
}

#[test]
fn kernels_safe_log_branches_cover_active_clamped_and_nan() {
    let (lv, ld1, ld2) = unary_safe_log(2.5);
    assert_near(lv, log(2.5), 1.0e-14, "safe_log(+).val");
    assert_near(ld1, 0.4, 1.0e-14, "safe_log(+).d1");
    assert_near(ld2, -0.16, 1.0e-14, "safe_log(+).d2");

    let (c0, cd1, cd2) = unary_safe_log(0.0);
    assert!(c0.is_finite() && c0 < -100.0);
    assert_eq!((cd1, cd2), (0.0, 0.0));
    assert_eq!(unary_safe_log(-1.0), (c0, 0.0, 0.0));
    let (nan_val, nan_d1, nan_d2) = unary_safe_log(f64::NAN);
    assert!(nan_val.is_finite() && (nan_d1, nan_d2) == (0.0, 0.0));

    let (l10, d1_10, d2_10) = unary_safe_log10(2.5);
    assert_near(l10, log10(2.5), 1.0e-14, "safe_log10(+).val");
    assert_near(
        d1_10,
        1.0 / (2.5 * LN10),
        1.0e-14,
        "safe_log10(+).d1",
    );
    assert_near(
        d2_10,
        -1.0 / (6.25 * LN10),
        1.0e-14,
        "safe_log10(+).d2",
    );

    let (c10, c10_d1, c10_d2) = unary_safe_log10(0.0);
    assert!(c10.is_finite() && c10 < -50.0);
    assert_eq!((c10_d1, c10_d2), (0.0, 0.0));
    assert_eq!(unary_safe_log10(-2.0), (c10, 0.0, 0.0));
    let (l10_nan, d1_nan, d2_nan) = unary_safe_log10(f64::NAN);
    assert!(l10_nan.is_finite() && (d1_nan, d2_nan) == (0.0, 0.0));
}

#[test]
fn kernels_pown_matches_exact_derivatives_for_orders_2_through_9() {
    let x_val = 1.35_f64;
    for order in 2_u32..=9 {
        let nf = f64::from(order);
        let (f_val, d1_val, d2_val) = unary_pown(x_val, order);
        assert_near(f_val, pow_u32(x_val, order), 1.0e-13, &format!("pown({order}).val"));
        assert_near(d1_val, nf * pow_u32(x_val, order - 1), 1.0e-12, &format!("pown({order}).d1"));
        assert_near(
            d2_val,
            nf * (nf - 1.0) * pow_u32(x_val, order - 2),
            1.0e-11,
            &format!("pown({order}).d2"),
        );
    }
}

#[test]
fn kernels_binary_pow_matches_analytic_partials() {
    let x_val = 1.7_f64;
    let y_val = 2.3_f64;
    let (primal, dx, dy, dxx, dxy, dyy) = binary_pow(x_val, y_val);
    let ln_x = log(x_val);
    let v_pow = pow(x_val, y_val);
    assert_near(primal, v_pow, 1.0e-13, "binary_pow.f");
    assert_near(dx, y_val * pow(x_val, y_val - 1.0), 1.0e-12, "binary_pow.fx");
    assert_near(dy, v_pow * ln_x, 1.0e-12, "binary_pow.fy");
    assert_near(dxx, y_val * (y_val - 1.0) * pow(x_val, y_val - 2.0), 1.0e-12, "binary_pow.fxx");
    assert_near(
        dxy,
        pow(x_val, y_val - 1.0) * (1.0 + y_val * ln_x),
        1.0e-12,
        "binary_pow.fxy",
    );
    assert_near(dyy, v_pow * ln_x * ln_x, 1.0e-12, "binary_pow.fyy");
}

#[test]
fn kernels3_safe_domain_guards_handle_clamped_and_nan_inputs() {
    assert_eq!(unary3_safe_sqrt(-1.0), (0.0, 0.0, 0.0, 0.0));
    let (sn, sd1, sd2, sd3) = unary3_safe_sqrt(f64::NAN);
    assert!(sn.is_nan() && sd1.is_nan() && sd2.is_nan() && sd3.is_nan());

    let (cl, cl1, cl2, cl3) = unary3_safe_log(0.0);
    assert!(cl.is_finite() && cl < -100.0);
    assert_eq!((cl1, cl2, cl3), (0.0, 0.0, 0.0));

    let (cl10, cl10_1, cl10_2, cl10_3) = unary3_safe_log10(0.0);
    assert!(cl10.is_finite() && cl10 < -50.0);
    assert_eq!((cl10_1, cl10_2, cl10_3), (0.0, 0.0, 0.0));
}

#[test]
fn kernels3_pown_matches_exact_derivatives_for_orders_2_through_9() {
    let x_val = 1.3_f64;
    for order in 2_u32..=9 {
        let nf = f64::from(order);
        let (f_val, d1_val, d2_val, d3_val) = unary3_pown(x_val, order);
        assert_near(f_val, pow_u32(x_val, order), 1.0e-13, &format!("pown3({order}).val"));
        assert_near(d1_val, nf * pow_u32(x_val, order - 1), 1.0e-12, &format!("pown3({order}).d1"));
        assert_near(
            d2_val,
            nf * (nf - 1.0) * pow_u32(x_val, order - 2),
            1.0e-11,
            &format!("pown3({order}).d2"),
        );
        let d3_exp = if order >= 3 {
            nf * (nf - 1.0) * (nf - 2.0) * pow_u32(x_val, order - 3)
        } else {
            0.0
        };
        assert_near(d3_val, d3_exp, 1.0e-10, &format!("pown3({order}).d3"));
    }
}

#[test]
fn support_arrays_have_nan_handles_small_and_large_arrays() {
    assert!(!arrays_have_nan(1.0, &[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]));
    assert!(arrays_have_nan(f64::NAN, &[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]));
    assert!(arrays_have_nan(1.0, &[1.0, f64::NAN, 3.0], &[4.0, 5.0, 6.0]));
    assert!(arrays_have_nan(1.0, &[1.0, 2.0, 3.0], &[4.0, 5.0, f64::NAN]));

    assert!(!arrays_have_nan(
        1.0,
        &[1.0, 2.0, 3.0, 4.0, 5.0],
        &[6.0, 7.0, 8.0, 9.0, 10.0],
    ));
    assert!(arrays_have_nan(
        f64::NAN,
        &[1.0, 2.0, 3.0, 4.0, 5.0],
        &[6.0, 7.0, 8.0, 9.0, 10.0],
    ));
    assert!(arrays_have_nan(
        1.0,
        &[1.0, f64::NAN, 3.0, 4.0, 5.0],
        &[6.0, 7.0, 8.0, 9.0, 10.0],
    ));
    assert!(arrays_have_nan(
        1.0,
        &[1.0, 2.0, 3.0, 4.0, f64::NAN],
        &[6.0, 7.0, 8.0, 9.0, 10.0],
    ));
    assert!(arrays_have_nan(
        1.0,
        &[1.0, 2.0, 3.0, 4.0, 5.0],
        &[6.0, 7.0, 8.0, 9.0, f64::NAN],
    ));
}

#[derive(Debug)]
struct SerError(String);

impl fmt::Display for SerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SerError {}

impl serde::ser::Error for SerError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

impl de::Error for SerError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

struct VecTupleSerializer {
    buf: Vec<f64>,
}

impl Serializer for &mut VecTupleSerializer {
    type Ok = ();
    type Error = SerError;
    type SerializeSeq = serde::ser::Impossible<(), SerError>;
    type SerializeTuple = Self;
    type SerializeTupleStruct = serde::ser::Impossible<(), SerError>;
    type SerializeTupleVariant = serde::ser::Impossible<(), SerError>;
    type SerializeMap = serde::ser::Impossible<(), SerError>;
    type SerializeStruct = serde::ser::Impossible<(), SerError>;
    type SerializeStructVariant = serde::ser::Impossible<(), SerError>;

    fn serialize_f64(self, v: f64) -> Result<Self::Ok, Self::Error> {
        self.buf.push(v);
        Ok(())
    }

    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        Ok(self)
    }

    fn serialize_bool(self, _v: bool) -> Result<(), Self::Error> {
        Err(SerError("unexpected bool".into()))
    }
    fn serialize_i8(self, _v: i8) -> Result<(), Self::Error> {
        Err(SerError("unexpected i8".into()))
    }
    fn serialize_i16(self, _v: i16) -> Result<(), Self::Error> {
        Err(SerError("unexpected i16".into()))
    }
    fn serialize_i32(self, _v: i32) -> Result<(), Self::Error> {
        Err(SerError("unexpected i32".into()))
    }
    fn serialize_i64(self, _v: i64) -> Result<(), Self::Error> {
        Err(SerError("unexpected i64".into()))
    }
    fn serialize_u8(self, _v: u8) -> Result<(), Self::Error> {
        Err(SerError("unexpected u8".into()))
    }
    fn serialize_u16(self, _v: u16) -> Result<(), Self::Error> {
        Err(SerError("unexpected u16".into()))
    }
    fn serialize_u32(self, _v: u32) -> Result<(), Self::Error> {
        Err(SerError("unexpected u32".into()))
    }
    fn serialize_u64(self, _v: u64) -> Result<(), Self::Error> {
        Err(SerError("unexpected u64".into()))
    }
    fn serialize_f32(self, _v: f32) -> Result<(), Self::Error> {
        Err(SerError("unexpected f32".into()))
    }
    fn serialize_char(self, _v: char) -> Result<(), Self::Error> {
        Err(SerError("unexpected char".into()))
    }
    fn serialize_str(self, _v: &str) -> Result<(), Self::Error> {
        Err(SerError("unexpected str".into()))
    }
    fn serialize_bytes(self, _v: &[u8]) -> Result<(), Self::Error> {
        Err(SerError("unexpected bytes".into()))
    }
    fn serialize_none(self) -> Result<(), Self::Error> {
        Err(SerError("unexpected none".into()))
    }
    fn serialize_some<T: ?Sized + Serialize>(self, _v: &T) -> Result<(), Self::Error> {
        Err(SerError("unexpected some".into()))
    }
    fn serialize_unit(self) -> Result<(), Self::Error> {
        Err(SerError("unexpected unit".into()))
    }
    fn serialize_unit_struct(self, _name: &'static str) -> Result<(), Self::Error> {
        Err(SerError("unexpected unit_struct".into()))
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
    ) -> Result<(), Self::Error> {
        Err(SerError("unexpected unit_variant".into()))
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _value: &T,
    ) -> Result<(), Self::Error> {
        Err(SerError("unexpected newtype_struct".into()))
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<(), Self::Error> {
        Err(SerError("unexpected newtype_variant".into()))
    }
    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Err(SerError("unexpected seq".into()))
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Err(SerError("unexpected tuple_struct".into()))
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Err(SerError("unexpected tuple_variant".into()))
    }
    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Err(SerError("unexpected map".into()))
    }
    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Err(SerError("unexpected struct".into()))
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Err(SerError("unexpected struct_variant".into()))
    }
}

impl SerializeTuple for &mut VecTupleSerializer {
    type Ok = ();
    type Error = SerError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        value.serialize(&mut **self)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
}

struct F64Deserializer(f64);

impl<'de> de::Deserializer<'de> for F64Deserializer {
    type Error = SerError;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_f64(self.0)
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map struct enum identifier ignored_any
    }
}

struct SliceSeqDeserializer<'a> {
    items: &'a [f64],
    pos: usize,
    as_unit: bool,
}

impl<'de> SeqAccess<'de> for &mut SliceSeqDeserializer<'_> {
    type Error = SerError;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, Self::Error> {
        if self.pos >= self.items.len() {
            return Ok(None);
        }
        let val = self.items[self.pos];
        self.pos += 1;
        seed.deserialize(F64Deserializer(val)).map(Some)
    }
}

impl<'de> de::Deserializer<'de> for &mut SliceSeqDeserializer<'_> {
    type Error = SerError;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        if self.as_unit {
            visitor.visit_unit()
        } else {
            visitor.visit_seq(self)
        }
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map struct enum identifier ignored_any
    }
}

#[test]
fn order1_constructors_unary_methods_and_d1vals_work() {
    let zero_dual = AutoDiffReal2VarOrder1::zero();
    let default_dual = AutoDiffReal2VarOrder1::default();
    assert_eq!(zero_dual.val, 0.0);
    assert_eq!(default_dual.d1, [0.0, 0.0]);

    let const_dual = AutoDiffReal2VarOrder1::from(3.5);
    assert_eq!(const_dual.val, 3.5);
    assert_eq!(const_dual.d1, [0.0, 0.0]);

    let var_x = AutoDiffReal2VarOrder1::independent(2.0, 0);
    let var_y = AutoDiffReal2VarOrder1::independent(3.0, 1);
    let expr = var_x * 2.0 + var_y;
    assert_near(expr.ln().val, log(7.0), 1.0e-14, "ln.val");
    assert_near(expr.ln().d1val1(), 2.0 / 7.0, 1.0e-14, "ln.d1val1");
    assert_near(expr.ln().d1val2(), 1.0 / 7.0, 1.0e-14, "ln.d1val2");

    let rec = expr.recip();
    assert_near(rec.val, 1.0 / 7.0, 1.0e-14, "recip.val");
    assert_near(rec.d1val1(), -2.0 / 49.0, 1.0e-14, "recip.d1val1");

    let sin_dual = expr.apply_unary(unary_sin);
    assert_near(sin_dual.val, sin(7.0), 1.0e-14, "apply_unary.val");
    assert_near(sin_dual.d1val1(), 2.0 * cos(7.0), 1.0e-14, "apply_unary.d1val1");
}

#[test]
fn order1_serde_roundtrip_and_error_paths_work() {
    let orig = AutoDiffReal2VarOrder1::new(1.5, [-2.25, 4.75]);
    let mut ser = VecTupleSerializer { buf: Vec::new() };
    orig.serialize(&mut ser).expect("serialize succeeds");
    assert_eq!(ser.buf, vec![1.5, -2.25, 4.75]);

    let mut de_ok = SliceSeqDeserializer {
        items: &ser.buf,
        pos: 0,
        as_unit: false,
    };
    let back = AutoDiffReal2VarOrder1::deserialize(&mut de_ok).expect("deserialize succeeds");
    assert_eq!(back.val, 1.5);
    assert_eq!(back.d1, [-2.25, 4.75]);

    let mut de_empty = SliceSeqDeserializer {
        items: &[],
        pos: 0,
        as_unit: false,
    };
    assert!(AutoDiffReal2VarOrder1::deserialize(&mut de_empty).is_err());

    let mut de_short = SliceSeqDeserializer {
        items: &[1.5],
        pos: 0,
        as_unit: false,
    };
    assert!(AutoDiffReal2VarOrder1::deserialize(&mut de_short).is_err());

    let mut de_unit = SliceSeqDeserializer {
        items: &[],
        pos: 0,
        as_unit: true,
    };
    let err = AutoDiffReal2VarOrder1::deserialize(&mut de_unit).expect_err("non-seq should fail");
    assert!(err.to_string().contains("DualOrder1<2> tuple of 3 f64s"));
}

#[test]
fn order2_binary_op_apply_unary_ops_and_powers_match_analytic_partials() {
    let var_x = AutoDiffReal2VarOrder2::var1(1.7);
    let var_y = AutoDiffReal2VarOrder2::var2(2.3);
    let (primal, dx, dy, dxx, dxy, dyy) = binary_pow(var_x.val, var_y.val);
    let combined = var_x.make_binary_operator(var_y, primal, dx, dy, dxx, dxy, dyy);
    let direct = var_x.pow(var_y);
    assert_near(combined.val, direct.val, 1.0e-13, "make_binary.val");
    assert_near(combined.d1val1, direct.d1val1, 1.0e-12, "make_binary.d1x");
    assert_near(combined.d1val2, direct.d1val2, 1.0e-12, "make_binary.d1y");
    assert_near(combined.d2val1, direct.d2val1, 1.0e-11, "make_binary.d2x");
    assert_near(
        combined.d1val1_d1val2,
        direct.d1val1_d1val2,
        1.0e-11,
        "make_binary.d1xy",
    );
    assert_near(combined.d2val2, direct.d2val2, 1.0e-11, "make_binary.d2y");

    let exp_dual = (var_x - var_y).apply_unary(unary_exp);
    let e_val = exp(1.7_f64 - 2.3_f64);
    assert_near(exp_dual.val, e_val, 1.0e-14, "order2.apply_unary.val");
    assert_near(exp_dual.d1val1, e_val, 1.0e-14, "order2.apply_unary.d1x");
    assert_near(exp_dual.d1val2, -e_val, 1.0e-14, "order2.apply_unary.d1y");

    let const_dual = AutoDiffReal2VarOrder2::from(2.5);
    assert_eq!(const_dual.val, 2.5);
    assert_near(var_x.pow4().val, pow_u32(1.7, 4), 1.0e-13, "pow4");
    assert_near(var_x.pow6().val, pow_u32(1.7, 6), 1.0e-12, "pow6");
    assert_near(var_x.pow7().val, pow_u32(1.7, 7), 1.0e-12, "pow7");
    assert_near(var_x.pow8().val, pow_u32(1.7, 8), 1.0e-11, "pow8");

    assert_near(var_y.dim(var_x).val, 0.6, 1.0e-14, "dim");
    assert_near(var_y.dim_scalar(1.5).val, 0.8, 1.0e-14, "dim_scalar");
    assert_near(
        AutoDiffReal2VarOrder2::dim_real_self(3.0, var_x).val,
        1.3,
        1.0e-14,
        "dim_real_self",
    );
}

#[test]
fn overloads_gen_order1_n1_and_n2_cover_comparisons_and_int_ops() {
    let mut a1 = AutoDiffReal1VarOrder1::independent(2.5, 0);
    let b1 = AutoDiffReal1VarOrder1::independent(4.0, 0);
    assert!(a1.neq_self(&b1));
    assert!(AutoDiffReal1VarOrder1::neq_real_dp_self(1.0, &a1));
    assert!(a1.neq_self_real_dp(1.0));
    assert!(AutoDiffReal1VarOrder1::neq_int_self(1, &a1));
    assert!(a1.neq_self_int(1));
    assert!(b1.greater_self(&a1));
    assert!(AutoDiffReal1VarOrder1::greater_real_dp_self(3.0, &a1));
    assert!(a1.greater_self_real_dp(2.0));
    assert!(AutoDiffReal1VarOrder1::greater_int_self(3, &a1));
    assert!(a1.greater_self_int(2));
    assert!(a1.less_self(&b1));
    assert!(AutoDiffReal1VarOrder1::less_real_dp_self(2.0, &a1));
    assert!(a1.less_self_real_dp(3.0));
    assert!(AutoDiffReal1VarOrder1::less_int_self(2, &a1));
    assert!(a1.less_self_int(3));
    assert!(a1.leq_self(&b1));
    assert!(AutoDiffReal1VarOrder1::leq_real_dp_self(2.5, &a1));
    assert!(a1.leq_self_real_dp(2.5));
    assert!(AutoDiffReal1VarOrder1::leq_int_self(2, &a1));
    assert!(a1.leq_self_int(3));
    assert!(b1.geq_self(&a1));
    assert!(AutoDiffReal1VarOrder1::geq_real_dp_self(3.0, &a1));
    assert!(a1.geq_self_real_dp(2.5));
    assert!(AutoDiffReal1VarOrder1::geq_int_self(3, &a1));
    assert!(a1.geq_self_int(2));
    assert_eq!(a1.max_self_int(3).val, 3.0);
    assert_eq!(AutoDiffReal1VarOrder1::max_int_self(2, a1).val, 2.5);
    assert_eq!(a1.min_self_int(2).val, 2.0);
    assert_eq!(AutoDiffReal1VarOrder1::min_int_self(3, a1).val, 2.5);
    a1.assign_from_int(7);
    assert_eq!(a1.val, 7.0);

    let mut a2 = AutoDiffReal2VarOrder1::independent(2.5, 0);
    let b2 = AutoDiffReal2VarOrder1::independent(4.0, 1);
    assert!(a2.neq_self(&b2));
    assert!(AutoDiffReal2VarOrder1::neq_real_dp_self(1.0, &a2));
    assert!(a2.neq_self_real_dp(1.0));
    assert!(AutoDiffReal2VarOrder1::neq_int_self(1, &a2));
    assert!(a2.neq_self_int(1));
    assert!(b2.greater_self(&a2));
    assert!(AutoDiffReal2VarOrder1::greater_real_dp_self(3.0, &a2));
    assert!(a2.greater_self_real_dp(2.0));
    assert!(AutoDiffReal2VarOrder1::greater_int_self(3, &a2));
    assert!(a2.greater_self_int(2));
    assert!(a2.less_self(&b2));
    assert!(AutoDiffReal2VarOrder1::less_real_dp_self(2.0, &a2));
    assert!(a2.less_self_real_dp(3.0));
    assert!(AutoDiffReal2VarOrder1::less_int_self(2, &a2));
    assert!(a2.less_self_int(3));
    assert!(a2.leq_self(&b2));
    assert!(AutoDiffReal2VarOrder1::leq_real_dp_self(2.5, &a2));
    assert!(a2.leq_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder1::leq_int_self(2, &a2));
    assert!(a2.leq_self_int(3));
    assert!(b2.geq_self(&a2));
    assert!(AutoDiffReal2VarOrder1::geq_real_dp_self(3.0, &a2));
    assert!(a2.geq_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder1::geq_int_self(3, &a2));
    assert!(a2.geq_self_int(2));
    assert_eq!(a2.max_self_int(3).val, 3.0);
    assert_eq!(AutoDiffReal2VarOrder1::max_int_self(2, a2).val, 2.5);
    assert_eq!(a2.min_self_int(2).val, 2.0);
    assert_eq!(AutoDiffReal2VarOrder1::min_int_self(3, a2).val, 2.5);
    assert_eq!(a2.dim_self_int(2).val, 0.5);
    assert_eq!(AutoDiffReal2VarOrder1::dim_int_self(4, a2).val, 1.5);
    a2.assign_from_real_dp(9.0);
    assert_eq!(a2.val, 9.0);
}

#[test]
fn overloads_gen_order2_and_order3_cover_comparisons_and_int_ops() {
    let mut a2 = AutoDiffReal2VarOrder2::var1(2.5);
    let b2 = AutoDiffReal2VarOrder2::var2(4.0);
    assert!(a2.neq_self(&b2));
    assert!(AutoDiffReal2VarOrder2::neq_real_dp_self(1.0, &a2));
    assert!(a2.neq_self_real_dp(1.0));
    assert!(AutoDiffReal2VarOrder2::neq_int_self(1, &a2));
    assert!(a2.neq_self_int(1));
    assert!(b2.greater_self(&a2));
    assert!(AutoDiffReal2VarOrder2::greater_real_dp_self(3.0, &a2));
    assert!(a2.greater_self_real_dp(2.0));
    assert!(AutoDiffReal2VarOrder2::greater_int_self(3, &a2));
    assert!(a2.greater_self_int(2));
    assert!(a2.less_self(&b2));
    assert!(AutoDiffReal2VarOrder2::less_real_dp_self(2.0, &a2));
    assert!(a2.less_self_real_dp(3.0));
    assert!(AutoDiffReal2VarOrder2::less_int_self(2, &a2));
    assert!(a2.less_self_int(3));
    assert!(a2.leq_self(&b2));
    assert!(AutoDiffReal2VarOrder2::leq_real_dp_self(2.5, &a2));
    assert!(a2.leq_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder2::leq_int_self(2, &a2));
    assert!(a2.leq_self_int(3));
    assert!(b2.geq_self(&a2));
    assert!(AutoDiffReal2VarOrder2::geq_real_dp_self(3.0, &a2));
    assert!(a2.geq_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder2::geq_int_self(3, &a2));
    assert!(a2.geq_self_int(2));
    assert_eq!(a2.max_self_int(3).val, 3.0);
    assert_eq!(AutoDiffReal2VarOrder2::max_int_self(2, a2).val, 2.5);
    assert_eq!(a2.min_self_int(2).val, 2.0);
    assert_eq!(AutoDiffReal2VarOrder2::min_int_self(3, a2).val, 2.5);
    assert_eq!(a2.dim_self_int(2).val, 0.5);
    assert_eq!(AutoDiffReal2VarOrder2::dim_int_self(4, a2).val, 1.5);
    a2.assign_from_self(b2);
    assert_eq!(a2.val, 4.0);
    a2.assign_from_real_dp(5.0);
    assert_eq!(a2.val, 5.0);
    a2.assign_from_int(6);
    assert_eq!(a2.val, 6.0);

    let mut a3 = AutoDiffReal2VarOrder3::new(2.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let b3 = AutoDiffReal2VarOrder3::new(4.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    assert!(a3.equal_self(&a3));
    assert!(AutoDiffReal2VarOrder3::equal_real_dp_self(2.5, &a3));
    assert!(a3.equal_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder3::equal_int_self(4, &b3));
    assert!(b3.equal_self_int(4));
    assert!(a3.neq_self(&b3));
    assert!(AutoDiffReal2VarOrder3::neq_real_dp_self(1.0, &a3));
    assert!(a3.neq_self_real_dp(1.0));
    assert!(AutoDiffReal2VarOrder3::neq_int_self(1, &a3));
    assert!(a3.neq_self_int(1));
    assert!(b3.greater_self(&a3));
    assert!(AutoDiffReal2VarOrder3::greater_real_dp_self(3.0, &a3));
    assert!(a3.greater_self_real_dp(2.0));
    assert!(AutoDiffReal2VarOrder3::greater_int_self(3, &a3));
    assert!(a3.greater_self_int(2));
    assert!(a3.less_self(&b3));
    assert!(AutoDiffReal2VarOrder3::less_real_dp_self(2.0, &a3));
    assert!(a3.less_self_real_dp(3.0));
    assert!(AutoDiffReal2VarOrder3::less_int_self(2, &a3));
    assert!(a3.less_self_int(3));
    assert!(a3.leq_self(&b3));
    assert!(AutoDiffReal2VarOrder3::leq_real_dp_self(2.5, &a3));
    assert!(a3.leq_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder3::leq_int_self(2, &a3));
    assert!(a3.leq_self_int(3));
    assert!(b3.geq_self(&a3));
    assert!(AutoDiffReal2VarOrder3::geq_real_dp_self(3.0, &a3));
    assert!(a3.geq_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder3::geq_int_self(3, &a3));
    assert!(a3.geq_self_int(2));
    assert_eq!(a3.add_self_int(2).val, 4.5);
    assert_eq!(AutoDiffReal2VarOrder3::add_int_self(2, a3).val, 4.5);
    assert_eq!(a3.sub_self_int(1).val, 1.5);
    assert_eq!(AutoDiffReal2VarOrder3::sub_int_self(5, a3).val, 2.5);
    assert_eq!(a3.mul_self_int(2).val, 5.0);
    assert_eq!(AutoDiffReal2VarOrder3::mul_int_self(2, a3).val, 5.0);
    assert_eq!(a3.div_self_int(2).val, 1.25);
    assert_near(AutoDiffReal2VarOrder3::div_int_self(5, a3).val, 2.0, 1.0e-14, "div_int_self");
    assert_near(a3.pow_self_int(2).val, 6.25, 1.0e-13, "pow_self_int");
    assert_near(AutoDiffReal2VarOrder3::pow_int_self(2, a3).val, pow(2.0, 2.5), 1.0e-13, "pow_int_self");
    assert_eq!(a3.max_self_int(3).val, 3.0);
    assert_eq!(AutoDiffReal2VarOrder3::max_int_self(2, a3).val, 2.5);
    assert_eq!(a3.min_self_int(2).val, 2.0);
    assert_eq!(AutoDiffReal2VarOrder3::min_int_self(3, a3).val, 2.5);
    assert_eq!(a3.dim_self_int(2).val, 0.5);
    assert_eq!(AutoDiffReal2VarOrder3::dim_int_self(4, a3).val, 1.5);
    a3.assign_from_self(b3);
    assert_eq!(a3.val, 4.0);
    a3.assign_from_real_dp(5.0);
    assert_eq!(a3.val, 5.0);
    a3.assign_from_int(6);
    assert_eq!(a3.val, 6.0);
}
