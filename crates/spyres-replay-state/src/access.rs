// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact setters and getters between record values and `StarModel`
//! storage, used by the generated field map.

use spyres_replay::record::Value;

/// The real held by `v`.
///
/// # Errors
/// Returns a message when `v` is not a real.
pub fn real(v: &Value) -> Result<f64, String> {
    match v {
        Value::Real(x) => Ok(*x),
        other => Err(format!("expected a real, found {other:?}")),
    }
}

fn vector(v: &Value) -> Result<&[f64], String> {
    match v {
        Value::Vec(x) => Ok(x),
        other => Err(format!("expected a real vector, found {other:?}")),
    }
}

/// Sets `vec[k]`.
///
/// # Errors
/// Returns a message for a non-real value or `k` out of range.
pub fn set_cell(vec: &mut [f64], k: usize, v: &Value) -> Result<(), String> {
    let x = real(v)?;
    let n = vec.len();
    *vec.get_mut(k)
        .ok_or_else(|| format!("cell {k} outside length {n}"))? = x;
    Ok(())
}

/// `vec[k]`, or [`Value::Missing`] when out of range.
#[must_use]
pub fn get_cell(vec: &[f64], k: usize) -> Value {
    vec.get(k).map_or(Value::Missing, |x| Value::Real(*x))
}

/// Sets the cell-`k` block `vec[k*n..(k+1)*n]` of a cell-major array with
/// `n` = the record vector's length (MESA's `(n, nz)` column `k`).
///
/// # Errors
/// Returns a message for a non-vector value or a block out of range.
pub fn set_stride(vec: &mut [f64], k: usize, v: &Value) -> Result<(), String> {
    let xs = vector(v)?;
    let n = xs.len();
    let len = vec.len();
    vec.get_mut(k * n..(k + 1) * n)
        .ok_or_else(|| format!("block {k} of {n} outside length {len}"))?
        .copy_from_slice(xs);
    Ok(())
}

/// The cell-`k` block of length `n`, or [`Value::Missing`].
#[must_use]
pub fn get_stride(vec: &[f64], k: usize, n: usize) -> Value {
    vec.get(k * n..(k + 1) * n)
        .map_or(Value::Missing, |s| Value::Vec(s.to_vec()))
}

/// Sets `vec[k]` of a per-cell fixed array.
///
/// # Errors
/// Returns a message for a non-vector value, a length other than `N`, or
/// `k` out of range.
pub fn set_arr<const N: usize>(
    vec: &mut [[f64; N]],
    k: usize,
    v: &Value,
) -> Result<(), String> {
    let xs = vector(v)?;
    if xs.len() != N {
        return Err(format!("vector of {} for an array of {N}", xs.len()));
    }
    let n = vec.len();
    vec.get_mut(k)
        .ok_or_else(|| format!("cell {k} outside length {n}"))?
        .copy_from_slice(xs);
    Ok(())
}

/// `vec[k]` of a per-cell fixed array, or [`Value::Missing`].
#[must_use]
pub fn get_arr<const N: usize>(vec: &[[f64; N]], k: usize) -> Value {
    vec.get(k)
        .map_or(Value::Missing, |a| Value::Vec(a.to_vec()))
}

/// Sets a real scalar.
///
/// # Errors
/// Returns a message for a non-real value.
pub fn set_f64(x: &mut f64, v: &Value) -> Result<(), String> {
    *x = real(v)?;
    Ok(())
}

/// Sets a logical scalar.
///
/// # Errors
/// Returns a message for a non-logical value.
pub fn set_bool(x: &mut bool, v: &Value) -> Result<(), String> {
    match v {
        Value::Logical(b) => {
            *x = *b;
            Ok(())
        }
        other => Err(format!("expected a logical, found {other:?}")),
    }
}

/// Sets an integer scalar of any width.
///
/// # Errors
/// Returns a message for a non-integer value or one the type cannot hold.
pub fn set_int<T: TryFrom<i64>>(x: &mut T, v: &Value) -> Result<(), String> {
    match v {
        Value::Int(i) => {
            *x = T::try_from(*i)
                .map_err(|_| format!("integer {i} does not fit"))?;
            Ok(())
        }
        other => Err(format!("expected an integer, found {other:?}")),
    }
}

/// Visitor of auto-diff storage: path, element, value and lanes.
pub type AdVisitor<'a> = &'a mut dyn FnMut(&'static str, usize, f64, &[f64]);

/// An integer of any width as `i64` (`i64::MIN` when it does not fit).
pub fn to_i64<T: TryInto<i64>>(x: T) -> i64 {
    x.try_into().unwrap_or(i64::MIN)
}
