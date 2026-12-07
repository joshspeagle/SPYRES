// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact setters and getters between record values and `StarModel`
//! storage, used by the generated field map.

use spyres_replay::record::{MesaAd, Value, STAR_AD_LANES};
use spyres_star::state::star_ad::{
    StarAdExt, StarAdOrder1, I_LND_00, I_LNT_00, MESA_LANE, NUM_STAR_AD_VARS,
};

/// Prefix of a setter error for an integer the Rust type cannot hold (out
/// of range, or not a code the Rust enum has): the one setter error the
/// replay may read as a value MESA had not set before the call.
pub const NOT_REPRESENTABLE: &str = "not representable: ";

/// Whether a setter error is [`NOT_REPRESENTABLE`].
#[must_use]
pub fn is_not_representable(e: &str) -> bool {
    e.starts_with(NOT_REPRESENTABLE)
}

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

/// Sets `vec[k]` of an integer column.
///
/// # Errors
/// Returns a message for a non-integer value or an index out of range, or
/// a [`NOT_REPRESENTABLE`] one for an integer an `i32` cannot hold.
pub fn set_cell_int(
    vec: &mut [i32],
    k: usize,
    v: &Value,
) -> Result<(), String> {
    let n = vec.len();
    set_int(
        vec.get_mut(k)
            .ok_or_else(|| format!("cell {k} outside length {n}"))?,
        v,
    )
}

/// `vec[k]` of an integer column, or [`Value::Missing`] when out of range.
#[must_use]
pub fn get_cell_int(vec: &[i32], k: usize) -> Value {
    vec.get(k)
        .map_or(Value::Missing, |x| Value::Int(i64::from(*x)))
}

/// `vec[k]`, or [`Value::Missing`] when out of range.
#[must_use]
pub fn get_cell(vec: &[f64], k: usize) -> Value {
    vec.get(k).map_or(Value::Missing, |x| Value::Real(*x))
}

/// Sets the cell-`k` block `vec[k*n..(k+1)*n]` of a cell-major array with
/// `n` = the record vector's length (MESA's `(n, nz)` column `k`). An
/// array `StarModel::new` leaves empty (`xa_sub_xa_start`) is first sized
/// to `nz` blocks of poison.
///
/// # Errors
/// Returns a message for a non-vector value or a block out of range.
pub fn set_stride(
    vec: &mut Vec<f64>,
    nz: usize,
    k: usize,
    v: &Value,
) -> Result<(), String> {
    let xs = vector(v)?;
    let n = xs.len();
    if vec.is_empty() {
        vec.resize(nz * n, crate::POISON);
    }
    let len = vec.len();
    vec.get_mut(k * n..(k + 1) * n)
        .ok_or_else(|| format!("block {k} of {n} outside length {len}"))?
        .copy_from_slice(xs);
    Ok(())
}

/// Side of a square block of `len` entries.
fn square_side(len: usize) -> Result<usize, String> {
    let s = len.isqrt();
    if s * s == len {
        Ok(s)
    } else {
        Err(format!("block of {len} entries is not square"))
    }
}

/// [`set_stride`] for a square block SPYRES keeps row-major: MESA's
/// column-major `(s, s)` slice `x(a, b)` goes to `vec[k*n + a*s + b]`.
///
/// # Errors
/// As [`set_stride`], or for a block that is not square.
pub fn set_stride_t(
    vec: &mut Vec<f64>,
    nz: usize,
    k: usize,
    v: &Value,
) -> Result<(), String> {
    let xs = vector(v)?;
    let s = square_side(xs.len())?;
    let t: Vec<f64> = (0..s * s).map(|i| xs[(i % s) * s + i / s]).collect();
    set_stride(vec, nz, k, &Value::Vec(t))
}

/// The cell-`k` block of [`set_stride_t`] in MESA's column-major order.
#[must_use]
pub fn get_stride_t(vec: &[f64], k: usize, n: usize) -> Value {
    let Value::Vec(xs) = get_stride(vec, k, n) else {
        return Value::Missing;
    };
    let Ok(s) = square_side(n) else {
        return Value::Missing;
    };
    Value::Vec((0..n).map(|i| xs[(i % s) * s + i / s]).collect())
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

/// Sets cell `k` of a logical column.
///
/// # Errors
/// Returns a message for a non-logical value or `k` out of range.
pub fn set_cell_bool(
    vec: &mut [bool],
    k: usize,
    v: &Value,
) -> Result<(), String> {
    let n = vec.len();
    let x = vec
        .get_mut(k)
        .ok_or_else(|| format!("cell {k} outside {n} cells"))?;
    set_bool(x, v)
}

/// Cell `k` of a logical column (`Missing` when out of range).
#[must_use]
pub fn get_cell_bool(vec: &[bool], k: usize) -> Value {
    vec.get(k).map_or(Value::Missing, |b| Value::Logical(*b))
}

/// Sets an integer scalar of any width.
///
/// # Errors
/// Returns a message for a non-integer value, or a [`NOT_REPRESENTABLE`]
/// one for an integer the type cannot hold.
pub fn set_int<T: TryFrom<i64>>(x: &mut T, v: &Value) -> Result<(), String> {
    match v {
        Value::Int(i) => {
            *x = T::try_from(*i)
                .map_err(|_| format!("{NOT_REPRESENTABLE}integer {i}"))?;
            Ok(())
        }
        other => Err(format!("expected an integer, found {other:?}")),
    }
}

/// Sets a 0-based SPYRES variable or equation slot from MESA's 1-based
/// index (`VarLayout` slots are 0-based, MESA's `i_*` 1-based).
///
/// # Errors
/// Returns a message for a non-integer value or an index below 1.
pub fn set_index(x: &mut usize, v: &Value) -> Result<(), String> {
    match v {
        Value::Int(i) => {
            *x = usize::try_from(*i)
                .ok()
                .and_then(|i| i.checked_sub(1))
                .ok_or_else(|| format!("index {i} is not a 1-based slot"))?;
            Ok(())
        }
        other => Err(format!("expected an integer, found {other:?}")),
    }
}

/// Sets SPYRES's momentum-equation slot from MESA's `i_dv_dt`. With
/// `u_flag` MESA keeps the momentum equation in `i_du_dt` and stores `0`
/// in `i_dv_dt` (`star/private/alloc.f90:2372-2386`), while SPYRES keeps it
/// in `i_dv_dt` either way: a `0` leaves the slot alone (the binding's
/// layout check compares `i_du_dt` with it).
///
/// # Errors
/// Returns a message for a non-integer value or a negative index.
pub fn set_dv_dt_index(x: &mut usize, v: &Value) -> Result<(), String> {
    if matches!(v, Value::Int(0)) {
        return Ok(());
    }
    set_index(x, v)
}

/// MESA's `i_dv_dt` for SPYRES's momentum-equation slot `x`: `0` with
/// `u_flag` (`u_flag` is `i_u` holding a slot), else the 1-based slot.
#[must_use]
pub fn get_dv_dt_index(x: usize, i_u: Option<usize>) -> Value {
    if i_u.is_some() {
        Value::Int(0)
    } else {
        get_index(x)
    }
}

/// A 0-based SPYRES slot as MESA's 1-based index.
#[must_use]
pub fn get_index(x: usize) -> Value {
    Value::Int(to_i64(x).saturating_add(1))
}

/// Sets cell `k` of a `MixingType` column from MESA's integer code
/// (`const_def.f90` `no_mixing` = 0, ...).
///
/// # Errors
/// Returns a message for a non-integer value or a cell beyond the column,
/// or a [`NOT_REPRESENTABLE`] one for a code `MixingType` does not have.
pub fn set_mixing_code(
    vec: &mut [spyres_turb::MixingType],
    k: usize,
    v: &Value,
) -> Result<(), String> {
    let Value::Int(code) = v else {
        return Err(format!("expected an integer, found {v:?}"));
    };
    let t = i32::try_from(*code)
        .ok()
        .and_then(spyres_turb::MixingType::from_code)
        .ok_or_else(|| format!("{NOT_REPRESENTABLE}mixing type {code}"))?;
    *vec.get_mut(k)
        .ok_or_else(|| format!("cell {k} beyond the column"))? = t;
    Ok(())
}

/// Cell `k` of a `MixingType` column as MESA's integer code.
#[must_use]
pub fn get_mixing_code(vec: &[spyres_turb::MixingType], k: usize) -> Value {
    vec.get(k)
        .map_or(Value::Missing, |t| Value::Int(i64::from(t.code())))
}

/// Visitor of auto-diff storage: path, element, value and lanes.
pub type AdVisitor<'a> = &'a mut dyn FnMut(&'static str, usize, f64, &[f64]);

/// An integer of any width as `i64` (`i64::MIN` when it does not fit).
pub fn to_i64<T: TryInto<i64>>(x: T) -> i64 {
    x.try_into().unwrap_or(i64::MIN)
}

/// A MESA 33-lane auto-diff value in [`StarAdOrder1`]'s 24 slots
/// ([`MESA_LANE`]); MESA's `jrot`, `xtra1` and `xtra2` lanes are dropped
/// (see [`lost_lane`]).
#[must_use]
pub fn ad_from_mesa(x: &MesaAd) -> StarAdOrder1 {
    let mut d1 = [0.0_f64; NUM_STAR_AD_VARS];
    for (slot, lane) in MESA_LANE.iter().enumerate() {
        d1[slot] = x.d1[lane - 1];
    }
    StarAdOrder1::new(x.val, d1)
}

/// First 1-based MESA lane without a [`StarAdOrder1`] slot that holds a
/// nonzero derivative (a signed zero counts as zero).
#[must_use]
pub fn lost_lane(x: &MesaAd) -> Option<usize> {
    (1..=STAR_AD_LANES).find(|l| !MESA_LANE.contains(l) && x.d1[l - 1] != 0.0)
}

/// A [`StarAdOrder1`] in MESA's 33-lane layout (lanes without a slot 0).
#[must_use]
pub fn ad_to_mesa(x: &StarAdOrder1) -> MesaAd {
    let mut d1 = [0.0_f64; STAR_AD_LANES];
    for (slot, lane) in MESA_LANE.iter().enumerate() {
        d1[lane - 1] = x.d1[slot];
    }
    MesaAd::new(x.val, d1)
}

/// The auto-diff value held by `v`, in [`StarAdOrder1`] slots.
///
/// # Errors
/// Returns a message for a non-auto-diff value.
pub fn ad(v: &Value) -> Result<StarAdOrder1, String> {
    match v {
        Value::Ad(x) => Ok(ad_from_mesa(x)),
        other => Err(format!("expected an auto-diff value, found {other:?}")),
    }
}

/// Sets `vec[k]` of per-cell auto-diff storage.
///
/// # Errors
/// Returns a message for a non-auto-diff value or `k` out of range.
pub fn set_ad(
    vec: &mut [StarAdOrder1],
    k: usize,
    v: &Value,
) -> Result<(), String> {
    let x = ad(v)?;
    let n = vec.len();
    *vec.get_mut(k)
        .ok_or_else(|| format!("cell {k} outside length {n}"))? = x;
    Ok(())
}

/// `vec[k]` in MESA's lane layout, or [`Value::Missing`].
#[must_use]
pub fn get_ad(vec: &[StarAdOrder1], k: usize) -> Value {
    vec.get(k)
        .map_or(Value::Missing, |x| Value::Ad(Box::new(ad_to_mesa(x))))
}

/// Sets cell `k` of an auto-diff field SPYRES keeps as three columns:
/// the value and its partials in `lnd(k)` and `lnT(k)`
/// (`StarAdOrder1::from_dlnd_dlnt_00`).
///
/// # Errors
/// Returns a message for a non-auto-diff value, `k` out of range, or a
/// nonzero partial in any other slot (SPYRES has nowhere to keep it).
pub fn set_ad_split(
    cols: [&mut [f64]; 3],
    k: usize,
    v: &Value,
) -> Result<(), String> {
    let x = ad(v)?;
    if let Some(i) = (0..NUM_STAR_AD_VARS)
        .find(|&i| i != I_LND_00 && i != I_LNT_00 && x.d1[i] != 0.0)
    {
        return Err(format!(
            "slot {i} = {:e}: only the cell-k lnd and lnT partials are kept",
            x.d1[i]
        ));
    }
    for (col, y) in
        cols.into_iter()
            .zip([x.val, x.d1[I_LND_00], x.d1[I_LNT_00]])
    {
        let n = col.len();
        *col.get_mut(k)
            .ok_or_else(|| format!("cell {k} outside length {n}"))? = y;
    }
    Ok(())
}

/// Cell `k` of a split auto-diff field in MESA's lane layout, or
/// [`Value::Missing`].
#[must_use]
pub fn get_ad_split(cols: [&[f64]; 3], k: usize) -> Value {
    let [val, dd, dt] = cols;
    match (val.get(k), dd.get(k), dt.get(k)) {
        (Some(&a), Some(&b), Some(&c)) => Value::Ad(Box::new(ad_to_mesa(
            &StarAdOrder1::from_dlnd_dlnt_00(a, b, c),
        ))),
        _ => Value::Missing,
    }
}

/// Bit patterns of a MESA auto-diff value as compared by replay: the value,
/// the 24 lanes [`StarAdOrder1`] holds (in slot order), then each lane
/// without a slot as `0` when it is a zero of either sign, else its bits.
#[must_use]
pub fn ad_bits(x: &MesaAd) -> Vec<u64> {
    let mut used = [false; STAR_AD_LANES];
    let mut out = vec![x.val.to_bits()];
    for lane in MESA_LANE {
        out.push(x.d1[lane - 1].to_bits());
        used[lane - 1] = true;
    }
    for (l, y) in x.d1.iter().enumerate() {
        if !used[l] {
            out.push(if *y == 0.0 { 0 } else { y.to_bits() });
        }
    }
    out
}

/// Sets `vec[k]` from the value part of an auto-diff record value (SPYRES
/// stores only the value of this MESA auto-diff field).
///
/// # Errors
/// Returns a message for a non-auto-diff value or `k` out of range.
pub fn set_ad_val(vec: &mut [f64], k: usize, v: &Value) -> Result<(), String> {
    set_cell(vec, k, &Value::Real(ad(v)?.val))
}

/// `vec[k]` as an auto-diff value with zero lanes, or [`Value::Missing`].
#[must_use]
pub fn get_ad_val(vec: &[f64], k: usize) -> Value {
    vec.get(k).map_or(Value::Missing, |x| {
        Value::Ad(Box::new(MesaAd::new(*x, [0.0; STAR_AD_LANES])))
    })
}
