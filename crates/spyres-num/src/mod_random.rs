//! Park-Miller generator of `num/private/mod_random.f90`: `r8_uniform_01`
//! (`:275-374`) and `get_seed` (`:27-98`), with `get_seed_for_random` of
//! `num/public/num_lib.f90:498-503`. `i4_uniform` and `perm_uniform` of the
//! same module are in `num_lib_port.rs`.

use crate::NumError;

/// Park-Miller uniform pseudo-random number generator in $[0, 1)$
/// (`r8_uniform_01` in `num/private/mod_random.f90:275-375`), updating
/// `seed` in place.
///
/// Uses multiplier $a = 16807$, modulus $m = 2147483647 = 2^{31} - 1$, and
/// Schrage quotient/remainder $(q = 127773, r = 2836)$.
///
/// # Errors
///
/// Upstream stops with `R8_UNIFORM_01 - Fatal error! Input value of
/// SEED = 0.` (`mod_random.f90:354-359`); a zero seed is a fixed point of
/// the recursion. That is returned as [`NumError::InvalidParameter`], with
/// `seed` left unchanged (#660).
pub fn r8_uniform_01(seed: &mut i32) -> Result<f64, NumError> {
    const IA: i64 = 16_807;
    const IM: i64 = 2_147_483_647;
    const IQ: i64 = 127_773;
    const IR: i64 = 2_836;

    if *seed == 0 {
        return Err(NumError::InvalidParameter(
            "R8_UNIFORM_01 - Fatal error! Input value of SEED = 0 \
             (num/private/mod_random.f90:354-359)",
        ));
    }
    let s = i64::from(*seed);
    let k = s / IQ;
    let mut next = IA * (s - k * IQ) - IR * k;
    if next < 0 {
        next += IM;
    }
    *seed = next as i32;
    Ok((next as f64) * 4.656_612_875e-10)
}

/// `get_seed` (`num/private/mod_random.f90:27-98`): a seed from the current
/// time. `values` is the `date_and_time` array of upstream (year, month,
/// day, UTC offset in minutes, hour, minute, second, millisecond), which
/// the caller supplies because the result depends on the clock.
#[must_use]
pub fn get_seed(values: &[i32; 8]) -> i32 {
    let mut temp = 0.0_f64;
    temp += f64::from(values[1] - 1) / 11.0;
    temp += f64::from(values[2] - 1) / 30.0;
    temp += f64::from(values[4]) / 23.0;
    temp += f64::from(values[5]) / 59.0;
    temp += f64::from(values[6]) / 59.0;
    temp += f64::from(values[7]) / 999.0;
    temp /= 6.0;
    while temp <= 0.0 {
        temp += 1.0;
    }
    while 1.0 < temp {
        temp -= 1.0;
    }
    // int(real(huge(1), 8) * temp): truncation toward zero
    let mut seed = (f64::from(i32::MAX) * temp) as i32;
    if seed == 0 {
        seed = 1;
    }
    if seed == i32::MAX {
        seed -= 1;
    }
    seed
}

/// `get_seed_for_random` (`num/public/num_lib.f90:498-503`).
#[must_use]
pub fn get_seed_for_random(values: &[i32; 8]) -> i32 {
    get_seed(values)
}

#[cfg(test)]
mod tests {
    use super::{get_seed, get_seed_for_random};

    #[test]
    fn get_seed_for_random_matches_get_seed() {
        let vals = [2026, 12, 23, 0, 2, 40, 15, 321];
        let s = get_seed_for_random(&vals);
        assert_eq!(s, get_seed(&vals));
        assert!(s > 0 && s < i32::MAX);
    }
}
