// SPDX-License-Identifier: GPL-3.0-or-later
//! `str_to_double` and `str_to_vector` as the `rates` readers call them
//! (`math/private/math_io.f90:34-92`), with upstream's own scanning rules:
//! `str_to_vector` splits on blanks only, stops after `size(vec)` values and
//! returns the count read before a failing token.

/// Result of a list-directed `read(str, *, iostat=ierr) x`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ListReal {
    /// A value was read.
    Value(f64),
    /// `iostat < 0`: the string holds no value (end of record).
    End,
    /// `iostat > 0`: the item is not a valid real.
    Bad,
    /// A null value (a leading separator, a slash, or `r*` with nothing
    /// after it). gfortran leaves `x` unchanged, so what the caller sees is
    /// whatever its actual argument held before; there is no defined value
    /// to return (deferred-issue draft in the package report).
    Null,
}

fn is_blank(b: u8) -> bool {
    b == b' ' || b == b'\t'
}

/// `str_to_double` (`math/private/math_io.f90:84-92`):
/// `read(str, *, ROUND='COMPATIBLE', IOSTAT=ierr) x` of the first item of
/// `s`, following the libgfortran list-directed rules for one real item.
#[must_use]
pub fn str_to_double_list(s: &str) -> ListReal {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && is_blank(b[i]) {
        i += 1;
    }
    if i == b.len() {
        return ListReal::End;
    }
    if b[i] == b',' || b[i] == b'/' {
        return ListReal::Null;
    }
    let mut j = i;
    while j < b.len() && !is_blank(b[j]) && b[j] != b',' && b[j] != b'/' {
        j += 1;
    }
    let mut item = &s[i..j];
    if let Some(star) = item.find('*') {
        let (count, rest) = item.split_at(star);
        if count.is_empty() || !count.bytes().all(|c| c.is_ascii_digit()) {
            return ListReal::Bad;
        }
        if count.bytes().all(|c| c == b'0') {
            return ListReal::Bad;
        }
        item = &rest[1..];
        if item.is_empty() {
            return ListReal::Null;
        }
    }
    if item.starts_with('\'') || item.starts_with('"') {
        return ListReal::Bad;
    }
    match spyres_math::str_to_double(item) {
        Ok(v) => ListReal::Value(v),
        Err(_) => ListReal::Bad,
    }
}

/// Result of [`str_to_vector`]: `vec(1:n)` and `ierr`.
#[derive(Debug, Clone, PartialEq)]
pub struct StrToVector {
    /// Values read, `vec(1:n)`.
    pub vec: Vec<f64>,
    /// `ierr` of the last `str_to_double` (0 when every token read).
    pub ierr: i32,
    /// `Some` when the failing token was a null value: upstream then leaves
    /// `vec(n+1)` unchanged.
    pub null_at: Option<usize>,
}

/// `str_to_vector` (`math/private/math_io.f90:34-81`) with `maxlen =
/// size(vec)`. `s` is the record as upstream holds it; trailing blanks are
/// not significant (`len_trim`).
#[must_use]
pub fn str_to_vector(s: &str, maxlen: usize) -> StrToVector {
    let b = s.as_bytes();
    // l = len_trim(str); an empty string still scans str(1:1) (a blank).
    let mut l = b.len();
    while l > 0 && b[l - 1] == b' ' {
        l -= 1;
    }
    let at = |k: usize| -> u8 { b.get(k - 1).copied().unwrap_or(b' ') };
    let mut out = StrToVector {
        vec: Vec::new(),
        ierr: 0,
        null_at: None,
    };
    let mut j = 1_usize;
    for i in 1..=maxlen {
        while j < l && at(j) == b' ' {
            j += 1;
        }
        let mut k = j;
        while k < l && at(k) != b' ' {
            k += 1;
        }
        // str(j:k) as a substring of the record (blank beyond its end).
        let sub: String = (j..=k).map(|p| char::from(at(p))).collect();
        match str_to_double_list(&sub) {
            ListReal::Value(v) => out.vec.push(v),
            ListReal::End => {
                out.ierr = -1;
                return out;
            }
            ListReal::Bad => {
                out.ierr = 1;
                return out;
            }
            ListReal::Null => {
                // iostat = 0 and vec(i) unchanged; n = i follows.
                out.null_at = Some(i);
                return out;
            }
        }
        if k == l {
            break;
        }
        j = k + 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn str_to_vector_caps_at_maxlen_and_reports_bad_tokens() {
        let r = str_to_vector("  1.5  2.0d1 3", 2);
        assert_eq!(r.vec, vec![1.5, 20.0]);
        assert_eq!(r.ierr, 0);
        let r = str_to_vector("1 x 3", 5);
        assert_eq!(r.vec, vec![1.0]);
        assert_eq!(r.ierr, 1);
        let r = str_to_vector("", 2);
        assert_eq!(r.vec, Vec::<f64>::new());
        assert_eq!(r.ierr, -1);
    }

    #[test]
    fn list_real_handles_repeat_and_null() {
        assert_eq!(str_to_double_list(" 2*4.0 "), ListReal::Value(4.0));
        assert_eq!(str_to_double_list(" , 1"), ListReal::Null);
        assert_eq!(str_to_double_list("3*"), ListReal::Null);
        assert_eq!(str_to_double_list("1.0,"), ListReal::Value(1.0));
    }
}
