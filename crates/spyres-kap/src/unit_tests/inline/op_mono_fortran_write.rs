use super::*;

/// Lines written by the SDK gfortran for
/// `write(*,*) "x", v, " to ", v` (`x` is a character item, so the record
/// is `" x"` followed by the items).
#[test]
fn matches_measured_gfortran_output() {
    let cases: [(f32, &str); 12] = [
        (5.486_055_85, "   5.48605585    "),
        (-0.205_206_335, " -0.205206335    "),
        (-13.342_160_2, "  -13.3421602    "),
        (0.05, "   5.00000007E-02"),
        (1.0e10, "   1.00000000E+10"),
        (0.0, "   0.00000000    "),
        (123_456_789.0, "   123456792.    "),
        (-9.751_594_54, "  -9.75159454    "),
        (0.1, "  0.100000001    "),
        (0.099_999_994, "   9.99999940E-02"),
        (999_999_999.0, "   1.00000000E+09"),
        (1.0e-5, "   9.99999975E-06"),
    ];
    for (x, want) in cases {
        assert_eq!(real4(x), want, "{x}");
    }
    assert_eq!(int(-1), "          -1");
    // `write(*,2)` lines measured with the same compiler.
    assert_eq!(
        format!(
            "{}{:>12}{}{}",
            a55("op_mono_get_radacc bad logT logRho"),
            17,
            d26_16(4.8),
            d26_16(-1.234_567_890_123_456_7)
        ),
        "                     op_mono_get_radacc bad logT logRho          \
         17    4.7999999999999998D+00   -1.2345678901234567D+00"
    );
    assert_eq!(d26_16(-0.0), "    0.0000000000000000D+00");
    assert_eq!(d26_16(1.5e-120), "    1.5000000000000001-120");
    assert_eq!(d26_16(1.0e100), "    1.0000000000000000+100");
    assert_eq!(d26_16(123_456.789), "    1.2345678900000000D+05");
    assert_eq!(int(101), "         101");
}

/// `E20.10` lines written by the SDK gfortran (`-fno-sign-zero`) for
/// `write(*,'(e20.10)') x`.
#[test]
fn e20_10_matches_measured_gfortran_output() {
    let cases: [(f64, &str); 12] = [
        (1.0, "    0.1000000000E+01"),
        (-1.0, "   -0.1000000000E+01"),
        (0.0, "    0.0000000000E+00"),
        (-0.0, "    0.0000000000E+00"),
        (123_456.789, "    0.1234567890E+06"),
        (1.0e-5, "    0.1000000000E-04"),
        (1.0e100, "    0.1000000000+101"),
        (-1.5e-200, "   -0.1500000000-199"),
        // Rounds up to the next decade.
        (0.999_999_999_99, "    0.1000000000E+01"),
        // The binary value lies just above the decimal tie.
        (0.123_456_789_05, "    0.1234567891E+00"),
        (0.25, "    0.2500000000E+00"),
        (f64::INFINITY, "            Infinity"),
    ];
    for (x, want) in cases {
        assert_eq!(e20_10(x), want, "{x:e}");
    }
    assert_eq!(e20_10(f64::NEG_INFINITY), "           -Infinity");
    assert_eq!(e20_10(f64::NAN), "                 NaN");
}

/// `F20.10` lines written by the SDK gfortran (`-fno-sign-zero`) for
/// `write(*,'(f20.10)') x`.
#[test]
fn f20_10_matches_measured_gfortran_output() {
    let cases: [(f64, &str); 10] = [
        (12.5, "       12.5000000000"),
        (0.5, "        0.5000000000"),
        (-0.5, "       -0.5000000000"),
        // A negative value that rounds to zero loses its sign.
        (-1.0e-12, "        0.0000000000"),
        (0.0, "        0.0000000000"),
        (123_456_789.0, "123456789.0000000000"),
        (1_234_567_890.0, "********************"),
        (-12_345_678.0, "-12345678.0000000000"),
        (-123_456_789.0, "********************"),
        (f64::INFINITY, "            Infinity"),
    ];
    for (x, want) in cases {
        assert_eq!(f20_10(x), want, "{x:e}");
    }
    assert_eq!(f20_10(f64::NAN), "                 NaN");
}

/// `Aw` truncates to the leftmost `w` characters and `Iw` overflows to
/// asterisks, as the SDK gfortran writes
/// `write(*,'(a55,i12,99(1pd26.16))') repeat('x',60), 3, 1d0`.
#[test]
fn a_w_and_i_w_match_fortran_edit_descriptors() {
    assert_eq!(
        format!("{}{}{}", a_w(&"x".repeat(60), 55), i_w(3, 12), d26_16(1.0)),
        format!("{}           3    1.0000000000000000D+00", "x".repeat(55))
    );
    assert_eq!(a_w("ab", 5), "   ab");
    assert_eq!(a_w("abcde", 5), "abcde");
    assert_eq!(i_w(-42, 5), "  -42");
    assert_eq!(i_w(123_456, 5), "*****");
}
