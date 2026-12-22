// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for all 8 STELLA S1a (`eve2`) routines and byte-for-byte
//! checks against
//! `mesa_stella/eve2/{mesa.rho,mesa.xni,mesa.mod,res.tst,test.sn2}` (`#172`).

use std::path::PathBuf;

use spyres_stella::{
    decode_fortran_record, encode_fortran_record, length, opacit,
    parse_eve_file_list, parse_sn2_eve, read_eve_model_bytes, run_eve2, ursos,
    ursosz, validate_stradio_mode, write_eve_model_bytes, AzdatCommon,
    EosState, EveDefaults, EveModelRecord, StellaError, StellaUnits, AZ, MZON,
    NATOM, SAMPLE_Z, ZN, ZN_CO,
};

/// Unmodified `stella/eve/run/sn2.eve` from MESA 26.4.1 (`ccsn_IIp` uses
/// `eve.1` which names `sn2.eve`).
const SN2_EVE_26_4_1: &str = "\
 ANTROP             DENSCE          DENSCE-old  -- for rbeg=3000
  1.00               1.d-17              1.
 Rbeg    CRHO    RWIND   Tpwind   pwind -- R(Solar) RHO/TP --CGS
 1.d0     1.d14   -3.D3    2.5D3   0.d0
 Rce  -- Core Radius (Solar units)
 0.002d0          0.006632      
 TPROC -- CENTRAL TEMPERATURE                                                   
 1.d-3   -- Stella units UTP=1.d+5                                                                       
 VSTRE -- FITTING POINT
 0.55                                                                           
 ALPHA -- TP=ANTROP*PL**ALPHA                                                   
 0.3333333333333                                                                
 BMK       BM1   AMeveNi --    MASS IN SOLAR UNITS
 18.301d0  1.5616d0   0.
 STEP: IF STEP<0 {ONE MODEL } else data are taken from FN PARM                  
 -0.98                                                                          
 expfac   velofac   rhofac   xnifac
 1.d0     1.0d0     1.d0     1.d0
 Kadapt   1-FPRho   2-Polytropes  3-Isothermal core 4-foreign 5-homo or Ia  6-woo87a
 5
 US          OUT/INWARD  +1/-1                                                  
 +1.                                                                            
 TC  ISOTP. CENTRE   TS   SURFACE TEMPERATURE                                   
 0.3                 0.3                                                        
 AMISO  -- MASS OF ISOCORE  GAMT -- GAMMA FOR SURFACE T                         
 1.D0                       1.6666666667                                        
 AS       ZS --  MEAN (A,Z) FOR WHITE DW.                                       
 12.      6.                                                                    
 XH       XHE        Depl -- H, He & METAL    ABUNDANCEs
 0.7      0.296      0.0d0
 AVERG -- AV. MET.WEIGHT    IWOO
 28.                         2                                                                            
 AMZinn   AMZout -- masscut for heavy    BXY -- remaining H, He                 
 0.1      -0.2                            0.2      0.3     0.0001
 IPRINT  0  No PRINTING, 1 Short, 2 Full PRINTING REGIME                        
 2                                                                              
 ITER1   ITER2       MAX.ITER IN BOUNDS  / DEFDIA                               
 100     100                                                                    
 EPS1    EPSA    EPSD   --   LG ACCURACY BOUNDS/ANTROP /DENSCE
 -14.0    -14.0   -10.0
 ULGCAP  ULGEPS  --  LG Cappa/En.Loss  UNITS                                    
 0.0     12.0                                                                   
 H -- STIFF  STEP(SEC)                                                          
 0.00001                                                                        
 DM1         DM2         PLATO        CENTR   DMID    MIDDLE
 1.D-02      1.D-02      0.4D0        0.4D0   1.D-2    4.550



 1.D-01      1.D-12      0.01D0        0.4D0    1.D0  -9.0
";

fn stella_bundle_root() -> Option<PathBuf> {
    let explicit = std::env::var("SPYRES_STELLA_BUNDLE").ok();
    let explicit = explicit.as_deref().map_or("", str::trim);
    if !explicit.is_empty() {
        let root = PathBuf::from(explicit);
        assert!(
            root.is_dir(),
            "SPYRES_STELLA_BUNDLE path `{}` is not a directory",
            root.display()
        );
        return Some(root);
    }
    let root = spyres_utils::resolve_spyres_data_dir().join("mesa_stella");
    if root.join("inputs/mesa.hyd").is_file() {
        return Some(root);
    }
    assert!(
        !spyres_utils::require_zero_skips_enabled(),
        "the mesa_stella bundle is missing (set SPYRES_STELLA_BUNDLE, run \
         `spyres data fetch --bundle mesa_stella`, or set \
         SPYRES_REQUIRE_ZERO_SKIPS=0 locally); #172"
    );
    eprintln!(
        "NOT RUN (SPYRES_REQUIRE_ZERO_SKIPS opted out): mesa_stella bundle missing"
    );
    None
}

fn solar_yat() -> [f64; NATOM] {
    let mut yat = [0.0_f64; NATOM];
    let sum: f64 = SAMPLE_Z.iter().sum();
    for i in 0..NATOM {
        yat[i] = SAMPLE_Z[i] / (AZ[i] * sum);
    }
    yat
}

#[test]
fn azdat_tables_match_upstream_literals() {
    let common = AzdatCommon::default();
    assert_eq!(common.zn, ZN);
    assert_eq!(common.zn_co, ZN_CO);
    assert_eq!(common.az, AZ);
    assert_eq!(common.sample_z, SAMPLE_Z);
    assert_eq!(ZN[0], 1);
    assert_eq!(ZN[14], 28);
    assert_eq!(ZN_CO[15], 27);
    assert_eq!(AZ[11], 40.0); // Ar
    assert_eq!(AZ[12], 40.0); // Ca
    assert_eq!(AZ[14], 58.0); // Ni
                              // Element 0 uses single-precision E-01 literal; element 14 uses d-05.
    assert_eq!(SAMPLE_Z[0].to_bits(), f64::from(7.0600e-01_f32).to_bits());
    assert_eq!(SAMPLE_Z[14].to_bits(), (7.3400e-05_f64).to_bits());
}

#[test]
fn length_trims_trailing_ascii_spaces_only() {
    assert_eq!(length(""), 0);
    assert_eq!(length("     "), 0);
    assert_eq!(length("mesa.hyd   "), 8);
    assert_eq!(length("  abc  "), 5);
    assert_eq!(length("abc"), 3);
}

#[test]
fn stradio_modes_and_eve_record_roundtrip() {
    assert!(validate_stradio_mode("we").is_ok());
    assert!(validate_stradio_mode("RM").is_ok());
    assert!(validate_stradio_mode("rc").is_ok());
    assert!(matches!(
        validate_stradio_mode("wc"),
        Err(StellaError::Unsupported(_))
    ));
    assert!(matches!(
        validate_stradio_mode("zz"),
        Err(StellaError::UnknownStradIoMode(_))
    ));

    let units = StellaUnits::from_log_scales(0.0, 12.0);
    let mut rec = EveModelRecord {
        t: 0.0,
        nstep: 0,
        ktail: 120,
        nzon: i32::try_from(MZON).unwrap(),
        nqused: 0,
        krad: 0,
        ncnd: 0,
        nfrus: 0,
        nreg: [3; MZON],
        xa: 0.7,
        ya: 0.074,
        xyza: 0.774_333_333_333_333_3,
        eko: 0.0,
        radbeg: 145.0,
        rce: 0.006,
        elost: 0.0,
        ulg_cap: units.ulg_cap,
        ulg_eps: units.ulg_eps,
        ulg_p: units.ulg_p,
        ulg_v: units.ulg_v,
        ulg_e: units.ulg_e,
        uepri: units.uepri,
        utime: units.utime,
        up: units.up,
        upi: units.upi,
        ue: units.ue,
        uei: units.uei,
        ck1: units.ck1,
        ck2: units.ck2,
        cfr: units.cfr,
        cra_old: units.cra_old,
        um: units.um,
        uv: units.uv,
        urm: units.urm,
        dm: [1.0e-4; MZON],
        am: [1.0; MZON],
        dmin: 0.0,
        amini: 0.5,
        dmout: 5.0e-5,
        amout: 1.000_05,
        yabun: vec![[0.05; NATOM]; MZON],
        y: (0..MZON * 3)
            .map(|i| f64::from(u32::try_from(i).unwrap_or(0)) * 0.25)
            .collect(),
    };
    rec.yabun[7][13] = 0.0123;
    let raw = write_eve_model_bytes(&rec).expect("encode eve model");
    let decoded = read_eve_model_bytes(&raw).expect("decode eve model");
    assert_eq!(decoded, rec);

    let short = encode_fortran_record(&[1, 2, 3, 4]).unwrap();
    assert_eq!(decode_fortran_record(&short).unwrap(), &[1, 2, 3, 4]);
    let mut bad = short.clone();
    bad[0] ^= 0xff;
    assert!(matches!(
        decode_fortran_record(&bad),
        Err(StellaError::Io(_))
    ));
}

#[test]
fn opazr_opacit_matches_formula_above_and_below_dust_temp() {
    let mut st = EosState {
        tp: 0.05,
        pl: 4.0e-4,
        tp_sqrt: 0.05 * 0.05_f64.sqrt(),
        xe: 0.5,
        scap: 0.8,
        z_mean: 1.2,
        yz_mean: 0.01,
        ..EosState::default()
    };
    st.yat[0] = 0.7;
    st.yat[1] = 0.07;
    opacit(&mut st);
    let denom = st.tp * st.tp * st.tp_sqrt;
    let wcap = 26.901_213_726
        * st.pl
        * (st.scap + 0.02 * (st.yat[0] + 0.02 * st.yat[1]))
        / denom;
    let z_plus_2 = st.z_mean + 2.0;
    let zcap =
        9.896_403_472_5 * (z_plus_2 * z_plus_2) * st.yz_mean * st.pl / denom;
    assert_eq!(st.capab.to_bits(), (wcap * st.xe + zcap).to_bits());
    assert_eq!(
        st.cappa.to_bits(),
        (st.capab + 0.400_620_485_75 * st.xe).to_bits()
    );

    let mut cold = st.clone();
    cold.tp = 0.01;
    cold.tp_sqrt = 0.01 * 0.01_f64.sqrt();
    opacit(&mut cold);
    let cold_denom = cold.tp * cold.tp * cold.tp_sqrt;
    let cold_wcap = 26.901_213_726
        * cold.pl
        * (cold.scap + 0.02 * (cold.yat[0] + 0.02 * cold.yat[1]))
        / cold_denom;
    let cold_z_plus_2 = cold.z_mean + 2.0;
    let cold_metal_cap = 9.896_403_472_5
        * (cold_z_plus_2 * cold_z_plus_2)
        * cold.yz_mean
        * cold.pl
        / cold_denom;
    let dt = 0.02 - 0.01_f64;
    let dust = 10.0 * (dt * dt);
    assert_eq!(
        cold.capab.to_bits(),
        (cold_wcap * cold.xe + cold_metal_cap + dust).to_bits()
    );
    assert!(cold.capt < 0.0);
}

#[test]
fn sahaz_ursosz_covers_low_iterative_high_blend_and_deg_branches() {
    let yat = solar_yat();

    // Iterative Saha branch (photosphere-like).
    let mut s_mid = EosState {
        rad_p: true,
        chem: 1.0,
        lst: 1,
        tp: 0.1,
        pl: 5.0e-4,
        yat,
        ..EosState::default()
    };
    ursosz(&mut s_mid).expect("ursosz iterative");
    assert!(!s_mid.low && !s_mid.high);
    assert!(s_mid.p.is_finite() && s_mid.p > 0.0);
    assert!(s_mid.egas.is_finite() && s_mid.gam > 1.0 && s_mid.da > 0.0);

    // Finite-difference check on PT and PPL in iterative branch.
    let eps = 1.0e-6;
    let mut sp = s_mid.clone();
    sp.tp = 0.1 * (1.0 + eps);
    sp.chem = 1.0;
    ursosz(&mut sp).unwrap();
    let mut sm = s_mid.clone();
    sm.tp = 0.1 * (1.0 - eps);
    sm.chem = 1.0;
    ursosz(&mut sm).unwrap();
    let fd_pt = (sp.p - sm.p) / (2.0 * eps * 0.1);
    assert!(
        (s_mid.pt - fd_pt).abs() / fd_pt.abs() < 1.0e-5,
        "pt={} fd_pt={fd_pt}",
        s_mid.pt
    );

    // LOW branch (`sahaz.f` uses `epslow = 1.0e-20`).
    let mut s_low = EosState {
        rad_p: true,
        chem: 1.0,
        lst: 1,
        tp: 0.01,
        pl: 1.0,
        yat,
        ..EosState::default()
    };
    ursosz(&mut s_low).expect("ursosz low");
    assert!(s_low.low && !s_low.high);
    assert!(
        s_low.p.is_finite() && s_low.pt.is_finite() && s_low.ppl.is_finite()
    );

    // HIGH branch (hot low density).
    let mut s_high = EosState {
        rad_p: true,
        chem: 1.0,
        lst: 1,
        tp: 10.0,
        pl: 1.0e-3,
        yat,
        ..EosState::default()
    };
    ursosz(&mut s_high).expect("ursosz high");
    assert!(s_high.high && !s_high.low);
    assert!(s_high.p.is_finite() && s_high.egas.is_finite());

    // Blend branch (DLOW < PL < DUP).
    let mut s_blend = EosState {
        rad_p: true,
        chem: 1.0,
        lst: 1,
        tp: 5.0,
        pl: 1.0e6,
        yat,
        ..EosState::default()
    };
    ursosz(&mut s_blend).expect("ursosz blend");
    assert!(
        s_blend.p.is_finite()
            && s_blend.pt.is_finite()
            && s_blend.ppl.is_finite()
    );

    // Degenerate branch (PL >= DUP).
    let mut s_deg = EosState {
        rad_p: true,
        chem: 1.0,
        lst: 1,
        tp: 5.0,
        pl: 2.0e8,
        yat,
        ..EosState::default()
    };
    ursosz(&mut s_deg).expect("ursosz deg");
    assert!(s_deg.psicap > 0.0 && s_deg.p.is_finite());
}

#[test]
fn sahaandd_ursos_covers_low_iterative_blend_and_deg_branches() {
    let yat = solar_yat();

    let mut s_mid = EosState {
        rad_p: true,
        chem: 1.0,
        lst: 1,
        tp: 0.5,
        pl: 1.0e-3,
        yat,
        ..EosState::default()
    };
    ursos(&mut s_mid).expect("ursos iterative");
    assert!(!s_mid.low);
    assert!(s_mid.p.is_finite() && s_mid.p > 0.0);
    assert!(s_mid.gam > 1.0 && s_mid.da > 0.0);

    let eps = 1.0e-6;
    let mut sp = s_mid.clone();
    sp.tp = f64::midpoint(1.0, eps);
    sp.chem = 1.0;
    ursos(&mut sp).unwrap();
    let mut sm = s_mid.clone();
    sm.tp = 0.5 * (1.0 - eps);
    sm.chem = 1.0;
    ursos(&mut sm).unwrap();
    let fd_pt = (sp.p - sm.p) / (2.0 * eps * 0.5);
    assert!(
        (s_mid.pt - fd_pt).abs() / fd_pt.abs() < 1.0e-5,
        "pt={} fd_pt={fd_pt}",
        s_mid.pt
    );

    let mut s_low = EosState {
        rad_p: true,
        chem: 1.0,
        lst: 1,
        tp: 0.02,
        pl: 1.0,
        yat,
        ..EosState::default()
    };
    ursos(&mut s_low).expect("ursos low");
    assert!(s_low.low);
    assert!(s_low.p.is_finite() && s_low.et.is_finite());

    let mut s_blend = EosState {
        rad_p: true,
        chem: 1.0,
        lst: 1,
        tp: 5.0,
        pl: 1.0e6,
        yat,
        ..EosState::default()
    };
    ursos(&mut s_blend).expect("ursos blend");
    assert!(s_blend.p.is_finite() && s_blend.ppl.is_finite());

    let mut s_deg = EosState {
        rad_p: true,
        chem: 1.0,
        lst: 1,
        tp: 5.0,
        pl: 2.0e8,
        yat,
        ..EosState::default()
    };
    ursos(&mut s_deg).expect("ursos deg");
    assert!(s_deg.psicap > 0.0 && s_deg.p.is_finite());
}

#[test]
fn evesn2_parsers_defaults_and_unsupported_guards() {
    let defs = EveDefaults::default();
    assert_eq!(defs.jzon, MZON);
    assert_eq!(defs.densce, 162.55);
    assert_eq!(defs.antrop, 0.156_54);

    let files = parse_eve_file_list(
        "Data Result Model Opacity Rho ExtMod\n\
         'sn2.eve' 'res.tst' 'mesa.mod' 'DummyOpafile' 'mesa.rho' \
         '../../modmake/mesa.hyd' '../../modmake/mesa.abn' 'mesa.xni'\n",
    )
    .expect("parse eve.1");
    assert_eq!(files.hyd_file, "../../modmake/mesa.hyd");
    assert_eq!(files.xni_file, "mesa.xni");

    let mut params = parse_sn2_eve(SN2_EVE_26_4_1).expect("parse sn2.eve");
    assert_eq!(params.kadapt, 5);
    assert_eq!(params.rwind, -3000.0);

    params.kadapt = 4;
    assert!(matches!(
        run_eve2(&params, "", ""),
        Err(StellaError::Unsupported(_))
    ));
    params.kadapt = 5;
    params.rwind = 100.0;
    assert!(matches!(
        run_eve2(&params, "", ""),
        Err(StellaError::Unsupported(_))
    ));
    params.rwind = -3000.0;
    params.step = 0.5;
    assert!(matches!(
        run_eve2(&params, "", ""),
        Err(StellaError::Unsupported(_))
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn eve2_reproduces_mesa_stella_reference_outputs_byte_for_byte() {
    let Some(root) = stella_bundle_root() else {
        return;
    };
    let hyd_text = std::fs::read_to_string(root.join("inputs/mesa.hyd"))
        .expect("read mesa.hyd");
    let abn_text = std::fs::read_to_string(root.join("inputs/mesa.abn"))
        .expect("read mesa.abn");
    let params = parse_sn2_eve(SN2_EVE_26_4_1).expect("parse sn2.eve");
    let out = run_eve2(&params, &hyd_text, &abn_text).expect("run eve2");

    // Check `mesa.mod` round-trips and matches MESA's decoded fields at 0 ULP.
    let decoded = read_eve_model_bytes(&out.mesa_mod).expect("decode mesa.mod");
    let ref_mod_bytes =
        std::fs::read(root.join("eve2/mesa.mod")).expect("read ref mesa.mod");
    let ref_mod =
        read_eve_model_bytes(&ref_mod_bytes).expect("decode ref mesa.mod");
    assert_eq!(decoded.nzon, i32::try_from(MZON).unwrap());
    assert_eq!(decoded.ktail, 120);
    assert_eq!(decoded.y.len(), MZON * 3);
    assert_eq!(decoded.nstep, ref_mod.nstep);
    assert_eq!(decoded.ktail, ref_mod.ktail);
    assert_eq!(decoded.nzon, ref_mod.nzon);
    assert_eq!(decoded.nqused, ref_mod.nqused);
    assert_eq!(decoded.krad, ref_mod.krad);
    assert_eq!(decoded.ncnd, ref_mod.ncnd);
    assert_eq!(decoded.nfrus, ref_mod.nfrus);
    assert_eq!(decoded.nreg, ref_mod.nreg);
    for (name, got, want) in [
        ("t", decoded.t, ref_mod.t),
        ("xa", decoded.xa, ref_mod.xa),
        ("ya", decoded.ya, ref_mod.ya),
        ("xyza", decoded.xyza, ref_mod.xyza),
        ("eko", decoded.eko, ref_mod.eko),
        ("radbeg", decoded.radbeg, ref_mod.radbeg),
        ("rce", decoded.rce, ref_mod.rce),
        ("elost", decoded.elost, ref_mod.elost),
        ("ulg_cap", decoded.ulg_cap, ref_mod.ulg_cap),
        ("ulg_eps", decoded.ulg_eps, ref_mod.ulg_eps),
        ("ulg_p", decoded.ulg_p, ref_mod.ulg_p),
        ("ulg_v", decoded.ulg_v, ref_mod.ulg_v),
        ("ulg_e", decoded.ulg_e, ref_mod.ulg_e),
        ("uepri", decoded.uepri, ref_mod.uepri),
        ("utime", decoded.utime, ref_mod.utime),
        ("up", decoded.up, ref_mod.up),
        ("upi", decoded.upi, ref_mod.upi),
        ("ue", decoded.ue, ref_mod.ue),
        ("uei", decoded.uei, ref_mod.uei),
        ("ck1", decoded.ck1, ref_mod.ck1),
        ("ck2", decoded.ck2, ref_mod.ck2),
        ("cfr", decoded.cfr, ref_mod.cfr),
        ("cra_old", decoded.cra_old, ref_mod.cra_old),
        ("um", decoded.um, ref_mod.um),
        ("uv", decoded.uv, ref_mod.uv),
        ("urm", decoded.urm, ref_mod.urm),
        ("dmin", decoded.dmin, ref_mod.dmin),
        ("amini", decoded.amini, ref_mod.amini),
        ("dmout", decoded.dmout, ref_mod.dmout),
        ("amout", decoded.amout, ref_mod.amout),
    ] {
        assert_eq!(got.to_bits(), want.to_bits(), "mesa.mod field {name}");
    }
    for (i, (g, w)) in decoded.dm.iter().zip(ref_mod.dm.iter()).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "mesa.mod dm[{i}]");
    }
    for (i, (g, w)) in decoded.am.iter().zip(ref_mod.am.iter()).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "mesa.mod am[{i}]");
    }
    assert_eq!(decoded.yabun.len(), ref_mod.yabun.len());
    for (j, (gz, wz)) in
        decoded.yabun.iter().zip(ref_mod.yabun.iter()).enumerate()
    {
        for (k, (g, w)) in gz.iter().zip(wz.iter()).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "mesa.mod yabun[{j}][{k}]");
        }
    }
    assert_eq!(decoded.y.len(), ref_mod.y.len());
    for (i, (g, w)) in decoded.y.iter().zip(ref_mod.y.iter()).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "mesa.mod y[{i}]");
    }

    for (name, got) in [
        ("mesa.rho", out.mesa_rho.as_slice()),
        ("mesa.xni", out.mesa_xni.as_slice()),
        ("mesa.mod", out.mesa_mod.as_slice()),
        ("res.tst", out.res_tst.as_slice()),
        ("test.sn2", out.test_sn2.as_slice()),
    ] {
        let want = std::fs::read(root.join("eve2").join(name))
            .unwrap_or_else(|err| panic!("read ref {name}: {err}"));
        if got != want.as_slice() {
            let first = got
                .iter()
                .zip(want.iter())
                .position(|(a, b)| a != b)
                .unwrap_or_else(|| got.len().min(want.len()));
            let got_ctx = String::from_utf8_lossy(
                &got[first.saturating_sub(40)..(first + 80).min(got.len())],
            );
            let want_ctx = String::from_utf8_lossy(
                &want[first.saturating_sub(40)..(first + 80).min(want.len())],
            );
            panic!(
                "{name} differs at byte {first} (got {} B, want {} B)\n\
                 GOT : {got_ctx:?}\nWANT: {want_ctx:?}",
                got.len(),
                want.len()
            );
        }
    }
}
