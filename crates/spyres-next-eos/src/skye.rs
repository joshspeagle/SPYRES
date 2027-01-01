// SPDX-License-Identifier: GPL-3.0-or-later
//! `Skye` with the solid-phase derivatives skipped when MESA's own phase
//! test decides the liquid (#2225, idea 3).
//!
//! `decide_phase` (`eos/private/skye_coulomb.f90:144-182`) sets the phase to
//! exactly 0 when `dF_liq < dF_sol - 20 blur` and then uses `dF_sol` only
//! through that comparison and through `dF_sol * 0`. Its derivatives do not
//! reach the output. This module computes the solid free energy as a plain
//! value (one forward derivative where the boundary extrapolation needs
//! `dF/dT`). It takes the shortcut only when the comparison holds with a
//! safety margin far above the rounding difference between that value and
//! the frozen one. The value uses the fast math policy: it only feeds a
//! comparison whose margin is far above its error, and both outcomes near
//! the margin give the same bits. It then calls the frozen `decide_phase` with the value as
//! a constant, so the output is the frozen output bit for bit. Otherwise
//! [`SkyeResult::Undecided`] sends the zone to the frozen path.
//!
//! Borrowed from the frozen engine (labelled), called as is: the liquid
//! branch, the ideal parts, `decide_phase` and `pack_for_export_into`
//! (`spyres-eos`). Reproduced in this module: the order of operations of
//! `skye_eos_into` and `nonideal_corrections`, and the solid formulas
//! (`skye_coulomb_solid.f90:46-345`, `skye_coulomb.f90:279-364`) as values.

use spyres_autodiff::AutoDiffReal2VarOrder3 as D3;
use spyres_const::{
    AMU, BOLTZM, EULERNUM, EV2ERG, FINE, FIVE_THIRDS, KERG, PI, QE, RBOHR,
};
use spyres_eos::skye::coulomb::{
    decide_phase, extrapolate_free_energy, ocp_free_energy,
};
use spyres_eos::skye::coulomb_liquid::{
    excor7_order3, liquid_mixing_rule_correction,
    ocp_liquid_screening_free_energy_correction, ME_IN_AMU,
};
use spyres_eos::skye::coulomb_solid::{
    delta_g_ogata93, delta_g_pc13, ocp_solid_screening_free_energy_correction,
};
use spyres_eos::{
    blend_eos_results, compute_f_ideal_ion, compute_f_rad, compute_xne,
    pack_for_export_into, sifac_constant, EosError, EosEvalOutput, SkyeConfig,
    SkyeSolidMixingRule, I_FRAC_SKYE, NIST_IONIZATION_TABLE_EV,
};
use spyres_next_num::{Fast, MathPolicy};

use crate::helm_store::IdealEle;

/// Departure from MESA (`#192`, `eos/private/ion_offset.f90:58-81`):
/// mass-additive specific ionization energy offset (`erg g^-1`) without
/// MESA's `1 / sum(X_k / A_k)` normalization. Pure `Fe56` (`Z=26, A=56`)
/// gives `~5.9647e14 erg g^-1` instead of `~3.340e16 erg g^-1` (`56x` high).
#[must_use]
pub fn linear_ion_offset_from_za(xa: &[f64], z: &[usize], a: &[f64]) -> f64 {
    let n = xa.len().min(z.len()).min(a.len());
    let mut offset_ev = 0.0_f64;
    for k in 0..n {
        let zk = z[k];
        if (1..=28).contains(&zk) {
            offset_ev += (xa[k] / a[k]) * NIST_IONIZATION_TABLE_EV[zk - 1];
        }
    }
    offset_ev * EV2ERG / AMU
}

/// Exact composition derivative `d e_off / d X_k` (`erg g^-1`) of
/// [`linear_ion_offset_from_za`] (`#192`).
#[must_use]
pub fn linear_ion_offset_d_dx(z: &[usize], a: &[f64]) -> Vec<f64> {
    let n = z.len().min(a.len());
    (0..n)
        .map(|k| {
            let zk = z[k];
            if (1..=28).contains(&zk) {
                NIST_IONIZATION_TABLE_EV[zk - 1] * EV2ERG / (a[k] * AMU)
            } else {
                0.0
            }
        })
        .collect()
}

/// Relative safety margin on the phase comparison.
const MARGIN: f64 = 1.0e-8;
/// Stack capacity for small networks; larger networks spill to the heap via
/// [`Buf`], so there is no fixed species-count limit.
const STACK_SPECIES: usize = 32;

/// Small-buffer container holding up to [`STACK_SPECIES`] items on the stack
/// (zero heap allocation for standard networks) and spilling to a `Vec` for
/// larger networks such as `mesa_80.net` or `mesa_201.net`.
#[allow(clippy::large_enum_variant)] // Stack variant avoids heap alloc for <=32 species.
enum Buf<T: Copy> {
    Stack([T; STACK_SPECIES], usize),
    Heap(Vec<T>),
}

impl<T: Copy> Buf<T> {
    fn zeros(n: usize, zero: T) -> Self {
        if n <= STACK_SPECIES {
            Self::Stack([zero; STACK_SPECIES], n)
        } else {
            Self::Heap(vec![zero; n])
        }
    }

    fn as_slice(&self) -> &[T] {
        match self {
            Self::Stack(arr, n) => &arr[..*n],
            Self::Heap(v) => v.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Stack(arr, n) => &mut arr[..*n],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        match self {
            Self::Stack(_, n) => *n,
            Self::Heap(v) => v.len(),
        }
    }
}

/// Per-species constants of the solid value path (charge and mass only),
/// computed once per network (#2225, idea 4).
#[derive(Debug, Clone, Copy, Default)]
pub struct SolidConst {
    /// `(Z^(5/3) qe^2) / (a_Bohr k_B)`: `Gamma_i = c_gam / (T rs)`.
    c_gam: f64,
    /// `sqrt(3 m_e / m_i) / Z^(7/6)`.
    cotpt: f64,
    /// `Z^(5/3)`.
    z5_3: f64,
    /// Screening fit constants `s`, `b2`, `b3`, `b4`, and
    /// `ATF Z^(2/3) b1`.
    s: f64,
    b2: f64,
    b3: f64,
    b4: f64,
    f_inf0: f64,
    /// Composition moments: `Z^(5/3)` (`FIVE_THIRDS`), `pow5(sqrt Z)`,
    /// `pow3(sqrt(Z + 1))`.
    m53: f64,
    m52: f64,
    m321: f64,
    /// Liquid screening constants (`skye_coulomb_liquid.f90:95-124`).
    l_a: f64,
    l_b: f64,
    l_nu: f64,
    l_cdh: f64,
    l_ctf: f64,
    l_z2: f64,
    l_zm1_2: f64,
    l_zm1_4: f64,
    /// `Z^(7/6)` for the extrapolated liquid OCP.
    z7_6: f64,
    /// Whether the truncated charge indexes `pre_z(1:1000)`.
    valid: bool,
    /// `ln m_i` (amu), for the ideal ions; set for every species.
    ln_mi: f64,
}

impl SolidConst {
    /// `Z^(5/3)` of the truncated charge, as the frozen extrapolation uses it.
    fn c_gam_frozen(&self) -> f64 {
        self.z5_3
    }

    /// The screening exponent `s` (probe access).
    #[doc(hidden)]
    #[must_use]
    pub fn s(&self) -> f64 {
        self.s
    }

    /// Constants for charge `z_in` (truncated as `pre_z`) and ion mass `mi`
    /// (amu).
    #[must_use]
    pub fn new(z_in: f64, mi: f64) -> Self {
        const ATF: f64 = 0.00352;
        let zi = z_in.trunc();
        let ln_mi = spyres_math::log(mi);
        if !(z_in.is_finite() && (1.0..=1000.0).contains(&zi)) {
            return Self {
                ln_mi,
                ..Self::default()
            };
        }
        let z2 = zi * zi;
        let logz_l = spyres_math::log(zi);
        let zm1_3 = spyres_math::pow(zi, -1.0 / 3.0);
        let zm1_2 = spyres_math::pow(zi, -0.5);
        let z5 = z2 * z2 * zi;
        let z6 = z5 * zi;
        let logz = spyres_math::log(zi);
        let z5_3 = spyres_math::pow(zi, 5.0 / 3.0);
        let b1 = 1.0 - 1.1866 * spyres_math::pow(zi, -0.267) + 0.27 / z_in;
        Self {
            c_gam: (z5_3 * QE * QE) / (RBOHR * BOLTZM),
            cotpt: (3.0 * ME_IN_AMU / mi).sqrt()
                / spyres_math::pow(zi, 7.0 / 6.0),
            z5_3,
            s: 1.0 / (1.0 + 1.0e-2 * spyres_math::pow(logz, 1.5) + 0.097 / z2),
            b2: 1.0
                + (2.25 * spyres_math::pow(zi, -1.0 / 3.0))
                    * (1.0 + 0.684 * z5 + 0.222 * z6)
                    / (1.0 + 0.222 * z6),
            b3: 41.5 / (1.0 + logz),
            b4: 0.395 * logz + 0.347 * spyres_math::pow(zi, -1.5),
            f_inf0: ATF * spyres_math::pow(zi, 2.0 / 3.0) * b1,
            m53: spyres_math::pow(z_in, FIVE_THIRDS),
            m52: spyres_math::pow5(z_in.sqrt()),
            m321: spyres_math::pow3((z_in + 1.0).sqrt()),
            l_a: 1.11 * spyres_math::pow(zi, 0.475),
            l_b: 0.2 + 0.078 * (logz_l * logz_l),
            l_nu: 1.16 + 0.08 * logz_l,
            l_cdh: (z_in / 3.0_f64.sqrt())
                * (spyres_math::pow(1.0 + zi, 1.5)
                    - 1.0
                    - spyres_math::pow(zi, 1.5)),
            l_ctf: (18.0 / 175.0)
                * spyres_math::pow(12.0 / PI, 2.0 / 3.0)
                * spyres_math::pow(zi, 7.0 / 3.0)
                * (1.0 - zm1_3 + 0.2 * zm1_2),
            l_z2: z2,
            l_zm1_2: zm1_2,
            l_zm1_4: spyres_math::pow(zi, -0.25),
            z7_6: spyres_math::pow(zi, 7.0 / 6.0),
            valid: true,
            ln_mi,
        }
    }
}

/// Outcome of [`skye_liquid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkyeResult {
    /// The phase test decided the liquid; `out` holds the frozen result.
    Liquid,
    /// The phase test is not decided with margin; use the frozen path.
    Undecided,
}

/// Default divisor `W` in `blur = kT / W` for [`SkyePhaseMode::SmoothBlur`].
pub const DEFAULT_BLUR_DIVISOR: f64 = 100.0;

/// Phase-transition handling mode for `Skye` in `spyres-next-eos`
/// (`#2341`; frozen `spyres-eos` untouched).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SkyePhaseMode {
    /// Frozen `decide_phase`: unblurred `min(dF_liq, dF_sol)` with explicit
    /// `latent_ddlnT` / `latent_ddlnRho` (opt-out switch).
    Standard,
    /// Smooth log-sum-exp softmin of `dF_liq` and `dF_sol` with width
    /// `kT / blur_divisor` (default `100.0`) for all thermodynamics and zero
    /// explicit latent terms so heat is not double-counted, in the coupling
    /// band of a real melting line ([`blur_gate`]); below it the liquid and
    /// above it the solid, the branch fitted there, whichever free energy
    /// is lower. Outside `20 * blur`, takes the exact liquid/solid branch
    /// without computing solid-phase order-3 derivatives in liquid cells.
    SmoothBlur {
        /// Divisor `W` in `blur = kT / W` (e.g. `100.0`, `200.0`, `50.0`).
        blur_divisor: f64,
    },
}

impl Default for SkyePhaseMode {
    fn default() -> Self {
        Self::SmoothBlur {
            blur_divisor: DEFAULT_BLUR_DIVISOR,
        }
    }
}

impl SkyePhaseMode {
    /// Whether this is the default mode (`SmoothBlur { blur_divisor: 100.0 }`).
    #[must_use]
    pub fn is_default(self) -> bool {
        matches!(
            self,
            Self::SmoothBlur { blur_divisor }
                if blur_divisor.to_bits() == DEFAULT_BLUR_DIVISOR.to_bits()
        )
    }

    /// Whether this is the frozen-matching opt-out mode.
    #[must_use]
    pub fn is_standard(self) -> bool {
        matches!(self, Self::Standard)
    }
}

/// Lower edge of the coupling band where [`SkyePhaseMode::SmoothBlur`]
/// blurs the phase: below it the liquid is taken (`#2341`, `#2395`).
pub const BLUR_GAMMA_LO: (f64, f64) = (100.0, 115.0);
/// Upper edge of that band: above it the solid is taken.
pub const BLUR_GAMMA_HI: (f64, f64) = (1000.0, 2000.0);

/// Weight of the smooth phase form at mean ion coupling `gamma_mix`
/// (`Gamma_e <Z^{5/3}>`, number-weighted over the `Skye` species): `1` on
/// `[BLUR_GAMMA_LO.1, BLUR_GAMMA_HI.0]`, `0` below `BLUR_GAMMA_LO.0` and
/// above `BLUR_GAMMA_HI.1`, and a `C^2` step in `ln Gamma` across each
/// edge. Inside a step the finished results of the fitted branch and of
/// the smooth form are blended with this weight, by `Do_Blend` with its
/// weight-derivative terms (`#2395`), so every output and its first
/// derivatives stay continuous.
///
/// Why (`#2341`): the liquid and solid free energies `Skye` compares are
/// fits, each extrapolated outside its range (the solid below
/// `Skye_min_gamma_for_solid`, the liquid above
/// `Skye_max_gamma_for_liquid`). The extrapolations cross far from any
/// melting line, at `Gamma` of order 1 to 100 in helium-rich matter and
/// above about 3000 in carbon and oxygen, and MESA's `min` (`decide_phase`,
/// `skye_coulomb.f90:152`) takes the extrapolated branch wherever it is
/// lower by any amount: a false phase change with its latent heat and a
/// jump in `e(T)` (in a He/C/O mixture at `Gamma` near 8, `grad_ad` 0.77
/// against 0.43 under a blur). No plasma at `Gamma` below 100 is solid and
/// none above about 2000 is liquid, so outside the band the fitted branch
/// is taken. The melting of a one-component plasma lies at `Gamma` near
/// 175, where both fits are in range; the blur window of `0.2 kT` around it
/// spans about 100 to 260 in carbon and oxygen.
#[must_use]
pub fn blur_gate(gamma_mix: D3) -> D3 {
    let gm = gamma_mix.val;
    let (lo_off, lo_on) = BLUR_GAMMA_LO;
    let (hi_on, hi_off) = BLUR_GAMMA_HI;
    if !(gm > lo_off && gm < hi_off) {
        return D3::constant(0.0);
    }
    if gm >= lo_on && gm <= hi_on {
        return D3::constant(1.0);
    }
    let step = |from: f64, to: f64| {
        let (ln_from, ln_to) = (spyres_math::log(from), spyres_math::log(to));
        let u = (gamma_mix.log() - ln_from) / (ln_to - ln_from);
        u * u * u * (D3::constant(10.0) - u * 15.0 + u * u * 6.0)
    };
    if gm < lo_on {
        step(lo_off, lo_on)
    } else {
        D3::constant(1.0) - step(hi_on, hi_off)
    }
}

/// Form A: smooth overflow-safe log-sum-exp softmin of `(df_liq, df_sol)`
/// with blur width `kT / blur_divisor`. Outside `20 * blur`, returns the
/// exact liquid or solid branch with zero latent terms.
#[must_use]
pub fn decide_phase_smooth(
    df_liq: D3,
    df_sol: D3,
    kt: D3,
    blur_divisor: f64,
) -> (D3, D3, D3, D3) {
    let blur = kt / blur_divisor;
    let zero = D3::constant(0.0);
    // At this 20-width cutoff all values match Standard within 7e-8; the
    // 7e-5..4e-4 softmin tail in Cp/grad_ad partials affects the Jacobian only.
    if df_liq.val < df_sol.val - 20.0 * blur.val {
        return (df_liq, zero, zero, zero);
    }
    if df_sol.val < df_liq.val - 20.0 * blur.val {
        return (df_sol, D3::constant(1.0), zero, zero);
    }
    let ex = ((df_liq - df_sol) / blur).exp();
    let phase = ex / (ex + 1.0);
    // Overflow-safe C^inf softmin: -blur * ln(exp(-a/blur) + exp(-b/blur)).
    let df_soft = if df_liq.val <= df_sol.val {
        df_liq
            - blur
                * (D3::constant(1.0) + ((df_liq - df_sol) / blur).exp()).log()
    } else {
        df_sol
            - blur
                * (D3::constant(1.0) + ((df_sol - df_liq) / blur).exp()).log()
    };
    (df_soft, phase, zero, zero)
}

/// Charge moments of the selected `Skye` species (number fractions `ay`
/// normalised per ion) and the electron coupling, as `get_Skye_for_eosdt`
/// forms them (`skye.f90`, `skye_coulomb.f90:59-100`).
struct Coupling {
    zmean: f64,
    z2mean: f64,
    z52: f64,
    z53: f64,
    z321: f64,
    s_mix: f64,
    /// Electron-sphere radius (Bohr units).
    rs: D3,
    /// Electron coupling `Gamma_e`.
    game: D3,
}

#[allow(clippy::similar_names)]
fn coupling(ay: &[f64], azion: &[f64], xnefer: D3, temp: D3) -> Coupling {
    let (mut zmean, mut z2mean, mut z52, mut z53, mut z321, mut s_mix) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0_f64);
    for (&y, &zv) in ay.iter().zip(azion) {
        zmean += y * zv;
        z2mean += y * zv * zv;
        z53 += y * spyres_math::pow(zv, FIVE_THIRDS);
        z52 += y * spyres_math::pow5(zv.sqrt());
        z321 += y * zv * spyres_math::pow3((zv + 1.0).sqrt());
        s_mix -= y * spyres_math::log(y);
    }
    let dens = xnefer * (RBOHR * RBOHR * RBOHR);
    let rs = (3.0 / ((4.0 * PI) * dens)).powf(1.0 / 3.0);
    let game = (QE * QE) / ((RBOHR * BOLTZM) * temp * rs);
    Coupling {
        zmean,
        z2mean,
        z52,
        z53,
        z321,
        s_mix,
        rs,
        game,
    }
}

/// Mean ion coupling `Gamma_e <Z^(5/3)>` of the `Skye` species at
/// `(temp_in, den_in)` (K, g cm^-3), the argument of [`blur_gate`]; `None`
/// when `Skye` would refuse the composition (too many species).
/// As [`skye_mean_coupling`], optionally pinning the species selection to
/// `xa_select` (selecting `j` iff `xa_select[j] > limit && xa[j] > 0.0`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn skye_mean_coupling_with_select(
    config: &SkyeConfig,
    temp_in: f64,
    den_in: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    xa_select: Option<&[f64]>,
    z: &[usize],
    acmi_in: &[f64],
    a_in: &[f64],
) -> Option<f64> {
    let sel = select_with_ref(
        config.mass_fraction_limit_for_skye,
        xa,
        xa_select,
        z,
        acmi_in,
        a_in,
    );
    let xnefer = compute_xne(D3::var2(den_in), 1.0 / abar, zbar);
    let c = coupling(
        &sel.ya.as_slice()[..sel.n],
        &sel.azion.as_slice()[..sel.n],
        xnefer,
        D3::var1(temp_in),
    );
    Some(c.game.val * c.z53)
}

/// Mean ion coupling `Gamma_e <Z^(5/3)>` of the `Skye` species at
/// `(temp_in, den_in)` (K, g cm^-3), the argument of [`blur_gate`]; `None`
/// when `Skye` would refuse the composition (too many species).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn skye_mean_coupling(
    config: &SkyeConfig,
    temp_in: f64,
    den_in: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    z: &[usize],
    acmi_in: &[f64],
    a_in: &[f64],
) -> Option<f64> {
    skye_mean_coupling_with_select(
        config, temp_in, den_in, abar, zbar, xa, None, z, acmi_in, a_in,
    )
}

/// The non-ideal free energies of the liquid and the solid branch, per ion
/// per `kT`, before the phase-independent terms (`nonideal_corrections`,
/// `skye_coulomb.f90:104-112`).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
fn branch_free_energies(
    config: &SkyeConfig,
    ay: &[f64],
    azion: &[f64],
    acmi: &[f64],
    temp: D3,
    rs: D3,
    game: D3,
    (zmean, z2mean, z52, z53, z321): (f64, f64, f64, f64, f64),
) -> Result<(D3, D3), EosError> {
    const TINY: f64 = 1.0e-7;
    let mut df_liq_0 = D3::constant(0.0);
    let mut df_sol_0 = D3::constant(0.0);
    for i in 0..ay.len() {
        if ay[i] > TINY && azion[i] != 0.0 {
            let f_l = extrapolate_free_energy(
                0,
                temp,
                rs,
                azion[i],
                acmi[i],
                config.skye_min_gamma_for_solid,
                config.skye_max_gamma_for_liquid,
            )? + ocp_liquid_screening_free_energy_correction(
                azion[i], acmi[i], game, rs,
            )?;
            let f_s = extrapolate_free_energy(
                1,
                temp,
                rs,
                azion[i],
                acmi[i],
                config.skye_min_gamma_for_solid,
                config.skye_max_gamma_for_liquid,
            )? + ocp_solid_screening_free_energy_correction(
                azion[i], acmi[i], game, rs,
            )?;
            df_liq_0 = df_liq_0 + f_l * ay[i];
            df_sol_0 = df_sol_0 + f_s * ay[i];
        }
    }
    df_liq_0 = df_liq_0
        + liquid_mixing_rule_correction(
            rs, game, zmean, z2mean, z52, z53, z321,
        );
    df_sol_0 = df_sol_0
        + solid_mixing_d3(config.skye_solid_mixing_rule, ay, azion, game);
    Ok((df_liq_0, df_sol_0))
}

/// Diagnostic (`#2395`): `(dF_liq - dF_sol, Gamma_mix)`, the gap between the
/// non-ideal liquid and solid free energies per ion per `kT` and the mean
/// ion coupling, at `(temp_in, den_in)`.
///
/// # Errors
/// A frozen branch error, or too many species.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn skye_branch_gap(
    config: &SkyeConfig,
    temp_in: f64,
    den_in: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    z: &[usize],
    acmi_in: &[f64],
    a_in: &[f64],
) -> Result<(f64, f64), EosError> {
    let temp = D3::var1(temp_in);
    let den = D3::var2(den_in);
    let sel = select(config.mass_fraction_limit_for_skye, xa, z, acmi_in, a_in);
    let (azion, acmi, ay) = (
        &sel.azion.as_slice()[..sel.n],
        &sel.acmi.as_slice()[..sel.n],
        &sel.ya.as_slice()[..sel.n],
    );
    let xnefer = compute_xne(den, 1.0 / abar, zbar);
    let c = coupling(ay, azion, xnefer, temp);
    let (l, s) = branch_free_energies(
        config,
        ay,
        azion,
        acmi,
        temp,
        c.rs,
        c.game,
        (c.zmean, c.z2mean, c.z52, c.z53, c.z321),
    )?;
    Ok((l.val - s.val, c.game.val * c.z53))
}

/// Evaluates `get_Skye_for_eosdt` into `out` under [`SkyePhaseMode::SmoothBlur`],
/// calling the public frozen `spyres-eos` branch functions with full order-3
/// derivatives.
///
/// # Errors
/// Returns any `EosError` from the frozen branch evaluations or packing.
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::too_many_lines
)]
pub fn skye_phase_eval(
    config: &SkyeConfig,
    ht: &(impl IdealEle + ?Sized),
    temp_in: f64,
    den_in: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    z: &[usize],
    acmi_in: &[f64],
    a_in: &[f64],
    mode: SkyePhaseMode,
    out: &mut EosEvalOutput,
) -> Result<(), EosError> {
    skye_phase_eval_with_select(
        config, ht, temp_in, den_in, abar, zbar, xa, None, z, acmi_in, a_in,
        mode, out,
    )
}

/// As [`skye_phase_eval`], optionally pinning species selection to
/// `xa_select` so finite-difference states share the same active species set.
///
/// # Errors
/// As [`skye_phase_eval`].
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::too_many_lines
)]
pub fn skye_phase_eval_with_select(
    config: &SkyeConfig,
    ht: &(impl IdealEle + ?Sized),
    temp_in: f64,
    den_in: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    xa_select: Option<&[f64]>,
    z: &[usize],
    acmi_in: &[f64],
    a_in: &[f64],
    mode: SkyePhaseMode,
    out: &mut EosEvalOutput,
) -> Result<(), EosError> {
    let species = xa.len().min(z.len()).min(acmi_in.len()).min(a_in.len());
    let temp = D3::var1(temp_in);
    let logtemp = temp.log10();
    let den = D3::var2(den_in);
    let ytot1 = 1.0 / abar;
    let ye = ytot1 * zbar;
    let din = ye * den.val;
    let f_rad = compute_f_rad(temp, den);
    let sel = select_with_ref(
        config.mass_fraction_limit_for_skye,
        xa,
        xa_select,
        z,
        acmi_in,
        a_in,
    );
    let (azion, acmi, ay) = (
        &sel.azion.as_slice()[..sel.n],
        &sel.acmi.as_slice()[..sel.n],
        &sel.ya.as_slice()[..sel.n],
    );
    let mut f_ideal_ion = compute_f_ideal_ion(temp, den, abar, acmi, ay);
    let xnefer = compute_xne(den, ytot1, zbar);

    let Coupling {
        zmean,
        z2mean,
        z52,
        z53,
        z321,
        s_mix,
        rs,
        game,
    } = coupling(ay, azion, xnefer, temp);
    let f_phase_independent = excor7_order3(rs, game) * zmean - s_mix;

    let (df_liq_0, df_sol_0) = branch_free_energies(
        config,
        ay,
        azion,
        acmi,
        temp,
        rs,
        game,
        (zmean, z2mean, z52, z53, z321),
    )?;
    let kt = (temp * KERG) / (abar * AMU);
    let df_liq = (df_liq_0 + f_phase_independent) * kt;
    let df_sol = (df_sol_0 + f_phase_independent) * kt;
    // `second` holds the default softmin and the gate weight inside a ramp.
    let ((df, phase, lt, lr), second) = match mode {
        SkyePhaseMode::SmoothBlur { blur_divisor } => {
            // Outside the melting band only the branch fitted there is
            // physical (#2341): the liquid below it, the solid above it.
            let gamma_mix = game * z53;
            let zero = D3::constant(0.0);
            let liquid_side = gamma_mix.val < BLUR_GAMMA_LO.1;
            let frozen = decide_phase(df_liq, df_sol, kt, temp, den);
            #[allow(clippy::float_cmp)]
            let fitted =
                if frozen.phase.val == f64::from(u8::from(!liquid_side)) {
                    // MESA's `min` already takes the fitted branch: its output,
                    // bit for bit.
                    (
                        frozen.df,
                        frozen.phase,
                        frozen.latent_ddln_t,
                        frozen.latent_ddln_rho,
                    )
                } else if liquid_side {
                    (df_liq, zero, zero, zero)
                } else {
                    (df_sol, D3::constant(1.0), zero, zero)
                };
            let w = blur_gate(gamma_mix);
            if w.val == 0.0 {
                (fitted, None)
            } else {
                let smooth =
                    decide_phase_smooth(df_liq, df_sol, kt, blur_divisor);
                // `blur_gate` returns exactly 1 inside the band.
                #[allow(clippy::float_cmp)]
                let inside = w.val == 1.0;
                #[allow(clippy::float_cmp)]
                let same = smooth.0.val == fitted.0.val
                    && smooth.1.val == fitted.1.val;
                if inside {
                    (smooth, None)
                } else if same {
                    (fitted, None)
                } else {
                    // In a ramp both are finished and their results blended
                    // (#2395), as `Skye` is joined to the lower cascade.
                    (fitted, Some((smooth, w)))
                }
            }
        }
        SkyePhaseMode::Standard => {
            let o = decide_phase(df_liq, df_sol, kt, temp, den);
            ((o.df, o.phase, o.latent_ddln_t, o.latent_ddln_rho), None)
        }
    };

    if config.skye_use_ion_offsets {
        let offset = linear_ion_offset_from_za(
            &xa[..species],
            &z[..species],
            &a_in[..species],
        );
        f_ideal_ion = f_ideal_ion + offset;
    }
    let (f_ele, etaele, _) = ht.ideal_ele(temp.val, din, logtemp.val, ye)?;
    pack_for_export_into(
        f_ideal_ion,
        df,
        f_rad,
        f_ele,
        temp,
        den,
        xnefer,
        etaele,
        abar,
        zbar,
        phase,
        lt,
        lr,
        out,
    )?;
    if let Some(((df_b, phase_b, lt_b, lr_b), w)) = second {
        let mut b = out.clone();
        pack_for_export_into(
            f_ideal_ion,
            df_b,
            f_rad,
            f_ele,
            temp,
            den,
            xnefer,
            etaele,
            abar,
            zbar,
            phase_b,
            lt_b,
            lr_b,
            &mut b,
        )?;
        // `Do_Blend` with weight `1 - w` on the fitted branch, its own
        // derivative terms included; `w` is already a smoothstep.
        let n_dxa = out.d_dxa.len();
        out.d_dxa.clear();
        b.d_dxa.clear();
        let a = 1.0 - w.val;
        let da_dlog_t = -w.d1val1 * temp.val * std::f64::consts::LN_10;
        let da_dlog_rho = -w.d1val2 * den.val * std::f64::consts::LN_10;
        *out = blend_eos_results(a, da_dlog_t, da_dlog_rho, true, out, &b);
        out.d_dxa = vec![[0.0; spyres_eos::NUM_EOS_D_DXA_RESULTS]; n_dxa];
    }
    out.d_dxa.fill([0.0; spyres_eos::NUM_EOS_D_DXA_RESULTS]);
    out.set_single_component_fraction(I_FRAC_SKYE);
    Ok(())
}

/// Species above the `Skye` mass-fraction limit (`with_skye_weights`).
struct Selected {
    n: usize,
    /// Network index of each selected species.
    idx: Buf<usize>,
    azion: Buf<f64>,
    acmi: Buf<f64>,
    ya: Buf<f64>,
}

fn select(
    limit: f64,
    xa: &[f64],
    z: &[usize],
    acmi_in: &[f64],
    a_in: &[f64],
) -> Selected {
    select_with_ref(limit, xa, None, z, acmi_in, a_in)
}

fn select_with_ref(
    limit: f64,
    xa: &[f64],
    xa_select: Option<&[f64]>,
    z: &[usize],
    acmi_in: &[f64],
    a_in: &[f64],
) -> Selected {
    let species = xa.len().min(z.len()).min(acmi_in.len()).min(a_in.len());
    let gate = xa_select.filter(|g| g.len() >= species).unwrap_or(xa);
    let mut count = 0_usize;
    for j in 0..species {
        if gate[j] > limit && xa[j] > 0.0 {
            count += 1;
        }
    }
    if count == 0 && xa_select.is_some() {
        return select(limit, xa, z, acmi_in, a_in);
    }
    let mut idx = Buf::zeros(count, 0_usize);
    let mut azion = Buf::zeros(count, 0.0_f64);
    let mut acmi = Buf::zeros(count, 0.0_f64);
    let mut ya = Buf::zeros(count, 0.0_f64);
    let mut a_sel = Buf::zeros(count, 0.0_f64);
    let mut sel_x = Buf::zeros(count, 0.0_f64);
    let mut norm = 0.0_f64;
    let mut n = 0_usize;
    {
        let idx_s = idx.as_mut_slice();
        let az_s = azion.as_mut_slice();
        let ac_s = acmi.as_mut_slice();
        let a_s = a_sel.as_mut_slice();
        let x_s = sel_x.as_mut_slice();
        for j in 0..species {
            if gate[j] > limit && xa[j] > 0.0 {
                #[allow(clippy::cast_precision_loss)]
                {
                    az_s[n] = z[j] as f64;
                }
                idx_s[n] = j;
                ac_s[n] = acmi_in[j];
                a_s[n] = a_in[j];
                x_s[n] = xa[j];
                norm += xa[j];
                n += 1;
            }
        }
    }
    for x in sel_x.as_mut_slice() {
        *x /= norm;
    }
    let mut ya_norm = 0.0_f64;
    {
        let ya_s = ya.as_mut_slice();
        let x_s = sel_x.as_slice();
        let a_s = a_sel.as_slice();
        for i in 0..n {
            let y = x_s[i] / a_s[i];
            ya_s[i] = y;
            ya_norm += y;
        }
    }
    for y in ya.as_mut_slice() {
        *y /= ya_norm;
    }
    Selected {
        n,
        idx,
        azion,
        acmi,
        ya,
    }
}

/// Evaluates `get_Skye_for_eosdt` into `out` when the liquid is decided.
///
/// # Errors
///
/// A frozen error from the liquid branch (the caller then runs the frozen
/// path, which handles it its own way).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn skye_liquid(
    config: &SkyeConfig,
    ht: &(impl IdealEle + ?Sized),
    temp_in: f64,
    den_in: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    z: &[usize],
    acmi_in: &[f64],
    a_in: &[f64],
    consts: &[SolidConst],
    compiled: bool,
    out: &mut EosEvalOutput,
) -> Result<SkyeResult, EosError> {
    skye_liquid_with_blur(
        config,
        ht,
        temp_in,
        den_in,
        abar,
        zbar,
        xa,
        z,
        acmi_in,
        a_in,
        consts,
        compiled,
        DEFAULT_BLUR_DIVISOR,
        out,
    )
}

/// As [`skye_liquid`], pinning species selection to `xa_select` so
/// finite-difference states share the same active species set.
///
/// # Errors
///
/// As [`skye_liquid`].
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn skye_liquid_with_select(
    config: &SkyeConfig,
    ht: &(impl IdealEle + ?Sized),
    temp_in: f64,
    den_in: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    xa_select: Option<&[f64]>,
    z: &[usize],
    acmi_in: &[f64],
    a_in: &[f64],
    consts: &[SolidConst],
    compiled: bool,
    out: &mut EosEvalOutput,
) -> Result<SkyeResult, EosError> {
    skye_liquid_with_blur_and_select(
        config,
        ht,
        temp_in,
        den_in,
        abar,
        zbar,
        xa,
        xa_select,
        z,
        acmi_in,
        a_in,
        consts,
        compiled,
        DEFAULT_BLUR_DIVISOR,
        out,
    )
}

/// As [`skye_liquid`], using `blur_divisor` (`blur = kT / blur_divisor`) in
/// the liquid-decided safety margin so [`SkyePhaseMode::SmoothBlur`] skips
/// solid-phase order-3 derivatives outside `20 * blur`.
///
/// # Errors
///
/// As [`skye_liquid`].
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn skye_liquid_with_blur(
    config: &SkyeConfig,
    ht: &(impl IdealEle + ?Sized),
    temp_in: f64,
    den_in: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    z: &[usize],
    acmi_in: &[f64],
    a_in: &[f64],
    consts: &[SolidConst],
    compiled: bool,
    blur_divisor: f64,
    out: &mut EosEvalOutput,
) -> Result<SkyeResult, EosError> {
    skye_liquid_with_blur_and_select(
        config,
        ht,
        temp_in,
        den_in,
        abar,
        zbar,
        xa,
        None,
        z,
        acmi_in,
        a_in,
        consts,
        compiled,
        blur_divisor,
        out,
    )
}

/// As [`skye_liquid_with_blur`], pinning species selection to `xa_select`.
///
/// # Errors
///
/// As [`skye_liquid`].
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn skye_liquid_with_blur_and_select(
    config: &SkyeConfig,
    ht: &(impl IdealEle + ?Sized),
    temp_in: f64,
    den_in: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    xa_select: Option<&[f64]>,
    z: &[usize],
    acmi_in: &[f64],
    a_in: &[f64],
    consts: &[SolidConst],
    compiled: bool,
    blur_divisor: f64,
    out: &mut EosEvalOutput,
) -> Result<SkyeResult, EosError> {
    skye_liquid_cut_with_select(
        config,
        ht,
        temp_in,
        den_in,
        abar,
        zbar,
        xa,
        xa_select,
        z,
        acmi_in,
        a_in,
        consts,
        compiled,
        blur_divisor,
        WeakCut::On,
        out,
    )
}

/// Whether [`skye_liquid_cut`] skips the solid value in the weak-coupling
/// region ([`weak_liquid`]).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeakCut {
    /// Compute the solid value in every zone.
    Off,
    /// Skip it inside the region (the default path).
    On,
    /// Decide only the zones inside the region; every other zone is
    /// [`SkyeResult::Undecided`] (for counting the zones the cut takes).
    Only,
}

/// As [`skye_liquid_with_blur`], with the weak-coupling cut set by `cut`
/// (for the test that the cut leaves every output bit unchanged).
///
/// # Errors
///
/// As [`skye_liquid`].
#[doc(hidden)]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn skye_liquid_cut(
    config: &SkyeConfig,
    ht: &(impl IdealEle + ?Sized),
    temp_in: f64,
    den_in: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    z: &[usize],
    acmi_in: &[f64],
    a_in: &[f64],
    consts: &[SolidConst],
    compiled: bool,
    blur_divisor: f64,
    cut: WeakCut,
    out: &mut EosEvalOutput,
) -> Result<SkyeResult, EosError> {
    skye_liquid_cut_with_select(
        config,
        ht,
        temp_in,
        den_in,
        abar,
        zbar,
        xa,
        None,
        z,
        acmi_in,
        a_in,
        consts,
        compiled,
        blur_divisor,
        cut,
        out,
    )
}

/// As [`skye_liquid_cut`], pinning species selection to `xa_select`.
///
/// # Errors
///
/// As [`skye_liquid`].
#[doc(hidden)]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn skye_liquid_cut_with_select(
    config: &SkyeConfig,
    ht: &(impl IdealEle + ?Sized),
    temp_in: f64,
    den_in: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    xa_select: Option<&[f64]>,
    z: &[usize],
    acmi_in: &[f64],
    a_in: &[f64],
    consts: &[SolidConst],
    compiled: bool,
    blur_divisor: f64,
    cut: WeakCut,
    out: &mut EosEvalOutput,
) -> Result<SkyeResult, EosError> {
    let species = xa.len().min(z.len()).min(acmi_in.len()).min(a_in.len());
    let temp = D3::var1(temp_in);
    let logtemp = temp.log10();
    let den = D3::var2(den_in);
    let ytot1 = 1.0 / abar;
    let ye = ytot1 * zbar;
    let din = ye * den.val;
    let f_rad = compute_f_rad(temp, den);

    let sel = select_with_ref(
        config.mass_fraction_limit_for_skye,
        xa,
        xa_select,
        z,
        acmi_in,
        a_in,
    );
    let (azion, acmi, ya) = (
        &sel.azion.as_slice()[..sel.n],
        &sel.acmi.as_slice()[..sel.n],
        &sel.ya.as_slice()[..sel.n],
    );
    let mut sc = Buf::zeros(sel.n, SolidConst::default());
    for (c, &j) in sc
        .as_mut_slice()
        .iter_mut()
        .zip(&sel.idx.as_slice()[..sel.n])
    {
        *c = *consts.get(j).ok_or(EosError::InvalidState {
            context: "skye_liquid",
            detail: String::from("species constants"),
        })?;
    }
    let mut f_ideal_ion = if compiled {
        let mut ln_w = Buf::zeros(sel.n, 0.0_f64);
        for (l, c) in ln_w.as_mut_slice().iter_mut().zip(sc.as_slice()) {
            *l = c.ln_mi;
        }
        f_ideal_ion_compiled(temp, den, abar, ya, ln_w.as_slice())
    } else {
        compute_f_ideal_ion(temp, den, abar, acmi, ya)
    };
    let xnefer = compute_xne(den, ytot1, zbar);
    let cut = if config_allows_cut(config, blur_divisor) {
        cut
    } else if cut == WeakCut::Only {
        return Ok(SkyeResult::Undecided);
    } else {
        WeakCut::Off
    };
    let Some((df, phase, lt, lr)) = nonideal_liquid(
        ya,
        azion,
        acmi,
        sc.as_slice(),
        compiled,
        config.skye_min_gamma_for_solid,
        config.skye_max_gamma_for_liquid,
        config.skye_solid_mixing_rule,
        den,
        temp,
        xnefer,
        abar,
        blur_divisor,
        cut,
    )?
    else {
        return Ok(SkyeResult::Undecided);
    };
    if config.skye_use_ion_offsets {
        let offset = linear_ion_offset_from_za(
            &xa[..species],
            &z[..species],
            &a_in[..species],
        );
        f_ideal_ion = f_ideal_ion + offset;
    }
    let (f_ele, etaele, _) = ht.ideal_ele(temp.val, din, logtemp.val, ye)?;
    pack_for_export_into(
        f_ideal_ion,
        df,
        f_rad,
        f_ele,
        temp,
        den,
        xnefer,
        etaele,
        abar,
        zbar,
        phase,
        lt,
        lr,
        out,
    )?;
    out.d_dxa.fill([0.0; spyres_eos::NUM_EOS_D_DXA_RESULTS]);
    out.set_single_component_fraction(I_FRAC_SKYE);
    Ok(SkyeResult::Liquid)
}

/// The weak-coupling region of [`weak_liquid`], in which the solid value is
/// skipped. A numerical cut, not a proof: on a grid of log T 6.5-9.5,
/// log rho -4 to 11, pure and mixed compositions of every charge 1-28 and
/// random mixtures (`tests/skye_weak_cut.rs`), the smallest solid-minus-
/// liquid gap inside it is above 1 kT per ion, while the liquid test needs
/// `20 / blur_divisor` (0.4 at most here) plus a margin near 1e-7.
mod weak {
    /// Electron-sphere radius `rs` (Bohr units): the lower bound keeps out
    /// relativistic, strongly screened matter, where hydrogen's gap closes.
    pub const RS_MIN: f64 = 0.03;
    /// Upper bound of `rs` covered by the grid.
    pub const RS_MAX: f64 = 30.0;
    /// Number-weighted mean ion coupling `Gamma_e <Z^(5/3)>`.
    pub const GAMMA_MEAN_MAX: f64 = 1.0;
    /// Lower bound of the mean coupling covered by the grid.
    pub const GAMMA_MEAN_MIN: f64 = 1.0e-5;
    /// Coupling of the most strongly coupled species.
    pub const GAMMA_MAX: f64 = 30.0;
    /// Above this `rs` any hydrogen fraction is allowed: pure hydrogen's
    /// gap is above 2 kT there.
    pub const RS_MIN_ANY_H: f64 = 0.3;
    /// Quantum parameter `T_p / T = Gamma_i cotpt_i / sqrt(rs)` of each
    /// species: the grid reaches 0.07 inside the region.
    pub const TPT_MAX: f64 = 0.1;
    /// Number fraction of hydrogen (charge 1) among the charged species:
    /// hydrogen's gap is below 1 kT near `rs = 0.05`.
    pub const Y_H_MAX: f64 = 0.1;
    /// Number fraction of charged species: the free energies are per
    /// particle, so free neutrons scale the gap down by this fraction.
    pub const Y_ION_MIN: f64 = 0.9;
    /// Largest charge covered by the grid.
    pub const Z_MAX: f64 = 28.0;
    /// Smallest blur divisor allowed (`20 blur = 20 kT / divisor`).
    pub const BLUR_DIVISOR_MIN: f64 = 50.0;
}

/// Whether the controls are those the weak-coupling cut was checked with:
/// the default solid boundary and mixing rule, and a blur no wider than
/// `kT / 50`.
#[allow(clippy::float_cmp)]
fn config_allows_cut(config: &SkyeConfig, blur_divisor: f64) -> bool {
    let d = SkyeConfig::default();
    config.skye_min_gamma_for_solid == d.skye_min_gamma_for_solid
        && config.skye_max_gamma_for_liquid == d.skye_max_gamma_for_liquid
        && config.skye_solid_mixing_rule == SkyeSolidMixingRule::Pc
        && d.skye_solid_mixing_rule == SkyeSolidMixingRule::Pc
        && blur_divisor >= weak::BLUR_DIVISOR_MIN
}

/// Whether the zone lies in the checked weak-coupling region ([`weak`]).
/// `z53` is `sum y Z^(5/3)` over all selected species.
#[allow(clippy::float_cmp)] // charge 1 is exact
fn weak_liquid(
    ay: &[f64],
    azion: &[f64],
    sc: &[SolidConst],
    game: f64,
    rs: f64,
    z53: f64,
) -> bool {
    const TINY: f64 = 1.0e-7;
    let g_mean = game * z53;
    if !(weak::RS_MIN..=weak::RS_MAX).contains(&rs)
        || !(weak::GAMMA_MEAN_MIN..=weak::GAMMA_MEAN_MAX).contains(&g_mean)
    {
        return false;
    }
    let sqrt_rs = rs.sqrt();
    let (mut y_all, mut y_ion, mut y_h) = (0.0, 0.0, 0.0);
    for i in 0..ay.len().min(azion.len()) {
        y_all += ay[i];
        if azion[i] != 0.0 {
            y_ion += ay[i];
        }
        if azion[i] == 1.0 {
            y_h += ay[i];
        }
        if ay[i] > TINY && azion[i] != 0.0 {
            let g = sc[i].z5_3 * game;
            if azion[i] > weak::Z_MAX
                || g > weak::GAMMA_MAX
                || g * sc[i].cotpt > weak::TPT_MAX * sqrt_rs
            {
                return false;
            }
        }
    }
    y_ion >= weak::Y_ION_MIN * y_all
        && (y_h <= weak::Y_H_MAX * y_ion || rs >= weak::RS_MIN_ANY_H)
}

/// `nonideal_corrections` with the solid branch as a value. `None` when the
/// liquid is not decided with margin.
#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::similar_names,
    clippy::too_many_lines
)]
fn nonideal_liquid(
    ay: &[f64],
    azion: &[f64],
    acmi: &[f64],
    sc: &[SolidConst],
    compiled: bool,
    min_gamma_for_solid: f64,
    max_gamma_for_liquid: f64,
    rule: SkyeSolidMixingRule,
    rho: D3,
    temp: D3,
    xnefer: D3,
    abar: f64,
    blur_divisor: f64,
    cut: WeakCut,
) -> Result<Option<(D3, D3, D3, D3)>, EosError> {
    const TINY: f64 = 1.0e-7;
    let nmix = ay.len().min(azion.len()).min(acmi.len());
    let (mut zmean, mut z2mean, mut z52, mut z53, mut z321, mut s_mix) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0_f64);
    for ix in 0..nmix {
        let y = ay[ix];
        let z = azion[ix];
        let c = &sc[ix];
        zmean += y * z;
        z2mean += y * z * z;
        z53 += y * c.m53;
        z52 += y * c.m52;
        z321 += y * z * c.m321;
        s_mix -= y * spyres_math::log(y);
    }
    let dens = xnefer * (RBOHR * RBOHR * RBOHR);
    let rs = (3.0 / ((4.0 * PI) * dens)).powf(1.0 / 3.0);
    let game = (QE * QE) / ((RBOHR * BOLTZM) * temp * rs);
    let f_phase_independent = excor7_order3(rs, game) * zmean - s_mix;

    let xr_c0 = spyres_math::pow(9.0 * PI / 4.0, 1.0 / 3.0) * FINE;
    let shared = ScreenShared::new(game, rs, xr_c0);
    // Liquid branch, as the frozen `nonideal_corrections_phase(.., 0, ..)`,
    // keeping each species' screening value for the solid estimate.
    let mut df = D3::constant(0.0);
    let mut f_liq_scr = Buf::zeros(nmix, 0.0_f64);
    let f_liq_scr_s = f_liq_scr.as_mut_slice();
    let mut sol = 0.0_f64;
    let mut sol_abs = 0.0_f64;
    // Idea 5: the classical OCP depends on `Gamma_i = Z_i^(5/3) ge` only and
    // the quantum correction on `tpt_i = Z_i^(5/3) cotpt_i ge / sqrt(rs)`
    // only, so each species is a one-variable jet and the sum over species
    // is chained into the two-variable jet once per zone.
    let mut sum_c = J::c(0.0);
    let mut sum_q = J::c(0.0);
    let q_d3 = if compiled {
        game / rs.sqrt()
    } else {
        D3::constant(0.0)
    };
    let sj = compiled.then(|| ScreenJets::new(game.val, rs.val, xr_c0));
    let mut sum_s = D3::constant(0.0);
    for i in 0..nmix {
        if ay[i] > TINY && azion[i] != 0.0 {
            let c = &sc[i];
            if !c.valid {
                return Err(EosError::InvalidState {
                    context: "skye_liquid",
                    detail: String::from("charge outside pre_z"),
                });
            }
            if compiled && c.z5_3 * game.val < max_gamma_for_liquid {
                let scr = liquid_screening_jet(
                    c,
                    azion[i],
                    game.val,
                    sj.as_ref().ok_or(EosError::InvalidState {
                        context: "skye_liquid",
                        detail: String::new(),
                    })?,
                );
                f_liq_scr_s[i] = scr.val;
                sum_s = sum_s + scr * ay[i];
                let k = c.z5_3 * c.cotpt;
                sum_c = sum_c.add(
                    classical_jet(J::var(c.z5_3 * game.val))
                        .chain_scale(c.z5_3)
                        .scale(ay[i]),
                );
                sum_q = sum_q.add(
                    quantum_jet(J::var(k * q_d3.val))
                        .chain_scale(k)
                        .scale(ay[i]),
                );
            } else {
                let scr = liquid_screening(c, azion[i], game, rs, &shared);
                f_liq_scr_s[i] = scr.val;
                let mut f = liquid_extrapolated(
                    temp,
                    rs,
                    c,
                    acmi[i],
                    max_gamma_for_liquid,
                );
                f = f + scr;
                df = df + f * ay[i];
            }
        }
    }
    if compiled {
        df = df
            + game.make_unary_operator(sum_c.v, sum_c.d1, sum_c.d2, sum_c.d3)
            + q_d3.make_unary_operator(sum_q.v, sum_q.d1, sum_q.d2, sum_q.d3)
            + sum_s.compose_binary(game, rs);
    }
    let fmix =
        liquid_mixing_rule_correction(rs, game, zmean, z2mean, z52, z53, z321);
    let df_liq_0 = df + fmix;
    if cut != WeakCut::Off && weak_liquid(ay, azion, sc, game.val, rs.val, z53)
    {
        // Inside the checked region the solid lies at least 1 kT per ion
        // above the liquid, far above `20 blur + margin`, so the test below
        // would decide the liquid. `decide_phase` then reads `dF_sol` only
        // through that comparison and `dF_sol * 0`, whose zero cancels
        // (`x + 0 - x` is +0 whatever the sign of the zero); any finite
        // value above the liquid gives the same bits as the solid value.
        // A non-finite liquid value takes the full path, which declines it.
        let kt = (temp * KERG) / (abar * AMU);
        let df_liq = (df_liq_0 + f_phase_independent) * kt;
        if df_liq.val.is_finite() && kt.val.is_finite() {
            let o = decide_phase(df_liq, D3::constant(f64::MAX), kt, temp, rho);
            return Ok(Some((
                o.df,
                o.phase,
                o.latent_ddln_t,
                o.latent_ddln_rho,
            )));
        }
    }
    if cut == WeakCut::Only {
        return Ok(None);
    }

    // Solid branch as a value.
    let xr_consts = (
        spyres_math::pow(9.0 * PI / 4.0, 1.0 / 3.0) * FINE,
        3.0 * spyres_math::pow(4.0 / (9.0 * PI), 2.0 / 3.0),
    );
    for i in 0..nmix {
        if ay[i] > TINY && azion[i] != 0.0 {
            let f = solid_extrapolated(
                temp.val,
                rs.val,
                &sc[i],
                min_gamma_for_solid,
            ) + solid_screening(
                &sc[i],
                game.val,
                rs.val,
                xr_consts,
                f_liq_scr_s[i],
            );
            sol += f * ay[i];
            sol_abs += (f * ay[i]).abs();
        }
    }
    let smix = solid_mixing(rule, ay, azion, sc, game.val);
    let df_sol_0 = sol + smix;
    sol_abs += smix.abs();

    let kt = (temp * KERG) / (abar * AMU);
    let df_liq = (df_liq_0 + f_phase_independent) * kt;
    let df_sol = (df_sol_0 + f_phase_independent.val) * kt.val;
    let blur = kt.val / blur_divisor;
    let margin = MARGIN
        * (df_sol.abs()
            + df_liq.val.abs()
            + (sol_abs + f_phase_independent.val.abs()) * kt.val);
    if !(df_sol.is_finite()
        && margin.is_finite()
        && df_liq.val < df_sol - 20.0 * blur - margin)
    {
        return Ok(None);
    }
    let o = decide_phase(df_liq, D3::constant(df_sol), kt, temp, rho);
    Ok(Some((o.df, o.phase, o.latent_ddln_t, o.latent_ddln_rho)))
}

/// `extrapolate_free_energy(0, ..)` with the charge constants precomputed;
/// the same operations as the frozen function (`skye_coulomb.f90:279-364`).
fn liquid_extrapolated(
    temp: D3,
    rs: D3,
    c: &SolidConst,
    cmi: f64,
    max_gamma_for_liquid: f64,
) -> D3 {
    let gami = (c.c_gam_frozen() * QE * QE) / ((RBOHR * BOLTZM) * temp * rs);
    let cotpt = (3.0 * ME_IN_AMU / cmi).sqrt() / c.z7_6;
    let tpt = gami * cotpt / rs.sqrt();
    if gami.val < max_gamma_for_liquid {
        return ocp_free_energy(0, gami, tpt);
    }
    let tb_val = temp.val * gami.val / max_gamma_for_liquid;
    let tb1 = D3::var1(tb_val);
    let g = (c.c_gam_frozen() * QE * QE) / ((RBOHR * BOLTZM) * tb1 * rs);
    let tp = g * cotpt / rs.sqrt();
    let f_bound = ocp_free_energy(0, g, tp);
    let df_dln_t_bound = f_bound.differentiate_1() * tb1;
    let temp_boundary = temp * gami / max_gamma_for_liquid;
    let fake_dens = D3::var2(0.0);
    let df_dln_t = df_dln_t_bound.compose_binary(temp_boundary, fake_dens);
    let f_sub = f_bound.compose_binary(temp_boundary, fake_dens);
    f_sub + (1.0 - temp_boundary / temp) * df_dln_t
}

/// Species-independent parts of the liquid screening, shared by every
/// species of a zone. Each is the same operation on the same inputs as in
/// the frozen per-species function, so the bits do not change.
#[derive(Clone, Copy)]
struct ScreenShared {
    xr: D3,
    xr2: D3,
    gr: D3,
    rs3_term: D3,
    sq_ge: D3,
    num_h: D3,
}

impl ScreenShared {
    fn new(ge: D3, rs: D3, xr_c0: f64) -> Self {
        let xr = xr_c0 / rs;
        let xr2 = xr.pow2();
        Self {
            xr,
            xr2,
            gr: (1.0 + xr2).sqrt(),
            rs3_term: rs.pow3() / (1.0 + 6.0 * rs.pow2()),
            sq_ge: ge.sqrt(),
            num_h: 1.0 + 0.2 * xr2,
        }
    }
}

/// `ocp_liquid_screening_free_energy_correction` with the charge constants
/// precomputed and the species-independent parts shared; the same
/// operations as the frozen function (`skye_coulomb_liquid.f90:95-124`).
fn liquid_screening(
    c: &SolidConst,
    z_in: f64,
    ge: D3,
    rs: D3,
    sh: &ScreenShared,
) -> D3 {
    let (xr, xr2, gr) = (sh.xr, sh.xr2, sh.gr);
    let g1 = 1.0 + 0.78 * (ge / z_in).sqrt() / (21.0 + ge * (z_in / rs).pow3());
    let g2 = 1.0
        + ((z_in - 1.0) / 9.0)
            * (1.0 + 1.0 / (0.001 * c.l_z2 + 2.0 * ge))
            * sh.rs3_term;
    let h = sh.num_h
        / (1.0
            + (0.18 * xr) * c.l_zm1_4
            + (0.37 * c.l_zm1_2) * xr2
            + 0.2 * xr2);
    let sq_ge = sh.sq_ge;
    let ge_nu = ge.powf(c.l_nu);
    -(ge * (c.l_cdh * sq_ge + (c.l_ctf * c.l_a) * ge_nu * g1 * h)
        / (1.0 + (c.l_b * sq_ge + c.l_a * g2 * ge_nu / rs) / gr))
}

/// Species-independent one-variable parts of the compiled liquid screening
/// in the variables `u = ge` and `v = rs` (idea 5).
struct ScreenJets {
    xr: J,
    xr2: J,
    gr: J,
    rs3_term: J,
    inv_v3: J,
    inv_v: J,
    sq_ge: J,
    num_h: J,
    ln_ge: f64,
}

impl ScreenJets {
    fn new(ge: f64, rs: f64, xr_c0: f64) -> Self {
        let v = J::var(rs);
        let u = J::var(ge);
        let inv_v = v.recip();
        let xr = inv_v.scale(xr_c0);
        let xr2 = xr.mul(xr);
        let v2 = v.mul(v);
        Self {
            xr,
            xr2,
            gr: xr2.shift(1.0).sqrt(),
            rs3_term: v2.mul(v).div(v2.scale(6.0).shift(1.0)),
            inv_v3: inv_v.mul(inv_v).mul(inv_v),
            inv_v,
            sq_ge: u.sqrt(),
            num_h: xr2.scale(0.2).shift(1.0),
            ln_ge: spyres_math::log(ge),
        }
    }
}

/// The liquid screening of one species as a two-variable jet in
/// `(u, v) = (ge, rs)`; the same formula as
/// `ocp_liquid_screening_free_energy_correction`
/// (`skye_coulomb_liquid.f90:95-124`) in a different order of operations.
fn liquid_screening_jet(
    c: &SolidConst,
    z_in: f64,
    ge: f64,
    sj: &ScreenJets,
) -> D3 {
    let u = J::var(ge);
    // g1 = 1 + 0.78 sqrt(ge / z) / (21 + ge (z / rs)^3)
    let a_u = sj.sq_ge.scale(1.0 / z_in.sqrt());
    let den1 = u.in_x() * sj.inv_v3.scale(z_in * z_in * z_in).in_y() + 21.0;
    let g1 = 1.0 + a_u.scale(0.78).in_x() / den1;
    // g2 = 1 + ((z - 1) / 9) (1 + 1 / (0.001 z^2 + 2 ge)) rs^3 / (1 + 6 rs^2)
    let g2a = u
        .scale(2.0)
        .shift(0.001 * c.l_z2)
        .recip()
        .shift(1.0)
        .scale((z_in - 1.0) / 9.0);
    let g2 = g2a.in_x() * sj.rs3_term.in_y() + 1.0;
    let h = sj.num_h.div(
        sj.xr
            .scale(0.18 * c.l_zm1_4)
            .add(sj.xr2.scale(0.37 * c.l_zm1_2 + 0.2))
            .shift(1.0),
    );
    let p = c.l_nu;
    let f0 = spyres_math::exp(p * sj.ln_ge);
    let ge_nu = u.unary(
        f0,
        p * f0 / ge,
        p * (p - 1.0) * f0 / (ge * ge),
        p * (p - 1.0) * (p - 2.0) * f0 / (ge * ge * ge),
    );
    let n_in = sj.sq_ge.scale(c.l_cdh).in_x()
        + (ge_nu.scale(c.l_ctf * c.l_a).in_x() * g1) * h.in_y();
    let num = u.in_x() * n_in;
    let d_in = sj.sq_ge.scale(c.l_b).in_x()
        + ge_nu.scale(c.l_a).in_x() * g2 * sj.inv_v.in_y();
    let den = 1.0 + d_in * sj.gr.recip().in_y();
    -(num / den)
}

/// A one-variable jet: value and first three derivatives.
#[derive(Debug, Clone, Copy)]
struct J {
    v: f64,
    d1: f64,
    d2: f64,
    d3: f64,
}

impl J {
    fn c(v: f64) -> Self {
        Self {
            v,
            d1: 0.0,
            d2: 0.0,
            d3: 0.0,
        }
    }
    fn var(v: f64) -> Self {
        Self {
            v,
            d1: 1.0,
            d2: 0.0,
            d3: 0.0,
        }
    }
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            d1: self.d1 + o.d1,
            d2: self.d2 + o.d2,
            d3: self.d3 + o.d3,
        }
    }
    fn sub(self, o: Self) -> Self {
        Self {
            v: self.v - o.v,
            d1: self.d1 - o.d1,
            d2: self.d2 - o.d2,
            d3: self.d3 - o.d3,
        }
    }
    fn scale(self, a: f64) -> Self {
        Self {
            v: self.v * a,
            d1: self.d1 * a,
            d2: self.d2 * a,
            d3: self.d3 * a,
        }
    }
    fn shift(self, a: f64) -> Self {
        Self {
            v: self.v + a,
            ..self
        }
    }
    fn mul(self, o: Self) -> Self {
        Self {
            v: self.v * o.v,
            d1: self.d1 * o.v + self.v * o.d1,
            d2: self.d2 * o.v + 2.0 * self.d1 * o.d1 + self.v * o.d2,
            d3: self.d3 * o.v
                + 3.0 * (self.d2 * o.d1 + self.d1 * o.d2)
                + self.v * o.d3,
        }
    }
    /// `phi(self)` from `phi` and its first three derivatives at `self.v`.
    fn unary(self, f0: f64, f1: f64, f2: f64, f3: f64) -> Self {
        let (u1, u2, u3) = (self.d1, self.d2, self.d3);
        Self {
            v: f0,
            d1: f1 * u1,
            d2: f2 * u1 * u1 + f1 * u2,
            d3: f3 * u1 * u1 * u1 + 3.0 * f2 * u1 * u2 + f1 * u3,
        }
    }
    fn sqrt(self) -> Self {
        let r = self.v.sqrt();
        let x = self.v;
        self.unary(r, 0.5 / r, -0.25 / (r * x), 0.375 / (r * x * x))
    }
    fn ln(self) -> Self {
        let i = 1.0 / self.v;
        self.unary(spyres_math::log(self.v), i, -i * i, 2.0 * i * i * i)
    }
    fn atan(self) -> Self {
        let x = self.v;
        let w = 1.0 / (1.0 + x * x);
        self.unary(
            spyres_math::atan(x),
            w,
            -2.0 * x * w * w,
            (6.0 * x * x - 2.0) * w * w * w,
        )
    }
    fn recip(self) -> Self {
        let i = 1.0 / self.v;
        let i2 = i * i;
        self.unary(i, -i2, 2.0 * i2 * i, -6.0 * i2 * i2)
    }
    fn div(self, o: Self) -> Self {
        self.mul(o.recip())
    }
    /// The jet as a two-variable jet in its first variable.
    fn in_x(self) -> D3 {
        D3 {
            val: self.v,
            d1val1: self.d1,
            d2val1: self.d2,
            d3val1: self.d3,
            ..D3::default()
        }
    }
    /// The jet as a two-variable jet in its second variable.
    fn in_y(self) -> D3 {
        D3 {
            val: self.v,
            d1val2: self.d1,
            d2val2: self.d2,
            d3val2: self.d3,
            ..D3::default()
        }
    }
    /// Derivatives with respect to `s` where the variable is `a s`.
    fn chain_scale(self, a: f64) -> Self {
        Self {
            v: self.v,
            d1: self.d1 * a,
            d2: self.d2 * a * a,
            d3: self.d3 * a * a * a,
        }
    }
}

/// `classical_ocp_liquid_free_energy` as a one-variable jet in `Gamma`
/// (`skye_coulomb_liquid.f90:46-66`).
fn classical_jet(g: J) -> J {
    let sq32 = 3.0_f64.sqrt() / 2.0;
    let a1 = -0.9070_f64;
    let a2 = 0.62954_f64;
    let a3 = -sq32 - a1 / a2.sqrt();
    let b1 = 4.56e-3_f64;
    let b2 = 211.6_f64;
    let b3 = -1.0e-4_f64;
    let b4 = 4.62e-3_f64;
    let sq_g = g.sqrt();
    let ga2 = g.scale(1.0 / a2);
    let fa = g
        .mul(g.shift(a2))
        .sqrt()
        .sub(ga2.sqrt().add(ga2.shift(1.0).sqrt()).ln().scale(a2))
        .scale(a1)
        .add(sq_g.sub(sq_g.atan()).scale(2.0 * a3));
    let fb = g
        .sub(g.scale(1.0 / b2).shift(1.0).ln().scale(b2))
        .scale(b1)
        .add(g.mul(g).scale(1.0 / b4).shift(1.0).ln().scale(0.5 * b3));
    fa.add(fb)
}

/// `quantum_ocp_liquid_free_energy_correction` as a one-variable jet in
/// `tpt` (`skye_coulomb_liquid.f90:72-85`).
fn quantum_jet(tpt: J) -> J {
    let q1 = 5.994_f64;
    let q2 = 70.3_f64;
    let q4 = 22.7_f64;
    let q3 = (0.25 - q1 / q2) * q4;
    let eta = tpt.scale(1.0 / 3.0_f64.sqrt());
    eta.scale(q1)
        .sub(eta.scale(1.0 / q2).shift(1.0).ln().scale(q1 * q2))
        .add(eta.mul(eta).scale(1.0 / q4).shift(1.0).ln().scale(0.5 * q3))
}

/// `compute_f_ideal_ion` (`skye_ideal.f90`) with one logarithm of a jet,
/// using `sum_j y_j (ln(n_j / n_Qj) - 1) = sum_j y_j ln(n / n_Q) +
/// sum_j y_j (ln y_j - 1.5 ln w_j - 1)`: the same formula in a different
/// order of operations (idea 5).
fn f_ideal_ion_compiled(
    temp: D3,
    den: D3,
    abar: f64,
    ya: &[f64],
    ln_w: &[f64],
) -> D3 {
    let kt = KERG * temp;
    let n = den / (AMU * abar);
    let n_q = kt.powf(1.5) / sifac_constant();
    let mut sum_y = 0.0;
    let mut sum_c = 0.0;
    for (&y, &lw) in ya.iter().zip(ln_w) {
        sum_y += y;
        sum_c += y * (spyres_math::log(y) - 1.5 * lw - 1.0);
    }
    ((n / n_q).log() * sum_y + sum_c) * kt / (AMU * abar)
}

/// A value with one forward derivative.
#[derive(Debug, Clone, Copy)]
struct D1 {
    v: f64,
    d: f64,
}

impl D1 {
    fn c(v: f64) -> Self {
        Self { v, d: 0.0 }
    }
    fn mul(self, o: Self) -> Self {
        Self {
            v: self.v * o.v,
            d: self.d * o.v + self.v * o.d,
        }
    }
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            d: self.d + o.d,
        }
    }
    fn sub(self, o: Self) -> Self {
        Self {
            v: self.v - o.v,
            d: self.d - o.d,
        }
    }
    fn div(self, o: Self) -> Self {
        Self {
            v: self.v / o.v,
            d: (self.d * o.v - self.v * o.d) / (o.v * o.v),
        }
    }
    fn scale(self, a: f64) -> Self {
        Self {
            v: self.v * a,
            d: self.d * a,
        }
    }
    fn shift(self, a: f64) -> Self {
        Self {
            v: self.v + a,
            d: self.d,
        }
    }
    fn exp(self) -> Self {
        let e = Fast::exp(self.v);
        Self {
            v: e,
            d: self.d * e,
        }
    }
    fn ln(self) -> Self {
        Self {
            v: Fast::ln(self.v),
            d: self.d / self.v,
        }
    }
}

/// `ocp_free_energy(1, gami, tpt)`: harmonic plus anharmonic solid.
#[allow(clippy::many_single_char_names)]
fn ocp_solid(gami: D1, tpt: D1) -> D1 {
    // Harmonic (skye_coulomb_solid.f90:77-145).
    const CM: f64 = 0.895_929_256;
    const EPS: f64 = 1.0e-5;
    const CLM: f64 = -2.49389;
    const U1: f64 = 0.511_387_5;
    const ALPHA: f64 = 0.265_764;
    const BETA: f64 = 0.334_547;
    const GAMMA: f64 = 0.932_446;
    const A1: f64 = 0.1839;
    const A2: f64 = 0.593_586;
    const A3: f64 = 0.005_481_4;
    const A4: f64 = 5.01813e-4;
    const A6: f64 = 3.9247e-7;
    const A8: f64 = 5.8356e-11;
    const B0: f64 = 261.66;
    const B2: f64 = 7.07997;
    const B4: f64 = 0.040_948_4;
    const B5: f64 = 0.000_397_355;
    const B6: f64 = 5.11148e-5;
    const B7: f64 = 2.19749e-6;
    const C9: f64 = 0.004_757_014;
    const C11: f64 = 0.004_777_093_5;
    const B9: f64 = A6 * C9;
    const B11: f64 = A8 * C11;
    // Anharmonic constants.
    const AA1: f64 = 10.9;
    const AA2: f64 = 247.0;
    const AA3: f64 = 1.765e5;
    const BB1: f64 = 0.12;
    let f_therm = if tpt.v > 1.0 / EPS {
        D1::c(-1.0).div(tpt.mul(tpt).mul(tpt).scale(C11))
    } else if tpt.v < EPS {
        tpt.ln()
            .scale(3.0)
            .shift(CLM)
            .sub(tpt.scale(1.5 * U1))
            .add(tpt.mul(tpt).scale(1.0 / 24.0))
    } else {
        let t2 = tpt.mul(tpt);
        let up = D1::c(1.0).add(
            tpt.mul(
                tpt.mul(
                    tpt.mul(
                        tpt.mul(t2.mul(t2.scale(A8).shift(A6)).shift(A4))
                            .shift(A3),
                    )
                    .shift(A2),
                )
                .shift(A1),
            ),
        );
        let inner =
            tpt.mul(t2.mul(t2.scale(B11).shift(B9)).shift(B7)).shift(B6);
        let dn = t2
            .mul(
                t2.mul(tpt.mul(tpt.mul(inner).shift(B5)).shift(B4))
                    .shift(B2),
            )
            .shift(B0);
        let l = |a: f64| D1::c(1.0).sub(tpt.scale(-a).exp()).ln();
        l(ALPHA).add(l(BETA)).add(l(GAMMA)).sub(up.div(dn))
    };
    let u0 = gami.scale(-CM);
    let e0 = tpt.scale(1.5 * U1);
    let harm = u0
        .add(f_therm.add(e0))
        .sub(tpt.ln().scale(3.0))
        .add(gami.ln().scale(1.5))
        .shift(1.323_515);
    // Anharmonic (skye_coulomb_solid.f90:46-62).
    let t2 = tpt.mul(tpt);
    let g2 = gami.mul(gami);
    let f = D1::c(AA1)
        .div(gami)
        .add(D1::c(AA2).div(g2.scale(2.0)))
        .add(D1::c(AA3).div(g2.mul(gami).scale(3.0)))
        .scale(-1.0);
    let anh = f
        .mul(t2.scale(-(BB1 / AA1)).exp())
        .sub(t2.scale(BB1).div(gami));
    harm.add(anh)
}

/// `extrapolate_free_energy(1, ..)` as a value (`skye_coulomb.f90:279-364`).
fn solid_extrapolated(
    temp: f64,
    rs: f64,
    c: &SolidConst,
    min_gamma_for_solid: f64,
) -> f64 {
    let srs = rs.sqrt();
    let gami = c.c_gam / (temp * rs);
    if gami > min_gamma_for_solid {
        let g = D1::c(gami);
        return ocp_solid(g, g.scale(c.cotpt / srs)).v;
    }
    let tb = temp * gami / min_gamma_for_solid;
    let t = D1 { v: tb, d: 1.0 };
    let g = D1::c(c.c_gam).div(t.scale(rs));
    let fb = ocp_solid(g, g.scale(c.cotpt / srs));
    let df_dln_t = fb.d * tb;
    fb.v + (1.0 - tb / temp) * df_dln_t
}

/// `ocp_solid_screening_free_energy_correction` as a value, with the liquid
/// screening value `f_liq` (`skye_coulomb_solid.f90:175-214`). `xr_c` holds
/// `((9 pi / 4)^(1/3) alpha_f, 3 (4 / (9 pi))^(2/3))`.
fn solid_screening(
    c: &SolidConst,
    ge: f64,
    rs: f64,
    xr_c: (f64, f64),
    f_liq: f64,
) -> f64 {
    let g = ge * c.z5_3;
    let tpt = g * c.cotpt / rs.sqrt();
    let ts2 = (0.205 * tpt) * (0.205 * tpt);
    let supp = Fast::exp((-ts2).clamp(-100.0, 100.0));
    let q = ((ts2 + Fast::ln(1.0 + supp))
        / Fast::ln(EULERNUM - (EULERNUM - 2.0) * supp))
    .sqrt();
    let xr = xr_c.0 / rs;
    let xr2 = xr * xr;
    let a = (c.b3 + 17.9 * xr2) / (1.0 + c.b4 * xr2);
    let f_inf = c.f_inf0 * (1.0 + c.b2 / xr2).sqrt();
    let f_sol = -(f_inf * g * (1.0 + a * Fast::pow(q / g, c.s)));
    let gr = (1.0 + xr2).sqrt();
    let alpha = xr_c.1 * (rs / ge) * gr;
    let th =
        1.0 - 2.0 / (Fast::exp(2.0 * (2.0 * alpha).clamp(-100.0, 100.0)) + 1.0);
    let switch = th * th * th;
    switch * f_liq + (1.0 - switch) * f_sol
}

/// Order-3 Coulomb solid linear-mixing-rule correction adapted from
/// `spyres_eos::skye::coulomb_solid::solid_mixing_rule_correction`
/// (`skye_coulomb_solid.f90:270-345`), with PC fallback for `Ogata` when the
/// pair charge ratio exceeds 4 (`rz = zj / zi > 4.0`, `#2465`).
#[allow(clippy::float_cmp)] // exact charge matches, as upstream
fn solid_mixing_d3(
    rule: SkyeSolidMixingRule,
    ay: &[f64],
    azion: &[f64],
    game: D3,
) -> D3 {
    const EPS: f64 = 1.0e-40;
    let n = ay.len().min(azion.len());
    let mut uc_buf = Buf::zeros(n, 0.0_f64);
    let mut ca_buf = Buf::zeros(n, 0.0_f64);
    let uc = uc_buf.as_mut_slice();
    let ca = ca_buf.as_mut_slice();
    let mut nu = 0_usize;
    for i in 0..n {
        if let Some(idx) = uc[..nu].iter().position(|&z| z == azion[i]) {
            ca[idx] += ay[i];
        } else {
            uc[nu] = azion[i];
            ca[nu] = ay[i];
            nu += 1;
        }
    }
    let mut f = D3::constant(0.0);
    for i in 0..nu {
        let zi = uc[i];
        if zi == 0.0 || ca[i] == 0.0 {
            continue;
        }
        for j in 0..nu {
            let zj = uc[j];
            if zj == 0.0 || zj < zi || ca[j] == 0.0 {
                continue;
            }
            let rz = zj / zi;
            let aj = ca[j] / spyres_autodiff::f_max_mesa(ca[i] + ca[j], EPS);
            // Ogata (1993) fit is only valid for R_Z <= 4; fall back to PC
            // for larger charge ratios (#2465; rz is constant per pair).
            let dg = match rule {
                SkyeSolidMixingRule::Ogata if rz <= 4.0 => {
                    delta_g_ogata93(aj, rz)
                }
                SkyeSolidMixingRule::Ogata | SkyeSolidMixingRule::Pc => {
                    delta_g_pc13(aj, rz)
                }
            };
            let gami = game * spyres_math::pow(zi, 5.0 / 3.0);
            f = f + gami * (ca[i] * ca[j] * dg);
        }
    }
    f
}

/// `solid_mixing_rule_correction` as a value (`skye_coulomb_solid.f90:270-345`),
/// with PC fallback for `Ogata` when `rz = zj / zi > 4.0` (`#2465`).
#[allow(clippy::float_cmp)] // exact charge matches, as upstream
fn solid_mixing(
    rule: SkyeSolidMixingRule,
    ay: &[f64],
    azion: &[f64],
    sc: &[SolidConst],
    game: f64,
) -> f64 {
    const EPS: f64 = 1.0e-40;
    let n = ay.len().min(azion.len());
    let mut uc_buf = Buf::zeros(n, 0.0_f64);
    let mut ca_buf = Buf::zeros(n, 0.0_f64);
    let mut z53_buf = Buf::zeros(n, 0.0_f64);
    let uc = uc_buf.as_mut_slice();
    let ca = ca_buf.as_mut_slice();
    let z53 = z53_buf.as_mut_slice();
    let mut nu = 0;
    for i in 0..n {
        if let Some(k) = uc[..nu].iter().position(|&z| z == azion[i]) {
            ca[k] += ay[i];
        } else {
            uc[nu] = azion[i];
            ca[nu] = ay[i];
            z53[nu] = sc[i].z5_3;
            nu += 1;
        }
    }
    let mut f = 0.0;
    for i in 0..nu {
        let zi = uc[i];
        if zi == 0.0 || ca[i] == 0.0 {
            continue;
        }
        for j in 0..nu {
            let zj = uc[j];
            if zj == 0.0 || zj < zi || ca[j] == 0.0 {
                continue;
            }
            let rz = zj / zi;
            let aj = ca[j] / (ca[i] + ca[j]).max(EPS);
            let dg = match rule {
                SkyeSolidMixingRule::Ogata if rz <= 4.0 => {
                    delta_g_ogata93(aj, rz)
                }
                SkyeSolidMixingRule::Ogata | SkyeSolidMixingRule::Pc => {
                    // `delta_g_pc13` with the fast power.
                    let x = aj / rz + (1.0 - 1.0 / rz) * Fast::pow(aj, rz);
                    0.012
                        * ((x * (1.0 - x)) / (aj * (1.0 - aj)))
                        * (1.0 - 1.0 / (rz * rz))
                        * (1.0 - aj + aj * (z53[j] / z53[i]))
                }
            };
            f += game * z53[i] * (ca[i] * ca[j] * dg);
        }
    }
    f
}

/// The solid value path alone, for cost probes (`#2225`).
#[doc(hidden)]
#[must_use]
pub fn probe_solid_value(
    temp: f64,
    rs: f64,
    game: f64,
    ay: &[f64],
    azion: &[f64],
    sc: &[SolidConst],
    f_liq: &[f64],
) -> f64 {
    let xr_consts = (
        spyres_math::pow(9.0 * PI / 4.0, 1.0 / 3.0) * FINE,
        3.0 * spyres_math::pow(4.0 / (9.0 * PI), 2.0 / 3.0),
    );
    let mut sol = 0.0;
    for i in 0..ay.len() {
        if ay[i] > 1.0e-7 && azion[i] != 0.0 {
            sol += (solid_extrapolated(temp, rs, &sc[i], 170.0)
                + solid_screening(&sc[i], game, rs, xr_consts, f_liq[i]))
                * ay[i];
        }
    }
    sol + solid_mixing(SkyeSolidMixingRule::Pc, ay, azion, sc, game)
}

/// Liquid per-species parts summed over species, for cost probes (`#2225`):
/// `which` 0 = extrapolated OCP, 1 = screening.
#[doc(hidden)]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn probe_liquid(
    which: u8,
    temp: D3,
    rs: D3,
    game: D3,
    ay: &[f64],
    azion: &[f64],
    acmi: &[f64],
    sc: &[SolidConst],
) -> f64 {
    let xr_c0 = spyres_math::pow(9.0 * PI / 4.0, 1.0 / 3.0) * FINE;
    let mut a = 0.0;
    for i in 0..ay.len() {
        if ay[i] > 1.0e-7 && azion[i] != 0.0 {
            a += if which == 0 {
                liquid_extrapolated(temp, rs, &sc[i], acmi[i], 200.0).val
            } else {
                liquid_screening(
                    &sc[i],
                    azion[i],
                    game,
                    rs,
                    &ScreenShared::new(game, rs, xr_c0),
                )
                .val
            };
        }
    }
    a
}

/// The solid mixing value alone, for cost probes (`#2225`).
#[doc(hidden)]
#[must_use]
pub fn probe_solid_mixing(
    game: f64,
    ay: &[f64],
    azion: &[f64],
    sc: &[SolidConst],
) -> f64 {
    solid_mixing(SkyeSolidMixingRule::Pc, ay, azion, sc, game)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skye_handles_80_species_matching_32_species_subset() {
        let mut xa_80 = vec![0.0_f64; 80];
        let mut z_80 = vec![0_usize; 80];
        let mut acmi_80 = vec![0.0_f64; 80];
        let mut a_80 = vec![0.0_f64; 80];
        for i in 0..80 {
            let z = (i % 28) + 1;
            z_80[i] = z;
            #[allow(clippy::cast_precision_loss)]
            {
                a_80[i] = (2 * z) as f64;
            }
            acmi_80[i] = a_80[i];
            if i < 16 {
                xa_80[i] = 1.0 / 16.0;
            }
        }
        let s32 = select(
            1.0e-12,
            &xa_80[..32],
            &z_80[..32],
            &acmi_80[..32],
            &a_80[..32],
        );
        let s80 = select(1.0e-12, &xa_80, &z_80, &acmi_80, &a_80);
        assert_eq!(s32.n, 16);
        assert_eq!(s80.n, 16);
        assert_eq!(s32.idx.len(), s32.n);
        assert_eq!(s80.idx.len(), s80.n);
        assert_eq!(s32.idx.as_slice(), s80.idx.as_slice());
        assert_eq!(s32.azion.as_slice(), s80.azion.as_slice());
        assert_eq!(s32.acmi.as_slice(), s80.acmi.as_slice());
        assert_eq!(s32.ya.as_slice(), s80.ya.as_slice());

        // Exercise heap spill path (50 active species > STACK_SPECIES = 32).
        let mut xa_50 = vec![0.0_f64; 80];
        for x in &mut xa_50[..50] {
            *x = 1.0 / 50.0;
        }
        let s50 = select(1.0e-12, &xa_50, &z_80, &acmi_80, &a_80);
        assert_eq!(s50.n, 50);
        assert_eq!(s50.ya.len(), 50);
        let sc50 = vec![
            SolidConst {
                z5_3: 1.0,
                ..SolidConst::default()
            };
            50
        ];
        let sm = solid_mixing(
            SkyeSolidMixingRule::Ogata,
            s50.ya.as_slice(),
            s50.azion.as_slice(),
            &sc50,
            10.0,
        );
        assert!(sm.is_finite());

        println!(
            "SKYE_STACK_BYTES: Buf_SolidConst={} old_32_SolidConst={} Buf_f64={} old_32_f64={}",
            std::mem::size_of::<Buf<SolidConst>>(),
            std::mem::size_of::<[SolidConst; 32]>(),
            std::mem::size_of::<Buf<f64>>(),
            std::mem::size_of::<[f64; 32]>(),
        );
    }

    #[test]
    fn ogata_falls_back_to_pc_above_rz_four_on_value_and_d3_paths() {
        let sc_of = |zs: &[f64]| -> Vec<SolidConst> {
            zs.iter()
                .map(|&z| SolidConst {
                    z5_3: spyres_math::pow(z, 5.0 / 3.0),
                    ..SolidConst::default()
                })
                .collect()
        };
        let game = D3::var1(12.3);

        // R = 7 (He-Si, Z=2,14), aj = 0.776: exact PC bits on value and D3.
        let z7 = [2.0, 14.0];
        let ay7 = [1.0 - 0.776, 0.776];
        let sc7 = sc_of(&z7);
        let vo =
            solid_mixing(SkyeSolidMixingRule::Ogata, &ay7, &z7, &sc7, game.val);
        let vp =
            solid_mixing(SkyeSolidMixingRule::Pc, &ay7, &z7, &sc7, game.val);
        assert!(vo.is_finite());
        assert_eq!(vo.to_bits(), vp.to_bits());
        let assert_d3_bits = |a: D3, b: D3, tag: &str| {
            assert_eq!(a.val.to_bits(), b.val.to_bits(), "{tag} val");
            assert_eq!(a.d1val1.to_bits(), b.d1val1.to_bits(), "{tag} d1val1");
            assert_eq!(a.d1val2.to_bits(), b.d1val2.to_bits(), "{tag} d1val2");
            assert_eq!(a.d2val1.to_bits(), b.d2val1.to_bits(), "{tag} d2val1");
            assert_eq!(
                a.d1val1_d1val2.to_bits(),
                b.d1val1_d1val2.to_bits(),
                "{tag} d1val1_d1val2"
            );
        };
        let d3o = solid_mixing_d3(SkyeSolidMixingRule::Ogata, &ay7, &z7, game);
        let d3p = solid_mixing_d3(SkyeSolidMixingRule::Pc, &ay7, &z7, game);
        assert!(d3o.val.is_finite());
        assert_d3_bits(d3o, d3p, "R=7");

        let sc_zero = sc_of(&[2.0, 14.0, 16.0]);
        for ay_zero in [[0.224, 0.776, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]] {
            let zs_zero = [2.0, 14.0, 16.0];
            let vz = solid_mixing(
                SkyeSolidMixingRule::Ogata,
                &ay_zero,
                &zs_zero,
                &sc_zero,
                game.val,
            );
            assert!(vz.is_finite(), "value zero-abundance {ay_zero:?}: {vz}");
            let d3z = solid_mixing_d3(
                SkyeSolidMixingRule::Ogata,
                &ay_zero,
                &zs_zero,
                game,
            );
            assert!(
                d3z.val.is_finite()
                    && d3z.d1val1.is_finite()
                    && d3z.d1val2.is_finite(),
                "D3 zero-abundance {ay_zero:?}: {d3z:?}"
            );
        }

        // R = 4/3 (C-O, Z=6,8) and R = 4 (He-O, Z=2,8): exact frozen bits.
        for zs in [[6.0, 8.0], [2.0, 8.0]] {
            let ay = [0.4, 0.6];
            let fz =
                spyres_eos::skye::coulomb_solid::solid_mixing_rule_correction(
                    SkyeSolidMixingRule::Ogata,
                    &ay,
                    &zs,
                    game,
                );
            let lo =
                solid_mixing_d3(SkyeSolidMixingRule::Ogata, &ay, &zs, game);
            assert_d3_bits(lo, fz, &format!("{zs:?}"));
            let sc = sc_of(&zs);
            let lv = solid_mixing(
                SkyeSolidMixingRule::Ogata,
                &ay,
                &zs,
                &sc,
                game.val,
            );
            let pv =
                solid_mixing(SkyeSolidMixingRule::Pc, &ay, &zs, &sc, game.val);
            assert_ne!(lv.to_bits(), pv.to_bits(), "{zs:?}");
        }
    }
}
