// SPDX-License-Identifier: GPL-3.0-or-later
//! Smolec 1-based (`1..=nzn`) center-to-surface envelope grid, Marsaglia-Zaman
//! `RANMAR` generator (`init_random` in `star/private/star_utils.f90:3474-3504`), combined gas+radiation EOS
//! and `EOP` volume root-finder (`star/private/rsp_lina.f90:1170-1204`, `star/private/rsp_relax_env.f90:36-124`),
//! and `StarModel` synchronization helpers (`star/private/rsp_def.f90:513-622, 778-861`, `star/private/rsp.f90:154-201`).

use spyres_const::{MixingType, CRAD, PI};
use spyres_math::Quad;

use crate::controls::StarError;
use crate::rsp::def::{RspDerivedConsts, F_EDD_ISOTROPIC};
use crate::rsp::eos_kap::{
    eval1_gamma_pt_get_rho, eval1_mesa_rho_given_pt, eval_mesa_eos_and_kap,
    RspChemCache,
};
use crate::state::model::StarModel;

/// Marsaglia & Zaman (1987) `RANMAR` uniform generator matching `init_random`
/// and `rand(s)` in `star/private/star_utils.f90:3487-3535` (`ijkl = 54217137`).
#[derive(Debug, Clone)]
pub struct MesaRanmar {
    u: [f64; 98],
    c: f64,
    cd: f64,
    cm: f64,
    i97: usize,
    j97: usize,
}

impl Default for MesaRanmar {
    fn default() -> Self {
        Self::new()
    }
}

impl MesaRanmar {
    /// Initializes `RANMAR` with upstream MESA's fixed seed `ijkl = 54217137`.
    #[must_use]
    pub fn new() -> Self {
        let ijkl: i64 = 54_217_137;
        let ij = ijkl / 30_082;
        let kl = ijkl - 30_082 * ij;
        let mut i = ((ij / 177) % 177) + 2;
        let mut j = (ij % 177) + 2;
        let mut k = ((kl / 169) % 178) + 1;
        let mut l = kl % 169;
        let mut u = [0.0_f64; 98];
        for slot in u.iter_mut().take(98).skip(1) {
            let mut x = 0.0_f64;
            let mut t = 0.5_f64;
            for _ in 1..=24 {
                let m = (((i * j) % 179) * k) % 179;
                i = j;
                j = k;
                k = m;
                l = (53 * l + 1) % 169;
                if ((l * m) % 64) >= 32 {
                    x += t;
                }
                t *= 0.5;
            }
            *slot = x;
        }
        Self {
            u,
            c: 362_436.0 / 16_777_216.0,
            cd: 7_654_321.0 / 16_777_216.0,
            cm: 16_777_213.0 / 16_777_216.0,
            i97: 97,
            j97: 33,
        }
    }

    /// Draws the next uniform deviate in $[0, 1)$ (`rand(s)`,
    /// `star/private/star_utils.f90:3507-3522`).
    ///
    /// # Errors
    /// [`StarError::InvalidInput`] if `i97` or `j97` lies outside `1..=97`
    /// (possible only after [`Self::unpack`] of a state upstream never
    /// writes): `rand_u(rand_i97)` at `star/private/star_utils.f90:3510`
    /// then reads outside `rand_u(rand_u_len=97)`, which is undefined
    /// upstream (#169).
    pub fn next_f64(&mut self) -> Result<f64, StarError> {
        for (name, idx) in [("rand_i97", self.i97), ("rand_j97", self.j97)] {
            if !(1..=97).contains(&idx) {
                return Err(StarError::InvalidInput(format!(
                    "rand: {name} = {idx} outside rand_u(1:97) \
                     (star/private/star_utils.f90:3510); undefined upstream \
                     (#169)"
                )));
            }
        }
        let mut uni = self.u[self.i97] - self.u[self.j97];
        if uni < 0.0 {
            uni += 1.0;
        }
        self.u[self.i97] = uni;
        self.i97 = if self.i97 == 1 { 97 } else { self.i97 - 1 };
        self.j97 = if self.j97 == 1 { 97 } else { self.j97 - 1 };
        self.c -= self.cd;
        if self.c < 0.0 {
            self.c += self.cm;
        }
        uni -= self.c;
        if uni < 0.0 {
            uni += 1.0;
        }
        Ok(uni)
    }

    /// Packs internal `RANMAR` state into `103` `f64` slots for `.photo` checkpoints.
    #[must_use]
    pub fn pack(&self) -> [f64; 103] {
        let mut out = [0.0_f64; 103];
        out[..98].copy_from_slice(&self.u);
        out[98] = self.c;
        out[99] = self.cd;
        out[100] = self.cm;
        out[101] = self.i97 as f64;
        out[102] = self.j97 as f64;
        out
    }

    /// Unpacks internal `RANMAR` state from the `103` slots written by
    /// [`Self::pack`]. Upstream reads `rand_i97, rand_j97, rand_u, rand_c,
    /// rand_cd, rand_cm` back from the photo as stored, with no range check
    /// (`star/private/photo_in.f90:195`); an index outside `1..=97` fails at
    /// the next draw ([`Self::next_f64`]), where upstream reads out of bounds.
    pub fn unpack(&mut self, s: &[f64; 103]) {
        self.u.copy_from_slice(&s[..98]);
        self.c = s[98];
        self.cd = s[99];
        self.cm = s[100];
        self.i97 = s[101] as usize;
        self.j97 = s[102] as usize;
    }
}

impl serde::Serialize for MesaRanmar {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeTuple;
        let mut tup = serializer.serialize_tuple(103)?;
        for &val in &self.u {
            tup.serialize_element(&val)?;
        }
        tup.serialize_element(&self.c)?;
        tup.serialize_element(&self.cd)?;
        tup.serialize_element(&self.cm)?;
        tup.serialize_element(&self.i97)?;
        tup.serialize_element(&self.j97)?;
        tup.end()
    }
}

impl<'de> serde::Deserialize<'de> for MesaRanmar {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Self, D::Error> {
        struct RanmarVisitor;

        impl<'de> serde::de::Visitor<'de> for RanmarVisitor {
            type Value = MesaRanmar;

            fn expecting(
                &self,
                formatter: &mut std::fmt::Formatter<'_>,
            ) -> std::fmt::Result {
                formatter.write_str("MesaRanmar state tuple of 103 fields")
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut u = [0.0_f64; 98];
                for (i, slot) in u.iter_mut().enumerate() {
                    *slot = seq.next_element()?.ok_or_else(|| {
                        serde::de::Error::invalid_length(i, &self)
                    })?;
                }
                let c = seq.next_element()?.ok_or_else(|| {
                    serde::de::Error::invalid_length(98, &self)
                })?;
                let cd = seq.next_element()?.ok_or_else(|| {
                    serde::de::Error::invalid_length(99, &self)
                })?;
                let cm = seq.next_element()?.ok_or_else(|| {
                    serde::de::Error::invalid_length(100, &self)
                })?;
                let i97 = seq.next_element()?.ok_or_else(|| {
                    serde::de::Error::invalid_length(101, &self)
                })?;
                let j97 = seq.next_element()?.ok_or_else(|| {
                    serde::de::Error::invalid_length(102, &self)
                })?;
                Ok(MesaRanmar {
                    u,
                    c,
                    cd,
                    cm,
                    i97,
                    j97,
                })
            }
        }

        deserializer.deserialize_tuple(103, RanmarVisitor)
    }
}

/// Evaluates `q4 = q1*(q2**3 - q3**3)` in `real(qp)`, converted to `real(dp)`
/// on assignment (`star/private/rsp_step.f90:762-771`; the same expression in
/// `star/private/rsp_def.f90:572-580, 845-851`), which removes thin-shell cancellation.
/// `q2**3` is two `real(qp)` multiplications, as in [`Quad::powi`].
#[must_use]
pub(crate) fn vol_shell_qp(t1: f64, r_out: f64, r_in: f64) -> f64 {
    let q1 = Quad::from_f64(t1);
    let q2 = Quad::from_f64(r_out);
    let q3 = Quad::from_f64(r_in);
    (q1 * (q2.powi(3) - q3.powi(3))).to_f64()
}

/// 1-based center-to-surface (`1..=nzn`) Smolec envelope arrays (`star/private/rsp_build.f90:70-76`).
#[derive(Debug, Clone)]
pub struct RspEnvGrid {
    /// Active zone count `NZN` (may decrease if `T_inner` is reached early).
    pub nzn: usize,
    /// Enclosed mass $M_i$ at outer face of zone $i$ ($\mathrm{g}$).
    pub m: Vec<f64>,
    /// Zone mass $\Delta m_i$ ($\mathrm{g}$).
    pub dm: Vec<f64>,
    /// Face control-volume mass $\overline{\Delta m}_i$ ($\mathrm{g}$).
    pub dm_bar: Vec<f64>,
    /// Outer face radius $R_i$ ($\mathrm{cm}$).
    pub r: Vec<f64>,
    /// Zone specific volume $V_i = 1/\rho_i$ ($\mathrm{cm^3\,g^{-1}}$).
    pub vol: Vec<f64>,
    /// Zone temperature $T_i$ ($\mathrm{K}$).
    pub t: Vec<f64>,
    /// Zone specific turbulent energy $e_{t,i} = w_i^2$ ($\mathrm{erg\,g^{-1}}$).
    pub et: Vec<f64>,
    /// Zone total specific internal energy $e_i$ ($\mathrm{erg\,g^{-1}}$).
    pub e: Vec<f64>,
    /// Zone total thermodynamic pressure $P_i = P_{\mathrm{gas}} + P_{\mathrm{rad}}$ ($\mathrm{dyn\,cm^{-2}}$).
    pub p: Vec<f64>,
    /// Face radiative luminosity $L_{r,i}$ ($\mathrm{erg\,s^{-1}}$).
    pub lr: Vec<f64>,
    /// Face convective luminosity $L_{c,i}$ ($\mathrm{erg\,s^{-1}}$).
    pub lc: Vec<f64>,
    /// Face pressure scale height $H_{p,i}$ ($\mathrm{cm}$).
    pub hp_face: Vec<f64>,
    /// Face superadiabatic gradient $Y_i$.
    pub y_face: Vec<f64>,
    /// Zone Rosseland opacity $\kappa_i$ ($\mathrm{cm^2\,g^{-1}}$).
    pub k: Vec<f64>,
    /// Zone specific heat $C_{P,i}$ ($\mathrm{erg\,g^{-1}\,K^{-1}}$).
    pub cps: Vec<f64>,
    /// Zone thermal expansion coefficient $Q_i$ ($\mathrm{K^{-1}}$).
    pub qqs: Vec<f64>,
}

impl RspEnvGrid {
    /// Allocates 1-based (`0..=nzn + 1`) vectors for `nzn` zones.
    #[must_use]
    pub fn new(nzn: usize) -> Self {
        let len = nzn + 2;
        Self {
            nzn,
            m: vec![0.0; len],
            dm: vec![0.0; len],
            dm_bar: vec![0.0; len],
            r: vec![0.0; len],
            vol: vec![0.0; len],
            t: vec![0.0; len],
            et: vec![0.0; len],
            e: vec![0.0; len],
            p: vec![0.0; len],
            lr: vec![0.0; len],
            lc: vec![0.0; len],
            hp_face: vec![0.0; len],
            y_face: vec![0.0; len],
            k: vec![0.0; len],
            cps: vec![0.0; len],
            qqs: vec![0.0; len],
        }
    }
}

/// Combined gas + radiation EOS and opacity outputs matching `mesa_eos_kap`
/// (`star/private/rsp_lina.f90:1170-1204`).
#[derive(Debug, Clone, Copy, Default)]
pub struct RspTotalEosKap {
    /// Total pressure $P = P_{\mathrm{gas}} + P_{\mathrm{rad}}$.
    pub p: f64,
    /// $\partial P / \partial V = \partial P_{\mathrm{gas}} / \partial V$.
    pub dpv: f64,
    /// $\partial P / \partial T$.
    pub dpt: f64,
    /// Total specific energy $e = e_{\mathrm{gas}} + e_{\mathrm{rad}}$.
    pub e: f64,
    /// $\partial e / \partial V$.
    pub dev: f64,
    /// $\partial e / \partial T$.
    pub det: f64,
    /// Specific heat $C_P$.
    pub cp: f64,
    /// $\partial C_P / \partial V$.
    pub cpv: f64,
    /// $\partial C_P / \partial T$.
    pub cpt: f64,
    /// Thermal expansion coefficient $Q$.
    pub qq: f64,
    /// $\partial Q / \partial V$.
    pub qqv: f64,
    /// $\partial Q / \partial T$.
    pub qqt: f64,
    /// Rosseland opacity $\kappa$.
    pub op: f64,
    /// $\partial \kappa / \partial V$.
    pub opv: f64,
    /// $\partial \kappa / \partial T$.
    pub opt: f64,
}

/// Evaluates combined gas + radiation EOS and opacity (`mesa_eos_kap` in
/// `star/private/rsp_lina.f90:1170-1204`); `k_smolec` outside `1..=nzn` is
/// upstream's `j = 0`.
///
/// # Errors
/// `is_bad(G+H)` stops in `mesa_error` (`:1188-1191`), returned as a
/// non-retriable [`StarError::InvalidInput`]; errors of
/// [`eval_mesa_eos_and_kap`] are passed on.
pub fn mesa_eos_kap(
    model: &mut StarModel,
    chem: &RspChemCache,
    k_smolec: usize,
    nzn: usize,
    t: f64,
    vol: f64,
) -> Result<RspTotalEosKap, StarError> {
    let cell_k = (1..=nzn).contains(&k_smolec).then(|| nzn - k_smolec);
    if spyres_utils::is_bad(t + vol) {
        return Err(StarError::InvalidInput(format!(
            "mesa_error in mesa_eos_kap: LINA mesa_eos_kap G H {k_smolec} \
             {t} {vol}"
        )));
    }
    let o = eval_mesa_eos_and_kap(model, chem, cell_k, t, vol)?;
    Ok(RspTotalEosKap {
        p: o.pgas + o.prad,
        dpv: o.d_pg_dv,
        dpt: o.d_pg_dt + o.d_pr_dt,
        e: o.egas + o.erad,
        dev: o.d_egas_dv + o.d_erad_dv,
        det: o.d_egas_dt + o.d_erad_dt,
        cp: o.cp,
        cpv: o.cpv,
        cpt: o.cpt,
        qq: o.q,
        qqv: o.qv,
        qqt: o.qt,
        op: o.op,
        opv: o.opv,
        opt: o.opt,
    })
}

/// Solves $P(T, V) = P_{\mathrm{target}}$ for specific volume $V = 1/\rho$
/// (`EOP` in `star/private/rsp_relax_env.f90:36-124`). Returns `V` after the
/// last Newton update and the outputs of the last `mesa_eos_kap` call
/// (upstream's `E`, `CP`, `QQ`, `OP`).
///
/// # Errors
/// [`StarError::MicrophysicsError`] for upstream's `ierr = -1` returns:
/// `P <= 0` (`:49, 120-123`), `P <= Prad` (`:52-58`), a failing
/// `eval1_gamma_PT_getRho` (`:59-67`) or `eval1_mesa_Rho_given_PT`
/// (`:68-76`); [`StarError::ConvergenceFailure`] for a bad `V` (`:96-105`) or
/// no convergence after 25 iterations (`:93, 116-119`). `mesa_eos_kap` errors
/// are passed on (`:89-92`).
pub fn eop(
    model: &mut StarModel,
    chem: &RspChemCache,
    nzn: usize,
    t: f64,
    p: f64,
) -> Result<(f64, RspTotalEosKap), StarError> {
    // `:49`: `if(P<=0.d0) GOTO 100`.
    if p <= 0.0 {
        return Err(StarError::MicrophysicsError(String::from(
            "NEGATIVE OR ZERO PRESSURE IN EOP",
        )));
    }
    // `Radiation_Pressure(T) = crad*T*T*T*T/3d0`
    // (`eos/public/eos_lib.f90:88-92`).
    let prad = CRAD * t * t * t * t / 3.0;
    if p <= prad {
        return Err(StarError::MicrophysicsError(format!(
            "EOP P <= Prad: {p} {prad} {t}"
        )));
    }
    let rho_guess = eval1_gamma_pt_get_rho(chem, p, t)?;
    let rho = eval1_mesa_rho_given_pt(model, chem, p, t, rho_guess)?;
    let mut vol = 1.0 / rho;
    // `:88-110`: Newton-Raphson; `mesa_eos_kap` is called before the
    // `I > 25` test, so the 26th call happens before giving up.
    let mut i = 0_u32;
    loop {
        i += 1;
        let out = mesa_eos_kap(model, chem, 0, nzn, t, vol)?;
        if i > 25 {
            return Err(StarError::ConvergenceFailure(format!(
                "NO CONVERGENCE IN EOP; T,P= {t} {p}"
            )));
        }
        let f2 = out.p / p - 1.0;
        vol -= f2 * p / out.dpv;
        if spyres_utils::is_bad(vol) {
            return Err(StarError::ConvergenceFailure(format!(
                "EOP bad V={vol} at T={t}, P={p}"
            )));
        }
        if f2.abs() < 5.0e-13 {
            return Ok((vol, out));
        }
    }
}

/// Synchronizes `StarModel` and rounds `(M, DM, DM_BAR, R, Vol, T, Et)` through
/// `lnR`, `lnT`, `lnd`, and `dq` prior to `do_LINA` (`cleanup_for_LINA` in `star/private/rsp_def.f90:719-782`).
pub fn cleanup_for_lina(
    model: &mut StarModel,
    dc: &RspDerivedConsts,
    grid: &mut RspEnvGrid,
) -> Result<(), StarError> {
    let nzn = grid.nzn;
    if model.nz != nzn {
        model.resize_zones(nzn);
        model.aux.rsp.resize(nzn);
    }
    for i in 1..=nzn {
        let k = nzn - i;
        model.m[k] = grid.m[i];
        // `star/private/rsp_def.f90:728`: x86 arithmetic NaN -> `0xFFF8000000000000`.
        model.dq[k] = spyres_math::f_div_mesa(grid.dm[i], model.xmstar);
        model.r[k] = grid.r[i];
        model.t[k] = grid.t[i];
        // `star/private/rsp_def.f90:732`: route `sqrt` + `w * w` (`0xFFF8000000000000`).
        let w = spyres_math::f_sqrt_mesa(grid.et[i]);
        model.aux.rsp.et_rsp[k] = spyres_math::f_mul_mesa(w, w);
        model.peos[k] = grid.p[i];
        // `star/private/rsp_def.f90:734-735`: `crad * T**4 / 3` and `Peos - Prad`.
        model.prad[k] = spyres_math::f_div_mesa(
            spyres_math::f_mul_mesa(CRAD, spyres_math::powi_f90(model.t[k], 4)),
            3.0,
        );
        model.pgas[k] = spyres_math::f_sub_mesa(model.peos[k], model.prad[k]);
    }
    // `star/private/rsp_def.f90:737`: x86 arithmetic NaN -> `0xFFF8000000000000`.
    model.dq[nzn - 1] = spyres_math::f_div_mesa(
        spyres_math::f_sub_mesa(model.m[nzn - 1], model.m_center),
        model.xmstar,
    );
    if !model.controls.do_normalize_dqs_as_part_of_set_qs {
        model.normalize_dqs()?;
    }
    model.set_qs()?;
    model.set_xqs()?;
    model.set_m_and_dm();
    // `star/private/rsp_def.f90:754-760`.
    let nz = model.nz;
    model.aux.rsp.y_face_rsp[..nz].fill(0.0);
    model.grada[..nz].fill(0.0);
    model.aux.rmid_start.resize(nz, -1.0e99);
    model.aux.rmid_start[..nz].fill(-1.0);
    model.aux.rsp.fr_rsp[..nz].fill(0.0);
    model.aux.rsp.lc_rsp[..nz].fill(0.0);
    model.aux.rsp.lt_rsp[..nz].fill(0.0);
    model.csound[..nz].fill(0.0);
    copy_results(model, dc)?;

    for i in 1..=nzn {
        let k = nzn - i;
        grid.m[i] = model.m[k];
        grid.dm[i] = model.dm[k];
        grid.dm_bar[i] = model.dm_bar[k];
        grid.r[i] = model.r[k];
        grid.vol[i] = 1.0 / model.rho[k];
        grid.t[i] = model.t[k];
        grid.et[i] = model.aux.rsp.et_rsp[k];
    }
    Ok(())
}

/// Applies exact `lnR`/`lnT`/`lnd` round-trip rounding and updates `Vol`, `L`,
/// `gradT`, `P_face_ad`, `mixing_type`, `R_center`, and `M_center`
/// (`copy_results` in `star/private/rsp_def.f90:778-861`).
///
/// `gradT_sub_grada` is not written here: upstream sets it during `RSP`
/// only in the other-`LINA` branch (`star/private/rsp.f90:444`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `NZN < 2`: `s% gradT(1) =
/// s% gradT(2)` (`:814`) then reads past the end of the arrays, which has
/// no defined behaviour (`#169`).
pub fn copy_results(
    model: &mut StarModel,
    dc: &RspDerivedConsts,
) -> Result<(), StarError> {
    let nzn = model.nz;
    if nzn < 2 {
        return Err(StarError::InvalidInput(format!(
            "copy_results with NZN = {nzn} reads gradT(2) past the end of \
             the arrays (star/private/rsp_def.f90:814); upstream behaviour is \
             undefined (#169)"
        )));
    }
    for i in 1..=nzn {
        let k = nzn - i;
        // `star/private/rsp_def.f90:797`: x86 arithmetic NaN -> `0xFFF8000000000000`.
        let w = spyres_math::f_sqrt_mesa(model.aux.rsp.et_rsp[k]);
        model.aux.rsp.et_rsp[k] = spyres_math::f_mul_mesa(w, w);
        model.ln_r[k] = spyres_math::log(model.r[k]);
        model.r[k] = spyres_math::exp(model.ln_r[k]);
        model.ln_t[k] = spyres_math::log(model.t[k]);
        model.t[k] = spyres_math::exp(model.ln_t[k]);
        model.peos[k] = model.pgas[k] + model.prad[k];
        if k > 0 {
            model.gradt[k] = model.aux.rsp.y_face_rsp[k]
                + 0.5 * (model.grada[k - 1] + model.grada[k]);
        }
    }
    model.gradt[0] = model.gradt[1];
    // `set_rmid(s, 1, NZN, ierr)` with `RSP_flag` (`star/private/rsp_def.f90:816`,
    // `star/private/star_utils.f90:1035-1048`): the mean radius, and
    // `rmid_start(k)` set where it is still negative. Upstream's `ierr` is
    // always `0` there.
    model.aux.rmid_start.resize(model.nz, -1.0e99);
    for k in 0..nzn {
        let r_in = if k + 1 < model.nz {
            model.r[k + 1]
        } else {
            model.r_center
        };
        model.rmid[k] = 0.5 * (model.r[k] + r_in);
        if model.aux.rmid_start[k] < 0.0 {
            model.aux.rmid_start[k] = model.rmid[k];
        }
    }
    for i in 1..=nzn {
        let k = nzn - i;
        let vol = if i == 1 {
            dc.p43 / model.dm[k]
                * (spyres_math::pow3(model.r[k])
                    - spyres_math::pow3(model.r_center))
        } else {
            vol_shell_qp(dc.p43 / model.dm[k], model.r[k], model.r[k + 1])
        };
        model.lnd[k] = spyres_math::log(1.0 / vol);
        model.rho[k] = spyres_math::exp(model.lnd[k]);
        let vol_rev = 1.0 / model.rho[k];
        model.aux.rsp.vol_rsp[k] = vol_rev;
        model.lum[k] =
            4.0 * PI * spyres_math::pow2(model.r[k]) * model.aux.rsp.fr_rsp[k]
                + model.aux.rsp.lc_rsp[k]
                + model.aux.rsp.lt_rsp[k];
        model.mixing_type[k] = if model.aux.rsp.et_rsp[k].sqrt() > 1.0e4 {
            MixingType::ConvectiveMixing
        } else {
            MixingType::NoMixing
        };
        if i == 1 {
            model.r_center = spyres_math::pow(
                spyres_math::pow3(model.r[k]) - vol_rev * model.dm[k] / dc.p43,
                1.0 / 3.0,
            );
        }
    }
    // `rho_face` and `csound_face` (`:847-854`) are recomputed from `rho`
    // and `csound` where output reads them (`csound_face_at`).
    model.aux.p_face_ad[0].val = model.peos[0];
    for k in 1..nzn {
        model.aux.p_face_ad[k].val = 0.5 * (model.peos[k] + model.peos[k - 1]);
    }
    model.m_center = model.mstar - model.xmstar;
    model.pack_xh();
    Ok(())
}

/// Copies post-`LINA` static fields onto `StarModel` and runs the exact
/// `finish_build_rsp_model` + `set_star_vars` + `finish_after_build_model` +
/// `copy_results` initialization sequence (`star/private/rsp_def.f90:440-579, 778-861` and
/// `star/private/rsp.f90:154-201, 294-317`).
pub fn finish_build_rsp_model(
    model: &mut StarModel,
    chem: &RspChemCache,
    _dc: &RspDerivedConsts,
    grid: &RspEnvGrid,
    l_surf: f64,
) -> Result<(), StarError> {
    let nzn = grid.nzn;
    for i in 1..=nzn {
        let k = nzn - i;
        model.m[k] = grid.m[i];
        model.dm[k] = grid.dm[i];
        model.dm_bar[k] = grid.dm_bar[i];
        model.r[k] = grid.r[i];
        model.ln_r[k] = spyres_math::log(grid.r[i]);
        model.t[k] = grid.t[i];
        model.ln_t[k] = spyres_math::log(grid.t[i]);
        let rho = 1.0 / grid.vol[i];
        model.lnd[k] = spyres_math::log(rho);
        model.rho[k] = spyres_math::exp(model.lnd[k]);
        // `star/private/rsp_def.f90:501`: route `sqrt` + `w * w` (`0xFFF8000000000000`).
        let w = spyres_math::f_sqrt_mesa(grid.et[i]);
        model.aux.rsp.et_rsp[k] = spyres_math::f_mul_mesa(w, w);
        model.aux.rsp.fr_rsp[k] =
            grid.lr[i] / (4.0 * PI * spyres_math::pow2(model.r[k]));
        model.aux.rsp.erad_rsp[k] =
            CRAD * spyres_math::powi_f90(model.t[k], 4) * grid.vol[i];
        model.prad[k] =
            F_EDD_ISOTROPIC * model.aux.rsp.erad_rsp[k] / grid.vol[i];
        // `is_bad(L)` in `set_build_vars` (`star/private/rsp_def.f90:505-508`)
        // and the `Prad`/`Vol` checks of `finish_build_rsp_model`
        // (`star/private/rsp.f90:165-176`) stop in `mesa_error`.
        if spyres_utils::is_bad(grid.lr[i] + grid.lc[i]) {
            return Err(StarError::InvalidInput(format!(
                "mesa_error in set_build_vars: L Lr Lc {} {} {} {}",
                k + 1,
                grid.lr[i] + grid.lc[i],
                grid.lr[i],
                grid.lc[i]
            )));
        }
        if spyres_utils::is_bad(model.prad[k]) {
            return Err(StarError::InvalidInput(format!(
                "mesa_error in build_rsp_model: Prad({}) = {}",
                k + 1,
                model.prad[k]
            )));
        }
        if spyres_utils::is_bad(grid.vol[i]) || grid.vol[i] <= 0.0 {
            return Err(StarError::InvalidInput(format!(
                "mesa_error in build_rsp_model: Vol({}) = {}",
                k + 1,
                grid.vol[i]
            )));
        }
        // `s% L(k) = Lr(i) + Lc(i)` (`star/private/rsp_def.f90:504`).
        model.lum[k] = grid.lr[i] + grid.lc[i];
        model.lum_start[k] = 0.0;
        // `star/private/rsp.f90:171`: x86 arithmetic NaN -> `0xFFF8000000000000`.
        model.dq[k] = spyres_math::f_div_mesa(model.dm[k], model.xmstar);
        model.cell_xa_mut(k).copy_from_slice(&chem.xa);
    }
    model.l_center = l_surf;
    // `star/private/rsp.f90:185`: x86 arithmetic NaN -> `0xFFF8000000000000`.
    model.dq[nzn - 1] = spyres_math::f_div_mesa(
        spyres_math::f_sub_mesa(model.m[nzn - 1], model.m_center),
        model.xmstar,
    );
    if !model.controls.do_normalize_dqs_as_part_of_set_qs {
        model.normalize_dqs()?;
    }
    model.set_qs()?;
    model.set_xqs()?;
    model.set_m_and_dm();
    model.pack_xh();
    model.set_m_grav_and_grav()?;
    model.set_dm_bar();

    model.aux.rsp.f_edd_rsp.resize(nzn, F_EDD_ISOTROPIC);
    model.aux.rsp.f_edd_rsp.fill(F_EDD_ISOTROPIC);
    Ok(())
}

/// Unpacks `(lnR, lnT, lnd)` from a loaded `.mod` into `(r, t, rho, vol_rsp)`
/// (`copy_from_xh_to_rsp` in `star/private/rsp_def.f90:582-622`), in
/// upstream's single loop from the center cell outwards. `RSP_Et`, `Fr`, `v`
/// and `erad` are the `.mod` columns `xh(i_Et_RSP)`, `xh(i_Fr_RSP)`,
/// `xh(i_v)` and `xh(i_erad_RSP)` already stored by the reader
/// (`:594-597, 619`); `RSP_w = sqrt(RSP_Et)` is derived from `et_rsp`.
///
/// # Errors
/// A non-positive or bad `Vol(k)` stops in `mesa_error` (`:601-605,
/// 613-617`), returned as a non-retriable [`StarError::InvalidInput`].
pub fn copy_from_xh_to_rsp(
    model: &mut StarModel,
    dc: &RspDerivedConsts,
) -> Result<(), StarError> {
    let nzn = model.nz;
    if model.aux.rsp.vol_rsp.len() != nzn {
        model.aux.rsp.resize(nzn);
    }
    // `do k=NZN,1,-1` (`:590`).
    for k in (0..nzn).rev() {
        // `get_rho_and_lnd_from_xh`, `get_T_and_lnT_from_xh`,
        // `get_r_and_lnR_from_xh` (`:591-593`).
        model.rho[k] = spyres_math::exp(model.lnd[k]);
        model.t[k] = spyres_math::exp(model.ln_t[k]);
        model.r[k] = spyres_math::exp(model.ln_r[k]);
        let (vol, r_in) = if k + 1 == nzn {
            // `:598-600`: center cell.
            (
                dc.p43 / model.dm[k]
                    * (spyres_math::pow3(model.r[k])
                        - spyres_math::pow3(model.r_center)),
                model.r_center,
            )
        } else {
            // `:607-612`: `real(qp)` shell volume.
            (
                vol_shell_qp(dc.p43 / model.dm[k], model.r[k], model.r[k + 1]),
                model.r[k + 1],
            )
        };
        model.aux.rsp.vol_rsp[k] = vol;
        model.rmid[k] = 0.5 * (model.r[k] + r_in);
        if vol <= 0.0 || spyres_utils::is_bad(vol) {
            return Err(StarError::InvalidInput(format!(
                "mesa_error in copy_from_xh_to_rsp: Vol({}) = {vol}, r00 = {}, \
                 r_in = {r_in}, dm = {}",
                k + 1,
                model.r[k],
                model.dm[k]
            )));
        }
        // `:619-620`.
        model.prad[k] = F_EDD_ISOTROPIC * model.aux.rsp.erad_rsp[k]
            / model.aux.rsp.vol_rsp[k];
    }
    Ok(())
}

/// Synchronizes mass coordinates, `lnR`/`lnT`/`lnd` rounding, `vol_rsp`, and
/// `prad` prior to `init_hyd` (`set_star_vars` in `star/private/rsp_def.f90:520-586`).
pub fn set_star_vars_rsp(
    model: &mut StarModel,
    dc: &RspDerivedConsts,
) -> Result<(), StarError> {
    let nzn = model.nz;
    if model.aux.rsp.vol_rsp.len() != nzn {
        model.aux.rsp.resize(nzn);
    }
    // `star/private/rsp_def.f90:520-523`: left-folded `sum_dm = sum_dm + dm(k)`.
    let sum_dm = model.dm[..nzn]
        .iter()
        .copied()
        .fold(0.0_f64, spyres_math::f_add_mesa);
    for k in 0..nzn {
        // `star/private/rsp_def.f90:525`: x86 arithmetic NaN -> `0xFFF8000000000000`.
        model.dq[k] = spyres_math::f_div_mesa(model.dm[k], sum_dm);
    }
    model.xmstar = sum_dm;
    if !model.controls.do_normalize_dqs_as_part_of_set_qs {
        model.normalize_dqs()?;
    }
    model.set_qs()?;
    model.set_xqs()?;
    model.m[0] = model.mstar;
    for k in 1..nzn {
        model.dm[k - 1] = model.dq[k - 1] * model.xmstar;
        model.m[k] = model.m[k - 1] - model.dm[k - 1];
    }
    model.dm[nzn - 1] = model.m[nzn - 1] - model.m_center;
    model.set_dm_bar();
    for k in 0..nzn {
        let r_in = if k + 1 == nzn {
            model.r_center
        } else {
            model.r[k + 1]
        };
        let vol_s = dc.p43 / model.dm[k]
            * (spyres_math::pow3(model.r[k]) - spyres_math::pow3(r_in));
        model.rmid[k] = 0.5 * (model.r[k] + r_in);
        // `star/private/rsp_def.f90:559-562`.
        if spyres_utils::is_bad(vol_s) {
            return Err(StarError::InvalidInput(format!(
                "mesa_error in set_star_vars: Vol({}) = {vol_s}",
                k + 1
            )));
        }
        model.lnd[k] = spyres_math::log(1.0 / vol_s);
        model.rho[k] = spyres_math::exp(model.lnd[k]);
        let vol_hyd = 1.0 / model.rho[k];
        model.aux.rsp.vol_rsp[k] = vol_hyd;
        model.ln_t[k] = spyres_math::log(model.t[k]);
        model.t[k] = spyres_math::exp(model.ln_t[k]);
        model.ln_r[k] = spyres_math::log(model.r[k]);
        model.r[k] = spyres_math::exp(model.ln_r[k]);
    }
    model.pack_xh();
    Ok(())
}

/// Restores bit-for-bit `erad = crad * T^4 * Vol` and `Prad = f_Edd * erad / Vol`
/// after `init_HYD` (`finish_after_build_model` in `star/private/rsp_def.f90:440-449`).
pub fn finish_after_build_model(model: &mut StarModel) {
    let nzn = model.nz;
    for k in 0..nzn {
        let vol = model.aux.rsp.vol_rsp[k];
        // `star/private/rsp_def.f90:446`: `(crad * T**4) * Vol`.
        let erad = spyres_math::f_mul_mesa(
            spyres_math::f_mul_mesa(CRAD, spyres_math::powi_f90(model.t[k], 4)),
            vol,
        );
        model.aux.rsp.erad_rsp[k] = erad;
        // `star/private/rsp_def.f90:447`: x86 arithmetic NaN -> `0xFFF8000000000000`.
        model.prad[k] = spyres_math::f_div_mesa(
            spyres_math::f_mul_mesa(model.aux.rsp.f_edd_rsp[k], erad),
            vol,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};

    fn chem_h1() -> RspChemCache {
        RspChemCache::from_xa(&[1], vec![1.0]).expect("h1 chem")
    }

    fn model(nz: usize) -> StarModel {
        StarModel::new(
            nz,
            vec![1],
            StarJobControls::default(),
            StarControls::default(),
        )
    }

    /// `rand` indexes `rand_u(rand_i97)`
    /// (`star/private/star_utils.f90:3510-3516`): a packed state round-trips
    /// bit-exactly through the unchecked restore, and a restored index
    /// outside `1..=97` fails at the next draw, where upstream reads out of
    /// bounds.
    #[test]
    fn ranmar_restored_index_outside_1_97_fails_at_next_draw() {
        let mut rng = MesaRanmar::new();
        let _ = rng.next_f64().expect("draw");
        let packed = rng.pack();
        let mut back = MesaRanmar::new();
        back.unpack(&packed);
        assert_eq!(back.pack().map(f64::to_bits), packed.map(f64::to_bits));
        assert_eq!(
            back.next_f64().expect("draw").to_bits(),
            rng.next_f64().expect("draw").to_bits()
        );
        for (slot, bad) in [(101, 0.0), (101, 98.0), (102, 0.0), (102, 98.0)] {
            let mut s = packed;
            s[slot] = bad;
            back.unpack(&s);
            assert_eq!(back.pack()[slot].to_bits(), bad.to_bits());
            assert!(back.next_f64().is_err(), "slot {slot} = {bad}");
        }
    }

    /// `EOP` returns `ierr = -1` for `P <= 0` and `P <= Prad`
    /// (`star/private/rsp_relax_env.f90:49, 52-58, 120-123`) before any EOS
    /// call.
    #[test]
    fn eop_rejects_nonpositive_p_and_p_below_prad() {
        let mut m = model(2);
        let chem = chem_h1();
        let err = eop(&mut m, &chem, 2, 1.0e4, 0.0).expect_err("P = 0");
        assert!(err.to_string().contains("NEGATIVE OR ZERO PRESSURE"));
        // `Prad(1e6 K) = crad*1e24/3 ~ 2.5e9`.
        let err = eop(&mut m, &chem, 2, 1.0e6, 1.0e3).expect_err("P <= Prad");
        assert!(err.to_string().contains("P <= Prad"), "{err}");
    }

    /// `mesa_eos_kap` stops in `mesa_error` for `is_bad(G+H)`
    /// (`star/private/rsp_lina.f90:1188-1191`).
    #[test]
    fn mesa_eos_kap_stops_on_bad_t_plus_v() {
        let mut m = model(2);
        let chem = chem_h1();
        let err = mesa_eos_kap(&mut m, &chem, 1, 2, f64::NAN, 1.0)
            .expect_err("bad G+H");
        assert!(matches!(err, StarError::InvalidInput(_)), "{err}");
    }

    /// `copy_from_xh_to_rsp` stops in `mesa_error` for `Vol(k) <= 0`
    /// (`star/private/rsp_def.f90:600-605`).
    #[test]
    fn copy_from_xh_to_rsp_stops_on_nonpositive_center_vol() {
        let mut m = model(2);
        let dc = RspDerivedConsts::from_config(&m.controls.rsp, 2);
        m.ln_r = vec![spyres_math::log(2.0e10), spyres_math::log(1.0e10)];
        m.lnd = vec![0.0, 0.0];
        m.ln_t = vec![spyres_math::log(1.0e4), spyres_math::log(1.0e5)];
        m.dm = vec![1.0e30, 1.0e30];
        // `r_center` above `r(nz)` makes the center volume negative.
        m.r_center = 1.5e10;
        let err = copy_from_xh_to_rsp(&mut m, &dc).expect_err("Vol <= 0");
        assert!(err.to_string().contains("copy_from_xh_to_rsp"), "{err}");
    }
}
