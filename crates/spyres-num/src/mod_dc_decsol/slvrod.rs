//! Rosenbrock linear-system solve (`slvrod`) from `slvrod.dek`.

use super::{
    goto_label, invalid, ix, lo, off, BlockArgs, Decsols, HairerDims,
    SparseArgs,
};
use crate::mod_newton::{Decsol, DecsolBlk};
use spyres_math::{f_add_mesa, f_mul_mesa};

/// `slvrod` (`slvrod.dek:1-395`): solves the Rosenbrock stage system. Forms
/// `ak = dy + hd*fx` (or `dy` when `hd == 0`), adds the `ynew` (mass
/// matrix times `ynew` for `ijob` 3, 4, 5, 6, 9) when `not_stage1`, and
/// applies the factored matrix. Returns `ier`.
///
/// `ijob` 11, 12, 13, 14 and 15 are the second-order variants, which
/// upstream does not support (`mesa_error`, `slvrod.dek:201-202`, `:256-257`,
/// `:302-303`, `:356-357`); they panic. With `nvar > 0` the block solve is the
/// whole routine; the iterative-refinement code after its `return`
/// (`slvrod.dek:93-143`) is unreachable upstream and is not ported.
///
/// # Panics
///
/// Panics on `nvar*nz != n` (`slvrod.dek:56`, `stop`), on the unsupported
/// second-order `ijob` values and on an invalid `ijob`
/// (`slvrod.dek:392-394`).
pub fn slvrod<S: Decsol + Decsols + DecsolBlk>(
    d: &HairerDims,
    fmas: &[f64],
    e: &mut [f64],
    ip: &mut [i32],
    dy: &[f64],
    ak: &mut [f64],
    fx: &[f64],
    ynew: &[f64],
    hd: f64,
    ijob: i32,
    not_stage1: bool,
    sp: &SparseArgs<'_>,
    sa: &mut [f64],
    blk: &mut BlockArgs<'_>,
    solver: &mut S,
) -> i32 {
    let (n, lde) = (d.n, d.lde1);
    let (mle, mue, ldmas) = (d.mle, d.mue, d.ldmas);
    if hd == 0.0 {
        ak[..n].copy_from_slice(&dy[..n]);
    } else {
        // `ak(i) = dy(i) + hd*fx(i)` (`slvrod.dek:47`). The reference object
        // (`mod_dc_decsol.o` `slvrod` +0x640) runs pairs as
        // `mulpd hd, fx` then `addpd dy` into the product; the odd tail
        // (+0x684) as `mulsd fx, hd` then `addsd dy`. The x86 helpers keep
        // those NaN bits on every host (#1606).
        let paired = n & !1;
        for i in 0..n {
            let prod = if i < paired {
                f_mul_mesa(fx[i], hd)
            } else {
                f_mul_mesa(hd, fx[i])
            };
            ak[i] = f_add_mesa(prod, dy[i]);
        }
    }
    if blk.nvar > 0 {
        assert!(blk.nvar * blk.nz == n, "slvrod: bad nvar*nz /= n");
        if not_stage1 {
            for i in 0..n {
                ak[i] = f_add_mesa(ak[i], ynew[i]);
            }
        }
        return solver.decsolblk(
            1,
            blk.caller_id,
            blk.nvar,
            blk.nz,
            blk.lblk,
            blk.dblk,
            blk.ublk,
            ak,
            ip,
        );
    }
    // `ak(i) = ak(i) + sum_j fmas(.,j)*ynew(j)` of labels 3, 4, 5, 6, 9. The
    // reference object (`mod_dc_decsol.o` `slvrod` +0x840, +0xac0) multiplies
    // with `fmas` as destination, accumulates into `sum`, and adds `ak(i)`
    // into `sum` (`addsd ak(i), sum`), so the helpers take that order (#1606).
    let add_mass = |ak: &mut [f64], full: bool| {
        for i in 1..=n {
            let mut sum = 0.0_f64;
            if full {
                for j in 1..=n {
                    sum = f_add_mesa(
                        sum,
                        f_mul_mesa(fmas[ix(ldmas, i, j)], ynew[j - 1]),
                    );
                }
            } else {
                for j in lo(i, d.mlmas)..=n.min(i + d.mumas) {
                    sum = f_add_mesa(
                        sum,
                        f_mul_mesa(
                            fmas[ix(ldmas, off(i, d.mbdiag, j), j)],
                            ynew[j - 1],
                        ),
                    );
                }
            }
            ak[i - 1] = f_add_mesa(sum, ak[i - 1]);
        }
    };
    // `ak(i) = ak(i) + ynew(i)` (`slvrod.dek:154`): `addsd ynew(i), ak(i)`
    // (`mod_dc_decsol.o` `slvrod` +0x540).
    let add_ynew = |ak: &mut [f64]| {
        for i in 0..n {
            ak[i] = f_add_mesa(ak[i], ynew[i]);
        }
    };
    match goto_label(ijob) {
        1 => {
            if not_stage1 {
                add_ynew(ak);
            }
            solver.decsol(1, n, lde, e, n, n, ak, ip)
        }
        8 => {
            if not_stage1 {
                add_ynew(ak);
            }
            solver.decsols(1, n, sp.nzmax, sp.ia, sp.ja, sa, ak)
        }
        9 => {
            if not_stage1 {
                add_mass(ak, false);
            }
            solver.decsols(1, n, sp.nzmax, sp.ia, sp.ja, sa, ak)
        }
        2 => {
            if not_stage1 {
                add_ynew(ak);
            }
            solver.decsol(1, n, lde, e, mle, mue, ak, ip)
        }
        3 => {
            if not_stage1 {
                add_mass(ak, false);
            }
            solver.decsol(1, n, lde, e, n, n, ak, ip)
        }
        4 => {
            if not_stage1 {
                add_mass(ak, false);
            }
            solver.decsol(1, n, lde, e, mle, mue, ak, ip)
        }
        5 => {
            if not_stage1 {
                add_mass(ak, true);
            }
            solver.decsol(1, n, lde, e, n, n, ak, ip)
        }
        6 => {
            // The solve sits inside the `not_stage1` block
            // (`slvrod.dek:375-388`).
            if not_stage1 {
                add_mass(ak, true);
                solver.decsol(1, n, lde, e, mle, mue, ak, ip)
            } else {
                0
            }
        }
        11..=15 => {
            panic!("SLVROD: second order not supported (ijob {ijob})")
        }
        _ => invalid("slvrod", ijob),
    }
}
