//! `interp_1d_misc.f90` (and `interp_1d_misc_sg.f90` through [`Real`]).

use super::{fx, Real};

/// `minmod1(f1, f2)` (`interp_1d_misc.f90:611-614`).
#[inline]
#[must_use]
pub fn minmod1<T: Real>(f1: T, f2: T) -> T {
    minmod_core(f1, f2)
}

/// `0.5*(sign(1,a)+sign(1,b))*min(abs(a),abs(b))`: the sign sum is `0` when
/// the signs differ, so `0*Inf` can create a NaN here (#1606).
#[inline]
fn minmod_core<T: Real>(a: T, b: T) -> T {
    (T::c(0.5) * (a.sign1() + b.sign1())).mul_strict(T::min2(a.abs(), b.abs()))
}

/// `median1(f1, f2, f3)` (`interp_1d_misc.f90:617-620`).
#[inline]
#[must_use]
pub fn median1<T: Real>(f1: T, f2: T, f3: T) -> T {
    // `minmod1(...)` is the `addsd` destination (`interp_1d_misc.o:0x14bc`,
    // `interp_1d_misc_sg.o:0x935`, #1606).
    minmod1(f2.sub_strict(f1), f3.sub_strict(f1)).add_strict(f1)
}

/// `minmod(z, n, f1, f2)` (`interp_1d_misc.f90:623-628`):
/// `z(1:n) = 0.5*(sign(1,f1)+sign(1,f2))*min(abs(f1),abs(f2))`.
pub fn minmod<T: Real>(z: &mut [T], n: usize, f1: &[T], f2: &[T]) {
    for k in 0..n {
        z[k] = minmod_core(f1[k], f2[k]);
    }
}

/// `minmod(z, n, f1, f2)` on one flat buffer: `z`, `f1` and `f2` are the
/// sections of `w` that start at the given 0-based offsets (upstream passes
/// sections of one work array, which Rust cannot borrow at once).
pub fn minmod_w<T: Real>(
    w: &mut [T],
    n: usize,
    z: usize,
    f1: usize,
    f2: usize,
) {
    for k in 0..n {
        let (a, b) = (w[f1 + k], w[f2 + k]);
        w[z + k] = minmod_core(a, b);
    }
}

/// `minmod4(z, n, f1, f2, f3, f4)` (`interp_1d_misc.f90:631-638`): three
/// successive `minmod` calls, the later two reading `z`.
pub fn minmod4<T: Real>(
    z: &mut [T],
    n: usize,
    f1: &[T],
    f2: &[T],
    f3: &[T],
    f4: &[T],
) {
    minmod(z, n, f1, f2);
    for k in 0..n {
        z[k] = minmod1(z[k], f3[k]);
    }
    for k in 0..n {
        z[k] = minmod1(z[k], f4[k]);
    }
}

/// [`minmod4`] on one flat buffer (see [`minmod_w`]).
pub fn minmod4_w<T: Real>(
    w: &mut [T],
    n: usize,
    z: usize,
    f1: usize,
    f2: usize,
    f3: usize,
    f4: usize,
) {
    minmod_w(w, n, z, f1, f2);
    minmod_w(w, n, z, z, f3);
    minmod_w(w, n, z, z, f4);
}

/// `median(z, n, f1, f2, f3)` (`interp_1d_misc.f90:641-653`): `tmp1 = f2-f1`,
/// `tmp2 = f3-f1`, `z = minmod(tmp1, tmp2)`, `z = z + f1`.
pub fn median<T: Real>(z: &mut [T], n: usize, f1: &[T], f2: &[T], f3: &[T]) {
    let tmp1: Vec<T> = (0..n).map(|k| f2[k].sub_strict(f1[k])).collect();
    let tmp2: Vec<T> = (0..n).map(|k| f3[k].sub_strict(f1[k])).collect();
    minmod(z, n, &tmp1, &tmp2);
    for k in 0..n {
        z[k] = z[k].add_strict(f1[k]);
    }
}

/// [`median`] on one flat buffer (see [`minmod_w`]).
pub fn median_w<T: Real>(
    w: &mut [T],
    n: usize,
    z: usize,
    f1: usize,
    f2: usize,
    f3: usize,
) {
    let tmp1: Vec<T> =
        (0..n).map(|k| w[f2 + k].sub_strict(w[f1 + k])).collect();
    let tmp2: Vec<T> =
        (0..n).map(|k| w[f3 + k].sub_strict(w[f1 + k])).collect();
    for k in 0..n {
        w[z + k] = minmod_core(tmp1[k], tmp2[k]);
    }
    for k in 0..n {
        w[z + k] = w[z + k].add_strict(w[f1 + k]);
    }
}

/// The `k_old` walk shared by every `do_interp*_values*` routine
/// (`interp_1d_misc.f90:148-177`): clamp `x` to the table, advance `k_old`
/// (never backwards) and return `(k_old, delta)`.
struct Walk<'a, T: Real> {
    init_x: &'a [T],
    nx: usize,
    increasing: bool,
    k_old: usize,
    xk_old: T,
    xkp1_old: T,
}

impl<'a, T: Real> Walk<'a, T> {
    fn new(init_x: &'a [T], nx: usize) -> Self {
        Self {
            init_x,
            nx,
            increasing: init_x[0] < init_x[nx - 1],
            k_old: 1,
            xk_old: init_x[0],
            xkp1_old: init_x[1],
        }
    }

    fn step(&mut self, xk: T) -> (usize, T) {
        let init_x = self.init_x;
        let nx = self.nx;
        let mut xk_new = xk;
        if self.increasing {
            if xk_new > init_x[nx - 1] {
                xk_new = init_x[nx - 1];
            } else if xk_new < init_x[0] {
                xk_new = init_x[0];
            }
        } else if xk_new < init_x[nx - 1] {
            xk_new = init_x[nx - 1];
        } else if xk_new > init_x[0] {
            xk_new = init_x[0];
        }
        while (self.increasing && xk_new > self.xkp1_old)
            || (!self.increasing && xk_new < self.xkp1_old)
        {
            self.k_old += 1;
            if self.k_old >= nx {
                self.k_old -= 1;
                xk_new = self.xkp1_old;
                break;
            }
            self.xk_old = self.xkp1_old;
            self.xkp1_old = init_x[self.k_old];
        }
        (self.k_old, xk_new.sub_strict(self.xk_old))
    }
}

/// The x86 operand order of one evaluation site of `val_of`/`slope_of`
/// (#1606). Every `addsd` keeps the polynomial term as destination and the
/// coefficient `f(i,k)` as source, and `f(4,k)*delta` keeps `f(4,k)`; the
/// flags give the remaining multiplications whose destination differs
/// between call sites of the reference objects.
#[derive(Clone, Copy)]
struct PolyOrder {
    /// The last value multiplication is `delta*t` (`delta` the destination)
    /// rather than `t*delta`.
    vd: bool,
    /// The slope's `f(4,k)*(1.5*delta)` keeps `f(4,k)` as destination
    /// rather than `1.5*delta`.
    sf4: bool,
    /// The slope's `(2*delta)*t` keeps `2*delta` as destination rather
    /// than `t`.
    s2d: bool,
}

/// `do_interp_values` (`interp_1d_misc.o:0x3470-0x3488`,
/// `interp_1d_misc_sg.o:0xd7f-0xd97`).
const ORDER_VALUES: PolyOrder = PolyOrder {
    vd: true,
    sf4: false,
    s2d: false,
};
/// `do_interp_values_and_slopes` (`interp_1d_misc.o:0x2dd4-0x2e18`,
/// `interp_1d_misc_sg.o:0xb65-0xba6`).
const ORDER_VALUES_AND_SLOPES: PolyOrder = PolyOrder {
    vd: false,
    sf4: false,
    s2d: true,
};

/// The order of table `j` (0-based) of `do_interp{2,3,6}_values_and_slopes`
/// (`interp_1d_misc.o:0x2a6c-0x2b46`, `:0x24ec-0x2631`, `:0x1b6b-0x1e2a`):
/// every table but the last has `f(4,k)` as the slope's destination; the
/// last table of the 3- and 6-table routines multiplies `delta*t`.
fn order_multi(n: usize, j: usize) -> PolyOrder {
    let last = j + 1 == n;
    PolyOrder {
        vd: last && n > 2,
        sf4: !last,
        s2d: false,
    }
}

/// `f(1,k) + delta*(f(2,k) + delta*(f(3,k) + delta*f(4,k)))`
/// (`interp_1d_misc.f90:170-172`).
#[inline]
fn val_of<T: Real>(f1: &[T], k: usize, delta: T, o: PolyOrder) -> T {
    let t = f1[fx(4, k)]
        .mul_strict(delta)
        .add_strict(f1[fx(3, k)])
        .mul_strict(delta)
        .add_strict(f1[fx(2, k)]);
    let t = if o.vd {
        delta.mul_strict(t)
    } else {
        t.mul_strict(delta)
    };
    t.add_strict(f1[fx(1, k)])
}

/// `f(2,k) + 2*delta*(f(3,k) + 1.5d0*delta*f(4,k))`
/// (`interp_1d_misc.f90:311-312`).
#[inline]
fn slope_of<T: Real>(f1: &[T], k: usize, delta: T, o: PolyOrder) -> T {
    let d15 = T::c(1.5) * delta;
    let a = if o.sf4 {
        f1[fx(4, k)].mul_strict(d15)
    } else {
        d15.mul_strict(f1[fx(4, k)])
    }
    .add_strict(f1[fx(3, k)]);
    let d2 = T::int(2) * delta;
    if o.s2d {
        d2.mul_strict(a)
    } else {
        a.mul_strict(d2)
    }
    .add_strict(f1[fx(2, k)])
}

/// `do_interp_values(init_x, nx, f1, nv, x, vals, ierr)`
/// (`interp_1d_misc.f90:112-177`). Returns `ierr` (always 0).
pub fn do_interp_values<T: Real>(
    init_x: &[T],
    nx: usize,
    f1: &[T],
    nv: usize,
    x: &[T],
    vals: &mut [T],
) -> i32 {
    if nx == 1 {
        for v in &mut vals[..nv] {
            *v = f1[0];
        }
        return 0;
    }
    let ascending = init_x[0] < init_x[nx - 1];
    if T::IS_AD && !ascending {
        // do_interp_values_autodiff (interp_1d_misc.f90:179-246) sets
        // `increasing` only to .true. and never initializes it, so a
        // decreasing table reads an unset variable. Undefined upstream:
        // explicit error (#1365: interp_1d/private/interp_1d_misc.f90:179-246).
        return -1;
    }
    let mut w = Walk::new(init_x, nx);
    for k_new in 0..nv {
        let (k_old, delta) = w.step(x[k_new]);
        vals[k_new] = val_of(f1, k_old, delta, ORDER_VALUES);
    }
    0
}

/// `do_interp_values_and_slopes` (`interp_1d_misc.f90:248-317`).
pub fn do_interp_values_and_slopes<T: Real>(
    init_x: &[T],
    nx: usize,
    f1: &[T],
    nv: usize,
    x: &[T],
    vals: &mut [T],
    slopes: &mut [T],
) -> i32 {
    if nx == 1 {
        if T::IS_SINGLE {
            // interp_1d_misc_sg.f90:178-241 has no `nx == 1` case: it reads
            // `init_x(2)` past the end of a one-element table. Undefined
            // upstream, so an explicit error instead (see the deferred
            // issue for the missing case, #1364).
            return -1;
        }
        for k in 0..nv {
            vals[k] = f1[fx(1, 1)];
            slopes[k] = T::zero();
        }
        return 0;
    }
    let mut w = Walk::new(init_x, nx);
    for k_new in 0..nv {
        let (k_old, delta) = w.step(x[k_new]);
        vals[k_new] = val_of(f1, k_old, delta, ORDER_VALUES_AND_SLOPES);
        slopes[k_new] = slope_of(f1, k_old, delta, ORDER_VALUES_AND_SLOPES);
    }
    0
}

/// `do_interp2_values_and_slopes` (`interp_1d_misc.f90:320-401`): the
/// `(vals, slopes)` pairs of the two tables `f1[0]`, `f1[1]` go to
/// `out[0..2]` (`vals_1, slopes_1, vals_2, slopes_2`).
pub fn do_interp2_values_and_slopes<T: Real>(
    init_x: &[T],
    nx: usize,
    f1: [&[T]; 2],
    nv: usize,
    x: &[T],
    out: [&mut [T]; 4],
) -> i32 {
    do_interpn_values_and_slopes::<T, 2, 4>(init_x, nx, f1, nv, x, out)
}

/// `do_interp3_values_and_slopes` (`interp_1d_misc.f90:404-493`), outputs
/// in the order `vals_1, slopes_1, vals_2, slopes_2, vals_3, slopes_3`.
pub fn do_interp3_values_and_slopes<T: Real>(
    init_x: &[T],
    nx: usize,
    f1: [&[T]; 3],
    nv: usize,
    x: &[T],
    out: [&mut [T]; 6],
) -> i32 {
    do_interpn_values_and_slopes::<T, 3, 6>(init_x, nx, f1, nv, x, out)
}

/// `do_interp6_values_and_slopes` (`interp_1d_misc.f90:496-608`), outputs
/// in the order `vals_1, slopes_1, ..., vals_6, slopes_6`.
pub fn do_interp6_values_and_slopes<T: Real>(
    init_x: &[T],
    nx: usize,
    f1: [&[T]; 6],
    nv: usize,
    x: &[T],
    out: [&mut [T]; 12],
) -> i32 {
    do_interpn_values_and_slopes::<T, 6, 12>(init_x, nx, f1, nv, x, out)
}

#[allow(clippy::needless_pass_by_value)]
/// The shared body of the three multi-array routines: upstream repeats the
/// `nx == 1` case and the per-table value and slope lines `N` times with
/// the same expressions, in table order.
fn do_interpn_values_and_slopes<T: Real, const N: usize, const M: usize>(
    init_x: &[T],
    nx: usize,
    f1: [&[T]; N],
    nv: usize,
    x: &[T],
    out: [&mut [T]; M],
) -> i32 {
    if nx == 1 {
        for j in 0..N {
            for k in 0..nv {
                out[2 * j][k] = f1[j][fx(1, 1)];
                out[2 * j + 1][k] = T::zero();
            }
        }
        return 0;
    }
    let mut w = Walk::new(init_x, nx);
    for k_new in 0..nv {
        let (k_old, delta) = w.step(x[k_new]);
        for j in 0..N {
            let o = order_multi(N, j);
            out[2 * j][k_new] = val_of(f1[j], k_old, delta, o);
            out[2 * j + 1][k_new] = slope_of(f1[j], k_old, delta, o);
        }
    }
    0
}

/// `do_integrate_values(init_x, nx, f1, nv, x, vals, ierr)`
/// (`interp_1d_misc.f90:29-109`, with `add_to_integral` at `:83-106`).
/// Returns `ierr` (`-1` when `x` leaves the table).
pub fn do_integrate_values<T: Real>(
    init_x: &[T],
    nx: usize,
    f1: &[T],
    nv: usize,
    x: &[T],
    vals: &mut [T],
) -> i32 {
    let increasing = init_x[0] < init_x[nx - 1];
    if (increasing && (x[0] < init_x[0] || x[nv - 1] > init_x[nx - 1]))
        || (!increasing && (x[0] > init_x[0] || x[nv - 1] < init_x[nx - 1]))
    {
        return -1;
    }
    let mut k_old = 1_usize;
    let mut xkp1_old = init_x[k_old];
    let mut sum = T::zero();
    let mut xk_prev = x[0];
    vals[0] = T::zero();
    // add_to_integral(k, x2) with sum and xk_prev host-associated.
    let add = |k: usize, x2: T, sum: &mut T, xk_prev: &mut T| {
        let x0 = init_x[k - 1];
        let x1 = *xk_prev;
        if x1 == x2 {
            return;
        }
        // d*(f(1,k) + d*(f(2,k)/2 + d*(f(3,k)/3 + d*f(4,k)/4))), in the
        // order of `add_to_integral` (`interp_1d_misc.o:0x72-0x112`,
        // `interp_1d_misc_sg.o:0x6e-0x10a`): `d*f(4,k)` keeps `d` as the
        // destination for `a2` and `f(4,k)` for `a1`; every later
        // operation keeps the running term, and `sum` is the source of the
        // final `area + sum` (#1606).
        let antideriv = |d: T, d_first: bool| {
            let f4 = f1[fx(4, k)];
            let t = if d_first {
                d.mul_strict(f4)
            } else {
                f4.mul_strict(d)
            };
            (t / T::int(4))
                .add_strict(f1[fx(3, k)] / T::int(3))
                .mul_strict(d)
                .add_strict(f1[fx(2, k)] / T::int(2))
                .mul_strict(d)
                .add_strict(f1[fx(1, k)])
                .mul_strict(d)
        };
        let d2 = x2.sub_strict(x0);
        let a2 = antideriv(d2, true);
        let area = if x1 > x0 {
            let d1 = x1.sub_strict(x0);
            let a1 = antideriv(d1, false);
            a2.sub_strict(a1)
        } else {
            a2
        };
        *sum = area.add_strict(*sum);
        *xk_prev = x2;
    };
    for k_new in 2..=nv {
        let mut xk_new = x[k_new - 1];
        while (increasing && xk_new > xkp1_old)
            || (!increasing && xk_new < xkp1_old)
        {
            k_old += 1;
            if k_old >= nx {
                k_old -= 1;
                xk_new = xkp1_old;
                break;
            }
            add(k_old - 1, xkp1_old, &mut sum, &mut xk_prev);
            xkp1_old = init_x[k_old];
        }
        add(k_old, xk_new, &mut sum, &mut xk_prev);
        vals[k_new - 1] = sum;
        sum = T::zero();
    }
    0
}
