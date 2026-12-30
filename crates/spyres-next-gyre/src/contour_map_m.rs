// SPDX-License-Identifier: GPL-3.0-only
//! GYRE `contour_map_m` (`gyre/gyre/src/search/contour_map_m.fypp`): the
//! zero contours of the real and imaginary parts of the discriminant on a
//! rectangular grid of complex frequencies (marching squares), and their
//! intersections, which seed the `CONTOUR` mode search.
//!
//! The discriminant map `f` is stored in Fortran order, `f(i_re, i_im)` at
//! `(i_re-1) + (i_im-1)*n_re`. Indices in comments are upstream's
//! (1-based); the code converts at each array access.

use crate::cheb_fit_m::H5Write;
use crate::contour_path_m::ContourPath;
use crate::crmath::abs_c;
use crate::ext_complex::ExtC;
use crate::ext_real::ExtR;
use crate::fcomplex::Cplx;
use crate::hdf5io::Hdf5Io;
use crate::par::NumPar;
use crate::GyreError;

/// An intersection callback `process_isect(z_a_re, z_b_re, z_a_im, z_b_im)`.
pub type IsectFn<'a> =
    dyn FnMut(Cplx, Cplx, Cplx, Cplx) -> Result<(), GyreError> + 'a;

/// `type(contour_map_t)` (`gyre/gyre/src/search/contour_map_m.fypp:40-51`).
#[derive(Debug, Clone, PartialEq)]
pub struct ContourMap {
    /// `cp_re(:)`: contours of the real part.
    pub cp_re: Vec<ContourPath>,
    /// `cp_im(:)`: contours of the imaginary part.
    pub cp_im: Vec<ContourPath>,
    /// `f(:,:)` in Fortran order.
    pub f: Vec<ExtC>,
    /// `z_re(:)`.
    pub z_re: Vec<f64>,
    /// `z_im(:)`.
    pub z_im: Vec<f64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Re,
    Im,
}

impl ContourMap {
    /// `n_re`.
    #[must_use]
    pub fn n_re(&self) -> usize {
        self.z_re.len()
    }

    /// `n_im`.
    #[must_use]
    pub fn n_im(&self) -> usize {
        self.z_im.len()
    }

    /// `contour_map_t_(z_re, z_im, f, process_isect)`
    /// (`gyre/gyre/src/search/contour_map_m.fypp:69-105`); `f` is in
    /// Fortran order.
    ///
    /// # Errors
    ///
    /// `CHECK_BOUNDS` failures and errors of `process_isect`.
    pub fn new(
        z_re: &[f64],
        z_im: &[f64],
        f: &[ExtC],
        process_isect: &mut IsectFn<'_>,
    ) -> Result<Self, GyreError> {
        if f.len() != z_re.len() * z_im.len() {
            return Err(GyreError::Assert("CHECK_BOUNDS: SIZE(f)"));
        }
        let mut cm = Self {
            cp_re: Vec::new(),
            cp_im: Vec::new(),
            f: f.to_vec(),
            z_re: z_re.to_vec(),
            z_im: z_im.to_vec(),
        };
        cm.trace_paths(process_isect)?;
        Ok(cm)
    }

    fn fv(&self, i_re: usize, i_im: usize) -> ExtC {
        self.f[(i_re - 1) + (i_im - 1) * self.n_re()]
    }

    /// `trace_paths_(cm, process_isect)`
    /// (`gyre/gyre/src/search/contour_map_m.fypp:109-580`).
    fn trace_paths(
        &mut self,
        process_isect: &mut IsectFn<'_>,
    ) -> Result<(), GyreError> {
        let mut cp_re: Vec<ContourPath> = Vec::new();
        let mut cp_im: Vec<ContourPath> = Vec::new();
        for i_re in 1..self.n_re() {
            for i_im in 1..self.n_im() {
                let cell = Cell {
                    cm: self,
                    i_re,
                    i_im,
                };
                // Evaluate cell codes (:148-149)
                let code_re = cell.code(Part::Re);
                let code_im = cell.code(Part::Im);
                // Add segments based on the codes (:153-154)
                let (z_a_re, z_b_re) =
                    cell.add_segments(code_re, &mut cp_re, Part::Re)?;
                let (z_a_im, z_b_im) =
                    cell.add_segments(code_im, &mut cp_im, Part::Im)?;
                // Check whether an intersection is at all possible
                // (:157-165)
                if code_re != 0
                    && code_re != 15
                    && code_im != 0
                    && code_im != 15
                {
                    check_isect(
                        &z_a_re,
                        &z_b_re,
                        &z_a_im,
                        &z_b_im,
                        process_isect,
                    )?;
                }
            }
        }
        self.cp_re = cp_re;
        self.cp_im = cp_im;
        Ok(())
    }

    /// `dump(nm_p, i)` (`gyre/gyre/src/search/contour_map_m.fypp:786-844`):
    /// write the map and its paths to the file named by
    /// `dump_contour_template`, with `%I` replaced by `i` as `I5.5` and
    /// `%i` as `I0` (`gyre/gyre/src/common/string_m.fypp:351-373`).
    /// HDF5's Fortran interface trims trailing blanks from file and object
    /// names, so the names here carry none.
    ///
    /// # Errors
    ///
    /// HDF5 write errors.
    pub fn dump(&self, nm_p: &NumPar, i: i32) -> Result<(), GyreError> {
        let template = nm_p.dump_contour_template.trim_end_matches(' ');
        if template.is_empty() {
            return Ok(());
        }
        let contour_file = template
            .replace("%I", &fmt_i5_5(i))
            .replace("%i", &i.to_string());
        let mut hi = Hdf5Io::create(&contour_file);
        {
            let mut root = hi.root_write();
            root.write_dset("z_re", &self.z_re)?;
            root.write_dset("z_im", &self.z_im)?;
            let shape = [self.n_re(), self.n_im()];
            let f_f: Vec<f64> = self
                .f
                .iter()
                .flat_map(|x| {
                    let c = x.fraction();
                    [c.re, c.im]
                })
                .collect();
            root.write_dset_c("f_f", &shape, &f_f)?;
            let f_e: Vec<i32> = self.f.iter().map(|x| x.exponent()).collect();
            root.write_dset_int("f_e", &shape, &f_e)?;
            for (prefix, attr, cps) in [
                ("path-re", "n_cp_re", &self.cp_re),
                ("path-im", "n_cp_im", &self.cp_im),
            ] {
                let n = i32::try_from(cps.len())
                    .map_err(|_| GyreError::Abort("too many contour paths"))?;
                root.write_attr_int(attr, n)?;
                for (k, cp) in cps.iter().enumerate() {
                    // elem_group_name(prefix, [i_cp])
                    // (gyre/gyre/src/common/util_m.fypp:219-263)
                    let mut hi_cp =
                        root.subgroup(&format!("{prefix}({})", k + 1))?;
                    cp.write(&mut hi_cp)?;
                }
            }
        }
        hi.final_()
    }
}

/// `write(substring, '(I5.5)') i`: five digits with leading zeros, or
/// five asterisks when `i` needs more room.
fn fmt_i5_5(i: i32) -> String {
    let s = format!("{:05}", i.unsigned_abs());
    let s = if i < 0 { format!("-{s}") } else { s };
    if s.len() > 5 {
        "*****".to_string()
    } else {
        s
    }
}

/// The cell `(i_re, i_im)` being traced, with the map it belongs to.
struct Cell<'m> {
    cm: &'m ContourMap,
    i_re: usize,
    i_im: usize,
}

impl Cell<'_> {
    /// `cell_code_(real_part(...))` / `cell_code_(imag_part(...))`
    /// (`gyre/gyre/src/search/contour_map_m.fypp:584-605`).
    fn code(&self, part: Part) -> i32 {
        let (i, j) = (self.i_re, self.i_im);
        let v = |a: usize, b: usize| -> ExtR {
            let x = self.cm.fv(a, b);
            match part {
                Part::Re => x.real_part(),
                Part::Im => x.imag_part(),
            }
        };
        let mut code = 0;
        if v(i, j).gt_r(0.0) {
            code += 1;
        }
        if v(i + 1, j).gt_r(0.0) {
            code += 2;
        }
        if v(i + 1, j + 1).gt_r(0.0) {
            code += 4;
        }
        if v(i, j + 1).gt_r(0.0) {
            code += 8;
        }
        code
    }

    /// `add_segments_(code, cp, n_cp, z_a, z_b, part)`
    /// (`gyre/gyre/src/search/contour_map_m.fypp:182-318`).
    fn add_segments(
        &self,
        code: i32,
        cp: &mut Vec<ContourPath>,
        part: Part,
    ) -> Result<(Vec<Cplx>, Vec<Cplx>), GyreError> {
        let single = |e_a, e_b, cp: &mut Vec<ContourPath>| {
            let (a, b) = self.add_segment(e_a, e_b, cp, part)?;
            Ok::<_, GyreError>((vec![a], vec![b]))
        };
        match code {
            0 | 15 => Ok((Vec::new(), Vec::new())),
            1 => single(1, 4, cp),
            2 => single(2, 1, cp),
            3 => single(2, 4, cp),
            4 => single(3, 2, cp),
            5 => {
                let (a1, b1, a2, b2) =
                    self.add_dbl_segment(1, 2, 3, 4, cp, part)?;
                Ok((vec![a1, a2], vec![b1, b2]))
            }
            6 => single(3, 1, cp),
            7 => single(3, 4, cp),
            8 => single(4, 3, cp),
            9 => single(1, 3, cp),
            10 => {
                let (a1, b1, a2, b2) =
                    self.add_dbl_segment(4, 1, 2, 3, cp, part)?;
                Ok((vec![a1, a2], vec![b1, b2]))
            }
            11 => single(2, 3, cp),
            12 => single(4, 2, cp),
            13 => single(1, 2, cp),
            14 => single(4, 1, cp),
            _ => Err(GyreError::Abort("invalid code")),
        }
    }

    /// `add_segment_(e_a, e_b, cp, n_cp, z_a, z_b, part)`
    /// (`gyre/gyre/src/search/contour_map_m.fypp:322-425`).
    fn add_segment(
        &self,
        e_a: i32,
        e_b: i32,
        cp: &mut Vec<ContourPath>,
        part: Part,
    ) -> Result<(Cplx, Cplx), GyreError> {
        let n_re = self.cm.n_re();
        let n_im = self.cm.n_im();
        let tag_a = edge_tag(self.i_re, self.i_im, n_re, n_im, e_a)?;
        let tag_b = edge_tag(self.i_re, self.i_im, n_re, n_im, e_b)?;
        // See if the tags connect to existing paths (1-based, 0 = none)
        let mut i_cp_a = 0;
        let mut i_cp_b = 0;
        let mut tail_a = false;
        let mut tail_b = false;
        for (k, p) in cp.iter().enumerate() {
            let i_cp = k + 1;
            if p.check_tag(tag_a, false) {
                i_cp_a = i_cp;
            } else if p.check_tag(tag_a, true) {
                i_cp_a = i_cp;
                tail_a = true;
            }
            if p.check_tag(tag_b, false) {
                i_cp_b = i_cp;
            } else if p.check_tag(tag_b, true) {
                i_cp_b = i_cp;
                tail_b = true;
            }
        }
        let (z_a, z_b);
        if i_cp_a != 0 && i_cp_b != 0 {
            // Join paths i_cp_a and i_cp_b
            z_a = cp[i_cp_a - 1].get_point(tail_a);
            z_b = cp[i_cp_b - 1].get_point(tail_b);
            let cp_new = ContourPath::merge(
                &cp[i_cp_a - 1],
                &cp[i_cp_b - 1],
                tail_a,
                !tail_b,
            );
            delete_paths(cp, &[i_cp_a, i_cp_b]);
            cp.push(cp_new);
        } else if i_cp_a != 0 {
            // Add to path i_cp_a
            z_a = cp[i_cp_a - 1].get_point(tail_a);
            z_b = self.interp_point(e_b, part)?;
            cp[i_cp_a - 1].add_point(z_b, tag_b, tail_a);
        } else if i_cp_b != 0 {
            // Add to path i_cp_b
            z_a = self.interp_point(e_a, part)?;
            z_b = cp[i_cp_b - 1].get_point(tail_b);
            cp[i_cp_b - 1].add_point(z_a, tag_a, tail_b);
        } else {
            // Create a new path
            z_a = self.interp_point(e_a, part)?;
            let mut cp_new = ContourPath::from_point(z_a, tag_a);
            z_b = self.interp_point(e_b, part)?;
            cp_new.add_point(z_b, tag_b, false);
            cp.push(cp_new);
        }
        Ok((z_a, z_b))
    }

    /// `add_dbl_segment_(...)`
    /// (`gyre/gyre/src/search/contour_map_m.fypp:429-490`): the two
    /// configurations of a saddle cell, keeping the one with the smaller
    /// total segment length.
    fn add_dbl_segment(
        &self,
        e_a_1: i32,
        e_b_1: i32,
        e_a_2: i32,
        e_b_2: i32,
        cp: &mut Vec<ContourPath>,
        part: Part,
    ) -> Result<(Cplx, Cplx, Cplx, Cplx), GyreError> {
        let mut cp_alt = cp.clone();
        // First do the canonical configuration
        let (z_a_1, z_b_1) = self.add_segment(e_a_1, e_b_1, cp, part)?;
        let (z_a_2, z_b_2) = self.add_segment(e_a_2, e_b_2, cp, part)?;
        // Now do the alternative configuration
        let (z_a_1_alt, z_b_1_alt) =
            self.add_segment(e_a_1, e_b_2, &mut cp_alt, part)?;
        let (z_a_2_alt, z_b_2_alt) =
            self.add_segment(e_a_2, e_b_1, &mut cp_alt, part)?;
        // ABS is CRMATH's abs_c_dp_ (contour_map_m.o)
        let l = abs_c(z_b_1 - z_a_1) + abs_c(z_b_2 - z_a_2);
        let l_alt = abs_c(z_b_1_alt - z_a_1_alt) + abs_c(z_b_2_alt - z_a_2_alt);
        if l_alt < l {
            *cp = cp_alt;
            Ok((z_a_1_alt, z_b_1_alt, z_a_2_alt, z_b_2_alt))
        } else {
            Ok((z_a_1, z_b_1, z_a_2, z_b_2))
        }
    }

    /// `interp_point_(e, part)`
    /// (`gyre/gyre/src/search/contour_map_m.fypp:494-578`). The
    /// `ASSERT_DEBUG` checks are compiled out of MESA's build.
    fn interp_point(&self, e: i32, part: Part) -> Result<Cplx, GyreError> {
        let (i, j) = (self.i_re, self.i_im);
        let (f_a, f_b) = match e {
            1 => (self.cm.fv(i, j), self.cm.fv(i + 1, j)),
            2 => (self.cm.fv(i + 1, j), self.cm.fv(i + 1, j + 1)),
            3 => (self.cm.fv(i + 1, j + 1), self.cm.fv(i, j + 1)),
            4 => (self.cm.fv(i, j + 1), self.cm.fv(i, j)),
            _ => return Err(GyreError::Abort("invalid edge")),
        };
        let (p_a, p_b) = match part {
            Part::Re => (f_a.real_part(), f_b.real_part()),
            Part::Im => (f_a.imag_part(), f_b.imag_part()),
        };
        // Fortran's unary minus binds after the division: -(a/(b - a))
        let w = (-(p_a / (p_b - p_a))).to_real();
        let z_re = &self.cm.z_re;
        let z_im = &self.cm.z_im;
        Ok(match e {
            1 => Cplx::new((1.0 - w) * z_re[i - 1] + w * z_re[i], z_im[j - 1]),
            2 => Cplx::new(z_re[i], (1.0 - w) * z_im[j - 1] + w * z_im[j]),
            3 => Cplx::new((1.0 - w) * z_re[i] + w * z_re[i - 1], z_im[j]),
            _ => Cplx::new(z_re[i - 1], (1.0 - w) * z_im[j] + w * z_im[j - 1]),
        })
    }
}

/// `edge_tag_(i_re, i_im, n_re, n_im, e)`
/// (`gyre/gyre/src/search/contour_map_m.fypp:609-648`): a unique tag for
/// each cell edge; edges shared by neighbouring cells share the tag.
fn edge_tag(
    i_re: usize,
    i_im: usize,
    n_re: usize,
    n_im: usize,
    e: i32,
) -> Result<i32, GyreError> {
    let t = match e {
        1 => i_re + (i_im - 1) * n_re,
        2 => n_re * n_im + i_re + 1 + (i_im - 1) * n_re,
        3 => i_re + i_im * n_re,
        4 => n_re * n_im + i_re + (i_im - 1) * n_re,
        _ => return Err(GyreError::Abort("invalid edge")),
    };
    i32::try_from(t).map_err(|_| GyreError::Abort("contour map too large"))
}

/// `delete_paths_(cp, n_cp, i_cp)`
/// (`gyre/gyre/src/search/contour_map_m.fypp:680-706`); `i_cp` is 1-based.
fn delete_paths(cp: &mut Vec<ContourPath>, i_cp: &[usize]) {
    let mut k = 0;
    cp.retain(|_| {
        k += 1;
        !i_cp.contains(&k)
    });
}

/// `check_isect_(z_a_re, z_b_re, z_a_im, z_b_im, process_isect)`
/// (`gyre/gyre/src/search/contour_map_m.fypp:710-782`).
fn check_isect(
    z_a_re: &[Cplx],
    z_b_re: &[Cplx],
    z_a_im: &[Cplx],
    z_b_im: &[Cplx],
    process_isect: &mut IsectFn<'_>,
) -> Result<(), GyreError> {
    if z_a_re.len() != z_b_re.len() || z_a_im.len() != z_b_im.len() {
        return Err(GyreError::Assert("CHECK_BOUNDS: check_isect_"));
    }
    for i_re in 0..z_a_re.len() {
        for i_im in 0..z_a_im.len() {
            let m11 = z_b_re[i_re].re - z_a_re[i_re].re;
            let m12 = z_a_im[i_im].re - z_b_im[i_im].re;
            let m21 = z_b_re[i_re].im - z_a_re[i_re].im;
            let m22 = z_a_im[i_im].im - z_b_im[i_im].im;
            let r1 = -z_a_re[i_re].re + z_a_im[i_im].re;
            let r2 = -z_a_re[i_re].im + z_a_im[i_im].im;
            let d = m11 * m22 - m12 * m21;
            if d != 0.0 {
                let w_re = (m22 * r1 - m12 * r2) / d;
                let w_im = (m11 * r2 - m21 * r1) / d;
                if (0.0..=1.0).contains(&w_re) && (0.0..=1.0).contains(&w_im) {
                    process_isect(
                        z_a_re[i_re],
                        z_b_re[i_re],
                        z_a_im[i_im],
                        z_b_im[i_im],
                    )?;
                }
            }
        }
    }
    Ok(())
}
