! SPDX-License-Identifier: GPL-3.0-or-later
!
! GYRE scale_ oracle driver (Issue #1175).
!
! Links MESA 26.4.1's built libgyre.a and evaluates ext_real_m::scale_ and
! ext_complex_m::scale_ across finite, zero (f == 0), boundary
! i32::MAX/i32::MIN, and Inf/NaN (EXPONENT(Inf/NaN)) wrap cases, recording
! exact IEEE-754 binary64 fraction hex patterns and decimal i32 exponents.

module gyre_scale_oracle_mod
   use ext_real_m
   use ext_complex_m
   use ISO_FORTRAN_ENV, only: RD => REAL64, INT64
   implicit none

   integer :: iout = 20
   integer, parameter :: I32_MAX = huge(0)
   integer, parameter :: I32_MIN = -huge(0) - 1

contains

   real(RD) function hex_to_real(bits)
      integer(INT64), intent(in) :: bits
      hex_to_real = transfer(bits, 0._RD)
   end function hex_to_real

   subroutine emit_xr(label, rx, de, rs)
      character(*), intent(in) :: label
      type(ext_rt), intent(in) :: rx, rs
      integer, intent(in)      :: de
      write (iout, '(A,1X,A,1X,Z16.16,1X,I0,1X,I0,1X,Z16.16,1X,I0)') &
         'XR', trim(label), &
         transfer(fraction(rx), 0_INT64), exponent(rx), de, &
         transfer(fraction(rs), 0_INT64), exponent(rs)
   end subroutine emit_xr

   subroutine emit_xc(label, cx, de, cs)
      character(*), intent(in) :: label
      type(ext_ct), intent(in) :: cx, cs
      integer, intent(in)      :: de
      complex(RD)              :: fin, fout
      fin = fraction(cx)
      fout = fraction(cs)
      write (iout, '(A,1X,A,1X,Z16.16,1X,Z16.16,1X,I0,1X,I0,1X,Z16.16,1X,Z16.16,1X,I0)') &
         'XC', trim(label), &
         transfer(real(fin), 0_INT64), transfer(aimag(fin), 0_INT64), exponent(cx), de, &
         transfer(real(fout), 0_INT64), transfer(aimag(fout), 0_INT64), exponent(cs)
   end subroutine emit_xc

   type(ext_rt) function make_xr_exp(r, target_e) result(rx)
      real(RD), intent(in) :: r
      integer, intent(in)  :: target_e
      type(ext_rt)         :: base
      integer              :: e0, d1, d2
      base = ext_rt(r)
      e0 = exponent(base)
      ! Split the shift in two steps so no intermediate value is constant-folded
      ! and even target_e = I32_MIN from e0 >= 1 stays exact under wrapping.
      d1 = target_e / 2
      d2 = (target_e - d1) - e0
      rx = scale(scale(base, d1), d2)
   end function make_xr_exp

   type(ext_ct) function make_xc_exp(z, target_e) result(cx)
      complex(RD), intent(in) :: z
      integer, intent(in)     :: target_e
      type(ext_ct)            :: base
      integer                 :: e0, d1, d2
      base = ext_ct(z)
      e0 = exponent(base)
      d1 = target_e / 2
      d2 = (target_e - d1) - e0
      cx = scale(scale(base, d1), d2)
   end function make_xc_exp

   subroutine run_xr_cases()
      real(RD)     :: p0, n0, subn, pinf, ninf, qnan, qnan_neg
      type(ext_rt) :: rx
      integer      :: k
      integer, dimension(6), parameter :: wrap_shifts = &
         [0, 1, -1, 5, I32_MAX, I32_MIN]
      integer, dimension(5), parameter :: zero_shifts = &
         [0, 42, -42, I32_MAX, I32_MIN]
      character(16) :: lbl

      p0       = hex_to_real(int(Z'0000000000000000', INT64))
      n0       = hex_to_real(int(Z'8000000000000000', INT64))
      subn     = hex_to_real(int(Z'0000000000000001', INT64))
      pinf     = hex_to_real(int(Z'7FF0000000000000', INT64))
      ninf     = hex_to_real(int(Z'FFF0000000000000', INT64))
      qnan     = hex_to_real(int(Z'7FF8000000000000', INT64))
      qnan_neg = hex_to_real(int(Z'FFF8000000000001', INT64))

      ! Finite non-wrapping cases
      rx = ext_rt(1._RD)
      call emit_xr('finite_one_pos', rx, 10, scale(rx, 10))
      call emit_xr('finite_one_zero', rx, 0, scale(rx, 0))
      call emit_xr('finite_one_neg', rx, -10, scale(rx, -10))
      call emit_xr('finite_one_cancel', rx, -1, scale(rx, -1))
      rx = ext_rt(-1.5_RD)
      call emit_xr('finite_neg1p5', rx, -2000, scale(rx, -2000))
      rx = ext_rt(subn)
      call emit_xr('finite_subn_up', rx, 1074, scale(rx, 1074))
      call emit_xr('finite_subn_dn', rx, -5000, scale(rx, -5000))
      rx = ext_rt(1.e300_RD)
      call emit_xr('finite_large', rx, -1000, scale(rx, -1000))

      ! Zero fraction cases (f == +0.0 / -0.0 resets e to 0)
      do k = 1, size(zero_shifts)
         write (lbl, '(A,I0)') 'zero_pos_', k
         rx = ext_rt(p0)
         call emit_xr(lbl, rx, zero_shifts(k), scale(rx, zero_shifts(k)))
         write (lbl, '(A,I0)') 'zero_neg_', k
         rx = ext_rt(n0)
         call emit_xr(lbl, rx, zero_shifts(k), scale(rx, zero_shifts(k)))
      end do

      ! Boundary i32::MAX / i32::MIN and near-boundary wraps
      do k = 1, size(wrap_shifts)
         write (lbl, '(A,I0)') 'imax_', k
         rx = make_xr_exp(1.25_RD, I32_MAX)
         call emit_xr(lbl, rx, wrap_shifts(k), scale(rx, wrap_shifts(k)))

         write (lbl, '(A,I0)') 'imin_', k
         rx = make_xr_exp(-3.75_RD, I32_MIN)
         call emit_xr(lbl, rx, wrap_shifts(k), scale(rx, wrap_shifts(k)))
      end do

      rx = make_xr_exp(1._RD, I32_MAX - 5)
      call emit_xr('imax_m5_exact', rx, 5, scale(rx, 5))
      call emit_xr('imax_m5_wrap1', rx, 6, scale(rx, 6))
      call emit_xr('imax_m5_wrap5', rx, 10, scale(rx, 10))

      rx = make_xr_exp(1._RD, I32_MIN + 5)
      call emit_xr('imin_p5_exact', rx, -5, scale(rx, -5))
      call emit_xr('imin_p5_wrap1', rx, -6, scale(rx, -6))
      call emit_xr('imin_p5_wrap5', rx, -10, scale(rx, -10))

      rx = make_xr_exp(1.5_RD, 1000000000)
      call emit_xr('mid_pos_wrap', rx, 1500000000, scale(rx, 1500000000))
      rx = make_xr_exp(1.5_RD, -1000000000)
      call emit_xr('mid_neg_wrap', rx, -1500000000, scale(rx, -1500000000))

      ! Inf / NaN cases (gfortran EXPONENT(Inf/NaN) == i32::MAX)
      do k = 1, size(wrap_shifts)
         write (lbl, '(A,I0)') 'pinf_', k
         rx = ext_rt(pinf)
         call emit_xr(lbl, rx, wrap_shifts(k), scale(rx, wrap_shifts(k)))

         write (lbl, '(A,I0)') 'ninf_', k
         rx = ext_rt(ninf)
         call emit_xr(lbl, rx, wrap_shifts(k), scale(rx, wrap_shifts(k)))

         write (lbl, '(A,I0)') 'qnan_', k
         rx = ext_rt(qnan)
         call emit_xr(lbl, rx, wrap_shifts(k), scale(rx, wrap_shifts(k)))

         write (lbl, '(A,I0)') 'qnann_', k
         rx = ext_rt(qnan_neg)
         call emit_xr(lbl, rx, wrap_shifts(k), scale(rx, wrap_shifts(k)))
      end do
   end subroutine run_xr_cases

   subroutine run_xc_cases()
      real(RD)     :: p0, n0, subn, pinf, ninf, qnan, qnan_neg
      type(ext_ct) :: cx
      integer      :: k
      integer, dimension(6), parameter :: wrap_shifts = &
         [0, 1, -1, 5, I32_MAX, I32_MIN]
      integer, dimension(5), parameter :: zero_shifts = &
         [0, 42, -42, I32_MAX, I32_MIN]
      character(16) :: lbl

      p0       = hex_to_real(int(Z'0000000000000000', INT64))
      n0       = hex_to_real(int(Z'8000000000000000', INT64))
      subn     = hex_to_real(int(Z'0000000000000001', INT64))
      pinf     = hex_to_real(int(Z'7FF0000000000000', INT64))
      ninf     = hex_to_real(int(Z'FFF0000000000000', INT64))
      qnan     = hex_to_real(int(Z'7FF8000000000000', INT64))
      qnan_neg = hex_to_real(int(Z'FFF8000000000001', INT64))

      ! Finite non-wrapping cases
      cx = ext_ct(cmplx(1.5_RD, -2.25_RD, RD))
      call emit_xc('finite_c_pos', cx, 12, scale(cx, 12))
      call emit_xc('finite_c_zero', cx, 0, scale(cx, 0))
      call emit_xc('finite_c_neg', cx, -2000, scale(cx, -2000))
      cx = ext_ct(cmplx(0._RD, 3._RD, RD))
      call emit_xc('finite_imag_only', cx, -2, scale(cx, -2))
      cx = ext_ct(cmplx(-4._RD, n0, RD))
      call emit_xc('finite_real_n0', cx, 7, scale(cx, 7))
      cx = ext_ct(cmplx(subn, subn * 2._RD, RD))
      call emit_xc('finite_subn', cx, 1074, scale(cx, 1074))

      ! Zero fraction cases (f == (0, 0) resets e to 0)
      do k = 1, size(zero_shifts)
         write (lbl, '(A,I0)') 'zero_pp_', k
         cx = ext_ct(cmplx(p0, p0, RD))
         call emit_xc(lbl, cx, zero_shifts(k), scale(cx, zero_shifts(k)))
         write (lbl, '(A,I0)') 'zero_pn_', k
         cx = ext_ct(cmplx(p0, n0, RD))
         call emit_xc(lbl, cx, zero_shifts(k), scale(cx, zero_shifts(k)))
         write (lbl, '(A,I0)') 'zero_nn_', k
         cx = ext_ct(cmplx(n0, n0, RD))
         call emit_xc(lbl, cx, zero_shifts(k), scale(cx, zero_shifts(k)))
      end do

      ! Zero fraction with non-zero input exponent (via op_plus_cx_cx_ cancellation)
      cx = scale(ext_ct(cmplx(1._RD, -2._RD, RD)), 7) + &
           scale(ext_ct(cmplx(-1._RD, 2._RD, RD)), 7)
      do k = 1, size(zero_shifts)
         write (lbl, '(A,I0)') 'zero_nzm_', k
         call emit_xc(lbl, cx, zero_shifts(k), scale(cx, zero_shifts(k)))
      end do

      ! Boundary i32::MAX / i32::MIN and near-boundary wraps
      do k = 1, size(wrap_shifts)
         write (lbl, '(A,I0)') 'imax_', k
         cx = make_xc_exp(cmplx(1.25_RD, -0.5_RD, RD), I32_MAX)
         call emit_xc(lbl, cx, wrap_shifts(k), scale(cx, wrap_shifts(k)))

         write (lbl, '(A,I0)') 'imin_', k
         cx = make_xc_exp(cmplx(0._RD, -3.75_RD, RD), I32_MIN)
         call emit_xc(lbl, cx, wrap_shifts(k), scale(cx, wrap_shifts(k)))
      end do

      cx = make_xc_exp(cmplx(1._RD, 1._RD, RD), I32_MAX - 5)
      call emit_xc('imax_m5_exact', cx, 5, scale(cx, 5))
      call emit_xc('imax_m5_wrap1', cx, 6, scale(cx, 6))
      call emit_xc('imax_m5_wrap5', cx, 10, scale(cx, 10))

      cx = make_xc_exp(cmplx(1._RD, -1._RD, RD), I32_MIN + 5)
      call emit_xc('imin_p5_exact', cx, -5, scale(cx, -5))
      call emit_xc('imin_p5_wrap1', cx, -6, scale(cx, -6))
      call emit_xc('imin_p5_wrap5', cx, -10, scale(cx, -10))

      cx = make_xc_exp(cmplx(1.5_RD, 0.25_RD, RD), 1000000000)
      call emit_xc('mid_pos_wrap', cx, 1500000000, scale(cx, 1500000000))
      cx = make_xc_exp(cmplx(1.5_RD, 0.25_RD, RD), -1000000000)
      call emit_xc('mid_neg_wrap', cx, -1500000000, scale(cx, -1500000000))

      ! Inf / NaN cases (EXPONENT(Inf/NaN) == i32::MAX, incl. (qNaN, 0) & (0, qNaN))
      do k = 1, size(wrap_shifts)
         write (lbl, '(A,I0)') 'cpinf0_', k
         cx = ext_ct(cmplx(pinf, 0._RD, RD))
         call emit_xc(lbl, cx, wrap_shifts(k), scale(cx, wrap_shifts(k)))

         write (lbl, '(A,I0)') 'c0ninf_', k
         cx = ext_ct(cmplx(0._RD, ninf, RD))
         call emit_xc(lbl, cx, wrap_shifts(k), scale(cx, wrap_shifts(k)))

         write (lbl, '(A,I0)') 'cpninf_', k
         cx = ext_ct(cmplx(pinf, ninf, RD))
         call emit_xc(lbl, cx, wrap_shifts(k), scale(cx, wrap_shifts(k)))

         write (lbl, '(A,I0)') 'c1pinf_', k
         cx = ext_ct(cmplx(1._RD, pinf, RD))
         call emit_xc(lbl, cx, wrap_shifts(k), scale(cx, wrap_shifts(k)))

         write (lbl, '(A,I0)') 'cqnan0_', k
         cx = ext_ct(cmplx(qnan, 0._RD, RD))
         call emit_xc(lbl, cx, wrap_shifts(k), scale(cx, wrap_shifts(k)))

         write (lbl, '(A,I0)') 'c0qnan_', k
         cx = ext_ct(cmplx(0._RD, qnan, RD))
         call emit_xc(lbl, cx, wrap_shifts(k), scale(cx, wrap_shifts(k)))

         write (lbl, '(A,I0)') 'cqnan2_', k
         cx = ext_ct(cmplx(qnan_neg, 1._RD, RD))
         call emit_xc(lbl, cx, wrap_shifts(k), scale(cx, wrap_shifts(k)))
      end do
   end subroutine run_xc_cases

end module gyre_scale_oracle_mod

program gyre_scale_oracle
   use gyre_scale_oracle_mod
   implicit none

   character(len=256) :: out_path, ver_path, ver_str
   integer :: nargs, iver, ios

   nargs = command_argument_count()
   if (nargs < 1) then
      write (*, '(A)') 'usage: gyre_scale_oracle <out.hex> [mesa_version_number]'
      stop 1
   end if
   call get_command_argument(1, out_path)
   ver_str = '26.4.1'
   if (nargs >= 2) then
      call get_command_argument(2, ver_path)
      open (newunit=iver, file=trim(ver_path), status='old', action='read', iostat=ios)
      if (ios == 0) then
         read (iver, '(A)', iostat=ios) ver_str
         close (iver)
      end if
   end if

   open (unit=iout, file=trim(out_path), status='replace', action='write')
   write (iout, '(A,A,A)') '# MESA ', trim(ver_str), &
      ' GYRE scale_ oracle output (linked libgyre.a, Issue #1175)'
   write (iout, '(A)') &
      '# Columns XR: XR <label> <f_in_hex> <e_in> <de> <f_out_hex> <e_out>'
   write (iout, '(A)') &
      '# Columns XC: XC <label> <fre_in_hex> <fim_in_hex> <e_in> <de> <fre_out_hex> <fim_out_hex> <e_out>'

   call run_xr_cases()
   call run_xc_cases()

   close (iout)
   write (*, '(A,A)') 'wrote ', trim(out_path)
end program gyre_scale_oracle
