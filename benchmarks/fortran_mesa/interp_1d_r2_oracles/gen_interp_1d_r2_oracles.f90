! SPDX-License-Identifier: GPL-3.0-or-later
! -----------------------------------------------------------------------------
! Program: gen_interp_1d_r2_oracles
!
! Generates `mesa_26_4_1_interp_1d_r2_oracles.tsv` directly from compiled
! upstream Fortran MESA release 26.4.1 (`libinterp_1d.a` and dependencies)
! for Round-2-A `interp_1d` parity (#1588).
! -----------------------------------------------------------------------------

module interp1d_r2_support
   use, intrinsic :: iso_fortran_env, only: int32, int64
   use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_positive_inf, &
      ieee_negative_inf, ieee_quiet_nan
   use const_def, only: dp, sp
   use auto_diff, only: auto_diff_real_2var_order1
   implicit none
contains
   pure function hex64(x) result(s)
      real(dp), intent(in) :: x
      character(len=16) :: s
      write (s, '(Z16.16)') transfer(x, 0_int64)
   end function hex64

   pure function hex32(x) result(s)
      real(sp), intent(in) :: x
      character(len=8) :: s
      write (s, '(Z8.8)') transfer(x, 0_int32)
   end function hex32

   subroutine emit_row(u, rc, sec, cid, payload)
      integer, intent(in) :: u
      integer, intent(inout) :: rc
      character(len=*), intent(in) :: sec, cid, payload
      character(len=1) :: tab
      tab = achar(9)
      rc = rc + 1
      write (u, '(A,A,A,A,A)') trim(sec), tab, trim(cid), tab, trim(payload)
   end subroutine emit_row

   function itoa(v) result(s)
      integer, intent(in) :: v
      character(len=24) :: s
      write (s, '(I0)') v
   end function itoa

   function pack_hex64(a, n) result(buf)
      integer, intent(in) :: n
      real(dp), intent(in) :: a(n)
      character(len=32768) :: buf
      integer :: i, pos
      buf = ''
      pos = 1
      do i = 1, n
         if (i > 1) then
            buf(pos:pos) = ' '
            pos = pos + 1
         end if
         buf(pos:pos + 15) = hex64(a(i))
         pos = pos + 16
      end do
   end function pack_hex64

   function pack_hex32(a, n) result(buf)
      integer, intent(in) :: n
      real(sp), intent(in) :: a(n)
      character(len=32768) :: buf
      integer :: i, pos
      buf = ''
      pos = 1
      do i = 1, n
         if (i > 1) then
            buf(pos:pos) = ' '
            pos = pos + 1
         end if
         buf(pos:pos + 7) = hex32(a(i))
         pos = pos + 8
      end do
   end function pack_hex32

   function pack_ad(a, n) result(buf)
      integer, intent(in) :: n
      type(auto_diff_real_2var_order1), intent(in) :: a(n)
      character(len=32768) :: buf
      integer :: i, pos
      buf = ''
      pos = 1
      do i = 1, n
         if (i > 1) then
            buf(pos:pos) = ' '
            pos = pos + 1
         end if
         buf(pos:pos + 15) = hex64(a(i)%val)
         buf(pos + 16:pos + 16) = ' '
         buf(pos + 17:pos + 32) = hex64(a(i)%d1val1)
         buf(pos + 33:pos + 33) = ' '
         buf(pos + 34:pos + 49) = hex64(a(i)%d1val2)
         pos = pos + 50
      end do
   end function pack_ad

   pure type(auto_diff_real_2var_order1) function mk_ad(v, d1, d2)
      real(dp), intent(in) :: v, d1, d2
      mk_ad%val = v
      mk_ad%d1val1 = d1
      mk_ad%d1val2 = d2
   end function mk_ad

   subroutine fill_nonuniform_x_dp(nx, asc, x)
      integer, intent(in) :: nx
      logical, intent(in) :: asc
      real(dp), intent(out) :: x(nx)
      integer :: i
      real(dp) :: v
      do i = 1, nx
         v = 0.17_dp * dble(i - 1) + 0.031_dp * dble(mod(i * i, 5)) + &
             0.007_dp * dble(i) * dble(i)
         if (asc) then
            x(i) = v - 0.5_dp
         else
            x(i) = -(v - 0.5_dp)
         end if
      end do
   end subroutine fill_nonuniform_x_dp

   subroutine fill_nonuniform_x_sg(nx, asc, x)
      integer, intent(in) :: nx
      logical, intent(in) :: asc
      real(sp), intent(out) :: x(nx)
      integer :: i
      real(sp) :: v
      do i = 1, nx
         v = 0.17_sp * real(i - 1, sp) + 0.031_sp * real(mod(i * i, 5), sp) + &
             0.007_sp * real(i, sp) * real(i, sp)
         if (asc) then
            x(i) = v - 0.5_sp
         else
            x(i) = -(v - 0.5_sp)
         end if
      end do
   end subroutine fill_nonuniform_x_sg

   subroutine fill_y_dp(nx, pat, y)
      integer, intent(in) :: nx, pat
      real(dp), intent(out) :: y(nx)
      integer :: i
      real(dp) :: t
      do i = 1, nx
         t = dble(i) * 0.43_dp
         select case (pat)
         case (1) ! smooth oscillatory + trend
            y(i) = sin(1.7_dp * t) + 0.25_dp * t - 0.4_dp
         case (2) ! steep / sign-alternating + zero plateau
            if (i == 2 .or. i == 3) then
               y(i) = 0.0_dp
            else
               y(i) = ((-1.0_dp)**i) * (1.2_dp + 0.35_dp * dble(i)**2)
            end if
         case (3) ! monotonic increasing exponential-like
            y(i) = exp(0.25_dp * dble(i - 1)) - 1.5_dp
         case default ! stellar-scale values
            y(i) = 1.0e28_dp * (1.0_dp + 0.3_dp * cos(0.9_dp * t))
         end select
      end do
   end subroutine fill_y_dp

   subroutine fill_y_sg(nx, pat, y)
      integer, intent(in) :: nx, pat
      real(sp), intent(out) :: y(nx)
      integer :: i
      real(sp) :: t
      do i = 1, nx
         t = real(i, sp) * 0.43_sp
         select case (pat)
         case (1)
            y(i) = sin(1.7_sp * t) + 0.25_sp * t - 0.4_sp
         case (2)
            if (i == 2 .or. i == 3) then
               y(i) = 0.0_sp
            else
               y(i) = ((-1.0_sp)**i) * (1.2_sp + 0.35_sp * real(i, sp)**2)
            end if
         case (3)
            y(i) = exp(0.25_sp * real(i - 1, sp)) - 1.5_sp
         case default
            y(i) = 1.0e14_sp * (1.0_sp + 0.3_sp * cos(0.9_sp * t))
         end select
      end do
   end subroutine fill_y_sg
end module interp1d_r2_support


module interp1d_r2_misc_lp
   use const_def, only: dp, sp
   use auto_diff, only: auto_diff_real_2var_order1
   use interp_1d_misc
   use interp_1d_misc_sg
   use interp_1d_lib, only: interp_weights_lp3, interp_weights_lp4
   use interp1d_r2_support
   implicit none
contains
   subroutine run_limiters_and_weights(u, rc)
      integer, intent(in) :: u
      integer, intent(inout) :: rc
      real(dp) :: g_dp(12), r_dp, c1, c2, c3, c4, nan_p_dp, nan_n_dp
      real(dp) :: a_dp(8), b_dp(8), c_dp(8), d_dp(8), z_dp(8)
      real(sp) :: g_sg(12), r_sg, nan_p_sg, nan_n_sg
      real(sp) :: a_sg(8), b_sg(8), c_sg(8), d_sg(8), z_sg(8)
      type(auto_diff_real_2var_order1) :: g_ad(12), r_ad
      type(auto_diff_real_2var_order1) :: a_ad(8), b_ad(8), c_ad(8), d_ad(8), z_ad(8)
      integer :: i, j, k, cid

      ! Self check (endianness and +-Inf; +0.0/-0.0 are tested via g_dp/g_sg arrays)
      call emit_row(u, rc, 'SELF', 'f64', &
         hex64(1.0_dp)//' '//hex64(-2.5_dp)//' '// &
         hex64(ieee_value(0.0_dp, ieee_positive_inf))//' '//hex64(ieee_value(0.0_dp, ieee_negative_inf)))
      call emit_row(u, rc, 'SELF', 'f32', &
         hex32(1.0_sp)//' '//hex32(-2.5_sp)//' '// &
         hex32(ieee_value(0.0_sp, ieee_positive_inf))//' '//hex32(ieee_value(0.0_sp, ieee_negative_inf)))

      g_dp = [ 0.0_dp, -0.0_dp, 1.0e-310_dp, -1.0e-310_dp, tiny(1.0_dp), -tiny(1.0_dp), &
               1.0_dp, -1.0_dp, 2.75_dp, -3.5_dp, 1.0e140_dp, -1.0e140_dp ]
      g_sg = [ 0.0_sp, -0.0_sp, 1.0e-40_sp, -1.0e-40_sp, tiny(1.0_sp), -tiny(1.0_sp), &
               1.0_sp, -1.0_sp, 2.75_sp, -3.5_sp, 1.0e16_sp, -1.0e16_sp ]
      do i = 1, 12
         g_ad(i) = mk_ad(g_dp(i), 0.35_dp * dble(i) - 1.5_dp, -0.25_dp * dble(13 - i))
      end do

      cid = 0
      do i = 1, 12
         do j = 1, 12
            cid = cid + 1
            r_dp = minmod1(g_dp(i), g_dp(j))
            call emit_row(u, rc, 'LIM1_DP', 'minmod1_'//trim(itoa(cid)), &
               hex64(g_dp(i))//' '//hex64(g_dp(j))//' '//hex64(r_dp))
            r_sg = minmod1_sg(g_sg(i), g_sg(j))
            call emit_row(u, rc, 'LIM1_SG', 'minmod1_sg_'//trim(itoa(cid)), &
               hex32(g_sg(i))//' '//hex32(g_sg(j))//' '//hex32(r_sg))
            r_ad = minmod1_autodiff(g_ad(i), g_ad(j))
            call emit_row(u, rc, 'LIM1_AD', 'minmod1_ad_'//trim(itoa(cid)), &
               trim(pack_ad([g_ad(i), g_ad(j), r_ad], 3)))
         end do
      end do

      ! NaN propagation checks for minmod1 / minmod1_sg (positive and negative qNaN)
      nan_p_dp = transfer(int(Z'7FF8000000000000', int64), 0.0_dp)
      nan_n_dp = transfer(int(Z'FFF8000000000000', int64), 0.0_dp)
      nan_p_sg = transfer(int(Z'7FC00000', int32), 0.0_sp)
      nan_n_sg = transfer(int(Z'FFC00000', int32), 0.0_sp)
      cid = cid + 1
      call emit_row(u, rc, 'LIM1_DP', 'minmod1_'//trim(itoa(cid)), &
         hex64(nan_p_dp)//' '//hex64(1.5_dp)//' '//hex64(minmod1(nan_p_dp, 1.5_dp)))
      call emit_row(u, rc, 'LIM1_SG', 'minmod1_sg_'//trim(itoa(cid)), &
         hex32(nan_p_sg)//' '//hex32(1.5_sp)//' '//hex32(minmod1_sg(nan_p_sg, 1.5_sp)))
      cid = cid + 1
      call emit_row(u, rc, 'LIM1_DP', 'minmod1_'//trim(itoa(cid)), &
         hex64(nan_n_dp)//' '//hex64(-1.5_dp)//' '//hex64(minmod1(nan_n_dp, -1.5_dp)))
      call emit_row(u, rc, 'LIM1_SG', 'minmod1_sg_'//trim(itoa(cid)), &
         hex32(nan_n_sg)//' '//hex32(-1.5_sp)//' '//hex32(minmod1_sg(nan_n_sg, -1.5_sp)))
      cid = cid + 1
      call emit_row(u, rc, 'LIM1_DP', 'minmod1_'//trim(itoa(cid)), &
         hex64(1.5_dp)//' '//hex64(nan_p_dp)//' '//hex64(minmod1(1.5_dp, nan_p_dp)))
      call emit_row(u, rc, 'LIM1_SG', 'minmod1_sg_'//trim(itoa(cid)), &
         hex32(1.5_sp)//' '//hex32(nan_p_sg)//' '//hex32(minmod1_sg(1.5_sp, nan_p_sg)))

      cid = 0
      do i = 1, 12, 2
         do j = 1, 12, 3
            do k = 2, 12, 3
               cid = cid + 1
               r_dp = median1(g_dp(i), g_dp(j), g_dp(k))
               call emit_row(u, rc, 'LIM1_DP', 'median1_'//trim(itoa(cid)), &
                  hex64(g_dp(i))//' '//hex64(g_dp(j))//' '//hex64(g_dp(k))//' '//hex64(r_dp))
               r_sg = median1_sg(g_sg(i), g_sg(j), g_sg(k))
               call emit_row(u, rc, 'LIM1_SG', 'median1_sg_'//trim(itoa(cid)), &
                  hex32(g_sg(i))//' '//hex32(g_sg(j))//' '//hex32(g_sg(k))//' '//hex32(r_sg))
               r_ad = median1_autodiff(g_ad(i), g_ad(j), g_ad(k))
               call emit_row(u, rc, 'LIM1_AD', 'median1_ad_'//trim(itoa(cid)), &
                  trim(pack_ad([g_ad(i), g_ad(j), g_ad(k), r_ad], 4)))
            end do
         end do
      end do

      ! Vector limiters (minmod, minmod4, median)
      do i = 1, 8
         a_dp(i) = g_dp(i + 1)
         b_dp(i) = g_dp(13 - i)
         c_dp(i) = 0.5_dp * g_dp(mod(3 * i, 12) + 1)
         d_dp(i) = -0.75_dp * g_dp(mod(5 * i, 12) + 1)
         a_sg(i) = g_sg(i + 1)
         b_sg(i) = g_sg(13 - i)
         c_sg(i) = 0.5_sp * g_sg(mod(3 * i, 12) + 1)
         d_sg(i) = -0.75_sp * g_sg(mod(5 * i, 12) + 1)
         a_ad(i) = mk_ad(a_dp(i), 1.1_dp * dble(i), -0.4_dp)
         b_ad(i) = mk_ad(b_dp(i), -0.6_dp, 0.9_dp * dble(i))
         c_ad(i) = mk_ad(c_dp(i), 0.25_dp, 0.75_dp)
         d_ad(i) = mk_ad(d_dp(i), -1.2_dp, 0.3_dp)
      end do

      call minmod(z_dp, 8, a_dp, b_dp)
      call emit_row(u, rc, 'LIMV_DP', 'minmod_1', '8 '//trim(pack_hex64(a_dp, 8))//' '// &
         trim(pack_hex64(b_dp, 8))//' '//trim(pack_hex64(z_dp, 8)))
      call minmod_sg(z_sg, 8, a_sg, b_sg)
      call emit_row(u, rc, 'LIMV_SG', 'minmod_sg_1', '8 '//trim(pack_hex32(a_sg, 8))//' '// &
         trim(pack_hex32(b_sg, 8))//' '//trim(pack_hex32(z_sg, 8)))
      call minmod_autodiff(z_ad, 8, a_ad, b_ad)
      call emit_row(u, rc, 'LIMV_AD', 'minmod_ad_1', '8 '//trim(pack_ad(a_ad, 8))//' '// &
         trim(pack_ad(b_ad, 8))//' '//trim(pack_ad(z_ad, 8)))

      call minmod4(z_dp, 8, a_dp, b_dp, c_dp, d_dp)
      call emit_row(u, rc, 'LIMV_DP', 'minmod4_1', '8 '//trim(pack_hex64(a_dp, 8))//' '// &
         trim(pack_hex64(b_dp, 8))//' '//trim(pack_hex64(c_dp, 8))//' '//trim(pack_hex64(d_dp, 8))//' '// &
         trim(pack_hex64(z_dp, 8)))
      call minmod4_sg(z_sg, 8, a_sg, b_sg, c_sg, d_sg)
      call emit_row(u, rc, 'LIMV_SG', 'minmod4_sg_1', '8 '//trim(pack_hex32(a_sg, 8))//' '// &
         trim(pack_hex32(b_sg, 8))//' '//trim(pack_hex32(c_sg, 8))//' '//trim(pack_hex32(d_sg, 8))//' '// &
         trim(pack_hex32(z_sg, 8)))
      call minmod4_autodiff(z_ad, 8, a_ad, b_ad, c_ad, d_ad)
      call emit_row(u, rc, 'LIMV_AD', 'minmod4_ad_1', '8 '//trim(pack_ad(a_ad, 8))//' '// &
         trim(pack_ad(b_ad, 8))//' '//trim(pack_ad(c_ad, 8))//' '//trim(pack_ad(d_ad, 8))//' '// &
         trim(pack_ad(z_ad, 8)))

      call median(z_dp, 8, a_dp, b_dp, c_dp)
      call emit_row(u, rc, 'LIMV_DP', 'median_1', '8 '//trim(pack_hex64(a_dp, 8))//' '// &
         trim(pack_hex64(b_dp, 8))//' '//trim(pack_hex64(c_dp, 8))//' '//trim(pack_hex64(z_dp, 8)))
      call median_sg(z_sg, 8, a_sg, b_sg, c_sg)
      call emit_row(u, rc, 'LIMV_SG', 'median_sg_1', '8 '//trim(pack_hex32(a_sg, 8))//' '// &
         trim(pack_hex32(b_sg, 8))//' '//trim(pack_hex32(c_sg, 8))//' '//trim(pack_hex32(z_sg, 8)))
      call median_autodiff(z_ad, 8, a_ad, b_ad, c_ad)
      call emit_row(u, rc, 'LIMV_AD', 'median_ad_1', '8 '//trim(pack_ad(a_ad, 8))//' '// &
         trim(pack_ad(b_ad, 8))//' '//trim(pack_ad(c_ad, 8))//' '//trim(pack_ad(z_ad, 8)))

      ! Lagrange polynomial weights
      do i = 1, 6
         select case (i)
         case (1)
            a_dp(1:5) = [ 0.3_dp, 0.0_dp, 0.5_dp, 1.0_dp, 2.0_dp ]
         case (2)
            a_dp(1:5) = [ -0.75_dp, -2.0_dp, -0.5_dp, 0.25_dp, 3.5_dp ]
         case (3)
            a_dp(1:5) = [ 0.5_dp, 0.0_dp, 0.5_dp, 1.0_dp, 1.5_dp ] ! exact knot
         case (4)
            a_dp(1:5) = [ 5.0_dp, 3.0_dp, 2.0_dp, 1.0_dp, 0.0_dp ] ! descending + exterior
         case (5)
            a_dp(1:5) = [ 1.0e12_dp + 0.1_dp, 1.0e12_dp, 1.0e12_dp + 0.3_dp, 1.0e12_dp + 0.9_dp, 1.0e12_dp + 2.7_dp ]
         case default
            a_dp(1:5) = [ 1.0e-12_dp, 0.0_dp, 1.0e-12_dp, 4.0e-12_dp, 9.0e-12_dp ]
         end select
         call interp_weights_lp3(a_dp(1), a_dp(2), a_dp(3), a_dp(4), c1, c2, c3)
         call emit_row(u, rc, 'LP3', trim(itoa(i)), trim(pack_hex64([a_dp(1:4), c1, c2, c3], 7)))
         call interp_weights_lp4(a_dp(1), a_dp(2), a_dp(3), a_dp(4), a_dp(5), c1, c2, c3, c4)
         call emit_row(u, rc, 'LP4', trim(itoa(i)), trim(pack_hex64([a_dp(1:5), c1, c2, c3, c4], 9)))
      end do
   end subroutine run_limiters_and_weights
end module interp1d_r2_misc_lp


module interp1d_r2_pm_mp
   use const_def, only: dp, sp
   use auto_diff, only: auto_diff_real_2var_order1
   use interp_1d_def, only: pm_work_size, mp_work_size, average, quartic, super_bee
   use interp_1d_pm, only: mk_pmcub, mk_pmcub4, mk_pmquad, mk_pmlinear, mk_pmcub_uniform
   use interp_1d_pm_sg, only: mk_pmcub_sg, mk_pmcub4_sg, mk_pmquad_sg, mk_pmlinear_sg, mk_pmcub_uniform_sg
   use interp_1d_pm_autodiff, only: mk_pmcub_autodiff, mk_pmcub4_ad => mk_pmcub4, &
      mk_pmquad_ad => mk_pmquad, mk_pmlinear_ad => mk_pmlinear, mk_pmcub_uniform_ad => mk_pmcub_uniform
   use interp_1d_mp, only: m3, m3_on_uniform_grid
   use interp_1d_mp_sg, only: m3_sg, m3_on_uniform_grid_sg
   use interp_1d_mp_autodiff, only: m3_autodiff, m3_on_uniform_grid_autodiff
   use interp_1d_lib, only: interp_pm, interp_pm_slopes_only, interp_pm_on_uniform_grid, interp_4pt_pm, &
      interp_pm_autodiff, interp_m3, interp_m3a, interp_m3b, interp_m3q, &
      interp_m3_on_uniform_grid, interp_m3a_on_uniform_grid, interp_m3b_on_uniform_grid, interp_m3q_on_uniform_grid, &
      interp_m3_autodiff, interp_m3a_autodiff, interp_m3b_autodiff, interp_m3q_autodiff, &
      interp_m3_on_uniform_grid_autodiff, interp_m3a_on_uniform_grid_autodiff, &
      interp_m3b_on_uniform_grid_autodiff, interp_m3q_on_uniform_grid_autodiff
   use interp_1d_lib_sg, only: interp_pm_sg, interp_pm_slopes_only_sg, interp_pm_on_uniform_grid_sg, interp_4pt_pm_sg, &
      interp_m3_sg, interp_m3a_sg, interp_m3b_sg, interp_m3q_sg, &
      interp_m3_on_uniform_grid_sg, interp_m3a_on_uniform_grid_sg, interp_m3b_on_uniform_grid_sg, interp_m3q_on_uniform_grid_sg
   use interp1d_r2_support
   implicit none
contains
   subroutine emit_build_dp(u, rc, rname, cid, nx, slope_only, which, nwork, is_unif, ierr, x, dx, y, f1)
      integer, intent(in) :: u, nx, which, nwork, ierr
      integer, intent(inout) :: rc
      character(len=*), intent(in) :: rname, cid
      logical, intent(in) :: slope_only, is_unif
      real(dp), intent(in) :: x(nx), dx, y(nx), f1(4*nx)
      character(len=32768) :: payload
      integer :: so_i, unif_i
      so_i = merge(1, 0, slope_only)
      unif_i = merge(1, 0, is_unif)
      payload = trim(rname)//' '//trim(itoa(nx))//' '//trim(itoa(so_i))//' '// &
                trim(itoa(which))//' '//trim(itoa(nwork))//' '//trim(itoa(unif_i))//' '// &
                trim(itoa(ierr))//' '
      if (is_unif) then
         payload = trim(payload)//' '//hex64(dx)//' '//trim(pack_hex64(y, nx))//' '//trim(pack_hex64(f1, 4*nx))
      else
         payload = trim(payload)//' '//trim(pack_hex64(x, nx))//' '//trim(pack_hex64(y, nx))//' '//trim(pack_hex64(f1, 4*nx))
      end if
      call emit_row(u, rc, 'BUILD_DP', cid, payload)
   end subroutine emit_build_dp

   subroutine emit_build_sg(u, rc, rname, cid, nx, slope_only, which, nwork, is_unif, ierr, x, dx, y, f1)
      integer, intent(in) :: u, nx, which, nwork, ierr
      integer, intent(inout) :: rc
      character(len=*), intent(in) :: rname, cid
      logical, intent(in) :: slope_only, is_unif
      real(sp), intent(in) :: x(nx), dx, y(nx), f1(4*nx)
      character(len=32768) :: payload
      integer :: so_i, unif_i
      so_i = merge(1, 0, slope_only)
      unif_i = merge(1, 0, is_unif)
      payload = trim(rname)//' '//trim(itoa(nx))//' '//trim(itoa(so_i))//' '// &
                trim(itoa(which))//' '//trim(itoa(nwork))//' '//trim(itoa(unif_i))//' '// &
                trim(itoa(ierr))
      if (is_unif) then
         payload = trim(payload)//' '//hex32(dx)//' '//trim(pack_hex32(y, nx))//' '//trim(pack_hex32(f1, 4*nx))
      else
         payload = trim(payload)//' '//trim(pack_hex32(x, nx))//' '//trim(pack_hex32(y, nx))//' '//trim(pack_hex32(f1, 4*nx))
      end if
      call emit_row(u, rc, 'BUILD_SG', cid, payload)
   end subroutine emit_build_sg

   subroutine emit_build_ad(u, rc, rname, cid, nx, slope_only, which, nwork, is_unif, ierr, x, dx, y, f1)
      integer, intent(in) :: u, nx, which, nwork, ierr
      integer, intent(inout) :: rc
      character(len=*), intent(in) :: rname, cid
      logical, intent(in) :: slope_only, is_unif
      type(auto_diff_real_2var_order1), intent(in) :: x(nx), dx, y(nx), f1(4*nx)
      character(len=32768) :: payload
      integer :: so_i, unif_i
      so_i = merge(1, 0, slope_only)
      unif_i = merge(1, 0, is_unif)
      payload = trim(rname)//' '//trim(itoa(nx))//' '//trim(itoa(so_i))//' '// &
                trim(itoa(which))//' '//trim(itoa(nwork))//' '//trim(itoa(unif_i))//' '// &
                trim(itoa(ierr))
      if (is_unif) then
         payload = trim(payload)//' '//trim(pack_ad([dx], 1))//' '//trim(pack_ad(y, nx))//' '//trim(pack_ad(f1, 4*nx))
      else
         payload = trim(payload)//' '//trim(pack_ad(x, nx))//' '//trim(pack_ad(y, nx))//' '//trim(pack_ad(f1, 4*nx))
      end if
      call emit_row(u, rc, 'BUILD_AD', cid, payload)
   end subroutine emit_build_ad

   subroutine prep_f1_dp(nx, y, f1_buf, f1)
      integer, intent(in) :: nx
      real(dp), intent(in) :: y(nx)
      real(dp), target, intent(out) :: f1_buf(4*nx)
      real(dp), pointer, intent(out) :: f1(:)
      integer :: k
      f1_buf = 0.0_dp
      do k = 1, nx
         f1_buf(4 * (k - 1) + 1) = y(k)
      end do
      f1 => f1_buf
   end subroutine prep_f1_dp

   subroutine prep_f1_sg(nx, y, f1_buf, f1)
      integer, intent(in) :: nx
      real(sp), intent(in) :: y(nx)
      real(sp), target, intent(out) :: f1_buf(4*nx)
      real(sp), pointer, intent(out) :: f1(:)
      integer :: k
      f1_buf = 0.0_sp
      do k = 1, nx
         f1_buf(4 * (k - 1) + 1) = y(k)
      end do
      f1 => f1_buf
   end subroutine prep_f1_sg

   subroutine prep_f1_ad(nx, y, f1_buf, f1)
      integer, intent(in) :: nx
      type(auto_diff_real_2var_order1), intent(in) :: y(nx)
      type(auto_diff_real_2var_order1), target, intent(out) :: f1_buf(4*nx)
      type(auto_diff_real_2var_order1), pointer, intent(out) :: f1(:)
      integer :: k
      do k = 1, 4 * nx
         f1_buf(k) = mk_ad(0.0_dp, 0.0_dp, 0.0_dp)
      end do
      do k = 1, nx
         f1_buf(4 * (k - 1) + 1) = y(k)
      end do
      f1 => f1_buf
   end subroutine prep_f1_ad

   subroutine run_pm_and_mp(u, rc)
      integer, intent(in) :: u
      integer, intent(inout) :: rc
      integer, parameter :: MAXN = 12
      real(dp) :: x_dp(MAXN), y_dp(MAXN), dx_dp, x4(4), y4(4), a3(3)
      real(dp), target :: f1_dp_b(4*MAXN), w_dp_b(14*MAXN)
      real(dp), pointer :: f1_dp(:), w_dp(:)
      real(sp) :: x_sg(MAXN), y_sg(MAXN), dx_sg, x4_sg(4), y4_sg(4), a3_sg(3)
      real(sp), target :: f1_sg_b(4*MAXN), w_sg_b(14*MAXN)
      real(sp), pointer :: f1_sg(:), w_sg(:)
      type(auto_diff_real_2var_order1) :: x_ad(MAXN), y_ad(MAXN), dx_ad
      type(auto_diff_real_2var_order1), target :: f1_ad_b(4*MAXN), w_ad_b(14*MAXN)
      type(auto_diff_real_2var_order1), pointer :: f1_ad(:), w_ad(:)
      integer :: nx, pat, asc_i, so_i, wh, ierr, cid, i, k, nwork
      logical :: asc, so
      integer, parameter :: nxs(6) = [1, 2, 3, 4, 5, 11]

      w_dp_b = 0.0_dp; w_dp => w_dp_b
      w_sg_b = 0.0_sp; w_sg => w_sg_b
      do i = 1, 14 * MAXN
         w_ad_b(i) = mk_ad(0.0_dp, 0.0_dp, 0.0_dp)
      end do
      w_ad => w_ad_b

      ! 1. Private PM builders (dp, sg, ad) across nx in {1,2,3,4,5,11}, asc/desc, slope_only T/F, pat in {1,2}
      cid = 0
      do i = 1, 6
         nx = nxs(i)
         do asc_i = 1, 2
            asc = (asc_i == 1)
            do pat = 1, 2
               call fill_nonuniform_x_dp(nx, asc, x_dp(1:nx))
               call fill_y_dp(nx, pat, y_dp(1:nx))
               call fill_nonuniform_x_sg(nx, asc, x_sg(1:nx))
               call fill_y_sg(nx, pat, y_sg(1:nx))
               do k = 1, nx
                  x_ad(k) = mk_ad(x_dp(k), 0.1_dp * dble(k), -0.05_dp)
                  y_ad(k) = mk_ad(y_dp(k), -0.3_dp * y_dp(k), 0.7_dp * dble(k))
               end do
               do so_i = 1, 2
                  so = (so_i == 2)
                  cid = cid + 1
                  ! mk_pmcub / _sg / _autodiff
                  call prep_f1_dp(nx, y_dp(1:nx), f1_dp_b(1:4*nx), f1_dp)
                  call mk_pmcub(x_dp(1:nx), nx, f1_dp, so, pm_work_size, w_dp, 'pmcub', ierr)
                  call emit_build_dp(u, rc, 'mk_pmcub', 'pm_'//trim(itoa(cid)), nx, so, 0, pm_work_size, &
                     .false., ierr, x_dp(1:nx), 0.0_dp, y_dp(1:nx), f1_dp)

                  call prep_f1_sg(nx, y_sg(1:nx), f1_sg_b(1:4*nx), f1_sg)
                  call mk_pmcub_sg(x_sg(1:nx), nx, f1_sg, so, pm_work_size, w_sg, 'pmcub_sg', ierr)
                  call emit_build_sg(u, rc, 'mk_pmcub_sg', 'pm_sg_'//trim(itoa(cid)), nx, so, 0, pm_work_size, &
                     .false., ierr, x_sg(1:nx), 0.0_sp, y_sg(1:nx), f1_sg)

                  call prep_f1_ad(nx, y_ad(1:nx), f1_ad_b(1:4*nx), f1_ad)
                  call mk_pmcub_autodiff(x_ad(1:nx), nx, f1_ad, so, pm_work_size, w_ad, 'pmcub_ad', ierr)
                  call emit_build_ad(u, rc, 'mk_pmcub_autodiff', 'pm_ad_'//trim(itoa(cid)), nx, so, 0, pm_work_size, &
                     .false., ierr, x_ad(1:nx), mk_ad(0.0_dp, 0.0_dp, 0.0_dp), y_ad(1:nx), f1_ad)

                  ! Direct mk_pmlinear / mk_pmquad / mk_pmcub4
                  if (nx == 2) then
                     call prep_f1_dp(2, y_dp(1:2), f1_dp_b(1:8), f1_dp)
                     call mk_pmlinear(x_dp(1:2), f1_dp, so, pm_work_size, w_dp, 'pml', ierr)
                     call emit_build_dp(u, rc, 'mk_pmlinear', 'pml_'//trim(itoa(cid)), 2, so, 0, pm_work_size, &
                        .false., ierr, x_dp(1:2), 0.0_dp, y_dp(1:2), f1_dp)
                     call prep_f1_sg(2, y_sg(1:2), f1_sg_b(1:8), f1_sg)
                     call mk_pmlinear_sg(x_sg(1:2), f1_sg, so, pm_work_size, w_sg, 'pml_sg', ierr)
                     call emit_build_sg(u, rc, 'mk_pmlinear_sg', 'pml_sg_'//trim(itoa(cid)), 2, so, 0, pm_work_size, &
                        .false., ierr, x_sg(1:2), 0.0_sp, y_sg(1:2), f1_sg)
                     call prep_f1_ad(2, y_ad(1:2), f1_ad_b(1:8), f1_ad)
                     call mk_pmlinear_ad(x_ad(1:2), f1_ad, so, pm_work_size, w_ad, 'pml_ad', ierr)
                     call emit_build_ad(u, rc, 'mk_pmlinear_ad', 'pml_ad_'//trim(itoa(cid)), 2, so, 0, pm_work_size, &
                        .false., ierr, x_ad(1:2), mk_ad(0.0_dp, 0.0_dp, 0.0_dp), y_ad(1:2), f1_ad)
                  else if (nx == 3) then
                     call prep_f1_dp(3, y_dp(1:3), f1_dp_b(1:12), f1_dp)
                     call mk_pmquad(x_dp(1:3), f1_dp, so, pm_work_size, w_dp, 'pmq', ierr)
                     call emit_build_dp(u, rc, 'mk_pmquad', 'pmq_'//trim(itoa(cid)), 3, so, 0, pm_work_size, &
                        .false., ierr, x_dp(1:3), 0.0_dp, y_dp(1:3), f1_dp)
                     call prep_f1_sg(3, y_sg(1:3), f1_sg_b(1:12), f1_sg)
                     call mk_pmquad_sg(x_sg(1:3), f1_sg, so, pm_work_size, w_sg, 'pmq_sg', ierr)
                     call emit_build_sg(u, rc, 'mk_pmquad_sg', 'pmq_sg_'//trim(itoa(cid)), 3, so, 0, pm_work_size, &
                        .false., ierr, x_sg(1:3), 0.0_sp, y_sg(1:3), f1_sg)
                     call prep_f1_ad(3, y_ad(1:3), f1_ad_b(1:12), f1_ad)
                     call mk_pmquad_ad(x_ad(1:3), f1_ad, so, pm_work_size, w_ad, 'pmq_ad', ierr)
                     call emit_build_ad(u, rc, 'mk_pmquad_ad', 'pmq_ad_'//trim(itoa(cid)), 3, so, 0, pm_work_size, &
                        .false., ierr, x_ad(1:3), mk_ad(0.0_dp, 0.0_dp, 0.0_dp), y_ad(1:3), f1_ad)
                  else if (nx == 4) then
                     call prep_f1_dp(4, y_dp(1:4), f1_dp_b(1:16), f1_dp)
                     call mk_pmcub4(x_dp(1:4), f1_dp, so, pm_work_size, w_dp, 'pmc4', ierr)
                     call emit_build_dp(u, rc, 'mk_pmcub4', 'pmc4_'//trim(itoa(cid)), 4, so, 0, pm_work_size, &
                        .false., ierr, x_dp(1:4), 0.0_dp, y_dp(1:4), f1_dp)
                     call prep_f1_sg(4, y_sg(1:4), f1_sg_b(1:16), f1_sg)
                     call mk_pmcub4_sg(x_sg(1:4), f1_sg, so, pm_work_size, w_sg, 'pmc4_sg', ierr)
                     call emit_build_sg(u, rc, 'mk_pmcub4_sg', 'pmc4_sg_'//trim(itoa(cid)), 4, so, 0, pm_work_size, &
                        .false., ierr, x_sg(1:4), 0.0_sp, y_sg(1:4), f1_sg)
                     call prep_f1_ad(4, y_ad(1:4), f1_ad_b(1:16), f1_ad)
                     call mk_pmcub4_ad(x_ad(1:4), f1_ad, so, pm_work_size, w_ad, 'pmc4_ad', ierr)
                     call emit_build_ad(u, rc, 'mk_pmcub4_ad', 'pmc4_ad_'//trim(itoa(cid)), 4, so, 0, pm_work_size, &
                        .false., ierr, x_ad(1:4), mk_ad(0.0_dp, 0.0_dp, 0.0_dp), y_ad(1:4), f1_ad)
                  end if

                  ! Uniform PM builders
                  dx_dp = merge(0.375_dp, -0.375_dp, asc)
                  dx_sg = merge(0.375_sp, -0.375_sp, asc)
                  dx_ad = mk_ad(dx_dp, 0.125_dp, -0.0625_dp)
                  call prep_f1_dp(nx, y_dp(1:nx), f1_dp_b(1:4*nx), f1_dp)
                  call mk_pmcub_uniform(dx_dp, nx, f1_dp, so, pm_work_size, w_dp, 'pmu', ierr)
                  call emit_build_dp(u, rc, 'mk_pmcub_uniform', 'pmu_'//trim(itoa(cid)), nx, so, 0, pm_work_size, &
                     .true., ierr, x_dp(1:nx), dx_dp, y_dp(1:nx), f1_dp)
                  call prep_f1_sg(nx, y_sg(1:nx), f1_sg_b(1:4*nx), f1_sg)
                  call mk_pmcub_uniform_sg(dx_sg, nx, f1_sg, so, pm_work_size, w_sg, 'pmu_sg', ierr)
                  call emit_build_sg(u, rc, 'mk_pmcub_uniform_sg', 'pmu_sg_'//trim(itoa(cid)), nx, so, 0, pm_work_size, &
                     .true., ierr, x_sg(1:nx), dx_sg, y_sg(1:nx), f1_sg)
                  call prep_f1_ad(nx, y_ad(1:nx), f1_ad_b(1:4*nx), f1_ad)
                  call mk_pmcub_uniform_ad(dx_ad, nx, f1_ad, so, pm_work_size, w_ad, 'pmu_ad', ierr)
                  call emit_build_ad(u, rc, 'mk_pmcub_uniform_ad', 'pmu_ad_'//trim(itoa(cid)), nx, so, 0, pm_work_size, &
                     .true., ierr, x_ad(1:nx), dx_ad, y_ad(1:nx), f1_ad)
               end do
            end do
         end do
      end do

      ! Error paths & public PM wrappers
      call fill_nonuniform_x_dp(5, .true., x_dp(1:5))
      x_dp(3) = x_dp(2) ! duplicate knot
      call fill_y_dp(5, 1, y_dp(1:5))
      call prep_f1_dp(5, y_dp(1:5), f1_dp_b(1:20), f1_dp)
      call interp_pm(x_dp(1:5), 5, f1_dp, pm_work_size, w_dp, 'pm_dup', ierr)
      call emit_build_dp(u, rc, 'interp_pm', 'pm_err_dup', 5, .false., 0, pm_work_size, &
         .false., ierr, x_dp(1:5), 0.0_dp, y_dp(1:5), f1_dp)

      call fill_nonuniform_x_dp(6, .false., x_dp(1:6))
      call fill_y_dp(6, 2, y_dp(1:6))
      call prep_f1_dp(6, y_dp(1:6), f1_dp_b(1:24), f1_dp)
      call interp_pm(x_dp(1:6), 6, f1_dp, pm_work_size, w_dp, 'pm_pub', ierr)
      call emit_build_dp(u, rc, 'interp_pm', 'pm_pub_1', 6, .false., 0, pm_work_size, &
         .false., ierr, x_dp(1:6), 0.0_dp, y_dp(1:6), f1_dp)
      call prep_f1_dp(6, y_dp(1:6), f1_dp_b(1:24), f1_dp)
      call interp_pm_slopes_only(x_dp(1:6), 6, f1_dp, pm_work_size, w_dp, 'pm_so', ierr)
      call emit_build_dp(u, rc, 'interp_pm_slopes_only', 'pm_so_1', 6, .true., 0, pm_work_size, &
         .false., ierr, x_dp(1:6), 0.0_dp, y_dp(1:6), f1_dp)
      call prep_f1_dp(6, y_dp(1:6), f1_dp_b(1:24), f1_dp)
      call interp_pm_on_uniform_grid(0.25_dp, 6, f1_dp, pm_work_size, w_dp, 'pm_u', ierr)
      call emit_build_dp(u, rc, 'interp_pm_on_uniform_grid', 'pm_u_1', 6, .false., 0, pm_work_size, &
         .true., ierr, x_dp(1:6), 0.25_dp, y_dp(1:6), f1_dp)
      ! nwork < 3 & dx == 0
      nwork = 2
      call prep_f1_dp(5, y_dp(1:5), f1_dp_b(1:20), f1_dp)
      call interp_pm(x_dp(1:5), 5, f1_dp, nwork, w_dp, 'pm_nw', ierr)
      call emit_build_dp(u, rc, 'interp_pm', 'pm_err_nw', 5, .false., 0, nwork, &
         .false., ierr, x_dp(1:5), 0.0_dp, y_dp(1:5), f1_dp)
      call prep_f1_dp(5, y_dp(1:5), f1_dp_b(1:20), f1_dp)
      call interp_pm_on_uniform_grid(0.0_dp, 5, f1_dp, pm_work_size, w_dp, 'pm_dx0', ierr)
      call emit_build_dp(u, rc, 'interp_pm_on_uniform_grid', 'pm_err_dx0', 5, .false., 0, pm_work_size, &
         .true., ierr, x_dp(1:5), 0.0_dp, y_dp(1:5), f1_dp)

      ! SG public PM wrappers
      call fill_nonuniform_x_sg(6, .false., x_sg(1:6))
      call fill_y_sg(6, 2, y_sg(1:6))
      call prep_f1_sg(6, y_sg(1:6), f1_sg_b(1:24), f1_sg)
      call interp_pm_sg(x_sg(1:6), 6, f1_sg, pm_work_size, w_sg, 'pm_pub_sg', ierr)
      call emit_build_sg(u, rc, 'interp_pm_sg', 'pm_pub_sg_1', 6, .false., 0, pm_work_size, &
         .false., ierr, x_sg(1:6), 0.0_sp, y_sg(1:6), f1_sg)
      call prep_f1_sg(6, y_sg(1:6), f1_sg_b(1:24), f1_sg)
      call interp_pm_slopes_only_sg(x_sg(1:6), 6, f1_sg, pm_work_size, w_sg, 'pm_so_sg', ierr)
      call emit_build_sg(u, rc, 'interp_pm_slopes_only_sg', 'pm_so_sg_1', 6, .true., 0, pm_work_size, &
         .false., ierr, x_sg(1:6), 0.0_sp, y_sg(1:6), f1_sg)
      call prep_f1_sg(6, y_sg(1:6), f1_sg_b(1:24), f1_sg)
      call interp_pm_on_uniform_grid_sg(0.25_sp, 6, f1_sg, pm_work_size, w_sg, 'pm_u_sg', ierr)
      call emit_build_sg(u, rc, 'interp_pm_on_uniform_grid_sg', 'pm_u_sg_1', 6, .false., 0, pm_work_size, &
         .true., ierr, x_sg(1:6), 0.25_sp, y_sg(1:6), f1_sg)

      ! AD public interp_pm_autodiff
      do k = 1, 6
         x_ad(k) = mk_ad(dble(k) * 0.4_dp, 0.1_dp, 0.2_dp)
         y_ad(k) = mk_ad(sin(dble(k)), 0.5_dp, -0.3_dp)
      end do
      call prep_f1_ad(6, y_ad(1:6), f1_ad_b(1:24), f1_ad)
      call interp_pm_autodiff(x_ad(1:6), 6, f1_ad, pm_work_size, w_ad, 'pm_ad', ierr)
      call emit_build_ad(u, rc, 'interp_pm_autodiff', 'pm_ad_pub_1', 6, .false., 0, pm_work_size, &
         .false., ierr, x_ad(1:6), mk_ad(0.0_dp, 0.0_dp, 0.0_dp), y_ad(1:6), f1_ad)

      ! interp_4pt_pm & interp_4pt_pm_sg
      do i = 1, 4
         if (i == 1) then
            x4 = [0.0_dp, 0.4_dp, 1.3_dp, 2.9_dp]
            y4 = [1.0_dp, -2.0_dp, 3.5_dp, 0.5_dp]
         else if (i == 2) then
            x4 = [3.0_dp, 1.8_dp, 0.5_dp, -1.0_dp]
            y4 = [0.2_dp, 0.9_dp, 1.7_dp, 4.1_dp]
         else if (i == 3) then
            x4 = [-2.0_dp, -1.0_dp, 0.0_dp, 1.0_dp]
            y4 = [5.0_dp, 5.0_dp, 5.0_dp, 5.0_dp]
         else
            x4 = [0.0_dp, 1.0e-4_dp, 2.0e-4_dp, 5.0e-4_dp]
            y4 = [1.0e30_dp, 1.5e30_dp, 1.2e30_dp, 0.8e30_dp]
         end if
         call interp_4pt_pm(x4, y4, a3)
         call emit_row(u, rc, 'PT4_DP', trim(itoa(i)), trim(pack_hex64([x4, y4, a3], 11)))
         x4_sg = real(x4, sp)
         if (i == 4) then
            y4_sg = [1.0e14_sp, 1.5e14_sp, 1.2e14_sp, 0.8e14_sp]
         else
            y4_sg = real(y4, sp)
         end if
         call interp_4pt_pm_sg(x4_sg, y4_sg, a3_sg)
         call emit_row(u, rc, 'PT4_SG', trim(itoa(i)), trim(pack_hex32([x4_sg, y4_sg, a3_sg], 11)))
      end do

      ! 2. MP builders (m3, m3_on_uniform_grid, interp_m3{,a,b,q}{,_on_uniform_grid}) for dp, sg, ad
      cid = 0
      do i = 1, 6
         nx = nxs(i)
         do asc_i = 1, 2
            asc = (asc_i == 1)
            call fill_nonuniform_x_dp(nx, asc, x_dp(1:nx))
            call fill_y_dp(nx, mod(i, 2) + 1, y_dp(1:nx))
            call fill_nonuniform_x_sg(nx, asc, x_sg(1:nx))
            call fill_y_sg(nx, mod(i, 2) + 1, y_sg(1:nx))
            do k = 1, nx
               x_ad(k) = mk_ad(x_dp(k), 0.05_dp * dble(k), 0.1_dp)
               y_ad(k) = mk_ad(y_dp(k), 0.4_dp * y_dp(k), -0.2_dp * dble(k))
            end do
            dx_dp = merge(0.3125_dp, -0.3125_dp, asc)
            dx_sg = merge(0.3125_sp, -0.3125_sp, asc)
            dx_ad = mk_ad(dx_dp, 0.1_dp, -0.05_dp)
            do wh = 1, 3
               do so_i = 1, 2
                  so = (so_i == 2)
                  cid = cid + 1
                  call prep_f1_dp(nx, y_dp(1:nx), f1_dp_b(1:4*nx), f1_dp)
                  call m3(x_dp(1:nx), nx, f1_dp, wh, so, mp_work_size, w_dp, 'm3', ierr)
                  call emit_build_dp(u, rc, 'm3', 'm3_'//trim(itoa(cid)), nx, so, wh, mp_work_size, &
                     .false., ierr, x_dp(1:nx), 0.0_dp, y_dp(1:nx), f1_dp)

                  call prep_f1_sg(nx, y_sg(1:nx), f1_sg_b(1:4*nx), f1_sg)
                  call m3_sg(x_sg(1:nx), nx, f1_sg, wh, so, mp_work_size, w_sg, 'm3_sg', ierr)
                  call emit_build_sg(u, rc, 'm3_sg', 'm3_sg_'//trim(itoa(cid)), nx, so, wh, mp_work_size, &
                     .false., ierr, x_sg(1:nx), 0.0_sp, y_sg(1:nx), f1_sg)

                  call prep_f1_ad(nx, y_ad(1:nx), f1_ad_b(1:4*nx), f1_ad)
                  call m3_autodiff(x_ad(1:nx), nx, f1_ad, wh, so, mp_work_size, w_ad, 'm3_ad', ierr)
                  call emit_build_ad(u, rc, 'm3_autodiff', 'm3_ad_'//trim(itoa(cid)), nx, so, wh, mp_work_size, &
                     .false., ierr, x_ad(1:nx), mk_ad(0.0_dp, 0.0_dp, 0.0_dp), y_ad(1:nx), f1_ad)

                  call prep_f1_dp(nx, y_dp(1:nx), f1_dp_b(1:4*nx), f1_dp)
                  call m3_on_uniform_grid(dx_dp, nx, f1_dp, wh, so, mp_work_size, w_dp, 'm3u', ierr)
                  call emit_build_dp(u, rc, 'm3_on_uniform_grid', 'm3u_'//trim(itoa(cid)), nx, so, wh, mp_work_size, &
                     .true., ierr, x_dp(1:nx), dx_dp, y_dp(1:nx), f1_dp)

                  call prep_f1_sg(nx, y_sg(1:nx), f1_sg_b(1:4*nx), f1_sg)
                  call m3_on_uniform_grid_sg(dx_sg, nx, f1_sg, wh, so, mp_work_size, w_sg, 'm3u_sg', ierr)
                  call emit_build_sg(u, rc, 'm3_on_uniform_grid_sg', 'm3u_sg_'//trim(itoa(cid)), nx, so, wh, mp_work_size, &
                     .true., ierr, x_sg(1:nx), dx_sg, y_sg(1:nx), f1_sg)

                  call prep_f1_ad(nx, y_ad(1:nx), f1_ad_b(1:4*nx), f1_ad)
                  call m3_on_uniform_grid_autodiff(dx_ad, nx, f1_ad, wh, so, mp_work_size, w_ad, 'm3u_ad', ierr)
                  call emit_build_ad(u, rc, 'm3_on_uniform_grid_autodiff', 'm3u_ad_'//trim(itoa(cid)), nx, so, wh, &
                     mp_work_size, .true., ierr, x_ad(1:nx), dx_ad, y_ad(1:nx), f1_ad)
               end do
            end do
         end do
      end do

      ! Public MP wrappers (interp_m3{,a,b,q}{,_on_uniform_grid} across dp, sg, ad) + error paths
      nx = 8
      call fill_nonuniform_x_dp(nx, .true., x_dp(1:nx))
      call fill_y_dp(nx, 1, y_dp(1:nx))
      call fill_nonuniform_x_sg(nx, .true., x_sg(1:nx))
      call fill_y_sg(nx, 1, y_sg(1:nx))
      do k = 1, nx
         x_ad(k) = mk_ad(x_dp(k), 0.2_dp, -0.1_dp)
         y_ad(k) = mk_ad(y_dp(k), 0.7_dp, 0.3_dp)
      end do
      dx_dp = 0.25_dp; dx_sg = 0.25_sp; dx_ad = mk_ad(0.25_dp, 0.05_dp, -0.02_dp)

      call prep_f1_dp(nx, y_dp(1:nx), f1_dp_b(1:4*nx), f1_dp)
      call interp_m3(x_dp(1:nx), nx, f1_dp, quartic, mp_work_size, w_dp, 'im3', ierr)
      call emit_build_dp(u, rc, 'interp_m3', 'im3_1', nx, .false., quartic, mp_work_size, .false., ierr, &
         x_dp(1:nx), 0.0_dp, y_dp(1:nx), f1_dp)
      call prep_f1_dp(nx, y_dp(1:nx), f1_dp_b(1:4*nx), f1_dp)
      call interp_m3a(x_dp(1:nx), nx, f1_dp, mp_work_size, w_dp, 'im3a', ierr)
      call emit_build_dp(u, rc, 'interp_m3a', 'im3a_1', nx, .false., average, mp_work_size, .false., ierr, &
         x_dp(1:nx), 0.0_dp, y_dp(1:nx), f1_dp)
      call prep_f1_dp(nx, y_dp(1:nx), f1_dp_b(1:4*nx), f1_dp)
      call interp_m3b(x_dp(1:nx), nx, f1_dp, mp_work_size, w_dp, 'im3b', ierr)
      call emit_build_dp(u, rc, 'interp_m3b', 'im3b_1', nx, .false., super_bee, mp_work_size, .false., ierr, &
         x_dp(1:nx), 0.0_dp, y_dp(1:nx), f1_dp)
      call prep_f1_dp(nx, y_dp(1:nx), f1_dp_b(1:4*nx), f1_dp)
      call interp_m3q(x_dp(1:nx), nx, f1_dp, mp_work_size, w_dp, 'im3q', ierr)
      call emit_build_dp(u, rc, 'interp_m3q', 'im3q_1', nx, .false., quartic, mp_work_size, .false., ierr, &
         x_dp(1:nx), 0.0_dp, y_dp(1:nx), f1_dp)

      call prep_f1_dp(nx, y_dp(1:nx), f1_dp_b(1:4*nx), f1_dp)
      call interp_m3_on_uniform_grid(dx_dp, nx, f1_dp, average, mp_work_size, w_dp, 'im3u', ierr)
      call emit_build_dp(u, rc, 'interp_m3_on_uniform_grid', 'im3u_1', nx, .false., average, mp_work_size, .true., ierr, &
         x_dp(1:nx), dx_dp, y_dp(1:nx), f1_dp)
      call prep_f1_dp(nx, y_dp(1:nx), f1_dp_b(1:4*nx), f1_dp)
      call interp_m3a_on_uniform_grid(dx_dp, nx, f1_dp, mp_work_size, w_dp, 'im3au', ierr)
      call emit_build_dp(u, rc, 'interp_m3a_on_uniform_grid', 'im3au_1', nx, .false., average, mp_work_size, .true., ierr, &
         x_dp(1:nx), dx_dp, y_dp(1:nx), f1_dp)
      call prep_f1_dp(nx, y_dp(1:nx), f1_dp_b(1:4*nx), f1_dp)
      call interp_m3b_on_uniform_grid(dx_dp, nx, f1_dp, mp_work_size, w_dp, 'im3bu', ierr)
      call emit_build_dp(u, rc, 'interp_m3b_on_uniform_grid', 'im3bu_1', nx, .false., super_bee, mp_work_size, .true., &
         ierr, x_dp(1:nx), dx_dp, y_dp(1:nx), f1_dp)
      call prep_f1_dp(nx, y_dp(1:nx), f1_dp_b(1:4*nx), f1_dp)
      call interp_m3q_on_uniform_grid(dx_dp, nx, f1_dp, mp_work_size, w_dp, 'im3qu', ierr)
      call emit_build_dp(u, rc, 'interp_m3q_on_uniform_grid', 'im3qu_1', nx, .false., quartic, mp_work_size, .true., ierr, &
         x_dp(1:nx), dx_dp, y_dp(1:nx), f1_dp)

      ! SG public MP wrappers
      call prep_f1_sg(nx, y_sg(1:nx), f1_sg_b(1:4*nx), f1_sg)
      call interp_m3_sg(x_sg(1:nx), nx, f1_sg, super_bee, mp_work_size, w_sg, 'im3_sg', ierr)
      call emit_build_sg(u, rc, 'interp_m3_sg', 'im3_sg_1', nx, .false., super_bee, mp_work_size, .false., ierr, &
         x_sg(1:nx), 0.0_sp, y_sg(1:nx), f1_sg)
      call prep_f1_sg(nx, y_sg(1:nx), f1_sg_b(1:4*nx), f1_sg)
      call interp_m3a_sg(x_sg(1:nx), nx, f1_sg, mp_work_size, w_sg, 'im3a_sg', ierr)
      call emit_build_sg(u, rc, 'interp_m3a_sg', 'im3a_sg_1', nx, .false., average, mp_work_size, .false., ierr, &
         x_sg(1:nx), 0.0_sp, y_sg(1:nx), f1_sg)
      call prep_f1_sg(nx, y_sg(1:nx), f1_sg_b(1:4*nx), f1_sg)
      call interp_m3b_sg(x_sg(1:nx), nx, f1_sg, mp_work_size, w_sg, 'im3b_sg', ierr)
      call emit_build_sg(u, rc, 'interp_m3b_sg', 'im3b_sg_1', nx, .false., super_bee, mp_work_size, .false., ierr, &
         x_sg(1:nx), 0.0_sp, y_sg(1:nx), f1_sg)
      call prep_f1_sg(nx, y_sg(1:nx), f1_sg_b(1:4*nx), f1_sg)
      call interp_m3q_sg(x_sg(1:nx), nx, f1_sg, mp_work_size, w_sg, 'im3q_sg', ierr)
      call emit_build_sg(u, rc, 'interp_m3q_sg', 'im3q_sg_1', nx, .false., quartic, mp_work_size, .false., ierr, &
         x_sg(1:nx), 0.0_sp, y_sg(1:nx), f1_sg)

      call prep_f1_sg(nx, y_sg(1:nx), f1_sg_b(1:4*nx), f1_sg)
      call interp_m3_on_uniform_grid_sg(dx_sg, nx, f1_sg, quartic, mp_work_size, w_sg, 'im3u_sg', ierr)
      call emit_build_sg(u, rc, 'interp_m3_on_uniform_grid_sg', 'im3u_sg_1', nx, .false., quartic, mp_work_size, .true., &
         ierr, x_sg(1:nx), dx_sg, y_sg(1:nx), f1_sg)
      call prep_f1_sg(nx, y_sg(1:nx), f1_sg_b(1:4*nx), f1_sg)
      call interp_m3a_on_uniform_grid_sg(dx_sg, nx, f1_sg, mp_work_size, w_sg, 'im3au_sg', ierr)
      call emit_build_sg(u, rc, 'interp_m3a_on_uniform_grid_sg', 'im3au_sg_1', nx, .false., average, mp_work_size, .true., &
         ierr, x_sg(1:nx), dx_sg, y_sg(1:nx), f1_sg)
      call prep_f1_sg(nx, y_sg(1:nx), f1_sg_b(1:4*nx), f1_sg)
      call interp_m3b_on_uniform_grid_sg(dx_sg, nx, f1_sg, mp_work_size, w_sg, 'im3bu_sg', ierr)
      call emit_build_sg(u, rc, 'interp_m3b_on_uniform_grid_sg', 'im3bu_sg_1', nx, .false., super_bee, mp_work_size, .true., &
         ierr, x_sg(1:nx), dx_sg, y_sg(1:nx), f1_sg)
      call prep_f1_sg(nx, y_sg(1:nx), f1_sg_b(1:4*nx), f1_sg)
      call interp_m3q_on_uniform_grid_sg(dx_sg, nx, f1_sg, mp_work_size, w_sg, 'im3qu_sg', ierr)
      call emit_build_sg(u, rc, 'interp_m3q_on_uniform_grid_sg', 'im3qu_sg_1', nx, .false., quartic, mp_work_size, .true., &
         ierr, x_sg(1:nx), dx_sg, y_sg(1:nx), f1_sg)

      ! AD public MP wrappers
      call prep_f1_ad(nx, y_ad(1:nx), f1_ad_b(1:4*nx), f1_ad)
      call interp_m3_autodiff(x_ad(1:nx), nx, f1_ad, quartic, mp_work_size, w_ad, 'im3_ad', ierr)
      call emit_build_ad(u, rc, 'interp_m3_autodiff', 'im3_ad_1', nx, .false., quartic, mp_work_size, .false., ierr, &
         x_ad(1:nx), mk_ad(0.0_dp, 0.0_dp, 0.0_dp), y_ad(1:nx), f1_ad)
      call prep_f1_ad(nx, y_ad(1:nx), f1_ad_b(1:4*nx), f1_ad)
      call interp_m3a_autodiff(x_ad(1:nx), nx, f1_ad, mp_work_size, w_ad, 'im3a_ad', ierr)
      call emit_build_ad(u, rc, 'interp_m3a_autodiff', 'im3a_ad_1', nx, .false., average, mp_work_size, .false., ierr, &
         x_ad(1:nx), mk_ad(0.0_dp, 0.0_dp, 0.0_dp), y_ad(1:nx), f1_ad)
      call prep_f1_ad(nx, y_ad(1:nx), f1_ad_b(1:4*nx), f1_ad)
      call interp_m3b_autodiff(x_ad(1:nx), nx, f1_ad, mp_work_size, w_ad, 'im3b_ad', ierr)
      call emit_build_ad(u, rc, 'interp_m3b_autodiff', 'im3b_ad_1', nx, .false., super_bee, mp_work_size, .false., ierr, &
         x_ad(1:nx), mk_ad(0.0_dp, 0.0_dp, 0.0_dp), y_ad(1:nx), f1_ad)
      call prep_f1_ad(nx, y_ad(1:nx), f1_ad_b(1:4*nx), f1_ad)
      call interp_m3q_autodiff(x_ad(1:nx), nx, f1_ad, mp_work_size, w_ad, 'im3q_ad', ierr)
      call emit_build_ad(u, rc, 'interp_m3q_autodiff', 'im3q_ad_1', nx, .false., quartic, mp_work_size, .false., ierr, &
         x_ad(1:nx), mk_ad(0.0_dp, 0.0_dp, 0.0_dp), y_ad(1:nx), f1_ad)

      call prep_f1_ad(nx, y_ad(1:nx), f1_ad_b(1:4*nx), f1_ad)
      call interp_m3_on_uniform_grid_autodiff(dx_ad, nx, f1_ad, super_bee, mp_work_size, w_ad, 'im3u_ad', ierr)
      call emit_build_ad(u, rc, 'interp_m3_on_uniform_grid_autodiff', 'im3u_ad_1', nx, .false., super_bee, &
         mp_work_size, .true., ierr, x_ad(1:nx), dx_ad, y_ad(1:nx), f1_ad)
      call prep_f1_ad(nx, y_ad(1:nx), f1_ad_b(1:4*nx), f1_ad)
      call interp_m3a_on_uniform_grid_autodiff(dx_ad, nx, f1_ad, mp_work_size, w_ad, 'im3au_ad', ierr)
      call emit_build_ad(u, rc, 'interp_m3a_on_uniform_grid_autodiff', 'im3au_ad_1', nx, .false., average, &
         mp_work_size, .true., ierr, x_ad(1:nx), dx_ad, y_ad(1:nx), f1_ad)
      call prep_f1_ad(nx, y_ad(1:nx), f1_ad_b(1:4*nx), f1_ad)
      call interp_m3b_on_uniform_grid_autodiff(dx_ad, nx, f1_ad, mp_work_size, w_ad, 'im3bu_ad', ierr)
      call emit_build_ad(u, rc, 'interp_m3b_on_uniform_grid_autodiff', 'im3bu_ad_1', nx, .false., super_bee, &
         mp_work_size, .true., ierr, x_ad(1:nx), dx_ad, y_ad(1:nx), f1_ad)
      call prep_f1_ad(nx, y_ad(1:nx), f1_ad_b(1:4*nx), f1_ad)
      call interp_m3q_on_uniform_grid_autodiff(dx_ad, nx, f1_ad, mp_work_size, w_ad, 'im3qu_ad', ierr)
      call emit_build_ad(u, rc, 'interp_m3q_on_uniform_grid_autodiff', 'im3qu_ad_1', nx, .false., quartic, &
         mp_work_size, .true., ierr, x_ad(1:nx), dx_ad, y_ad(1:nx), f1_ad)

      ! MP error cases: h(i)==0, nwork<14, dx==0
      x_dp(4) = x_dp(3)
      call prep_f1_dp(nx, y_dp(1:nx), f1_dp_b(1:4*nx), f1_dp)
      call interp_m3(x_dp(1:nx), nx, f1_dp, quartic, mp_work_size, w_dp, 'm3_dup', ierr)
      call emit_build_dp(u, rc, 'interp_m3', 'm3_err_dup', nx, .false., quartic, mp_work_size, .false., ierr, &
         x_dp(1:nx), 0.0_dp, y_dp(1:nx), f1_dp)
      call fill_nonuniform_x_dp(nx, .true., x_dp(1:nx))
      nwork = 13
      call prep_f1_dp(nx, y_dp(1:nx), f1_dp_b(1:4*nx), f1_dp)
      call interp_m3(x_dp(1:nx), nx, f1_dp, quartic, nwork, w_dp, 'm3_nw', ierr)
      call emit_build_dp(u, rc, 'interp_m3', 'm3_err_nw', nx, .false., quartic, nwork, .false., ierr, &
         x_dp(1:nx), 0.0_dp, y_dp(1:nx), f1_dp)
      call prep_f1_dp(nx, y_dp(1:nx), f1_dp_b(1:4*nx), f1_dp)
      call interp_m3_on_uniform_grid(0.0_dp, nx, f1_dp, quartic, mp_work_size, w_dp, 'm3_dx0', ierr)
      call emit_build_dp(u, rc, 'interp_m3_on_uniform_grid', 'm3_err_dx0', nx, .false., quartic, mp_work_size, &
         .true., ierr, x_dp(1:nx), 0.0_dp, y_dp(1:nx), f1_dp)
   end subroutine run_pm_and_mp
end module interp1d_r2_pm_mp


module interp1d_r2_eval_vec
   use const_def, only: dp, sp
   use auto_diff, only: auto_diff_real_2var_order1
   use interp_1d_def, only: pm_work_size, mp_work_size
   use interp_1d_misc, only: do_interp_values, do_interp_values_autodiff, do_interp_values_and_slopes, &
      do_interp2_values_and_slopes, do_interp3_values_and_slopes, do_interp6_values_and_slopes, do_integrate_values
   use interp_1d_misc_sg, only: do_interp_values_sg, do_interp_values_and_slopes_sg, do_integrate_values_sg
   use interp_1d_lib, only: interp_pm, interp_m3a, interp_m3b, interp_m3q, interp_values, interp_values_autodiff, &
      interp_value, interp_values_and_slopes, interp_value_and_slope, &
      interp2_values_and_slopes, interp2_value_and_slope, &
      interp3_values_and_slopes, interp3_value_and_slope, &
      interp6_values_and_slopes, interp6_value_and_slope, &
      integrate_values, interpolate_vector, interpolate_vector_autodiff, interpolate_vector_pm, &
      interp_4_to_1, interp_3_to_1, interp_3_to_2, interp_pm_autodiff, interp_m3a_autodiff, &
      interp_m3b_autodiff, interp_m3q_autodiff
   use interp_1d_lib_sg, only: interp_pm_sg, interp_m3a_sg, interp_m3b_sg, interp_m3q_sg, &
      interp_values_sg, interp_value_sg, interp_values_and_slopes_sg, interp_value_and_slope_sg, &
      integrate_values_sg, interpolate_vector_sg, interpolate_vector_pm_sg, &
      interp_4_to_1_sg, interp_3_to_1_sg, interp_3_to_2_sg
   use interp1d_r2_support
   implicit none
contains
   subroutine make_queries_dp(nx, x_tab, asc, nv, xq)
      integer, intent(in) :: nx, nv
      real(dp), intent(in) :: x_tab(nx)
      logical, intent(in) :: asc
      real(dp), intent(out) :: xq(nv)
      integer :: k
      real(dp) :: lo, hi, span, t
      if (nx == 1) then
         do k = 1, nv
            t = dble(k - 1) / dble(max(1, nv - 1)) - 0.5_dp
            xq(k) = x_tab(1) + merge(t, -t, asc)
         end do
         return
      end if
      lo = x_tab(1); hi = x_tab(nx)
      span = hi - lo
      do k = 1, nv
         t = -0.25_dp + 1.5_dp * dble(k - 1) / dble(max(1, nv - 1))
         xq(k) = lo + t * span
      end do
      if (nv >= 5) xq(3) = x_tab(min(nx, 3)) ! exact interior knot
   end subroutine make_queries_dp

   subroutine make_queries_sg(nx, x_tab, asc, nv, xq)
      integer, intent(in) :: nx, nv
      real(sp), intent(in) :: x_tab(nx)
      logical, intent(in) :: asc
      real(sp), intent(out) :: xq(nv)
      integer :: k
      real(sp) :: lo, hi, span, t
      if (nx == 1) then
         do k = 1, nv
            t = real(k - 1, sp) / real(max(1, nv - 1), sp) - 0.5_sp
            xq(k) = x_tab(1) + merge(t, -t, asc)
         end do
         return
      end if
      lo = x_tab(1); hi = x_tab(nx)
      span = hi - lo
      do k = 1, nv
         t = -0.25_sp + 1.5_sp * real(k - 1, sp) / real(max(1, nv - 1), sp)
         xq(k) = lo + t * span
      end do
      if (nv >= 5) xq(3) = x_tab(min(nx, 3))
   end subroutine make_queries_sg

   subroutine run_eval_and_intg(u, rc)
      integer, intent(in) :: u
      integer, intent(inout) :: rc
      integer, parameter :: MAXN = 10, MAXV = 9
      real(dp) :: x_dp(MAXN), y_dp(MAXN), xq_dp(MAXV), v_dp(MAXV), s_dp(MAXV), val_s, sl_s
      real(dp) :: v2(MAXV), s2(MAXV), v3(MAXV), s3(MAXV), v4(MAXV), s4(MAXV), v5(MAXV), s5(MAXV), v6(MAXV), s6(MAXV)
      real(dp), target :: f_dp(6, 4*MAXN), w_dp_b(14*MAXN)
      real(dp), pointer :: f1(:), f2(:), f3(:), f4(:), f5(:), f6(:), w_dp(:)
      real(sp) :: x_sg(MAXN), y_sg(MAXN), xq_sg(MAXV), v_sg(MAXV), s_sg(MAXV), val_sg, sl_sg
      real(sp), target :: f_sg_b(4*MAXN), w_sg_b(14*MAXN)
      real(sp), pointer :: f1_sg(:), w_sg(:)
      type(auto_diff_real_2var_order1) :: x_ad(MAXN), y_ad(MAXN), xq_ad(MAXV), v_ad(MAXV)
      type(auto_diff_real_2var_order1), target :: f_ad_b(4*MAXN), w_ad_b(14*MAXN)
      type(auto_diff_real_2var_order1), pointer :: f1_ad(:), w_ad(:)
      integer :: nx, nv, asc_i, i, j, k, ierr, cid
      logical :: asc
      character(len=32768) :: buf
      integer, parameter :: eval_nxs(3) = [1, 2, 7]

      w_dp_b = 0.0_dp; w_dp => w_dp_b
      w_sg_b = 0.0_sp; w_sg => w_sg_b
      do i = 1, 14 * MAXN
         w_ad_b(i) = mk_ad(0.0_dp, 0.0_dp, 0.0_dp)
      end do
      w_ad => w_ad_b

      cid = 0
      do i = 1, 3
         nx = eval_nxs(i)
         nv = merge(3, 8, nx == 1)
         do asc_i = 1, 2
            asc = (asc_i == 1)
            cid = cid + 1
            call fill_nonuniform_x_dp(nx, asc, x_dp(1:nx))
            call fill_nonuniform_x_sg(nx, asc, x_sg(1:nx))
            ! Build 6 distinct cubic tables for multi-table evaluators
            f_dp = 0.0_dp
            do j = 1, 6
               call fill_y_dp(nx, mod(j - 1, 3) + 1, y_dp(1:nx))
               do k = 1, nx
                  f_dp(j, 4*(k - 1) + 1) = y_dp(k) + 0.1_dp * dble(j)
               end do
               f1 => f_dp(j, 1:4*nx)
               call interp_m3q(x_dp(1:nx), nx, f1, mp_work_size, w_dp, 'ev_setup', ierr)
            end do
            f1 => f_dp(1, 1:4*nx); f2 => f_dp(2, 1:4*nx); f3 => f_dp(3, 1:4*nx)
            f4 => f_dp(4, 1:4*nx); f5 => f_dp(5, 1:4*nx); f6 => f_dp(6, 1:4*nx)
            call make_queries_dp(nx, x_dp(1:nx), asc, nv, xq_dp(1:nv))

            ! do_interp_values / interp_values / interp_value
            call do_interp_values(x_dp(1:nx), nx, f1, nv, xq_dp(1:nv), v_dp(1:nv), ierr)
            call emit_row(u, rc, 'EVAL_VAL_DP', 'do_iv_'//trim(itoa(cid)), &
               'do_interp_values '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
               trim(pack_hex64(x_dp(1:nx), nx))//' '//trim(pack_hex64(f1, 4*nx))//' '// &
               trim(pack_hex64(xq_dp(1:nv), nv))//' '//trim(pack_hex64(v_dp(1:nv), nv)))
            call interp_values(x_dp(1:nx), nx, f1, nv, xq_dp(1:nv), v_dp(1:nv), ierr)
            call emit_row(u, rc, 'EVAL_VAL_DP', 'iv_'//trim(itoa(cid)), &
               'interp_values '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
               trim(pack_hex64(x_dp(1:nx), nx))//' '//trim(pack_hex64(f1, 4*nx))//' '// &
               trim(pack_hex64(xq_dp(1:nv), nv))//' '//trim(pack_hex64(v_dp(1:nv), nv)))
            call interp_value(x_dp(1:nx), nx, f1, xq_dp(2), val_s, ierr)
            call emit_row(u, rc, 'EVAL_VAL_DP', 'iv1_'//trim(itoa(cid)), &
               'interp_value '//trim(itoa(nx))//' 1 '//trim(itoa(ierr))//' '// &
               trim(pack_hex64(x_dp(1:nx), nx))//' '//trim(pack_hex64(f1, 4*nx))//' '// &
               hex64(xq_dp(2))//' '//hex64(val_s))

            ! do_interp_values_and_slopes / interp_values_and_slopes / interp_value_and_slope
            call do_interp_values_and_slopes(x_dp(1:nx), nx, f1, nv, xq_dp(1:nv), v_dp(1:nv), s_dp(1:nv), ierr)
            call emit_row(u, rc, 'EVAL_VS_DP', 'do_ivs_'//trim(itoa(cid)), &
               'do_interp_values_and_slopes '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
               trim(pack_hex64(x_dp(1:nx), nx))//' '//trim(pack_hex64(f1, 4*nx))//' '// &
               trim(pack_hex64(xq_dp(1:nv), nv))//' '//trim(pack_hex64(v_dp(1:nv), nv))//' '// &
               trim(pack_hex64(s_dp(1:nv), nv)))
            call interp_values_and_slopes(x_dp(1:nx), nx, f1, nv, xq_dp(1:nv), v_dp(1:nv), s_dp(1:nv), ierr)
            call emit_row(u, rc, 'EVAL_VS_DP', 'ivs_'//trim(itoa(cid)), &
               'interp_values_and_slopes '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
               trim(pack_hex64(x_dp(1:nx), nx))//' '//trim(pack_hex64(f1, 4*nx))//' '// &
               trim(pack_hex64(xq_dp(1:nv), nv))//' '//trim(pack_hex64(v_dp(1:nv), nv))//' '// &
               trim(pack_hex64(s_dp(1:nv), nv)))
            call interp_value_and_slope(x_dp(1:nx), nx, f1, xq_dp(2), val_s, sl_s, ierr)
            call emit_row(u, rc, 'EVAL_VS_DP', 'ivs1_'//trim(itoa(cid)), &
               'interp_value_and_slope '//trim(itoa(nx))//' 1 '//trim(itoa(ierr))//' '// &
               trim(pack_hex64(x_dp(1:nx), nx))//' '//trim(pack_hex64(f1, 4*nx))//' '// &
               hex64(xq_dp(2))//' '//hex64(val_s)//' '//hex64(sl_s))

            ! interp2 / do_interp2
            call do_interp2_values_and_slopes(x_dp(1:nx), nx, f1, f2, nv, xq_dp(1:nv), &
               v_dp(1:nv), s_dp(1:nv), v2(1:nv), s2(1:nv), ierr)
            buf = 'do_interp2_values_and_slopes 2 '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
                  trim(pack_hex64(x_dp(1:nx), nx))//' '//trim(pack_hex64(f1, 4*nx))//' '//trim(pack_hex64(f2, 4*nx))//' '// &
                  trim(pack_hex64(xq_dp(1:nv), nv))//' '//trim(pack_hex64(v_dp(1:nv), nv))//' '// &
                  trim(pack_hex64(s_dp(1:nv), nv))//' '//trim(pack_hex64(v2(1:nv), nv))//' '//trim(pack_hex64(s2(1:nv), nv))
            call emit_row(u, rc, 'EVAL_MULTI_DP', 'do_i2_'//trim(itoa(cid)), buf)
            call interp2_values_and_slopes(x_dp(1:nx), nx, f1, f2, nv, xq_dp(1:nv), &
               v_dp(1:nv), s_dp(1:nv), v2(1:nv), s2(1:nv), ierr)
            buf = 'interp2_values_and_slopes 2 '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
                  trim(pack_hex64(x_dp(1:nx), nx))//' '//trim(pack_hex64(f1, 4*nx))//' '//trim(pack_hex64(f2, 4*nx))//' '// &
                  trim(pack_hex64(xq_dp(1:nv), nv))//' '//trim(pack_hex64(v_dp(1:nv), nv))//' '// &
                  trim(pack_hex64(s_dp(1:nv), nv))//' '//trim(pack_hex64(v2(1:nv), nv))//' '//trim(pack_hex64(s2(1:nv), nv))
            call emit_row(u, rc, 'EVAL_MULTI_DP', 'i2_'//trim(itoa(cid)), buf)
            call interp2_value_and_slope(x_dp(1:nx), nx, f1, f2, xq_dp(2), v_dp(1), s_dp(1), v2(1), s2(1), ierr)
            buf = 'interp2_value_and_slope 2 '//trim(itoa(nx))//' 1 '//trim(itoa(ierr))//' '// &
                  trim(pack_hex64(x_dp(1:nx), nx))//' '//trim(pack_hex64(f1, 4*nx))//' '//trim(pack_hex64(f2, 4*nx))//' '// &
                  hex64(xq_dp(2))//' '//hex64(v_dp(1))//' '//hex64(s_dp(1))//' '//hex64(v2(1))//' '//hex64(s2(1))
            call emit_row(u, rc, 'EVAL_MULTI_DP', 'i2s_'//trim(itoa(cid)), buf)

            ! interp3 / do_interp3
            call do_interp3_values_and_slopes(x_dp(1:nx), nx, f1, f2, f3, nv, xq_dp(1:nv), &
               v_dp(1:nv), s_dp(1:nv), v2(1:nv), s2(1:nv), v3(1:nv), s3(1:nv), ierr)
            buf = 'do_interp3_values_and_slopes 3 '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
                  trim(pack_hex64(x_dp(1:nx), nx))//' '//trim(pack_hex64(f1, 4*nx))//' '//trim(pack_hex64(f2, 4*nx))//' '// &
                  trim(pack_hex64(f3, 4*nx))//' '//trim(pack_hex64(xq_dp(1:nv), nv))//' '// &
                  trim(pack_hex64(v_dp(1:nv), nv))//' '//trim(pack_hex64(s_dp(1:nv), nv))//' '// &
                  trim(pack_hex64(v2(1:nv), nv))//' '//trim(pack_hex64(s2(1:nv), nv))//' '// &
                  trim(pack_hex64(v3(1:nv), nv))//' '//trim(pack_hex64(s3(1:nv), nv))
            call emit_row(u, rc, 'EVAL_MULTI_DP', 'do_i3_'//trim(itoa(cid)), buf)
            call interp3_values_and_slopes(x_dp(1:nx), nx, f1, f2, f3, nv, xq_dp(1:nv), &
               v_dp(1:nv), s_dp(1:nv), v2(1:nv), s2(1:nv), v3(1:nv), s3(1:nv), ierr)
            buf = 'interp3_values_and_slopes 3 '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
                  trim(pack_hex64(x_dp(1:nx), nx))//' '//trim(pack_hex64(f1, 4*nx))//' '//trim(pack_hex64(f2, 4*nx))//' '// &
                  trim(pack_hex64(f3, 4*nx))//' '//trim(pack_hex64(xq_dp(1:nv), nv))//' '// &
                  trim(pack_hex64(v_dp(1:nv), nv))//' '//trim(pack_hex64(s_dp(1:nv), nv))//' '// &
                  trim(pack_hex64(v2(1:nv), nv))//' '//trim(pack_hex64(s2(1:nv), nv))//' '// &
                  trim(pack_hex64(v3(1:nv), nv))//' '//trim(pack_hex64(s3(1:nv), nv))
            call emit_row(u, rc, 'EVAL_MULTI_DP', 'i3_'//trim(itoa(cid)), buf)
            call interp3_value_and_slope(x_dp(1:nx), nx, f1, f2, f3, xq_dp(2), &
               v_dp(1), s_dp(1), v2(1), s2(1), v3(1), s3(1), ierr)
            buf = 'interp3_value_and_slope 3 '//trim(itoa(nx))//' 1 '//trim(itoa(ierr))//' '// &
                  trim(pack_hex64(x_dp(1:nx), nx))//' '//trim(pack_hex64(f1, 4*nx))//' '//trim(pack_hex64(f2, 4*nx))//' '// &
                  trim(pack_hex64(f3, 4*nx))//' '//hex64(xq_dp(2))//' '//hex64(v_dp(1))//' '//hex64(s_dp(1))//' '// &
                  hex64(v2(1))//' '//hex64(s2(1))//' '//hex64(v3(1))//' '//hex64(s3(1))
            call emit_row(u, rc, 'EVAL_MULTI_DP', 'i3s_'//trim(itoa(cid)), buf)

            ! interp6 / do_interp6
            call do_interp6_values_and_slopes(x_dp(1:nx), nx, f1, f2, f3, f4, f5, f6, nv, xq_dp(1:nv), &
               v_dp(1:nv), s_dp(1:nv), v2(1:nv), s2(1:nv), v3(1:nv), s3(1:nv), &
               v4(1:nv), s4(1:nv), v5(1:nv), s5(1:nv), v6(1:nv), s6(1:nv), ierr)
            buf = 'do_interp6_values_and_slopes 6 '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
                  trim(pack_hex64(x_dp(1:nx), nx))//' '//trim(pack_hex64(f1, 4*nx))//' '//trim(pack_hex64(f2, 4*nx))//' '// &
                  trim(pack_hex64(f3, 4*nx))//' '//trim(pack_hex64(f4, 4*nx))//' '//trim(pack_hex64(f5, 4*nx))//' '// &
                  trim(pack_hex64(f6, 4*nx))//' '//trim(pack_hex64(xq_dp(1:nv), nv))//' '// &
                  trim(pack_hex64(v_dp(1:nv), nv))//' '//trim(pack_hex64(s_dp(1:nv), nv))//' '// &
                  trim(pack_hex64(v2(1:nv), nv))//' '//trim(pack_hex64(s2(1:nv), nv))//' '// &
                  trim(pack_hex64(v3(1:nv), nv))//' '//trim(pack_hex64(s3(1:nv), nv))//' '// &
                  trim(pack_hex64(v4(1:nv), nv))//' '//trim(pack_hex64(s4(1:nv), nv))//' '// &
                  trim(pack_hex64(v5(1:nv), nv))//' '//trim(pack_hex64(s5(1:nv), nv))//' '// &
                  trim(pack_hex64(v6(1:nv), nv))//' '//trim(pack_hex64(s6(1:nv), nv))
            call emit_row(u, rc, 'EVAL_MULTI_DP', 'do_i6_'//trim(itoa(cid)), buf)
            call interp6_values_and_slopes(x_dp(1:nx), nx, f1, f2, f3, f4, f5, f6, nv, xq_dp(1:nv), &
               v_dp(1:nv), s_dp(1:nv), v2(1:nv), s2(1:nv), v3(1:nv), s3(1:nv), &
               v4(1:nv), s4(1:nv), v5(1:nv), s5(1:nv), v6(1:nv), s6(1:nv), ierr)
            buf = 'interp6_values_and_slopes 6 '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
                  trim(pack_hex64(x_dp(1:nx), nx))//' '//trim(pack_hex64(f1, 4*nx))//' '//trim(pack_hex64(f2, 4*nx))//' '// &
                  trim(pack_hex64(f3, 4*nx))//' '//trim(pack_hex64(f4, 4*nx))//' '//trim(pack_hex64(f5, 4*nx))//' '// &
                  trim(pack_hex64(f6, 4*nx))//' '//trim(pack_hex64(xq_dp(1:nv), nv))//' '// &
                  trim(pack_hex64(v_dp(1:nv), nv))//' '//trim(pack_hex64(s_dp(1:nv), nv))//' '// &
                  trim(pack_hex64(v2(1:nv), nv))//' '//trim(pack_hex64(s2(1:nv), nv))//' '// &
                  trim(pack_hex64(v3(1:nv), nv))//' '//trim(pack_hex64(s3(1:nv), nv))//' '// &
                  trim(pack_hex64(v4(1:nv), nv))//' '//trim(pack_hex64(s4(1:nv), nv))//' '// &
                  trim(pack_hex64(v5(1:nv), nv))//' '//trim(pack_hex64(s5(1:nv), nv))//' '// &
                  trim(pack_hex64(v6(1:nv), nv))//' '//trim(pack_hex64(s6(1:nv), nv))
            call emit_row(u, rc, 'EVAL_MULTI_DP', 'i6_'//trim(itoa(cid)), buf)
            call interp6_value_and_slope(x_dp(1:nx), nx, f1, f2, f3, f4, f5, f6, xq_dp(2), &
               v_dp(1), s_dp(1), v2(1), s2(1), v3(1), s3(1), v4(1), s4(1), v5(1), s5(1), v6(1), s6(1), ierr)
            buf = 'interp6_value_and_slope 6 '//trim(itoa(nx))//' 1 '//trim(itoa(ierr))//' '// &
                  trim(pack_hex64(x_dp(1:nx), nx))//' '//trim(pack_hex64(f1, 4*nx))//' '//trim(pack_hex64(f2, 4*nx))//' '// &
                  trim(pack_hex64(f3, 4*nx))//' '//trim(pack_hex64(f4, 4*nx))//' '//trim(pack_hex64(f5, 4*nx))//' '// &
                  trim(pack_hex64(f6, 4*nx))//' '//hex64(xq_dp(2))//' '//hex64(v_dp(1))//' '//hex64(s_dp(1))//' '// &
                  hex64(v2(1))//' '//hex64(s2(1))//' '//hex64(v3(1))//' '//hex64(s3(1))//' '// &
                  hex64(v4(1))//' '//hex64(s4(1))//' '//hex64(v5(1))//' '//hex64(s5(1))//' '//hex64(v6(1))//' '//hex64(s6(1))
            call emit_row(u, rc, 'EVAL_MULTI_DP', 'i6s_'//trim(itoa(cid)), buf)

            ! SG evaluators
            call fill_y_sg(nx, 1, y_sg(1:nx))
            f_sg_b = 0.0_sp
            do k = 1, nx
               f_sg_b(4*(k - 1) + 1) = y_sg(k)
            end do
            f1_sg => f_sg_b(1:4*nx)
            call interp_m3q_sg(x_sg(1:nx), nx, f1_sg, mp_work_size, w_sg, 'ev_sg', ierr)
            call make_queries_sg(nx, x_sg(1:nx), asc, nv, xq_sg(1:nv))
            call do_interp_values_sg(x_sg(1:nx), nx, f1_sg, nv, xq_sg(1:nv), v_sg(1:nv), ierr)
            call emit_row(u, rc, 'EVAL_VAL_SG', 'do_iv_sg_'//trim(itoa(cid)), &
               'do_interp_values_sg '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
               trim(pack_hex32(x_sg(1:nx), nx))//' '//trim(pack_hex32(f1_sg, 4*nx))//' '// &
               trim(pack_hex32(xq_sg(1:nv), nv))//' '//trim(pack_hex32(v_sg(1:nv), nv)))
            call interp_values_sg(x_sg(1:nx), nx, f1_sg, nv, xq_sg(1:nv), v_sg(1:nv), ierr)
            call emit_row(u, rc, 'EVAL_VAL_SG', 'iv_sg_'//trim(itoa(cid)), &
               'interp_values_sg '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
               trim(pack_hex32(x_sg(1:nx), nx))//' '//trim(pack_hex32(f1_sg, 4*nx))//' '// &
               trim(pack_hex32(xq_sg(1:nv), nv))//' '//trim(pack_hex32(v_sg(1:nv), nv)))
            call interp_value_sg(x_sg(1:nx), nx, f1_sg, xq_sg(2), val_sg, ierr)
            call emit_row(u, rc, 'EVAL_VAL_SG', 'iv1_sg_'//trim(itoa(cid)), &
               'interp_value_sg '//trim(itoa(nx))//' 1 '//trim(itoa(ierr))//' '// &
               trim(pack_hex32(x_sg(1:nx), nx))//' '//trim(pack_hex32(f1_sg, 4*nx))//' '// &
               hex32(xq_sg(2))//' '//hex32(val_sg))

            ! Skip nx == 1 for do_interp_values_and_slopes_sg (#1364 missing guard)
            if (nx >= 2) then
               call do_interp_values_and_slopes_sg(x_sg(1:nx), nx, f1_sg, nv, xq_sg(1:nv), v_sg(1:nv), s_sg(1:nv), ierr)
               call emit_row(u, rc, 'EVAL_VS_SG', 'do_ivs_sg_'//trim(itoa(cid)), &
                  'do_interp_values_and_slopes_sg '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
                  trim(pack_hex32(x_sg(1:nx), nx))//' '//trim(pack_hex32(f1_sg, 4*nx))//' '// &
                  trim(pack_hex32(xq_sg(1:nv), nv))//' '//trim(pack_hex32(v_sg(1:nv), nv))//' '// &
                  trim(pack_hex32(s_sg(1:nv), nv)))
               call interp_values_and_slopes_sg(x_sg(1:nx), nx, f1_sg, nv, xq_sg(1:nv), v_sg(1:nv), s_sg(1:nv), ierr)
               call emit_row(u, rc, 'EVAL_VS_SG', 'ivs_sg_'//trim(itoa(cid)), &
                  'interp_values_and_slopes_sg '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
                  trim(pack_hex32(x_sg(1:nx), nx))//' '//trim(pack_hex32(f1_sg, 4*nx))//' '// &
                  trim(pack_hex32(xq_sg(1:nv), nv))//' '//trim(pack_hex32(v_sg(1:nv), nv))//' '// &
                  trim(pack_hex32(s_sg(1:nv), nv)))
               call interp_value_and_slope_sg(x_sg(1:nx), nx, f1_sg, xq_sg(2), val_sg, sl_sg, ierr)
               call emit_row(u, rc, 'EVAL_VS_SG', 'ivs1_sg_'//trim(itoa(cid)), &
                  'interp_value_and_slope_sg '//trim(itoa(nx))//' 1 '//trim(itoa(ierr))//' '// &
                  trim(pack_hex32(x_sg(1:nx), nx))//' '//trim(pack_hex32(f1_sg, 4*nx))//' '// &
                  hex32(xq_sg(2))//' '//hex32(val_sg)//' '//hex32(sl_sg))
            end if

            ! Autodiff evaluators: increasing only (#1365) or nx == 1
            if (asc) then
               do k = 1, 4 * nx
                  f_ad_b(k) = mk_ad(0.0_dp, 0.0_dp, 0.0_dp)
               end do
               do k = 1, nx
                  x_ad(k) = mk_ad(x_dp(k), 0.1_dp * dble(k), -0.05_dp)
                  f_ad_b(4*(k - 1) + 1) = mk_ad(f_dp(1, 4*(k - 1) + 1), 0.5_dp, -0.25_dp * dble(k))
               end do
               f1_ad => f_ad_b(1:4*nx)
               call interp_pm_autodiff(x_ad(1:nx), nx, f1_ad, pm_work_size, w_ad, 'ev_ad', ierr)
               do k = 1, nv
                  xq_ad(k) = mk_ad(xq_dp(k), 0.2_dp, 0.3_dp)
               end do
               call do_interp_values_autodiff(x_ad(1:nx), nx, f1_ad, nv, xq_ad(1:nv), v_ad(1:nv), ierr)
               call emit_row(u, rc, 'EVAL_VAL_AD', 'do_iv_ad_'//trim(itoa(cid)), &
                  'do_interp_values_autodiff '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
                  trim(pack_ad(x_ad(1:nx), nx))//' '//trim(pack_ad(f1_ad, 4*nx))//' '// &
                  trim(pack_ad(xq_ad(1:nv), nv))//' '//trim(pack_ad(v_ad(1:nv), nv)))
               call interp_values_autodiff(x_ad(1:nx), nx, f1_ad, nv, xq_ad(1:nv), v_ad(1:nv), ierr)
               call emit_row(u, rc, 'EVAL_VAL_AD', 'iv_ad_'//trim(itoa(cid)), &
                  'interp_values_autodiff '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
                  trim(pack_ad(x_ad(1:nx), nx))//' '//trim(pack_ad(f1_ad, 4*nx))//' '// &
                  trim(pack_ad(xq_ad(1:nv), nv))//' '//trim(pack_ad(v_ad(1:nv), nv)))
            end if
         end do
      end do

      ! Integrators: do_integrate_values / integrate_values / _sg (nx >= 2)
      cid = 0
      do i = 2, 3
         nx = eval_nxs(i)
         nv = 6
         do asc_i = 1, 2
            asc = (asc_i == 1)
            cid = cid + 1
            call fill_nonuniform_x_dp(nx, asc, x_dp(1:nx))
            call fill_y_dp(nx, 1, y_dp(1:nx))
            f_dp = 0.0_dp
            do k = 1, nx
               f_dp(1, 4*(k - 1) + 1) = y_dp(k)
            end do
            f1 => f_dp(1, 1:4*nx)
            call interp_m3q(x_dp(1:nx), nx, f1, mp_work_size, w_dp, 'intg', ierr)
            ! Inside range with repeated query (x1 == x2) and multi-interval jump
            do k = 1, nv
               xq_dp(k) = x_dp(1) + (x_dp(nx) - x_dp(1)) * dble(k - 1) / dble(nv - 1)
            end do
            xq_dp(3) = xq_dp(2)
            v_dp = 0.0_dp
            call do_integrate_values(x_dp(1:nx), nx, f1, nv, xq_dp(1:nv), v_dp(1:nv), ierr)
            call emit_row(u, rc, 'INTG_DP', 'do_intg_'//trim(itoa(cid)), &
               'do_integrate_values '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
               trim(pack_hex64(x_dp(1:nx), nx))//' '//trim(pack_hex64(f1, 4*nx))//' '// &
               trim(pack_hex64(xq_dp(1:nv), nv))//' '//trim(pack_hex64(v_dp(1:nv), nv)))
            v_dp = 0.0_dp
            call integrate_values(x_dp(1:nx), nx, f1, nv, xq_dp(1:nv), v_dp(1:nv), ierr)
            call emit_row(u, rc, 'INTG_DP', 'intg_'//trim(itoa(cid)), &
               'integrate_values '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
               trim(pack_hex64(x_dp(1:nx), nx))//' '//trim(pack_hex64(f1, 4*nx))//' '// &
               trim(pack_hex64(xq_dp(1:nv), nv))//' '//trim(pack_hex64(v_dp(1:nv), nv)))
            ! Out of range -> ierr = -1
            xq_dp(1) = x_dp(1) - merge(0.5_dp, -0.5_dp, asc)
            v_dp = 0.0_dp
            call integrate_values(x_dp(1:nx), nx, f1, nv, xq_dp(1:nv), v_dp(1:nv), ierr)
            call emit_row(u, rc, 'INTG_DP', 'intg_oob_'//trim(itoa(cid)), &
               'integrate_values '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
               trim(pack_hex64(x_dp(1:nx), nx))//' '//trim(pack_hex64(f1, 4*nx))//' '// &
               trim(pack_hex64(xq_dp(1:nv), nv))//' '//trim(pack_hex64(v_dp(1:nv), nv)))

            ! SG integrator
            call fill_nonuniform_x_sg(nx, asc, x_sg(1:nx))
            call fill_y_sg(nx, 1, y_sg(1:nx))
            f_sg_b = 0.0_sp
            do k = 1, nx
               f_sg_b(4*(k - 1) + 1) = y_sg(k)
            end do
            f1_sg => f_sg_b(1:4*nx)
            call interp_m3q_sg(x_sg(1:nx), nx, f1_sg, mp_work_size, w_sg, 'intg_sg', ierr)
            do k = 1, nv
               xq_sg(k) = x_sg(1) + (x_sg(nx) - x_sg(1)) * real(k - 1, sp) / real(nv - 1, sp)
            end do
            xq_sg(3) = xq_sg(2)
            v_sg = 0.0_sp
            call do_integrate_values_sg(x_sg(1:nx), nx, f1_sg, nv, xq_sg(1:nv), v_sg(1:nv), ierr)
            call emit_row(u, rc, 'INTG_SG', 'do_intg_sg_'//trim(itoa(cid)), &
               'do_integrate_values_sg '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
               trim(pack_hex32(x_sg(1:nx), nx))//' '//trim(pack_hex32(f1_sg, 4*nx))//' '// &
               trim(pack_hex32(xq_sg(1:nv), nv))//' '//trim(pack_hex32(v_sg(1:nv), nv)))
            v_sg = 0.0_sp
            call integrate_values_sg(x_sg(1:nx), nx, f1_sg, nv, xq_sg(1:nv), v_sg(1:nv), ierr)
            call emit_row(u, rc, 'INTG_SG', 'intg_sg_'//trim(itoa(cid)), &
               'integrate_values_sg '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
               trim(pack_hex32(x_sg(1:nx), nx))//' '//trim(pack_hex32(f1_sg, 4*nx))//' '// &
               trim(pack_hex32(xq_sg(1:nv), nv))//' '//trim(pack_hex32(v_sg(1:nv), nv)))
            xq_sg(nv) = x_sg(nx) + merge(0.5_sp, -0.5_sp, asc)
            v_sg = 0.0_sp
            call integrate_values_sg(x_sg(1:nx), nx, f1_sg, nv, xq_sg(1:nv), v_sg(1:nv), ierr)
            call emit_row(u, rc, 'INTG_SG', 'intg_sg_oob_'//trim(itoa(cid)), &
               'integrate_values_sg '//trim(itoa(nx))//' '//trim(itoa(nv))//' '//trim(itoa(ierr))//' '// &
               trim(pack_hex32(x_sg(1:nx), nx))//' '//trim(pack_hex32(f1_sg, 4*nx))//' '// &
               trim(pack_hex32(xq_sg(1:nv), nv))//' '//trim(pack_hex32(v_sg(1:nv), nv)))
         end do
      end do
   end subroutine run_eval_and_intg

   subroutine run_vectors_and_stencils(u, rc)
      integer, intent(in) :: u
      integer, intent(inout) :: rc
      integer, parameter :: NO = 7, NN = 5
      real(dp) :: xo(NO), vo(NO), xn(NN), vn(NN), nf00, nfp1
      real(dp), target :: w_dp_b(14*NO)
      real(dp), pointer :: w_dp(:)
      real(sp) :: xo_s(NO), vo_s(NO), xn_s(NN), vn_s(NN), nf00_s, nfp1_s
      real(sp), target :: w_sg_b(14*NO)
      real(sp), pointer :: w_sg(:)
      type(auto_diff_real_2var_order1) :: xo_a(NO), vo_a(NO), xn_a(NN), vn_a(NN)
      type(auto_diff_real_2var_order1), target :: w_ad_b(14*NO)
      type(auto_diff_real_2var_order1), pointer :: w_ad(:)
      integer :: asc_i, k, ierr, cid
      logical :: asc
      real(dp) :: p1, p2, p3, q1, q2, y1, y2, y3, y4
      real(sp) :: p1s, p2s, p3s, q1s, q2s, y1s, y2s, y3s, y4s

      w_dp_b = 0.0_dp; w_dp => w_dp_b
      w_sg_b = 0.0_sp; w_sg => w_sg_b
      do k = 1, 14 * NO
         w_ad_b(k) = mk_ad(0.0_dp, 0.0_dp, 0.0_dp)
      end do
      w_ad => w_ad_b

      do asc_i = 1, 2
         asc = (asc_i == 1)
         call fill_nonuniform_x_dp(NO, asc, xo)
         call fill_y_dp(NO, 1, vo)
         call make_queries_dp(NO, xo, asc, NN, xn)

         vn = 0.0_dp
         call interpolate_vector(NO, xo, NN, xn, vo, vn, interp_pm, pm_work_size, w_dp, 'iv_pm', ierr)
         call emit_row(u, rc, 'VEC_DP', 'iv_pm_'//trim(itoa(asc_i)), &
            'interp_pm '//trim(itoa(NO))//' '//trim(itoa(NN))//' '//trim(itoa(pm_work_size))//' '//trim(itoa(ierr))//' '// &
            trim(pack_hex64(xo, NO))//' '//trim(pack_hex64(vo, NO))//' '//trim(pack_hex64(xn, NN))//' '//trim(pack_hex64(vn, NN)))

         vn = 0.0_dp
         call interpolate_vector(NO, xo, NN, xn, vo, vn, interp_m3a, mp_work_size, w_dp, 'iv_m3a', ierr)
         call emit_row(u, rc, 'VEC_DP', 'iv_m3a_'//trim(itoa(asc_i)), &
            'interp_m3a '//trim(itoa(NO))//' '//trim(itoa(NN))//' '//trim(itoa(mp_work_size))//' '//trim(itoa(ierr))//' '// &
            trim(pack_hex64(xo, NO))//' '//trim(pack_hex64(vo, NO))//' '//trim(pack_hex64(xn, NN))//' '//trim(pack_hex64(vn, NN)))

         vn = 0.0_dp
         call interpolate_vector(NO, xo, NN, xn, vo, vn, interp_m3b, mp_work_size, w_dp, 'iv_m3b', ierr)
         call emit_row(u, rc, 'VEC_DP', 'iv_m3b_'//trim(itoa(asc_i)), &
            'interp_m3b '//trim(itoa(NO))//' '//trim(itoa(NN))//' '//trim(itoa(mp_work_size))//' '//trim(itoa(ierr))//' '// &
            trim(pack_hex64(xo, NO))//' '//trim(pack_hex64(vo, NO))//' '//trim(pack_hex64(xn, NN))//' '//trim(pack_hex64(vn, NN)))

         vn = 0.0_dp
         call interpolate_vector(NO, xo, NN, xn, vo, vn, interp_m3q, mp_work_size, w_dp, 'iv_m3q', ierr)
         call emit_row(u, rc, 'VEC_DP', 'iv_m3q_'//trim(itoa(asc_i)), &
            'interp_m3q '//trim(itoa(NO))//' '//trim(itoa(NN))//' '//trim(itoa(mp_work_size))//' '//trim(itoa(ierr))//' '// &
            trim(pack_hex64(xo, NO))//' '//trim(pack_hex64(vo, NO))//' '//trim(pack_hex64(xn, NN))//' '//trim(pack_hex64(vn, NN)))

         vn = 0.0_dp
         call interpolate_vector_pm(NO, xo, NN, xn, vo, vn, w_dp, 'ivpm', ierr)
         call emit_row(u, rc, 'VEC_DP', 'ivpm_'//trim(itoa(asc_i)), &
            'interpolate_vector_pm '//trim(itoa(NO))//' '//trim(itoa(NN))//' '//trim(itoa(pm_work_size))//' '// &
            trim(itoa(ierr))//' '//trim(pack_hex64(xo, NO))//' '//trim(pack_hex64(vo, NO))//' '// &
            trim(pack_hex64(xn, NN))//' '//trim(pack_hex64(vn, NN)))

         ! SG vector helpers
         call fill_nonuniform_x_sg(NO, asc, xo_s)
         call fill_y_sg(NO, 1, vo_s)
         call make_queries_sg(NO, xo_s, asc, NN, xn_s)

         vn_s = 0.0_sp
         call interpolate_vector_sg(NO, xo_s, NN, xn_s, vo_s, vn_s, interp_m3q_sg, mp_work_size, w_sg, 'iv_m3q_sg', ierr)
         call emit_row(u, rc, 'VEC_SG', 'iv_m3q_sg_'//trim(itoa(asc_i)), &
            'interp_m3q_sg '//trim(itoa(NO))//' '//trim(itoa(NN))//' '//trim(itoa(mp_work_size))//' '// &
            trim(itoa(ierr))//' '//trim(pack_hex32(xo_s, NO))//' '//trim(pack_hex32(vo_s, NO))//' '// &
            trim(pack_hex32(xn_s, NN))//' '//trim(pack_hex32(vn_s, NN)))

         vn_s = 0.0_sp
         call interpolate_vector_pm_sg(NO, xo_s, NN, xn_s, vo_s, vn_s, w_sg, 'ivpm_sg', ierr)
         call emit_row(u, rc, 'VEC_SG', 'ivpm_sg_'//trim(itoa(asc_i)), &
            'interpolate_vector_pm_sg '//trim(itoa(NO))//' '//trim(itoa(NN))//' '//trim(itoa(pm_work_size))//' '// &
            trim(itoa(ierr))//' '//trim(pack_hex32(xo_s, NO))//' '//trim(pack_hex32(vo_s, NO))//' '// &
            trim(pack_hex32(xn_s, NN))//' '//trim(pack_hex32(vn_s, NN)))
      end do

      ! Error propagation in interpolate_vector / _pm
      call fill_nonuniform_x_dp(NO, .true., xo)
      xo(2) = xo(1)
      vn = 0.0_dp
      call interpolate_vector(NO, xo, NN, xn, vo, vn, interp_pm, pm_work_size, w_dp, 'iv_err', ierr)
      call emit_row(u, rc, 'VEC_DP', 'iv_err_dup', &
         'interp_pm '//trim(itoa(NO))//' '//trim(itoa(NN))//' '//trim(itoa(pm_work_size))//' '//trim(itoa(ierr))//' '// &
         trim(pack_hex64(xo, NO))//' '//trim(pack_hex64(vo, NO))//' '//trim(pack_hex64(xn, NN))//' '//trim(pack_hex64(vn, NN)))

      ! Autodiff interpolate_vector_autodiff (ascending only per #1365)
      call fill_nonuniform_x_dp(NO, .true., xo)
      call fill_y_dp(NO, 1, vo)
      call make_queries_dp(NO, xo, .true., NN, xn)
      do k = 1, NO
         xo_a(k) = mk_ad(xo(k), 0.1_dp * dble(k), -0.05_dp)
         vo_a(k) = mk_ad(vo(k), 0.3_dp, -0.2_dp * dble(k))
      end do
      do k = 1, NN
         xn_a(k) = mk_ad(xn(k), 0.15_dp, 0.25_dp)
         vn_a(k) = mk_ad(0.0_dp, 0.0_dp, 0.0_dp)
      end do
      call interpolate_vector_autodiff(NO, xo_a, NN, xn_a, vo_a, vn_a, interp_pm_autodiff, pm_work_size, w_ad, 'ivad_pm', ierr)
      call emit_row(u, rc, 'VEC_AD', 'ivad_pm_1', &
         'interp_pm_ad '//trim(itoa(NO))//' '//trim(itoa(NN))//' '//trim(itoa(pm_work_size))//' '//trim(itoa(ierr))//' '// &
         trim(pack_ad(xo_a, NO))//' '//trim(pack_ad(vo_a, NO))//' '//trim(pack_ad(xn_a, NN))//' '//trim(pack_ad(vn_a, NN)))
      call interpolate_vector_autodiff(NO, xo_a, NN, xn_a, vo_a, vn_a, interp_m3q_autodiff, mp_work_size, w_ad, 'ivad_q', ierr)
      call emit_row(u, rc, 'VEC_AD', 'ivad_m3q_1', &
         'interp_m3q_ad '//trim(itoa(NO))//' '//trim(itoa(NN))//' '//trim(itoa(mp_work_size))//' '//trim(itoa(ierr))//' '// &
         trim(pack_ad(xo_a, NO))//' '//trim(pack_ad(vo_a, NO))//' '//trim(pack_ad(xn_a, NN))//' '//trim(pack_ad(vn_a, NN)))

      ! Stencil helpers: interp_4_to_1, interp_3_to_1, interp_3_to_2 (dp & sg)
      do cid = 1, 4
         select case (cid)
         case (1) ! uniform positive
            p1 = 0.25_dp; p2 = 0.25_dp; p3 = 0.25_dp; q1 = 0.375_dp; q2 = 0.2_dp
            y1 = 1.0_dp; y2 = 2.5_dp; y3 = 2.0_dp; y4 = 4.0_dp
         case (2) ! negative spacings (decreasing)
            p1 = -0.3_dp; p2 = -0.7_dp; p3 = -0.4_dp; q1 = -0.5_dp; q2 = -0.3_dp
            y1 = 10.0_dp; y2 = 7.0_dp; y3 = 8.5_dp; y4 = 3.0_dp
         case (3) ! stellar scale & exterior query
            p1 = 2.0114947208182310e-3_dp; p2 = 2.0097307373083619e-3_dp; p3 = 1.5e-3_dp
            q1 = 1.5784933404892154e-3_dp; q2 = 1.3270582904786616e-3_dp
            y1 = 1.8984458478374221e30_dp; y2 = 1.4579738233866260e30_dp
            y3 = 1.1136297079131214e30_dp; y4 = 0.9e30_dp
         case default ! duplicate spacing -> ierr = -1
            p1 = 0.0_dp; p2 = 0.5_dp; p3 = 0.5_dp; q1 = 0.25_dp; q2 = 0.25_dp
            y1 = 1.0_dp; y2 = 2.0_dp; y3 = 3.0_dp; y4 = 4.0_dp
         end select
         nf00 = 0.0_dp; nfp1 = 0.0_dp
         call interp_4_to_1(p1, p2, p3, q1, y1, y2, y3, y4, nf00, 'i41', ierr)
         call emit_row(u, rc, 'STENCIL_DP', 'i41_'//trim(itoa(cid)), &
            'interp_4_to_1 '//trim(itoa(ierr))//' '//trim(pack_hex64([p1, p2, p3, q1, y1, y2, y3, y4, nf00], 9)))
         nf00 = 0.0_dp
         call interp_3_to_1(p1, p2, q1, y1, y2, y3, nf00, 'i31', ierr)
         call emit_row(u, rc, 'STENCIL_DP', 'i31_'//trim(itoa(cid)), &
            'interp_3_to_1 '//trim(itoa(ierr))//' '//trim(pack_hex64([p1, p2, q1, y1, y2, y3, nf00], 7)))
         nf00 = 0.0_dp; nfp1 = 0.0_dp
         call interp_3_to_2(p1, p2, q1, q2, y1, y2, y3, nf00, nfp1, 'i32', ierr)
         call emit_row(u, rc, 'STENCIL_DP', 'i32_'//trim(itoa(cid)), &
            'interp_3_to_2 '//trim(itoa(ierr))//' '//trim(pack_hex64([p1, p2, q1, q2, y1, y2, y3, nf00, nfp1], 9)))

         p1s = real(p1, sp); p2s = real(p2, sp); p3s = real(p3, sp)
         q1s = real(q1, sp); q2s = real(q2, sp)
         y1s = real(y1, sp); y2s = real(y2, sp); y3s = real(y3, sp); y4s = real(y4, sp)
         nf00_s = 0.0_sp; nfp1_s = 0.0_sp
         call interp_4_to_1_sg(p1s, p2s, p3s, q1s, y1s, y2s, y3s, y4s, nf00_s, 'i41_sg', ierr)
         call emit_row(u, rc, 'STENCIL_SG', 'i41_sg_'//trim(itoa(cid)), &
            'interp_4_to_1_sg '//trim(itoa(ierr))//' '//trim(pack_hex32([p1s, p2s, p3s, q1s, y1s, y2s, y3s, y4s, nf00_s], 9)))
         nf00_s = 0.0_sp
         call interp_3_to_1_sg(p1s, p2s, q1s, y1s, y2s, y3s, nf00_s, 'i31_sg', ierr)
         call emit_row(u, rc, 'STENCIL_SG', 'i31_sg_'//trim(itoa(cid)), &
            'interp_3_to_1_sg '//trim(itoa(ierr))//' '//trim(pack_hex32([p1s, p2s, q1s, y1s, y2s, y3s, nf00_s], 7)))
         nf00_s = 0.0_sp; nfp1_s = 0.0_sp
         call interp_3_to_2_sg(p1s, p2s, q1s, q2s, y1s, y2s, y3s, nf00_s, nfp1_s, 'i32_sg', ierr)
         call emit_row(u, rc, 'STENCIL_SG', 'i32_sg_'//trim(itoa(cid)), &
            'interp_3_to_2_sg '//trim(itoa(ierr))//' '// &
            trim(pack_hex32([p1s, p2s, q1s, q2s, y1s, y2s, y3s, nf00_s, nfp1_s], 9)))
      end do
   end subroutine run_vectors_and_stencils
end module interp1d_r2_eval_vec


program gen_interp_1d_r2_oracles
   use const_lib, only: const_init
   use math_lib, only: math_init
   use interp1d_r2_misc_lp
   use interp1d_r2_pm_mp
   use interp1d_r2_eval_vec
   implicit none

   character(len=512) :: out_path, mesa_dir, sdk_ver, fflags
   integer :: u, rc, ierr, narg

   narg = command_argument_count()
   if (narg < 1) then
      out_path = 'mesa_26_4_1_interp_1d_r2_oracles.tsv'
   else
      call get_command_argument(1, out_path)
   end if

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) mesa_dir = '../..'
   call const_init(trim(mesa_dir), ierr)
   if (ierr /= 0) stop 1
   call math_init()

   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags)
   if (len_trim(fflags) == 0) fflags = 'unknown'

   open (newunit=u, file=trim(out_path), status='replace', action='write')
   write (u, '(A)') '# SPYRES upstream Fortran MESA 26.4.1 interp_1d Round-2 IEEE-754 hex oracles (#1588)'
   write (u, '(A)') '# mesa_version: r26.4.1'
   write (u, '(A,A)') '# sdk_version: ', trim(sdk_ver)
   write (u, '(A)') '# math_backend: CRMATH'
   write (u, '(A,A)') '# fflags: ', trim(fflags)

   rc = 0
   call run_limiters_and_weights(u, rc)
   call run_pm_and_mp(u, rc)
   call run_eval_and_intg(u, rc)
   call run_vectors_and_stencils(u, rc)
   close (u)
   write (*, '(A,I0,A)') 'Generated ', rc, ' interp_1d R2 oracle rows.'
end program gen_interp_1d_r2_oracles
