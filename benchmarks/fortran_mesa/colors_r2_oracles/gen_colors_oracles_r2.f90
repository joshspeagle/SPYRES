! SPDX-License-Identifier: GPL-3.0-or-later
! Phase B R2-A wide MESA 26.4.1 IEEE-754 binary64 hex oracle generator for colors (#1558).
!
! Exercises all applicable routines in colors_utils, bolometric, synthetic,
! hermite_interp, linear_interp, knn_interp, colors_history, colors_ctrls_io,
! and colors_lib across Kurucz2003all, Johnson/Gaia/multi-band filters, compact
! 1D/3D cube and file-stencil fixtures, Vega/AB/ST magnitude systems, ES14.6 CSV
! formatting, recursive extra_colors_inlist controls, and IEEE-754 edge inputs.

program gen_colors_oracles_r2
   use, intrinsic :: iso_fortran_env, only: int64
   use const_def, only: dp, R_sun => Rsun, mesa_dir
   use const_lib, only: const_init
   use math_lib, only: math_init
   use colors_def
   use colors_lib
   use colors_ctrls_io, only: read_namelist
   use colors_utils, only: dilute_flux, trapezoidal_integration, simpson_integration, &
      load_sed, load_filter, load_vega_sed, load_lookup_table, remove_dat, basename, &
      resolve_path, read_strings_from_file, load_flux_cube, build_unique_grids, &
      build_grid_to_lu_map, find_containing_cell, find_interval, find_nearest_point, &
      find_bracket_index, load_sed_cached, load_stencil, interp_linear_internal
   use bolometric, only: calculate_bolometric
   use synthetic, only: calculate_synthetic, compute_vega_zero_point, &
      compute_ab_zero_point, compute_st_zero_point
   use hermite_interp, only: construct_sed_hermite, hermite_tensor_interp3d
   use linear_interp, only: construct_sed_linear, trilinear_interp
   use knn_interp, only: construct_sed_knn, interpolate_array
   use colors_history, only: how_many_colors_history_columns, data_for_colors_history_columns
   implicit none

   integer :: io, ierr
   character(len=512) :: out_path, mesa_dir_env, sdk_ver_env
   real(dp) :: qnan_pos, qnan_neg, pinf, ninf, neg_zero, pos_zero, subnorm_min, subnorm_hi
   real(dp) :: d_10pc

   pos_zero = 0.0_dp
   neg_zero = transfer(int(z'8000000000000000', int64), 0.0_dp)
   subnorm_min = transfer(int(z'0000000000000001', int64), 0.0_dp)
   subnorm_hi = transfer(int(z'000FFFFFFFFFFFFF', int64), 0.0_dp)
   pinf = transfer(int(z'7FF0000000000000', int64), 0.0_dp)
   ninf = transfer(int(z'FFF0000000000000', int64), 0.0_dp)
   qnan_pos = transfer(int(z'7FF8000000000000', int64), 0.0_dp)
   qnan_neg = transfer(int(z'FFF8000000000000', int64), 0.0_dp)
   d_10pc = 3.0857e19_dp

   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_colors_r2_oracles.tsv'
   end if

   call get_environment_variable('MESA_DIR', mesa_dir_env)
   if (len_trim(mesa_dir_env) == 0) mesa_dir_env = '../../../../mesa'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver_env)
   if (len_trim(sdk_ver_env) == 0) sdk_ver_env = 'unknown'

   call const_init(trim(mesa_dir_env), ierr)
   if (ierr /= 0) stop 1
   call math_init()
   call colors_init(.false., '', ierr)
   if (ierr /= 0) stop 1

   open(newunit=io, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 2

   write(io, '(a)') '# SPYRES MESA 26.4.1 Phase B R2-A wide colors IEEE-754 hex oracles (#1558)'
   write(io, '(a)') '# mesa_version: r26.4.1'
   write(io, '(a)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(io, '(a)') '# sdk_version: x86_64-linux-26.6.1'
   write(io, '(a)') '# mesasdk_version_runtime: ' // trim(sdk_ver_env)
   write(io, '(a)') '# math_backend: CRMATH'
   write(io, '(a)') 'section' // char(9) // 'case_id' // char(9) // 'method' // char(9) // &
      'mag_system' // char(9) // 'p1_hex' // char(9) // 'p2_hex' // char(9) // &
      'p3_hex' // char(9) // 'p4_hex' // char(9) // 'p5_hex' // char(9) // &
      'out_name' // char(9) // 'val_kind' // char(9) // 'val_hex' // char(9) // 'val_extra'

   call run_dilute_oracles()
   call run_quadrature_oracles()
   call run_linear1d_and_string_oracles()
   call run_grid_index_oracles()
   call run_bolometric_edge_oracles()
   call run_synthetic_and_csv_oracles()
   call run_interp3d_oracles()
   call run_loader_oracles()
   call run_kurucz_wide_oracles()
   call run_fixture_cube_and_file_oracles()
   call run_inlist_and_setup_oracles()

   close(io)
   call colors_shutdown()

contains

   function f64_hex(x) result(s)
      real(dp), intent(in) :: x
      character(len=18) :: s
      integer(int64) :: bits
      bits = transfer(x, 0_int64)
      write(s, '("0x",Z16.16)') bits
   end function f64_hex

   function i64_hex(k) result(s)
      integer(int64), intent(in) :: k
      character(len=18) :: s
      write(s, '("0x",Z16.16)') k
   end function i64_hex

   subroutine emit_f64(sec, cid, meth, msys, p1, p2, p3, p4, p5, oname, val)
      character(len=*), intent(in) :: sec, cid, meth, msys, oname
      real(dp), intent(in) :: p1, p2, p3, p4, p5, val
      character(len=40) :: dec
      write(dec, '(es25.17e3)') val
      write(io, '(12(a,a),a)') trim(sec), char(9), trim(cid), char(9), trim(meth), char(9), &
         trim(msys), char(9), f64_hex(p1), char(9), f64_hex(p2), char(9), f64_hex(p3), char(9), &
         f64_hex(p4), char(9), f64_hex(p5), char(9), trim(oname), char(9), 'f64', char(9), &
         f64_hex(val), char(9), trim(adjustl(dec))
   end subroutine emit_f64

   subroutine emit_i64(sec, cid, meth, msys, p1, p2, p3, p4, p5, oname, val)
      character(len=*), intent(in) :: sec, cid, meth, msys, oname
      real(dp), intent(in) :: p1, p2, p3, p4, p5
      integer(int64), intent(in) :: val
      character(len=32) :: dec
      write(dec, '(i0)') val
      write(io, '(12(a,a),a)') trim(sec), char(9), trim(cid), char(9), trim(meth), char(9), &
         trim(msys), char(9), f64_hex(p1), char(9), f64_hex(p2), char(9), f64_hex(p3), char(9), &
         f64_hex(p4), char(9), f64_hex(p5), char(9), trim(oname), char(9), 'i64', char(9), &
         i64_hex(val), char(9), trim(adjustl(dec))
   end subroutine emit_i64

   subroutine emit_str(sec, cid, meth, msys, oname, s_val)
      character(len=*), intent(in) :: sec, cid, meth, msys, oname, s_val
      integer :: nlen
      nlen = len_trim(s_val)
      write(io, '(12(a,a),a)') trim(sec), char(9), trim(cid), char(9), trim(meth), char(9), &
         trim(msys), char(9), f64_hex(0.0_dp), char(9), f64_hex(0.0_dp), char(9), f64_hex(0.0_dp), &
         char(9), f64_hex(0.0_dp), char(9), f64_hex(0.0_dp), char(9), trim(oname), char(9), &
         'str', char(9), i64_hex(int(nlen, int64)), char(9), '[' // s_val(1:max(0, nlen)) // ']'
   end subroutine emit_str

   subroutine delete_file_if_exists(fname)
      character(len=*), intent(in) :: fname
      integer :: u, st
      logical :: ex
      inquire(file=trim(fname), exist=ex)
      if (.not. ex) return
      open(newunit=u, file=trim(fname), status='old', iostat=st)
      if (st == 0) close(u, status='delete', iostat=st)
   end subroutine delete_file_if_exists

   subroutine test_dil(cid, f0, r0, d0)
      character(len=*), intent(in) :: cid
      real(dp), intent(in) :: f0, r0, d0
      real(dp) :: cal(1)
      call dilute_flux([f0], r0, d0, cal)
      call emit_f64('dilute', cid, '-', '-', f0, r0, d0, 0.0_dp, 0.0_dp, 'flux', cal(1))
   end subroutine test_dil

   subroutine emit_trap(cid, xa, ya)
      character(len=*), intent(in) :: cid
      real(dp), intent(in) :: xa(:), ya(:)
      real(dp) :: res
      call trapezoidal_integration(xa, ya, res)
      call emit_f64('trap', cid, '-', '-', real(size(xa), dp), xa(1), xa(size(xa)), ya(1), ya(size(ya)), 'integral', res)
   end subroutine emit_trap

   subroutine emit_simp(cid, xa, ya)
      character(len=*), intent(in) :: cid
      real(dp), intent(in) :: xa(:), ya(:)
      real(dp) :: res
      call simpson_integration(xa, ya, res)
      call emit_f64('simp', cid, '-', '-', real(size(xa), dp), xa(1), xa(size(xa)), ya(1), ya(size(ya)), 'integral', res)
   end subroutine emit_simp

   subroutine run_bol_case(rq, cid, tt, lg, mh, r0, d0)
      type(Colors_General_Info), pointer :: rq
      character(len=*), intent(in) :: cid
      real(dp), intent(in) :: tt, lg, mh, r0, d0
      real(dp), allocatable :: wv(:), fl(:)
      real(dp) :: bmag, bflux, irad
      call calculate_bolometric(rq, tt, lg, mh, r0, d0, bmag, bflux, wv, fl, '', irad)
      call emit_f64('bolphot', cid, 'CubeHermite', '-', tt, lg, mh, r0, d0, 'Mag_bol', bmag)
      call emit_f64('bolphot', cid, 'CubeHermite', '-', tt, lg, mh, r0, d0, 'Flux_bol', bflux)
      call emit_f64('bolphot', cid, 'CubeHermite', '-', tt, lg, mh, r0, d0, 'Interp_rad', irad)
      if (allocated(wv)) deallocate(wv)
      if (allocated(fl)) deallocate(fl)
   end subroutine run_bol_case

   subroutine dump_and_delete_csv(tag, fpath)
      character(len=*), intent(in) :: tag, fpath
      character(len=24) :: row_tag
      character(len=512) :: line
      integer :: u, st, lno
      open(newunit=u, file=trim(fpath), status='old', action='read', iostat=st)
      if (st /= 0) stop 10
      lno = 0
      do
         read(u, '(A)', iostat=st) line
         if (st /= 0) exit
         lno = lno + 1
         write(row_tag, '("line_",i0)') lno
         call emit_str('sedcsv', trim(tag), '-', '-', trim(row_tag), line)
      end do
      close(u, status='delete', iostat=st)
   end subroutine dump_and_delete_csv

   subroutine run_dilute_oracles()
      real(dp) :: tin, thuge
      tin = tiny(1.0_dp)
      thuge = huge(1.0_dp)

      call test_dil('solar', 1.0e6_dp, R_sun, d_10pc)
      call test_dil('r_zero', 1.0e6_dp, pos_zero, d_10pc)
      call test_dil('r_neg_zero', 1.0e6_dp, neg_zero, d_10pc)
      call test_dil('f_subnorm_min', subnorm_min, 2.0_dp, 1.0_dp)
      call test_dil('f_subnorm_underflow', subnorm_hi, 1.0_dp, 1.0e30_dp)
      call test_dil('f_tiny', tin, 0.5_dp, 1.0_dp)
      call test_dil('f_neg_tiny', -tin, 0.5_dp, 1.0_dp)
      call test_dil('f_huge', thuge, 2.0_dp, 1.0_dp)
      call test_dil('f_neg_huge', -thuge, 2.0_dp, 1.0_dp)
      call test_dil('scale_overflow_inf', 1.0_dp, 1.0e200_dp, 1.0e-200_dp)
      call test_dil('zero_times_inf', 0.0_dp, 1.0_dp, 0.0_dp)
      call test_dil('pinf_flux', pinf, 1.0_dp, 2.0_dp)
      call test_dil('ninf_flux', ninf, 1.0_dp, 2.0_dp)
      call test_dil('qnan_pos_flux', qnan_pos, 1.0_dp, 2.0_dp)
      call test_dil('qnan_neg_flux', qnan_neg, 1.0_dp, 2.0_dp)
      call test_dil('d_neg_zero', 1.0_dp, 1.0_dp, neg_zero)
   end subroutine run_dilute_oracles

   subroutine run_quadrature_oracles()
      real(dp) :: tin, thuge
      real(dp) :: x2(2), y2(2), x3(3), y3(3), x4(4), y4(4), x5(5), y5(5), x6(6), y6(6), x7(7), y7(7)
      tin = tiny(1.0_dp)
      thuge = huge(1.0_dp)

      ! trapezoidal_integration edge sweep
      x2 = [1.0_dp, 3.5_dp]; y2 = [2.0_dp, 6.0_dp]
      call emit_trap('n2_norm', x2, y2)
      call emit_trap('n2_neg_zero', x2, [neg_zero, neg_zero])
      call emit_trap('n2_subnorm', [0.0_dp, 1.0_dp], [subnorm_min, subnorm_hi])
      call emit_trap('n2_tiny', [0.0_dp, 2.0_dp], [tin, -tin])
      call emit_trap('n2_huge_ovf', [0.0_dp, 4.0_dp], [thuge, thuge])
      call emit_trap('n2_dx_zero_inf', [2.0_dp, 2.0_dp], [pinf, 1.0_dp])
      call emit_trap('n2_qnan', x2, [qnan_pos, 1.0_dp])
      call emit_trap('n2_nqnan', x2, [1.0_dp, qnan_neg])

      x3 = [100.0_dp, 130.0_dp, 210.0_dp]; y3 = [1.5_dp, 3.0_dp, 0.5_dp]
      call emit_trap('n3_nonunif', x3, y3)
      call emit_trap('n3_decreasing', [3.0_dp, 2.0_dp, 1.0_dp], y3)

      x5 = [10.0_dp, 12.0_dp, 19.0_dp, 31.0_dp, 50.0_dp]; y5 = [0.1_dp, 0.8_dp, -0.3_dp, 1.2_dp, 0.0_dp]
      call emit_trap('n5_nonunif', x5, y5)
      x6 = [1.0_dp, 2.0_dp, 4.0_dp, 7.0_dp, 11.0_dp, 16.0_dp]; y6 = [1.0_dp, 4.0_dp, 16.0_dp, 49.0_dp, 121.0_dp, 256.0_dp]
      call emit_trap('n6_poly', x6, y6)

      ! simpson_integration edge sweep
      call emit_simp('n2_trap_tail', x2, y2)
      call emit_simp('n3_nonunif', x3, y3)
      x4 = [100.0_dp, 130.0_dp, 210.0_dp, 260.0_dp]; y4 = [1.5_dp, 3.0_dp, 0.5_dp, 2.0_dp]
      call emit_simp('n4_even_tail', x4, y4)
      call emit_simp('n5_nonunif', x5, y5)
      call emit_simp('n6_poly', x6, y6)
      x7 = [1.0_dp, 2.0_dp, 3.5_dp, 6.0_dp, 10.0_dp, 15.0_dp, 22.0_dp]
      y7 = [1.0e-3_dp, 2.5e-2_dp, 1.2e-1_dp, 0.9_dp, 0.4_dp, 0.05_dp, 1.0e-4_dp]
      call emit_simp('n7_odd', x7, y7)
      call emit_simp('n3_subnorm', [0.0_dp, 1.0_dp, 3.0_dp], [subnorm_min, subnorm_hi, subnorm_min])
      call emit_simp('n3_tiny', [0.0_dp, 1.0_dp, 2.0_dp], [tin, 2.0_dp*tin, -tin])
      call emit_simp('n3_huge', [0.0_dp, 1.0_dp, 2.0_dp], [thuge, 1.0_dp, -thuge])
      call emit_simp('n3_neg_zero', [0.0_dp, 1.0_dp, 2.0_dp], [neg_zero, neg_zero, neg_zero])
      call emit_simp('n3_h1_zero', [1.0_dp, 1.0_dp, 3.0_dp], [1.0_dp, 2.0_dp, 3.0_dp])
      call emit_simp('n4_pinf', x4, [1.0_dp, pinf, 1.0_dp, 1.0_dp])
      call emit_simp('n4_ninf', x4, [1.0_dp, ninf, 1.0_dp, 1.0_dp])
      call emit_simp('n4_qnan', x4, [1.0_dp, 2.0_dp, qnan_pos, 3.0_dp])
      call emit_simp('n4_nqnan', x4, [1.0_dp, 2.0_dp, 3.0_dp, qnan_neg])
   end subroutine run_quadrature_oracles

   subroutine run_linear1d_and_string_oracles()
      real(dp) :: xin(5), yin(5), xout(7), yout(7), xdup(4), ydup(4), res, x1(1), y1(1), x0(0), y0(0)
      real(dp) :: tin, thuge, qvals(12)
      integer :: k
      character(len=256) :: s_res
      tin = tiny(1.0_dp)
      thuge = huge(1.0_dp)

      xin = [100.0_dp, 200.0_dp, 400.0_dp, 700.0_dp, 1000.0_dp]
      yin = [1.0_dp, 3.0_dp, -2.0_dp, 5.0_dp, 0.0_dp]
      xout = [50.0_dp, 100.0_dp, 250.0_dp, 400.0_dp, 850.0_dp, 1000.0_dp, 1500.0_dp]

      ! interpolate_array (hits linear_interpolate)
      call interpolate_array(xin, yin, xout, yout)
      do k = 1, size(xout)
         call emit_f64('interparr', 'norm', '-', '-', xout(k), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'y', yout(k))
      end do

      ! linear_interpolate edge cases (called via interpolate_array on edge queries too)
      qvals = [neg_zero, pos_zero, subnorm_min, tin, -tin, 150.0_dp, 550.0_dp, thuge, -thuge, pinf, ninf, qnan_pos]
      do k = 1, size(qvals)
         call interpolate_array(xin, yin, [qvals(k)], yout(1:1))
         call emit_f64('interparr_edge', 'edge_q', '-', '-', qvals(k), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'y', yout(1))
      end do

      ! degenerate duplicate knot (dx=0) in interpolate_array & interp_linear_internal
      xdup = [10.0_dp, 20.0_dp, 20.0_dp, 30.0_dp]
      ydup = [1.0_dp, 2.0_dp, 5.0_dp, 8.0_dp]
      call interpolate_array(xdup, ydup, [15.0_dp, 20.0_dp, 25.0_dp], yout(1:3))
      do k = 1, 3
         call emit_f64('interparr_dup', 'dup_knot', '-', '-', real(k, dp), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'y', yout(k))
      end do

      ! interp_linear_internal: n=0, n=1, normal, duplicate, subnormal, tiny, huge, Inf, NaN
      x1 = [500.0_dp]; y1 = [42.0_dp]
      call interp_linear_internal(xout, x0, y0, yout)
      call emit_f64('linint', 'empty_in', '-', '-', xout(1), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'y1', yout(1))
      call interp_linear_internal(xout, x1, y1, yout)
      call emit_f64('linint', 'single_in', '-', '-', xout(1), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'y1', yout(1))

      call interp_linear_internal(xout, xin, yin, yout)
      do k = 1, size(xout)
         call emit_f64('linint', 'norm', '-', '-', xout(k), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'y', yout(k))
      end do
      call interp_linear_internal([20.0_dp, qnan_pos, pinf, ninf, neg_zero], xdup, ydup, yout(1:5))
      do k = 1, 5
         call emit_f64('linint_edge', 'edge', '-', '-', real(k, dp), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'y', yout(k))
      end do
      call interp_linear_internal([0.5_dp], [0.0_dp, 1.0_dp], [subnorm_min, subnorm_hi], yout(1:1))
      call emit_f64('linint_edge', 'subnorm', '-', '-', 0.5_dp, subnorm_min, subnorm_hi, 0.0_dp, 0.0_dp, 'y', yout(1))
      call interp_linear_internal([0.5_dp], [0.0_dp, 1.0_dp], [-thuge, thuge], yout(1:1))
      call emit_f64('linint_edge', 'huge', '-', '-', 0.5_dp, -thuge, thuge, 0.0_dp, 0.0_dp, 'y', yout(1))

      ! string/path helpers: remove_dat, basename, resolve_path (relative only for machine-independence)
      call emit_str('strpath', 'remove_dat_basic', '-', '-', 'remove_dat', remove_dat('Gbp_bright.dat'))
      call emit_str('strpath', 'remove_dat_multidot', '-', '-', 'remove_dat', remove_dat('a.b.c'))
      call emit_str('strpath', 'remove_dat_nodot', '-', '-', 'remove_dat', remove_dat('Johnson'))
      call emit_str('strpath', 'basename_dir', '-', '-', 'basename', basename('data/colors_data/filters/Generic/Johnson'))
      call emit_str('strpath', 'basename_single', '-', '-', 'basename', basename('Johnson'))
      call emit_str('strpath', 'basename_trailing', '-', '-', 'basename', basename('a/b/'))
      call emit_str('strpath', 'resolve_rel', '-', '-', 'resolve_path', resolve_path('./fixtures/mini_filters'))
      ! For data/ prefix, check exact suffix length relative to trim(mesa_dir) + 1 ('/')
      s_res = resolve_path('data/colors_data/filters/Generic/Johnson')
      call emit_i64('strpath', 'resolve_data_len_delta', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
         'delta_len', int(len_trim(s_res) - len_trim(mesa_dir) - 1, int64))
      ! Verify suffix string after mesa_dir // '/' cleanly without storing machine paths
      call emit_str('strpath', 'resolve_data_suffix', '-', '-', 'suffix', &
         s_res(len_trim(mesa_dir)+2:len_trim(s_res)))
   end subroutine run_linear1d_and_string_oracles

   subroutine run_grid_index_oracles()
      real(dp) :: g1(1), g2(2), g5(5), gd0(3), gd999(3), gdm999(3), t, tx, ty, tz
      integer :: idx, ix, iy, iz
      real(dp) :: queries(11), tin, thuge
      integer :: k
      tin = tiny(1.0_dp)
      thuge = huge(1.0_dp)

      g1 = [5000.0_dp]
      g2 = [4000.0_dp, 6000.0_dp]
      g5 = [3500.0_dp, 4500.0_dp, 6000.0_dp, 8500.0_dp, 12000.0_dp]
      gd0 = [0.0_dp, 0.0_dp, 0.0_dp]
      gd999 = [999.0_dp, 999.0_dp, 999.0_dp]
      gdm999 = [-999.0_dp, -999.0_dp, -999.0_dp]

      ! find_interval on n=1 (avoid NaN because upstream accesses x(2) OOB)
      do k = 1, 3
         if (k == 1) call find_interval(g1, 4999.0_dp, idx, t)
         if (k == 2) call find_interval(g1, 5000.0_dp, idx, t)
         if (k == 3) call find_interval(g1, 5001.0_dp, idx, t)
         call emit_i64('find_interval', 'n1', '-', '-', real(k, dp), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(idx, int64))
         call emit_f64('find_interval', 'n1', '-', '-', real(k, dp), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 't', t)
      end do

      ! find_interval on dummy axes
      call find_interval(gd0, 1234.0_dp, idx, t)
      call emit_i64('find_interval', 'dummy_0', '-', '-', 1234.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(idx, int64))
      call emit_f64('find_interval', 'dummy_0', '-', '-', 1234.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 't', t)
      call find_interval(gd999, 1234.0_dp, idx, t)
      call emit_i64('find_interval', 'dummy_999', '-', '-', 1234.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(idx, int64))
      call emit_f64('find_interval', 'dummy_999', '-', '-', 1234.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 't', t)
      call find_interval(gdm999, 1234.0_dp, idx, t)
      call emit_i64('find_interval', 'dummy_m999', '-', '-', 1234.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(idx, int64))

      ! find_interval on g5 across full boundary & edge suite
      queries = [3000.0_dp, 3500.0_dp, 4000.0_dp, 6000.0_dp, 12000.0_dp, 15000.0_dp, neg_zero, tin, thuge, pinf, qnan_pos]
      do k = 1, size(queries)
         call find_interval(g5, queries(k), idx, t)
         call emit_i64('find_interval', 'g5', '-', '-', queries(k), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(idx, int64))
         call emit_f64('find_interval', 'g5', '-', '-', queries(k), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 't', t)
         call find_bracket_index(g5, queries(k), idx)
         call emit_i64('find_bracket', 'g5', '-', '-', queries(k), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(idx, int64))
      end do
      call find_bracket_index(g1, 5000.0_dp, idx)
      call emit_i64('find_bracket', 'n1', '-', '-', 5000.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(idx, int64))

      ! find_containing_cell & find_nearest_point
      call find_containing_cell(5000.0_dp, 5000.0_dp, 0.0_dp, g5, g2, gd999, ix, iy, iz, tx, ty, tz)
      call emit_i64('find_cell', 'mixed_dummy', '-', '-', 5000.0_dp, 5000.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'ix', int(ix, int64))
      call emit_i64('find_cell', 'mixed_dummy', '-', '-', 5000.0_dp, 5000.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'iy', int(iy, int64))
      call emit_i64('find_cell', 'mixed_dummy', '-', '-', 5000.0_dp, 5000.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'iz', int(iz, int64))
      call emit_f64('find_cell', 'mixed_dummy', '-', '-', 5000.0_dp, 5000.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'tx', tx)
      call emit_f64('find_cell', 'mixed_dummy', '-', '-', 5000.0_dp, 5000.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'ty', ty)
      call emit_f64('find_cell', 'mixed_dummy', '-', '-', 5000.0_dp, 5000.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'tz', tz)

      call find_nearest_point(4000.0_dp, 5000.0_dp, 1.0_dp, g5, g2, [-1.0_dp, 0.5_dp], ix, iy, iz)
      call emit_i64('find_nearest', 'tie_low', '-', '-', 4000.0_dp, 5000.0_dp, 1.0_dp, 0.0_dp, 0.0_dp, 'ix', int(ix, int64))
      call emit_i64('find_nearest', 'tie_low', '-', '-', 4000.0_dp, 5000.0_dp, 1.0_dp, 0.0_dp, 0.0_dp, 'iy', int(iy, int64))
      call emit_i64('find_nearest', 'tie_low', '-', '-', 4000.0_dp, 5000.0_dp, 1.0_dp, 0.0_dp, 0.0_dp, 'iz', int(iz, int64))

      call find_nearest_point(qnan_pos, pinf, ninf, g5, g2, [-1.0_dp, 0.5_dp], ix, iy, iz)
      call emit_i64('find_nearest', 'nan_inf', '-', '-', qnan_pos, pinf, ninf, 0.0_dp, 0.0_dp, 'ix', int(ix, int64))
      call emit_i64('find_nearest', 'nan_inf', '-', '-', qnan_pos, pinf, ninf, 0.0_dp, 0.0_dp, 'iy', int(iy, int64))
      call emit_i64('find_nearest', 'nan_inf', '-', '-', qnan_pos, pinf, ninf, 0.0_dp, 0.0_dp, 'iz', int(iz, int64))
   end subroutine run_grid_index_oracles

   subroutine run_bolometric_edge_oracles()
      ! Tests calculate_bolometric -> compute_interp_radius + calculate_bolometric_phot + flux_to_magnitude
      ! across normal, subnormal, tiny, huge, zero, negative-flux (1..n-1 clamped vs n kept),
      ! non-positive wavelength, Inf, NaN, empty lookup, single-point lookup, dummy-axis lookup, and huge span.
      type(Colors_General_Info), pointer :: rq
      integer :: h_bol, b_ierr
      real(dp) :: tin, thuge
      tin = tiny(1.0_dp)
      thuge = huge(1.0_dp)

      h_bol = alloc_colors_handle(b_ierr)
      if (b_ierr /= 0) stop 15
      call colors_ptr(h_bol, rq, b_ierr)
      if (b_ierr /= 0) stop 15
      deallocate(rq%lu_teff, rq%lu_logg, rq%lu_meta, stat=b_ierr)

      ! Build minimal 2x2x2 cube with 5 wavelengths
      allocate(rq%cube_teff_grid(2), rq%cube_logg_grid(2), rq%cube_meta_grid(2), rq%cube_wavelengths(5))
      allocate(rq%cube_flux(2, 2, 2, 5))
      rq%cube_teff_grid = [4000.0_dp, 6000.0_dp]
      rq%cube_logg_grid = [2.0_dp, 4.0_dp]
      rq%cube_meta_grid = [-1.0_dp, 0.0_dp]
      rq%cube_wavelengths = [1000.0_dp, 2000.0_dp, 4000.0_dp, 6000.0_dp, 8000.0_dp]
      rq%cube_loaded = .true.

      ! 1) Subnormal / very small flux (< 1e-10 warning branch + positive magnitude)
      rq%cube_flux = 1.0e-18_dp
      allocate(rq%lu_teff(2), rq%lu_logg(2), rq%lu_meta(2))
      rq%lu_teff = [4000.0_dp, 6000.0_dp]
      rq%lu_logg = [2.0_dp, 2.0_dp] ! identical non-dummy logg -> eps=1e-12 span!
      rq%lu_meta = [999.0_dp, 999.0_dp] ! dummy
      call run_bol_case(rq, 'small_flux_ident_logg_dummy_meta', 5000.0_dp, 2.0_dp, 0.5_dp, 1.0_dp, 1.0_dp)

      ! 2) Zero flux -> bol_mag = 99.0
      rq%cube_flux = 0.0_dp
      call run_bol_case(rq, 'zero_flux', 5000.0_dp, 3.0_dp, -0.5_dp, 1.0_dp, 1.0_dp)

      ! 3) Neg-zero flux (R = -0.0) -> bol_mag = 99.0
      rq%cube_flux = 1.0e4_dp
      call run_bol_case(rq, 'r_neg_zero', 5000.0_dp, 3.0_dp, -0.5_dp, neg_zero, 1.0_dp)

      ! 4) Non-positive wavelength in middle AND negative flux at last node (i=n NOT clamped!)
      rq%cube_wavelengths = [0.0_dp, 2000.0_dp, 4000.0_dp, 6000.0_dp, 8000.0_dp]
      rq%cube_flux(:,:,:,1) = 5.0_dp
      rq%cube_flux(:,:,:,2) = -100.0_dp ! clamped to 0 in bol_phot
      rq%cube_flux(:,:,:,3) = 1.0e-3_dp
      rq%cube_flux(:,:,:,4) = 2.0e-3_dp
      rq%cube_flux(:,:,:,5) = -1.0e-2_dp ! NOT clamped at i=n!
      call run_bol_case(rq, 'clean_vs_last_neg', 5000.0_dp, 3.0_dp, -0.5_dp, 1.0_dp, 1.0_dp)

      ! 5) Empty lookup (n=0 -> huge) + tiny positive flux
      deallocate(rq%lu_teff, rq%lu_logg, rq%lu_meta)
      allocate(rq%lu_teff(0), rq%lu_logg(0), rq%lu_meta(0))
      rq%cube_wavelengths = [1000.0_dp, 2000.0_dp, 4000.0_dp, 6000.0_dp, 8000.0_dp]
      rq%cube_flux = tin
      call run_bol_case(rq, 'empty_lu_tiny_flux', 5000.0_dp, 3.0_dp, -0.5_dp, 1.0_dp, 1.0_dp)

      ! 6) Huge span [-1e308, +1e308] + Inf flux + NaN query in compute_interp_radius
      deallocate(rq%lu_teff, rq%lu_logg, rq%lu_meta)
      allocate(rq%lu_teff(2), rq%lu_logg(2), rq%lu_meta(2))
      rq%lu_teff = [-thuge, thuge]
      rq%lu_logg = [-999.0_dp, -999.0_dp]
      rq%lu_meta = [0.0_dp, 0.0_dp]
      rq%cube_flux = 1.0e300_dp
      call run_bol_case(rq, 'huge_span_huge_flux', 0.0_dp, 0.0_dp, 0.0_dp, 1.0e10_dp, 1.0_dp)
      rq%cube_flux = qnan_pos
      call run_bol_case(rq, 'nan_flux_nan_teff', qnan_pos, 0.0_dp, 0.0_dp, 1.0_dp, 1.0_dp)

      deallocate(rq%cube_teff_grid, rq%cube_logg_grid, rq%cube_meta_grid, rq%cube_wavelengths, rq%cube_flux)
      deallocate(rq%lu_teff, rq%lu_logg, rq%lu_meta)
      call free_colors_handle(h_bol)
   end subroutine run_bolometric_edge_oracles

   subroutine run_synthetic_and_csv_oracles()
      real(dp) :: fw(5), ft(5), sw(5), sf(5), vw(5), vf(5), zp, mag, tin, thuge
      real(dp) :: fw_ab(4), ft_ab(4), ft_zero(5)
      integer :: sierr
      tin = tiny(1.0_dp)
      thuge = huge(1.0_dp)

      fw = [3500.0_dp, 4000.0_dp, 4500.0_dp, 5000.0_dp, 5500.0_dp]
      ft = [0.0_dp, 0.5_dp, 1.0_dp, 0.5_dp, 0.0_dp]
      sw = [3000.0_dp, 4000.0_dp, 4500.0_dp, 5000.0_dp, 6000.0_dp]
      sf = [1.0e-5_dp, 2.5e-5_dp, 3.0e-5_dp, 2.0e-5_dp, 1.0e-5_dp]
      vw = [3000.0_dp, 4000.0_dp, 4500.0_dp, 5000.0_dp, 6000.0_dp]
      vf = [8.0e-9_dp, 6.0e-9_dp, 5.0e-9_dp, 4.0e-9_dp, 3.0e-9_dp]
      ft_zero = 0.0_dp

      zp = compute_vega_zero_point(vw, vf, fw, ft)
      call emit_f64('synth', 'vega_zp_norm', '-', 'Vega', fw(1), fw(5), vf(1), vf(5), 0.0_dp, 'zp', zp)
      zp = compute_vega_zero_point(vw, vf, fw, ft_zero)
      call emit_f64('synth', 'vega_zp_zero', '-', 'Vega', fw(1), fw(5), 0.0_dp, 0.0_dp, 0.0_dp, 'zp', zp)

      zp = compute_ab_zero_point(fw, ft)
      call emit_f64('synth', 'ab_zp_norm', '-', 'AB', fw(1), fw(5), 0.0_dp, 0.0_dp, 0.0_dp, 'zp', zp)
      fw_ab = [-100.0_dp, 0.0_dp, 4000.0_dp, 5000.0_dp]
      ft_ab = [0.5_dp, 0.5_dp, 1.0_dp, 0.0_dp]
      zp = compute_ab_zero_point(fw_ab, ft_ab)
      call emit_f64('synth', 'ab_zp_nonpos_w', '-', 'AB', fw_ab(1), fw_ab(2), fw_ab(3), fw_ab(4), 0.0_dp, 'zp', zp)
      zp = compute_ab_zero_point(fw, ft_zero)
      call emit_f64('synth', 'ab_zp_zero', '-', 'AB', fw(1), fw(5), 0.0_dp, 0.0_dp, 0.0_dp, 'zp', zp)

      zp = compute_ab_zero_point([subnorm_min, 4000.0_dp, 5000.0_dp], [0.5_dp, 1.0_dp, 0.0_dp])
      call emit_f64('synth', 'ab_zp_subnorm', '-', 'AB', subnorm_min, 4000.0_dp, 5000.0_dp, 0.0_dp, 0.0_dp, 'zp', zp)
      zp = compute_st_zero_point(fw, ft)
      call emit_f64('synth', 'st_zp_norm', '-', 'ST', fw(1), fw(5), 0.0_dp, 0.0_dp, 0.0_dp, 'zp', zp)
      zp = compute_st_zero_point(fw, ft_zero)
      call emit_f64('synth', 'st_zp_zero', '-', 'ST', fw(1), fw(5), 0.0_dp, 0.0_dp, 0.0_dp, 'zp', zp)

      ! calculate_synthetic sentinels & edges
      mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, sierr, sw, sf, fw, ft, 1.0e-5_dp, 'B.dat', .false., .false., '_tmp_sed_out', 1)
      call emit_f64('synth', 'syn_norm', '-', '-', 1.0e-5_dp, sf(3), 0.0_dp, 0.0_dp, 0.0_dp, 'mag', mag)
      mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, sierr, sw, sf, fw, ft, 0.0_dp, 'B.dat', .false., .false., '_tmp_sed_out', 1)
      call emit_f64('synth', 'syn_zp_zero', '-', '-', 0.0_dp, sf(3), 0.0_dp, 0.0_dp, 0.0_dp, 'mag', mag)
      mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, sierr, sw, sf, fw, ft, qnan_pos, 'B.dat', .false., .false., '_tmp_sed_out', 1)
      call emit_f64('synth', 'syn_zp_nan', '-', '-', qnan_pos, sf(3), 0.0_dp, 0.0_dp, 0.0_dp, 'mag', mag)
      mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, sierr, sw, [subnorm_min, subnorm_hi, 1.0e-315_dp, subnorm_min, 0.0_dp], fw, ft, 1.0e-5_dp, 'B.dat', .false., .false., '_tmp_sed_out', 1)
      call emit_f64('synth', 'syn_subnorm', '-', '-', subnorm_min, subnorm_hi, 1.0e-5_dp, 0.0_dp, 0.0_dp, 'mag', mag)
      mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, sierr, sw, [1.0_dp, qnan_pos, 1.0_dp, 1.0_dp, 1.0_dp], fw, ft, 1.0e-5_dp, 'B.dat', .false., .false., '_tmp_sed_out', 1)
      call emit_f64('synth', 'syn_nan_flux', '-', '-', qnan_pos, 1.0e-5_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'mag', mag)
      mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, sierr, sw, sf, fw, ft_zero, 1.0e-5_dp, 'B.dat', .false., .false., '_tmp_sed_out', 1)
      call emit_f64('synth', 'syn_zero_filt', '-', '-', 1.0e-5_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'mag', mag)
      mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, sierr, sw, [1.0_dp, pinf, 1.0_dp, 1.0_dp, 1.0_dp], fw, ft, 1.0e-5_dp, 'B.dat', .false., .false., '_tmp_sed_out', 1)
      call emit_f64('synth', 'syn_inf_flux', '-', '-', pinf, 1.0e-5_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'mag', mag)

      ! make_csv = .true. (sed_per_model = .false. AND .true.) + ES14.6 edge values
      ! Tests normal, 0, -0.0, 1e-100, 1e100, 5e-324, +Inf, -Inf, qNaN
      mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, sierr, &
         [3500.0_dp, 4000.0_dp, 4500.0_dp, 5000.0_dp, 5500.0_dp], &
         [neg_zero, 1.0e-100_dp, 1.0e100_dp, subnorm_min, pos_zero], &
         fw, [0.0_dp, 1.0_dp, 0.5_dp, 0.25_dp, 0.0_dp], 1.0e-5_dp, &
         'EdgeA.dat', .true., .false., '_tmp_sed_out', 7)
      call emit_f64('sedcsv', 'csv_edgeA_mag', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'mag', mag)
      call dump_and_delete_csv('edgeA', '_tmp_sed_out/EdgeA_SED.csv')

      mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, sierr, &
         [3500.0_dp, 4000.0_dp, 4500.0_dp, 5000.0_dp, 5500.0_dp], &
         [pinf, ninf, qnan_pos, 1.2345675e-5_dp, -9.8765435e12_dp], &
         fw, [0.0_dp, 1.0_dp, 0.5_dp, 0.25_dp, 0.0_dp], 1.0e-5_dp, &
         'EdgeB.dat', .true., .true., '_tmp_sed_out', 42)
      call emit_f64('sedcsv', 'csv_edgeB_mag', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'mag', mag)
      call dump_and_delete_csv('edgeB_m42', '_tmp_sed_out/EdgeB_SED_00000042.csv')

      mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, sierr, &
         [3500.0_dp, 4000.0_dp, 4500.0_dp, 5000.0_dp, 5500.0_dp], &
         [-1.0e-100_dp, -1.0e100_dp, qnan_neg, -subnorm_min, tin], &
         fw, [0.0_dp, 1.0_dp, 0.5_dp, 0.25_dp, 0.0_dp], 1.0e-5_dp, &
         'EdgeC.dat', .true., .false., '_tmp_sed_out', 9)
      call emit_f64('sedcsv', 'csv_edgeC_mag', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'mag', mag)
      call dump_and_delete_csv('edgeC', '_tmp_sed_out/EdgeC_SED.csv')
   end subroutine run_synthetic_and_csv_oracles

   subroutine run_interp3d_oracles()
      ! Tests hermite_tensor_interp3d (and compute_derivatives_at_point + h00..h11)
      ! and trilinear_interp over 1x1x1, 2x2x2, 4x3x2, dummy axes, log/linear threshold, negative log NaN fallback, edges
      real(dp) :: x1(1), y1(1), z1(1), f1(1,1,1)
      real(dp) :: x2(2), y2(2), z2(2), f2(2,2,2), gd0(2), gd999(2), gdm999(2)
      real(dp) :: x4(4), y3(3), z2b(2), f432(4,3,2), val, tin, thuge
      integer :: ix, iy, iz
      tin = tiny(1.0_dp)
      thuge = huge(1.0_dp)

      x1 = [5000.0_dp]; y1 = [4.0_dp]; z1 = [0.0_dp]; f1(1,1,1) = 1.2345e6_dp
      val = hermite_tensor_interp3d(5500.0_dp, 3.5_dp, -0.5_dp, x1, y1, z1, f1)
      call emit_f64('herm3', 'n111', '-', '-', 5500.0_dp, 3.5_dp, -0.5_dp, 0.0_dp, 0.0_dp, 'val', val)

      x2 = [4000.0_dp, 6000.0_dp]; y2 = [2.0_dp, 4.0_dp]; z2 = [-1.0_dp, 0.5_dp]
      gd0 = [0.0_dp, 0.0_dp]; gd999 = [999.0_dp, 999.0_dp]; gdm999 = [-999.0_dp, -999.0_dp]
      do ix = 1, 2; do iy = 1, 2; do iz = 1, 2
         f2(ix,iy,iz) = real(100*ix + 10*iy + iz, dp)
      end do; end do; end do

      val = hermite_tensor_interp3d(4750.0_dp, 2.5_dp, 0.0_dp, x2, y2, z2, f2)
      call emit_f64('herm3', 'n222_int', '-', '-', 4750.0_dp, 2.5_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'val', val)
      val = hermite_tensor_interp3d(4750.0_dp, 99.0_dp, -99.0_dp, x2, gd0, gd999, f2)
      call emit_f64('herm3', 'n222_dummy', '-', '-', 4750.0_dp, 99.0_dp, -99.0_dp, 0.0_dp, 0.0_dp, 'val', val)
      val = hermite_tensor_interp3d(pinf, 2.5_dp, 0.0_dp, x2, y2, z2, f2)
      call emit_f64('herm3', 'n222_pinf', '-', '-', pinf, 2.5_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'val', val)
      val = hermite_tensor_interp3d(qnan_pos, 2.5_dp, 0.0_dp, x2, y2, z2, f2)
      call emit_f64('herm3', 'n222_qnan', '-', '-', qnan_pos, 2.5_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'val', val)
      val = hermite_tensor_interp3d(neg_zero, 2.5_dp, 0.0_dp, x2, y2, z2, f2)
      call emit_f64('herm3', 'n222_neg_zero', '-', '-', neg_zero, 2.5_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'val', val)

      ! 4x3x2 centered stencil differences + subnormal/huge
      x4 = [3500.0_dp, 5000.0_dp, 7500.0_dp, 12000.0_dp]
      y3 = [1.5_dp, 3.0_dp, 4.5_dp]
      z2b = [-1.0_dp, 0.5_dp]
      do ix = 1, 4; do iy = 1, 3; do iz = 1, 2
         f432(ix,iy,iz) = (x4(ix)/5000.0_dp)**2 * (1.0_dp + 0.1_dp*y3(iy)) * (2.0_dp + z2b(iz))
      end do; end do; end do
      val = hermite_tensor_interp3d(6250.0_dp, 3.25_dp, -0.25_dp, x4, y3, z2b, f432)
      call emit_f64('herm3', 'n432_mid', '-', '-', 6250.0_dp, 3.25_dp, -0.25_dp, 0.0_dp, 0.0_dp, 'val', val)
      val = hermite_tensor_interp3d(2000.0_dp, 0.5_dp, 2.0_dp, x4, y3, z2b, f432)
      call emit_f64('herm3', 'n432_clamp', '-', '-', 2000.0_dp, 0.5_dp, 2.0_dp, 0.0_dp, 0.0_dp, 'val', val)

      f2 = subnorm_hi
      f2(2,2,2) = subnorm_min
      val = hermite_tensor_interp3d(5000.0_dp, 3.0_dp, -0.25_dp, x2, y2, z2, f2)
      call emit_f64('herm3', 'n222_subnorm', '-', '-', 5000.0_dp, 3.0_dp, -0.25_dp, 0.0_dp, 0.0_dp, 'val', val)

      ! trilinear_interp (positive > tiny -> log-exp, <= tiny -> linear, negative corner -> log NaN -> linear fallback)
      val = trilinear_interp(6250.0_dp, 3.25_dp, -0.25_dp, x4, y3, z2b, f432)
      call emit_f64('trilin3', 'n432_log', '-', '-', 6250.0_dp, 3.25_dp, -0.25_dp, 0.0_dp, 0.0_dp, 'val', val)

      f2 = 0.0_dp
      f2(1,1,1) = 1.0e-35_dp
      f2(2,2,2) = 1.0e-35_dp
      val = trilinear_interp(5000.0_dp, 3.0_dp, -0.25_dp, x2, y2, z2, f2)
      call emit_f64('trilin3', 'n222_tiny_lin', '-', '-', 5000.0_dp, 3.0_dp, -0.25_dp, 0.0_dp, 0.0_dp, 'val', val)

      f2 = 2.0_dp
      f2(1,1,1) = -1.0_dp
      val = trilinear_interp(5000.0_dp, 3.0_dp, -0.25_dp, x2, y2, z2, f2)
      call emit_f64('trilin3', 'n222_neg_corner', '-', '-', 5000.0_dp, 3.0_dp, -0.25_dp, 0.0_dp, 0.0_dp, 'val', val)

      f2 = 2.0_dp
      val = trilinear_interp(5000.0_dp, 99.0_dp, -99.0_dp, x2, gd0, gdm999, f2)
      call emit_f64('trilin3', 'n222_dummy', '-', '-', 5000.0_dp, 99.0_dp, -99.0_dp, 0.0_dp, 0.0_dp, 'val', val)
      val = trilinear_interp(pinf, ninf, qnan_pos, x2, y2, z2, f2)
      call emit_f64('trilin3', 'n222_inf_nan', '-', '-', pinf, ninf, qnan_pos, 0.0_dp, 0.0_dp, 'val', val)
      f2 = subnorm_min
      val = trilinear_interp(5000.0_dp, 3.0_dp, -0.25_dp, x2, y2, z2, f2)
      call emit_f64('trilin3', 'n222_subnorm', '-', '-', 5000.0_dp, 3.0_dp, -0.25_dp, 0.0_dp, 0.0_dp, 'val', val)
   end subroutine run_interp3d_oracles

   subroutine run_loader_oracles()
      type(Colors_General_Info), pointer :: rq, custom_rq
      integer :: h, h2, lierr, nstr, n_lu, i
      character(len=100), allocatable :: str_list(:), lu_names(:)
      real, allocatable :: lu_tbl(:,:)
      real(dp), allocatable :: lu_logg(:), lu_meta(:), lu_teff(:), vw(:), vf(:), fw(:), ft(:), sw(:), sf(:)
      character(len=64) :: tag

      h = alloc_colors_handle(lierr)
      if (lierr /= 0) stop 20
      call colors_ptr(h, rq, lierr)
      if (lierr /= 0) stop 20
      h2 = alloc_colors_handle(lierr)
      if (lierr /= 0) stop 20
      call colors_ptr(h2, custom_rq, lierr)
      if (lierr /= 0) stop 20

      ! read_strings_from_file on ./fixtures/filters_multi
      rq%instrument = './fixtures/filters_multi'
      call read_strings_from_file(rq, str_list, nstr, lierr)
      if (lierr /= 0) stop 21
      call emit_i64('readstr', 'filters_multi', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'count', int(nstr, int64))
      do i = 1, nstr
         write(tag, '("band_",i0)') i
         call emit_str('readstr', 'filters_multi', '-', '-', trim(tag), str_list(i))
         if (allocated(fw)) deallocate(fw); if (allocated(ft)) deallocate(ft)
         call load_filter('./fixtures/filters_multi/' // trim(str_list(i)), fw, ft)
         call emit_i64('loadfilt', trim(str_list(i)), '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'len', int(size(fw), int64))
         call emit_f64('loadfilt', trim(str_list(i)), '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'w1', fw(1))
         call emit_f64('loadfilt', trim(str_list(i)), '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'wlast', fw(size(fw)))
         call emit_f64('loadfilt', trim(str_list(i)), '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'tmid', ft((size(ft)+1)/2))
      end do

      ! load_vega_sed on 3-col CSV and headerless D-exponent file
      call load_vega_sed('./fixtures/vega_flam_mini.csv', vw, vf)
      call emit_i64('loadvega', 'vega_flam_mini', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'len', int(size(vw), int64))
      call emit_f64('loadvega', 'vega_flam_mini', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'w1', vw(1))
      call emit_f64('loadvega', 'vega_flam_mini', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'flast', vf(size(vf)))

      if (allocated(vw)) deallocate(vw); if (allocated(vf)) deallocate(vf)
      call load_vega_sed('./fixtures/vega_sed_mini.txt', vw, vf)
      call emit_i64('loadvega', 'vega_sed_mini', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'len', int(size(vw), int64))
      call emit_f64('loadvega', 'vega_sed_mini', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'w1', vw(1))
      call emit_f64('loadvega', 'vega_sed_mini', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'flast', vf(size(vf)))

      ! load_lookup_table on grid_432, grid_files_stencil (aliases), bbody_1d (#file_name, teff CRLF)
      call load_lookup_table('./fixtures/grid_432/lookup_table.csv', lu_tbl, lu_names, lu_logg, lu_meta, lu_teff)
      n_lu = size(lu_teff)
      call emit_i64('loadtbl', 'grid_432', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'nrows', int(n_lu, int64))
      call emit_str('loadtbl', 'grid_432', '-', '-', 'row1_file', lu_names(1))
      call emit_f64('loadtbl', 'grid_432', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'row1_teff', lu_teff(1))
      call emit_f64('loadtbl', 'grid_432', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'row_last_meta', lu_meta(n_lu))

      if (allocated(lu_tbl)) deallocate(lu_tbl)
      if (allocated(lu_names)) deallocate(lu_names)
      if (allocated(lu_logg)) deallocate(lu_logg)
      if (allocated(lu_meta)) deallocate(lu_meta)
      if (allocated(lu_teff)) deallocate(lu_teff)
      call load_lookup_table('./fixtures/grid_files_stencil/lookup_table.csv', lu_tbl, lu_names, lu_logg, lu_meta, lu_teff)
      call emit_i64('loadtbl', 'grid_files_aliases', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'nrows', int(size(lu_teff), int64))
      call emit_f64('loadtbl', 'grid_files_aliases', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'row1_logg', lu_logg(1))
      call emit_f64('loadtbl', 'grid_files_aliases', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'row1_meta', lu_meta(1))

      if (allocated(lu_tbl)) deallocate(lu_tbl)
      if (allocated(lu_names)) deallocate(lu_names)
      if (allocated(lu_logg)) deallocate(lu_logg)
      if (allocated(lu_meta)) deallocate(lu_meta)
      if (allocated(lu_teff)) deallocate(lu_teff)
      call load_lookup_table('./fixtures/bbody_1d/lookup_table.csv', lu_tbl, lu_names, lu_logg, lu_meta, lu_teff)
      call emit_i64('loadtbl', 'bbody_1d_crlf', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'nrows', int(size(lu_teff), int64))
      call emit_str('loadtbl', 'bbody_1d_crlf', '-', '-', 'row1_file', lu_names(1))
      call emit_f64('loadtbl', 'bbody_1d_crlf', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'row1_teff', lu_teff(1))
      call emit_f64('loadtbl', 'bbody_1d_crlf', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'row1_logg_def', lu_logg(1))
      call emit_f64('loadtbl', 'bbody_1d_crlf', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'row1_meta_def', lu_meta(1))

      ! load_sed (1-line header & 2-line header)
      call load_sed('./fixtures/grid_files_stencil/m_t0_g0_m0.txt', 1, sw, sf)
      call emit_i64('loadsed', 'm000_7pt', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'len', int(size(sw), int64))
      call emit_f64('loadsed', 'm000_7pt', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'f1', sf(1))
      call emit_f64('loadsed', 'm000_7pt', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'flast', sf(size(sf)))

      if (allocated(sw)) deallocate(sw); if (allocated(sf)) deallocate(sf)
      call load_sed('./fixtures/grid_files_stencil/m_t3_g2_m1.txt', 24, sw, sf)
      call emit_i64('loadsed', 'm321_8pt_2hdr', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'len', int(size(sw), int64))
      call emit_f64('loadsed', 'm321_8pt_2hdr', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'f5', sf(5))

      ! load_flux_cube binary round-trip on grid_432 and bbody_1d
      call load_flux_cube(custom_rq, './fixtures/grid_432')
      if (.not. custom_rq%cube_loaded) stop 22
      call emit_i64('loadflux', 'grid_432', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'nt', int(size(custom_rq%cube_teff_grid), int64))
      call emit_i64('loadflux', 'grid_432', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'ng', int(size(custom_rq%cube_logg_grid), int64))
      call emit_i64('loadflux', 'grid_432', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'nm', int(size(custom_rq%cube_meta_grid), int64))
      call emit_i64('loadflux', 'grid_432', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'nlam', int(size(custom_rq%cube_wavelengths), int64))
      call emit_f64('loadflux', 'grid_432', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'f_1111', custom_rq%cube_flux(1,1,1,1))
      call emit_f64('loadflux', 'grid_432', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'f_4328', custom_rq%cube_flux(4,3,2,8))
      call emit_f64('loadflux', 'grid_432', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'f_2314', custom_rq%cube_flux(2,3,1,4))

      custom_rq%cube_loaded = .false.
      if (allocated(custom_rq%cube_flux)) deallocate(custom_rq%cube_flux)
      if (allocated(custom_rq%cube_teff_grid)) deallocate(custom_rq%cube_teff_grid)
      if (allocated(custom_rq%cube_logg_grid)) deallocate(custom_rq%cube_logg_grid)
      if (allocated(custom_rq%cube_meta_grid)) deallocate(custom_rq%cube_meta_grid)
      if (allocated(custom_rq%cube_wavelengths)) deallocate(custom_rq%cube_wavelengths)

      call load_flux_cube(custom_rq, './fixtures/bbody_1d')
      if (.not. custom_rq%cube_loaded) stop 23
      call emit_i64('loadflux', 'bbody_1d', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'nt', int(size(custom_rq%cube_teff_grid), int64))
      call emit_i64('loadflux', 'bbody_1d', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'ng', int(size(custom_rq%cube_logg_grid), int64))
      call emit_f64('loadflux', 'bbody_1d', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'g1', custom_rq%cube_logg_grid(1))
      call emit_f64('loadflux', 'bbody_1d', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'f_4118', custom_rq%cube_flux(4,1,1,8))

      call free_colors_handle(h2)
      call free_colors_handle(h)
   end subroutine run_loader_oracles

   subroutine run_kurucz_wide_oracles()
      ! Tests built-in Kurucz2003all + Johnson & GAIA across Vega/AB/ST and Hermite/Linear/KNN
      type(Colors_General_Info), pointer :: rq
      integer :: h, hierr, ncols, i, j, c_idx, m_idx, lam_idx(5)
      character(len=80), allocatable :: names(:)
      real(dp), allocatable :: vals(:), wv(:), fl(:)
      character(len=32) :: cids(8), msys_list(3), insts(2)
      real(dp) :: pts_t(8), pts_g(8), pts_m(8), pts_r(8), pts_d(8)
      character(len=16) :: lam_lbl

      cids = ['solar_ms   ', 'cool_giant ', 'hot_b_star ', 'metal_poor ', &
              'metal_rich ', 'missing_ed ', 'clamp_oob  ', 'edge_r_zero']
      pts_t = [5778.0_dp, 3600.0_dp, 22000.0_dp, 5200.0_dp, 6500.0_dp, 25000.0_dp, 3000.0_dp, 5778.0_dp]
      pts_g = [4.44_dp, 0.5_dp, 4.0_dp, 3.8_dp, 4.5_dp, 2.0_dp, 6.0_dp, 4.44_dp]
      pts_m = [0.0_dp, -1.5_dp, 0.2_dp, -2.5_dp, 0.5_dp, 0.0_dp, 1.0_dp, 0.0_dp]
      pts_r = [R_sun, 80.0_dp*R_sun, 4.0_dp*R_sun, 1.5_dp*R_sun, 1.1_dp*R_sun, 10.0_dp*R_sun, R_sun, 0.0_dp]
      pts_d = [d_10pc, d_10pc, 2.0_dp*d_10pc, d_10pc, 0.5_dp*d_10pc, d_10pc, d_10pc, d_10pc]
      msys_list = ['Vega', 'AB  ', 'ST  ']
      insts = ['Johnson', 'GAIA   ']
      lam_idx = [1, 300, 600, 900, 1199]

      ! Direct SED construction sweep across Hermite, Linear, KNN on Kurucz2003all
      h = alloc_colors_handle(hierr)
      call colors_ptr(h, rq, hierr)
      rq%use_colors = .true.
      rq%instrument = 'data/colors_data/filters/Generic/Johnson'
      rq%stellar_atm = 'data/colors_data/stellar_models/Kurucz2003all'
      rq%vega_sed = 'data/colors_data/stellar_models/vega_flam.csv'
      call colors_setup_tables(h, hierr)
      if (hierr /= 0) stop 30

      do c_idx = 1, 8
         if (allocated(wv)) deallocate(wv); if (allocated(fl)) deallocate(fl)
         call construct_sed_hermite(rq, pts_t(c_idx), pts_g(c_idx), pts_m(c_idx), pts_r(c_idx), pts_d(c_idx), &
            rq%stellar_atm, wv, fl)
         do i = 1, 5
            write(lam_lbl, '("lam_",i0)') lam_idx(i)
            call emit_f64('kurucz_sed', trim(cids(c_idx)), 'Hermite', '-', pts_t(c_idx), pts_g(c_idx), pts_m(c_idx), &
               pts_r(c_idx), pts_d(c_idx), trim(lam_lbl), fl(lam_idx(i)))
         end do

         if (allocated(wv)) deallocate(wv); if (allocated(fl)) deallocate(fl)
         call construct_sed_linear(rq, pts_t(c_idx), pts_g(c_idx), pts_m(c_idx), pts_r(c_idx), pts_d(c_idx), &
            rq%stellar_atm, wv, fl)
         do i = 1, 5
            write(lam_lbl, '("lam_",i0)') lam_idx(i)
            call emit_f64('kurucz_sed', trim(cids(c_idx)), 'Linear', '-', pts_t(c_idx), pts_g(c_idx), pts_m(c_idx), &
               pts_r(c_idx), pts_d(c_idx), trim(lam_lbl), fl(lam_idx(i)))
         end do

         if (allocated(wv)) deallocate(wv); if (allocated(fl)) deallocate(fl)
         call construct_sed_knn(rq, pts_t(c_idx), pts_g(c_idx), pts_m(c_idx), pts_r(c_idx), pts_d(c_idx), &
            rq%stellar_atm, wv, fl)
         do i = 1, 5
            write(lam_lbl, '("lam_",i0)') lam_idx(i)
            call emit_f64('kurucz_sed', trim(cids(c_idx)), 'Knn', '-', pts_t(c_idx), pts_g(c_idx), pts_m(c_idx), &
               pts_r(c_idx), pts_d(c_idx), trim(lam_lbl), fl(lam_idx(i)))
         end do
      end do
      call free_colors_handle(h)

      ! Full colors_setup_tables + data_for_colors_history_columns across Johnson & GAIA x {Vega, AB, ST}
      do i = 1, 2
         do m_idx = 1, 3
            h = alloc_colors_handle(hierr)
            call colors_ptr(h, rq, hierr)
            rq%use_colors = .true.
            if (i == 1) then
               rq%instrument = 'data/colors_data/filters/Generic/Johnson'
            else
               rq%instrument = 'data/colors_data/filters/GAIA/GAIA'
            end if
            rq%stellar_atm = 'data/colors_data/stellar_models/Kurucz2003all'
            rq%vega_sed = 'data/colors_data/stellar_models/vega_flam.csv'
            rq%mag_system = trim(msys_list(m_idx))
            call colors_setup_tables(h, hierr)
            call colors_setup_hooks(h, hierr)
            ncols = how_many_colors_history_columns(h)
            allocate(names(ncols), vals(ncols))
            call emit_i64('kurucz_hist', trim(insts(i)), 'Hermite', trim(msys_list(m_idx)), &
               0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'ncols', int(ncols, int64))

            do c_idx = 1, 8
               names = ''; vals = 0.0_dp
               call data_for_colors_history_columns(pts_t(c_idx), pts_g(c_idx), pts_r(c_idx), pts_m(c_idx), c_idx, &
                  h, ncols, names, vals, hierr)
               do j = 1, ncols
                  call emit_f64('kurucz_hist_' // trim(insts(i)), trim(cids(c_idx)), 'Hermite', &
                     trim(msys_list(m_idx)), pts_t(c_idx), pts_g(c_idx), pts_m(c_idx), &
                     pts_r(c_idx), d_10pc, trim(names(j)), vals(j))
               end do
            end do

            ! Also test t_eff = 0, t_eff < 0, and t_eff = NaN in colors_history
            if (i == 1 .and. m_idx == 1) then
               call data_for_colors_history_columns(0.0_dp, 4.44_dp, R_sun, 0.0_dp, 1, h, ncols, names, vals, hierr)
               call emit_i64('kurucz_hist_edge', 'teff_zero', 'Hermite', 'Vega', 0.0_dp, 4.44_dp, 0.0_dp, R_sun, d_10pc, 'ierr', int(hierr, int64))
               call emit_f64('kurucz_hist_edge', 'teff_zero', 'Hermite', 'Vega', 0.0_dp, 4.44_dp, 0.0_dp, R_sun, d_10pc, 'B', vals(4))

               call data_for_colors_history_columns(-100.0_dp, 4.44_dp, R_sun, 0.0_dp, 1, h, ncols, names, vals, hierr)
               call emit_i64('kurucz_hist_edge', 'teff_neg', 'Hermite', 'Vega', -100.0_dp, 4.44_dp, 0.0_dp, R_sun, d_10pc, 'ierr', int(hierr, int64))
               call emit_f64('kurucz_hist_edge', 'teff_neg', 'Hermite', 'Vega', -100.0_dp, 4.44_dp, 0.0_dp, R_sun, d_10pc, 'Mag_bol', vals(1))
               call emit_f64('kurucz_hist_edge', 'teff_neg', 'Hermite', 'Vega', -100.0_dp, 4.44_dp, 0.0_dp, R_sun, d_10pc, 'B', vals(4))
            end if

            deallocate(names, vals)
            call free_colors_handle(h)
         end do
      end do
   end subroutine run_kurucz_wide_oracles

   subroutine run_fixture_cube_and_file_oracles()
      ! Exercises compact 4x3x2 cube, 4x3x2 file-stencil (with mismatched 8pt grid & load_sed_cached hits),
      ! bbody 1D cube (#file_name, teff CRLF, dummy logg/meta), bbody 1D file-stencil, and filters_multi.
      type(Colors_General_Info), pointer :: rq
      integer :: h, hierr, ncols, i, j, c_idx
      character(len=80), allocatable :: names(:)
      real(dp), allocatable :: vals(:), wv(:), fl(:)
      character(len=32) :: f_dirs(4), f_tags(4), vega_files(2)
      real(dp) :: qt(3), qg(3), qm(3)

      f_dirs = [character(len=32) :: './fixtures/grid_432', './fixtures/grid_files_stencil', &
                './fixtures/bbody_1d', './fixtures/bbody_1d_nocube']
      f_tags = [character(len=32) :: 'grid432_cube', 'grid432_files', 'bbody1d_cube', 'bbody1d_files']
      vega_files = [character(len=32) :: './fixtures/vega_flam_mini.csv', './fixtures/vega_sed_mini.txt']

      ! Note qt(1) evaluates lower region first (loads 7pt fallback_wavelengths cleanly),
      ! qt(2) hits (3,2,1) in grid_files_stencil forcing 8pt -> 7pt interp_linear_internal,
      ! qt(3) hits exact node (tests KNN dist == 0 -> 1e-10 floor).
      qt = [4200.0_dp, 9500.0_dp, 5000.0_dp]
      qg = [2.5_dp, 4.0_dp, 3.0_dp]
      qm = [-0.25_dp, 0.1_dp, -1.0_dp]

      do i = 1, 4
         h = alloc_colors_handle(hierr)
         call colors_ptr(h, rq, hierr)
         rq%use_colors = .true.
         rq%instrument = './fixtures/filters_multi'
         rq%stellar_atm = trim(f_dirs(i))
         rq%vega_sed = trim(vega_files(merge(1, 2, mod(i, 2) == 1)))
         rq%mag_system = 'Vega'
         call colors_setup_tables(h, hierr)
         if (hierr /= 0) stop 40
         ncols = how_many_colors_history_columns(h)
         allocate(names(ncols), vals(ncols))

         do c_idx = 1, 3
            if (allocated(wv)) deallocate(wv); if (allocated(fl)) deallocate(fl)
            call construct_sed_hermite(rq, qt(c_idx), qg(c_idx), qm(c_idx), R_sun, d_10pc, rq%stellar_atm, wv, fl)
            call emit_f64('fix_sed', trim(f_tags(i)), 'Hermite', '-', qt(c_idx), qg(c_idx), qm(c_idx), R_sun, d_10pc, 'f1', fl(1))
            call emit_f64('fix_sed', trim(f_tags(i)), 'Hermite', '-', qt(c_idx), qg(c_idx), qm(c_idx), R_sun, d_10pc, 'f4', fl(4))
            call emit_f64('fix_sed', trim(f_tags(i)), 'Hermite', '-', qt(c_idx), qg(c_idx), qm(c_idx), R_sun, d_10pc, 'flast', fl(size(fl)))

            if (i <= 2) then
               ! Skip 1D bbody (ng=1, nm=1) with trilinear_interp_vector since upstream
               ! linear_interp.f90:215-222 reads f_values_4d(..., i_y+1, i_z+1, lam) OOB.
               if (allocated(wv)) deallocate(wv); if (allocated(fl)) deallocate(fl)
               call construct_sed_linear(rq, qt(c_idx), qg(c_idx), qm(c_idx), R_sun, d_10pc, rq%stellar_atm, wv, fl)
               call emit_f64('fix_sed', trim(f_tags(i)), 'Linear', '-', qt(c_idx), qg(c_idx), qm(c_idx), R_sun, d_10pc, 'f1', fl(1))
               call emit_f64('fix_sed', trim(f_tags(i)), 'Linear', '-', qt(c_idx), qg(c_idx), qm(c_idx), R_sun, d_10pc, 'f4', fl(4))
            end if

            if (allocated(wv)) deallocate(wv); if (allocated(fl)) deallocate(fl)
            call construct_sed_knn(rq, qt(c_idx), qg(c_idx), qm(c_idx), R_sun, d_10pc, rq%stellar_atm, wv, fl)
            call emit_f64('fix_sed', trim(f_tags(i)), 'Knn', '-', qt(c_idx), qg(c_idx), qm(c_idx), R_sun, d_10pc, 'f1', fl(1))
            call emit_f64('fix_sed', trim(f_tags(i)), 'Knn', '-', qt(c_idx), qg(c_idx), qm(c_idx), R_sun, d_10pc, 'f4', fl(4))

            call data_for_colors_history_columns(qt(c_idx), qg(c_idx), R_sun, qm(c_idx), c_idx, h, ncols, names, vals, hierr)
            do j = 1, ncols
               call emit_f64('fix_hist_' // trim(f_tags(i)), 'p' // char(48+c_idx), 'Hermite', 'Vega', &
                  qt(c_idx), qg(c_idx), qm(c_idx), R_sun, d_10pc, trim(names(j)), vals(j))
            end do
         end do

         ! Repeat p1 on file paths to test load_sed_cached cache-hit + stencil cache-hit
         if (mod(i, 2) == 0) then
            if (allocated(wv)) deallocate(wv); if (allocated(fl)) deallocate(fl)
            call construct_sed_hermite(rq, qt(1), qg(1), qm(1), R_sun, d_10pc, rq%stellar_atm, wv, fl)
            call emit_f64('fix_sed', trim(f_tags(i)) // '_cachehit', 'Hermite', '-', qt(1), qg(1), qm(1), R_sun, d_10pc, 'f1', fl(1))
         end if

         deallocate(names, vals)
         call free_colors_handle(h)
      end do
   end subroutine run_fixture_cube_and_file_oracles

   subroutine run_inlist_and_setup_oracles()
      ! Exercises alloc_colors_handle_using_inlist + read_namelist + read_controls_file +
      ! set_default_controls + store_controls + recursive extra_colors_inlist + disabled use_colors
      type(Colors_General_Info), pointer :: rq
      integer :: h, hierr, ncols, k
      character(len=80), allocatable :: names(:)
      real(dp), allocatable :: vals(:)

      ! 1) Defaults (empty inlist)
      h = alloc_colors_handle_using_inlist('', hierr)
      if (hierr /= 0) stop 50
      call colors_ptr(h, rq, hierr)
      ncols = how_many_colors_history_columns(h)
      call emit_i64('inlist_meta', 'default_inlist', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'ncols', int(ncols, int64))
      call emit_f64('inlist_meta', 'default_inlist', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'distance', rq%distance)
      call emit_f64('inlist_meta', 'default_inlist', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'z_over_x_ref', rq%z_over_x_ref)
      call emit_str('inlist_meta', 'default_inlist', '-', '-', 'mag_system', rq%mag_system)
      call free_colors_handle(h)

      ! 2) Disabled inlist
      h = alloc_colors_handle_using_inlist('./fixtures/inlist_disabled', hierr)
      if (hierr /= 0) stop 51
      ncols = how_many_colors_history_columns(h)
      call emit_i64('inlist_meta', 'disabled_inlist', '-', '-', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'ncols', int(ncols, int64))
      call free_colors_handle(h)

      ! 3) Recursive inlist_main -> inlist_extra1 -> inlist_extra2
      h = alloc_colors_handle_using_inlist('./fixtures/inlist_main', hierr)
      if (hierr /= 0) stop 52
      call colors_ptr(h, rq, hierr)
      ncols = how_many_colors_history_columns(h)
      call emit_i64('inlist_meta', 'recursive_inlist', '-', trim(rq%mag_system), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
         'ncols', int(ncols, int64))
      call emit_f64('inlist_meta', 'recursive_inlist', '-', trim(rq%mag_system), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
         'distance', rq%distance)
      call emit_f64('inlist_meta', 'recursive_inlist', '-', trim(rq%mag_system), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
         'z_over_x_ref', rq%z_over_x_ref)
      call emit_str('inlist_meta', 'recursive_inlist', '-', trim(rq%mag_system), 'mag_system', rq%mag_system)

      allocate(names(ncols), vals(ncols))
      call data_for_colors_history_columns(5800.0_dp, 3.5_dp, R_sun, -0.1_dp, 99, h, ncols, names, vals, hierr)
      do k = 1, ncols
         call emit_f64('inlist_eval', 'recursive_st', 'Hermite', trim(rq%mag_system), &
            5800.0_dp, 3.5_dp, -0.1_dp, R_sun, rq%distance, trim(names(k)), vals(k))
      end do
      deallocate(names, vals)
      call free_colors_handle(h)
   end subroutine run_inlist_and_setup_oracles

end program gen_colors_oracles_r2
