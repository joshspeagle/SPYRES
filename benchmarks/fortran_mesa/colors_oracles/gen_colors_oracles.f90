! SPDX-License-Identifier: GPL-3.0-or-later
! Generate exact 64-bit IEEE-754 hex oracles from compiled MESA 26.4.1
! `libcolors.a` (#1286, #1156, #1157).

program gen_colors_oracles
   use, intrinsic :: iso_fortran_env, only: int64
   use const_def, only: dp, R_sun => Rsun, mesa_dir
   use const_lib, only: const_init
   use colors_def
   use colors_lib
   use colors_utils, only: dilute_flux, trapezoidal_integration, simpson_integration, &
      load_vega_sed, load_filter, load_lookup_table, load_sed, remove_dat, basename, &
      resolve_path, read_strings_from_file, load_flux_cube, build_unique_grids, &
      build_grid_to_lu_map, find_containing_cell, find_interval, find_nearest_point, &
      find_bracket_index, load_stencil, load_sed_cached, interp_linear_internal
   use bolometric, only: calculate_bolometric
   use synthetic, only: calculate_synthetic, compute_vega_zero_point, &
      compute_ab_zero_point, compute_st_zero_point
   use hermite_interp, only: construct_sed_hermite, hermite_tensor_interp3d
   use linear_interp, only: construct_sed_linear, trilinear_interp
   use knn_interp, only: construct_sed_knn, interpolate_array
   use colors_history, only: how_many_colors_history_columns, data_for_colors_history_columns
   implicit none

   character(len=512) :: out_path, mesa_dir_env, sdk_ver_env
   integer :: io, ierr, row_id
   real(dp) :: qnan_pos, qnan_neg, pinf, ninf, neg_zero, pos_zero

   row_id = 0
   qnan_pos = transfer(int(z'7FF8000000000000', int64), 0.0_dp)
   qnan_neg = transfer(int(z'FFF8000000000000', int64), 0.0_dp)
   pinf = transfer(int(z'7FF0000000000000', int64), 0.0_dp)
   ninf = transfer(int(z'FFF0000000000000', int64), 0.0_dp)
   pos_zero = 0.0_dp
   neg_zero = transfer(int(z'8000000000000000', int64), 0.0_dp)

   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_colors_oracles.tsv'
   end if

   call get_environment_variable('MESA_DIR', mesa_dir_env)
   if (len_trim(mesa_dir_env) == 0) mesa_dir_env = '../../../../mesa'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver_env)
   if (len_trim(sdk_ver_env) == 0) sdk_ver_env = 'unknown'

   call const_init(trim(mesa_dir_env), ierr)
   if (ierr /= 0) stop 1
   call colors_init(.false., '', ierr)
   if (ierr /= 0) stop 1

   open(newunit=io, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 2

   write(io, '(a)') '# SPYRES MESA 26.4.1 colors oracle vectors (#1286)'
   write(io, '(a)') '# mesa_version: r26.4.1'
   write(io, '(a)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(io, '(a)') '# mesasdk_version: ' // trim(sdk_ver_env)
   write(io, '(a)') '# math_backend: CRMATH'
   write(io, '(a)') 'row_id' // char(9) // 'section' // char(9) // 'case_label' // char(9) // &
      'in1_hex' // char(9) // 'in2_hex' // char(9) // 'in3_hex' // char(9) // 'in4_hex' // &
      char(9) // 'out_name' // char(9) // 'raw_bits_hex' // char(9) // 'decimal'

   call run_utils_oracles()
   call run_interp_oracles()
   call run_bolometric_oracles()
   call run_synthetic_oracles()
   call run_history_and_mesa_oracles()

   close(io)
   call colors_shutdown()

contains

   function f64_hex(x) result(s)
      real(dp), intent(in) :: x
      character(len=18) :: s
      integer(int64) :: bits
      bits = transfer(x, 0_int64)
      write(s, '("0x", Z16.16)') bits
   end function f64_hex

   function i64_hex(k) result(s)
      integer(int64), intent(in) :: k
      character(len=18) :: s
      write(s, '("0x", Z16.16)') k
   end function i64_hex

   subroutine emit_f64(sec, label, in1, in2, in3, in4, oname, val)
      character(len=*), intent(in) :: sec, label, oname
      real(dp), intent(in) :: in1, in2, in3, in4, val
      character(len=40) :: dec
      row_id = row_id + 1
      write(dec, '(ES24.16E3)') val
      write(io, '(I0,9(A,A))') row_id, &
         char(9), trim(sec), &
         char(9), trim(label), &
         char(9), f64_hex(in1), &
         char(9), f64_hex(in2), &
         char(9), f64_hex(in3), &
         char(9), f64_hex(in4), &
         char(9), trim(oname), &
         char(9), f64_hex(val), &
         char(9), trim(adjustl(dec))
   end subroutine emit_f64

   subroutine emit_i64(sec, label, in1, in2, in3, in4, oname, val)
      character(len=*), intent(in) :: sec, label, oname
      real(dp), intent(in) :: in1, in2, in3, in4
      integer(int64), intent(in) :: val
      character(len=32) :: dec
      row_id = row_id + 1
      write(dec, '(I0)') val
      write(io, '(I0,9(A,A))') row_id, &
         char(9), trim(sec), &
         char(9), trim(label), &
         char(9), f64_hex(in1), &
         char(9), f64_hex(in2), &
         char(9), f64_hex(in3), &
         char(9), f64_hex(in4), &
         char(9), trim(oname), &
         char(9), i64_hex(val), &
         char(9), trim(adjustl(dec))
   end subroutine emit_i64

   subroutine emit_str(sec, label, oname, s_val)
      character(len=*), intent(in) :: sec, label, oname, s_val
      integer :: nlen
      nlen = len_trim(s_val)
      row_id = row_id + 1
      write(io, '(I0,9(A,A))') row_id, &
         char(9), trim(sec), &
         char(9), trim(label), &
         char(9), '0x0000000000000000', &
         char(9), '0x0000000000000000', &
         char(9), '0x0000000000000000', &
         char(9), '0x0000000000000000', &
         char(9), trim(oname), &
         char(9), i64_hex(int(nlen, int64)), &
         char(9), '[' // s_val(1:max(0, nlen)) // ']'
   end subroutine emit_str

   subroutine run_utils_oracles()
      real(dp) :: x0(0), y0(0), x1(1), y1(1), x2(2), y2(2), x4(4), y4(4), x5(5), y5(5)
      real(dp) :: res, d10pc, tin(2), tyo(2), txo(4), tyout(4)
      real(dp) :: out1(1), out2(2), cal1(1), cal2(2)
      real(dp) :: t_g(2), g_g(2), m_g(3), nan_g(2), pnan_g(3), gdup(4), ydup(4)
      integer :: i, ix, iy, iz, idx
      real(dp) :: t, tx, ty, tz
      type(Colors_General_Info), pointer :: rq
      integer :: h, lierr, nstr
      real, allocatable :: lu_tbl(:,:)
      character(len=100), allocatable :: lu_names(:), str_list(:)
      character(len=256) :: saved_mesa_dir
      real(dp), allocatable :: lu_g(:), lu_m(:), lu_t(:), vw(:), vf(:), fw(:), ft(:), sw(:), sf(:), scf(:)

      d10pc = 10.0_dp * 3.0856775814913673e18_dp

      ! dilute_flux
      cal1 = 0.0_dp
      call dilute_flux([1.0e6_dp], R_sun, d10pc, cal1)
      call emit_f64('dilute_flux', 'subroutine_solar', 1.0e6_dp, R_sun, d10pc, 0.0_dp, 'flux', cal1(1))
      call dilute_flux([1.0e6_dp], 0.0_dp, d10pc, cal1)
      call emit_f64('dilute_flux', 'r_zero', 1.0e6_dp, 0.0_dp, d10pc, 0.0_dp, 'flux', cal1(1))
      call dilute_flux([1.0e6_dp], R_sun, -d10pc, cal1)
      call emit_f64('dilute_flux', 'neg_d', 1.0e6_dp, R_sun, -d10pc, 0.0_dp, 'flux', cal1(1))
      call dilute_flux([1.0_dp], 1.0_dp, 0.0_dp, cal1)
      call emit_f64('dilute_flux', 'd_zero_flux_one', 1.0_dp, 1.0_dp, 0.0_dp, 0.0_dp, 'flux', cal1(1))
      call dilute_flux([0.0_dp], 1.0_dp, 0.0_dp, cal1)
      call emit_f64('dilute_flux', 'd_zero_flux_zero', 0.0_dp, 1.0_dp, 0.0_dp, 0.0_dp, 'flux', cal1(1))
      call dilute_flux([neg_zero], 1.0_dp, 2.0_dp, cal1)
      call emit_f64('dilute_flux', 'neg_zero_flux', neg_zero, 1.0_dp, 2.0_dp, 0.0_dp, 'flux', cal1(1))
      call dilute_flux([qnan_pos], 1.0_dp, 2.0_dp, cal1)
      call emit_f64('dilute_flux', 'nan_flux', qnan_pos, 1.0_dp, 2.0_dp, 0.0_dp, 'flux', cal1(1))
      call dilute_flux([1.0_dp], qnan_pos, 2.0_dp, cal1)
      call emit_f64('dilute_flux', 'nan_r', 1.0_dp, qnan_pos, 2.0_dp, 0.0_dp, 'flux', cal1(1))

      ! trapezoidal_integration & simpson_integration
      x5 = [1.0_dp, 2.0_dp, 4.0_dp, 7.0_dp, 11.0_dp]
      y5 = [2.0_dp, 5.0_dp, 3.0_dp, 8.0_dp, 1.0_dp]
      x4 = [1.0_dp, 2.5_dp, 5.0_dp, 9.0_dp]
      y4 = [3.0_dp, 1.5_dp, 4.0_dp, 2.0_dp]
      x2 = [1.0_dp, 3.0_dp]
      y2 = [2.0_dp, 6.0_dp]
      x1 = [1.0_dp]
      y1 = [5.0_dp]

      call trapezoidal_integration(x5, y5, res)
      call emit_f64('trap', 'n5_nonuniform', x5(1), x5(5), y5(1), y5(5), 'integral', res)
      call trapezoidal_integration(x2, y2, res)
      call emit_f64('trap', 'n2', x2(1), x2(2), y2(1), y2(2), 'integral', res)
      call trapezoidal_integration(x2, [neg_zero, neg_zero], res)
      call emit_f64('trap', 'neg_zero_y', x2(1), x2(2), neg_zero, neg_zero, 'integral', res)
      call trapezoidal_integration(x2, [1.0_dp, qnan_pos], res)
      call emit_f64('trap', 'nan_y', x2(1), x2(2), 1.0_dp, qnan_pos, 'integral', res)

      call simpson_integration(x5, y5, res)
      call emit_f64('simpson', 'n5_nonuniform', x5(1), x5(5), y5(1), y5(5), 'integral', res)
      call simpson_integration(x4, y4, res)
      call emit_f64('simpson', 'n4_nonuniform', x4(1), x4(4), y4(1), y4(4), 'integral', res)
      call simpson_integration(x5(1:3), y5(1:3), res)
      call emit_f64('simpson', 'n3_nonuniform', x5(1), x5(3), y5(1), y5(3), 'integral', res)
      call simpson_integration(x2, y2, res)
      call emit_f64('simpson', 'n2', x2(1), x2(2), y2(1), y2(2), 'integral', res)
      call simpson_integration(x4, [neg_zero, neg_zero, neg_zero, neg_zero], res)
      call emit_f64('simpson', 'neg_zero_y', x4(1), x4(4), neg_zero, neg_zero, 'integral', res)
      call simpson_integration(x4, [1.0_dp, qnan_pos, 2.0_dp, 3.0_dp], res)
      call emit_f64('simpson', 'nan_y', x4(1), x4(4), 1.0_dp, qnan_pos, 'integral', res)
      call simpson_integration([1.0_dp, 1.0_dp, 2.0_dp, 3.0_dp], y4, res)
      call emit_f64('simpson', 'dup_x_0_1', 1.0_dp, 1.0_dp, 2.0_dp, 3.0_dp, 'integral', res)

      ! String helpers
      call emit_str('remove_dat', 'simple', 'str', remove_dat('V.dat'))
      call emit_str('remove_dat', 'trailing_spaces', 'str', remove_dat('U.dat   '))
      call emit_str('remove_dat', 'leading_spaces', 'str', remove_dat('  B.dat  '))
      call emit_str('remove_dat', 'multi_dot', 'str', remove_dat('B.filter.dat'))
      call emit_str('remove_dat', 'no_dot', 'str', remove_dat('nodot   '))
      call emit_str('remove_dat', 'leading_dot', 'str', remove_dat('.dat'))
      call emit_str('remove_dat', 'all_spaces', 'str', remove_dat('   '))

      call emit_str('basename', 'nested', 'str', basename('a/b/c.csv'))
      call emit_str('basename', 'file_only', 'str', basename('c.csv'))
      call emit_str('basename', 'trailing_slash', 'str', basename('a/b/'))
      call emit_str('basename', 'spaces', 'str', basename('   '))

      call emit_str('resolve_path', 'dot_rel', 'str', resolve_path('./fixtures/mini_vega.txt'))
      call emit_str('resolve_path', 'parent_rel', 'str', resolve_path('../colors_oracles/fixtures/mini_vega.txt'))
      saved_mesa_dir = mesa_dir
      mesa_dir = '/opt/mesa'
      call emit_str('resolve_path', 'nonexistent_abs', 'str', resolve_path('/nonexistent/colors/file'))
      call emit_str('resolve_path', 'relative', 'str', resolve_path('data/colors_data/vega'))
      mesa_dir = ''
      call emit_str('resolve_path', 'empty_mesa_dir_rel', 'str', resolve_path('data/colors_data/vega'))
      call emit_str('resolve_path', 'empty_mesa_dir_abs', 'str', resolve_path('/nonexistent/colors/file'))
      mesa_dir = saved_mesa_dir

      ! find_interval
      x4 = [100.0_dp, 200.0_dp, 400.0_dp, 800.0_dp]
      call find_interval(x4, 50.0_dp, i, t)
      call emit_i64('find_interval', 'below_first', 50.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'below_first', 50.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 't', t)
      call find_interval(x4, 100.0_dp, i, t)
      call emit_i64('find_interval', 'eq_first', 100.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'eq_first', 100.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 't', t)
      call find_interval(x4, 150.0_dp, i, t)
      call emit_i64('find_interval', 'interior_1', 150.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'interior_1', 150.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 't', t)
      call find_interval(x4, 200.0_dp, i, t)
      call emit_i64('find_interval', 'eq_knot_2', 200.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'eq_knot_2', 200.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 't', t)
      call find_interval(x4, 800.0_dp, i, t)
      call emit_i64('find_interval', 'eq_last', 800.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'eq_last', 800.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 't', t)
      call find_interval(x4, 900.0_dp, i, t)
      call emit_i64('find_interval', 'above_last', 900.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'above_last', 900.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 't', t)
      call find_interval(x4, qnan_pos, i, t)
      call emit_i64('find_interval', 'nan_query', qnan_pos, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'nan_query', qnan_pos, 0.0_dp, 0.0_dp, 0.0_dp, 't', t)
      call find_interval(x4, pinf, i, t)
      call emit_i64('find_interval', 'pinf_query', pinf, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'pinf_query', pinf, 0.0_dp, 0.0_dp, 0.0_dp, 't', t)
      call find_interval(x4, ninf, i, t)
      call emit_i64('find_interval', 'ninf_query', ninf, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'ninf_query', ninf, 0.0_dp, 0.0_dp, 0.0_dp, 't', t)

      ! Dummy vs non-dummy tiny grids
      call find_interval([0.0_dp, 0.0_dp], 5.0_dp, i, t)
      call emit_i64('find_interval', 'dummy_zero', 0.0_dp, 0.0_dp, 5.0_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'dummy_zero', 0.0_dp, 0.0_dp, 5.0_dp, 0.0_dp, 't', t)
      call find_interval([999.0_dp, 999.0_dp], 5.0_dp, i, t)
      call emit_i64('find_interval', 'dummy_999', 999.0_dp, 999.0_dp, 5.0_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'dummy_999', 999.0_dp, 999.0_dp, 5.0_dp, 0.0_dp, 't', t)
      call find_interval([-999.0_dp, -999.0_dp], 5.0_dp, i, t)
      call emit_i64('find_interval', 'dummy_neg999', -999.0_dp, -999.0_dp, 5.0_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'dummy_neg999', -999.0_dp, -999.0_dp, 5.0_dp, 0.0_dp, 't', t)

      call find_interval([1.0e-31_dp, 2.0e-31_dp], 1.5e-31_dp, i, t)
      call emit_i64('find_interval', 'tiny_nondummy', 1.0e-31_dp, 2.0e-31_dp, 1.5e-31_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'tiny_nondummy', 1.0e-31_dp, 2.0e-31_dp, 1.5e-31_dp, 0.0_dp, 't', t)
      call find_interval([0.0_dp, 1.0e-31_dp], 5.0e-32_dp, i, t)
      call emit_i64('find_interval', 'zero_tiny_nondummy', 0.0_dp, 1.0e-31_dp, 5.0e-32_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'zero_tiny_nondummy', 0.0_dp, 1.0e-31_dp, 5.0e-32_dp, 0.0_dp, 't', t)
      call find_interval([-999.0_dp + 1.0e-13_dp, -999.0_dp + 2.0e-13_dp], -999.0_dp + 1.5e-13_dp, i, t)
      call emit_i64('find_interval', 'near_neg999_nondummy', -999.0_dp + 1.0e-13_dp, -999.0_dp + 2.0e-13_dp, -999.0_dp + 1.5e-13_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'near_neg999_nondummy', -999.0_dp + 1.0e-13_dp, -999.0_dp + 2.0e-13_dp, -999.0_dp + 1.5e-13_dp, 0.0_dp, 't', t)
      gdup = [0.0_dp, 1.0_dp, 1.0_dp, 2.0_dp]
      call find_interval(gdup, 1.0_dp, i, t)
      call emit_i64('find_interval', 'dup_interior', 1.0_dp, 1.0_dp, 1.0_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'dup_interior', 1.0_dp, 1.0_dp, 1.0_dp, 0.0_dp, 't', t)
      call find_interval(x0, 1.0_dp, i, t)
      call emit_i64('find_interval', 'empty', 1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'empty', 1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 't', t)
      call find_interval([neg_zero, 1.0_dp], pos_zero, i, t)
      call emit_i64('find_interval', 'neg_zero_grid_pos0', neg_zero, 1.0_dp, pos_zero, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'neg_zero_grid_pos0', neg_zero, 1.0_dp, pos_zero, 0.0_dp, 't', t)
      call find_interval([5.0_dp], 3.0_dp, i, t)
      call emit_i64('find_interval', 'single_below', 5.0_dp, 3.0_dp, 0.0_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'single_below', 5.0_dp, 3.0_dp, 0.0_dp, 0.0_dp, 't', t)
      call find_interval([5.0_dp], 5.0_dp, i, t)
      call emit_i64('find_interval', 'single_eq', 5.0_dp, 5.0_dp, 0.0_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'single_eq', 5.0_dp, 5.0_dp, 0.0_dp, 0.0_dp, 't', t)
      call find_interval([5.0_dp], 6.0_dp, i, t)
      call emit_i64('find_interval', 'single_above', 5.0_dp, 6.0_dp, 0.0_dp, 0.0_dp, 'idx', int(i, int64))
      call emit_f64('find_interval', 'single_above', 5.0_dp, 6.0_dp, 0.0_dp, 0.0_dp, 't', t)

      ! find_bracket_index
      call find_bracket_index(x4, 50.0_dp, idx)
      call emit_i64('find_bracket', 'below', 50.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(idx, int64))
      call find_bracket_index(x4, 250.0_dp, idx)
      call emit_i64('find_bracket', 'interior', 250.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(idx, int64))
      call find_bracket_index(x4, 900.0_dp, idx)
      call emit_i64('find_bracket', 'above', 900.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(idx, int64))
      call find_bracket_index(x4, qnan_pos, idx)
      call emit_i64('find_bracket', 'nan_query', qnan_pos, 0.0_dp, 0.0_dp, 0.0_dp, 'idx', int(idx, int64))

      ! find_nearest_point
      t_g = [5000.0_dp, 6000.0_dp]
      g_g = [4.0_dp, 4.5_dp]
      m_g = [-0.5_dp, 0.0_dp, 0.5_dp]
      call find_nearest_point(5500.0_dp, 4.25_dp, -0.1_dp, t_g, g_g, m_g, ix, iy, iz)
      call emit_i64('find_nearest', 'midpoint_tie', 5500.0_dp, 4.25_dp, -0.1_dp, 0.0_dp, 'ix', int(ix, int64))
      call emit_i64('find_nearest', 'midpoint_tie', 5500.0_dp, 4.25_dp, -0.1_dp, 0.0_dp, 'iy', int(iy, int64))
      call emit_i64('find_nearest', 'midpoint_tie', 5500.0_dp, 4.25_dp, -0.1_dp, 0.0_dp, 'iz', int(iz, int64))

      nan_g = [qnan_pos, qnan_pos]
      pnan_g = [qnan_pos, 5000.0_dp, 6000.0_dp]
      call find_nearest_point(qnan_pos, 5800.0_dp, 5800.0_dp, t_g, pnan_g, nan_g, ix, iy, iz)
      call emit_i64('find_nearest', 'nan_cases', qnan_pos, 5800.0_dp, 5800.0_dp, 0.0_dp, 'ix_nan_q', int(ix, int64))
      call emit_i64('find_nearest', 'nan_cases', qnan_pos, 5800.0_dp, 5800.0_dp, 0.0_dp, 'iy_pnan_g', int(iy, int64))
      call emit_i64('find_nearest', 'nan_cases', qnan_pos, 5800.0_dp, 5800.0_dp, 0.0_dp, 'iz_allnan_g', int(iz, int64))

      ! find_containing_cell
      call find_containing_cell(5500.0_dp, 4.25_dp, -0.25_dp, t_g, g_g, m_g, ix, iy, iz, tx, ty, tz)
      call emit_i64('containing_cell', 'mini', 5500.0_dp, 4.25_dp, -0.25_dp, 0.0_dp, 'ix', int(ix, int64))
      call emit_f64('containing_cell', 'mini', 5500.0_dp, 4.25_dp, -0.25_dp, 0.0_dp, 'tx', tx)
      call emit_i64('containing_cell', 'mini', 5500.0_dp, 4.25_dp, -0.25_dp, 0.0_dp, 'iz', int(iz, int64))
      call emit_f64('containing_cell', 'mini', 5500.0_dp, 4.25_dp, -0.25_dp, 0.0_dp, 'tz', tz)

      ! interp_linear_internal vs interpolate_array
      tin = [1.0e-31_dp, 2.0e-31_dp]
      tyo = [10.0_dp, 20.0_dp]
      txo = [0.5e-31_dp, 1.5e-31_dp, 2.5e-31_dp, qnan_pos]
      call interp_linear_internal(txo, tin, tyo, tyout)
      call emit_f64('interp_lin_int', 'tiny_left', txo(1), tin(1), tin(2), 0.0_dp, 'y', tyout(1))
      call emit_f64('interp_lin_int', 'tiny_mid', txo(2), tin(1), tin(2), 0.0_dp, 'y', tyout(2))
      call emit_f64('interp_lin_int', 'tiny_right', txo(3), tin(1), tin(2), 0.0_dp, 'y', tyout(3))
      call emit_f64('interp_lin_int', 'nan_xout', txo(4), tin(1), tin(2), 0.0_dp, 'y', tyout(4))

      ydup = [10.0_dp, 20.0_dp, 30.0_dp, 40.0_dp]
      call interp_linear_internal([1.0_dp], gdup, ydup, out1)
      call emit_f64('interp_lin_int', 'dup_x_at_1', 1.0_dp, 1.0_dp, 20.0_dp, 30.0_dp, 'y', out1(1))
      call interpolate_array(gdup, ydup, [1.0_dp], out1)
      call emit_f64('interp_array', 'dup_x_at_1', 1.0_dp, 1.0_dp, 20.0_dp, 30.0_dp, 'y', out1(1))

      call interpolate_array(tin, tyo, txo, tyout)
      call emit_f64('interp_array', 'tiny_left', txo(1), tin(1), tin(2), 0.0_dp, 'y', tyout(1))
      call emit_f64('interp_array', 'tiny_mid', txo(2), tin(1), tin(2), 0.0_dp, 'y', tyout(2))
      call emit_f64('interp_array', 'tiny_right', txo(3), tin(1), tin(2), 0.0_dp, 'y', tyout(3))
      call emit_f64('interp_array', 'nan_xout', txo(4), tin(1), tin(2), 0.0_dp, 'y', tyout(4))

      call interpolate_array([0.0_dp, 1.0_dp], [10.0_dp, 20.0_dp], [0.5_dp], out1)
      call emit_f64('interp_array', 'zero_one_mid', 0.0_dp, 1.0_dp, 0.5_dp, 0.0_dp, 'y', out1(1))
      call interpolate_array([-999.0_dp, 1.0_dp], [10.0_dp, 20.0_dp], [-500.0_dp], out1)
      call emit_f64('interp_array', 'neg999_one_mid', -999.0_dp, 1.0_dp, -500.0_dp, 0.0_dp, 'y', out1(1))
      call interpolate_array([100.0_dp, 200.0_dp], [10.0_dp, qnan_pos], [150.0_dp], out1)
      call emit_f64('interp_array', 'nan_y', 100.0_dp, 200.0_dp, 150.0_dp, 0.0_dp, 'y', out1(1))
      call interpolate_array([100.0_dp, 200.0_dp], [neg_zero, 1.0_dp], [50.0_dp, 100.0_dp], out2)
      call emit_f64('interp_array', 'neg_zero_clamp', 50.0_dp, 100.0_dp, neg_zero, 0.0_dp, 'y', out2(1))

      ! Fixture file loaders & grid builders (raw handle so load_lookup_table starts clean)
      h = alloc_colors_handle(lierr)
      if (lierr /= 0) stop 3
      call colors_ptr(h, rq, lierr)
      if (lierr /= 0) stop 4
      rq%instrument = './fixtures/mini_filters'
      call read_strings_from_file(rq, str_list, nstr, lierr)
      call emit_i64('loaders', 'read_strings_count', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'n', int(nstr, int64))
      call emit_str('loaders', 'read_strings_1', 'name', str_list(1))
      call emit_str('loaders', 'read_strings_2', 'name', str_list(2))

      call load_vega_sed('./fixtures/mini_vega.txt', vw, vf)
      call emit_i64('loaders', 'vega_len', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'n', int(size(vw), int64))
      call emit_f64('loaders', 'vega_w1', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'w1', vw(1))
      call emit_f64('loaders', 'vega_f6', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'f6', vf(size(vf)))

      call load_filter('./fixtures/mini_filters/B.dat', fw, ft)
      call emit_i64('loaders', 'filter_B_len', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'n', int(size(fw), int64))
      call emit_f64('loaders', 'filter_B_t3', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 't3', ft(3))

      call load_lookup_table('./fixtures/mini_atm/lookup_table.csv', lu_tbl, &
         rq%lu_file_names, rq%lu_logg, rq%lu_meta, rq%lu_teff)
      rq%lookup_loaded = .true.
      call build_unique_grids(rq)
      call build_grid_to_lu_map(rq)
      call emit_i64('loaders', 'unique_nt', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'nt', int(size(rq%u_teff), int64))
      call emit_f64('loaders', 'unique_t1', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 't1', rq%u_teff(1))
      call emit_f64('loaders', 'unique_m2', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'm2', rq%u_meta(2))
      call emit_i64('loaders', 'grid_to_lu_1_1_2', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'lu', int(rq%grid_to_lu(1,1,2), int64))

      call load_sed('./fixtures/mini_atm/m01.txt', 2, sw, sf)
      call emit_f64('loaders', 'load_sed_m01_f2', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'f2', sf(2))
      call load_stencil(rq, './fixtures/mini_atm', 1, 2, 1, 2, 1, 2)
      call emit_f64('loaders', 'stencil_flux_112_2', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'f2', rq%stencil_fluxes(1,1,2,2))
      call load_sed_cached(rq, './fixtures/mini_atm', rq%grid_to_lu(1,1,2), scf)
      call emit_f64('loaders', 'sed_cached_112_2', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'f2', scf(2))

      call free_colors_handle(h)
   end subroutine run_utils_oracles

   subroutine run_interp_oracles()
      real(dp) :: x4(4), y4(4), z4(4), f3(4,4,4), r3, tri
      real(dp) :: f2(2,2,2), xg(2), yg(2), zg(2)
      type(Colors_General_Info), pointer :: rq
      integer :: h, ierr, it, ig, im, l
      real(dp), allocatable :: wav(:), flx(:)
      real(dp) :: d10pc
      real, allocatable :: lu_tbl(:,:)

      d10pc = 10.0_dp * 3.0856775814913673e18_dp

      ! Scalar trilinear_interp
      xg = [1.0_dp, 2.0_dp]
      yg = [10.0_dp, 20.0_dp]
      zg = [-1.0_dp, 1.0_dp]
      do it = 1, 2
         do ig = 1, 2
            do im = 1, 2
               f2(it, ig, im) = real(it * 100 + ig * 10 + im, dp)
            end do
         end do
      end do
      tri = trilinear_interp(1.25_dp, 14.0_dp, 0.5_dp, xg, yg, zg, f2)
      call emit_f64('trilinear_3d', 'interior_pos', 1.25_dp, 14.0_dp, 0.5_dp, 0.0_dp, 'f', tri)
      tri = trilinear_interp(0.5_dp, 25.0_dp, -2.0_dp, xg, yg, zg, f2)
      call emit_f64('trilinear_3d', 'clamped', 0.5_dp, 25.0_dp, -2.0_dp, 0.0_dp, 'f', tri)
      tri = trilinear_interp(qnan_pos, 14.0_dp, 0.5_dp, xg, yg, zg, f2)
      call emit_f64('trilinear_3d', 'nan_x', qnan_pos, 14.0_dp, 0.5_dp, 0.0_dp, 'f', tri)
      f2(1, 1, 1) = -5.0_dp
      tri = trilinear_interp(1.25_dp, 14.0_dp, 0.5_dp, xg, yg, zg, f2)
      call emit_f64('trilinear_3d', 'neg_corner_tiny', 1.25_dp, 14.0_dp, 0.5_dp, -5.0_dp, 'f', tri)
      f2(1, 1, 1) = qnan_pos
      tri = trilinear_interp(1.25_dp, 14.0_dp, 0.5_dp, xg, yg, zg, f2)
      call emit_f64('trilinear_3d', 'nan_corner_tiny', 1.25_dp, 14.0_dp, 0.5_dp, qnan_pos, 'f', tri)
      f2 = -2.0_dp
      tri = trilinear_interp(1.25_dp, 14.0_dp, 0.5_dp, xg, yg, zg, f2)
      call emit_f64('trilinear_3d', 'all_neg_fallback', 1.25_dp, 14.0_dp, 0.5_dp, -2.0_dp, 'f', tri)

      ! Scalar hermite_tensor_interp3d
      x4 = [4000.0_dp, 5000.0_dp, 6500.0_dp, 8000.0_dp]
      y4 = [3.5_dp, 4.0_dp, 4.5_dp, 5.0_dp]
      z4 = [-1.0_dp, -0.5_dp, 0.0_dp, 0.5_dp]
      do it = 1, 4
         do ig = 1, 4
            do im = 1, 4
               f3(it, ig, im) = 1.0e5_dp * (real(it, dp) + 0.3_dp*real(ig, dp) + 0.1_dp*real(im*im, dp))
            end do
         end do
      end do
      r3 = hermite_tensor_interp3d(5750.0_dp, 4.2_dp, -0.25_dp, x4, y4, z4, f3)
      call emit_f64('hermite_3d', 'interior', 5750.0_dp, 4.2_dp, -0.25_dp, 0.0_dp, 'f', r3)
      r3 = hermite_tensor_interp3d(4200.0_dp, 3.6_dp, 0.3_dp, x4, y4, z4, f3)
      call emit_f64('hermite_3d', 'boundary_cell', 4200.0_dp, 3.6_dp, 0.3_dp, 0.0_dp, 'f', r3)
      r3 = hermite_tensor_interp3d(3500.0_dp, 5.5_dp, -1.5_dp, x4, y4, z4, f3)
      call emit_f64('hermite_3d', 'clamped', 3500.0_dp, 5.5_dp, -1.5_dp, 0.0_dp, 'f', r3)
      r3 = hermite_tensor_interp3d(qnan_pos, 4.2_dp, -0.25_dp, x4, y4, z4, f3)
      call emit_f64('hermite_3d', 'nan_x', qnan_pos, 4.2_dp, -0.25_dp, 0.0_dp, 'f', r3)
      f3(2, 2, 2) = qnan_pos
      r3 = hermite_tensor_interp3d(5750.0_dp, 4.2_dp, -0.25_dp, x4, y4, z4, f3)
      call emit_f64('hermite_3d', 'nan_corner', 5750.0_dp, 4.2_dp, -0.25_dp, qnan_pos, 'f', r3)

      ! File-stencil construct_sed_{hermite,linear,knn} (!cube_loaded) on mini_atm
      ! alloc_colors_handle_using_inlist already runs colors_setup_tables
      h = alloc_colors_handle_using_inlist('./fixtures/mini_inlist', ierr)
      if (ierr /= 0) stop 5
      call colors_ptr(h, rq, ierr)
      if (ierr /= 0) stop 6
      call build_unique_grids(rq)
      call build_grid_to_lu_map(rq)

      call construct_sed_hermite(rq, 5500.0_dp, 4.25_dp, -0.25_dp, R_sun, d10pc, './fixtures/mini_atm', wav, flx)
      do l = 1, size(flx)
         call emit_f64('sed_file_hermite', 'mid', 5500.0_dp, 4.25_dp, -0.25_dp, wav(l), 'flux', flx(l))
      end do
      call construct_sed_linear(rq, 5500.0_dp, 4.25_dp, -0.25_dp, R_sun, d10pc, './fixtures/mini_atm', wav, flx)
      do l = 1, size(flx)
         call emit_f64('sed_file_linear', 'mid', 5500.0_dp, 4.25_dp, -0.25_dp, wav(l), 'flux', flx(l))
      end do
      call construct_sed_knn(rq, 5500.0_dp, 4.25_dp, -0.25_dp, R_sun, d10pc, './fixtures/mini_atm', wav, flx)
      do l = 1, size(flx)
         call emit_f64('sed_file_knn', 'mid', 5500.0_dp, 4.25_dp, -0.25_dp, wav(l), 'flux', flx(l))
      end do
      call construct_sed_knn(rq, 5000.0_dp, 4.0_dp, -0.5_dp, R_sun, d10pc, './fixtures/mini_atm', wav, flx)
      do l = 1, size(flx)
         call emit_f64('sed_file_knn', 'exact_hit', 5000.0_dp, 4.0_dp, -0.5_dp, wav(l), 'flux', flx(l))
      end do

      ! Cube-backed synthetic construct_sed_{hermite,linear,knn} edge cases
      deallocate(rq%cube_flux, rq%cube_teff_grid, rq%cube_logg_grid, rq%cube_meta_grid, rq%cube_wavelengths, stat=ierr)
      allocate(rq%cube_teff_grid(2), rq%cube_logg_grid(2), rq%cube_meta_grid(2), rq%cube_wavelengths(4))
      allocate(rq%cube_flux(2, 2, 2, 4))
      rq%cube_teff_grid = [5000.0_dp, 6000.0_dp]
      rq%cube_logg_grid = [4.0_dp, 4.5_dp]
      rq%cube_meta_grid = [0.0_dp, 0.0_dp]  ! exact dummy meta axis + negative/nan corner bins
      rq%cube_wavelengths = [3000.0_dp, 4000.0_dp, 5000.0_dp, 6000.0_dp]
      rq%cube_flux = 100.0_dp
      rq%cube_flux(1,1,1,2) = -5.0_dp
      rq%cube_flux(1,1,1,3) = qnan_pos
      rq%cube_flux(2,2,2,4) = neg_zero
      rq%cube_loaded = .true.

      call construct_sed_linear(rq, 5500.0_dp, 4.25_dp, 0.0_dp, 1.0_dp, 1.0_dp, '', wav, flx)
      do l = 1, size(flx)
         call emit_f64('sed_cube_linear', 'edge_cube', 5500.0_dp, 4.25_dp, 0.0_dp, wav(l), 'flux', flx(l))
      end do
      call construct_sed_knn(rq, 5500.0_dp, 4.25_dp, 0.0_dp, 1.0_dp, 1.0_dp, '', wav, flx)
      do l = 1, size(flx)
         call emit_f64('sed_cube_knn', 'edge_cube_dummy_m', 5500.0_dp, 4.25_dp, 0.0_dp, wav(l), 'flux', flx(l))
      end do
      call construct_sed_hermite(rq, 5500.0_dp, 4.25_dp, 0.0_dp, 1.0_dp, 1.0_dp, '', wav, flx)
      do l = 1, size(flx)
         call emit_f64('sed_cube_hermite', 'edge_cube_dummy_m', 5500.0_dp, 4.25_dp, 0.0_dp, wav(l), 'flux', flx(l))
      end do
      call construct_sed_knn(rq, qnan_pos, 4.25_dp, 0.0_dp, 1.0_dp, 1.0_dp, '', wav, flx)
      do l = 1, size(flx)
         call emit_f64('sed_cube_knn', 'nan_teff', qnan_pos, 4.25_dp, 0.0_dp, wav(l), 'flux', flx(l))
      end do

      call free_colors_handle(h)
   end subroutine run_interp_oracles

   subroutine run_bolometric_oracles()
      type(Colors_General_Info), pointer :: rq
      integer :: h, ierr
      real(dp) :: bm, bf, irad, d10pc
      real(dp), allocatable :: wav(:), flx(:)
      real, allocatable :: lu_tbl(:,:)

      d10pc = 10.0_dp * 3.0856775814913673e18_dp
      h = alloc_colors_handle_using_inlist('./fixtures/mini_inlist', ierr)
      if (ierr /= 0) stop 7
      call colors_ptr(h, rq, ierr)
      if (ierr /= 0) stop 8

      call build_unique_grids(rq)
      call build_grid_to_lu_map(rq)

      call calculate_bolometric(rq, 5500.0_dp, 4.25_dp, -0.25_dp, R_sun, d10pc, bm, bf, wav, flx, './fixtures/mini_atm', irad)
      call emit_f64('bolometric', 'file_mini_mid', 5500.0_dp, 4.25_dp, -0.25_dp, R_sun, 'mag_bol', bm)
      call emit_f64('bolometric', 'file_mini_mid', 5500.0_dp, 4.25_dp, -0.25_dp, R_sun, 'flux_bol', bf)
      call emit_f64('bolometric', 'file_mini_mid', 5500.0_dp, 4.25_dp, -0.25_dp, R_sun, 'interp_rad', irad)

      ! Incomplete lookup table (omitting (6000, 4.5, 0.0)) exercises compute_interp_radius over rq%lu_*
      deallocate(rq%lu_teff, rq%lu_logg, rq%lu_meta)
      allocate(rq%lu_teff(7), rq%lu_logg(7), rq%lu_meta(7))
      rq%lu_teff = [5000.0_dp, 5000.0_dp, 6000.0_dp, 5000.0_dp, 6000.0_dp, 6000.0_dp, 5000.0_dp]
      rq%lu_logg = [4.5_dp, 4.0_dp, 4.0_dp, 4.5_dp, 4.5_dp, 4.0_dp, 4.0_dp]
      rq%lu_meta = [-0.5_dp, -0.5_dp, 0.0_dp, 0.0_dp, -0.5_dp, -0.5_dp, 0.0_dp]
      call calculate_bolometric(rq, 6000.0_dp, 4.5_dp, 0.0_dp, R_sun, d10pc, bm, bf, wav, flx, './fixtures/mini_atm', irad)
      call emit_f64('bolometric', 'mini_incomplete_corner', 6000.0_dp, 4.5_dp, 0.0_dp, R_sun, 'mag_bol', bm)
      call emit_f64('bolometric', 'mini_incomplete_corner', 6000.0_dp, 4.5_dp, 0.0_dp, R_sun, 'flux_bol', bf)
      call emit_f64('bolometric', 'mini_incomplete_corner', 6000.0_dp, 4.5_dp, 0.0_dp, R_sun, 'interp_rad', irad)

      ! Switch to synthetic cube for compute_interp_radius & sentinel checks inside calculate_bolometric
      allocate(rq%cube_teff_grid(2), rq%cube_logg_grid(2), rq%cube_meta_grid(2), rq%cube_wavelengths(3))
      allocate(rq%cube_flux(2, 2, 2, 3))
      rq%cube_teff_grid = [5000.0_dp, 6000.0_dp]
      rq%cube_logg_grid = [4.0_dp, 4.5_dp]
      rq%cube_meta_grid = [-0.5_dp, 0.0_dp]
      rq%cube_wavelengths = [3000.0_dp, 5000.0_dp, 7000.0_dp]
      rq%cube_flux = 1.0e5_dp
      rq%cube_loaded = .true.

      ! R = 0 -> bol_flux = 0 -> bol_mag = huge
      call calculate_bolometric(rq, 5500.0_dp, 4.25_dp, -0.25_dp, 0.0_dp, d10pc, bm, bf, wav, flx, '', irad)
      call emit_f64('bolometric', 'r_zero_huge_mag', 5500.0_dp, 4.25_dp, -0.25_dp, 0.0_dp, 'mag_bol', bm)
      call emit_f64('bolometric', 'r_zero_huge_mag', 5500.0_dp, 4.25_dp, -0.25_dp, 0.0_dp, 'flux_bol', bf)

      ! empty lu_teff(0) -> compute_interp_radius returns huge(1.0_dp)
      deallocate(rq%lu_teff, rq%lu_logg, rq%lu_meta)
      allocate(rq%lu_teff(0), rq%lu_logg(0), rq%lu_meta(0))
      call calculate_bolometric(rq, 5500.0_dp, 4.25_dp, -0.25_dp, R_sun, d10pc, bm, bf, wav, flx, '', irad)
      call emit_f64('interp_radius', 'empty_lu', 5500.0_dp, 4.25_dp, -0.25_dp, 0.0_dp, 'rad', irad)

      ! non-dummy tiny lu_teff [1e-31, 2e-31], exact dummy lu_logg [999.0, 999.0], exact dummy lu_meta [-999.0, -999.0]
      deallocate(rq%lu_teff, rq%lu_logg, rq%lu_meta)
      allocate(rq%lu_teff(2), rq%lu_logg(2), rq%lu_meta(2))
      rq%lu_teff = [1.0e-31_dp, 2.0e-31_dp]
      rq%lu_logg = [999.0_dp, 999.0_dp]
      rq%lu_meta = [-999.0_dp, -999.0_dp]
      call calculate_bolometric(rq, 1.5e-31_dp, 4.0_dp, 0.0_dp, R_sun, d10pc, bm, bf, wav, flx, '', irad)
      call emit_f64('interp_radius', 'tiny_teff_dummy_gm', 1.5e-31_dp, 4.0_dp, 0.0_dp, 0.0_dp, 'rad', irad)

      ! Near-999 non-dummy [999.0, 999.0 + 1e-13]
      rq%lu_teff = [5000.0_dp, 6000.0_dp]
      rq%lu_logg = [999.0_dp, 999.0_dp + 1.0e-13_dp]
      rq%lu_meta = [-999.0_dp, -999.0_dp + 1.0e-13_dp]
      call calculate_bolometric(rq, 5500.0_dp, 999.0_dp, -999.0_dp, R_sun, d10pc, bm, bf, wav, flx, '', irad)
      call emit_f64('interp_radius', 'near_999_nondummy', 5500.0_dp, 999.0_dp, -999.0_dp, 0.0_dp, 'rad', irad)

      ! Single point n=1 (non-dummy) & NaN target & NaN in lookup
      deallocate(rq%lu_teff, rq%lu_logg, rq%lu_meta)
      allocate(rq%lu_teff(1), rq%lu_logg(1), rq%lu_meta(1))
      rq%lu_teff = [5000.0_dp]
      rq%lu_logg = [4.0_dp]
      rq%lu_meta = [0.0_dp]
      call calculate_bolometric(rq, 5500.0_dp, 4.5_dp, 0.0_dp, R_sun, d10pc, bm, bf, wav, flx, '', irad)
      call emit_f64('interp_radius', 'single_point', 5500.0_dp, 4.5_dp, 0.0_dp, 0.0_dp, 'rad', irad)

      deallocate(rq%lu_teff, rq%lu_logg, rq%lu_meta)
      allocate(rq%lu_teff(2), rq%lu_logg(2), rq%lu_meta(2))
      rq%lu_teff = [5000.0_dp, 6000.0_dp]
      rq%lu_logg = [4.0_dp, 4.5_dp]
      rq%lu_meta = [-0.5_dp, 0.0_dp]
      call calculate_bolometric(rq, qnan_pos, 4.25_dp, -0.25_dp, R_sun, d10pc, bm, bf, wav, flx, '', irad)
      call emit_f64('interp_radius', 'nan_teff', qnan_pos, 4.25_dp, -0.25_dp, 0.0_dp, 'rad', irad)
      call emit_f64('bolometric', 'nan_teff', qnan_pos, 4.25_dp, -0.25_dp, R_sun, 'mag_bol', bm)
      call emit_f64('bolometric', 'nan_teff', qnan_pos, 4.25_dp, -0.25_dp, R_sun, 'flux_bol', bf)

      rq%lu_teff = [qnan_pos, 6000.0_dp]
      call calculate_bolometric(rq, 5500.0_dp, 4.25_dp, -0.25_dp, R_sun, d10pc, bm, bf, wav, flx, '', irad)
      call emit_f64('interp_radius', 'partial_nan_lu', 5500.0_dp, 4.25_dp, -0.25_dp, 0.0_dp, 'rad', irad)

      ! Negative fluxes inside Hermite cube -> triggers calculate_bolometric_phot cleaning of 1..n-1 & keeps n!
      rq%cube_flux = -1.0e3_dp
      rq%cube_flux(1,1,1,1) = 1.0_dp
      rq%cube_flux(2,2,2,1) = 1.0_dp
      rq%cube_flux(:, :, :, 3) = -10.0_dp
      call calculate_bolometric(rq, 5500.0_dp, 4.25_dp, -0.25_dp, R_sun, d10pc, bm, bf, wav, flx, '', irad)
      call emit_f64('bolometric', 'neg_flux_cube', 5500.0_dp, 4.25_dp, -0.25_dp, R_sun, 'mag_bol', bm)
      call emit_f64('bolometric', 'neg_flux_cube', 5500.0_dp, 4.25_dp, -0.25_dp, R_sun, 'flux_bol', bf)

      call free_colors_handle(h)
   end subroutine run_bolometric_oracles

   subroutine run_synthetic_oracles()
      real(dp), allocatable :: vw(:), vf(:), fw(:), ft(:)
      real(dp) :: zp, mag, w4(4), f4(4), fw3(3), ft3(3)
      integer :: ierr

      call load_vega_sed('./fixtures/mini_vega.txt', vw, vf)
      call load_filter('./fixtures/mini_filters/B.dat', fw, ft)

      zp = compute_st_zero_point(fw, ft)
      call emit_f64('zero_point', 'st_mini_B', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'zp', zp)
      zp = compute_ab_zero_point(fw, ft)
      call emit_f64('zero_point', 'ab_mini_B', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'zp', zp)
      zp = compute_vega_zero_point(vw, vf, fw, ft)
      call emit_f64('zero_point', 'vega_mini_B', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'zp', zp)

      ! Zero / NaN / short sentinel checks for zero points
      fw3 = [4000.0_dp, 4500.0_dp, 5000.0_dp]
      ft3 = [0.0_dp, 0.0_dp, 0.0_dp]
      call emit_f64('zero_point', 'st_zero_filter', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'zp', compute_st_zero_point(fw3, ft3))
      call emit_f64('zero_point', 'ab_zero_filter', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'zp', compute_ab_zero_point(fw3, ft3))
      call emit_f64('zero_point', 'vega_zero_filter', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'zp', compute_vega_zero_point(vw, vf, fw3, ft3))
      call emit_f64('zero_point', 'st_nan_trans', qnan_pos, 0.0_dp, 0.0_dp, 0.0_dp, 'zp', &
         compute_st_zero_point(fw3, [0.5_dp, qnan_pos, 0.5_dp]))
      call emit_f64('zero_point', 'ab_neg_wave', -10.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'zp', &
         compute_ab_zero_point([-10.0_dp, 4500.0_dp, 5000.0_dp], [0.5_dp, 1.0_dp, 0.5_dp]))
      call emit_f64('zero_point', 'ab_nan_wave', qnan_pos, 0.0_dp, 0.0_dp, 0.0_dp, 'zp', &
         compute_ab_zero_point([qnan_pos, 4500.0_dp, 5000.0_dp], [0.5_dp, 1.0_dp, 0.5_dp]))
      call emit_f64('zero_point', 'vega_nan_flux', qnan_pos, 0.0_dp, 0.0_dp, 0.0_dp, 'zp', &
         compute_vega_zero_point([3000.0_dp, 4500.0_dp, 6000.0_dp], [1.0_dp, qnan_pos, 1.0_dp], fw3, [0.5_dp, 1.0_dp, 0.5_dp]))

      ! calculate_synthetic positive, negative interior (uncleaned!), negative/zero sentinels, NaN, CSV error
      w4 = [3500.0_dp, 4200.0_dp, 4800.0_dp, 5500.0_dp]
      f4 = [1.0e-10_dp, 2.0e-10_dp, 1.5e-10_dp, 1.0e-10_dp]
      mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, ierr, w4, f4, fw, ft, zp, 'B', .false., .false., '.', 1)
      call emit_f64('synthetic', 'pos_mini_B', zp, f4(2), 0.0_dp, 0.0_dp, 'mag', mag)
      call emit_i64('synthetic', 'pos_mini_B', zp, f4(2), 0.0_dp, 0.0_dp, 'ierr', int(ierr, int64))

      ! Negative intermediate flux + non-positive w4(1) MUST NOT be cleaned by calculate_synthetic!
      mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, ierr, &
         [-100.0_dp, 4200.0_dp, 4800.0_dp, 5500.0_dp], &
         [1.0e-10_dp, -0.5e-10_dp, 2.0e-10_dp, 1.0e-10_dp], fw, ft, zp, 'B', .false., .false., '.', 1)
      call emit_f64('synthetic', 'neg_flux_uncleaned', zp, -0.5e-10_dp, -100.0_dp, 0.0_dp, 'mag', mag)

      ! Negative net flux -> huge(1.0_dp)
      mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, ierr, w4, -f4, fw, ft, zp, 'B', .false., .false., '.', 1)
      call emit_f64('synthetic', 'neg_syn_flux_huge', zp, -f4(2), 0.0_dp, 0.0_dp, 'mag', mag)

      ! Non-positive zp -> huge(1.0_dp)
      mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, ierr, w4, f4, fw, ft, 0.0_dp, 'B', .false., .false., '.', 1)
      call emit_f64('synthetic', 'zero_zp_huge', 0.0_dp, f4(2), 0.0_dp, 0.0_dp, 'mag', mag)
      mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, ierr, w4, f4, fw, ft, neg_zero, 'B', .false., .false., '.', 1)
      call emit_f64('synthetic', 'neg_zero_zp_huge', neg_zero, f4(2), 0.0_dp, 0.0_dp, 'mag', mag)

      ! NaN flux & NaN zp -> huge(1.0_dp)
      mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, ierr, w4, [f4(1), qnan_pos, f4(3), f4(4)], fw, ft, zp, 'B', .false., .false., '.', 1)
      call emit_f64('synthetic', 'nan_flux_huge', zp, qnan_pos, 0.0_dp, 0.0_dp, 'mag', mag)
      mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, ierr, w4, f4, fw, ft, qnan_pos, 'B', .false., .false., '.', 1)
      call emit_f64('synthetic', 'nan_zp_huge', qnan_pos, f4(2), 0.0_dp, 0.0_dp, 'mag', mag)

      ! make_sed CSV open failure (file as directory -> open iostat /= 0 without mkdir) -> ierr /= 0 and huge
      mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, ierr, w4, f4, fw, ft, zp, 'B', .true., .false., &
         './fixtures/mini_vega.txt', 1)
      call emit_f64('synthetic', 'csv_err_file_as_dir', zp, f4(2), 0.0_dp, 0.0_dp, 'mag', mag)
      call emit_i64('synthetic', 'csv_err_file_as_dir', zp, f4(2), 0.0_dp, 0.0_dp, 'ierr_nonzero', merge(1_int64, 0_int64, ierr /= 0))
   end subroutine run_synthetic_oracles

   subroutine run_history_and_mesa_oracles()
      integer :: h, ierr, ncol, i, scratch_u, cmd_stat
      character(len=80), allocatable :: names(:)
      real(dp), allocatable :: vals(:)
      type(Colors_General_Info), pointer :: rq
      character(len=256) :: j_dir, g_dir, k_dir, v_file
      real(dp) :: d10pc, zp
      real(dp), allocatable :: vw(:), vf(:), fw(:), ft(:), wav(:), flx(:)
      real, allocatable :: lu_tbl(:,:)
      character(len=16) :: j_names(7), g_names(4), sys_names(3)
      real(dp) :: bm, bf, irad, mag

      d10pc = 10.0_dp * 3.0856775814913673e18_dp

      ! Hermetic mini_inlist history test (alloc_colors_handle_using_inlist already calls colors_setup_tables)
      h = alloc_colors_handle_using_inlist('./fixtures/mini_inlist', ierr)
      if (ierr /= 0) stop 9
      ncol = how_many_colors_history_columns(h)
      call emit_i64('history', 'mini_ncol', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'ncol', int(ncol, int64))

      allocate(names(ncol), vals(ncol))
      call data_for_colors_history_columns(5500.0_dp, 4.25_dp, R_sun, -0.25_dp, 1, h, ncol, names, vals, ierr)
      call emit_i64('history', 'mini_eval', 5500.0_dp, 4.25_dp, R_sun, -0.25_dp, 'ierr', int(ierr, int64))
      do i = 1, ncol
         call emit_f64('history', 'mini_eval', 5500.0_dp, 4.25_dp, R_sun, -0.25_dp, trim(names(i)), vals(i))
      end do

      ! Negative Teff -> ierr = 1 and check vals
      vals = 123.0_dp
      call data_for_colors_history_columns(-100.0_dp, 4.25_dp, R_sun, -0.25_dp, 2, h, ncol, names, vals, ierr)
      call emit_i64('history', 'mini_neg_teff', -100.0_dp, 4.25_dp, R_sun, -0.25_dp, 'ierr', int(ierr, int64))
      do i = 1, ncol
         call emit_f64('history', 'mini_neg_teff', -100.0_dp, 4.25_dp, R_sun, -0.25_dp, trim(names(i)), vals(i))
      end do

      ! CSV write failure in history -> make_csv = .true. with file as results dir
      call colors_ptr(h, rq, ierr)
      rq%make_csv = .true.
      rq%colors_results_directory = './fixtures/mini_vega.txt'
      call data_for_colors_history_columns(5500.0_dp, 4.25_dp, R_sun, -0.25_dp, 3, h, ncol, names, vals, ierr)
      call emit_i64('history', 'mini_csv_err', 5500.0_dp, 4.25_dp, R_sun, -0.25_dp, 'ierr_nonzero', merge(1_int64, 0_int64, ierr /= 0))
      do i = 1, ncol
         call emit_f64('history', 'mini_csv_err', 5500.0_dp, 4.25_dp, R_sun, -0.25_dp, trim(names(i)), vals(i))
      end do

      ! Non-last filter CSV error (filter 1 B fails while filter 2 U succeeds -> ierr = 0, B = -1.0)
      call execute_command_line('mkdir -p .oracle_csv_scratch/B_SED.csv', exitstat=cmd_stat)
      if (cmd_stat /= 0) stop 12
      rq%colors_results_directory = '.oracle_csv_scratch'
      rq%sed_per_model = .false.
      call data_for_colors_history_columns(5500.0_dp, 4.25_dp, R_sun, -0.25_dp, 4, h, ncol, names, vals, ierr)
      call emit_i64('history', 'mini_non_last_csv_err', 5500.0_dp, 4.25_dp, R_sun, -0.25_dp, 'ierr', int(ierr, int64))
      do i = 1, ncol
         call emit_f64('history', 'mini_non_last_csv_err', 5500.0_dp, 4.25_dp, R_sun, -0.25_dp, trim(names(i)), vals(i))
      end do
      open(newunit=scratch_u, file='.oracle_csv_scratch/U_SED.csv', status='old', iostat=cmd_stat)
      if (cmd_stat == 0) close(scratch_u, status='delete')
      call execute_command_line('rmdir .oracle_csv_scratch/B_SED.csv', exitstat=cmd_stat)

      ! Last filter CSV error (filter 1 B succeeds while filter 2 U fails -> ierr /= 0, U = -1.0)
      call execute_command_line('mkdir -p .oracle_csv_scratch/U_SED.csv', exitstat=cmd_stat)
      if (cmd_stat /= 0) stop 13
      call data_for_colors_history_columns(5500.0_dp, 4.25_dp, R_sun, -0.25_dp, 5, h, ncol, names, vals, ierr)
      call emit_i64('history', 'mini_last_csv_err', 5500.0_dp, 4.25_dp, R_sun, -0.25_dp, 'ierr_nonzero', merge(1_int64, 0_int64, ierr /= 0))
      do i = 1, ncol
         call emit_f64('history', 'mini_last_csv_err', 5500.0_dp, 4.25_dp, R_sun, -0.25_dp, trim(names(i)), vals(i))
      end do
      open(newunit=scratch_u, file='.oracle_csv_scratch/B_SED.csv', status='old', iostat=cmd_stat)
      if (cmd_stat == 0) close(scratch_u, status='delete')
      call execute_command_line('rmdir .oracle_csv_scratch/U_SED.csv .oracle_csv_scratch', exitstat=cmd_stat)

      call free_colors_handle(h)
      deallocate(names, vals)

      ! Built-in MESA Kurucz2003all + Johnson + Gaia + Vega (vega_flam.csv per colors.defaults)
      v_file = trim(mesa_dir) // '/data/colors_data/stellar_models/vega_flam.csv'
      j_dir = trim(mesa_dir) // '/data/colors_data/filters/Generic/Johnson'
      g_dir = trim(mesa_dir) // '/data/colors_data/filters/GAIA/GAIA'
      k_dir = trim(mesa_dir) // '/data/colors_data/stellar_models/Kurucz2003all'

      call load_vega_sed(trim(v_file), vw, vf)
      j_names = [character(len=16) :: 'B', 'I', 'J', 'M', 'R', 'U', 'V']
      do i = 1, 7
         call load_filter(trim(j_dir) // '/' // trim(j_names(i)) // '.dat', fw, ft)
         call emit_f64('mesa_zp', 'johnson_' // trim(j_names(i)), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'vega_zp', &
            compute_vega_zero_point(vw, vf, fw, ft))
         call emit_f64('mesa_zp', 'johnson_' // trim(j_names(i)), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'ab_zp', &
            compute_ab_zero_point(fw, ft))
         call emit_f64('mesa_zp', 'johnson_' // trim(j_names(i)), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'st_zp', &
            compute_st_zero_point(fw, ft))
      end do
      g_names = [character(len=16) :: 'G', 'Gbp', 'Grp', 'Grvs']
      do i = 1, 4
         call load_filter(trim(g_dir) // '/' // trim(g_names(i)) // '.dat', fw, ft)
         call emit_f64('mesa_zp', 'gaia_' // trim(g_names(i)), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'vega_zp', &
            compute_vega_zero_point(vw, vf, fw, ft))
         call emit_f64('mesa_zp', 'gaia_' // trim(g_names(i)), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'ab_zp', &
            compute_ab_zero_point(fw, ft))
         call emit_f64('mesa_zp', 'gaia_' // trim(g_names(i)), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'st_zp', &
            compute_st_zero_point(fw, ft))
      end do

      ! Kurucz2003all Linear & KNN SED + Bolometric + AB/ST Johnson + Gaia mags
      h = alloc_colors_handle_using_inlist('', ierr)
      if (ierr /= 0) stop 11
      call colors_ptr(h, rq, ierr)
      call load_flux_cube(rq, trim(k_dir))
      call load_lookup_table(trim(k_dir) // '/lookup_table.csv', lu_tbl, &
         rq%lu_file_names, rq%lu_logg, rq%lu_meta, rq%lu_teff)
      rq%lookup_loaded = .true.
      call emit_i64('kurucz_cube', 'dims', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'nt', int(size(rq%cube_teff_grid), int64))
      call emit_i64('kurucz_cube', 'dims', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'nlam', int(size(rq%cube_wavelengths), int64))

      call calculate_bolometric(rq, 5778.0_dp, 4.44_dp, 0.0_dp, R_sun, d10pc, bm, bf, wav, flx, trim(k_dir), irad)
      call emit_f64('kurucz_bol', 'solar', 5778.0_dp, 4.44_dp, 0.0_dp, R_sun, 'mag_bol', bm)
      call emit_f64('kurucz_bol', 'solar', 5778.0_dp, 4.44_dp, 0.0_dp, R_sun, 'flux_bol', bf)
      call emit_f64('kurucz_bol', 'solar', 5778.0_dp, 4.44_dp, 0.0_dp, R_sun, 'interp_rad', irad)

      call calculate_bolometric(rq, 20000.0_dp, 2.0_dp, 0.0_dp, R_sun, d10pc, bm, bf, wav, flx, trim(k_dir), irad)
      call emit_f64('kurucz_incomplete', 'gap_20k_logg2', 20000.0_dp, 2.0_dp, 0.0_dp, R_sun, 'mag_bol', bm)
      call emit_f64('kurucz_incomplete', 'gap_20k_logg2', 20000.0_dp, 2.0_dp, 0.0_dp, R_sun, 'flux_bol', bf)
      call emit_f64('kurucz_incomplete', 'gap_20k_logg2', 20000.0_dp, 2.0_dp, 0.0_dp, R_sun, 'interp_rad', irad)
      do i = 1, 7
         call load_filter(trim(j_dir) // '/' // trim(j_names(i)) // '.dat', fw, ft)
         zp = compute_vega_zero_point(vw, vf, fw, ft)
         mag = calculate_synthetic(20000.0_dp, 2.0_dp, 0.0_dp, ierr, wav, flx, fw, ft, zp, trim(j_names(i)), .false., .false., '.', 1)
         call emit_f64('kurucz_incomplete', 'gap_20k_logg2', 20000.0_dp, 2.0_dp, 0.0_dp, R_sun, trim(j_names(i)), mag)
      end do

      call construct_sed_linear(rq, 5778.0_dp, 4.44_dp, 0.0_dp, R_sun, d10pc, trim(k_dir), wav, flx)
      call emit_f64('kurucz_linear', 'solar', 5778.0_dp, 4.44_dp, 0.0_dp, wav(1), 'f_first', flx(1))
      call emit_f64('kurucz_linear', 'solar', 5778.0_dp, 4.44_dp, 0.0_dp, wav(400), 'f_400', flx(400))
      call emit_f64('kurucz_linear', 'solar', 5778.0_dp, 4.44_dp, 0.0_dp, wav(1199), 'f_last', flx(1199))

      call construct_sed_knn(rq, 5778.0_dp, 4.44_dp, 0.0_dp, R_sun, d10pc, trim(k_dir), wav, flx)
      call emit_f64('kurucz_knn', 'solar', 5778.0_dp, 4.44_dp, 0.0_dp, wav(1), 'f_first', flx(1))
      call emit_f64('kurucz_knn', 'solar', 5778.0_dp, 4.44_dp, 0.0_dp, wav(400), 'f_400', flx(400))
      call emit_f64('kurucz_knn', 'solar', 5778.0_dp, 4.44_dp, 0.0_dp, wav(1199), 'f_last', flx(1199))

      ! Solar AB / ST Johnson mags via Hermite + compute_*_zero_point + calculate_synthetic
      call construct_sed_hermite(rq, 5778.0_dp, 4.44_dp, 0.0_dp, R_sun, d10pc, trim(k_dir), wav, flx)
      sys_names = [character(len=16) :: 'Vega', 'AB', 'ST']
      do i = 1, 7
         call load_filter(trim(j_dir) // '/' // trim(j_names(i)) // '.dat', fw, ft)
         zp = compute_vega_zero_point(vw, vf, fw, ft)
         mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, ierr, wav, flx, fw, ft, zp, trim(j_names(i)), .false., .false., '.', 1)
         call emit_f64('kurucz_johnson', 'solar_Vega', 5778.0_dp, 4.44_dp, 0.0_dp, R_sun, trim(j_names(i)), mag)
         zp = compute_ab_zero_point(fw, ft)
         mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, ierr, wav, flx, fw, ft, zp, trim(j_names(i)), .false., .false., '.', 1)
         call emit_f64('kurucz_johnson', 'solar_AB', 5778.0_dp, 4.44_dp, 0.0_dp, R_sun, trim(j_names(i)), mag)
         zp = compute_st_zero_point(fw, ft)
         mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, ierr, wav, flx, fw, ft, zp, trim(j_names(i)), .false., .false., '.', 1)
         call emit_f64('kurucz_johnson', 'solar_ST', 5778.0_dp, 4.44_dp, 0.0_dp, R_sun, trim(j_names(i)), mag)
      end do

      ! Gaia solar Vega/AB/ST mags
      do i = 1, 4
         call load_filter(trim(g_dir) // '/' // trim(g_names(i)) // '.dat', fw, ft)
         zp = compute_vega_zero_point(vw, vf, fw, ft)
         mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, ierr, wav, flx, fw, ft, zp, trim(g_names(i)), .false., .false., '.', 1)
         call emit_f64('kurucz_gaia', 'solar_Vega', 5778.0_dp, 4.44_dp, 0.0_dp, R_sun, trim(g_names(i)), mag)
         zp = compute_ab_zero_point(fw, ft)
         mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, ierr, wav, flx, fw, ft, zp, trim(g_names(i)), .false., .false., '.', 1)
         call emit_f64('kurucz_gaia', 'solar_AB', 5778.0_dp, 4.44_dp, 0.0_dp, R_sun, trim(g_names(i)), mag)
         zp = compute_st_zero_point(fw, ft)
         mag = calculate_synthetic(5778.0_dp, 4.44_dp, 0.0_dp, ierr, wav, flx, fw, ft, zp, trim(g_names(i)), .false., .false., '.', 1)
         call emit_f64('kurucz_gaia', 'solar_ST', 5778.0_dp, 4.44_dp, 0.0_dp, R_sun, trim(g_names(i)), mag)
      end do

      call free_colors_handle(h)
   end subroutine run_history_and_mesa_oracles

end program gen_colors_oracles
