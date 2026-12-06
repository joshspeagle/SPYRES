! SPDX-License-Identifier: GPL-3.0-or-later
!
! find0 oracle driver (Issue #1118).
!
! Links MESA 26.4.1's built libnum.a and runs num_lib::find0 across
! deterministic test cases covering bracketed roots, unbracketed linear
! extrapolation, equal ordinates, |a| >= |b|*1d99, inverted abscissas,
! clamping edge cases, overflow/underflow boundaries, signed zeros, and
! NaN/Inf propagation, recording exact IEEE-754 binary64 hex values.

program find0_oracle
   use const_def, only: dp
   use iso_fortran_env, only: int64, compiler_version
   use num_lib, only: find0
   use math_lib, only: math_init, MATH_BACKEND
   implicit none

   integer :: nargs, ierr, iout
   real(dp) :: pos_inf, neg_inf, qnan, payload_nan, neg_zero
   character(len=256) :: outfile, mesa_version_file, mesa_version, sdk_version
   character(len=512) :: compiler

   nargs = command_argument_count()
   if (nargs /= 2) stop 'usage: find0_oracle <outfile> <mesa_version_file>'
   call get_command_argument(1, outfile)
   call get_command_argument(2, mesa_version_file)
   open (unit=21, file=trim(mesa_version_file), status='old', action='read')
   read (21, '(A)') mesa_version
   close (21)
   call get_environment_variable('MESASDK_VERSION', sdk_version)
   compiler = compiler_version()

   call math_init()

   pos_inf = hex_to_real(int(Z'7FF0000000000000', int64))
   neg_inf = hex_to_real(int(Z'FFF0000000000000', int64))
   qnan = hex_to_real(int(Z'7FF8000000000000', int64))
   payload_nan = hex_to_real(int(Z'7FF8000000000123', int64))
   neg_zero = hex_to_real(int(Z'8000000000000000', int64))

   iout = 20
   open (unit=iout, file=trim(outfile), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'cannot open output'

   write (iout, '(A)') '# find0 oracle: IEEE-754 binary64 hex inputs (xx1 yy1 xx2 yy2) and result x'
   write (iout, '(A)') '# MESA version: '//trim(mesa_version)
   write (iout, '(A)') '# compiler: '//trim(compiler)
   write (iout, '(A)') '# MESA SDK: '//trim(sdk_version)
   write (iout, '(A)') '# math backend: '//trim(MATH_BACKEND)

   ! Bracketed roots (yy1 * yy2 <= 0)
   call run_case('bracketed_basic', 0.0_dp, -2.0_dp, 4.0_dp, 6.0_dp)
   call run_case('bracketed_inverted_x', 4.0_dp, 6.0_dp, 0.0_dp, -2.0_dp)
   call run_case('bracketed_neg_to_pos', -3.5_dp, 2.25_dp, 1.5_dp, -4.75_dp)
   call run_case('bracketed_inverted_both', 10.0_dp, -3.0_dp, -5.0_dp, 9.0_dp)

   ! Unbracketed linear extrapolation (yy1 * yy2 > 0)
   call run_case('unbracketed_pos_converging', 0.0_dp, 4.0_dp, 2.0_dp, 2.0_dp)
   call run_case('unbracketed_pos_diverging', 0.0_dp, 2.0_dp, 2.0_dp, 4.0_dp)
   call run_case('unbracketed_neg_converging', 0.0_dp, -4.0_dp, 2.0_dp, -2.0_dp)
   call run_case('unbracketed_neg_diverging', 0.0_dp, -2.0_dp, 2.0_dp, -4.0_dp)
   call run_case('unbracketed_inverted_x', 5.0_dp, 2.0_dp, 1.0_dp, 4.0_dp)
   call run_case('unbracketed_near_zero_underflow', 0.0_dp, 1.0e-200_dp, 2.0_dp, 2.0e-200_dp)

   ! Equal ordinates (yy1 == yy2)
   call run_case('equal_pos', 0.0_dp, 2.0_dp, 4.0_dp, 2.0_dp)
   call run_case('equal_neg_inverted_x', 4.0_dp, -3.5_dp, -2.0_dp, -3.5_dp)
   call run_case('both_zero_pos', 1.0_dp, 0.0_dp, 3.0_dp, 0.0_dp)
   call run_case('both_zero_neg_zero', 1.0_dp, neg_zero, 3.0_dp, neg_zero)
   call run_case('both_zero_mixed_neg_x', neg_zero, 0.0_dp, neg_zero, neg_zero)

   ! Zero at one endpoint
   call run_case('y1_zero_pos_y2', 0.3_dp, 0.0_dp, 1.7_dp, 0.7_dp)
   call run_case('y1_zero_clamp_1ulp', 0.1_dp, 0.0_dp, 1.7_dp, 0.37_dp)
   call run_case('y1_zero_1ulp_round', 0.1_dp, 0.0_dp, 1.7_dp, 0.1_dp)
   call run_case('neg_zero_x1_y1_zero', neg_zero, 0.0_dp, 2.0_dp, 1.0_dp)
   call run_case('y1_zero_neg_y2', 1.0_dp, 0.0_dp, 4.0_dp, -6.0_dp)
   call run_case('y1_neg_zero_pos_x', 0.0_dp, neg_zero, 4.0_dp, 6.0_dp)
   call run_case('y1_zero_neg_x2_pos_y2', 0.0_dp, 0.0_dp, -1.0_dp, 2.0_dp)
   call run_case('y2_zero_neg_y1', 0.0_dp, -2.0_dp, 3.3_dp, 0.0_dp)
   call run_case('y1_zero_large_x_bracket', 1.0e100_dp, 0.0_dp, 2.0e100_dp, 1.0_dp)
   call run_case('y1_zero_large_x_neg_y2', 1.0e100_dp, 0.0_dp, 2.0e100_dp, -1.0_dp)
   call run_case('y2_zero_large_x_bracket', 0.0_dp, -1.0_dp, 2.0e100_dp, 0.0_dp)

   ! |a| >= |b|*1d99 threshold and overflow
   call run_case('large_ratio_bracketed', 1.0e100_dp, -1.0_dp, 2.0e100_dp, 1.0_dp)
   call run_case('below_ratio_bracketed', 1.0e98_dp, -1.0_dp, 2.0e98_dp, 1.0_dp)
   call run_case('large_ratio_unbracketed_pos', 1.0e100_dp, 1.0_dp, 2.0e100_dp, 3.0_dp)
   call run_case('large_ratio_exact_boundary', 1.0e99_dp, -1.0_dp, 1.0e99_dp, 1.0_dp)
   call run_case('large_ratio_symmetric_a0', 1.0e99_dp, -1.0_dp, -1.0e99_dp, 1.0_dp)
   call run_case('large_x_bracketed_midpoint', 1.0e308_dp, -1.0_dp, 1.0e308_dp, 1.0_dp)
   call run_case('large_x_equal_y_overflow', 1.0e308_dp, 1.0_dp, 1.0e308_dp, 1.0_dp)

   ! Clamping edge cases
   call run_case('clamp_steep_overshoot', 0.0_dp, 7.034117503949756e15_dp - 1.0e-2_dp, &
      0.00043582941627491785_dp, -1.0e-2_dp)
   call run_case('clamp_low_steep_overshoot', 0.0_dp, 7.034117503949756e15_dp - 1.0e-2_dp, &
      -0.00043582941627491785_dp, -1.0e-2_dp)
   call run_case('clamp_high_rounding', 1.0_dp, 1.0e-30_dp, 1.0_dp + epsilon(1.0_dp), -1.0_dp)
   call run_case('clamp_low_rounding', 1.0_dp, -1.0_dp, 1.0_dp + epsilon(1.0_dp), 1.0e-30_dp)
   call run_case('clamp_low_inverted_x', 1.0_dp + epsilon(1.0_dp), -1.0_dp, 1.0_dp, 1.0e-30_dp)
   call run_case('clamp_tiny_opp_underflow', 1.0_dp, 1.0e-200_dp, 3.0_dp, -1.0e-200_dp)

   ! Coincident abscissas
   call run_case('same_x_opp_y', 2.5_dp, -1.0_dp, 2.5_dp, 3.0_dp)
   call run_case('same_x_same_y', 2.5_dp, 2.0_dp, 2.5_dp, 2.0_dp)

   ! Inf and NaN inputs
   call run_case('inf_x1_bracket', pos_inf, -1.0_dp, 2.0_dp, 1.0_dp)
   call run_case('inf_y2_bracket', 0.0_dp, -1.0_dp, 2.0_dp, pos_inf)
   call run_case('inf_y1_y2_same_sign', 0.0_dp, pos_inf, 2.0_dp, pos_inf)
   call run_case('inf_x1_y2_overflow_a', 1.0e200_dp, -1.0e200_dp, 2.0e200_dp, 1.0e200_dp)
   call run_case('inf_x1_y2_overflow_a_same_sign', 1.0e200_dp, 1.0e200_dp, 2.0e200_dp, 3.0e200_dp)
   call run_case('nan_x1', qnan, -1.0_dp, 2.0_dp, 1.0_dp)
   call run_case('nan_y1', 0.0_dp, qnan, 2.0_dp, 1.0_dp)
   call run_case('nan_x2', 0.0_dp, -1.0_dp, qnan, 1.0_dp)
   call run_case('nan_y2', 0.0_dp, -1.0_dp, 2.0_dp, qnan)
   call run_case('nan_y1_zero_y2', 0.0_dp, qnan, 2.0_dp, 0.0_dp)
   call run_case('nan_x1_equal_y', qnan, 2.0_dp, 2.0_dp, 2.0_dp)
   call run_case('nan_payload', 0.0_dp, payload_nan, 2.0_dp, 1.0_dp)

   close (iout)

contains

   real(dp) function hex_to_real(bits)
      integer(int64), intent(in) :: bits
      hex_to_real = transfer(bits, 0.0_dp)
   end function hex_to_real

   subroutine put_hex(v)
      real(dp), intent(in) :: v
      write (iout, '(1X,Z16.16)', advance='no') transfer(v, 0_int64)
   end subroutine put_hex

   subroutine run_case(name, xx1, yy1, xx2, yy2)
      character(len=*), intent(in) :: name
      real(dp), intent(in) :: xx1, yy1, xx2, yy2
      real(dp) :: res

      res = find0(xx1, yy1, xx2, yy2)

      write (iout, '(A,1X,A)', advance='no') 'CASE', trim(name)
      call put_hex(xx1)
      call put_hex(yy1)
      call put_hex(xx2)
      call put_hex(yy2)
      call put_hex(res)
      write (iout, '(A)') ''
      write (*, '(A,1X,Z16.16,1X,ES24.16)') trim(name), transfer(res, 0_int64), res
   end subroutine run_case

end program find0_oracle
