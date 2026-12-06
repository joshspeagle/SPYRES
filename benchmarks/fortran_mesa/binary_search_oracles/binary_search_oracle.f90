! SPDX-License-Identifier: GPL-3.0-or-later
!
! binary_search oracle driver (Issue #1117).
!
! Links MESA 26.4.1's built libnum.a and runs num_lib::binary_search across
! deterministic test cases covering increasing and decreasing arrays, n=0, n=1,
! val == vec(1), duplicates, out-of-range, hint edge cases, NaN in val/vec,
! non-monotonic arrays, +/-Inf, and -0.0/+0.0.

program binary_search_oracle
   use const_def, only: dp
   use iso_fortran_env, only: int64, compiler_version
   use num_lib, only: binary_search
   use math_lib, only: math_init, MATH_BACKEND
   implicit none

   integer :: iout = 20
   integer :: nargs, ierr
   character(len=256) :: outfile, mesa_version_file, mesa_version, sdk_version
   character(len=512) :: compiler
   real(dp) :: qnan, snan, pinf, ninf, nzero, pzero

   nargs = command_argument_count()
   if (nargs /= 2) stop 'usage: binary_search_oracle <outfile> <mesa_version_file>'
   call get_command_argument(1, outfile)
   call get_command_argument(2, mesa_version_file)
   open (unit=21, file=trim(mesa_version_file), status='old', action='read')
   read (21, '(A)') mesa_version
   close (21)
   call get_environment_variable('MESASDK_VERSION', sdk_version)
   compiler = compiler_version()

   call math_init()

   qnan = hex_to_real(int(Z'7FF8000000000000', int64))
   snan = hex_to_real(int(Z'7FF0000000000001', int64))
   pinf = hex_to_real(int(Z'7FF0000000000000', int64))
   ninf = -pinf
   nzero = hex_to_real(int(Z'8000000000000000', int64))
   pzero = 0.0_dp

   open (unit=iout, file=trim(outfile), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'cannot open output'

   write (iout, '(A)') '# binary_search oracle: IEEE-754 binary64 hex inputs and returned 1-based loc'
   write (iout, '(A)') '# MESA version: '//trim(mesa_version)
   write (iout, '(A)') '# compiler: '//trim(compiler)
   write (iout, '(A)') '# MESA SDK: '//trim(sdk_version)
   write (iout, '(A)') '# math backend: '//trim(MATH_BACKEND)

   ! n = 0
   call run_empty('n0_empty', 0, 1.5_dp)
   call run_empty('n0_hint_pos', 2, 1.5_dp)
   call run_empty('n0_nan_val', 0, qnan)

   ! n = 1
   call run_case('n1_below', [5.0_dp], 0, 1.0_dp)
   call run_case('n1_equal', [5.0_dp], 0, 5.0_dp)
   call run_case('n1_above', [5.0_dp], 0, 9.0_dp)
   call run_case('n1_nan_val', [5.0_dp], 1, qnan)
   call run_case('n1_nan_vec', [qnan], 0, 5.0_dp)

   ! n = 2
   call run_case('n2_inc_below', [1.0_dp, 3.0_dp], 0, 0.5_dp)
   call run_case('n2_inc_eq_first', [1.0_dp, 3.0_dp], 0, 1.0_dp)
   call run_case('n2_inc_mid', [1.0_dp, 3.0_dp], 0, 2.0_dp)
   call run_case('n2_inc_eq_last', [1.0_dp, 3.0_dp], 0, 3.0_dp)
   call run_case('n2_inc_above', [1.0_dp, 3.0_dp], 0, 4.0_dp)
   call run_case('n2_dec_above', [3.0_dp, 1.0_dp], 0, 4.0_dp)
   call run_case('n2_dec_eq_first', [3.0_dp, 1.0_dp], 0, 3.0_dp)
   call run_case('n2_dec_mid', [3.0_dp, 1.0_dp], 0, 2.0_dp)
   call run_case('n2_dec_eq_last', [3.0_dp, 1.0_dp], 0, 1.0_dp)
   call run_case('n2_dec_below', [3.0_dp, 1.0_dp], 0, 0.5_dp)

   ! Standard increasing and decreasing arrays
   call run_case('inc_below', [1.0_dp, 2.0_dp, 4.0_dp, 8.0_dp, 16.0_dp], 0, 0.5_dp)
   call run_case('inc_eq_first', [1.0_dp, 2.0_dp, 4.0_dp, 8.0_dp, 16.0_dp], 0, 1.0_dp)
   call run_case('inc_eq_mid', [1.0_dp, 2.0_dp, 4.0_dp, 8.0_dp, 16.0_dp], 0, 4.0_dp)
   call run_case('inc_interior', [1.0_dp, 2.0_dp, 4.0_dp, 8.0_dp, 16.0_dp], 0, 5.0_dp)
   call run_case('inc_eq_last', [1.0_dp, 2.0_dp, 4.0_dp, 8.0_dp, 16.0_dp], 0, 16.0_dp)
   call run_case('inc_above', [1.0_dp, 2.0_dp, 4.0_dp, 8.0_dp, 16.0_dp], 0, 20.0_dp)

   call run_case('dec_above', [16.0_dp, 8.0_dp, 4.0_dp, 2.0_dp, 1.0_dp], 0, 20.0_dp)
   call run_case('dec_eq_first', [16.0_dp, 8.0_dp, 4.0_dp, 2.0_dp, 1.0_dp], 0, 16.0_dp)
   call run_case('dec_eq_mid', [16.0_dp, 8.0_dp, 4.0_dp, 2.0_dp, 1.0_dp], 0, 4.0_dp)
   call run_case('dec_interior', [16.0_dp, 8.0_dp, 4.0_dp, 2.0_dp, 1.0_dp], 0, 5.0_dp)
   call run_case('dec_eq_last', [16.0_dp, 8.0_dp, 4.0_dp, 2.0_dp, 1.0_dp], 0, 1.0_dp)
   call run_case('dec_below', [16.0_dp, 8.0_dp, 4.0_dp, 2.0_dp, 1.0_dp], 0, 0.5_dp)

   ! val == vec(1) fast path and duplicates
   call run_case('inc_dup_start_eq', [1.0_dp, 1.0_dp, 2.0_dp, 3.0_dp], 0, 1.0_dp)
   call run_case('inc_dup_start_hint2', [1.0_dp, 1.0_dp, 2.0_dp, 3.0_dp], 2, 1.0_dp)
   call run_case('dec_dup_start_eq', [3.0_dp, 3.0_dp, 2.0_dp, 1.0_dp], 0, 3.0_dp)
   call run_case('dec_dup_start_hint2', [3.0_dp, 3.0_dp, 2.0_dp, 1.0_dp], 2, 3.0_dp)
   call run_case('all_equal_eq', [2.0_dp, 2.0_dp, 2.0_dp, 2.0_dp], 0, 2.0_dp)
   call run_case('all_equal_lt', [2.0_dp, 2.0_dp, 2.0_dp, 2.0_dp], 0, 1.0_dp)
   call run_case('all_equal_gt', [2.0_dp, 2.0_dp, 2.0_dp, 2.0_dp], 0, 3.0_dp)
   call run_case('inc_dup_mid_eq', [1.0_dp, 2.0_dp, 2.0_dp, 2.0_dp, 5.0_dp], 0, 2.0_dp)
   call run_case('dec_dup_mid_eq', [5.0_dp, 2.0_dp, 2.0_dp, 2.0_dp, 1.0_dp], 0, 2.0_dp)
   call run_case('inc_dup_end_eq', [1.0_dp, 2.0_dp, 5.0_dp, 5.0_dp], 0, 5.0_dp)
   call run_case('dec_dup_end_eq', [5.0_dp, 2.0_dp, 1.0_dp, 1.0_dp], 0, 1.0_dp)
   call run_case('neg_zero_eq_pos_zero', [nzero, 1.0_dp, 2.0_dp], 0, pzero)
   call run_case('pos_zero_eq_neg_zero', [pzero, 1.0_dp, 2.0_dp], 0, nzero)

   ! Hint edge cases (valid, negative, zero, n, > n, off-by-1)
   call run_case('inc_hint_exact', [1.0_dp, 2.0_dp, 4.0_dp, 8.0_dp, 16.0_dp], 3, 5.0_dp)
   call run_case('inc_hint_neg', [1.0_dp, 2.0_dp, 4.0_dp, 8.0_dp, 16.0_dp], -2, 5.0_dp)
   call run_case('inc_hint_eq_n', [1.0_dp, 2.0_dp, 4.0_dp, 8.0_dp, 16.0_dp], 5, 5.0_dp)
   call run_case('inc_hint_gt_n', [1.0_dp, 2.0_dp, 4.0_dp, 8.0_dp, 16.0_dp], 99, 5.0_dp)
   call run_case('inc_hint_off_by_1_minus', [1.0_dp, 2.0_dp, 4.0_dp, 8.0_dp, 16.0_dp], 2, 5.0_dp)
   call run_case('inc_hint_off_by_1_plus', [1.0_dp, 2.0_dp, 4.0_dp, 8.0_dp, 16.0_dp], 4, 5.0_dp)
   call run_case('dec_hint_exact', [16.0_dp, 8.0_dp, 4.0_dp, 2.0_dp, 1.0_dp], 2, 5.0_dp)
   call run_case('dec_hint_off_by_1', [16.0_dp, 8.0_dp, 4.0_dp, 2.0_dp, 1.0_dp], 3, 5.0_dp)

   ! Unsorted / non-monotonic arrays with hints (separates exact hint from +-1 window)
   call run_case('unsorted_inc_no_hint', [0.0_dp, 5.0_dp, 1.0_dp, 4.0_dp, 2.0_dp, 10.0_dp], 0, 3.0_dp)
   call run_case('unsorted_inc_hint_exact', [0.0_dp, 5.0_dp, 1.0_dp, 4.0_dp, 2.0_dp, 10.0_dp], 1, 3.0_dp)
   call run_case('unsorted_inc_hint_off1', [0.0_dp, 5.0_dp, 1.0_dp, 4.0_dp, 2.0_dp, 10.0_dp], 2, 3.0_dp)
   call run_case('unsorted_inc_hint_eq_n', [0.0_dp, 5.0_dp, 2.0_dp, 10.0_dp], 4, 3.0_dp)
   call run_case('unsorted_inc_hint_valid_3', [0.0_dp, 5.0_dp, 2.0_dp, 10.0_dp], 3, 3.0_dp)
   call run_case('unsorted_dec_off1', [10.0_dp, 4.0_dp, 8.0_dp, 1.0_dp, 9.0_dp, 0.0_dp], 2, 5.0_dp)
   call run_case('unsorted_dec_hint_eq_n', [10.0_dp, 4.0_dp, 8.0_dp, 1.0_dp], 4, 5.0_dp)
   call run_case('unsorted_equal_ends_gt', [1.0_dp, 5.0_dp, 1.0_dp], 0, 2.0_dp)
   call run_case('unsorted_equal_ends_lt', [1.0_dp, 5.0_dp, 1.0_dp], 0, 0.5_dp)

   ! NaN in val and vec (tests loc = -1 and vec(n) < vec(1) NaN orientation)
   call run_case('inc_nan_val', [1.0_dp, 2.0_dp, 4.0_dp, 8.0_dp, 16.0_dp], 0, qnan)
   call run_case('inc_nan_val_hint2', [1.0_dp, 2.0_dp, 4.0_dp, 8.0_dp, 16.0_dp], 2, qnan)
   call run_case('inc_snan_val', [1.0_dp, 2.0_dp, 4.0_dp, 8.0_dp, 16.0_dp], 0, snan)
   call run_case('dec_nan_val', [16.0_dp, 8.0_dp, 4.0_dp, 2.0_dp, 1.0_dp], 0, qnan)
   call run_case('inc_nan_mid_hit_left', [1.0_dp, 2.0_dp, qnan, 8.0_dp, 16.0_dp], 0, 1.5_dp)
   call run_case('inc_nan_mid_miss', [1.0_dp, 2.0_dp, qnan, 8.0_dp, 16.0_dp], 0, 5.0_dp)
   call run_case('inc_nan_mid_hint_off1', [0.0_dp, qnan, 2.0_dp, 5.0_dp, 10.0_dp], 2, 3.0_dp)
   call run_case('inc_nan_mid_hint_hit', [0.0_dp, qnan, 2.0_dp, 5.0_dp, 10.0_dp], 3, 3.0_dp)
   call run_case('inc_nan_first_hit', [qnan, 2.0_dp, 3.0_dp, 4.0_dp], 0, 2.5_dp)
   call run_case('inc_nan_first_miss', [qnan, 2.0_dp, 3.0_dp, 4.0_dp], 0, 1.5_dp)
   call run_case('inc_nan_last_hit', [1.0_dp, 2.0_dp, 3.0_dp, qnan], 0, 2.5_dp)
   call run_case('inc_nan_last_miss', [1.0_dp, 2.0_dp, 3.0_dp, qnan], 0, 3.5_dp)
   call run_case('dec_nan_mid_miss', [16.0_dp, 8.0_dp, qnan, 2.0_dp, 1.0_dp], 0, 5.0_dp)
   call run_case('dec_nan_first_miss', [qnan, 8.0_dp, 4.0_dp, 1.0_dp], 0, 5.0_dp)
   call run_case('dec_nan_last_miss', [16.0_dp, 8.0_dp, 4.0_dp, qnan], 0, 2.0_dp)

   ! Inf edge cases
   call run_case('inc_inf_val_pos', [1.0_dp, 2.0_dp, 4.0_dp, 8.0_dp, 16.0_dp], 0, pinf)
   call run_case('inc_inf_val_neg', [1.0_dp, 2.0_dp, 4.0_dp, 8.0_dp, 16.0_dp], 0, ninf)
   call run_case('inc_inf_endpoints', [ninf, 1.0_dp, 2.0_dp, pinf], 0, 1.5_dp)
   call run_case('dec_inf_endpoints', [pinf, 2.0_dp, 1.0_dp, ninf], 0, 1.5_dp)
   call run_case('inc_pinf_eq_first', [pinf, pinf, pinf], 0, pinf)

   close (iout)

contains

   subroutine put_hex(v)
      real(dp), intent(in) :: v
      write (iout, '(1X,Z16.16)', advance='no') transfer(v, 0_int64)
   end subroutine put_hex

   real(dp) function hex_to_real(bits)
      integer(int64), intent(in) :: bits
      hex_to_real = transfer(bits, 0.0_dp)
   end function hex_to_real

   subroutine run_empty(name, hint, val)
      character(len=*), intent(in) :: name
      integer, intent(in) :: hint
      real(dp), intent(in) :: val
      real(dp) :: empty_buf(1)
      integer :: loc

      loc = binary_search(0, empty_buf(1:0), hint, val)
      write (iout, '(A,1X,A,1X,I0,1X,I0)', advance='no') 'CASE', trim(name), 0, hint
      call put_hex(val)
      write (iout, '(1X,I0)') loc
      write (iout, '(A)') 'VEC NONE'
      write (*, '(A,1X,I0,1X,I0)') trim(name), 0, loc
   end subroutine run_empty

   subroutine run_case(name, vec, hint, val)
      character(len=*), intent(in) :: name
      real(dp), intent(in) :: vec(:)
      integer, intent(in) :: hint
      real(dp), intent(in) :: val
      integer :: n, i, loc

      n = size(vec)
      loc = binary_search(n, vec, hint, val)
      write (iout, '(A,1X,A,1X,I0,1X,I0)', advance='no') 'CASE', trim(name), n, hint
      call put_hex(val)
      write (iout, '(1X,I0)') loc
      write (iout, '(A)', advance='no') 'VEC'
      do i = 1, n
         call put_hex(vec(i))
      end do
      write (iout, '(A)') ''
      write (*, '(A,1X,I0,1X,I0)') trim(name), n, loc
   end subroutine run_case

end program binary_search_oracle
