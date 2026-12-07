! SPDX-License-Identifier: GPL-3.0-or-later
!
! auto_diff_real_tdc max/min oracle driver (Issue #1181, #1148, #1176).
!
! Links MESA 26.4.1's built libauto_diff.a and evaluates max_self, max_self_real,
! max_real_self, min_self, min_self_real, and min_real_self for
! auto_diff_real_tdc across 17 IEEE-754 binary64 edge-case and finite pairs
! (102 cases total).

module autodiff_tdc_minmax_oracle_mod
   use const_def, only: dp
   use iso_fortran_env, only: int64
   use auto_diff
   implicit none

   integer, parameter :: N_PAIRS = 17
   integer, parameter :: N_VARS = 33
   integer, parameter :: N_DERIV = 1 + 2 * N_VARS
   integer :: iout = 20

   ! Integer operands of the *_int routines, one per pair: 0 where the dual
   ! value is a signed zero (ties), 2 for the pair 2_1, 1 otherwise.
   integer, dimension(N_PAIRS), parameter :: int_vals = [1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1]

   character(len=12), dimension(N_PAIRS), parameter :: pair_names = [ &
      'nan_2       ', '2_nan       ', 'nan_nan     ', 'nan1_nan2   ', &
      'n0_p0       ', 'p0_n0       ', 'inf_nan     ', 'nan_inf     ', &
      'ninf_nan    ', 'nan_ninf    ', 'inf_inf     ', 'ninf_ninf   ', &
      '1_2         ', '2_1         ', '1_1         ', 'n2_n1       ', &
      'n1_n2       ' ]

   integer(int64), dimension(N_PAIRS), parameter :: a_bits = [ &
      int(Z'7FF8000000000000', int64), &
      int(Z'4000000000000000', int64), &
      int(Z'7FF8000000000000', int64), &
      int(Z'7FF8000000000001', int64), &
      int(Z'8000000000000000', int64), &
      int(Z'0000000000000000', int64), &
      int(Z'7FF0000000000000', int64), &
      int(Z'7FF8000000000000', int64), &
      int(Z'FFF0000000000000', int64), &
      int(Z'7FF8000000000000', int64), &
      int(Z'7FF0000000000000', int64), &
      int(Z'FFF0000000000000', int64), &
      int(Z'3FF0000000000000', int64), &
      int(Z'4000000000000000', int64), &
      int(Z'3FF0000000000000', int64), &
      int(Z'C000000000000000', int64), &
      int(Z'BFF0000000000000', int64) ]

   integer(int64), dimension(N_PAIRS), parameter :: b_bits = [ &
      int(Z'4000000000000000', int64), &
      int(Z'7FF8000000000000', int64), &
      int(Z'7FF8000000000000', int64), &
      int(Z'FFF8000000000002', int64), &
      int(Z'0000000000000000', int64), &
      int(Z'8000000000000000', int64), &
      int(Z'7FF8000000000000', int64), &
      int(Z'7FF0000000000000', int64), &
      int(Z'7FF8000000000000', int64), &
      int(Z'FFF0000000000000', int64), &
      int(Z'7FF0000000000000', int64), &
      int(Z'FFF0000000000000', int64), &
      int(Z'4000000000000000', int64), &
      int(Z'3FF0000000000000', int64), &
      int(Z'3FF0000000000000', int64), &
      int(Z'BFF0000000000000', int64), &
      int(Z'C000000000000000', int64) ]

contains

   real(dp) function hex_to_real(bits)
      integer(int64), intent(in) :: bits
      hex_to_real = transfer(bits, 0.0_dp)
   end function hex_to_real

   subroutine emit_record(op_name, pair_name, a, b, r)
      character(len=*), intent(in) :: op_name, pair_name
      real(dp), intent(in) :: a, b
      type(auto_diff_real_tdc), intent(in) :: r
      real(dp) :: d(N_DERIV)
      integer :: k
      d(1) = r% d1val1
      d(2:1 + N_VARS) = r% d1Array(1:N_VARS)
      d(2 + N_VARS:N_DERIV) = r% d1val1_d1Array(1:N_VARS)
      write (iout, '(A,1X,A,1X,A,1X,A,1X,Z16.16,1X,Z16.16,1X,I0,1X,Z16.16)', advance='no') &
         'CASE', 'tdc', trim(op_name), trim(pair_name), &
         transfer(a, 0_int64), transfer(b, 0_int64), N_DERIV, transfer(r% val, 0_int64)
      do k = 1, N_DERIV
         write (iout, '(1X,Z16.16)', advance='no') transfer(d(k), 0_int64)
      end do
      write (iout, *)
   end subroutine emit_record

   subroutine fill_tdc_seeds(x, y, a, b)
      type(auto_diff_real_tdc), intent(out) :: x, y
      real(dp), intent(in) :: a, b
      integer :: k
      x% val = a
      y% val = b
      x% d1val1 = 1.7_dp
      y% d1val1 = -2.3_dp
      do k = 1, N_VARS
         x% d1Array(k) = 1.7_dp + 0.1_dp * real(k - 1, dp)
         y% d1Array(k) = -2.3_dp - 0.1_dp * real(k - 1, dp)
         x% d1val1_d1Array(k) = -0.37_dp + 0.05_dp * real(k - 1, dp)
         y% d1val1_d1Array(k) = 0.63_dp - 0.05_dp * real(k - 1, dp)
      end do
   end subroutine fill_tdc_seeds

   subroutine run_tdc()
      type(auto_diff_real_tdc) :: x, y, r
      real(dp) :: a, b
      integer :: i, k
      do i = 1, N_PAIRS
         k = int_vals(i)
         a = hex_to_real(a_bits(i))
         b = hex_to_real(b_bits(i))
         call fill_tdc_seeds(x, y, a, b)
         r = max(x, y); call emit_record('max_self', pair_names(i), a, b, r)
         r = max(x, b); call emit_record('max_self_real', pair_names(i), a, b, r)
         r = max(a, y); call emit_record('max_real_self', pair_names(i), a, b, r)
         r = min(x, y); call emit_record('min_self', pair_names(i), a, b, r)
         r = min(x, b); call emit_record('min_self_real', pair_names(i), a, b, r)
         r = min(a, y); call emit_record('min_real_self', pair_names(i), a, b, r)
         r = max(x, k); call emit_record('max_self_int', pair_names(i), a, real(k, dp), r)
         r = max(k, y); call emit_record('max_int_self', pair_names(i), real(k, dp), b, r)
         r = min(x, k); call emit_record('min_self_int', pair_names(i), a, real(k, dp), r)
         r = min(k, y); call emit_record('min_int_self', pair_names(i), real(k, dp), b, r)
      end do
   end subroutine run_tdc

end module autodiff_tdc_minmax_oracle_mod

program autodiff_tdc_minmax_oracle
   use autodiff_tdc_minmax_oracle_mod
   implicit none

   character(len=256) :: out_path, ver_path, ver_str
   integer :: nargs, iver, ios

   nargs = command_argument_count()
   if (nargs < 1) then
      write (*, '(A)') 'usage: autodiff_tdc_minmax_oracle <out.hex> [mesa_version_number]'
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
   write (iout, '(A,A,A)') '# MESA ', trim(ver_str), ' auto_diff_real_tdc max/min oracle output (linked libauto_diff.a, Issue #1181)'
   write (iout, '(A)') '# mesa_version: r26.4.1'
   write (iout, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write (iout, '(A)') '# mesasdk_version: x86_64-linux-26.6.1'
   write (iout, '(A)') '# math_backend: CRMATH'
   write (iout, '(A)') '# Columns: CASE <type> <op> <pair> <a_hex> <b_hex> <nd> <val_hex> <d_hex_1>..<d_hex_67>'

   call run_tdc()

   close (iout)
   write (*, '(A,A)') 'wrote ', trim(out_path)
end program autodiff_tdc_minmax_oracle
