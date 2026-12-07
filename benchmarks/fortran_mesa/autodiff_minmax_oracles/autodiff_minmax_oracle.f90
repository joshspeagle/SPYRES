! SPDX-License-Identifier: GPL-3.0-or-later
!
! auto_diff max/min oracle driver (Issue #1148, #1176).
!
! Links MESA 26.4.1's built libauto_diff.a and evaluates max_self, max_self_real,
! max_real_self, min_self, min_self_real, and min_real_self across all 7 dual
! types in spyres-autodiff and 13 IEEE-754 binary64 edge-case/finite pairs.

module autodiff_minmax_oracle_mod
   use const_def, only: dp
   use iso_fortran_env, only: int64
   use auto_diff
   use auto_diff_real_15var_order1_module
   implicit none

   integer, parameter :: N_PAIRS = 13
   integer :: iout = 20

   ! Integer operands of the *_int routines, one per pair: 0 where the dual
   ! value is a signed zero (ties), 2 where it is 2, 1 otherwise.
   integer, dimension(N_PAIRS), parameter :: int_vals = [1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 2, 1]

   character(len=12), dimension(N_PAIRS), parameter :: pair_names = [ &
      'nan_2       ', '2_nan       ', 'nan_nan     ', 'nan1_nan2   ', &
      'n0_p0       ', 'p0_n0       ', 'inf_nan     ', 'nan_inf     ', &
      'ninf_nan    ', 'nan_ninf    ', '1_2         ', '2_1         ', &
      '1_1         ' ]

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
      int(Z'3FF0000000000000', int64), &
      int(Z'4000000000000000', int64), &
      int(Z'3FF0000000000000', int64) ]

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
      int(Z'4000000000000000', int64), &
      int(Z'3FF0000000000000', int64), &
      int(Z'3FF0000000000000', int64) ]

contains

   real(dp) function hex_to_real(bits)
      integer(int64), intent(in) :: bits
      hex_to_real = transfer(bits, 0.0_dp)
   end function hex_to_real

   subroutine emit_record(type_name, op_name, pair_name, a, b, val, d, nd)
      character(len=*), intent(in) :: type_name, op_name, pair_name
      real(dp), intent(in) :: a, b, val
      integer, intent(in) :: nd
      real(dp), intent(in) :: d(nd)
      integer :: k
      write (iout, '(A,1X,A,1X,A,1X,A,1X,Z16.16,1X,Z16.16,1X,I0,1X,Z16.16)', advance='no') &
         'CASE', trim(type_name), trim(op_name), trim(pair_name), &
         transfer(a, 0_int64), transfer(b, 0_int64), nd, transfer(val, 0_int64)
      do k = 1, nd
         write (iout, '(1X,Z16.16)', advance='no') transfer(d(k), 0_int64)
      end do
      write (iout, *)
   end subroutine emit_record

   subroutine fill_order1_seeds(x1, y1, nd)
      integer, intent(in) :: nd
      real(dp), intent(out) :: x1(nd), y1(nd)
      integer :: k
      do k = 1, nd
         x1(k) = 1.7_dp + 0.1_dp * real(k - 1, dp)
         y1(k) = -2.3_dp - 0.1_dp * real(k - 1, dp)
      end do
   end subroutine fill_order1_seeds

   subroutine run_1var_o1()
      type(auto_diff_real_1var_order1) :: x, y, r
      real(dp) :: a, b, d(1)
      integer :: i, k
      do i = 1, N_PAIRS
         k = int_vals(i)
         a = hex_to_real(a_bits(i)); b = hex_to_real(b_bits(i))
         x% val = a; y% val = b
         x% d1val1 = 1.7_dp; y% d1val1 = -2.3_dp
         r = max(x, y); d = [r% d1val1]; call emit_record('1var_o1', 'max_self', pair_names(i), a, b, r% val, d, 1)
         r = max(x, b); d = [r% d1val1]; call emit_record('1var_o1', 'max_self_real', pair_names(i), a, b, r% val, d, 1)
         r = max(a, y); d = [r% d1val1]; call emit_record('1var_o1', 'max_real_self', pair_names(i), a, b, r% val, d, 1)
         r = min(x, y); d = [r% d1val1]; call emit_record('1var_o1', 'min_self', pair_names(i), a, b, r% val, d, 1)
         r = min(x, b); d = [r% d1val1]; call emit_record('1var_o1', 'min_self_real', pair_names(i), a, b, r% val, d, 1)
         r = min(a, y); d = [r% d1val1]; call emit_record('1var_o1', 'min_real_self', pair_names(i), a, b, r% val, d, 1)
         r = max(x, k); d = [r% d1val1]; call emit_record('1var_o1', 'max_self_int', pair_names(i), a, real(k, dp), r% val, d, 1)
         r = max(k, y); d = [r% d1val1]; call emit_record('1var_o1', 'max_int_self', pair_names(i), real(k, dp), b, r% val, d, 1)
         r = min(x, k); d = [r% d1val1]; call emit_record('1var_o1', 'min_self_int', pair_names(i), a, real(k, dp), r% val, d, 1)
         r = min(k, y); d = [r% d1val1]; call emit_record('1var_o1', 'min_int_self', pair_names(i), real(k, dp), b, r% val, d, 1)
      end do
   end subroutine run_1var_o1

   subroutine run_2var_o1()
      type(auto_diff_real_2var_order1) :: x, y, r
      real(dp) :: a, b, x1(2), y1(2), d(2)
      integer :: i, k
      do i = 1, N_PAIRS
         k = int_vals(i)
         a = hex_to_real(a_bits(i)); b = hex_to_real(b_bits(i))
         call fill_order1_seeds(x1, y1, 2)
         x% val = a; x% d1val1 = x1(1); x% d1val2 = x1(2)
         y% val = b; y% d1val1 = y1(1); y% d1val2 = y1(2)
         r = max(x, y); d = [r% d1val1, r% d1val2]; call emit_record('2var_o1', 'max_self', pair_names(i), a, b, r% val, d, 2)
         r = max(x, b); d = [r% d1val1, r% d1val2]; call emit_record('2var_o1', 'max_self_real', pair_names(i), a, b, r% val, d, 2)
         r = max(a, y); d = [r% d1val1, r% d1val2]; call emit_record('2var_o1', 'max_real_self', pair_names(i), a, b, r% val, d, 2)
         r = min(x, y); d = [r% d1val1, r% d1val2]; call emit_record('2var_o1', 'min_self', pair_names(i), a, b, r% val, d, 2)
         r = min(x, b); d = [r% d1val1, r% d1val2]; call emit_record('2var_o1', 'min_self_real', pair_names(i), a, b, r% val, d, 2)
         r = min(a, y); d = [r% d1val1, r% d1val2]; call emit_record('2var_o1', 'min_real_self', pair_names(i), a, b, r% val, d, 2)
         r = max(x, k); d = [r% d1val1, r% d1val2]; call emit_record('2var_o1', 'max_self_int', pair_names(i), a, real(k, dp), r% val, d, 2)
         r = max(k, y); d = [r% d1val1, r% d1val2]; call emit_record('2var_o1', 'max_int_self', pair_names(i), real(k, dp), b, r% val, d, 2)
         r = min(x, k); d = [r% d1val1, r% d1val2]; call emit_record('2var_o1', 'min_self_int', pair_names(i), a, real(k, dp), r% val, d, 2)
         r = min(k, y); d = [r% d1val1, r% d1val2]; call emit_record('2var_o1', 'min_int_self', pair_names(i), real(k, dp), b, r% val, d, 2)
      end do
   end subroutine run_2var_o1

   subroutine run_4var_o1()
      type(auto_diff_real_4var_order1) :: x, y, r
      real(dp) :: a, b, x1(4), y1(4), d(4)
      integer :: i, k
      do i = 1, N_PAIRS
         k = int_vals(i)
         a = hex_to_real(a_bits(i)); b = hex_to_real(b_bits(i))
         call fill_order1_seeds(x1, y1, 4)
         x% val = a; x% d1val1 = x1(1); x% d1val2 = x1(2); x% d1val3 = x1(3); x% d1val4 = x1(4)
         y% val = b; y% d1val1 = y1(1); y% d1val2 = y1(2); y% d1val3 = y1(3); y% d1val4 = y1(4)
         r = max(x, y); d = [r% d1val1, r% d1val2, r% d1val3, r% d1val4]; call emit_record('4var_o1', 'max_self', pair_names(i), a, b, r% val, d, 4)
         r = max(x, b); d = [r% d1val1, r% d1val2, r% d1val3, r% d1val4]; call emit_record('4var_o1', 'max_self_real', pair_names(i), a, b, r% val, d, 4)
         r = max(a, y); d = [r% d1val1, r% d1val2, r% d1val3, r% d1val4]; call emit_record('4var_o1', 'max_real_self', pair_names(i), a, b, r% val, d, 4)
         r = min(x, y); d = [r% d1val1, r% d1val2, r% d1val3, r% d1val4]; call emit_record('4var_o1', 'min_self', pair_names(i), a, b, r% val, d, 4)
         r = min(x, b); d = [r% d1val1, r% d1val2, r% d1val3, r% d1val4]; call emit_record('4var_o1', 'min_self_real', pair_names(i), a, b, r% val, d, 4)
         r = min(a, y); d = [r% d1val1, r% d1val2, r% d1val3, r% d1val4]; call emit_record('4var_o1', 'min_real_self', pair_names(i), a, b, r% val, d, 4)
         r = max(x, k); d = [r% d1val1, r% d1val2, r% d1val3, r% d1val4]; call emit_record('4var_o1', 'max_self_int', pair_names(i), a, real(k, dp), r% val, d, 4)
         r = max(k, y); d = [r% d1val1, r% d1val2, r% d1val3, r% d1val4]; call emit_record('4var_o1', 'max_int_self', pair_names(i), real(k, dp), b, r% val, d, 4)
         r = min(x, k); d = [r% d1val1, r% d1val2, r% d1val3, r% d1val4]; call emit_record('4var_o1', 'min_self_int', pair_names(i), a, real(k, dp), r% val, d, 4)
         r = min(k, y); d = [r% d1val1, r% d1val2, r% d1val3, r% d1val4]; call emit_record('4var_o1', 'min_int_self', pair_names(i), real(k, dp), b, r% val, d, 4)
      end do
   end subroutine run_4var_o1

   subroutine run_15var_o1()
      type(auto_diff_real_15var_order1) :: x, y, r
      real(dp) :: a, b, d(15)
      integer :: i, k
      do i = 1, N_PAIRS
         k = int_vals(i)
         a = hex_to_real(a_bits(i)); b = hex_to_real(b_bits(i))
         x% val = a; y% val = b
         call fill_order1_seeds(x% d1Array, y% d1Array, 15)
         r = max(x, y); d = r% d1Array; call emit_record('15var_o1', 'max_self', pair_names(i), a, b, r% val, d, 15)
         r = max(x, b); d = r% d1Array; call emit_record('15var_o1', 'max_self_real', pair_names(i), a, b, r% val, d, 15)
         r = max(a, y); d = r% d1Array; call emit_record('15var_o1', 'max_real_self', pair_names(i), a, b, r% val, d, 15)
         r = min(x, y); d = r% d1Array; call emit_record('15var_o1', 'min_self', pair_names(i), a, b, r% val, d, 15)
         r = min(x, b); d = r% d1Array; call emit_record('15var_o1', 'min_self_real', pair_names(i), a, b, r% val, d, 15)
         r = min(a, y); d = r% d1Array; call emit_record('15var_o1', 'min_real_self', pair_names(i), a, b, r% val, d, 15)
         r = max(x, k); d = r% d1Array; call emit_record('15var_o1', 'max_self_int', pair_names(i), a, real(k, dp), r% val, d, 15)
         r = max(k, y); d = r% d1Array; call emit_record('15var_o1', 'max_int_self', pair_names(i), real(k, dp), b, r% val, d, 15)
         r = min(x, k); d = r% d1Array; call emit_record('15var_o1', 'min_self_int', pair_names(i), a, real(k, dp), r% val, d, 15)
         r = min(k, y); d = r% d1Array; call emit_record('15var_o1', 'min_int_self', pair_names(i), real(k, dp), b, r% val, d, 15)
      end do
   end subroutine run_15var_o1

   subroutine run_star_o1()
      type(auto_diff_real_star_order1) :: x, y, r
      real(dp) :: a, b, d(33)
      integer :: i, k
      do i = 1, N_PAIRS
         k = int_vals(i)
         a = hex_to_real(a_bits(i)); b = hex_to_real(b_bits(i))
         x% val = a; y% val = b
         call fill_order1_seeds(x% d1Array, y% d1Array, 33)
         r = max(x, y); d = r% d1Array; call emit_record('star_o1', 'max_self', pair_names(i), a, b, r% val, d, 33)
         r = max(x, b); d = r% d1Array; call emit_record('star_o1', 'max_self_real', pair_names(i), a, b, r% val, d, 33)
         r = max(a, y); d = r% d1Array; call emit_record('star_o1', 'max_real_self', pair_names(i), a, b, r% val, d, 33)
         r = min(x, y); d = r% d1Array; call emit_record('star_o1', 'min_self', pair_names(i), a, b, r% val, d, 33)
         r = min(x, b); d = r% d1Array; call emit_record('star_o1', 'min_self_real', pair_names(i), a, b, r% val, d, 33)
         r = min(a, y); d = r% d1Array; call emit_record('star_o1', 'min_real_self', pair_names(i), a, b, r% val, d, 33)
         r = max(x, k); d = r% d1Array; call emit_record('star_o1', 'max_self_int', pair_names(i), a, real(k, dp), r% val, d, 33)
         r = max(k, y); d = r% d1Array; call emit_record('star_o1', 'max_int_self', pair_names(i), real(k, dp), b, r% val, d, 33)
         r = min(x, k); d = r% d1Array; call emit_record('star_o1', 'min_self_int', pair_names(i), a, real(k, dp), r% val, d, 33)
         r = min(k, y); d = r% d1Array; call emit_record('star_o1', 'min_int_self', pair_names(i), real(k, dp), b, r% val, d, 33)
      end do
   end subroutine run_star_o1

   subroutine emit_o2(op_name, pair_name, a, b, r)
      character(len=*), intent(in) :: op_name, pair_name
      real(dp), intent(in) :: a, b
      type(auto_diff_real_2var_order2), intent(in) :: r
      real(dp) :: d(5)
      d = [ r% d1val1, r% d1val2, r% d2val1, r% d1val1_d1val2, r% d2val2 ]
      call emit_record('2var_o2', op_name, pair_name, a, b, r% val, d, 5)
   end subroutine emit_o2

   subroutine run_2var_o2()
      type(auto_diff_real_2var_order2) :: x, y, r
      real(dp) :: a, b
      integer :: i, k
      do i = 1, N_PAIRS
         k = int_vals(i)
         a = hex_to_real(a_bits(i)); b = hex_to_real(b_bits(i))
         x% val = a; x% d1val1 = 1.7_dp; x% d1val2 = -0.5_dp; x% d2val1 = 0.25_dp; x% d1val1_d1val2 = -0.75_dp; x% d2val2 = 1.1_dp
         y% val = b; y% d1val1 = -2.3_dp; y% d1val2 = 0.8_dp; y% d2val1 = -0.4_dp; y% d1val1_d1val2 = 0.65_dp; y% d2val2 = -1.25_dp
         r = max(x, y); call emit_o2('max_self', pair_names(i), a, b, r)
         r = max(x, b); call emit_o2('max_self_real', pair_names(i), a, b, r)
         r = max(a, y); call emit_o2('max_real_self', pair_names(i), a, b, r)
         r = min(x, y); call emit_o2('min_self', pair_names(i), a, b, r)
         r = min(x, b); call emit_o2('min_self_real', pair_names(i), a, b, r)
         r = min(a, y); call emit_o2('min_real_self', pair_names(i), a, b, r)
         r = max(x, k); call emit_o2('max_self_int', pair_names(i), a, real(k, dp), r)
         r = max(k, y); call emit_o2('max_int_self', pair_names(i), real(k, dp), b, r)
         r = min(x, k); call emit_o2('min_self_int', pair_names(i), a, real(k, dp), r)
         r = min(k, y); call emit_o2('min_int_self', pair_names(i), real(k, dp), b, r)
      end do
   end subroutine run_2var_o2

   subroutine emit_o3(op_name, pair_name, a, b, r)
      character(len=*), intent(in) :: op_name, pair_name
      real(dp), intent(in) :: a, b
      type(auto_diff_real_2var_order3), intent(in) :: r
      real(dp) :: d(9)
      d = [ r% d1val1, r% d1val2, r% d2val1, r% d1val1_d1val2, r% d2val2, &
            r% d3val1, r% d2val1_d1val2, r% d1val1_d2val2, r% d3val2 ]
      call emit_record('2var_o3', op_name, pair_name, a, b, r% val, d, 9)
   end subroutine emit_o3

   subroutine run_2var_o3()
      type(auto_diff_real_2var_order3) :: x, y, r
      real(dp) :: a, b
      integer :: i, k
      do i = 1, N_PAIRS
         k = int_vals(i)
         a = hex_to_real(a_bits(i)); b = hex_to_real(b_bits(i))
         x% val = a; x% d1val1 = 1.7_dp; x% d1val2 = -0.5_dp; x% d2val1 = 0.25_dp; x% d1val1_d1val2 = -0.75_dp; x% d2val2 = 1.1_dp
         x% d3val1 = 0.15_dp; x% d2val1_d1val2 = -0.35_dp; x% d1val1_d2val2 = 0.55_dp; x% d3val2 = -0.95_dp
         y% val = b; y% d1val1 = -2.3_dp; y% d1val2 = 0.8_dp; y% d2val1 = -0.4_dp; y% d1val1_d1val2 = 0.65_dp; y% d2val2 = -1.25_dp
         y% d3val1 = -0.25_dp; y% d2val1_d1val2 = 0.45_dp; y% d1val1_d2val2 = -0.65_dp; y% d3val2 = 0.85_dp
         r = max(x, y); call emit_o3('max_self', pair_names(i), a, b, r)
         r = max(x, b); call emit_o3('max_self_real', pair_names(i), a, b, r)
         r = max(a, y); call emit_o3('max_real_self', pair_names(i), a, b, r)
         r = min(x, y); call emit_o3('min_self', pair_names(i), a, b, r)
         r = min(x, b); call emit_o3('min_self_real', pair_names(i), a, b, r)
         r = min(a, y); call emit_o3('min_real_self', pair_names(i), a, b, r)
         r = max(x, k); call emit_o3('max_self_int', pair_names(i), a, real(k, dp), r)
         r = max(k, y); call emit_o3('max_int_self', pair_names(i), real(k, dp), b, r)
         r = min(x, k); call emit_o3('min_self_int', pair_names(i), a, real(k, dp), r)
         r = min(k, y); call emit_o3('min_int_self', pair_names(i), real(k, dp), b, r)
      end do
   end subroutine run_2var_o3

end module autodiff_minmax_oracle_mod

program autodiff_minmax_oracle
   use autodiff_minmax_oracle_mod
   implicit none

   character(len=256) :: out_path, ver_path, ver_str
   integer :: nargs, iver, ios

   nargs = command_argument_count()
   if (nargs < 1) then
      write (*, '(A)') 'usage: autodiff_minmax_oracle <out.hex> [mesa_version_number]'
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
   write (iout, '(A,A,A)') '# MESA ', trim(ver_str), ' auto_diff max/min oracle output (linked libauto_diff.a, Issue #1148)'
   write (iout, '(A)') '# Columns: CASE <type> <op> <pair> <a_hex> <b_hex> <nd> <val_hex> <d_hex_1>..<d_hex_nd>'

   call run_1var_o1()
   call run_2var_o1()
   call run_4var_o1()
   call run_15var_o1()
   call run_star_o1()
   call run_2var_o2()
   call run_2var_o3()

   close (iout)
   write (*, '(A,A)') 'wrote ', trim(out_path)
end program autodiff_minmax_oracle
