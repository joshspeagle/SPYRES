! SPDX-License-Identifier: GPL-3.0-or-later
!
! band_multiply_xa oracle driver (Issue #1138).
!
! Links MESA 26.4.1's built libmtx.a and evaluates mtx_lib::band_multiply_xa
! across 13 deterministic cases covering:
! - n == 0 with (kl=0, ku=0, ldab=0), (kl>0, ku>0, ldab=0), and ldab>0
! - compact small-n bands where kl >= n and/or ku >= n with minimal ldab < kl+ku+1
! - standard asymmetric banded matrices and larger padded ldab > kl+ku+1
! - +0.0/-0.0 cancellation, +Inf/-Inf, quiet NaNs, and sentinel values in
!   unused band corners/padding rows
!
! Records exact IEEE-754 binary64 hex values for ab(1:ldab, 1:n), x(1:n), and
! output b(1:n).

program band_multiply_xa_oracle
   use const_def, only: dp
   use iso_fortran_env, only: int64, compiler_version
   use mtx_lib, only: band_multiply_xa
   implicit none

   integer, parameter :: iout = 20
   integer(int64), parameter :: BITS_POS_ZERO = int(Z'0000000000000000', int64)
   integer(int64), parameter :: BITS_NEG_ZERO = int(Z'8000000000000000', int64)
   integer(int64), parameter :: BITS_POS_INF  = int(Z'7FF0000000000000', int64)
   integer(int64), parameter :: BITS_NEG_INF  = int(Z'FFF0000000000000', int64)
   integer(int64), parameter :: BITS_QNAN1    = int(Z'7FF8000000000000', int64)
   integer(int64), parameter :: BITS_QNAN2    = int(Z'FFF8000000000002', int64)

   integer :: nargs, ierr
   character(len=256) :: outfile, mesa_version_file, mesa_version, sdk_version
   character(len=512) :: compiler

   nargs = command_argument_count()
   if (nargs /= 2) stop 'usage: band_multiply_xa_oracle <outfile> <mesa_version_file>'
   call get_command_argument(1, outfile)
   call get_command_argument(2, mesa_version_file)
   open (unit=21, file=trim(mesa_version_file), status='old', action='read')
   read (21, '(A)') mesa_version
   close (21)
   call get_environment_variable('MESASDK_VERSION', sdk_version)
   compiler = compiler_version()

   open (unit=iout, file=trim(outfile), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'cannot open output'

   write (iout, '(A)') '# band_multiply_xa oracle: IEEE-754 binary64 hex inputs and outputs (linked libmtx.a, Issue #1138)'
   write (iout, '(A)') '# MESA version: '//trim(mesa_version)
   write (iout, '(A)') '# compiler: '//trim(compiler)
   write (iout, '(A)') '# MESA SDK: '//trim(sdk_version)
   write (iout, '(A)') '# math backend: CRMATH'
   write (iout, '(A)') '# Format: CASE <name> <n> <kl> <ku> <ldab> | AB_ROW <r0> <n hex> | X <n hex> | B <n hex>'

   call case_n0_zero_bw()
   call case_n0_pos_bw_ldab0()
   call case_n0_pos_bw_ldab4()
   call case_n1_kl1_ku0_ldab1()
   call case_n1_kl2_ku2_ldab3()
   call case_n2_kl2_ku1_ldab3()
   call case_n2_kl2_ku2_ldab4()
   call case_n2_kl0_ku3_ldab4()
   call case_n3_kl3_ku0_ldab3()
   call case_n5_kl1_ku2_standard()
   call case_n6_kl2_ku1_padded_ldab()
   call case_n4_kl1_ku1_zeros_signed()
   call case_n5_kl1_ku1_nan_inf()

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

   subroutine run_and_emit(name, n, kl, ku, ldab, ab2, x_in, b_init)
      character(len=*), intent(in) :: name
      integer, intent(in) :: n, kl, ku, ldab
      real(dp), intent(in) :: ab2(:, :)
      real(dp), intent(in) :: x_in(:)
      real(dp), intent(in) :: b_init(:)

      real(dp), target, allocatable :: ab1_buf(:), x_buf(:), b_buf(:)
      real(dp), pointer :: ab1(:), x(:), b(:)
      integer :: r, j

      allocate (ab1_buf(ldab * n), x_buf(n), b_buf(n))
      if (n > 0) then
         do j = 1, n
            do r = 1, ldab
               ab1_buf((j - 1) * ldab + r) = ab2(r, j)
            end do
         end do
         x_buf(1:n) = x_in(1:n)
         b_buf(1:n) = b_init(1:n)
      end if

      ab1 => ab1_buf
      x => x_buf
      b => b_buf

      call band_multiply_xa(n, kl, ku, ab1, ldab, x, b)

      write (iout, '(A,1X,A,1X,I0,1X,I0,1X,I0,1X,I0)') 'CASE', trim(name), n, kl, ku, ldab
      if (n > 0) then
         do r = 1, ldab
            write (iout, '(A,1X,I0)', advance='no') 'AB_ROW', r - 1
            do j = 1, n
               call put_hex(ab2(r, j))
            end do
            write (iout, '(A)') ''
         end do
      end if
      write (iout, '(A)', advance='no') 'X'
      do j = 1, n
         call put_hex(x_buf(j))
      end do
      write (iout, '(A)') ''
      write (iout, '(A)', advance='no') 'B'
      do j = 1, n
         call put_hex(b_buf(j))
      end do
      write (iout, '(A)') ''

      deallocate (ab1_buf, x_buf, b_buf)
   end subroutine run_and_emit

   subroutine case_n0_zero_bw()
      real(dp) :: ab2(0, 0), x_in(0), b_init(0)
      call run_and_emit('n0_zero_bw', 0, 0, 0, 0, ab2, x_in, b_init)
   end subroutine case_n0_zero_bw

   subroutine case_n0_pos_bw_ldab0()
      real(dp) :: ab2(0, 0), x_in(0), b_init(0)
      call run_and_emit('n0_pos_bw_ldab0', 0, 2, 3, 0, ab2, x_in, b_init)
   end subroutine case_n0_pos_bw_ldab0

   subroutine case_n0_pos_bw_ldab4()
      real(dp) :: ab2(4, 0), x_in(0), b_init(0)
      call run_and_emit('n0_pos_bw_ldab4', 0, 1, 2, 4, ab2, x_in, b_init)
   end subroutine case_n0_pos_bw_ldab4

   subroutine case_n1_kl1_ku0_ldab1()
      real(dp) :: ab2(1, 1), x_in(1), b_init(1)
      ab2(1, 1) = 3.25_dp
      x_in(1) = -1.5_dp
      b_init(1) = 99.0_dp
      call run_and_emit('n1_kl1_ku0_ldab1', 1, 1, 0, 1, ab2, x_in, b_init)
   end subroutine case_n1_kl1_ku0_ldab1

   subroutine case_n1_kl2_ku2_ldab3()
      real(dp) :: ab2(3, 1), x_in(1), b_init(1)
      ! Row 1 and Row 2 are unused because n=1 and ku=2 places A(1,1) at row ku+1=3.
      ab2(1, 1) = hex_to_real(BITS_QNAN1)
      ab2(2, 1) = hex_to_real(BITS_POS_INF)
      ab2(3, 1) = -2.375_dp
      x_in(1) = 0.625_dp
      b_init(1) = hex_to_real(BITS_NEG_ZERO)
      call run_and_emit('n1_kl2_ku2_ldab3', 1, 2, 2, 3, ab2, x_in, b_init)
   end subroutine case_n1_kl2_ku2_ldab3

   subroutine case_n2_kl2_ku1_ldab3()
      real(dp) :: ab2(3, 2), x_in(2), b_init(2)
      ab2 = hex_to_real(BITS_QNAN1)
      ! A = [[1.1, -2.3], [0.7, 3.3]], ab(ku+1+i-j, j) with ku=1
      ab2(2, 1) = 1.1_dp
      ab2(3, 1) = 0.7_dp
      ab2(1, 2) = -2.3_dp
      ab2(2, 2) = 3.3_dp
      ab2(3, 2) = hex_to_real(BITS_NEG_INF)
      x_in = [1.3_dp, -0.7_dp]
      b_init = [hex_to_real(BITS_QNAN2), -123.0_dp]
      call run_and_emit('n2_kl2_ku1_ldab3', 2, 2, 1, 3, ab2, x_in, b_init)
   end subroutine case_n2_kl2_ku1_ldab3

   subroutine case_n2_kl2_ku2_ldab4()
      real(dp) :: ab2(4, 2), x_in(2), b_init(2)
      ab2 = hex_to_real(BITS_QNAN1)
      ! A = [[-0.3, 1.9], [2.7, -0.1]], ab(ku+1+i-j, j) with ku=2
      ab2(3, 1) = -0.3_dp
      ab2(4, 1) = 2.7_dp
      ab2(2, 2) = 1.9_dp
      ab2(3, 2) = -0.1_dp
      ab2(4, 2) = hex_to_real(BITS_NEG_INF)
      x_in = [0.1_dp, 0.3_dp]
      b_init = 7.0_dp
      call run_and_emit('n2_kl2_ku2_ldab4', 2, 2, 2, 4, ab2, x_in, b_init)
   end subroutine case_n2_kl2_ku2_ldab4

   subroutine case_n2_kl0_ku3_ldab4()
      real(dp) :: ab2(4, 2), x_in(2), b_init(2)
      ab2 = hex_to_real(BITS_POS_INF)
      ! A = [[1.25, -3.5], [0.0, 2.75]], ku=3, kl=0 => ab(4+i-j, j)
      ab2(4, 1) = 1.25_dp
      ab2(3, 2) = -3.5_dp
      ab2(4, 2) = 2.75_dp
      x_in = [-0.4_dp, 1.6_dp]
      b_init = 0.0_dp
      call run_and_emit('n2_kl0_ku3_ldab4', 2, 0, 3, 4, ab2, x_in, b_init)
   end subroutine case_n2_kl0_ku3_ldab4

   subroutine case_n3_kl3_ku0_ldab3()
      real(dp) :: ab2(3, 3), x_in(3), b_init(3)
      ab2 = hex_to_real(BITS_QNAN1)
      ! Lower triangular A (kl=3 >= n=3, ku=0, minimal ldab=3):
      ! A = [[1.2, 0, 0], [-0.8, 2.4, 0], [0.3, -1.7, 0.9]]
      ab2(1, 1) = 1.2_dp
      ab2(2, 1) = -0.8_dp
      ab2(3, 1) = 0.3_dp
      ab2(1, 2) = 2.4_dp
      ab2(2, 2) = -1.7_dp
      ab2(1, 3) = 0.9_dp
      x_in = [0.7_dp, -1.1_dp, 2.3_dp]
      b_init = 1.0_dp
      call run_and_emit('n3_kl3_ku0_ldab3', 3, 3, 0, 3, ab2, x_in, b_init)
   end subroutine case_n3_kl3_ku0_ldab3

   subroutine case_n5_kl1_ku2_standard()
      integer, parameter :: n = 5, kl = 1, ku = 2, ldab = 4
      real(dp) :: ab2(ldab, n), x_in(n), b_init(n)
      real(dp) :: a(n, n)
      integer :: i, j

      ab2 = hex_to_real(BITS_QNAN1)
      a = 0.0_dp
      do j = 1, n
         x_in(j) = 0.1_dp * real(j, dp) - 0.35_dp
         b_init(j) = -9.0_dp
         do i = max(1, j - ku), min(n, j + kl)
            a(i, j) = real(2 * i - 3 * j, dp) * 0.17_dp + 0.3_dp / real(i + j, dp)
            ab2(ku + 1 + i - j, j) = a(i, j)
         end do
      end do
      call run_and_emit('n5_kl1_ku2_standard', n, kl, ku, ldab, ab2, x_in, b_init)
   end subroutine case_n5_kl1_ku2_standard

   subroutine case_n6_kl2_ku1_padded_ldab()
      integer, parameter :: n = 6, kl = 2, ku = 1, ldab = 6
      real(dp) :: ab2(ldab, n), x_in(n), b_init(n)
      real(dp) :: val
      integer :: i, j

      ab2 = 1.0e300_dp
      ab2(5:6, :) = hex_to_real(BITS_QNAN1)
      do j = 1, n
         x_in(j) = (-1.0_dp)**j * (1.25_dp + 0.1_dp * real(j, dp))
         b_init(j) = 42.0_dp
         do i = max(1, j - ku), min(n, j + kl)
            val = real(i + 2 * j, dp) * 0.125_dp - 0.1_dp * real(i * j, dp)
            ab2(ku + 1 + i - j, j) = val
         end do
      end do
      call run_and_emit('n6_kl2_ku1_padded_ldab', n, kl, ku, ldab, ab2, x_in, b_init)
   end subroutine case_n6_kl2_ku1_padded_ldab

   subroutine case_n4_kl1_ku1_zeros_signed()
      integer, parameter :: n = 4, kl = 1, ku = 1, ldab = 3
      real(dp) :: ab2(ldab, n), x_in(n), b_init(n)

      ab2 = hex_to_real(BITS_QNAN1)
      ! j=1: 0.0*x(1) + (-0.0)*x(2) => +0.0 accumulator + (-0.0) = +0.0
      ab2(2, 1) = hex_to_real(BITS_POS_ZERO)
      ab2(3, 1) = hex_to_real(BITS_NEG_ZERO)
      ! j=2: (-1.0)*(-0.0) + (-0.0)*(+2.0) + (0.0)*(+0.0) = +0.0 + (-0.0) + 0.0 = +0.0
      ab2(1, 2) = -1.0_dp
      ab2(2, 2) = hex_to_real(BITS_NEG_ZERO)
      ab2(3, 2) = hex_to_real(BITS_POS_ZERO)
      ! j=3: exact cancellation 1.5 - 1.5 = +0.0
      ab2(1, 3) = 0.75_dp
      ab2(2, 3) = -1.5_dp
      ab2(3, 3) = 0.0_dp
      ! j=4: finite non-zero product with -0.0 term
      ab2(1, 4) = hex_to_real(BITS_NEG_ZERO)
      ab2(2, 4) = -3.25_dp

      x_in = [hex_to_real(BITS_NEG_ZERO), 2.0_dp, 1.0_dp, -4.0_dp]
      b_init = [hex_to_real(BITS_NEG_ZERO), hex_to_real(BITS_QNAN1), 1.0_dp, hex_to_real(BITS_NEG_ZERO)]
      call run_and_emit('n4_kl1_ku1_zeros_signed', n, kl, ku, ldab, ab2, x_in, b_init)
   end subroutine case_n4_kl1_ku1_zeros_signed

   subroutine case_n5_kl1_ku1_nan_inf()
      integer, parameter :: n = 5, kl = 1, ku = 1, ldab = 3
      real(dp) :: ab2(ldab, n), x_in(n), b_init(n)

      ab2 = hex_to_real(BITS_QNAN1)
      x_in = [2.0_dp, 3.0_dp, 0.0_dp, 1.5_dp, -2.5_dp]
      b_init = 0.0_dp

      ! j=1: +Inf * 2.0 + 1.0 * 3.0 = +Inf (unused ab2(1,1) stays qNaN)
      ab2(2, 1) = hex_to_real(BITS_POS_INF)
      ab2(3, 1) = 1.0_dp

      ! j=2: +Inf * 2.0 + (-Inf) * 3.0 + 0.0 * 0.0 => Inf - Inf = NaN
      ab2(1, 2) = hex_to_real(BITS_POS_INF)
      ab2(2, 2) = hex_to_real(BITS_NEG_INF)
      ab2(3, 2) = 0.0_dp

      ! j=3: 1.0 * 3.0 + (+Inf) * 0.0 + (-2.0) * 1.5 => 0 * Inf = NaN
      ab2(1, 3) = 1.0_dp
      ab2(2, 3) = hex_to_real(BITS_POS_INF)
      ab2(3, 3) = -2.0_dp

      ! j=4: 4.0 * 0.0 + qNaN2 * 1.5 + 1.0 * (-2.5) => NaN propagation
      ab2(1, 4) = 4.0_dp
      ab2(2, 4) = hex_to_real(BITS_QNAN2)
      ab2(3, 4) = 1.0_dp

      ! j=5: strictly finite column (unused ab2(3,5) stays qNaN)
      ab2(1, 5) = 0.5_dp
      ab2(2, 5) = -1.25_dp

      call run_and_emit('n5_kl1_ku1_nan_inf', n, kl, ku, ldab, ab2, x_in, b_init)
   end subroutine case_n5_kl1_ku1_nan_inf

end program band_multiply_xa_oracle
