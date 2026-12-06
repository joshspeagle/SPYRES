! SPDX-License-Identifier: GPL-3.0-or-later
!
! brent_safe_zero oracle driver (Issue #1114).
!
! Links MESA 26.4.1's built libnum.a and runs num_lib::brent_safe_zero across
! 10 deterministic test cases (standard smooth roots plus edge cases: same-sign
! endpoints, fa=fb=0, negative-zero endpoints, NaN callback evaluation, +Inf
! endpoint value, and >200 iterations), recording exact IEEE-754 binary64 hex
! values for inputs, every callback evaluation, and the returned root.

module brent_oracle_mod
   use const_def, only: dp
   use iso_fortran_env, only: int64
   use math_lib, only: math_sin => sin
   implicit none

   integer :: ncall = 0
   integer :: iout = 20
   integer :: case_id = 0

contains

   subroutine put_hex(v)
      real(dp), intent(in) :: v
      write (iout, '(1X,Z16.16)', advance='no') transfer(v, 0_int64)
   end subroutine put_hex

   real(dp) function hex_to_real(bits)
      integer(int64), intent(in) :: bits
      hex_to_real = transfer(bits, 0.0_dp)
   end function hex_to_real

   real(dp) function oracle_f(x, dfdx, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: lrpar, lipar
      real(dp), intent(in) :: x
      real(dp), intent(out) :: dfdx
      integer, intent(inout), pointer :: ipar(:)
      real(dp), intent(inout), pointer :: rpar(:)
      integer, intent(out) :: ierr
      real(dp) :: y

      ierr = 0
      dfdx = 0.0_dp
      ncall = ncall + 1

      select case (case_id)
      case (1) ! sin_root: x - 3*sin(1 - x)
         y = x - 3.0_dp * math_sin(1.0_dp - x)
      case (2) ! cubic_root: x^3 - 2
         y = x * x * x - 2.0_dp
      case (3) ! same_sign_pos: x^2 + 1
         y = x * x + 1.0_dp
      case (4) ! same_sign_neg: -(x^2 + 1)
         y = -(x * x + 1.0_dp)
      case (5, 6, 7) ! both_zero, fa_neg_zero, fb_neg_zero: f(x) = x
         y = x
      case (8) ! nan_mid_eval: quiet NaN on call 1, x - 0.3 thereafter
         if (ncall == 1) then
            y = hex_to_real(int(Z'7FF8000000000000', int64))
         else
            y = x - 0.3_dp
         end if
      case (9) ! inf_endpoint: f(x) = x - 0.25
         y = x - 0.25_dp
      case (10) ! over_200_iters: discontinuous step at x = 0
         if (x < 0.0_dp) then
            y = -1.0_dp
         else
            y = 1.0_dp
         end if
      case default
         stop 'unknown case_id'
      end select

      oracle_f = y
      write (iout, '(A,1X,I0)', advance='no') 'CALL', ncall
      call put_hex(x)
      call put_hex(y)
      write (iout, '(A)') ''
   end function oracle_f

end module brent_oracle_mod

program brent_safe_zero_oracle
   use const_def, only: dp
   use iso_fortran_env, only: int64, compiler_version
   use num_lib, only: brent_safe_zero
   use math_lib, only: math_init, MATH_BACKEND, math_sin => sin
   use brent_oracle_mod
   implicit none

   integer, parameter :: lrpar = 1, lipar = 1
   integer, target :: ipar_buf(lipar)
   real(dp), target :: rpar_buf(lrpar)
   integer, pointer :: ipar(:)
   real(dp), pointer :: rpar(:)
   integer :: nargs, ierr
   character(len=256) :: outfile, mesa_version_file, mesa_version, sdk_version
   character(len=512) :: compiler

   nargs = command_argument_count()
   if (nargs /= 2) stop 'usage: brent_safe_zero_oracle <outfile> <mesa_version_file>'
   call get_command_argument(1, outfile)
   call get_command_argument(2, mesa_version_file)
   open (unit=21, file=trim(mesa_version_file), status='old', action='read')
   read (21, '(A)') mesa_version
   close (21)
   call get_environment_variable('MESASDK_VERSION', sdk_version)
   compiler = compiler_version()

   call math_init()
   ipar_buf = 0
   rpar_buf = 0.0_dp
   ipar => ipar_buf
   rpar => rpar_buf

   open (unit=iout, file=trim(outfile), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'cannot open output'

   write (iout, '(A)') '# brent_safe_zero oracle: IEEE-754 binary64 hex inputs, callbacks, and returned roots'
   write (iout, '(A)') '# MESA version: '//trim(mesa_version)
   write (iout, '(A)') '# compiler: '//trim(compiler)
   write (iout, '(A)') '# MESA SDK: '//trim(sdk_version)
   write (iout, '(A)') '# math backend: '//trim(MATH_BACKEND)

   call run_case(1, 'sin_root', 0.0_dp, 10.0_dp, 1.0e-14_dp, 1.0e-6_dp, 1.0e-6_dp, &
      0.0_dp - 3.0_dp * math_sin(1.0_dp - 0.0_dp), 10.0_dp - 3.0_dp * math_sin(1.0_dp - 10.0_dp))
   call run_case(2, 'cubic_root', 0.0_dp, 3.0_dp, 1.0e-14_dp, 1.0e-14_dp, 1.0e-14_dp, &
      -2.0_dp, 25.0_dp)
   call run_case(3, 'same_sign_pos', 0.0_dp, 2.0_dp, 1.0e-14_dp, 1.0e-12_dp, 1.0e-12_dp, &
      1.0_dp, 5.0_dp)
   call run_case(4, 'same_sign_neg', -2.0_dp, 1.0_dp, 1.0e-14_dp, 1.0e-12_dp, 1.0e-12_dp, &
      -5.0_dp, -2.0_dp)
   call run_case(5, 'both_zero', 1.0_dp, 2.0_dp, 1.0e-14_dp, 1.0e-12_dp, 1.0e-12_dp, &
      0.0_dp, 0.0_dp)
   call run_case(6, 'fa_neg_zero', 1.0_dp, 2.0_dp, 1.0e-14_dp, 1.0e-12_dp, 1.0e-12_dp, &
      hex_to_real(int(Z'8000000000000000', int64)), 1.0_dp)
   call run_case(7, 'fb_neg_zero', 1.0_dp, 2.0_dp, 1.0e-14_dp, 1.0e-12_dp, 1.0e-12_dp, &
      1.0_dp, hex_to_real(int(Z'8000000000000000', int64)))
   call run_case(8, 'nan_mid_eval', 0.0_dp, 1.0_dp, 1.0e-14_dp, 1.0e-12_dp, 1.0e-12_dp, &
      -0.3_dp, 0.7_dp)
   call run_case(9, 'inf_endpoint', 0.0_dp, 1.0_dp, 1.0e-14_dp, 1.0e-12_dp, 1.0e-12_dp, &
      -1.0_dp, hex_to_real(int(Z'7FF0000000000000', int64)))
   call run_case(10, 'over_200_iters', -1.0e100_dp, 1.0e100_dp, 0.0_dp, 1.0e-100_dp, 0.0_dp, &
      -1.0_dp, 1.0_dp)

   close (iout)

contains

   subroutine run_case(id, name, a, b, eps, t, epsy, fa, fb)
      integer, intent(in) :: id
      character(len=*), intent(in) :: name
      real(dp), intent(in) :: a, b, eps, t, epsy, fa, fb
      real(dp) :: root
      integer :: local_ierr

      case_id = id
      ncall = 0
      local_ierr = 0

      write (iout, '(A,1X,A)', advance='no') 'CASE', trim(name)
      call put_hex(a)
      call put_hex(b)
      call put_hex(eps)
      call put_hex(t)
      call put_hex(epsy)
      call put_hex(fa)
      call put_hex(fb)
      write (iout, '(A)') ''

      root = brent_safe_zero(a, b, eps, t, epsy, oracle_f, fa, fb, &
         lrpar, rpar, lipar, ipar, local_ierr)

      write (iout, '(A,1X,I0,1X,I0)', advance='no') 'ROOT', ncall, local_ierr
      call put_hex(root)
      write (iout, '(A)') ''
      write (*, '(A,1X,I0,1X,I0,1X,Z16.16)') trim(name), ncall, local_ierr, transfer(root, 0_int64)
   end subroutine run_case

end program brent_safe_zero_oracle
