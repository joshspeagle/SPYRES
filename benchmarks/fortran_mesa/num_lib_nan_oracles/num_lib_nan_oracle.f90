! SPDX-License-Identifier: GPL-3.0-or-later
!
! NaN, signed-zero and infinity oracle rows for num_lib routines whose Fortran
! min/max compile to an operand order that only NaN (and a tie of signed
! zeros) can reveal (num live switch 2).
!
! Links MESA 26.4.1's built libnum.a and calls num_lib find0_quadratic,
! find_max_quadratic, dfridr and safe_root_with_guess. Record format, every
! real as 16 hexadecimal digits of transfer(value, 0_int64):
!   Q <name> xx1 yy1 xx2 yy2 xx3 yy3 x ierr          (find0_quadratic)
!   M <name> x1 y1 x2 y2 x3 y3 xmax ymax ierr        (find_max_quadratic)
!   D <name> hx nan_below result err                 (dfridr; func(d) =
!        d + 0.5 d^3 unless |d| < nan_below, when it is NaN)
!   S <name> x_guess dx epsx epsy mode result ierr ncalls
!   F <x> <y> <dfdx>                                 (each callback of the run
!        named by the preceding S row's inputs, written before its S row)
!   (safe_root_with_guess: f(x) = x*x - 2, dfdx = 2x, with NaN replaced per
!    mode: 1 none, 2 dfdx NaN on every call, 3 dfdx NaN on the 2nd call,
!    4 y NaN on the 2nd call, 5 y NaN on the 1st call)

module nan_oracle_mod
   use const_def, only: dp
   use iso_fortran_env, only: int64
   implicit none
   integer :: iout = 20
   integer :: mode = 1, ncall = 0
   real(dp) :: nan_below = 0d0
contains

   function qnan() result(v)
      real(dp) :: v
      v = transfer(int(Z'7FF8000000000000', int64), 0d0)
   end function qnan

   subroutine put_hex(v)
      real(dp), intent(in) :: v
      write (iout, '(1X,Z16.16)', advance='no') transfer(v, 0_int64)
   end subroutine put_hex

   function dfunc(delta_x) result(val)
      real(dp), intent(in) :: delta_x
      real(dp) :: val
      if (abs(delta_x) < nan_below) then
         val = qnan()
      else
         val = delta_x + 0.5d0*delta_x*delta_x*delta_x
      end if
   end function dfunc

   real(dp) function froot(x, dfdx, lrpar, rpar, lipar, ipar, ierr)
      real(dp), intent(in) :: x
      real(dp), intent(out) :: dfdx
      integer, intent(in) :: lrpar, lipar
      integer, intent(inout), pointer :: ipar(:)
      real(dp), intent(inout), pointer :: rpar(:)
      integer, intent(out) :: ierr
      ierr = 0
      ncall = ncall + 1
      ! MESA's search can iterate without end on NaN input: the callback
      ! reports a failure (ierr = -1) once 60 calls were made.
      if (ncall > 60) ierr = -1
      froot = x*x - 2d0
      dfdx = 2d0*x
      select case (mode)
      case (2)
         dfdx = qnan()
      case (3)
         if (ncall == 2) dfdx = qnan()
      case (4)
         if (ncall == 2) froot = qnan()
      case (5)
         if (ncall == 1) froot = qnan()
      end select
      write (iout, '(A)', advance='no') 'F'
      call put_hex(x)
      call put_hex(froot)
      call put_hex(dfdx)
      write (iout, '(A)') ''
   end function froot

end module nan_oracle_mod

program num_lib_nan_oracle
   use const_def, only: dp, arg_not_provided
   use iso_fortran_env, only: int64, compiler_version
   use num_lib, only: find0_quadratic, find_max_quadratic, dfridr, safe_root_with_guess
   use math_lib, only: math_init, MATH_BACKEND
   use nan_oracle_mod
   implicit none

   character(len=256) :: outfile, mesa_version_file, mesa_version, sdk_version
   character(len=512) :: compiler
   integer :: ierr, k
   real(dp) :: pinf, ninf, nz, nan
   real(dp) :: c(6, 24)
   character(len=14) :: names(24)

   if (command_argument_count() /= 2) stop 'usage: num_lib_nan_oracle <out> <version_file>'
   call get_command_argument(1, outfile)
   call get_command_argument(2, mesa_version_file)
   open (unit=21, file=trim(mesa_version_file), status='old', action='read')
   read (21, '(A)') mesa_version
   close (21)
   call get_environment_variable('MESASDK_VERSION', sdk_version)
   compiler = compiler_version()
   call math_init()
   pinf = transfer(int(Z'7FF0000000000000', int64), 0d0)
   ninf = transfer(int(Z'FFF0000000000000', int64), 0d0)
   nz = transfer(int(Z'8000000000000000', int64), 0d0)
   nan = qnan()

   open (unit=iout, file=trim(outfile), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'cannot open output'
   write (iout, '(A)') '# num_lib NaN/signed-zero/Inf oracle rows'
   write (iout, '(A)') '# MESA version: '//trim(mesa_version)
   write (iout, '(A)') '# compiler: '//trim(compiler)
   write (iout, '(A)') '# MESA SDK: '//trim(sdk_version)
   write (iout, '(A)') '# math backend: '//trim(MATH_BACKEND)

   ! three-point cases (x1 y1 x2 y2 x3 y3), g(x) = (x-3)(x-8) values
   names(1) = 'regular'; c(:, 1) = [1d0, 10d0, 2d0, 4d0, 4d0, -4d0]
   names(2) = 'regular_desc'; c(:, 2) = [4d0, -4d0, 2d0, 4d0, 1d0, 10d0]
   names(3) = 'nan_x1'; c(:, 3) = [nan, 10d0, 2d0, 4d0, 4d0, -4d0]
   names(4) = 'nan_y1'; c(:, 4) = [1d0, nan, 2d0, 4d0, 4d0, -4d0]
   names(5) = 'nan_x2'; c(:, 5) = [1d0, 10d0, nan, 4d0, 4d0, -4d0]
   names(6) = 'nan_y2'; c(:, 6) = [1d0, 10d0, 2d0, nan, 4d0, -4d0]
   names(7) = 'nan_x3'; c(:, 7) = [1d0, 10d0, 2d0, 4d0, nan, -4d0]
   names(8) = 'nan_y3'; c(:, 8) = [1d0, 10d0, 2d0, 4d0, 4d0, nan]
   names(9) = 'zero_x1'; c(:, 9) = [0d0, 10d0, 2d0, 4d0, 4d0, -4d0]
   names(10) = 'negzero_x1'; c(:, 10) = [nz, 10d0, 2d0, 4d0, 4d0, -4d0]
   names(11) = 'negzero_x2'; c(:, 11) = [-1d0, 10d0, nz, 4d0, 1d0, -4d0]
   names(12) = 'zero_x2_negzero_x3'; c(:, 12) = [-1d0, 10d0, 0d0, 4d0, nz, -4d0]
   names(13) = 'negzero_x2_x3'; c(:, 13) = [-1d0, 10d0, nz, 4d0, 0d0, -4d0]
   names(14) = 'all_x_zero'; c(:, 14) = [0d0, 10d0, nz, 4d0, 0d0, -4d0]
   names(15) = 'inf_x3'; c(:, 15) = [1d0, 10d0, 2d0, 4d0, pinf, -4d0]
   names(16) = 'ninf_x1'; c(:, 16) = [ninf, 10d0, 2d0, 4d0, 4d0, -4d0]
   names(17) = 'inf_y2'; c(:, 17) = [1d0, 10d0, 2d0, pinf, 4d0, -4d0]
   names(18) = 'inf_y1_y3'; c(:, 18) = [1d0, pinf, 2d0, 4d0, 4d0, ninf]
   names(19) = 'same_x'; c(:, 19) = [2d0, 10d0, 2d0, 4d0, 2d0, -4d0]
   names(20) = 'two_nan'; c(:, 20) = [nan, 10d0, nan, 4d0, 4d0, -4d0]
   names(21) = 'nan_x1_x3'; c(:, 21) = [nan, 10d0, 2d0, 4d0, nan, -4d0]
   names(22) = 'bad_order'; c(:, 22) = [1d0, 10d0, 5d0, 4d0, 4d0, -4d0]
   names(23) = 'neg_s2'; c(:, 23) = [1d0, 1d0, 2d0, 5d0, 3d0, 1d0]
   names(24) = 'tie_y'; c(:, 24) = [1d0, 3d0, 2d0, 3d0, 3d0, 3d0]
   do k = 1, 24
      call run_q(trim(names(k)), c(1, k), c(2, k), c(3, k), c(4, k), c(5, k), c(6, k))
      call run_m(trim(names(k)), c(1, k), c(2, k), c(3, k), c(4, k), c(5, k), c(6, k))
   end do

   ! dfridr: NaN below a step threshold makes entries of the Neville table NaN
   call run_d('plain', 0.5d0, 0d0)
   call run_d('nan_below_0p3', 0.5d0, 0.3d0)
   call run_d('nan_below_0p2', 0.5d0, 0.2d0)
   call run_d('nan_below_0p1', 0.5d0, 0.1d0)
   call run_d('nan_below_0p01', 0.5d0, 0.01d0)
   call run_d('nan_everywhere', 0.5d0, 1d0)

   ! safe_root_with_guess
   call run_s('plain', 1.5d0, 0.1d0, 1d-10, 1d-10, 1)
   call run_s('dfdx_nan_always', 1.5d0, 0.1d0, 1d-10, 1d-10, 2)
   call run_s('dfdx_nan_2nd', 1.5d0, 0.1d0, 1d-10, 1d-10, 3)
   call run_s('y_nan_2nd', 1.5d0, 0.1d0, 1d-10, 1d-10, 4)
   call run_s('epsy_nan', 1.5d0, 0.1d0, 1d-10, nan, 1)
   call run_s('epsx_nan', 1.5d0, 0.1d0, nan, 1d-10, 1)
   call run_s('epsy_nan_dfdx_nan', 1.5d0, 0.1d0, 1d-10, nan, 2)
   call run_s('eps_zero', 1.5d0, 0.1d0, 0d0, nz, 1)
   ! guess within epsy of the root: the test abs(y) < max(epsy, abs(dydx)*epsx)
   ! is decided by the NaN operand's position in the compiled max
   call run_s('root_dfdx_nan', 1.4142135623730951d0, 0.1d0, 1d-10, 1d-10, 2)
   call run_s('root_epsy_nan', 1.4142135623730951d0, 0.1d0, 1d-10, nan, 1)
   call run_s('root_epsx_nan', 1.4142135623730951d0, 0.1d0, nan, 1d-10, 1)
   call run_s('root_epsx_epsy_nan', 1.4142135623730951d0, 0.1d0, nan, nan, 1)
   call run_s('root_y_nan', 1.4142135623730951d0, 0.1d0, 1d-10, 1d-10, 5)

   close (iout)

contains

   subroutine run_q(name, a, b, c1, d, e, f)
      character(len=*), intent(in) :: name
      real(dp), intent(in) :: a, b, c1, d, e, f
      real(dp) :: x
      integer :: ierr
      x = find0_quadratic(a, b, c1, d, e, f, ierr)
      write (iout, '(A,1X,A)', advance='no') 'Q', name
      call put_hex(a); call put_hex(b); call put_hex(c1)
      call put_hex(d); call put_hex(e); call put_hex(f)
      call put_hex(x)
      write (iout, '(1X,I0)') ierr
   end subroutine run_q

   subroutine run_m(name, a, b, c1, d, e, f)
      character(len=*), intent(in) :: name
      real(dp), intent(in) :: a, b, c1, d, e, f
      real(dp) :: xm, ym
      integer :: ierr
      call find_max_quadratic(a, b, c1, d, e, f, xm, ym, ierr)
      write (iout, '(A,1X,A)', advance='no') 'M', name
      call put_hex(a); call put_hex(b); call put_hex(c1)
      call put_hex(d); call put_hex(e); call put_hex(f)
      call put_hex(xm); call put_hex(ym)
      write (iout, '(1X,I0)') ierr
   end subroutine run_m

   subroutine run_d(name, hx, below)
      character(len=*), intent(in) :: name
      real(dp), intent(in) :: hx, below
      real(dp) :: r, err
      nan_below = below
      r = dfridr(hx, dfunc, err)
      write (iout, '(A,1X,A)', advance='no') 'D', name
      call put_hex(hx); call put_hex(below); call put_hex(r); call put_hex(err)
      write (iout, '(A)') ''
   end subroutine run_d

   subroutine run_s(name, xg, dx, epsx, epsy, m)
      character(len=*), intent(in) :: name
      real(dp), intent(in) :: xg, dx, epsx, epsy
      integer, intent(in) :: m
      real(dp) :: r
      integer :: ierr, lrpar, lipar
      integer, pointer :: ipar(:)
      real(dp), pointer :: rpar(:)
      lrpar = 0; lipar = 0
      allocate (rpar(1), ipar(1))
      mode = m; ncall = 0
      r = safe_root_with_guess(froot, xg, dx, arg_not_provided, arg_not_provided, &
                               arg_not_provided, arg_not_provided, 3, 20, epsx, epsy, &
                               lrpar, rpar, lipar, ipar, ierr)
      write (iout, '(A,1X,A)', advance='no') 'S', name
      call put_hex(xg); call put_hex(dx); call put_hex(epsx); call put_hex(epsy)
      write (iout, '(1X,I0)', advance='no') m
      call put_hex(r)
      write (iout, '(1X,I0,1X,I0)') ierr, ncall
      deallocate (rpar, ipar)
   end subroutine run_s

end program num_lib_nan_oracle
