! SPDX-License-Identifier: GPL-3.0-or-later
!
! Nelder-Mead and mod_random oracle driver (num live switch 2).
!
! Links MESA 26.4.1's built libnum.a and calls num_lib NM_simplex
! (num/public/num_simplex.dek -> num/private/mod_simplex.f90) and
! mod_random (num/private/mod_random.f90). Every callback is recorded:
! the operation code, the trial point, the value returned and the ierr set,
! as IEEE-754 binary64 hexadecimal words, followed by the counters,
! `ierr`, the returned `f_final` (only when ierr == 0, otherwise it is
! unset upstream), `x_final`, and the final seed.
!
! Runs (the run name is the first command line argument; the second names
! the output file, the third the MESA version file):
!   rosen2_plain     2-D Rosenbrock, no bounds, no ARS, centroid power 0,
!                    x_atol = 1d-6, x_rtol = 1d-3 (x_atol /= x_rtol).
!   wood_ars         test_simplex.f90 WD: bounds enforced, ARS, centroid power 1.
!   er_ars           test_simplex.f90 ER: bounds enforced, ARS, centroid power 1.
!   quad_power_half  convex quadratic, centroid power 0.5, bounds enforced.
!   rosen2_retry     the first evaluations of the initial simplex fail
!                    (ierr = -1 while |x(j)-x_first(j)| > 0.15), exercising
!                    the 20-try halving retry (mod_simplex.f90:238-250).
!   rosen2_stop      the 25th call sets ierr = -1 (as astero simplex_f does
!                    for chi2 < simplex_chi2_tol); the search returns.
!   quant_shrink_fail  the first shrink call sets ierr = -1; the search goes on
!                    (mod_simplex.f90:370-382).
!   quant_shrink     quantized quadratic: plateaus force shrinks.
!   quant_ars        the same in 3-D with bounds enforced and ARS.
!   rosen2_restart   start_from_given_simplex_and_f = .true.
!   rosen2_nan_f     the 6th and 11th objective values are NaN, so the
!                    simplex ordering and the convergence test see NaN f.
!   rosen2_nan_x     x_first(2) is NaN: every vertex and every convergence
!                    term max(abs(s(i,j)), abs(s(i,lo))) sees NaN
!                    (mod_simplex.f90 convergence test, object maxsd).
!   random           r8_uniform_01, i4_uniform and perm_uniform sequences.
!
! Record format:
!   # <header lines>
!   START <j> <x(1)> ... <x(n)> <f>      (restart run only: the given simplex)
!   CALL <k> <op_code> <x(1)> ... <x(n)> <f> <ierr>
!   RESULT <num_iters> <num_fcn_calls> <num_fcn_calls_for_ars>
!          <num_accepted_for_ars> <ierr> <seed> <f_final or -> <x_final(1:n)>
! and, for `random`:
!   R8 <seed_out> <value>
!   I4 <a> <b> <seed_out> <value>
!   PERM <n> <base> <seed_out> <p(1)> ... <p(n)>

module simplex_oracle_mod
   use const_def, only: dp
   use iso_fortran_env, only: int64
   implicit none
   integer :: iout = 20
   integer :: ncall = 0
   integer :: mode = 0   ! 1 retry, 2 stop, 3 shrink, 4 NaN objective on calls 6 and 11
   integer :: which = 0  ! objective: 1 rosen2, 2 wood, 3 er, 4 quad, 5 quantized
   logical :: shrink_failed = .false.
   real(dp) :: first_x(4)
contains

   subroutine put_hex(v)
      real(dp), intent(in) :: v
      write (iout, '(1X,Z16.16)', advance='no') transfer(v, 0_int64)
   end subroutine put_hex

   real(dp) function nan_value()
      nan_value = transfer(int(Z'7FF8000000000000', int64), 0d0)
   end function nan_value

   real(dp) function objective(n, x)
      integer, intent(in) :: n
      real(dp), intent(in) :: x(:)
      integer :: i
      real(dp) :: t1, t2
      select case (which)
      case (1)
         t1 = 1d0 - x(1)
         t2 = x(2) - x(1)*x(1)
         objective = t1*t1 + 100d0*(t2*t2)
      case (2)
         objective = 0
         do i = 1, n/4
            objective = objective + &
               100d0*((x(i + 1) - x(i)*x(i))**2) + (1d0 - x(i))**2 + &
               90d0*((x(i + 3) - x(i + 2)*x(i + 2))**2) + (1d0 - x(i + 2))**2 + &
               100d0*((x(i + 1) + x(i + 3) - 2d0)**2) + &
               ((x(i + 1) - x(i + 3))**2)/sqrt(10d0)
         end do
      case (3)
         objective = 0
         do i = 1, n - 1
            objective = objective + 100d0*((x(i + 1) - x(i)*x(i))**2) + (1d0 - x(i))**2
         end do
      case (5)
         ! quantized quadratic: plateaus make contractions fail
         t1 = 0d0
         do i = 1, n
            t1 = t1 + (x(i) - 0.3d0)*(x(i) - 0.3d0)
         end do
         objective = real(nint(8d0*t1), dp)/8d0 + 0.5d0
      case default
         objective = 1d0
         do i = 1, n
            objective = objective + real(i, dp)*((x(i) - 0.25d0*real(i, dp))**2)
         end do
      end select
   end function objective

   real(dp) function fcn(n, x, lrpar, rpar, lipar, ipar, op_code, ierr)
      integer, intent(in) :: n
      real(dp), intent(in) :: x(:)
      integer, intent(in) :: lrpar, lipar
      integer, intent(inout), pointer :: ipar(:)
      real(dp), intent(inout), pointer :: rpar(:)
      integer, intent(in) :: op_code
      integer, intent(out) :: ierr
      integer :: i
      ierr = 0
      ncall = ncall + 1
      fcn = objective(n, x)
      select case (mode)
      case (1)
         if (op_code == 1) then
            do i = 1, n
               if (abs(x(i) - first_x(i)) > 0.15d0) ierr = -1
            end do
         end if
      case (2)
         if (ncall == 25) ierr = -1
      case (4)
         if (ncall == 6 .or. ncall == 11) fcn = nan_value()
      case (3)
         if (op_code == 7 .and. .not. shrink_failed) then
            shrink_failed = .true.
            ierr = -1
         end if
      end select
      write (iout, '(A,1X,I0,1X,I0)', advance='no') 'CALL', ncall, op_code
      do i = 1, n
         call put_hex(x(i))
      end do
      call put_hex(fcn)
      write (iout, '(1X,I0)') ierr
   end function fcn

end module simplex_oracle_mod

program simplex_oracle
   use iso_fortran_env, only: compiler_version
   use const_def, only: dp
   use num_lib, only: NM_simplex
   use mod_random, only: r8_uniform_01, i4_uniform, perm_uniform
   use math_lib, only: math_init, MATH_BACKEND
   use simplex_oracle_mod
   implicit none

   character(len=256) :: run, outfile, mesa_version_file, mesa_version, sdk_version
   character(len=512) :: compiler
   integer :: ierr
   integer, parameter :: nmax = 4
   real(dp) :: x_first(nmax), x_lower(nmax), x_upper(nmax), x_final(nmax)
   real(dp) :: simplex(nmax, nmax + 1), f(nmax + 1), f_final
   real(dp) :: x_atol, x_rtol, cwp, alpha, beta, gamma, delta
   integer :: n, seed, iter_max, fcn_calls_max
   logical :: enforce, ars, restart
   integer :: lrpar, lipar
   integer, pointer :: ipar(:)
   real(dp), pointer :: rpar(:)
   integer :: num_iters, num_fcn_calls, num_fcn_calls_for_ars, num_accepted_for_ars
   integer :: i, j, k, p(8)
   real(dp) :: dummy_ierr_unused
   real(dp) :: r

   if (command_argument_count() /= 3) &
      stop 'usage: simplex_oracle <run> <outfile> <mesa_version_file>'
   call get_command_argument(1, run)
   call get_command_argument(2, outfile)
   call get_command_argument(3, mesa_version_file)
   open (unit=21, file=trim(mesa_version_file), status='old', action='read')
   read (21, '(A)') mesa_version
   close (21)
   call get_environment_variable('MESASDK_VERSION', sdk_version)
   compiler = compiler_version()
   call math_init()

   open (unit=iout, file=trim(outfile), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'cannot open output'
   write (iout, '(A)') '# simplex oracle run: '//trim(run)
   write (iout, '(A)') '# MESA version: '//trim(mesa_version)
   write (iout, '(A)') '# compiler: '//trim(compiler)
   write (iout, '(A)') '# MESA SDK: '//trim(sdk_version)
   write (iout, '(A)') '# math backend: '//trim(MATH_BACKEND)

   lrpar = 0; lipar = 0
   allocate (rpar(lrpar), ipar(lipar))
   x_atol = 1d-10; x_rtol = 1d-10
   cwp = 0d0; enforce = .false.; ars = .false.; restart = .false.
   seed = 1074698122
   iter_max = 250; fcn_calls_max = 2000
   alpha = 1d0; beta = 2d0; gamma = 0.5d0; delta = 0.5d0
   x_lower = 0; x_upper = 0; x_first = 0
   mode = 0

   select case (trim(run))
   case ('rosen2_plain')
      which = 1; n = 2
      x_first(1:2) = [-0.5d0, 0.8d0]; x_lower(1:2) = -2d0; x_upper(1:2) = 2d0
      x_atol = 1d-6; x_rtol = 1d-3
   case ('wood_ars')
      which = 2; n = 4
      x_first(1:4) = [-3d0, -1d0, -3d0, -1d0]
      x_lower(1:4) = [-4d0, -2d0, -4d0, -2d0]; x_upper(1:4) = 2d0
      enforce = .true.; ars = .true.; cwp = 1d0
   case ('er_ars')
      which = 3; n = 4
      x_first(1:4) = 3d0; x_lower(1:4) = -2d0; x_upper(1:4) = 5d0
      enforce = .true.; ars = .true.; cwp = 1d0
   case ('quad_power_half')
      which = 4; n = 3
      x_first(1:3) = 0d0; x_lower(1:3) = -2d0; x_upper(1:3) = 2d0
      enforce = .true.; cwp = 0.5d0; x_atol = 1d-8; x_rtol = 1d-4
   case ('rosen2_retry')
      which = 1; n = 2; mode = 1
      x_first(1:2) = [-0.5d0, 0.8d0]; x_lower(1:2) = -2d0; x_upper(1:2) = 2d0
      first_x(1:2) = x_first(1:2)
   case ('rosen2_stop')
      which = 1; n = 2; mode = 2
      x_first(1:2) = [-0.5d0, 0.8d0]; x_lower(1:2) = -2d0; x_upper(1:2) = 2d0
   case ('quant_shrink_fail')
      which = 5; n = 2; mode = 3
      x_first(1:2) = [-0.5d0, 0.8d0]; x_lower(1:2) = -2d0; x_upper(1:2) = 2d0
      enforce = .true.; cwp = 0d0
   case ('quant_shrink')
      which = 5; n = 2
      x_first(1:2) = [-0.5d0, 0.8d0]; x_lower(1:2) = -2d0; x_upper(1:2) = 2d0
   case ('quant_ars')
      which = 5; n = 3
      x_first(1:3) = [-0.5d0, 0.8d0, 1.5d0]; x_lower(1:3) = -2d0; x_upper(1:3) = 2d0
      enforce = .true.; ars = .true.; fcn_calls_max = 60
   case ('rosen2_nan_f')
      which = 1; n = 2; mode = 4; iter_max = 40; fcn_calls_max = 120
      x_first(1:2) = [-0.5d0, 0.8d0]; x_lower(1:2) = -2d0; x_upper(1:2) = 2d0
   case ('rosen2_nan_x')
      which = 1; n = 2; iter_max = 10; fcn_calls_max = 60
      x_first(1) = -0.5d0; x_first(2) = transfer(int(Z'7FF8000000000000', int64), 0d0)
      x_lower(1:2) = -2d0; x_upper(1:2) = 2d0
   case ('rosen2_restart')
      which = 1; n = 2; restart = .true.
      x_first(1:2) = [-0.5d0, 0.8d0]; x_lower(1:2) = -2d0; x_upper(1:2) = 2d0
      simplex(1:2, 1) = [-0.5d0, 0.8d0]
      simplex(1:2, 2) = [-0.25d0, 0.8d0]
      simplex(1:2, 3) = [-0.5d0, 1.05d0]
      do j = 1, 3
         f(j) = objective(2, simplex(1:2, j))
         write (iout, '(A,1X,I0)', advance='no') 'START', j
         call put_hex(simplex(1, j))
         call put_hex(simplex(2, j))
         call put_hex(f(j))
         write (iout, '(A)') ''
      end do
   case ('random')
      which = 0; n = 0
   case default
      stop 'unknown run'
   end select

   if (trim(run) == 'random') then
      seed = 12345
      do k = 1, 5
         r = r8_uniform_01(seed)
         write (iout, '(A,1X,I0)', advance='no') 'R8', seed
         call put_hex(r)
         write (iout, '(A)') ''
      end do
      seed = 107461921
      do k = 1, 8
         i = i4_uniform(1, 6, seed)
         write (iout, '(A,1X,I0,1X,I0,1X,I0,1X,I0)') 'I4', 1, 6, seed, i
      end do
      seed = 987654321
      do k = 1, 4
         i = i4_uniform(-3, 4, seed)
         write (iout, '(A,1X,I0,1X,I0,1X,I0,1X,I0)') 'I4', -3, 4, seed, i
      end do
      seed = 1074698122
      do k = 1, 3
         i = i4_uniform(5, 5, seed)
         write (iout, '(A,1X,I0,1X,I0,1X,I0,1X,I0)') 'I4', 5, 5, seed, i
      end do
      seed = 24681357
      do k = 0, 1
         call perm_uniform(6, k, seed, p)
         write (iout, '(A,1X,I0,1X,I0,1X,I0)', advance='no') 'PERM', 6, k, seed
         do j = 1, 6
            write (iout, '(1X,I0)', advance='no') p(j)
         end do
         write (iout, '(A)') ''
      end do
   else
      call NM_simplex( &
         n, x_lower(1:n), x_upper(1:n), x_first(1:n), x_final(1:n), f_final, &
         simplex(1:n, 1:n + 1), f(1:n + 1), restart, &
         fcn, x_atol, x_rtol, iter_max, fcn_calls_max, &
         cwp, enforce, ars, seed, alpha, beta, gamma, delta, &
         lrpar, rpar, lipar, ipar, &
         num_iters, num_fcn_calls, num_fcn_calls_for_ars, &
         num_accepted_for_ars, ierr)
      write (iout, '(A,5(1X,I0),1X,I0)', advance='no') 'RESULT', num_iters, &
         num_fcn_calls, num_fcn_calls_for_ars, num_accepted_for_ars, ierr, seed
      if (ierr == 0) then
         call put_hex(f_final)
         do i = 1, n
            call put_hex(x_final(i))
         end do
      else
         write (iout, '(A)', advance='no') ' -'
      end if
      write (iout, '(A)') ''
   end if
   close (iout)
end program simplex_oracle
