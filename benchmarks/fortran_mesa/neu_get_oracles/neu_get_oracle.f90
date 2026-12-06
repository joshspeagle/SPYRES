! SPDX-License-Identifier: GPL-3.0-or-later
!
! neu_get oracle driver (Issue #1153).
!
! Links MESA 26.4.1's built libneu.a and probes neu_lib::neu_get across cutoff,
! missing-argument, domain-guard, composition, log10_Tlim, and is_bad(snu) edge
! cases, recording IEEE-754 binary64 hex inputs, flags, info, loss, and sources.

program neu_get_oracle
   use, intrinsic :: iso_fortran_env, only: int64, compiler_version
   use const_def, only: dp, arg_not_provided
   use const_lib, only: const_init
   use math_lib, only: math_init, MATH_BACKEND, exp10
   use neu_def, only: num_neu_types, num_neu_rvs, Tmin_neu, log10Tmin_neu
   use neu_lib, only: neu_get
   implicit none

   integer :: nargs, ierr, iout
   character(len=512) :: outfile, mesa_version_file, mesa_version, sdk_version
   character(len=512) :: compiler, mesa_dir
   real(dp) :: qnan, pinf, ninf, nzero
   logical :: all_on(num_neu_types), all_off(num_neu_types), pair_only(num_neu_types)

   nargs = command_argument_count()
   if (nargs /= 2) stop 'usage: neu_get_oracle <outfile> <mesa_version_file>'
   call get_command_argument(1, outfile)
   call get_command_argument(2, mesa_version_file)

   open(newunit=ierr, file=trim(mesa_version_file), status='old', action='read')
   read(ierr, '(A)') mesa_version
   close(ierr)
   call get_environment_variable('MESASDK_VERSION_STR', sdk_version)
   if (len_trim(sdk_version) == 0) call get_environment_variable('MESASDK_VERSION', sdk_version)
   if (len_trim(sdk_version) == 0) sdk_version = 'unknown'
   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   compiler = compiler_version()

   ierr = 0
   call const_init(mesa_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()

   qnan = transfer(int(Z'7FF8000000000000', int64), 0.0_dp)
   pinf = transfer(int(Z'7FF0000000000000', int64), 0.0_dp)
   ninf = transfer(int(Z'FFF0000000000000', int64), 0.0_dp)
   nzero = transfer(int(Z'8000000000000000', int64), 0.0_dp)
   all_on = .true.
   all_off = .false.
   pair_only = [.true., .false., .false., .false., .false.]

   open(newunit=iout, file=trim(outfile), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'cannot open output'

   write(iout, '(A)') '# SPYRES MESA 26.4.1 neu_get cutoff and validation oracle vectors (#1153)'
   write(iout, '(A)') '# MESA version: ' // trim(adjustl(mesa_version))
   write(iout, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(iout, '(A)') '# compiler: ' // trim(compiler)
   write(iout, '(A)') '# MESA SDK: ' // trim(adjustl(sdk_version))
   write(iout, '(A)') '# math backend: ' // trim(MATH_BACKEND)

   ! 1. Early cutoff T <= Tmin_neu or logT <= log10Tmin_neu before Rho/abar/zbar/log10_Tlim
   call run_case('cutoff_at_Tmin_bad_rest', Tmin_neu, arg_not_provided, arg_not_provided, arg_not_provided, -1.0_dp, 0.0_dp, qnan, all_on)
   call run_case('cutoff_below_Tmin_bad_rest', 5.0e6_dp, 8.0_dp, -1.0_dp, 25.0_dp, 0.0_dp, -2.0_dp, ninf, all_on)
   call run_case('cutoff_T_zero_bad_rest', 0.0_dp, 8.0_dp, -1.0_dp, arg_not_provided, qnan, 0.0_dp, qnan, all_on)
   call run_case('cutoff_T_neg_bad_rest', -1.0_dp, 8.0_dp, arg_not_provided, arg_not_provided, -1.0_dp, -1.0_dp, qnan, all_on)
   call run_case('cutoff_T_ninf', ninf, arg_not_provided, 1.0e5_dp, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('cutoff_at_logTmin_T_omitted', arg_not_provided, log10Tmin_neu, -1.0_dp, arg_not_provided, 0.0_dp, -1.0_dp, qnan, all_on)
   call run_case('cutoff_logT_neg400_T_omitted', arg_not_provided, -400.0_dp, arg_not_provided, arg_not_provided, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('cutoff_logT_ninf', 1.0e8_dp, ninf, 1.0e5_dp, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('cutoff_logT_7_above_Tmin', 1.0e8_dp, 7.0_dp, -1.0_dp, 25.0_dp, qnan, 0.0_dp, qnan, all_on)
   call run_case('cutoff_T_nan_logT_7', qnan, 7.0_dp, -1.0_dp, 5.0_dp, 0.0_dp, 0.0_dp, qnan, all_on)
   call run_case('cutoff_T_1e7_logT_nan', Tmin_neu, qnan, -1.0_dp, 5.0_dp, 0.0_dp, 0.0_dp, qnan, all_on)

   ! 2. Missing T & logT (info = -2), and #1194 arg_not_provided dummy checks (mod_neu.f90:240,266)
   call run_case('missing_T_and_logT', arg_not_provided, arg_not_provided, 1.0e5_dp, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('missing_T_and_logT_missing_Rho', arg_not_provided, arg_not_provided, arg_not_provided, arg_not_provided, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('omitted_T_valid_logT_8', arg_not_provided, 8.0_dp, 1.0e5_dp, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('omitted_T_nan_logT', arg_not_provided, qnan, 1.0e5_dp, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('omitted_T_cutoff_logT_6p5_omitted_Rho_logRho_5', arg_not_provided, 6.5_dp, arg_not_provided, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('omitted_Rho_valid_logRho_5', 1.0e8_dp, 8.0_dp, arg_not_provided, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('omitted_Rho_nan_logRho', 1.0e8_dp, 8.0_dp, arg_not_provided, qnan, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('both_T_and_Rho_omitted_valid_logs', arg_not_provided, 8.0_dp, arg_not_provided, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('both_logs_omitted_T_1e8_Rho_1e5', 1.0e8_dp, arg_not_provided, 1.0e5_dp, arg_not_provided, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('ref_explicit_8_5', exp10(8.0_dp), 8.0_dp, exp10(5.0_dp), 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)

   ! 3. Temperature validation above cutoff
   call run_case('valid_T_omitted_logT', 1.0e8_dp, arg_not_provided, 1.0e5_dp, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('logT_gt_20_direct', 1.0e8_dp, 20.01_dp, arg_not_provided, arg_not_provided, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('T_gt_1e20_omitted_logT', 1.0e21_dp, arg_not_provided, arg_not_provided, arg_not_provided, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('T_pinf_omitted_logT', pinf, arg_not_provided, 1.0e5_dp, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('T_1e8_logT_pinf', 1.0e8_dp, pinf, 1.0e5_dp, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('T_pinf_logT_8', pinf, 8.0_dp, 1.0e5_dp, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('T_nan_logT_8', qnan, 8.0_dp, 1.0e5_dp, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('T_1e8_logT_nan', 1.0e8_dp, qnan, 1.0e5_dp, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('T_1e8_logT_nan_all_off', 1.0e8_dp, qnan, 1.0e5_dp, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_off)

   ! 4. Missing Rho & logRho (info = -3) and Rho/logRho bounds (info = -1)
   call run_case('missing_Rho_and_logRho', 1.0e8_dp, 8.0_dp, arg_not_provided, arg_not_provided, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('valid_Rho_omitted_logRho', 1.0e8_dp, 8.0_dp, 1.0e5_dp, arg_not_provided, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('Rho_zero', 1.0e8_dp, 8.0_dp, 0.0_dp, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('Rho_nzero', 1.0e8_dp, 8.0_dp, nzero, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('Rho_neg', 1.0e8_dp, 8.0_dp, -1.0_dp, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('Rho_ninf', 1.0e8_dp, 8.0_dp, ninf, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('logRho_gt_20', 1.0e8_dp, 8.0_dp, 1.0e5_dp, 20.01_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('Rho_gt_1e20_omitted_logRho', 1.0e8_dp, 8.0_dp, 1.0e21_dp, arg_not_provided, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('Rho_pinf_omitted_logRho', 1.0e8_dp, 8.0_dp, pinf, arg_not_provided, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('Rho_1e5_logRho_pinf', 1.0e8_dp, 8.0_dp, 1.0e5_dp, pinf, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('Rho_nan_logRho_5', 1.0e8_dp, 8.0_dp, qnan, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('Rho_1e5_logRho_nan', 1.0e8_dp, 8.0_dp, 1.0e5_dp, qnan, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('Rho_1e9_logRho_nan_liq', 1.0e8_dp, 8.0_dp, 1.0e9_dp, qnan, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('Rho_1e5_logRho_ninf', 1.0e8_dp, 8.0_dp, 1.0e5_dp, ninf, 12.0_dp, 6.0_dp, 7.5_dp, all_on)

   ! 5. abar/zbar/log10_Tlim above cutoff
   call run_case('abar_zero_all_on', 1.0e8_dp, 8.0_dp, 1.0e5_dp, 5.0_dp, 0.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('abar_zero_all_off', 1.0e8_dp, 8.0_dp, 1.0e5_dp, 5.0_dp, 0.0_dp, 6.0_dp, 7.5_dp, all_off)
   call run_case('abar_neg_all_on', 1.0e8_dp, 8.0_dp, 1.0e5_dp, 5.0_dp, -1.0_dp, 6.0_dp, 7.5_dp, all_on)
   call run_case('abar_neg_all_off', 1.0e8_dp, 8.0_dp, 1.0e5_dp, 5.0_dp, -1.0_dp, 6.0_dp, 7.5_dp, all_off)
   call run_case('abar_nan_all_on', 1.0e8_dp, 8.0_dp, 1.0e5_dp, 5.0_dp, qnan, 6.0_dp, 7.5_dp, all_on)
   call run_case('abar_pinf_all_on', 1.0e8_dp, 8.0_dp, 1.0e5_dp, 5.0_dp, pinf, 6.0_dp, 7.5_dp, all_on)
   call run_case('zbar_zero_all_on', 1.0e8_dp, 8.0_dp, 1.0e5_dp, 5.0_dp, 12.0_dp, 0.0_dp, 7.5_dp, all_on)
   call run_case('zbar_zero_pair_only', 1.0e8_dp, 8.0_dp, 1.0e5_dp, 5.0_dp, 12.0_dp, 0.0_dp, 7.5_dp, pair_only)
   call run_case('zbar_zero_all_off', 1.0e8_dp, 8.0_dp, 1.0e5_dp, 5.0_dp, 12.0_dp, 0.0_dp, 7.5_dp, all_off)
   call run_case('zbar_neg_all_on', 1.0e8_dp, 8.0_dp, 1.0e5_dp, 5.0_dp, 12.0_dp, -1.0_dp, 7.5_dp, all_on)
   call run_case('zbar_nan_all_on', 1.0e8_dp, 8.0_dp, 1.0e5_dp, 5.0_dp, 12.0_dp, qnan, 7.5_dp, all_on)
   call run_case('zbar_pinf_all_on', 1.0e8_dp, 8.0_dp, 1.0e5_dp, 5.0_dp, 12.0_dp, pinf, 7.5_dp, all_on)
   call run_case('tlim_nan_7p25', 10.0_dp**7.25_dp, 7.25_dp, 1.0e5_dp, 5.0_dp, 12.0_dp, 6.0_dp, qnan, all_on)
   call run_case('tlim_ninf_7p25', 10.0_dp**7.25_dp, 7.25_dp, 1.0e5_dp, 5.0_dp, 12.0_dp, 6.0_dp, ninf, all_on)
   call run_case('tlim_pinf_7p25', 10.0_dp**7.25_dp, 7.25_dp, 1.0e5_dp, 5.0_dp, 12.0_dp, 6.0_dp, pinf, all_on)
   call run_case('tlim_pinf_8p0', 1.0e8_dp, 8.0_dp, 1.0e5_dp, 5.0_dp, 12.0_dp, 6.0_dp, pinf, all_on)

   ! 6. is_bad(snu) (info = -1)
   call run_case('bad_snu_tiny_rho', 1.0e8_dp, 8.0_dp, 1.0e-310_dp, -310.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)

   close(iout)

contains

   subroutine put_hex(v)
      real(dp), intent(in) :: v
      write(iout, '(1X,Z16.16)', advance='no') transfer(v, 0_int64)
   end subroutine put_hex

   subroutine run_case(label, t, logt, rho, logrho, abar, zbar, tlim, flags)
      character(len=*), intent(in) :: label
      real(dp), intent(in) :: t, logt, rho, logrho, abar, zbar, tlim
      logical, intent(in) :: flags(num_neu_types)
      real(dp) :: loss(num_neu_rvs), sources(num_neu_types, num_neu_rvs)
      integer :: info, c, d

      loss = -999.0_dp
      sources = -999.0_dp
      info = 99
      call neu_get(t, logt, rho, logrho, abar, zbar, tlim, flags, loss, sources, info)

      write(iout, '(A,1X,A)', advance='no') 'CASE', trim(label)
      call put_hex(t)
      call put_hex(logt)
      call put_hex(rho)
      call put_hex(logrho)
      call put_hex(abar)
      call put_hex(zbar)
      call put_hex(tlim)
      write(iout, '(1X,5L1)', advance='no') flags
      write(iout, '(1X,I0)') info

      write(iout, '(A)', advance='no') 'LOSS'
      do d = 1, num_neu_rvs
         call put_hex(loss(d))
      end do
      write(iout, '(A)') ''

      do c = 1, num_neu_types
         write(iout, '(A,1X,I0)', advance='no') 'SRC', c
         do d = 1, num_neu_rvs
            call put_hex(sources(c, d))
         end do
         write(iout, '(A)') ''
      end do

      write(*, '(A,1X,A,I0,1X,Z16.16)') trim(label), 'info=', info, transfer(loss(1), 0_int64)
   end subroutine run_case

end program neu_get_oracle
