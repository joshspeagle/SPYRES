! SPDX-License-Identifier: GPL-3.0-or-later
! Generate IEEE-754 binary64 hex, integer, and string parity reference vectors
! against compiled MESA 26.4.1 (`libionization.a` + `CRMATH`) for #1277 / #1154 / #1155.

program gen_ionization_oracles
   use, intrinsic :: iso_fortran_env, only: int64, compiler_version
   use const_def, only: dp, mesa_data_dir, arg_not_provided
   use const_lib, only: const_init
   use math_lib, only: math_init, MATH_BACKEND
   use ionization_def
   use ionization_lib
   use ion_tables_eval
   use ion_tables_load
   use mod_ionization
   implicit none

   character(len=512) :: mesa_dir, out_path, scratch_dir, sdk_ver, mesa_ver
   character(len=512) :: orig_data_dir, compiler, fflags_str
   integer :: ierr, u
   real(dp) :: qnan, nnan, pinf, ninf, nzero

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   if (len_trim(fflags_str) == 0) fflags_str = 'default'
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_ionization_oracles.tsv'
   end if
   if (command_argument_count() >= 2) then
      call get_command_argument(2, scratch_dir)
   else
      scratch_dir = 'build/scratch_mesa'
   end if

   compiler = compiler_version()
   qnan = transfer(int(Z'7FF8000000000000', int64), 0.0_dp)
   nnan = transfer(int(Z'FFF8000000000000', int64), 0.0_dp)
   pinf = transfer(int(Z'7FF0000000000000', int64), 0.0_dp)
   ninf = transfer(int(Z'FFF0000000000000', int64), 0.0_dp)
   nzero = transfer(int(Z'8000000000000000', int64), 0.0_dp)

   ierr = 0
   call const_init(mesa_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   orig_data_dir = mesa_data_dir
   call math_init()
   call read_ver(mesa_dir, mesa_ver)

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output file'

   write(u, '(A)') '# SPYRES MESA 26.4.1 ionization parity oracle vectors (#1277, #1154, #1155)'
   write(u, '(A)') '# mesa_version: ' // trim(adjustl(mesa_ver))
   write(u, '(A)') '# mesa_git_tag: 26.4.1'
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# compiler: ' // trim(compiler)
   write(u, '(A)') '# mesasdk_version: ' // trim(adjustl(sdk_ver))
   write(u, '(A)') '# math_backend: ' // trim(MATH_BACKEND)
   write(u, '(A)') '# fflags: ' // trim(adjustl(fflags_str))
   write(u, '(A)') 'kind	case_id	slot	ierr	int_val	str_val	hex_bits	decimal'

   ! Initialize ionization with Z1_suffix = '' (matching star_job.defaults:2813)
   call init_ion_pass('')

   call emit_grid_meta_rows(u, 'suffix_empty')
   call emit_locate_rows(u)
   call emit_do_interp_rows(u)
   call emit_xtable_rows(u)
   call emit_x_rows(u)
   call emit_z_rows(u)
   call emit_results_rows(u, 'empty')
   call emit_filenames_rows(u, 'empty', '')

   ! Emit hermetic Z1_suffix = '_CO_1' filename rows (without external table eval rows)
   call emit_filenames_rows(u, 'co1', '_CO_1')

   ! mod_ionization probes (chi_info, chi_effective, do_load, fe56_file, create_interpolants, fe56_he4)
   call emit_chi_rows(u)
   call emit_fe56_rows(u, scratch_dir, orig_data_dir)

   ! Synthetic scratch probes for Load1_ion_Table / Make_ion_Interpolation_Data / ion_read_sizes
   call emit_synthetic_loader_rows(u, scratch_dir, orig_data_dir)

   close(u)
   write(*, '(A)') 'Wrote MESA 26.4.1 ionization parity oracle table.'

contains

   subroutine read_ver(mdir, ver)
      character(len=*), intent(in) :: mdir
      character(len=*), intent(out) :: ver
      integer :: iu, io
      ver = 'unknown'
      open(newunit=iu, file=trim(mdir)//'/data/version_number', status='old', action='read', iostat=io)
      if (io == 0) then
         read(iu, '(A)', iostat=io) ver
         close(iu)
      end if
   end subroutine read_ver

   subroutine init_ion_pass(suffix)
      character(len=*), intent(in) :: suffix
      integer :: ierr_loc
      ierr_loc = 0
      call ionization_init('ion', suffix, '', .false., ierr_loc)
      if (ierr_loc /= 0) stop 'ionization_init failed'
      call Load_ion_Table(ierr_loc)
      if (ierr_loc /= 0) stop 'Load_ion_Table failed'
   end subroutine init_ion_pass

   subroutine reset_ion_tables()
      nullify(ion_tbl)
      if (associated(ion_tbl1)) deallocate(ion_tbl1)
      if (associated(ion_logQs)) deallocate(ion_logQs)
      if (associated(ion_logTs)) deallocate(ion_logTs)
      ion_root_is_initialized = .false.
      ion_is_initialized = .false.
   end subroutine reset_ion_tables

   pure function to_hex(x) result(h)
      real(dp), intent(in) :: x
      character(len=18) :: h
      integer(int64) :: bits
      bits = transfer(x, 0_int64)
      write(h, '("0x", Z16.16)') bits
   end function to_hex

   subroutine write_fp(iu, knd, cid, slt, ier, ival, sval, val)
      integer, intent(in) :: iu, ier, ival
      character(len=*), intent(in) :: knd, cid, slt, sval
      real(dp), intent(in) :: val
      write(iu, '(A,A,A,A,A,A,I0,A,I0,A,A,A,A,A,ES25.17E3)') &
         trim(knd), char(9), trim(cid), char(9), trim(slt), char(9), &
         ier, char(9), ival, char(9), trim(sval), char(9), to_hex(val), char(9), val
   end subroutine write_fp

   subroutine write_meta(iu, knd, cid, slt, ier, ival, sval)
      integer, intent(in) :: iu, ier, ival
      character(len=*), intent(in) :: knd, cid, slt, sval
      write(iu, '(A,A,A,A,A,A,I0,A,I0,A,A,A,A,A)') &
         trim(knd), char(9), trim(cid), char(9), trim(slt), char(9), &
         ier, char(9), ival, char(9), trim(sval), char(9), '-', char(9) // '-'
   end subroutine write_meta

   subroutine write_vec28(iu, knd, cid, ier, res)
      integer, intent(in) :: iu, ier
      character(len=*), intent(in) :: knd, cid
      real(dp), intent(in) :: res(num_ion_vals)
      integer :: k
      character(len=16) :: slt
      do k = 1, num_ion_vals
         write(slt, '("ch_", I2.2)') k
         call write_fp(iu, knd, cid, trim(slt), ier, k - 1, '', res(k))
      end do
   end subroutine write_vec28

   subroutine emit_grid_meta_rows(iu, cid)
      integer, intent(in) :: iu
      character(len=*), intent(in) :: cid
      call write_fp(iu, 'GRID', cid, 'logQ_min', 0, ion_num_logQs, '', ion_logQ_min)
      call write_fp(iu, 'GRID', cid, 'del_logQ', 0, ion_num_logQs, '', ion_del_logQ)
      call write_fp(iu, 'GRID', cid, 'logT_min', 0, ion_num_logTs, '', ion_logT_min)
      call write_fp(iu, 'GRID', cid, 'del_logT', 0, ion_num_logTs, '', ion_del_logT)
      ! Sample spline coefficients for Z=1.00 (iz=5, ix=1), ch=1 (lnZ), node=(10,10)
      call write_fp(iu, 'GRID', cid, 'tbl_z5_x1_c1', 0, 0, '', ion_tbl(1, 1, 10, 10, 1, 5))
      call write_fp(iu, 'GRID', cid, 'tbl_z5_x1_c2', 0, 1, '', ion_tbl(2, 1, 10, 10, 1, 5))
      call write_fp(iu, 'GRID', cid, 'tbl_z5_x1_c3', 0, 2, '', ion_tbl(3, 1, 10, 10, 1, 5))
      call write_fp(iu, 'GRID', cid, 'tbl_z5_x1_c4', 0, 3, '', ion_tbl(4, 1, 10, 10, 1, 5))
   end subroutine emit_grid_meta_rows

   subroutine emit_locate_rows(iu)
      integer, intent(in) :: iu
      real(dp) :: probes(17), val, x0, x1
      character(len=24) :: tags(17)
      integer :: k, idx, ier

      probes = [ &
         -3.5_dp, &
         ion_logQ_min + 5.0_dp * ion_del_logQ, &
         ion_logQ_min - 1.0d-4 * ion_del_logQ, &
         ion_logQ_min - 2.0d-4 * ion_del_logQ, &
         ion_logQ_min - 0.5_dp * ion_del_logQ, &
         ion_logQ_min - 0.9999_dp * ion_del_logQ, &
         ion_logQ_min - 1.0002_dp * ion_del_logQ, &
         ion_logQ_min - 1.5_dp * ion_del_logQ, &
         ion_logQ_max - 1.0d-5 * ion_del_logQ, &
         ion_logQ_max + 1.0d-5 * ion_del_logQ, &
         ion_logQ_max + ion_del_logQ, &
         1.0d12, &
         -1.0d12, &
         pinf, &
         ninf, &
         qnan, &
         nnan &
      ]
      tags = [ character(len=24) :: &
         'q_interior', 'q_exact_knot', 'q_tiny_below_min', 'q_band_start', &
         'q_band_mid', 'q_band_end', 'q_clamp_low_edge', 'q_clamp_low', &
         'q_near_max', 'q_above_max_tiny', 'q_clamp_high', 'q_huge_pos', &
         'q_huge_neg', 'q_pinf', 'q_ninf', 'q_qnan', 'q_nnan' &
      ]
      do k = 1, size(probes)
         val = probes(k)
         call write_fp(iu, 'LOCQ_IN', trim(tags(k)), 'val_in', 0, k, '', val)
         call Locate_logQ(val, idx, x0, x1, ier)
         call write_fp(iu, 'LOCQ_OUT', trim(tags(k)), 'x0', ier, idx - 1, '', x0)
         call write_fp(iu, 'LOCQ_OUT', trim(tags(k)), 'x1', ier, idx - 1, '', x1)
         call write_fp(iu, 'LOCQ_OUT', trim(tags(k)), 'val_out', ier, idx - 1, '', val)
      end do

      probes = [ &
         4.5_dp, &
         ion_logT_min + 5.0_dp * ion_del_logT, &
         ion_logT_min - 1.0d-4 * ion_del_logT, &
         ion_logT_min - 2.0d-4 * ion_del_logT, &
         ion_logT_min - 0.5_dp * ion_del_logT, &
         ion_logT_min - 0.9999_dp * ion_del_logT, &
         ion_logT_min - 1.0002_dp * ion_del_logT, &
         ion_logT_min - 1.5_dp * ion_del_logT, &
         ion_logT_max - 1.0d-5 * ion_del_logT, &
         ion_logT_max + 1.0d-5 * ion_del_logT, &
         ion_logT_max + ion_del_logT, &
         1.0d12, &
         -1.0d12, &
         pinf, &
         ninf, &
         qnan, &
         nzero &
      ]
      tags = [ character(len=24) :: &
         't_interior', 't_exact_knot', 't_tiny_below_min', 't_band_start', &
         't_band_mid', 't_band_end', 't_clamp_low_edge', 't_clamp_low', &
         't_near_max', 't_above_max_tiny', 't_clamp_high', 't_huge_pos', &
         't_huge_neg', 't_pinf', 't_ninf', 't_qnan', 't_nzero' &
      ]
      do k = 1, size(probes)
         val = probes(k)
         call write_fp(iu, 'LOCT_IN', trim(tags(k)), 'val_in', 0, k, '', val)
         call Locate_logT(val, idx, x0, x1, ier)
         call write_fp(iu, 'LOCT_OUT', trim(tags(k)), 'x0', ier, idx - 1, '', x0)
         call write_fp(iu, 'LOCT_OUT', trim(tags(k)), 'x1', ier, idx - 1, '', x1)
         call write_fp(iu, 'LOCT_OUT', trim(tags(k)), 'val_out', ier, idx - 1, '', val)
      end do
   end subroutine emit_locate_rows

   subroutine emit_do_interp_rows(iu)
      integer, intent(in) :: iu
      integer :: k, iz, ix, iq, it, ier
      real(dp) :: q0, q, q1, t0, t, t1
      real(dp) :: res(num_ion_vals)
      character(len=24) :: cid

      do k = 1, 3
         if (k == 1) then
            iz = 1; ix = 1; q = -4.0_dp; t = 4.5_dp; cid = 'doint_z0_x0'
         else if (k == 2) then
            iz = 2; ix = 2; q = ion_logQ_min - 0.5_dp * ion_del_logQ; t = 4.0_dp; cid = 'doint_q_unclamped'
         else
            iz = 5; ix = 1; q = ion_logQ_min + 20.0_dp * ion_del_logQ; t = ion_logT_min + 10.0_dp * ion_del_logT
            cid = 'doint_z1_knot'
         end if
         call Locate_logQ(q, iq, q0, q1, ier)
         call Locate_logT(t, it, t0, t1, ier)
         call write_fp(iu, 'DOINT_IN', trim(cid), 'logQ_in', iz - 1, ix - 1, '', q)
         call write_fp(iu, 'DOINT_IN', trim(cid), 'logQ0', iq - 1, it - 1, '', q0)
         call write_fp(iu, 'DOINT_IN', trim(cid), 'logQ1', iq - 1, it - 1, '', q1)
         call write_fp(iu, 'DOINT_IN', trim(cid), 'logT_in', iz - 1, ix - 1, '', t)
         call write_fp(iu, 'DOINT_IN', trim(cid), 'logT0', iq - 1, it - 1, '', t0)
         call write_fp(iu, 'DOINT_IN', trim(cid), 'logT1', iq - 1, it - 1, '', t1)
         res = 0.0_dp
         call Do_ion_Interpolations( &
            ion_num_logQs, ion_logQs, ion_num_logTs, ion_logTs, &
            ion_tbl(:,:,:,:,ix,iz), iq, it, &
            q0, q, q1, t0, t, t1, res, ier)
         call write_vec28(iu, 'DOINT_OUT', trim(cid), ier, res)
      end do
   end subroutine emit_do_interp_rows

   subroutine emit_xtable_rows(iu)
      integer, intent(in) :: iu
      integer :: k, iz, ix, ier
      real(dp) :: lr, lt, rho, temp, res(num_ion_vals)
      character(len=24) :: cid

      do k = 1, 6
         if (k == 1) then
            iz = 1; ix = 1; lr = -5.0_dp; lt = 4.5_dp; cid = 'xt_interior'
         else if (k == 2) then
            iz = 2; ix = 2; lr = ion_logQ_min - 0.5_dp * ion_del_logQ + 2.0_dp * 4.5_dp - 12.0_dp
            lt = 4.5_dp; cid = 'xt_q_band_unclamped'
         else if (k == 3) then
            iz = 4; ix = 3; lr = -20.0_dp; lt = 8.5_dp; cid = 'xt_oob_both'
         else if (k == 4) then
            iz = 5; ix = 1; lr = 5.0_dp; lt = 2.0_dp; cid = 'xt_z1_highq_lowt'
         else if (k == 5) then
            iz = 2; ix = 2; lr = qnan; lt = 4.5_dp; cid = 'xt_lr_qnan'
         else
            iz = 2; ix = 2; lr = -3.0_dp; lt = pinf; cid = 'xt_lt_pinf'
         end if
         rho = 10.0_dp ** lr
         temp = 10.0_dp ** lt
         call write_fp(iu, 'XTBL_IN', trim(cid), 'logRho', iz - 1, ix - 1, '', lr)
         call write_fp(iu, 'XTBL_IN', trim(cid), 'logT', iz - 1, ix - 1, '', lt)
         call write_fp(iu, 'XTBL_IN', trim(cid), 'Rho', iz - 1, ix - 1, '', rho)
         call write_fp(iu, 'XTBL_IN', trim(cid), 'T', iz - 1, ix - 1, '', temp)
         res = 0.0_dp
         call Get_ion_XTable_Results(ix, iz, rho, lr, temp, lt, res, ier)
         call write_vec28(iu, 'XTBL_OUT', trim(cid), ier, res)
      end do
   end subroutine emit_xtable_rows

   subroutine emit_x_rows(iu)
      integer, intent(in) :: iu
      integer :: k, iz, ier
      real(dp) :: xval, lr, lt, rho, temp, res(num_ion_vals)
      character(len=24) :: cid

      lr = -5.0_dp; lt = 4.5_dp; rho = 10.0_dp ** lr; temp = 10.0_dp ** lt
      do k = 1, 14
         if (k == 1) then
            iz = 1; xval = 0.0_dp; cid = 'x_zero'
         else if (k == 2) then
            iz = 1; xval = nzero; cid = 'x_neg_zero'
         else if (k == 3) then
            iz = 2; xval = 1.0d-25; cid = 'x_subtiny'
         else if (k == 4) then
            iz = 2; xval = 0.05_dp; cid = 'x_quad_low'
         else if (k == 5) then
            iz = 1; xval = 0.2_dp; cid = 'x_cubic_knot_p2'
         else if (k == 6) then
            iz = 2; xval = 0.35_dp; cid = 'x_cubic_interior'
         else if (k == 7) then
            iz = 3; xval = 0.6_dp; cid = 'x_cubic_knot_p6'
         else if (k == 8) then
            iz = 4; xval = 0.7_dp; cid = 'x_cubic_p7'
         else if (k == 9) then
            iz = 2; xval = 0.8_dp; cid = 'x_quad_hi_knot'
         else if (k == 10) then
            iz = 2; xval = 0.9_dp; cid = 'x_quad_hi_extrap'
         else if (k == 11) then
            iz = 5; xval = 0.0_dp; cid = 'x_z1_single_table'
         else if (k == 12) then
            iz = 2; xval = 0.2_dp; cid = 'x_knot_boundary'
            lr = -2.0_dp; lt = 5.5_dp; rho = 10.0_dp ** lr; temp = 10.0_dp ** lt
         else if (k == 13) then
            iz = 5; xval = qnan; cid = 'x_nan_numxs1'
         else
            iz = 1; xval = qnan; cid = 'x_nan_numxs_gt1'
         end if
         call write_fp(iu, 'X_IN', trim(cid), 'X', iz - 1, 0, '', xval)
         call write_fp(iu, 'X_IN', trim(cid), 'logRho', iz - 1, 0, '', lr)
         call write_fp(iu, 'X_IN', trim(cid), 'logT', iz - 1, 0, '', lt)
         if (k == 14) then
            ! Upstream Get_ion_for_X hits ix_hi = -1 and calls mesa_error
            ! whenever X is NaN and num_ion_Xs_for_Z(iz) > 1 (ion_tables_eval.f90:260-292).
            call write_meta(iu, 'X_OUT', trim(cid), 'status', -99, 0, &
               'expected_mesa_error:ion_tables_eval.f90:260-292')
         else
            res = 0.0_dp
            call Get_ion_for_X(iz, xval, rho, lr, temp, lt, res, ier)
            call write_vec28(iu, 'X_OUT', trim(cid), ier, res)
         end if
         lr = -5.0_dp; lt = 4.5_dp; rho = 10.0_dp ** lr; temp = 10.0_dp ** lt
      end do
   end subroutine emit_x_rows

   subroutine emit_z_rows(iu)
      integer, intent(in) :: iu
      integer :: k, ier
      real(dp) :: zval, xval, lr, lt, rho, temp, res(num_ion_vals)
      character(len=24) :: cid

      xval = 0.7_dp; lr = -5.0_dp; lt = 4.5_dp; rho = 10.0_dp ** lr; temp = 10.0_dp ** lt
      do k = 1, 13
         xval = 0.7_dp
         if (k == 1) then
            zval = 0.0_dp; cid = 'z_zero'
         else if (k == 2) then
            zval = 5.0d-7; cid = 'z_subtiny'
         else if (k == 3) then
            zval = 0.01_dp; cid = 'z_quad_01'
         else if (k == 4) then
            zval = 0.02_dp; cid = 'z_quad_02_knot'
         else if (k == 5) then
            zval = 0.03_dp; cid = 'z_quad_03'
         else if (k == 6) then
            zval = 0.04_dp; cid = 'z_quad_04_edge'
         else if (k == 7) then
            zval = 0.10_dp; cid = 'z_interp2_34'
         else if (k == 8) then
            zval = 0.20_dp; cid = 'z_interp2_020'
         else if (k == 9) then
            zval = 0.50_dp; xval = 0.3_dp; cid = 'z_interp2_45'
         else if (k == 10) then
            zval = 0.999999_dp; xval = 0.0_dp; cid = 'z_interp2_near1'
         else if (k == 11) then
            zval = 1.0_dp; xval = 0.0_dp; cid = 'z_one'
         else if (k == 12) then
            zval = 1.05_dp; xval = 0.0_dp; cid = 'z_gt_one'
         else
            zval = qnan; xval = 0.5_dp; cid = 'z_qnan_quad'
         end if
         call write_fp(iu, 'Z_IN', trim(cid), 'Z', 0, 0, '', zval)
         call write_fp(iu, 'Z_IN', trim(cid), 'X', 0, 0, '', xval)
         call write_fp(iu, 'Z_IN', trim(cid), 'logRho', 0, 0, '', lr)
         call write_fp(iu, 'Z_IN', trim(cid), 'logT', 0, 0, '', lt)
         res = 0.0_dp
         call Get_ion_ZResults(zval, xval, rho, lr, temp, lt, res, ier)
         call write_vec28(iu, 'Z_OUT', trim(cid), ier, res)
      end do
   end subroutine emit_z_rows

   subroutine emit_results_rows(iu, tag)
      integer, intent(in) :: iu
      character(len=*), intent(in) :: tag
      integer :: k, ier, ier2
      real(dp) :: z, x, rho, lr, temp, lt, res(num_ion_vals), res2(num_ion_vals)
      character(len=40) :: cid

      ! Valid evaluation cases (both Get_ion_Results and eval_ionization)
      do k = 1, 10
         if (k == 1) then
            z = 0.02_dp; x = 0.7_dp; rho = 1.0d-5; lr = -5.0_dp; temp = 1.0d4; lt = 4.0_dp
            cid = trim(tag) // '_std_both'
         else if (k == 2) then
            z = 0.02_dp; x = 0.7_dp; rho = 1.0d-5; lr = arg_not_provided; temp = 1.0d4; lt = arg_not_provided
            cid = trim(tag) // '_lin_only'
         else if (k == 3) then
            z = 0.02_dp; x = 0.7_dp; rho = arg_not_provided; lr = -5.0_dp; temp = arg_not_provided; lt = 4.0_dp
            cid = trim(tag) // '_log_only'
         else if (k == 4) then
            z = 0.02_dp; x = 0.7_dp; rho = 1.0d-5; lr = qnan; temp = 1.0d4; lt = 4.0_dp
            cid = trim(tag) // '_unused_lrho_qnan'
         else if (k == 5) then
            z = 0.02_dp; x = 0.7_dp; rho = 1.0d-5; lr = pinf; temp = 1.0d4; lt = ninf
            cid = trim(tag) // '_unused_both_inf'
         else if (k == 6) then
            z = 0.5_dp; x = 0.3_dp; rho = arg_not_provided; lr = -3.0_dp; temp = arg_not_provided; lt = 5.5_dp
            cid = trim(tag) // '_high_z_p5'
         else if (k == 7) then
            z = 1.0_dp; x = 0.0_dp; rho = arg_not_provided; lr = -1.0_dp; temp = arg_not_provided; lt = 6.0_dp
            cid = trim(tag) // '_pure_z1'
         else if (k == 8) then
            z = -1.0d-25; x = -1.0d-25; rho = arg_not_provided; lr = -6.0_dp; temp = arg_not_provided; lt = 4.2_dp
            cid = trim(tag) // '_subtiny_neg_clamp'
         else if (k == 9) then
            z = 1.0d-25; x = nzero; rho = arg_not_provided; lr = -6.0_dp; temp = arg_not_provided; lt = 4.2_dp
            cid = trim(tag) // '_subtiny_pos_nzero'
         else
            z = 0.2_dp; x = 0.85_dp; rho = arg_not_provided; lr = 1.0_dp; temp = arg_not_provided; lt = 7.2_dp
            cid = trim(tag) // '_z02_x085_hot'
         end if
         call write_fp(iu, 'RES_IN', trim(cid), 'Z', 0, 0, '', z)
         call write_fp(iu, 'RES_IN', trim(cid), 'X', 0, 0, '', x)
         call write_fp(iu, 'RES_IN', trim(cid), 'Rho', 0, 0, '', rho)
         call write_fp(iu, 'RES_IN', trim(cid), 'logRho', 0, 0, '', lr)
         call write_fp(iu, 'RES_IN', trim(cid), 'T', 0, 0, '', temp)
         call write_fp(iu, 'RES_IN', trim(cid), 'logT', 0, 0, '', lt)
         res = 0.0_dp; res2 = 0.0_dp
         call Get_ion_Results(z, x, rho, lr, temp, lt, res, ier)
         call eval_ionization(z, x, rho, lr, temp, lt, res2, ier2)
         if (ier /= ier2) stop 'Get_ion_Results vs eval_ionization ierr mismatch'
         call write_vec28(iu, 'RES_OUT', trim(cid), ier, res)
         call write_vec28(iu, 'LIB_OUT', trim(cid), ier2, res2)
      end do

      if (tag /= 'empty') return

      ! Error code verification rows (-1 / -2 / -3)
      do k = 1, 10
         z = 0.02_dp; x = 0.7_dp; rho = 1.0d-5; lr = -5.0_dp; temp = 1.0d4; lt = 4.0_dp
         if (k == 1) then
            z = qnan; cid = 'err_z_qnan'
         else if (k == 2) then
            x = pinf; cid = 'err_x_pinf'
         else if (k == 3) then
            rho = arg_not_provided; lr = arg_not_provided; cid = 'err_missing_rho'
         else if (k == 4) then
            rho = arg_not_provided; lr = arg_not_provided; temp = arg_not_provided; lt = arg_not_provided
            cid = 'err_missing_both'
         else if (k == 5) then
            temp = arg_not_provided; lt = arg_not_provided; cid = 'err_missing_t'
         else if (k == 6) then
            rho = 0.0_dp; lr = arg_not_provided; cid = 'err_rho_zero'
         else if (k == 7) then
            rho = arg_not_provided; lr = -400.0_dp; cid = 'err_lrho_underflow'
         else if (k == 8) then
            rho = qnan; lr = arg_not_provided; cid = 'err_rho_qnan'
         else if (k == 9) then
            temp = -10.0_dp; lt = arg_not_provided; cid = 'err_t_neg'
         else
            temp = arg_not_provided; lt = 400.0_dp; cid = 'err_lt_pinf_rho'
         end if
         call write_fp(iu, 'RES_ERR_IN', trim(cid), 'Z', 0, 0, '', z)
         call write_fp(iu, 'RES_ERR_IN', trim(cid), 'X', 0, 0, '', x)
         call write_fp(iu, 'RES_ERR_IN', trim(cid), 'Rho', 0, 0, '', rho)
         call write_fp(iu, 'RES_ERR_IN', trim(cid), 'logRho', 0, 0, '', lr)
         call write_fp(iu, 'RES_ERR_IN', trim(cid), 'T', 0, 0, '', temp)
         call write_fp(iu, 'RES_ERR_IN', trim(cid), 'logT', 0, 0, '', lt)
         res = 0.0_dp
         call eval_ionization(z, x, rho, lr, temp, lt, res, ier)
         call write_meta(iu, 'RES_ERR_OUT', trim(cid), 'ierr', ier, 0, '')
      end do
   end subroutine emit_results_rows

   subroutine emit_filenames_rows(iu, tag, suffix_in)
      integer, intent(in) :: iu
      character(len=*), intent(in) :: tag, suffix_in
      character(len=256) :: saved_dir, saved_cdir, saved_tdir, saved_suf
      character(len=256) :: fn, cfn, tfn
      real(dp) :: vals(13)
      character(len=20) :: tags(13)
      integer :: k

      saved_dir = mesa_data_dir
      saved_cdir = ionization_cache_dir
      saved_tdir = ionization_temp_cache_dir
      saved_suf = ion_Z1_suffix
      mesa_data_dir = 'mesa_data'
      ionization_cache_dir = 'mesa_cache'
      ionization_temp_cache_dir = 'mesa_temp_cache'
      ion_Z1_suffix = suffix_in

      vals = [ &
         0.0_dp, 0.02_dp, 0.04_dp, 0.20_dp, 1.0_dp, &
         0.0949_dp, 0.0951_dp, 0.09999_dp, 0.10_dp, &
         0.9949_dp, 0.9951_dp, -0.05_dp, qnan &
      ]
      tags = [ character(len=20) :: &
         'p00', 'p02', 'p04', 'p20', '1p0', &
         'p0949', 'p0951', 'p09999', 'p10', &
         'p9949', 'p9951', 'neg_p05', 'qnan' &
      ]
      do k = 1, size(vals)
         call write_fp(iu, 'FNAME_IN', trim(tag)//'_'//trim(tags(k)), 'v', 0, 0, '', vals(k))
         call Get_ion_Table_Filenames(1.0_dp, vals(k), fn, cfn, tfn)
         call write_meta(iu, 'FNAME_OUT', trim(tag)//'_'//trim(tags(k)), 'z1_xv', 0, 0, trim(fn))
         call Get_ion_Table_Filenames(vals(k), 0.2_dp, fn, cfn, tfn)
         call write_meta(iu, 'FNAME_OUT', trim(tag)//'_'//trim(tags(k)), 'zv_xp2', 0, 0, trim(fn))
      end do

      mesa_data_dir = saved_dir
      ionization_cache_dir = saved_cdir
      ionization_temp_cache_dir = saved_tdir
      ion_Z1_suffix = saved_suf
   end subroutine emit_filenames_rows

   subroutine emit_chi_rows(iu)
      integer, intent(in) :: iu
      integer :: k
      real(dp) :: a1, z1, t, lt, rho, lrho, chi, c0, c1, c2, z2, ceff
      character(len=24) :: cid

      do k = 1, 6
         if (k == 1) then
            a1 = 4.0_dp; z1 = 2.0_dp; t = 1.0d7; rho = 100.0_dp
            cid = 'chi_c12_in_he4'
         else if (k == 2) then
            a1 = 1.3_dp; z1 = 0.85_dp; t = 1.0d4; rho = 1.0d-6
            cid = 'chi_fe56_env'
         else if (k == 3) then
            a1 = 1.0_dp; z1 = 1.0_dp; t = 5.0d6; rho = 10.0_dp
            cid = 'chi_o16_in_h'
         else if (k == 4) then
            a1 = 12.0_dp; z1 = 6.0_dp; t = 2.0d8; rho = 1.0d5
            cid = 'chi_fe56_in_c12'
         else if (k == 5) then
            a1 = 4.0_dp; z1 = 0.0_dp; t = 1.0d5; rho = 1.0_dp
            cid = 'chi_z1_zero'
         else
            a1 = 4.0_dp; z1 = 2.0_dp; t = 1.0d5; rho = -1.0_dp
            cid = 'chi_rho_neg'
         end if
         lt = log10(t)
         lrho = log10(rho)
         call write_fp(iu, 'CHI_INFO_IN', trim(cid), 'a1', 0, 0, '', a1)
         call write_fp(iu, 'CHI_INFO_IN', trim(cid), 'z1', 0, 0, '', z1)
         call write_fp(iu, 'CHI_INFO_IN', trim(cid), 'T', 0, 0, '', t)
         call write_fp(iu, 'CHI_INFO_IN', trim(cid), 'logT', 0, 0, '', lt)
         call write_fp(iu, 'CHI_INFO_IN', trim(cid), 'rho', 0, 0, '', rho)
         call write_fp(iu, 'CHI_INFO_IN', trim(cid), 'logrho', 0, 0, '', lrho)
         call chi_info(a1, z1, t, lt, rho, lrho, chi, c0, c1, c2)
         call write_fp(iu, 'CHI_INFO_OUT', trim(cid), 'chi', 0, 0, '', chi)
         call write_fp(iu, 'CHI_INFO_OUT', trim(cid), 'c0', 0, 0, '', c0)
         call write_fp(iu, 'CHI_INFO_OUT', trim(cid), 'c1', 0, 0, '', c1)
         call write_fp(iu, 'CHI_INFO_OUT', trim(cid), 'c2', 0, 0, '', c2)
      end do

      do k = 1, 10
         chi = -5.0_dp; c0 = 2.0_dp; c1 = 3.0_dp; c2 = 4.0_dp; z1 = 2.0_dp; z2 = 6.0_dp
         if (k == 1) then
            cid = 'ceff_branch_a_wins'
            c1 = 0.5_dp; c2 = 10.0_dp
         else if (k == 2) then
            cid = 'ceff_branch_b_wins'
            c1 = 10.0_dp; c2 = 0.5_dp
         else if (k == 3) then
            cid = 'ceff_equal_branches'
            c1 = 1.0_dp; c2 = 1.0_dp; z1 = 1.0_dp; z2 = 1.0_dp
         else if (k == 4) then
            cid = 'ceff_branch_a_qnan'
            c1 = qnan
         else if (k == 5) then
            cid = 'ceff_branch_b_qnan'
            c2 = qnan
         else if (k == 6) then
            cid = 'ceff_both_qnan'
            c1 = qnan; c2 = qnan
         else if (k == 7) then
            cid = 'ceff_branch_a_nnan'
            c1 = nnan
         else if (k == 8) then
            cid = 'ceff_branch_b_nnan'
            c2 = nnan
         else if (k == 9) then
            cid = 'ceff_z1_neg_branch_b_nan'
            z1 = -2.0_dp
         else
            cid = 'ceff_nzero_sum'
            chi = nzero; c0 = nzero; c1 = 0.0_dp; c2 = 0.0_dp
         end if
         call write_fp(iu, 'CHIEFF_IN', trim(cid), 'chi', 0, 0, '', chi)
         call write_fp(iu, 'CHIEFF_IN', trim(cid), 'c0', 0, 0, '', c0)
         call write_fp(iu, 'CHIEFF_IN', trim(cid), 'c1', 0, 0, '', c1)
         call write_fp(iu, 'CHIEFF_IN', trim(cid), 'c2', 0, 0, '', c2)
         call write_fp(iu, 'CHIEFF_IN', trim(cid), 'z1', 0, 0, '', z1)
         call write_fp(iu, 'CHIEFF_IN', trim(cid), 'z2', 0, 0, '', z2)
         ceff = chi_effective(chi, c0, c1, c2, z1, z2)
         call write_fp(iu, 'CHIEFF_OUT', trim(cid), 'chi_eff', 0, 0, '', ceff)
      end do
   end subroutine emit_chi_rows

   subroutine emit_fe56_rows(iu, sdir, saved_dir)
      integer, intent(in) :: iu
      character(len=*), intent(in) :: sdir, saved_dir
      integer :: ier, ier2, k, iu_tmp, ix0, iy0, m_val, w_val, f_val
      real(dp) :: lne, lt, v1, v2, x_min, x_max, y_min, y_max, dx, dy
      real(dp) :: lnes(14), lts(14)
      character(len=24) :: tags(14), tok
      character(len=512) :: fn
      type(Ionization_Info), target :: syn
      type(Ionization_Info), pointer :: syn_p
      real(dp), pointer :: fin(:,:,:)
      integer :: i, j

      table_is_initialized = .false.
      call do_load(ier)
      if (ier /= 0) stop 'do_load failed'
      call write_meta(iu, 'FE56_LOAD', 'builtin', 'dims', ier, fe_he_ptr% num_log_ne, 'fe56_he4')
      call write_meta(iu, 'FE56_LOAD', 'builtin', 'ny', fe_he_ptr% ilinx, fe_he_ptr% num_logT, '')
      call write_meta(iu, 'FE56_LOAD', 'builtin', 'iliny', fe_he_ptr% iliny, 0, '')
      call write_fp(iu, 'FE56_LOAD', 'builtin', 'log_ne_1', 0, 0, '', fe_he_ptr% log_ne(1))
      call write_fp(iu, 'FE56_LOAD', 'builtin', 'log_ne_end', 0, fe_he_ptr% num_log_ne - 1, '', &
         fe_he_ptr% log_ne(fe_he_ptr% num_log_ne))
      call write_fp(iu, 'FE56_LOAD', 'builtin', 'logT_1', 0, 0, '', fe_he_ptr% logT(1))
      call write_fp(iu, 'FE56_LOAD', 'builtin', 'logT_end', 0, fe_he_ptr% num_logT - 1, '', &
         fe_he_ptr% logT(fe_he_ptr% num_logT))
      fin(1:4, 1:fe_he_ptr% num_log_ne, 1:fe_he_ptr% num_logT) => &
         fe_he_ptr% f1(1:4 * fe_he_ptr% num_log_ne * fe_he_ptr% num_logT)
      call write_fp(iu, 'FE56_LOAD', 'builtin', 'f1_1_1_c1', 0, 0, '', fin(1, 1, 1))
      call write_fp(iu, 'FE56_LOAD', 'builtin', 'f1_1_1_c2', 0, 1, '', fin(2, 1, 1))
      call write_fp(iu, 'FE56_LOAD', 'builtin', 'f1_mid_c1', 0, 0, '', fin(1, 50, 15))
      call write_fp(iu, 'FE56_LOAD', 'builtin', 'f1_mid_c2', 0, 1, '', fin(2, 50, 15))
      call write_fp(iu, 'FE56_LOAD', 'builtin', 'f1_mid_c3', 0, 2, '', fin(3, 50, 15))
      call write_fp(iu, 'FE56_LOAD', 'builtin', 'f1_mid_c4', 0, 3, '', fin(4, 50, 15))

      ! Direct create_interpolants probe on synthetic 4x4 grid with 1 NaN cell (#1242)
      syn_p => syn
      syn% num_log_ne = 4
      syn% num_logT = 4
      allocate(syn% log_ne(4), syn% logT(4), syn% f1(4 * 4 * 4))
      syn% log_ne = [20.0_dp, 21.0_dp, 22.0_dp, 23.0_dp]
      syn% logT = [5.0_dp, 5.5_dp, 6.0_dp, 6.5_dp]
      syn% f1 = 0.0_dp
      do j = 1, 4
         do i = 1, 4
            syn% f1(1 + 4 * ((i - 1) + 4 * (j - 1))) = 10.0_dp + real(i, dp) + 0.5_dp * real(j, dp)
         end do
      end do
      syn% f1(1 + 4 * (1 + 4 * 1)) = qnan
      call create_interpolants(syn_p, 4, 4, ier)
      call write_meta(iu, 'FE56_CRE', 'syn_4x4_nan', 'status', ier, syn% ilinx, '')
      call write_fp(iu, 'FE56_CRE', 'syn_4x4_nan', 'f_0_0_c1', 0, 0, '', syn% f1(1))
      call write_fp(iu, 'FE56_CRE', 'syn_4x4_nan', 'f_1_1_c1', 0, 0, '', syn% f1(1 + 4 * 5))
      call write_fp(iu, 'FE56_CRE', 'syn_4x4_nan', 'f_1_1_c2', 0, 1, '', syn% f1(2 + 4 * 5))
      deallocate(syn% log_ne, syn% logT, syn% f1)

      x_min = fe_he_ptr% log_ne(1)
      x_max = fe_he_ptr% log_ne(fe_he_ptr% num_log_ne)
      y_min = fe_he_ptr% logT(1)
      y_max = fe_he_ptr% logT(fe_he_ptr% num_logT)
      dx = 1.0d-8 * max(abs(x_min), abs(x_max))
      dy = 1.0d-8 * max(abs(y_min), abs(y_max))

      lnes = [ &
         26.0_dp, 28.0_dp, 29.0_dp, x_min, x_max, &
         fe_he_ptr% log_ne(10), 27.345_dp, 28.123_dp, &
         x_min - dx, x_max + dx, 27.0_dp, 27.0_dp, &
         x_min - 1.0_dp, x_max + 1.0_dp &
      ]
      lts = [ &
         6.0_dp, 7.0_dp, 7.5_dp, y_min, y_max, &
         fe_he_ptr% logT(5), 6.234_dp, 7.456_dp, &
         7.0_dp, 7.0_dp, y_min - dy, y_max + dy, &
         7.0_dp, 7.0_dp &
      ]
      tags = [ character(len=24) :: &
         'fe_golden_1', 'fe_golden_2', 'fe_golden_3', 'fe_min_corner', 'fe_max_corner', &
         'fe_exact_knot', 'fe_offknot_1', 'fe_offknot_2', &
         'fe_tol_xmin', 'fe_tol_xmax', 'fe_tol_ymin', 'fe_tol_ymax', &
         'fe_oob_low', 'fe_oob_high' &
      ]
      do k = 1, size(lnes)
         lne = lnes(k); lt = lts(k)
         call write_fp(iu, 'FE56_IN', trim(tags(k)), 'log10_ne', 0, k, '', lne)
         call write_fp(iu, 'FE56_IN', trim(tags(k)), 'log10_t', 0, k, '', lt)
         v1 = charge_of_Fe56_in_He4(lne, lt, ier)
         v2 = eval_charge_of_Fe56_in_He4(lne, lt, ier2)
         if (ier /= ier2 .or. transfer(v1, 0_int64) /= transfer(v2, 0_int64)) &
            stop 'charge_of_Fe56_in_He4 vs eval_charge_of_Fe56_in_He4 mismatch'
         call write_fp(iu, 'FE56_OUT', trim(tags(k)), 'z_mod', ier, 0, '', v1)
         call write_fp(iu, 'FE56_OUT', trim(tags(k)), 'z_lib', ier2, 0, '', v2)
      end do

      ! Deterministic synthetic 105x30 ASCII file-load oracle (FE56_FILE) with Fortran D exponents
      fn = trim(sdir) // '/ionization_data/log_ne_fe56_he4.data'
      open(newunit=iu_tmp, file=trim(fn), status='replace', action='write', iostat=ier)
      if (ier /= 0) stop 'failed creating synthetic log_ne_fe56_he4.data'
      do ix0 = 0, 104
         m_val = 24000 + 65 * ix0
         w_val = m_val / 10000
         f_val = mod(m_val, 10000)
         write(tok, '(I0, ".", I4.4, "D+01")') w_val, f_val
         write(iu_tmp, '(A)') trim(tok)
      end do
      close(iu_tmp)

      fn = trim(sdir) // '/ionization_data/logT_fe56_he4.data'
      open(newunit=iu_tmp, file=trim(fn), status='replace', action='write', iostat=ier)
      if (ier /= 0) stop 'failed creating synthetic logT_fe56_he4.data'
      do iy0 = 0, 29
         m_val = 6000 + 70 * iy0
         w_val = m_val / 1000
         f_val = mod(m_val, 1000)
         write(tok, '(I0, ".", I3.3, "D+00")') w_val, f_val
         write(iu_tmp, '(A)') trim(tok)
      end do
      close(iu_tmp)

      fn = trim(sdir) // '/ionization_data/z_fe56_he4.data'
      open(newunit=iu_tmp, file=trim(fn), status='replace', action='write', iostat=ier)
      if (ier /= 0) stop 'failed creating synthetic z_fe56_he4.data'
      do iy0 = 0, 29
         do ix0 = 0, 104
            m_val = 500 + 17 * ix0 + 43 * iy0 + mod(ix0 * iy0, 97)
            if (mod(ix0 + iy0, 2) == 0) then
               w_val = m_val / 1000
               f_val = mod(m_val, 1000)
               write(tok, '(I0, ".", I3.3, "D+00")') w_val, f_val
            else
               w_val = m_val / 100
               f_val = mod(m_val, 100)
               write(tok, '(I0, ".", I2.2, "D-01")') w_val, f_val
            end if
            if (mod(ix0 + 1, 15) == 0) then
               write(iu_tmp, '(A)') trim(tok)
            else
               write(iu_tmp, '(A,1X)', advance='no') trim(tok)
            end if
         end do
      end do
      close(iu_tmp)

      if (associated(fe_he_ptr% log_ne)) deallocate(fe_he_ptr% log_ne)
      if (associated(fe_he_ptr% logT)) deallocate(fe_he_ptr% logT)
      if (associated(fe_he_ptr% f1)) deallocate(fe_he_ptr% f1)
      mesa_data_dir = trim(sdir)
      table_is_initialized = .false.
      call do_load(ier)
      if (ier /= 0) stop 'synthetic FE56_FILE do_load failed'
      fin(1:4, 1:fe_he_ptr% num_log_ne, 1:fe_he_ptr% num_logT) => &
         fe_he_ptr% f1(1:4 * fe_he_ptr% num_log_ne * fe_he_ptr% num_logT)
      call write_meta(iu, 'FE56_FILE', 'syn_105x30', 'dims', ier, fe_he_ptr% num_log_ne, 'fe56_file')
      call write_meta(iu, 'FE56_FILE', 'syn_105x30', 'ny', fe_he_ptr% ilinx, fe_he_ptr% num_logT, '')
      call write_meta(iu, 'FE56_FILE', 'syn_105x30', 'iliny', fe_he_ptr% iliny, 0, '')
      call write_fp(iu, 'FE56_FILE', 'syn_105x30', 'log_ne_1', 0, 0, '', fe_he_ptr% log_ne(1))
      call write_fp(iu, 'FE56_FILE', 'syn_105x30', 'log_ne_end', 0, fe_he_ptr% num_log_ne - 1, '', &
         fe_he_ptr% log_ne(fe_he_ptr% num_log_ne))
      call write_fp(iu, 'FE56_FILE', 'syn_105x30', 'logT_1', 0, 0, '', fe_he_ptr% logT(1))
      call write_fp(iu, 'FE56_FILE', 'syn_105x30', 'logT_end', 0, fe_he_ptr% num_logT - 1, '', &
         fe_he_ptr% logT(fe_he_ptr% num_logT))
      do k = 1, 4
         write(tok, '("f1_0_0_c", I1)') k
         call write_fp(iu, 'FE56_FILE', 'syn_105x30', trim(tok), 0, k - 1, '', fin(k, 1, 1))
         write(tok, '("f1_mid_c", I1)') k
         call write_fp(iu, 'FE56_FILE', 'syn_105x30', trim(tok), 0, k - 1, '', fin(k, 52, 15))
         write(tok, '("f1_end_c", I1)') k
         call write_fp(iu, 'FE56_FILE', 'syn_105x30', trim(tok), 0, k - 1, '', fin(k, 105, 30))
      end do

      if (associated(fe_he_ptr% log_ne)) deallocate(fe_he_ptr% log_ne)
      if (associated(fe_he_ptr% logT)) deallocate(fe_he_ptr% logT)
      if (associated(fe_he_ptr% f1)) deallocate(fe_he_ptr% f1)
      mesa_data_dir = trim(saved_dir)
      table_is_initialized = .false.
      call do_load(ier)
      if (ier /= 0) stop 'restore upstream do_load failed'
   end subroutine emit_fe56_rows

   subroutine emit_synthetic_loader_rows(iu, sdir, saved_dir)
      integer, intent(in) :: iu
      character(len=*), intent(in) :: sdir, saved_dir
      character(len=512) :: fn
      integer :: iu_tmp, iq, jt, v, ier, nq_syn, nt_syn
      real(dp), allocatable :: tbl_syn(:,:,:,:)
      real(dp) :: x_in, z_in

      nq_syn = 4; nt_syn = 4
      allocate(tbl_syn(sz_per_ion_point, num_ion_vals, nq_syn, nt_syn))

      ! Stage synthetic 4x4 table (matching unit_tests/inline/ion_ascii.rs pattern)
      call reset_ion_tables()
      mesa_data_dir = trim(sdir)
      ion_file_prefix = 'ion'
      ion_Z1_suffix = ''
      fn = trim(sdir) // '/ionization_data/ion_00z00x.data'
      open(newunit=iu_tmp, file=trim(fn), status='replace', action='write', iostat=ier)
      if (ier /= 0) stop 'failed creating synthetic ion_00z00x.data'
      write(iu_tmp, '(A)') '   version          X          Z   num_logTs   logT_min   logT_max   del_logT   num_logQs   logQ_min   logQ_max   del_logQ'
      write(iu_tmp, '(I10,2F12.4,I10,3F12.4,I10,3F12.4)') &
         51, 0.0_dp, 0.0_dp, nt_syn, 3.0_dp, 3.18_dp, 0.06_dp, nq_syn, -6.0_dp, -5.7_dp, 0.1_dp
      write(iu_tmp, '(A)') ''
      do iq = 1, nq_syn
         write(iu_tmp, '(A)') '       logQ = logRho - 2*logT + 12'
         write(iu_tmp, '(F12.4)') -6.0_dp + 0.1_dp * real(iq - 1, dp)
         write(iu_tmp, '(A)') ''
         write(iu_tmp, '(A)') ' logT vals'
         do jt = 1, nt_syn
            write(iu_tmp, '(F8.2)', advance='no') 3.0_dp + 0.06_dp * real(jt - 1, dp)
            do v = 1, num_ion_vals
               if (iq == 2 .and. jt == 2 .and. v == 1) then
                  write(iu_tmp, '(1X,A)', advance='no') 'NaN'
               else
                  write(iu_tmp, '(1X,ES15.8E2)', advance='no') 0.1_dp * real(v + iq + jt, dp)
               end if
            end do
            write(iu_tmp, '(A)') ''
         end do
         if (iq < nq_syn) then
            write(iu_tmp, '(A)') ''
            write(iu_tmp, '(A)') ''
         end if
      end do
      close(iu_tmp)

      call ion_read_sizes(ier)
      call write_meta(iu, 'LOAD_SYN', 'syn_4x4', 'ion_read_sizes', ier, ion_num_logQs, '')
      call write_meta(iu, 'LOAD_SYN', 'syn_4x4', 'ion_num_logTs', 0, ion_num_logTs, '')
      if (ier /= 0) stop 'synthetic ion_read_sizes failed'

      allocate(ion_logQs(nq_syn), ion_logTs(nt_syn))
      do iq = 1, nq_syn
         ion_logQs(iq) = ion_logQ_min + real(iq - 1, dp) * ion_del_logQ
      end do
      do jt = 1, nt_syn
         ion_logTs(jt) = ion_logT_min + real(jt - 1, dp) * ion_del_logT
      end do
      x_in = 0.0_dp; z_in = 0.0_dp
      tbl_syn = 0.0_dp
      call Load1_ion_Table(x_in, z_in, tbl_syn, trim(fn), '', '', .false., ier)
      call write_meta(iu, 'LOAD_SYN', 'syn_4x4', 'load1_status', ier, 0, '')
      ! Verify Check_ion_Interpolation_Data zeroed NaN-poisoned splines on ch=1, q=2, t=2
      call write_fp(iu, 'LOAD_SYN', 'syn_4x4', 'nan_cell_c1', ier, 0, '', tbl_syn(1, 1, 2, 2))
      call write_fp(iu, 'LOAD_SYN', 'syn_4x4', 'nan_cell_c2', ier, 0, '', tbl_syn(2, 1, 2, 2))
      call write_fp(iu, 'LOAD_SYN', 'syn_4x4', 'clean_cell_c1', ier, 0, '', tbl_syn(1, 2, 2, 2))
      call write_fp(iu, 'LOAD_SYN', 'syn_4x4', 'clean_cell_c2', ier, 0, '', tbl_syn(2, 2, 2, 2))

      ! Direct Make_ion_Interpolation_Data call on clean finite table
      tbl_syn = 0.0_dp
      do iq = 1, nq_syn
         do jt = 1, nt_syn
            do v = 1, num_ion_vals
               tbl_syn(1, v, iq, jt) = 0.5_dp * real(v, dp) + 0.1_dp * real(iq + jt, dp)
            end do
         end do
      end do
      call Make_ion_Interpolation_Data(tbl_syn, ier)
      call write_meta(iu, 'LOAD_SYN', 'syn_make_interp', 'status', ier, 0, '')
      call write_fp(iu, 'LOAD_SYN', 'syn_make_interp', 'c1', ier, 0, '', tbl_syn(1, 1, 2, 2))
      call write_fp(iu, 'LOAD_SYN', 'syn_make_interp', 'c2', ier, 1, '', tbl_syn(2, 1, 2, 2))
      call write_fp(iu, 'LOAD_SYN', 'syn_make_interp', 'c3', ier, 2, '', tbl_syn(3, 1, 2, 2))
      call write_fp(iu, 'LOAD_SYN', 'syn_make_interp', 'c4', ier, 3, '', tbl_syn(4, 1, 2, 2))

      deallocate(ion_logQs, ion_logTs, tbl_syn)
      mesa_data_dir = saved_dir
   end subroutine emit_synthetic_loader_rows

end program gen_ionization_oracles
