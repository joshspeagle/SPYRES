! SPDX-License-Identifier: GPL-3.0-or-later
! Generate IEEE-754 hex reference vectors against compiled MESA 26.4.1
! (`libstar.a`) for:
!   1) `star_bcyclic::{bcyclic_factor, bcyclic_solve, cycle_onestep, cycle_rhs,
!      cycle_solve, dense_factor, factor_with_DGESVX, dense_solve,
!      solve_with_DGESVX, dense_solve1, solve1_with_DGESVX}`
!   2) `solver_support::{eval_equations, set_solver_vars, set_vars_for_solver,
!      set1, check1_chem, edit_lnR}`
program gen_solver_oracles
   use, intrinsic :: iso_fortran_env, only: int64, f90_compiler_version => compiler_version
   use math_lib, only: MATH_BACKEND, math_sin => sin, math_cos => cos, &
      math_exp => exp, math_log => log
   use const_def, only: dp, pi, ln10, four_thirds_pi, msun, rsun, lsun, secyer, standard_cgrav
   use chem_def, only: ih1, ihe4, ic12, in14, io16, num_chem_isos
   use star_def, only: star_info, star_ptr, Tlim_bad_Xsum
   use star_lib, only: alloc_star, free_star, starlib_init, star_setup, &
      star_set_kap_and_eos_handles, star_set_colors_handles, star_set_net
   use star_job_ctrls_io, only: set_default_star_job_controls, store_star_job_controls
   use alloc, only: allocate_star_info_arrays, alloc_star_info_old_arrays, set_var_info
   use star_bcyclic, only: bcyclic_factor, bcyclic_solve, clear_storage
   use solver_support, only: eval_equations
   use hydro_vars, only: set_hydro_vars
   implicit none

   character(len=512) :: mesa_dir, out_path, sdk_ver, mesa_ver, fflags_str
   integer :: ierr, u, id, rc
   type(star_info), pointer :: s
   logical :: arrays_ready = .false.
   real(dp), allocatable, target :: eq_lblk(:), eq_dblk(:), eq_ublk(:)

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_solver_oracles.tsv'
   end if

   ierr = 0
   call alloc_star(id, ierr)
   if (ierr /= 0) stop 'alloc_star failed'
   call star_ptr(id, s, ierr)
   if (ierr /= 0) stop 'star_ptr failed'
   call set_default_star_job_controls()
   call store_star_job_controls(s, ierr)
   if (ierr /= 0) stop 'store_star_job_controls failed'
   s%job%mesa_dir = trim(mesa_dir)
   s%inlist_fname = ''
   call starlib_init(s, ierr)
   if (ierr /= 0) stop 'starlib_init failed'
   call star_set_kap_and_eos_handles(id, ierr)
   if (ierr /= 0) stop 'star_set_kap_and_eos_handles failed'
   call star_set_colors_handles(id, ierr)
   if (ierr /= 0) stop 'star_set_colors_handles failed'
   call star_setup(id, '', ierr)
   if (ierr /= 0) stop 'star_setup failed'
   call star_set_net(id, 'basic.net', ierr)
   if (ierr /= 0) stop 'star_set_net failed'
   call read_ver(mesa_dir, mesa_ver)

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'
   write(u, '(A)') '# SPYRES MESA 26.4.1 star_bcyclic & solver_support oracle vectors (#901, #620, #1197)'
   write(u, '(A)') '# mesa_version: ' // trim(adjustl(mesa_ver))
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(adjustl(sdk_ver))
   write(u, '(A)') '# math_backend: ' // trim(adjustl(MATH_BACKEND))
   write(u, '(A)') '# compiler: ' // trim(f90_compiler_version())
   write(u, '(A)') '# fflags: ' // trim(adjustl(fflags_str))
   write(u, '(A)') 'case_id' // char(9) // 'role' // char(9) // 'field' // char(9) // &
      'part' // char(9) // 'raw_bits_hex' // char(9) // 'decimal'

   rc = 0
   call emit_bcyclic_cases()
   call emit_solver_support_cases()
   close(u)
   write(*, '(A,I0,A)') 'Wrote ', rc, ' solver oracle rows.'
   call clear_storage(s)
   call free_star(id, ierr)

contains

   subroutine read_ver(mdir, ver)
      character(len=*), intent(in) :: mdir
      character(len=*), intent(out) :: ver
      integer :: vu, ios
      ver = 'unknown'
      open(newunit=vu, file=trim(mdir)//'/data/version_number', status='old', action='read', iostat=ios)
      if (ios == 0) then
         read(vu, '(A)', iostat=ios) ver
         close(vu)
      end if
      ver = adjustl(ver)
   end subroutine read_ver

   real(dp) function hexd(bits)
      integer(int64), intent(in) :: bits
      hexd = transfer(bits, 0d0)
   end function hexd

   subroutine emit_real(cid, role, fld, val)
      character(len=*), intent(in) :: cid, role, fld
      real(dp), intent(in) :: val
      character(len=20) :: hbuf
      character(len=32) :: dbuf
      write(hbuf, '(A,Z16.16)') '0x', transfer(val, 0_int64)
      write(dbuf, '(ES25.17E3)') val
      write(u, '(A)') trim(cid) // char(9) // trim(role) // char(9) // trim(fld) // &
         char(9) // 'val' // char(9) // trim(hbuf) // char(9) // trim(adjustl(dbuf))
      rc = rc + 1
   end subroutine emit_real

   subroutine emit_int(cid, role, fld, iv)
      character(len=*), intent(in) :: cid, role, fld
      integer, intent(in) :: iv
      character(len=32) :: ibuf
      write(ibuf, '(I0)') iv
      write(u, '(A)') trim(cid) // char(9) // trim(role) // char(9) // trim(fld) // &
         char(9) // 'int' // char(9) // '-' // char(9) // trim(adjustl(ibuf))
      rc = rc + 1
   end subroutine emit_int

   subroutine emit_bool(cid, role, fld, b)
      character(len=*), intent(in) :: cid, role, fld
      logical, intent(in) :: b
      call emit_int(cid, role, fld, merge(1, 0, b))
   end subroutine emit_bool

   subroutine emit_str(cid, role, fld, str)
      character(len=*), intent(in) :: cid, role, fld, str
      write(u, '(A)') trim(cid) // char(9) // trim(role) // char(9) // trim(fld) // &
         char(9) // 'str' // char(9) // '-' // char(9) // '"' // trim(str) // '"'
      rc = rc + 1
   end subroutine emit_str

   character(len=32) function indexed_name(prefix, idx)
      character(len=*), intent(in) :: prefix
      integer, intent(in) :: idx
      write(indexed_name, '(A,I0)') trim(prefix), idx
   end function indexed_name

   subroutine run_bcyclic_case(cid, nvar, nz, use_dgesvx, use_equil, report_min_rcond, equil_scale)
      character(len=*), intent(in) :: cid
      integer, intent(in) :: nvar, nz
      logical, intent(in) :: use_dgesvx, use_equil, report_min_rcond, equil_scale

      real(dp), pointer, dimension(:) :: &
         lblk1, dblk1, ublk1, lblkF1, dblkF1, ublkF1, &
         B1, B2, soln1, row_scale1, col_scale1
      integer, pointer :: ipivot1(:)
      character(len=nz) :: equed1
      real(dp), allocatable :: lblk(:,:,:), dblk(:,:,:), ublk(:,:,:), rhs1(:,:), rhs2(:,:)
      real(dp) :: row_pow, col_pow, diag_base, off_val
      integer :: k, i, j, idx, neq, nblk_tot, err_f, err_s1, err_s2

      neq = nvar * nz
      nblk_tot = nvar * nvar * nz
      allocate(lblk(nvar, nvar, nz), dblk(nvar, nvar, nz), ublk(nvar, nvar, nz))
      allocate(rhs1(nvar, nz), rhs2(nvar, nz))
      allocate(lblk1(nblk_tot), dblk1(nblk_tot), ublk1(nblk_tot))
      allocate(lblkF1(nblk_tot), dblkF1(nblk_tot), ublkF1(nblk_tot))
      allocate(B1(neq), B2(neq), soln1(neq), row_scale1(neq), col_scale1(neq))
      allocate(ipivot1(neq))

      lblk = 0d0
      dblk = 0d0
      ublk = 0d0
      do k = 1, nz
         do i = 1, nvar
            row_pow = merge(10d0**(4 * (i - 1) - 8), 1d0, equil_scale)
            rhs1(i, k) = row_pow * (1.25d0 + 0.17d0 * real(k, dp) - 0.31d0 * real(i, dp))
            rhs2(i, k) = row_pow * (-0.73d0 * math_cos(0.4d0 * real(k + i, dp)) + 0.5d0)
            do j = 1, nvar
               col_pow = merge(10d0**(-3 * (j - 1) + 4), 1d0, equil_scale)
               if (i == j) then
                  diag_base = 8.5d0 + 0.4d0 * real(k, dp) + 0.25d0 * real(i, dp)
               else
                  diag_base = 0.2d0 * math_sin(0.9d0 * real(k * i + j, dp))
               end if
               dblk(i, j, k) = row_pow * diag_base * col_pow
               if (k > 1) then
                  off_val = -0.15d0 * math_cos(0.5d0 * real(k + 2 * i + j, dp)) - merge(0.4d0, 0d0, i == j)
                  lblk(i, j, k) = row_pow * off_val * col_pow
               end if
               if (k < nz) then
                  off_val = -0.12d0 * math_sin(0.6d0 * real(k + i + 3 * j, dp)) - merge(0.35d0, 0d0, i == j)
                  ublk(i, j, k) = row_pow * off_val * col_pow
               end if
            end do
         end do
      end do

      ! Pack Fortran column-major blocks into flat 1D buffers for star_bcyclic.
      idx = 0
      do k = 1, nz
         do j = 1, nvar
            do i = 1, nvar
               idx = idx + 1
               lblk1(idx) = lblk(i, j, k)
               dblk1(idx) = dblk(i, j, k)
               ublk1(idx) = ublk(i, j, k)
            end do
         end do
      end do
      idx = 0
      do k = 1, nz
         do i = 1, nvar
            idx = idx + 1
            B1(idx) = rhs1(i, k)
            B2(idx) = rhs2(i, k)
         end do
      end do

      ! Emit inputs in Rust row-major order (k, i, j) -> 0-based flat idx.
      call emit_int(cid, 'in', 'nvar', nvar)
      call emit_int(cid, 'in', 'nz', nz)
      call emit_bool(cid, 'in', 'use_dgesvx', use_dgesvx)
      call emit_bool(cid, 'in', 'use_equilibration', use_equil)
      call emit_bool(cid, 'in', 'report_min_rcond', report_min_rcond)
      idx = 0
      do k = 1, nz
         do i = 1, nvar
            do j = 1, nvar
               call emit_real(cid, 'in', indexed_name('lblk_', idx), lblk(i, j, k))
               call emit_real(cid, 'in', indexed_name('dblk_', idx), dblk(i, j, k))
               call emit_real(cid, 'in', indexed_name('ublk_', idx), ublk(i, j, k))
               idx = idx + 1
            end do
         end do
      end do
      idx = 0
      do k = 1, nz
         do i = 1, nvar
            call emit_real(cid, 'in', indexed_name('rhs1_', idx), rhs1(i, k))
            call emit_real(cid, 'in', indexed_name('rhs2_', idx), rhs2(i, k))
            idx = idx + 1
         end do
      end do

      s%model_number = 1
      s%use_DGESVX_in_bcyclic = use_dgesvx
      s%use_equilibration_in_DGESVX = use_equil
      s%report_min_rcond_from_DGESXV = report_min_rcond
      equed1 = repeat(' ', nz)

      call bcyclic_factor( &
         s, nvar, nz, lblk1, dblk1, ublk1, lblkF1, dblkF1, ublkF1, &
         ipivot1, B1, row_scale1, col_scale1, equed1, 1, err_f)
      call emit_int(cid, 'out', 'factor_ierr', err_f)

      soln1 = 0d0
      call bcyclic_solve( &
         s, nvar, nz, lblk1, dblk1, ublk1, lblkF1, dblkF1, ublkF1, &
         ipivot1, B1, soln1, row_scale1, col_scale1, equed1, 1, err_s1)
      call emit_int(cid, 'out', 'solve1_ierr', err_s1)
      do idx = 1, neq
         call emit_real(cid, 'out', indexed_name('soln1_', idx - 1), soln1(idx))
      end do

      soln1 = 0d0
      call bcyclic_solve( &
         s, nvar, nz, lblk1, dblk1, ublk1, lblkF1, dblkF1, ublkF1, &
         ipivot1, B2, soln1, row_scale1, col_scale1, equed1, 1, err_s2)
      call emit_int(cid, 'out', 'solve2_ierr', err_s2)
      do idx = 1, neq
         call emit_real(cid, 'out', indexed_name('soln2_', idx - 1), soln1(idx))
      end do

      if (use_dgesvx) then
         call emit_str(cid, 'out', 'equed', equed1)
      end if

      deallocate(lblk, dblk, ublk, rhs1, rhs2)
      deallocate(lblk1, dblk1, ublk1, lblkF1, dblkF1, ublkF1)
      deallocate(B1, B2, soln1, row_scale1, col_scale1, ipivot1)
   end subroutine run_bcyclic_case

   subroutine emit_bcyclic_cases()
      call run_bcyclic_case('bcyclic_dgesvx_noequil_nz5_nvar4', 4, 5, .true., .false., .true., .false.)
      call run_bcyclic_case('bcyclic_dgesvx_equil_nz7_nvar5', 5, 7, .true., .true., .true., .true.)
      call run_bcyclic_case('bcyclic_dgesvx_equil_nz17_nvar3', 3, 17, .true., .true., .false., .true.)
      call run_bcyclic_case('bcyclic_dgesvx_nz1_nvar4', 4, 1, .true., .true., .true., .true.)
      call run_bcyclic_case('bcyclic_lu_nz5_nvar4', 4, 5, .false., .false., .false., .false.)
   end subroutine emit_bcyclic_cases

   subroutine setup_solver_model(nz, dt, do_burn, lnd0, lnt0, xa_init, dx_lnd, dx_lnt, dx_lum, dx_xa, min_xa, sum_xa, max_logt)
      integer, intent(in) :: nz
      real(dp), intent(in) :: dt, min_xa, sum_xa, max_logt
      logical, intent(in) :: do_burn
      real(dp), intent(in) :: lnd0(nz), lnt0(nz), xa_init(8, nz)
      real(dp), intent(in) :: dx_lnd(nz), dx_lnt(nz), dx_lum(nz), dx_xa(8, nz)

      integer :: k, j
      real(dp) :: vol00, rho_k, lnr_k, m_tot, dm_k, r_k

      s%nz = nz
      s%species = 8
      s%nvar_hydro = 4
      s%nvar_chem = 8
      s%nvar_total = 12
      if (.not. arrays_ready) then
         s%nz_old = nz
         s%prev_mesh_nz = nz
         s%zero_when_allocate = .true.
         call set_var_info(s, ierr)
         if (ierr /= 0) stop 'set_var_info failed for solver cases'
         call allocate_star_info_arrays(s, ierr)
         if (ierr /= 0) stop 'allocate_star_info_arrays failed for solver cases'
         call alloc_star_info_old_arrays(s, ierr)
         if (ierr /= 0) stop 'alloc_star_info_old_arrays failed for solver cases'
         allocate(s%equ1(12 * nz), eq_lblk(144 * nz), eq_dblk(144 * nz), eq_ublk(144 * nz))
         arrays_ready = .true.
      end if
      s%equ(1:12, 1:nz) => s%equ1(1:12 * nz)
      s%lblk(1:12, 1:12, 1:nz) => eq_lblk(1:144 * nz)
      s%dblk(1:12, 1:12, 1:nz) => eq_dblk(1:144 * nz)
      s%ublk(1:12, 1:12, 1:nz) => eq_ublk(1:144 * nz)
      s%equ1 = 0d0
      eq_lblk = 0d0
      eq_dblk = 0d0
      eq_ublk = 0d0
      s%x_scale = 1d0

      s%i_lnd = 1
      s%i_lnT = 2
      s%i_lnR = 3
      s%i_lum = 4
      s%u_flag = .false.
      s%v_flag = .false.
      s%rotation_flag = .false.
      s%RTI_flag = .false.
      s%w_div_wc_flag = .false.
      s%rsp_flag = .false.
      s%rsp2_flag = .false.
      s%use_other_momentum = .false.
      s%doing_check_partials = .false.
      s%doing_relax = .false.
      s%stop_for_bad_nums = .false.
      s%report_ierr = .false.
      s%do_burn = do_burn
      s%do_mix = .false.
      s%solver_iter = 1
      s%model_number = 1
      s%dt = dt
      s%dt_next = dt
      s%dt_old = dt
      s%why_Tlim = 0
      s%retry_message = ''
      s%min_xa_hard_limit = min_xa
      s%min_xa_hard_limit_for_highT = min_xa
      s%sum_xa_hard_limit = sum_xa
      s%sum_xa_hard_limit_for_highT = sum_xa
      s%xa_clip_limit = 0d0
      s%hydro_mtx_max_allowed_logT = max_logt
      s%hydro_mtx_min_allowed_logT = 1d0
      s%hydro_mtx_max_allowed_abs_dlogT = 10d0
      s%hydro_mtx_max_allowed_logRho = 12d0
      s%hydro_mtx_min_allowed_logRho = -30d0
      s%hydro_mtx_max_allowed_abs_dlogRho = 10d0
      s%min_logT_for_hydro_mtx_max_allowed = 0d0
      s%dxdt_nuc_factor = 1d0
      s%eps_nuc_factor = 1d0
      s%non_nuc_neu_factor = 1d0
      s%opacity_factor = 1d0
      s%kap_rq%Zbase = 0.02d0
      s%MLT_option = 'Cox'
      s%mixing_length_alpha = 2.0d0

      m_tot = 1.0d0 * msun
      s%mstar = m_tot
      s%xmstar = m_tot
      s%M_center = 0d0
      s%R_center = 0d0
      s%L_center = 0d0
      s%star_mass = 1.0d0
      s%solver_call_number = 1

      s%xh(:,:) = 0d0
      s%xh_start(:,:) = 0d0
      s%xa(:,:) = 0d0
      s%xa_start(:,:) = 0d0
      s%solver_dx(:,:) = 0d0
      s%mixing_type(:) = 0
      s%sig(:) = 0d0
      s%v(:) = 0d0
      s%u(:) = 0d0
      s%omega(:) = 0d0
      s%j_rot(:) = 0d0

      vol00 = four_thirds_pi * s%R_center**3
      do k = nz, 1, -1
         dm_k = m_tot / real(nz, dp)
         s%dq(k) = 1.0d0 / real(nz, dp)
         s%dm(k) = dm_k
         s%q(k) = real(nz - k + 1, dp) / real(nz, dp)
         s%m(k) = m_tot * s%q(k)
         s%m_grav(k) = s%m(k)
         s%cgrav(k) = standard_cgrav
         s%lnd(k) = lnd0(k)
         s%rho(k) = math_exp(lnd0(k))
         s%lnT(k) = lnt0(k)
         s%T(k) = math_exp(lnt0(k))
         s%L(k) = lsun * (0.2d0 + 0.8d0 * real(nz - k + 1, dp) / real(nz, dp))
         vol00 = vol00 + dm_k / s%rho(k)
         lnr_k = math_log(vol00 / four_thirds_pi) / 3d0
         s%lnR(k) = lnr_k
         s%r(k) = math_exp(lnr_k)
         r_k = s%r(k)
         s%grav(k) = s%cgrav(k) * s%m_grav(k) / (r_k * r_k)

         s%xh_start(1, k) = s%lnd(k)
         s%xh_start(2, k) = s%lnT(k)
         s%xh_start(3, k) = s%lnR(k)
         s%xh_start(4, k) = s%L(k)
         s%xh(1:4, k) = s%xh_start(1:4, k)

         s%solver_dx(1, k) = dx_lnd(k)
         s%solver_dx(2, k) = dx_lnt(k)
         s%solver_dx(3, k) = 0d0
         s%solver_dx(4, k) = dx_lum(k)

         do j = 1, 8
            s%xa_start(j, k) = xa_init(j, k)
            s%xa(j, k) = xa_init(j, k)
            s%solver_dx(4 + j, k) = dx_xa(j, k)
         end do
      end do
      do k = 1, nz
         if (k == 1) then
            s%dm_bar(k) = 0.5d0 * s%dm(1)
         else
            s%dm_bar(k) = 0.5d0 * (s%dm(k - 1) + s%dm(k))
         end if
      end do
      s%lnd_start(1:nz) = s%lnd(1:nz)
      s%lnT_start(1:nz) = s%lnT(1:nz)
      s%lnR_start(1:nz) = s%lnR(1:nz)
      s%L_start(1:nz) = s%L(1:nz)
      s%rho_start(1:nz) = s%rho(1:nz)
      s%T_start(1:nz) = s%T(1:nz)
      s%r_start(1:nz) = s%r(1:nz)
      s%xh_old(1:4, 1:nz) = s%xh_start(1:4, 1:nz)
      s%xa_old(1:8, 1:nz) = s%xa_start(1:8, 1:nz)
      s%dq_old(1:nz) = s%dq(1:nz)
      s%q_old(1:nz) = s%q(1:nz)
      s%mstar_old = s%mstar
      s%xmstar_old = s%xmstar

      if (do_burn) then
         ! Populate valid EOS/energy/opacity start-of-step fields so eval_equations runs cleanly.
         s%solver_dx(:,:) = 0d0
         call set_hydro_vars( &
            s, 1, nz, .true., .false., .true., .false., .false., .false., .false., &
            .true., .true., .true., .true., .true., .true., .false., ierr)
         if (ierr == 0) then
            s%rmid_start(1:nz) = s%rmid(1:nz)
            s%lnPeos_start(1:nz) = s%lnPeos(1:nz)
            s%Peos_start(1:nz) = s%Peos(1:nz)
            s%lnPgas_start(1:nz) = s%lnPgas(1:nz)
            s%energy_start(1:nz) = s%energy(1:nz)
            s%omega_start(1:nz) = s%omega(1:nz)
            s%ye_start(1:nz) = s%ye(1:nz)
            s%j_rot_start(1:nz) = s%j_rot(1:nz)
            s%eps_nuc_start(1:nz) = s%eps_nuc(1:nz)
            s%non_nuc_neu_start(1:nz) = s%non_nuc_neu(1:nz)
            s%grada_start(1:nz) = s%grada(1:nz)
            s%chiT_start(1:nz) = s%chiT(1:nz)
            s%chiRho_start(1:nz) = s%chiRho(1:nz)
            s%cp_start(1:nz) = s%cp(1:nz)
            s%Cv_start(1:nz) = s%Cv(1:nz)
            s%dE_dRho_start(1:nz) = s%dE_dRho(1:nz)
            s%gam_start(1:nz) = s%gam(1:nz)
            s%lnS_start(1:nz) = s%lnS(1:nz)
            s%zbar_start(1:nz) = s%zbar(1:nz)
            s%mu_start(1:nz) = s%mu(1:nz)
            s%phase_start(1:nz) = s%phase(1:nz)
            s%latent_ddlnT_start(1:nz) = s%latent_ddlnT(1:nz)
            s%latent_ddlnRho_start(1:nz) = s%latent_ddlnRho(1:nz)
            s%opacity_start(1:nz) = s%opacity(1:nz)
            s%m_grav_start(1:nz) = s%m_grav(1:nz)
            do k = 1, nz
               do j = 1, 8
                  s%dxdt_nuc_start(j, k) = s%dxdt_nuc(j, k)
               end do
            end do
         end if
         do k = 1, nz
            s%solver_dx(1, k) = dx_lnd(k)
            s%solver_dx(2, k) = dx_lnt(k)
            s%solver_dx(3, k) = 0d0
            s%solver_dx(4, k) = dx_lum(k)
            do j = 1, 8
               s%solver_dx(4 + j, k) = dx_xa(j, k)
            end do
         end do
      end if
   end subroutine setup_solver_model

   subroutine run_solver_support_case(cid, nz, dt, do_burn, lnd0, lnt0, xa_init, dx_lnd, dx_lnt, dx_lum, dx_xa, min_xa, sum_xa, max_logt)
      character(len=*), intent(in) :: cid
      integer, intent(in) :: nz
      real(dp), intent(in) :: dt, min_xa, sum_xa, max_logt
      logical, intent(in) :: do_burn
      real(dp), intent(in) :: lnd0(nz), lnt0(nz), xa_init(8, nz)
      real(dp), intent(in) :: dx_lnd(nz), dx_lnt(nz), dx_lum(nz), dx_xa(8, nz)
      integer :: k, j, idx, nvar, call_err

      call setup_solver_model(nz, dt, do_burn, lnd0, lnt0, xa_init, dx_lnd, dx_lnt, dx_lum, dx_xa, min_xa, sum_xa, max_logt)
      nvar = merge(12, 4, do_burn)

      call emit_int(cid, 'in', 'nz', nz)
      call emit_int(cid, 'in', 'nvar', nvar)
      call emit_bool(cid, 'in', 'do_burn', do_burn)
      call emit_real(cid, 'in', 'dt', dt)
      call emit_real(cid, 'in', 'min_xa_hard_limit', min_xa)
      call emit_real(cid, 'in', 'sum_xa_hard_limit', sum_xa)
      call emit_real(cid, 'in', 'hydro_mtx_max_allowed_logT', max_logt)

      do k = 1, nz
         call emit_real(cid, 'in', indexed_name('dm_', k - 1), s%dm(k))
         call emit_real(cid, 'in', indexed_name('dq_', k - 1), s%dq(k))
         call emit_real(cid, 'in', indexed_name('m_grav_', k - 1), s%m_grav(k))
         call emit_real(cid, 'in', indexed_name('cgrav_', k - 1), s%cgrav(k))
         call emit_real(cid, 'in', indexed_name('lnd_start_', k - 1), s%lnd(k))
         call emit_real(cid, 'in', indexed_name('lnT_start_', k - 1), s%lnT(k))
         call emit_real(cid, 'in', indexed_name('lnR_start_', k - 1), s%lnR(k))
         call emit_real(cid, 'in', indexed_name('lum_start_', k - 1), s%L(k))
         call emit_real(cid, 'in', indexed_name('dx_lnd_', k - 1), dx_lnd(k))
         call emit_real(cid, 'in', indexed_name('dx_lnT_', k - 1), dx_lnt(k))
         call emit_real(cid, 'in', indexed_name('dx_lum_', k - 1), dx_lum(k))
      end do
      idx = 0
      do k = 1, nz
         do j = 1, 8
            call emit_real(cid, 'in', indexed_name('xa_start_', idx), xa_init(j, k))
            call emit_real(cid, 'in', indexed_name('dx_xa_', idx), dx_xa(j, k))
            idx = idx + 1
         end do
      end do

      call_err = 0
      call eval_equations(s, nvar, call_err)

      call emit_int(cid, 'out', 'ierr', call_err)
      call emit_int(cid, 'out', 'why_Tlim', s%why_Tlim)
      call emit_str(cid, 'out', 'retry_message', s%retry_message)
      do k = 1, nz
         call emit_real(cid, 'out', indexed_name('lnd_', k - 1), s%lnd(k))
         call emit_real(cid, 'out', indexed_name('rho_', k - 1), s%rho(k))
         call emit_real(cid, 'out', indexed_name('lnT_', k - 1), s%lnT(k))
         call emit_real(cid, 'out', indexed_name('T_', k - 1), s%T(k))
         call emit_real(cid, 'out', indexed_name('lnR_', k - 1), s%lnR(k))
         call emit_real(cid, 'out', indexed_name('r_', k - 1), s%r(k))
         call emit_real(cid, 'out', indexed_name('L_', k - 1), s%L(k))
         call emit_real(cid, 'out', indexed_name('grav_', k - 1), s%grav(k))
         call emit_real(cid, 'out', indexed_name('rmid_', k - 1), s%rmid(k))
         call emit_real(cid, 'out', indexed_name('dx_lnR_', k - 1), s%solver_dx(3, k))
         call emit_real(cid, 'out', indexed_name('dxh_lnd_', k - 1), s%dxh_lnd(k))
         call emit_real(cid, 'out', indexed_name('dxh_lnT_', k - 1), s%dxh_lnT(k))
         call emit_real(cid, 'out', indexed_name('dxh_lnR_', k - 1), s%dxh_lnR(k))
      end do
      idx = 0
      do k = 1, nz
         do j = 1, 8
            call emit_real(cid, 'out', indexed_name('xa_', idx), s%xa(j, k))
            idx = idx + 1
         end do
      end do
   end subroutine run_solver_support_case

   subroutine emit_solver_support_cases()
      integer, parameter :: nz = 4
      real(dp) :: lnd0(nz), lnt0(nz), xa_init(8, nz)
      real(dp) :: dx_lnd(nz), dx_lnt(nz), dx_lum(nz), dx_xa(8, nz)
      integer :: k

      lnd0 = [-5.0d0, -1.0d0, 2.0d0, 4.5d0]
      lnt0 = [11.0d0 * ln10 / 2.0d0, 6.2d0 * ln10, 6.9d0 * ln10, 7.18d0 * ln10]
      xa_init = 0d0
      do k = 1, nz
         xa_init(1, k) = 0.70d0
         xa_init(3, k) = 0.28d0
         xa_init(4, k) = 0.005d0
         xa_init(6, k) = 0.010d0
         xa_init(7, k) = 0.005d0
      end do
      dx_lnd = [0.02d0, -0.015d0, 0.01d0, -0.005d0]
      dx_lnt = [0.01d0, -0.008d0, 0.004d0, 0.002d0]
      dx_lum = [1.0d31, -2.0d30, 5.0d29, 1.0d29]
      dx_xa = 0d0
      ! Exercise small negative xa clamped to 0 plus slight renormalization.
      dx_xa(2, 2) = -1.0d-9
      dx_xa(1, 2) = 1.0d-4
      dx_xa(3, 2) = -0.9d-4

      ! Case 1: nominal step update including check1_chem, edit_lnR, grav, rmid, set1.
      call run_solver_support_case( &
         'set_vars_nominal', nz, 1.0d10, .true., lnd0, lnt0, xa_init, &
         dx_lnd, dx_lnt, dx_lum, dx_xa, -1.0d-4, 1.0d-3, 12.0d0)

      ! Case 2: IEEE NaN in xa clamped to 1.0 (#901 / SSE2 minsd+maxsd), sum=1.0 -> Ok.
      dx_xa = 0d0
      xa_init(:, 2) = 0d0
      dx_xa(1, 2) = hexd(int(Z'7FF8000000000000', int64))
      call run_solver_support_case( &
         'set_vars_xa_nan_ok', nz, 1.0d10, .true., lnd0, lnt0, xa_init, &
         dx_lnd, dx_lnt, dx_lum, dx_xa, -1.0d-4, 1.0d-3, 12.0d0)

      ! Case 3: IEEE NaN -> 1.0 plus xa(3)=0.28 gives sum_xa=1.28 -> Tlim_bad_Xsum (#901).
      xa_init(3, 2) = 0.28d0
      call run_solver_support_case( &
         'set_vars_xa_nan_bad_xsum', nz, 1.0d10, .true., lnd0, lnt0, xa_init, &
         dx_lnd, dx_lnt, dx_lum, dx_xa, -1.0d-4, 1.0d-3, 12.0d0)

      ! Case 4: logT exceeds hydro_mtx_max_allowed_logT -> stores lnT/T/dxh_lnT before failing (#901).
      xa_init(:, 2) = 0d0
      xa_init(1, 2) = 0.70d0
      xa_init(3, 2) = 0.30d0
      dx_xa = 0d0
      dx_lnt(3) = 2.0d0
      call run_solver_support_case( &
         'set_vars_hydro_logt_bound', nz, 1.0d10, .true., lnd0, lnt0, xa_init, &
         dx_lnd, dx_lnt, dx_lum, dx_xa, -1.0d-4, 1.0d-3, 7.2d0)
   end subroutine emit_solver_support_cases

end program gen_solver_oracles
