! SPDX-License-Identifier: GPL-3.0-or-later
! Generate IEEE-754 hex reference vectors against compiled MESA 26.4.1
! (`libstar.a`) for `star__step` routines (#1574, tracks #1100):
!   - star/private/hydro_rotation.f90 (Roche fits, w_div_w_roche_*, eval_i_rot,
!     eval_fp_ft via set_rotation_info, set_i_rot, set_omega, set_j_rot,
!     use_xh_to_update_*, set_i_rot_from_omega_and_j_rot, set_uniform_omega,
!     get_rotation_sigmas / get1_am_sig)
!   - star/private/timestep.f90 (timestep_controller and its check_* limits;
!     cases in star_step_r2_timestep.inc)
!
! Every row is `case_id role field part raw_bits_hex decimal`: `role` is `in`
! (an input the Rust test must set from these bits) or `out` (a value MESA
! computed); `part` is `val` (real, `Z16.16` big-endian IEEE-754 bits) or
! `int` (integer or logical as 0/1, hex column `-`).
program gen_star_step_r2_oracles
   use, intrinsic :: iso_fortran_env, only: int64, f90_compiler_version => compiler_version
   use math_lib, only: MATH_BACKEND, math_exp => exp, math_log => log, math_pow => pow
   use const_def, only: dp, msun, rsun, lsun, secyer, standard_cgrav
   use star_def, only: star_info, star_ptr, i_lnR_00, i_w_div_wc_00
   use star_lib, only: alloc_star, free_star, starlib_init, star_setup, &
      star_set_kap_and_eos_handles, star_set_colors_handles, star_set_net
   use star_job_ctrls_io, only: set_default_star_job_controls, store_star_job_controls
   use ctrls_io, only: set_default_controls, store_controls
   use alloc, only: allocate_star_info_arrays, alloc_star_info_old_arrays, set_var_info
   use auto_diff_support, only: auto_diff_real_star_order1, assignment(=)
   use hydro_rotation, only: log_term_power, A, C, w_div_w_roche_jrot, &
      w_div_w_roche_omega, set_rotation_info, use_xh_to_update_i_rot_and_j_rot, &
      set_i_rot_from_omega_and_j_rot, use_xh_to_update_i_rot, &
      get_rotation_sigmas, set_uniform_omega, set_i_rot, eval_i_rot
   implicit none

   integer, parameter :: NZ_MAX = 8, NSP = 8
   character(len=512) :: mesa_dir, out_path, sdk_ver, mesa_ver, fflags_str
   integer :: ierr, u, id, rc
   type(star_info), pointer :: s
   logical :: arrays_ready = .false.

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_star_step_r2_oracles.tsv'
   end if

   ierr = 0
   call alloc_star(id, ierr)
   if (ierr /= 0) stop 'alloc_star failed'
   call star_ptr(id, s, ierr)
   if (ierr /= 0) stop 'star_ptr failed'
   call set_default_star_job_controls()
   call store_star_job_controls(s, ierr)
   if (ierr /= 0) stop 'store_star_job_controls failed'
   s% job% mesa_dir = trim(mesa_dir)
   s% inlist_fname = ''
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
   if (s% species /= NSP) stop 'basic.net species /= NSP'
   call read_ver(mesa_dir, mesa_ver)

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'
   write(u, '(A)') '# SPYRES MESA 26.4.1 star__step R2 oracle vectors (#1574)'
   write(u, '(A)') '# mesa_version: ' // trim(adjustl(mesa_ver))
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(adjustl(sdk_ver))
   write(u, '(A)') '# math_backend: ' // trim(adjustl(MATH_BACKEND))
   write(u, '(A)') '# compiler: ' // trim(f90_compiler_version())
   write(u, '(A)') '# fflags: ' // trim(adjustl(fflags_str))
   write(u, '(A)') 'case_id' // char(9) // 'role' // char(9) // 'field' // char(9) // &
      'part' // char(9) // 'raw_bits_hex' // char(9) // 'decimal'

   rc = 0
   call emit_hydro_rotation_pure_cases()
   call emit_hydro_rotation_star_cases()
   call emit_mix_misc_cases()
   call emit_mix_info_diff_cases()
   call emit_batch4_cases()
   call emit_timestep_cases()
   close(u)
   write(*, '(A,I0,A)') 'Wrote ', rc, ' star__step R2 oracle rows.'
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

   character(len=48) function idx1(prefix, i0)
      character(len=*), intent(in) :: prefix
      integer, intent(in) :: i0
      write(idx1, '(A,I0)') trim(prefix), i0
   end function idx1

   character(len=48) function idx2(prefix, i0, j0)
      character(len=*), intent(in) :: prefix
      integer, intent(in) :: i0, j0
      write(idx2, '(A,I0,A,I0)') trim(prefix), i0, '_', j0
   end function idx2

   character(len=48) function cidn(prefix, i0)
      character(len=*), intent(in) :: prefix
      integer, intent(in) :: i0
      write(cidn, '(A,I0)') trim(prefix), i0
   end function cidn

   !> Restore MESA defaults (`set_default_controls`) and size every star array
   !> for `NZ_MAX` cells on first use, then set `s% nz = nz`. No structure is
   !> filled; each case sets (and emits) exactly the fields its routine reads.
   subroutine reset_star(nz)
      integer, intent(in) :: nz
      call set_default_controls()
      call store_controls(s, ierr)
      if (ierr /= 0) stop 'store_controls failed'
      s% species = NSP
      s% u_flag = .false.
      s% v_flag = .false.
      s% RTI_flag = .false.
      s% w_div_wc_flag = .false.
      s% j_rot_flag = .false.
      s% rsp_flag = .false.
      s% rsp2_flag = .false.
      s% rotation_flag = .false.
      s% report_ierr = .false.
      s% stop_for_bad_nums = .false.
      if (.not. arrays_ready) then
         s% nz = NZ_MAX
         call set_var_info(s, ierr)
         if (ierr /= 0) stop 'set_var_info failed'
         s% nz_old = NZ_MAX
         s% prev_mesh_nz = NZ_MAX
         s% zero_when_allocate = .true.
         call allocate_star_info_arrays(s, ierr)
         if (ierr /= 0) stop 'allocate_star_info_arrays failed'
         call alloc_star_info_old_arrays(s, ierr)
         if (ierr /= 0) stop 'alloc_star_info_old_arrays failed'
         arrays_ready = .true.
      end if
      s% nz = nz
   end subroutine reset_star

   ! ------------------------------------------------------------------
   ! hydro_rotation: pure functions (A, C, w_div_w_roche_*, eval_i_rot)
   ! ------------------------------------------------------------------

   subroutine emit_hydro_rotation_pure_cases()
      real(dp), parameter :: wvals(12) = [0d0, 1d-3, 0.1d0, 0.3d0, 0.5d0, 0.7d0, &
         0.8d0, 0.85d0, 0.89d0, 0.9d0, 0.95d0, 0.99d0]
      real(dp) :: w, o2, o4, o6, olt
      real(dp) :: rpsi, mphi, cg, max_w, max_w2, om, jr, wo, wj
      real(dp), parameter :: omvals(9) = [0d0, 1d-7, 2d-5, 1.5d-4, 4d-4, 8d-4, 1.2d-3, -3d-4, 5d-2]
      real(dp), parameter :: jrvals(9) = [0d0, 1d14, 5d16, 8d17, 2d18, 4d18, 6d18, -1.5d18, 1d21]
      real(dp), parameter :: rvals(6) = [1d8, 7d10, 3.5d11, 6.96d10, 2d12, 1d9]
      real(dp), parameter :: wirvals(6) = [0d0, 0.2d0, 0.55d0, 0.89d0, 0.9d0, -0.4d0]
      type(auto_diff_real_star_order1) :: ir
      character(len=48) :: cid
      integer :: i, j, iflag
      logical :: flag

      ! A and C (Fabry et al. 2022, Eqs. A.6 and A.12) with MESA's own w powers.
      do i = 1, size(wvals)
         cid = cidn('hr_ac_', i)
         w = wvals(i)
         o2 = w*w
         o4 = o2*o2
         o6 = o4*o2
         olt = math_log(1d0 - math_pow(w, log_term_power))
         call emit_real(cid, 'in', 'o2', o2)
         call emit_real(cid, 'in', 'o4', o4)
         call emit_real(cid, 'in', 'o6', o6)
         call emit_real(cid, 'in', 'o_log_term', olt)
         call emit_real(cid, 'out', 'A', A(o4, o6, olt))
         call emit_real(cid, 'out', 'C', C(o2, o4, o6, olt))
      end do

      ! w_div_w_roche_omega / w_div_w_roche_jrot: hard cap and sigmoid cap,
      ! zero, negative, and saturated inputs.
      cg = standard_cgrav
      do iflag = 0, 1
         flag = (iflag == 1)
         do j = 1, 2
            if (j == 1) then
               rpsi = 6.96d10; mphi = 4d0*msun; max_w = 0.89d0; max_w2 = 0.9d0
            else
               rpsi = 2.5d11; mphi = 15d0*msun; max_w = 0.7d0; max_w2 = 0.95d0
            end if
            do i = 1, size(omvals)
               cid = cidn(trim(idx2('hr_wroche_', iflag, j)) // '_', i)
               om = omvals(i)
               jr = jrvals(i)
               call emit_real(cid, 'in', 'rpsi', rpsi)
               call emit_real(cid, 'in', 'mphi', mphi)
               call emit_real(cid, 'in', 'cgrav', cg)
               call emit_real(cid, 'in', 'max_w', max_w)
               call emit_real(cid, 'in', 'max_w2', max_w2)
               call emit_bool(cid, 'in', 'w_div_wc_flag', flag)
               call emit_real(cid, 'in', 'omega', om)
               call emit_real(cid, 'in', 'jrot', jr)
               wo = w_div_w_roche_omega(rpsi, mphi, om, cg, max_w, max_w2, flag)
               wj = w_div_w_roche_jrot(rpsi, mphi, jr, cg, max_w, max_w2, flag)
               call emit_real(cid, 'out', 'w_from_omega', wo)
               call emit_real(cid, 'out', 'w_from_jrot', wj)
            end do
         end do
      end do

      ! eval_i_rot (Paxton et al. 2019 fit and simple_i_rot_flag).
      call reset_star(NZ_MAX)
      do iflag = 0, 1
         s% simple_i_rot_flag = (iflag == 1)
         do i = 1, size(rvals)
            cid = cidn(trim(idx1('hr_evalirot_', iflag)) // '_', i)
            call emit_bool(cid, 'in', 'simple_i_rot_flag', s% simple_i_rot_flag)
            call emit_real(cid, 'in', 'r00', rvals(i))
            call emit_real(cid, 'in', 'w_div_w_crit_roche', wirvals(i))
            call eval_i_rot(s% id, rvals(i), wirvals(i), ir)
            call emit_real(cid, 'out', 'i_rot', ir% val)
            call emit_real(cid, 'out', 'd_i_rot_dw_div_wc', ir% d1Array(i_w_div_wc_00))
            call emit_real(cid, 'out', 'd_i_rot_dlnR', ir% d1Array(i_lnR_00))
         end do
      end do
   end subroutine emit_hydro_rotation_pure_cases

   ! ------------------------------------------------------------------
   ! hydro_rotation: star-state routines
   ! ------------------------------------------------------------------

   !> Fill the fields the hydro_rotation star routines read, for `nz = NZ_MAX`,
   !> and emit them as `in` rows of `cid`. `r` and `exp(xh(i_lnR))` differ on
   !> purpose so a port that reads the wrong one is caught.
   subroutine fill_rotation_star(cid, w_flag, simple_flag)
      character(len=*), intent(in) :: cid
      logical, intent(in) :: w_flag, simple_flag
      real(dp), parameter :: rr(NZ_MAX) = [7.0d10, 5.5d10, 4.1d10, 3.0d10, 2.0d10, 1.2d10, 6.0d9, 2.0d9]
      real(dp), parameter :: lnr(NZ_MAX) = [24.97213d0, 24.73101d0, 24.43706d0, 24.12450d0, &
         23.71912d0, 23.20811d0, 22.51530d0, 21.41720d0]
      real(dp), parameter :: jj(NZ_MAX) = [4.5d18, 2.0d18, 0d0, 8.0d17, -6.0d17, 1.0d17, 9.0d18, 2.0d15]
      real(dp), parameter :: om(NZ_MAX) = [1.0d-3, 4.0d-4, 2.0d-4, 0d0, -1.5d-4, 3.0d-5, 2.5d-3, 1.0d-6]
      real(dp), parameter :: wpre(NZ_MAX) = [0.88d0, 0.6d0, 0d0, 0.3d0, -0.25d0, 0.05d0, 0.9d0, 1d-4]
      real(dp), parameter :: rho(NZ_MAX) = [1d-7, 1d-4, 1d-2, 0.3d0, 3d0, 20d0, 60d0, 120d0]
      real(dp), parameter :: dq(NZ_MAX) = [0.01d0, 0.04d0, 0.1d0, 0.15d0, 0.2d0, 0.2d0, 0.18d0, 0.12d0]
      real(dp), parameter :: anj(NZ_MAX) = [3d10, 0d0, 5d11, 2d12, 7d11, -4d9, 1d13, 6d9]
      real(dp), parameter :: ano(NZ_MAX) = [1d9, 2d11, 0d0, 3d12, 8d10, 5d10, -2d9, 4d12]
      real(dp) :: xm, qq
      integer :: k
      call reset_star(NZ_MAX)
      s% rotation_flag = .true.
      s% w_div_wc_flag = w_flag
      s% simple_i_rot_flag = simple_flag
      s% w_div_wcrit_max = 0.89d0
      s% w_div_wcrit_max2 = 0.9d0
      xm = 4d0*msun
      s% xmstar = xm
      s% mstar = xm
      s% M_center = 0d0
      call emit_bool(cid, 'in', 'w_div_wc_flag', w_flag)
      call emit_bool(cid, 'in', 'simple_i_rot_flag', simple_flag)
      call emit_real(cid, 'in', 'w_div_wcrit_max', s% w_div_wcrit_max)
      call emit_real(cid, 'in', 'w_div_wcrit_max2', s% w_div_wcrit_max2)
      call emit_real(cid, 'in', 'xmstar', s% xmstar)
      qq = 1d0
      do k = 1, NZ_MAX
         s% dq(k) = dq(k)
         s% dm(k) = xm*dq(k)
         s% q(k) = qq
         s% m(k) = xm*qq
         qq = qq - dq(k)
         s% r(k) = rr(k)
         s% xh(s% i_lnR, k) = lnr(k)
         s% cgrav(k) = standard_cgrav
         s% rho(k) = rho(k)
         s% j_rot(k) = jj(k)
         s% omega(k) = om(k)
         s% w_div_w_crit_roche(k) = wpre(k)
         s% am_nu_j(k) = anj(k)
         s% am_nu_omega(k) = ano(k)
         s% am_sig_j(k) = 0d0
         s% am_sig_omega(k) = 0d0
         call emit_real(cid, 'in', idx1('dq', k), s% dq(k))
         call emit_real(cid, 'in', idx1('dm', k), s% dm(k))
         call emit_real(cid, 'in', idx1('m', k), s% m(k))
         call emit_real(cid, 'in', idx1('r', k), s% r(k))
         call emit_real(cid, 'in', idx1('lnR', k), s% xh(s% i_lnR, k))
         call emit_real(cid, 'in', idx1('cgrav', k), s% cgrav(k))
         call emit_real(cid, 'in', idx1('rho', k), s% rho(k))
         call emit_real(cid, 'in', idx1('j_rot', k), s% j_rot(k))
         call emit_real(cid, 'in', idx1('omega', k), s% omega(k))
         call emit_real(cid, 'in', idx1('w_div_w_crit_roche', k), s% w_div_w_crit_roche(k))
         call emit_real(cid, 'in', idx1('am_nu_j', k), s% am_nu_j(k))
         call emit_real(cid, 'in', idx1('am_nu_omega', k), s% am_nu_omega(k))
      end do
   end subroutine fill_rotation_star

   subroutine emit_rotation_state(cid, with_fp)
      character(len=*), intent(in) :: cid
      logical, intent(in) :: with_fp
      integer :: k
      do k = 1, s% nz
         call emit_real(cid, 'out', idx1('w_div_w_crit_roche', k), s% w_div_w_crit_roche(k))
         call emit_real(cid, 'out', idx1('i_rot', k), s% i_rot(k)% val)
         call emit_real(cid, 'out', idx1('d_i_rot_dlnR', k), s% i_rot(k)% d1Array(i_lnR_00))
         call emit_real(cid, 'out', idx1('omega', k), s% omega(k))
         call emit_real(cid, 'out', idx1('j_rot', k), s% j_rot(k))
         if (with_fp) then
            call emit_real(cid, 'out', idx1('d_i_rot_dw_div_wc', k), s% i_rot(k)% d1Array(i_w_div_wc_00))
            call emit_real(cid, 'out', idx1('fp_rot', k), s% fp_rot(k)% val)
            call emit_real(cid, 'out', idx1('d_fp_rot_dw_div_wc', k), s% fp_rot(k)% d1Array(i_w_div_wc_00))
            call emit_real(cid, 'out', idx1('ft_rot', k), s% ft_rot(k)% val)
            call emit_real(cid, 'out', idx1('d_ft_rot_dw_div_wc', k), s% ft_rot(k)% d1Array(i_w_div_wc_00))
            call emit_real(cid, 'out', idx1('r_polar', k), s% r_polar(k))
            call emit_real(cid, 'out', idx1('r_equatorial', k), s% r_equatorial(k))
         end if
      end do
   end subroutine emit_rotation_state

   subroutine emit_hydro_rotation_star_cases()
      character(len=48) :: cid
      integer :: icase, k
      logical :: wf, sf
      real(dp), parameter :: om0(3) = [1d-5, 5d-4, 2d-3]
      real(dp) :: dt

      ! set_rotation_info(s, .false.): set_i_rot (w from j_rot via
      ! w_div_w_roche_jrot, set1_i_rot, eval_i_rot), set_omega, eval_fp_ft.
      do icase = 1, 3
         wf = (icase == 2)
         sf = (icase == 3)
         cid = cidn('hr_rotinfo_', icase)
         call fill_rotation_star(cid, wf, sf)
         call set_rotation_info(s, .false., ierr)
         if (ierr /= 0) stop 'set_rotation_info failed'
         call emit_rotation_state(cid, .true.)
      end do

      ! set_rotation_info(s, .true.): keep the preset w_div_w_crit_roche.
      cid = 'hr_rotinfo_skipw'
      call fill_rotation_star(cid, .true., .false.)
      call set_rotation_info(s, .true., ierr)
      if (ierr /= 0) stop 'set_rotation_info(skip) failed'
      call emit_rotation_state(cid, .true.)

      ! set_i_rot(s, .true.) alone (preset w, r(k)).
      cid = 'hr_seti_skipw'
      call fill_rotation_star(cid, .false., .false.)
      call set_i_rot(s, .true.)
      call emit_rotation_state(cid, .false.)

      ! use_xh_to_update_i_rot: w from j_rot at r = exp(xh(i_lnR)), zero j_rot -> w = 0.
      do icase = 1, 2
         cid = cidn('hr_xh_irot_', icase)
         call fill_rotation_star(cid, icase == 2, .false.)
         call use_xh_to_update_i_rot(s)
         call emit_rotation_state(cid, .false.)
      end do

      ! use_xh_to_update_i_rot_and_j_rot: w from omega, then set_j_rot.
      do icase = 1, 2
         cid = cidn('hr_xh_irot_jrot_', icase)
         call fill_rotation_star(cid, icase == 2, .false.)
         call use_xh_to_update_i_rot_and_j_rot(s)
         call emit_rotation_state(cid, .false.)
      end do

      ! set_i_rot_from_omega_and_j_rot: j_rot/omega, or update1_i_rot_from_xh
      ! where omega == 0.
      cid = 'hr_irot_from_om_j'
      call fill_rotation_star(cid, .false., .false.)
      call set_i_rot_from_omega_and_j_rot(s)
      do k = 1, s% nz
         call emit_real(cid, 'out', idx1('i_rot', k), s% i_rot(k)% val)
         call emit_real(cid, 'out', idx1('d_i_rot_dlnR', k), s% i_rot(k)% d1Array(i_lnR_00))
      end do

      ! set_uniform_omega(id, omega): uniform omega, use_xh_to_update_i_rot_and_j_rot,
      ! zero the rotational mixing arrays, set_rotation_info(s, .false.).
      do icase = 1, size(om0)
         cid = cidn('hr_uniform_', icase)
         call fill_rotation_star(cid, .false., .false.)
         call emit_real(cid, 'in', 'omega0', om0(icase))
         call set_uniform_omega(s% id, om0(icase), ierr)
         if (ierr /= 0) stop 'set_uniform_omega failed'
         call emit_rotation_state(cid, .true.)
      end do

      ! get_rotation_sigmas over the full range 1..nz (a partial range reads
      ! the unassigned elements of its local am_sig, hydro_rotation.f90:413,432).
      do icase = 1, 2
         cid = cidn('hr_sigmas_', icase)
         call fill_rotation_star(cid, .false., .false.)
         if (icase == 1) then
            dt = 1d3*secyer
         else
            s% am_sig_term_limit = 1d-2
            dt = 1d9*secyer
         end if
         call emit_real(cid, 'in', 'am_sig_term_limit', s% am_sig_term_limit)
         call emit_real(cid, 'in', 'dt', dt)
         call get_rotation_sigmas(s, 1, s% nz, dt, ierr)
         if (ierr /= 0) stop 'get_rotation_sigmas failed'
         do k = 1, s% nz
            call emit_real(cid, 'out', idx1('am_sig_j', k), s% am_sig_j(k))
            call emit_real(cid, 'out', idx1('am_sig_omega', k), s% am_sig_omega(k))
         end do
      end do
   end subroutine emit_hydro_rotation_star_cases

   include 'star_step_r2_mix_misc.inc'
   include 'star_step_r2_mix_info.inc'
   include 'star_step_r2_batch4.inc'
   include 'star_step_r2_timestep.inc'

end program gen_star_step_r2_oracles
