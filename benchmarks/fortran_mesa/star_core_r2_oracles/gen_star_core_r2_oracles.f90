! SPDX-License-Identifier: GPL-3.0-or-later
! MESA 26.4.1 `star` core shard R2 IEEE-754 hex oracle generator (#1592).
! Usage: gen_star_core_r2_oracles <out_tsv> <work_dir>

module star_core_oracle_helpers
   use, intrinsic :: iso_fortran_env, only: int64, compiler_version
   use const_def, only: dp
   implicit none
contains

   subroutine emit_r(u, cid, role, fld, val)
      integer, intent(in) :: u
      character(len=*), intent(in) :: cid, role, fld
      real(dp), intent(in) :: val
      integer(int64) :: bits
      character(len=18) :: hex
      bits = transfer(val, 0_int64)
      write(hex, '("0x",Z16.16)') bits
      write(u, '(A,A,A,A,A,A,A,A,A,A,ES26.17E3)') &
         trim(cid), achar(9), trim(role), achar(9), trim(fld), achar(9), 'val', achar(9), hex, achar(9), val
      flush(u)
   end subroutine emit_r

   subroutine emit_r_idx(u, cid, role, fld, idx, val)
      integer, intent(in) :: u, idx
      character(len=*), intent(in) :: cid, role, fld
      real(dp), intent(in) :: val
      character(len=96) :: full_fld
      write(full_fld, '(A,"_",I0)') trim(fld), idx
      call emit_r(u, cid, role, trim(full_fld), val)
   end subroutine emit_r_idx

   subroutine emit_i(u, cid, role, fld, val)
      integer, intent(in) :: u, val
      character(len=*), intent(in) :: cid, role, fld
      integer(int64) :: v64
      character(len=18) :: hex
      v64 = int(val, kind=int64)
      write(hex, '("0x",Z16.16)') v64
      write(u, '(A,A,A,A,A,A,A,A,A,A,I0)') &
         trim(cid), achar(9), trim(role), achar(9), trim(fld), achar(9), 'i64', achar(9), hex, achar(9), val
      flush(u)
   end subroutine emit_i

   subroutine emit_l(u, cid, role, fld, val)
      integer, intent(in) :: u
      character(len=*), intent(in) :: cid, role, fld
      logical, intent(in) :: val
      integer :: iv
      if (val) then
         iv = 1
      else
         iv = 0
      end if
      call emit_i(u, cid, role, fld, iv)
   end subroutine emit_l

   subroutine emit_str(u, cid, role, fld, val)
      integer, intent(in) :: u
      character(len=*), intent(in) :: cid, role, fld, val
      write(u, '(A,A,A,A,A,A,A,A,A,A,A)') &
         trim(cid), achar(9), trim(role), achar(9), trim(fld), achar(9), 'str', achar(9), '0x0000000000000000', achar(9), trim(val)
      flush(u)
   end subroutine emit_str

   subroutine dummy_burn_cb(nstp, time, y, ierr_cb)
      integer, intent(in) :: nstp
      real(dp), intent(in) :: time, y(:)
      integer, intent(out) :: ierr_cb
      ierr_cb = 0
   end subroutine dummy_burn_cb

end module star_core_oracle_helpers

program gen_star_core_r2_oracles
   use, intrinsic :: iso_fortran_env, only: compiler_version
   use star_lib
   use star_utils
   use const_def
   use math_lib
   use eos_def, only: i_lnPgas
   use star_core_oracle_helpers
   implicit none

   character(len=512) :: out_path, work_dir, mesa_dir_env, sdk_ver, fflags_env
   integer :: out_u, ierr, id, len_env
   type(star_info), pointer :: s

   if (command_argument_count() < 2) then
      write(*,*) 'Usage: gen_star_core_r2_oracles <out_tsv> <work_dir>'
      stop 2
   end if
   call get_command_argument(1, out_path)
   call get_command_argument(2, work_dir)

   call get_environment_variable('MESA_DIR', mesa_dir_env, length=len_env)
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver, length=len_env)
   if (len_env == 0) sdk_ver = 'x86_64-linux-26.6.1'
   call get_environment_variable('ORACLE_FFLAGS', fflags_env, length=len_env)
   if (len_env == 0) fflags_env = '-march=x86-64 -mtune=generic -mfpmath=sse -O2 -fopenmp -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check -ffree-line-length-none'

   ! One-time global starlib initialization inside scratch MESA_DIR
   call alloc_star(id, ierr)
   if (ierr /= 0) then
      write(*,*) 'alloc_star failed:', ierr
      stop 1
   end if
   call star_ptr(id, s, ierr)
   call read_star_job(s, '', ierr)
   s% job% mesa_dir = trim(mesa_dir_env)
   call starlib_init(s, ierr)
   if (ierr /= 0) then
      write(*,*) 'starlib_init failed:', ierr
      stop 1
   end if
   call free_star(id, ierr)

   open(newunit=out_u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) then
      write(*,*) 'Failed to open output:', trim(out_path)
      stop 1
   end if

   write(out_u, '(A)') '# SPYRES MESA 26.4.1 star core shard R2 oracle vectors (#1592)'
   write(out_u, '(A)') '# mesa_version: r26.4.1'
   write(out_u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(out_u, '(A,A)') '# mesasdk_version: ', trim(sdk_ver)
   write(out_u, '(A)') '# math_backend: CRMATH'
   write(out_u, '(A,A)') '# compiler: ', trim(compiler_version())
   write(out_u, '(A,A)') '# fflags: ', trim(fflags_env)
   write(out_u, '(A)') 'case_id'//achar(9)//'role'//achar(9)//'field'//achar(9)//'part'//achar(9)//'raw_bits_hex'//achar(9)//'decimal'

   call alloc_synth_star(id, s)

   call run_private_and_utils_oracles(out_u, id, s)
   call run_other_oracles(out_u, id, s)
   call run_star_lib_oracles(out_u, id, trim(work_dir))

   call free_star(id, ierr)
   call starlib_shutdown
   close(out_u)

contains

   subroutine alloc_synth_star(id_out, s_out)
      integer, intent(out) :: id_out
      type(star_info), pointer, intent(out) :: s_out
      integer :: ierr
      call alloc_star(id_out, ierr)
      if (ierr /= 0) stop 1
      call star_ptr(id_out, s_out, ierr)
      call star_setup(id_out, '', ierr)
      if (ierr /= 0) stop 1
      call star_set_kap_and_eos_handles(id_out, ierr)
      if (ierr /= 0) stop 1
      s_out% kap_rq% Zbase = 0.02d0
      call star_set_net(id_out, 'basic.net', ierr)
      if (ierr /= 0) stop 1
      s_out% RTI_flag = .true.
      s_out% u_flag = .false.
      call star_set_var_info(id_out, ierr)
      if (ierr /= 0) stop 1
      call star_set_chem_names(id_out, ierr)
      s_out% nz = 12
      call star_allocate_arrays(id_out, ierr)
      if (ierr /= 0) stop 1
      call reset_synth_state(id_out, s_out)
   end subroutine alloc_synth_star

   subroutine reset_synth_state(id_in, s_in)
      use star_utils, only: set_qs
      integer, intent(in) :: id_in
      type(star_info), pointer :: s_in
      integer :: ierr, k, j, nz
      real(dp) :: dq_vals(12), xsum, f_r, r_in

      nz = 12
      if (s_in% nz /= nz) then
         s_in% nz = nz
         call star_allocate_arrays(id_in, ierr)
         if (ierr /= 0) stop 1
      end if

      if (.not. associated(s_in% lblk)) allocate(s_in% lblk(s_in% nvar_total, s_in% nvar_total, nz))
      if (.not. associated(s_in% dblk)) allocate(s_in% dblk(s_in% nvar_total, s_in% nvar_total, nz))
      if (.not. associated(s_in% ublk)) allocate(s_in% ublk(s_in% nvar_total, s_in% nvar_total, nz))
      if (.not. associated(s_in% x_scale)) allocate(s_in% x_scale(s_in% nvar_total, nz))
      s_in% lblk = 0d0
      s_in% dblk = 0d0
      s_in% ublk = 0d0
      s_in% x_scale = 1d0

      dq_vals = (/ &
         0.02d0, 0.03d0, 0.05d0, 0.08d0, 0.10d0, 0.12d0, &
         0.14d0, 0.14d0, 0.12d0, 0.10d0, 0.06d0, 0.04d0 /)

      s_in% model_number = 10
      s_in% star_age = 1.25d9
      s_in% time = 1.25d9 * secyer
      s_in% dt = 1.0d12
      s_in% dt_next = 2.0d12
      s_in% u_flag = .false.
      s_in% v_flag = .false.
      s_in% rotation_flag = .false.
      s_in% M_center = 0d0
      s_in% R_center = 0d0
      s_in% L_center = 0d0
      s_in% v_center = 0d0
      s_in% mstar = Msun
      s_in% xmstar = Msun
      s_in% dq(1:nz) = dq_vals(1:nz)
      call set_qs(s_in, nz, s_in% q, s_in% dq, ierr)

      do k = 1, nz
         s_in% dm(k) = s_in% dq(k) * s_in% xmstar
         s_in% m(k) = s_in% M_center + s_in% q(k) * s_in% xmstar
         s_in% m_grav(k) = s_in% m(k)
         if (k == 1) then
            s_in% dm_bar(k) = 0.5d0 * s_in% dm(1)
         else
            s_in% dm_bar(k) = 0.5d0 * (s_in% dm(k-1) + s_in% dm(k))
         end if
         f_r = 1.0d0 - 0.075d0 * dble(k - 1)
         s_in% r(k) = Rsun * f_r
         if (k < nz) then
            r_in = Rsun * (1.0d0 - 0.075d0 * dble(k))
         else
            r_in = s_in% R_center
         end if
         s_in% rmid(k) = 0.5d0 * (s_in% r(k) + r_in)
         s_in% lnr(k) = log(s_in% r(k))
         s_in% T(k) = 6.0d3 * (2.0d0 ** (k - 1))
         s_in% lnT(k) = log(s_in% T(k))
         s_in% rho(k) = 1.0d-7 * (4.0d0 ** (k - 1))
         s_in% lnd(k) = log(s_in% rho(k))
         s_in% Prad(k) = (crad / 3.0d0) * (s_in% T(k) ** 4)
         s_in% Pgas(k) = 1.0d5 * (3.0d0 ** (k - 1))
         s_in% Peos(k) = s_in% Pgas(k) + s_in% Prad(k)
         s_in% lnPeos(k) = log(s_in% Peos(k))
         s_in% d_eos_dlnT(i_lnPgas, k) = 1.0d0
         s_in% Cp(k) = 2.5d8
         s_in% opacity(k) = 0.4d0 + 0.05d0 * dble(k)
         s_in% scale_height(k) = 1.0d9 * f_r
         s_in% cgrav(k) = standard_cgrav
         s_in% eps_nuc(k) = 10.0d0 * dble(k)
         s_in% L(k) = Lsun * (1.0d0 - 0.05d0 * dble(k - 1))
         s_in% L_conv(k) = 0.25d0 * s_in% L(k)
         s_in% Lc(k) = 0.15d0 * s_in% L(k)
         s_in% v(k) = 1.0d4 * dble(nz - k)
         s_in% v_start(k) = 0.5d0 * s_in% v(k)
         s_in% u(k) = 2.0d4 * dble(nz - k)
         s_in% u_face_ad(k)%val = 1.5d4 * dble(nz - k)
         s_in% u_face_start(k) = 1.0d4 * dble(nz - k)
         s_in% tau(k) = 0.6666666666666666d0 + 10.0d0 * dble(k - 1)
         s_in% j_rot(k) = 1.0d15 * f_r
         s_in% energy(k) = 1.0d14 * dble(k)
         s_in% w(k) = 1.0d5 * f_r
         s_in% alpha_RTI(k) = 0.0d0
         s_in% xh(s_in% i_lnd, k) = s_in% lnd(k)
         s_in% xh(s_in% i_lnT, k) = s_in% lnT(k)
         s_in% xh(s_in% i_lnR, k) = s_in% lnr(k)
         s_in% xh(s_in% i_lum, k) = s_in% L(k)

         ! Clean abundances summing to 1 across 8 species of basic.net
         s_in% xa(:, k) = 0d0
         s_in% xa(1, k) = 0.72d0 - 0.03d0 * dble(k - 1)   ! h1
         s_in% xa(2, k) = 0.001d0                          ! he3
         s_in% xa(3, k) = 0.259d0 + 0.03d0 * dble(k - 1)  ! he4
         s_in% xa(4, k) = 0.004d0                          ! c12
         s_in% xa(5, k) = 0.002d0                          ! n14
         s_in% xa(6, k) = 0.010d0                          ! o16
         s_in% xa(7, k) = 0.002d0                          ! ne20
         s_in% xa(8, k) = 0.002d0                          ! mg24
         xsum = sum(s_in% xa(1:s_in% species, k))
         s_in% xa(1:s_in% species, k) = s_in% xa(1:s_in% species, k) / xsum
      end do
      s_in% need_to_setvars = .false.
   end subroutine reset_synth_state

include 'star_core_r2_private_utils.inc'
include 'star_core_r2_other.inc'
include 'star_core_r2_star_lib.inc'

end program gen_star_core_r2_oracles
