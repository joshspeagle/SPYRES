! SPDX-License-Identifier: GPL-3.0-or-later
!
! Round-2 IEEE-754 hex oracle driver for MESA 26.4.1 star RSP / pulse routines
! (#1575, tracks #1100), linked against the pristine `libstar.a`:
!   - star/private/rsp_def.f90: init_def, turn_on_time_weighting,
!     turn_off_time_weighting, init_allocate (derived constants, IBOTOM)
!   - star/private/rsp_step.f90: do1_specific_volume, set_f_Edd, calc_Prad,
!     calc_Hp_face, calc_Y_face, calc_PII_face, calc_Pvsc, calc_Pturb, calc_Chi,
!     calc_Eq, calc_source_sink, calc_Lt, calc_Lc, T_form_of_calc_Fr, calc_Fr,
!     get_Psurf, save_start_vars
!   - star/private/rsp_lina.f90: SORT
!   - star/private/pulse_utils.f90 (pulse_utils_cases.inc)
!
! Output: one TSV row per value, `case_id role field part raw_bits_hex decimal`,
! with `role` in {in, out}, `part` in {val, int}, and `raw_bits_hex` the Z16.16
! big-endian IEEE-754 binary64 bit pattern. `field` uses `name(k)` for star
! arrays indexed by the MESA cell index `k` and `name[i]` for RSP work arrays
! indexed by the Smolec zone index `i = NZN+1-k`.
program gen_star_rsp_r2_oracles
   use, intrinsic :: iso_fortran_env, only: int64, f90_compiler_version => compiler_version
   use const_def, only: dp, standard_cgrav
   use math_lib, only: math_init, MATH_BACKEND
   use star_def, only: star_info, star_ptr
   use star_lib, only: alloc_star, free_star, starlib_shutdown
   use star_job_ctrls_io, only: set_default_star_job_controls, store_star_job_controls
   use ctrls_io, only: set_default_controls, store_controls
   use rsp_def
   use rsp_step, only: calc_Prad, calc_Hp_face, calc_Y_face, calc_PII_face, calc_Pvsc, &
      calc_Pturb, calc_Chi, calc_Eq, calc_source_sink, calc_Lt, calc_Lc, calc_Fr, &
      T_form_of_calc_Fr, do1_specific_volume, set_f_Edd, get_Psurf, save_start_vars, &
      rsp_set_Teff, calculate_energies
   use rsp_lina, only: SORT
   use rsp, only: rsp_total_energy_integrals
   implicit none

   integer, parameter :: NCFG = 24
   character(len=512) :: mesa_dir, out_path, sdk_ver, mesa_ver, fflags_str
   integer :: ierr, uo, star_id, star_id2, rc
   type(star_info), pointer :: s, s2

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_star_rsp_r2_oracles.tsv'
   end if
   call read_ver(mesa_dir, mesa_ver)

   call math_init()
   ierr = 0
   call alloc_star(star_id, ierr)
   if (ierr /= 0) stop 'alloc_star failed'
   call star_ptr(star_id, s, ierr)
   if (ierr /= 0) stop 'star_ptr failed'
   call set_default_star_job_controls()
   call store_star_job_controls(s, ierr)
   if (ierr /= 0) stop 'store_star_job_controls failed'
   call set_default_controls()
   call store_controls(s, ierr)
   if (ierr /= 0) stop 'store_controls failed'
   s% log_directory = 'build'

   open(newunit=uo, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'
   write(uo, '(A)') '# SPYRES MESA 26.4.1 star RSP/pulse round-2 oracle vectors (#1575)'
   write(uo, '(A)') '# mesa_version: ' // trim(adjustl(mesa_ver))
   write(uo, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(uo, '(A)') '# mesasdk_version: ' // trim(adjustl(sdk_ver))
   write(uo, '(A)') '# math_backend: ' // trim(adjustl(MATH_BACKEND))
   write(uo, '(A)') '# compiler: ' // trim(f90_compiler_version())
   write(uo, '(A)') '# fflags: ' // trim(adjustl(fflags_str))
   write(uo, '(A)') 'case_id' // char(9) // 'role' // char(9) // 'field' // char(9) // &
      'part' // char(9) // 'raw_bits_hex' // char(9) // 'decimal'

   rc = 0
   call emit_kernel_cases()
   call emit_psurf_cases()
   call emit_sort_cases()
   call emit_pulse_utils_cases()
   call emit_calc_fr_cases()

   call alloc_star(star_id2, ierr)
   if (ierr /= 0) stop 'alloc_star 2 failed'
   call star_ptr(star_id2, s2, ierr)
   if (ierr /= 0) stop 'star_ptr 2 failed'
   call store_star_job_controls(s2, ierr)
   if (ierr /= 0) stop 'store_star_job_controls 2 failed'
   call store_controls(s2, ierr)
   if (ierr /= 0) stop 'store_controls 2 failed'
   s2% log_directory = 'build'
   s => s2

   call emit_micro_and_hyd_cases(star_id2)
   call emit_energies_teff_and_def_cases()
   call emit_rsp2_cases()
   call emit_pulse_cases(star_id2)
   close(uo)
   write(*, '(A,I0,A)') 'Wrote ', rc, ' star RSP/pulse round-2 oracle rows.'
   call free_star(star_id2, ierr)
   call starlib_shutdown()

contains

   subroutine read_ver(mdir, ver)
      character(len=*), intent(in) :: mdir
      character(len=*), intent(out) :: ver
      integer :: vu, ios
      ver = 'unknown'
      open(newunit=vu, file=trim(mdir)//'/data/version_number', status='old', &
         action='read', iostat=ios)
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
      write(uo, '(A)') trim(cid) // char(9) // trim(role) // char(9) // trim(fld) // &
         char(9) // 'val' // char(9) // trim(hbuf) // char(9) // trim(adjustl(dbuf))
      rc = rc + 1
   end subroutine emit_real

   subroutine emit_int(cid, role, fld, iv)
      character(len=*), intent(in) :: cid, role, fld
      integer, intent(in) :: iv
      character(len=32) :: ibuf
      write(ibuf, '(I0)') iv
      write(uo, '(A)') trim(cid) // char(9) // trim(role) // char(9) // trim(fld) // &
         char(9) // 'int' // char(9) // '-' // char(9) // trim(adjustl(ibuf))
      rc = rc + 1
   end subroutine emit_int

   subroutine emit_r(cid, role, fld, val)
      character(len=*), intent(in) :: cid, role, fld
      real(dp), intent(in) :: val
      call emit_real(cid, role, fld, val)
   end subroutine emit_r

   subroutine emit_i(cid, role, fld, iv)
      character(len=*), intent(in) :: cid, role, fld
      integer, intent(in) :: iv
      call emit_int(cid, role, fld, iv)
   end subroutine emit_i

   ! Field name for a star array element at MESA cell index k: `name(k)`.
   character(len=64) function fk(name, k)
      character(len=*), intent(in) :: name
      integer, intent(in) :: k
      write(fk, '(A,A,I0,A)') trim(name), '(', k, ')'
   end function fk

   ! Field name for an RSP work-array element at Smolec index i: `name[i]`.
   character(len=64) function fi(name, i)
      character(len=*), intent(in) :: name
      integer, intent(in) :: i
      write(fi, '(A,A,I0,A)') trim(name), '[', i, ']'
   end function fi

   subroutine realloc1(p, n)
      real(dp), pointer :: p(:)
      integer, intent(in) :: n
      if (associated(p)) deallocate(p)
      allocate(p(n))
      p = 0d0
   end subroutine realloc1

   subroutine alloc_kernel_star_arrays(n)
      integer, intent(in) :: n
      s% nz = n
      s% species = 2
      call realloc1(s% r, n); call realloc1(s% m, n); call realloc1(s% cgrav, n)
      call realloc1(s% dm, n); call realloc1(s% dm_bar, n); call realloc1(s% Vol, n)
      call realloc1(s% T, n); call realloc1(s% lnT, n); call realloc1(s% Pgas, n)
      call realloc1(s% Prad, n); call realloc1(s% erad, n); call realloc1(s% f_Edd, n)
      call realloc1(s% Cp, n); call realloc1(s% QQ, n); call realloc1(s% opacity, n)
      call realloc1(s% RSP_w, n); call realloc1(s% v, n); call realloc1(s% Hp_face, n)
      call realloc1(s% Y_face, n); call realloc1(s% PII, n); call realloc1(s% Pvsc, n)
      call realloc1(s% Ptrb, n); call realloc1(s% Chi, n); call realloc1(s% Eq, n)
      call realloc1(s% SOURCE, n); call realloc1(s% DAMP, n); call realloc1(s% DAMPR, n)
      call realloc1(s% COUPL, n); call realloc1(s% Lt, n); call realloc1(s% Lc, n)
      call realloc1(s% Fr, n); call realloc1(s% csound, n); call realloc1(s% egas, n)
      call realloc1(s% r_start, n); call realloc1(s% v_start, n)
      call realloc1(s% Chi_start, n); call realloc1(s% T_start, n)
      call realloc1(s% Pgas_start, n); call realloc1(s% Prad_start, n)
      call realloc1(s% Pvsc_start, n); call realloc1(s% Vol_start, n)
      call realloc1(s% csound_start, n); call realloc1(s% opacity_start, n)
      call realloc1(s% egas_start, n); call realloc1(s% erad_start, n)
      call realloc1(s% RSP_w_start, n); call realloc1(s% Ptrb_start, n)
      call realloc1(s% Fr_start, n); call realloc1(s% Lc_start, n)
      call realloc1(s% Lt_start, n); call realloc1(s% COUPL_start, n)
   end subroutine alloc_kernel_star_arrays

   ! Emit the derived module constants set by init_def / init_allocate /
   ! turn_{on,off}_time_weighting.
   subroutine emit_derived(cid)
      character(len=*), intent(in) :: cid
      call emit_real(cid, 'out', 'P4', P4)
      call emit_real(cid, 'out', 'P43', P43)
      call emit_real(cid, 'out', 'G', G)
      call emit_real(cid, 'out', 'SIG', SIG)
      call emit_real(cid, 'out', 'SUNL', SUNL)
      call emit_real(cid, 'out', 'SUNM', SUNM)
      call emit_real(cid, 'out', 'SUNR', SUNR)
      call emit_real(cid, 'out', 'CL', CL)
      call emit_real(cid, 'out', 'ALFA', ALFA)
      call emit_real(cid, 'out', 'ALFAP', ALFAP)
      call emit_real(cid, 'out', 'ALFAM', ALFAM)
      call emit_real(cid, 'out', 'ALFAT', ALFAT)
      call emit_real(cid, 'out', 'ALFAS', ALFAS)
      call emit_real(cid, 'out', 'ALFAC', ALFAC)
      call emit_real(cid, 'out', 'CEDE', CEDE)
      call emit_real(cid, 'out', 'GAMMAR', GAMMAR)
      call emit_real(cid, 'out', 'CQ', CQ)
      call emit_real(cid, 'out', 'ZSH', ZSH)
      call emit_real(cid, 'out', 'EFL0', EFL0)
      call emit_real(cid, 'out', 'kapE_factor', kapE_factor)
      call emit_real(cid, 'out', 'kapP_factor', kapP_factor)
      call emit_real(cid, 'out', 'THETA', THETA)
      call emit_real(cid, 'out', 'THETA1', THETA1)
      call emit_real(cid, 'out', 'THETAT', THETAT)
      call emit_real(cid, 'out', 'THETAT1', THETAT1)
      call emit_real(cid, 'out', 'THETAQ', THETAQ)
      call emit_real(cid, 'out', 'THETAQ1', THETAQ1)
      call emit_real(cid, 'out', 'THETAE', THETAE)
      call emit_real(cid, 'out', 'THETAE1', THETAE1)
      call emit_real(cid, 'out', 'THETAU', THETAU)
      call emit_real(cid, 'out', 'THETAU1', THETAU1)
      call emit_real(cid, 'out', 'WTR', WTR)
      call emit_real(cid, 'out', 'WTR1', WTR1)
      call emit_real(cid, 'out', 'WTC', WTC)
      call emit_real(cid, 'out', 'WTC1', WTC1)
      call emit_real(cid, 'out', 'WTT', WTT)
      call emit_real(cid, 'out', 'WTT1', WTT1)
      call emit_real(cid, 'out', 'GAM', GAM)
      call emit_real(cid, 'out', 'GAM1', GAM1)
      call emit_int(cid, 'out', 'NZN', NZN)
      call emit_int(cid, 'out', 'IBOTOM', IBOTOM)
   end subroutine emit_derived

   ! One synthetic RSP envelope (`nzn_val` cells) driven through the per-zone
   ! kernels in eval_vars order, then calc_Lt/calc_Lc/T_form_of_calc_Fr/calc_Fr
   ! on every face i = 0..NZN, then save_start_vars.
   !
   ! cfg: 1 alfa, 2 alfap, 3 alfam, 4 alfat, 5 alfas, 6 alfac, 7 alfad,
   !      8 gammar, 9 cq, 10 zsh, 11 efl0, 12 nz_div_IBOTOM, 13 theta,
   !      14 thetat, 15 thetaq, 16 thetae, 17 thetau, 18 wtr, 19 wtc, 20 wtt,
   !      21 gam, 22 dt, 23 velocity scale, 24 L_center
   subroutine run_kernel_case(cid, nzn_val, cfg, use_set_f_edd, hydro_only, &
         time_weighting_off, low_w_k)
      character(len=*), intent(in) :: cid
      integer, intent(in) :: nzn_val, low_w_k
      real(dp), intent(in) :: cfg(NCFG)
      logical, intent(in) :: use_set_f_edd, hydro_only, time_weighting_off
      character(len=16), parameter :: cfg_names(NCFG) = [character(len=16) :: &
         'RSP_alfa', 'RSP_alfap', 'RSP_alfam', 'RSP_alfat', 'RSP_alfas', &
         'RSP_alfac', 'RSP_alfad', 'RSP_gammar', 'RSP_cq', 'RSP_zsh', &
         'RSP_efl0', 'RSP_nz_div_IBOT', 'RSP_theta', 'RSP_thetat', 'RSP_thetaq', &
         'RSP_thetae', 'RSP_thetau', 'RSP_wtr', 'RSP_wtc', 'RSP_wtt', 'RSP_gam', &
         'dt', 'v_scale', 'L_center']
      integer :: ii, kk, jj, ier
      real(dp) :: fkk, sgn
      real(dp) :: Lx(13), Frx(10), Ftx(7)

      do jj = 1, NCFG
         call emit_real(cid, 'in', cfg_names(jj), cfg(jj))
      end do
      call emit_int(cid, 'in', 'nzn', nzn_val)
      call emit_int(cid, 'in', 'use_set_f_edd', merge(1, 0, use_set_f_edd))
      call emit_int(cid, 'in', 'hydro_only', merge(1, 0, hydro_only))
      call emit_int(cid, 'in', 'time_weighting_off', merge(1, 0, time_weighting_off))

      s% RSP_alfa = cfg(1)
      s% RSP_alfap = cfg(2)
      s% RSP_alfam = cfg(3)
      s% RSP_alfat = cfg(4)
      s% RSP_alfas = cfg(5)
      s% RSP_alfac = cfg(6)
      s% RSP_alfad = cfg(7)
      s% RSP_gammar = cfg(8)
      s% RSP_cq = cfg(9)
      s% RSP_zsh = cfg(10)
      s% RSP_efl0 = cfg(11)
      s% RSP_nz_div_IBOTOM = cfg(12)
      s% RSP_theta = cfg(13)
      s% RSP_thetat = cfg(14)
      s% RSP_thetaq = cfg(15)
      s% RSP_thetae = cfg(16)
      s% RSP_thetau = cfg(17)
      s% RSP_wtr = cfg(18)
      s% RSP_wtc = cfg(19)
      s% RSP_wtt = cfg(20)
      s% RSP_gam = cfg(21)
      s% dt = cfg(22)
      s% L_center = cfg(24)
      s% RSP_hydro_only = hydro_only

      call alloc_kernel_star_arrays(nzn_val)
      call init_def(s)
      if (time_weighting_off) call turn_off_time_weighting(s)
      call init_allocate(s, nzn_val)
      call emit_derived(cid)

      ! Zero every RSP work array, including the ghost cell NZN+1.
      dVol_dr_00 = 0d0; dVol_dr_in = 0d0
      d_Pg_dVol = 0d0; d_Pg_dT = 0d0; d_Pg_dr_00 = 0d0; d_Pg_dr_in = 0d0
      d_Pr_dVol = 0d0; d_Pr_der = 0d0; d_Pr_dr_00 = 0d0; d_Pr_dr_in = 0d0
      dK_dVol = 0d0; dK_dT = 0d0; dK_dr_00 = 0d0; dK_dr_in = 0d0
      dQQ_dVol = 0d0; dQQ_dT = 0d0; dQQ_dr_00 = 0d0; dQQ_dr_in = 0d0
      dCp_dVol = 0d0; dCp_dT = 0d0; dCp_dr_00 = 0d0; dCp_dr_in = 0d0

      s% r_center = 1.0d11
      s% v_center = 0.3d0*cfg(23)
      call emit_real(cid, 'in', 'r_center', s% r_center)
      call emit_real(cid, 'in', 'v_center', s% v_center)
      do kk = 1, nzn_val
         fkk = real(kk, dp)
         sgn = merge(1d0, -1d0, mod(kk, 2) == 0)
         s% r(kk) = 5.0d11 - 4.0d10*(fkk - 1d0) + 1.2345678901234d7*fkk
         s% m(kk) = 2.0d33 - 1.0d30*(fkk - 1d0)
         s% cgrav(kk) = standard_cgrav
         s% dm(kk) = 2.0d29*(1d0 + 0.05d0*fkk)
         s% dm_bar(kk) = 2.1d29*(1d0 + 0.045d0*fkk)
         s% T(kk) = 6.5d3*(1d0 + 1.13d0*fkk)
         s% lnT(kk) = log(s% T(kk))
         s% Pgas(kk) = 1.0d4*(0.73d0 + 0.29d0*fkk)
         s% erad(kk) = 3.0d10*(1d0 + 0.21d0*fkk)
         s% f_Edd(kk) = 0.35d0 + 0.01d0*fkk
         s% Cp(kk) = 2.1d8*(1d0 + 0.07d0*fkk)
         s% QQ(kk) = (1d0/s% T(kk))*(1d0 + 0.03d0*fkk)
         s% opacity(kk) = 0.4d0*(1d0 + 0.37d0*fkk + 0.05d0*fkk*fkk)
         s% RSP_w(kk) = 2.5d5*(1d0 + 0.19d0*fkk)
         if (kk == low_w_k) s% RSP_w(kk) = cfg(11)*0.5d-8
         s% v(kk) = cfg(23)*sgn*(1d0 + 0.1d0*fkk)
         s% r_start(kk) = s% r(kk)*(1d0 - 1.0d-4*fkk)
         s% v_start(kk) = 0.9d0*s% v(kk) + 1.0d3*fkk
         s% Chi_start(kk) = 1.0d25*(1d0 + 0.1d0*fkk)
         s% csound(kk) = 1.0d6*(1d0 + 0.02d0*fkk)
         s% egas(kk) = 1.0d13*(1d0 + 0.04d0*fkk)
         s% Fr(kk) = 1.0d9*(1d0 + 0.08d0*fkk)
         call emit_real(cid, 'in', fk('r', kk), s% r(kk))
         call emit_real(cid, 'in', fk('m', kk), s% m(kk))
         call emit_real(cid, 'in', fk('cgrav', kk), s% cgrav(kk))
         call emit_real(cid, 'in', fk('dm', kk), s% dm(kk))
         call emit_real(cid, 'in', fk('dm_bar', kk), s% dm_bar(kk))
         call emit_real(cid, 'in', fk('T', kk), s% T(kk))
         call emit_real(cid, 'in', fk('lnT', kk), s% lnT(kk))
         call emit_real(cid, 'in', fk('Pgas', kk), s% Pgas(kk))
         call emit_real(cid, 'in', fk('erad', kk), s% erad(kk))
         call emit_real(cid, 'in', fk('f_Edd', kk), s% f_Edd(kk))
         call emit_real(cid, 'in', fk('Cp', kk), s% Cp(kk))
         call emit_real(cid, 'in', fk('QQ', kk), s% QQ(kk))
         call emit_real(cid, 'in', fk('opacity', kk), s% opacity(kk))
         call emit_real(cid, 'in', fk('RSP_w', kk), s% RSP_w(kk))
         call emit_real(cid, 'in', fk('v', kk), s% v(kk))
         call emit_real(cid, 'in', fk('r_start', kk), s% r_start(kk))
         call emit_real(cid, 'in', fk('v_start', kk), s% v_start(kk))
         call emit_real(cid, 'in', fk('Chi_start', kk), s% Chi_start(kk))
         call emit_real(cid, 'in', fk('csound', kk), s% csound(kk))
         call emit_real(cid, 'in', fk('egas', kk), s% egas(kk))
         call emit_real(cid, 'in', fk('Fr', kk), s% Fr(kk))
      end do

      ! do1_specific_volume (quad-precision shell volume) defines Vol(k).
      do ii = 1, nzn_val
         call do1_specific_volume(s, ii)
      end do
      do ii = 1, nzn_val
         kk = nzn_val + 1 - ii
         call emit_real(cid, 'out', fk('Vol', kk), s% Vol(kk))
         call emit_real(cid, 'out', fi('dVol_dr_00', ii), dVol_dr_00(ii))
         call emit_real(cid, 'out', fi('dVol_dr_in', ii), dVol_dr_in(ii))
      end do

      ! Synthetic EOS / opacity partials (stand-ins for do1_eos_and_kap).
      do ii = 1, nzn_val
         kk = nzn_val + 1 - ii
         d_Pg_dVol(ii) = -1.25d0*s% Pgas(kk)/s% Vol(kk)
         d_Pg_dT(ii) = 1.15d0*s% Pgas(kk)/s% T(kk)
         d_Pg_dr_00(ii) = d_Pg_dVol(ii)*dVol_dr_00(ii)
         d_Pg_dr_in(ii) = d_Pg_dVol(ii)*dVol_dr_in(ii)
         dCp_dVol(ii) = 0.05d0*s% Cp(kk)/s% Vol(kk)
         dCp_dT(ii) = 0.11d0*s% Cp(kk)/s% T(kk)
         dCp_dr_00(ii) = dCp_dVol(ii)*dVol_dr_00(ii)
         dCp_dr_in(ii) = dCp_dVol(ii)*dVol_dr_in(ii)
         dQQ_dVol(ii) = 0.03d0*s% QQ(kk)/s% Vol(kk)
         dQQ_dT(ii) = -0.95d0*s% QQ(kk)/s% T(kk)
         dQQ_dr_00(ii) = dQQ_dVol(ii)*dVol_dr_00(ii)
         dQQ_dr_in(ii) = dQQ_dVol(ii)*dVol_dr_in(ii)
         dK_dVol(ii) = 0.2d0*s% opacity(kk)/s% Vol(kk)
         dK_dT(ii) = -2.5d0*s% opacity(kk)/s% T(kk)
         dK_dr_00(ii) = dK_dVol(ii)*dVol_dr_00(ii)
         dK_dr_in(ii) = dK_dVol(ii)*dVol_dr_in(ii)
         call emit_real(cid, 'in', fi('d_Pg_dVol', ii), d_Pg_dVol(ii))
         call emit_real(cid, 'in', fi('d_Pg_dT', ii), d_Pg_dT(ii))
         call emit_real(cid, 'in', fi('d_Pg_dr_00', ii), d_Pg_dr_00(ii))
         call emit_real(cid, 'in', fi('d_Pg_dr_in', ii), d_Pg_dr_in(ii))
         call emit_real(cid, 'in', fi('dCp_dVol', ii), dCp_dVol(ii))
         call emit_real(cid, 'in', fi('dCp_dT', ii), dCp_dT(ii))
         call emit_real(cid, 'in', fi('dCp_dr_00', ii), dCp_dr_00(ii))
         call emit_real(cid, 'in', fi('dCp_dr_in', ii), dCp_dr_in(ii))
         call emit_real(cid, 'in', fi('dQQ_dVol', ii), dQQ_dVol(ii))
         call emit_real(cid, 'in', fi('dQQ_dT', ii), dQQ_dT(ii))
         call emit_real(cid, 'in', fi('dQQ_dr_00', ii), dQQ_dr_00(ii))
         call emit_real(cid, 'in', fi('dQQ_dr_in', ii), dQQ_dr_in(ii))
         call emit_real(cid, 'in', fi('dK_dVol', ii), dK_dVol(ii))
         call emit_real(cid, 'in', fi('dK_dT', ii), dK_dT(ii))
         call emit_real(cid, 'in', fi('dK_dr_00', ii), dK_dr_00(ii))
         call emit_real(cid, 'in', fi('dK_dr_in', ii), dK_dr_in(ii))
      end do

      if (use_set_f_edd) then
         call set_f_Edd(s, ier)
         call emit_int(cid, 'out', 'set_f_Edd_ierr', ier)
         call emit_real(cid, 'out', 'g_Edd', s% g_Edd)
         do kk = 1, nzn_val
            call emit_real(cid, 'out', fk('f_Edd', kk), s% f_Edd(kk))
         end do
      else
         s% g_Edd = 0.43d0
         call emit_real(cid, 'in', 'g_Edd', s% g_Edd)
      end if

      do ii = 1, nzn_val
         call calc_Prad(s, ii)
      end do
      do ii = 1, nzn_val
         call calc_Hp_face(s, ii)
         call calc_Y_face(s, ii)
         call calc_PII_face(s, ii)
         call calc_Pvsc(s, ii)
      end do
      do ii = 1, nzn_val
         call calc_Pturb(s, ii)
         call calc_Chi(s, ii)
         call calc_Eq(s, ii)
         call calc_source_sink(s, ii)
      end do

      do ii = 1, nzn_val
         kk = nzn_val + 1 - ii
         call emit_real(cid, 'out', fk('Prad', kk), s% Prad(kk))
         call emit_real(cid, 'out', fi('d_Pr_der', ii), d_Pr_der(ii))
         call emit_real(cid, 'out', fi('d_Pr_dVol', ii), d_Pr_dVol(ii))
         call emit_real(cid, 'out', fi('d_Pr_dr_00', ii), d_Pr_dr_00(ii))
         call emit_real(cid, 'out', fi('d_Pr_dr_in', ii), d_Pr_dr_in(ii))

         call emit_real(cid, 'out', fk('Hp_face', kk), s% Hp_face(kk))
         call emit_real(cid, 'out', fi('dHp_dr_out', ii), dHp_dr_out(ii))
         call emit_real(cid, 'out', fi('dHp_dr_00', ii), dHp_dr_00(ii))
         call emit_real(cid, 'out', fi('dHp_dr_in', ii), dHp_dr_in(ii))
         call emit_real(cid, 'out', fi('dHp_dVol_00', ii), dHp_dVol_00(ii))
         call emit_real(cid, 'out', fi('dHp_dVol_out', ii), dHp_dVol_out(ii))
         call emit_real(cid, 'out', fi('dHp_dT_00', ii), dHp_dT_00(ii))
         call emit_real(cid, 'out', fi('dHp_dT_out', ii), dHp_dT_out(ii))
         call emit_real(cid, 'out', fi('dHp_der_00', ii), dHp_der_00(ii))
         call emit_real(cid, 'out', fi('dHp_der_out', ii), dHp_der_out(ii))

         call emit_real(cid, 'out', fk('Y_face', kk), s% Y_face(kk))
         call emit_real(cid, 'out', fi('dY_dr_in', ii), dY_dr_in(ii))
         call emit_real(cid, 'out', fi('dY_dr_00', ii), dY_dr_00(ii))
         call emit_real(cid, 'out', fi('dY_dr_out', ii), dY_dr_out(ii))
         call emit_real(cid, 'out', fi('dY_dVol_00', ii), dY_dVol_00(ii))
         call emit_real(cid, 'out', fi('dY_dVol_out', ii), dY_dVol_out(ii))
         call emit_real(cid, 'out', fi('dY_dT_00', ii), dY_dT_00(ii))
         call emit_real(cid, 'out', fi('dY_dT_out', ii), dY_dT_out(ii))
         call emit_real(cid, 'out', fi('dY_der_00', ii), dY_der_00(ii))
         call emit_real(cid, 'out', fi('dY_der_out', ii), dY_der_out(ii))

         call emit_real(cid, 'out', fk('PII', kk), s% PII(kk))
         call emit_real(cid, 'out', fi('dPII_dr_in', ii), dPII_dr_in(ii))
         call emit_real(cid, 'out', fi('dPII_dr_00', ii), dPII_dr_00(ii))
         call emit_real(cid, 'out', fi('dPII_dr_out', ii), dPII_dr_out(ii))
         call emit_real(cid, 'out', fi('dPII_dVol_00', ii), dPII_dVol_00(ii))
         call emit_real(cid, 'out', fi('dPII_dVol_out', ii), dPII_dVol_out(ii))
         call emit_real(cid, 'out', fi('dPII_dT_00', ii), dPII_dT_00(ii))
         call emit_real(cid, 'out', fi('dPII_dT_out', ii), dPII_dT_out(ii))
         call emit_real(cid, 'out', fi('dPII_der_00', ii), dPII_der_00(ii))
         call emit_real(cid, 'out', fi('dPII_der_out', ii), dPII_der_out(ii))

         call emit_real(cid, 'out', fk('Pvsc', kk), s% Pvsc(kk))
         call emit_real(cid, 'out', fi('d_Pvsc_dr_00', ii), d_Pvsc_dr_00(ii))
         call emit_real(cid, 'out', fi('d_Pvsc_dr_in', ii), d_Pvsc_dr_in(ii))
         call emit_real(cid, 'out', fi('d_Pvsc_dVol', ii), d_Pvsc_dVol(ii))
         call emit_real(cid, 'out', fi('d_Pvsc_dT', ii), d_Pvsc_dT(ii))
         call emit_real(cid, 'out', fi('d_Pvsc_der', ii), d_Pvsc_der(ii))

         call emit_real(cid, 'out', fk('Ptrb', kk), s% Ptrb(kk))
         call emit_real(cid, 'out', fi('dPtrb_dr_00', ii), dPtrb_dr_00(ii))
         call emit_real(cid, 'out', fi('dPtrb_dr_in', ii), dPtrb_dr_in(ii))
         call emit_real(cid, 'out', fi('dPtrb_dVol_00', ii), dPtrb_dVol_00(ii))
         call emit_real(cid, 'out', fi('dPtrb_dw_00', ii), dPtrb_dw_00(ii))

         call emit_real(cid, 'out', fk('Chi', kk), s% Chi(kk))
         call emit_real(cid, 'out', fi('dChi_dr_in2', ii), dChi_dr_in2(ii))
         call emit_real(cid, 'out', fi('dChi_dr_in', ii), dChi_dr_in(ii))
         call emit_real(cid, 'out', fi('dChi_dr_00', ii), dChi_dr_00(ii))
         call emit_real(cid, 'out', fi('dChi_dr_out', ii), dChi_dr_out(ii))
         call emit_real(cid, 'out', fi('dChi_dT_in', ii), dChi_dT_in(ii))
         call emit_real(cid, 'out', fi('dChi_dT_00', ii), dChi_dT_00(ii))
         call emit_real(cid, 'out', fi('dChi_dT_out', ii), dChi_dT_out(ii))
         call emit_real(cid, 'out', fi('dChi_der_in', ii), dChi_der_in(ii))
         call emit_real(cid, 'out', fi('dChi_der_00', ii), dChi_der_00(ii))
         call emit_real(cid, 'out', fi('dChi_der_out', ii), dChi_der_out(ii))
         call emit_real(cid, 'out', fi('dChi_dw_00', ii), dChi_dw_00(ii))
         if (ALFA /= 0d0 .and. ii > IBOTOM .and. ii < NZN) then
            ! dChi_dVol_* are only assigned on the active branch upstream.
            call emit_real(cid, 'out', fi('dChi_dVol_in', ii), dChi_dVol_in(ii))
            call emit_real(cid, 'out', fi('dChi_dVol_00', ii), dChi_dVol_00(ii))
            call emit_real(cid, 'out', fi('dChi_dVol_out', ii), dChi_dVol_out(ii))
         end if

         call emit_real(cid, 'out', fk('Eq', kk), s% Eq(kk))
         call emit_real(cid, 'out', fi('dEq_dr_out', ii), dEq_dr_out(ii))
         call emit_real(cid, 'out', fi('dEq_dr_00', ii), dEq_dr_00(ii))
         call emit_real(cid, 'out', fi('dEq_dr_in', ii), dEq_dr_in(ii))
         call emit_real(cid, 'out', fi('dEq_dr_in2', ii), dEq_dr_in2(ii))
         call emit_real(cid, 'out', fi('dEq_dVol_out', ii), dEq_dVol_out(ii))
         call emit_real(cid, 'out', fi('dEq_dVol_00', ii), dEq_dVol_00(ii))
         call emit_real(cid, 'out', fi('dEq_dVol_in', ii), dEq_dVol_in(ii))
         call emit_real(cid, 'out', fi('dEq_dT_out', ii), dEq_dT_out(ii))
         call emit_real(cid, 'out', fi('dEq_dT_00', ii), dEq_dT_00(ii))
         call emit_real(cid, 'out', fi('dEq_dT_in', ii), dEq_dT_in(ii))
         call emit_real(cid, 'out', fi('dEq_der_out', ii), dEq_der_out(ii))
         call emit_real(cid, 'out', fi('dEq_der_00', ii), dEq_der_00(ii))
         call emit_real(cid, 'out', fi('dEq_der_in', ii), dEq_der_in(ii))
         call emit_real(cid, 'out', fi('dEq_dw_00', ii), dEq_dw_00(ii))

         call emit_real(cid, 'out', fk('SOURCE', kk), s% SOURCE(kk))
         call emit_real(cid, 'out', fk('DAMP', kk), s% DAMP(kk))
         call emit_real(cid, 'out', fk('DAMPR', kk), s% DAMPR(kk))
         call emit_real(cid, 'out', fk('COUPL', kk), s% COUPL(kk))
         if (ALFA /= 0d0 .and. ii > IBOTOM .and. ii < NZN) then
            ! dC_* are only assigned on the active branch upstream.
            call emit_real(cid, 'out', fi('dC_dr_in2', ii), dC_dr_in2(ii))
            call emit_real(cid, 'out', fi('dC_dr_in', ii), dC_dr_in(ii))
            call emit_real(cid, 'out', fi('dC_dr_00', ii), dC_dr_00(ii))
            call emit_real(cid, 'out', fi('dC_dr_out', ii), dC_dr_out(ii))
            call emit_real(cid, 'out', fi('dC_dVol_in', ii), dC_dVol_in(ii))
            call emit_real(cid, 'out', fi('dC_dVol_00', ii), dC_dVol_00(ii))
            call emit_real(cid, 'out', fi('dC_dVol_out', ii), dC_dVol_out(ii))
            call emit_real(cid, 'out', fi('dC_dT_in', ii), dC_dT_in(ii))
            call emit_real(cid, 'out', fi('dC_dT_00', ii), dC_dT_00(ii))
            call emit_real(cid, 'out', fi('dC_dT_out', ii), dC_dT_out(ii))
            call emit_real(cid, 'out', fi('dC_der_in', ii), dC_der_in(ii))
            call emit_real(cid, 'out', fi('dC_der_00', ii), dC_der_00(ii))
            call emit_real(cid, 'out', fi('dC_der_out', ii), dC_der_out(ii))
            call emit_real(cid, 'out', fi('dC_dw_00', ii), dC_dw_00(ii))
         end if
      end do

      ! Face luminosities and radiative fluxes on every face i = 0..NZN.
      do ii = 0, nzn_val
         call calc_Lt(s, ii, Lx(1), Lx(2), Lx(3), Lx(4), Lx(5), Lx(6), &
            Lx(7), Lx(8), Lx(9), Lx(10), Lx(11), Lx(12))
         call emit_real(cid, 'out', fi('Lt_00', ii), Lx(1))
         call emit_real(cid, 'out', fi('dLt_dr_00', ii), Lx(2))
         call emit_real(cid, 'out', fi('dLt_dr_in', ii), Lx(3))
         call emit_real(cid, 'out', fi('dLt_dr_out', ii), Lx(4))
         call emit_real(cid, 'out', fi('dLt_dVol_00', ii), Lx(5))
         call emit_real(cid, 'out', fi('dLt_dVol_out', ii), Lx(6))
         call emit_real(cid, 'out', fi('dLt_dT_00', ii), Lx(7))
         call emit_real(cid, 'out', fi('dLt_dT_out', ii), Lx(8))
         call emit_real(cid, 'out', fi('dLt_der_00', ii), Lx(9))
         call emit_real(cid, 'out', fi('dLt_der_out', ii), Lx(10))
         call emit_real(cid, 'out', fi('dLt_dw_00', ii), Lx(11))
         call emit_real(cid, 'out', fi('dLt_dw_out', ii), Lx(12))

         call calc_Lc(s, ii, Lx(1), Lx(2), Lx(3), Lx(4), Lx(5), Lx(6), &
            Lx(7), Lx(8), Lx(9), Lx(10), Lx(11), Lx(12))
         call emit_real(cid, 'out', fi('Lc_00', ii), Lx(1))
         call emit_real(cid, 'out', fi('dLc_dr_in', ii), Lx(2))
         call emit_real(cid, 'out', fi('dLc_dr_00', ii), Lx(3))
         call emit_real(cid, 'out', fi('dLc_dr_out', ii), Lx(4))
         call emit_real(cid, 'out', fi('dLc_dVol_00', ii), Lx(5))
         call emit_real(cid, 'out', fi('dLc_dVol_out', ii), Lx(6))
         call emit_real(cid, 'out', fi('dLc_dT_00', ii), Lx(7))
         call emit_real(cid, 'out', fi('dLc_dT_out', ii), Lx(8))
         call emit_real(cid, 'out', fi('dLc_der_00', ii), Lx(9))
         call emit_real(cid, 'out', fi('dLc_der_out', ii), Lx(10))
         call emit_real(cid, 'out', fi('dLc_dw_00', ii), Lx(11))
         call emit_real(cid, 'out', fi('dLc_dw_out', ii), Lx(12))

         ! dFr_dVol_00 (7th output) is left unassigned upstream on the i < 1,
         ! i == NZN, and early-return paths and is never read by callers.
         call T_form_of_calc_Fr(s, ii, Ftx(1), Ftx(2), Ftx(3), Ftx(4), &
            Ftx(5), Ftx(6), Ftx(7))
         call emit_real(cid, 'out', fi('TFr_00', ii), Ftx(1))
         call emit_real(cid, 'out', fi('TdFr_dr_out', ii), Ftx(2))
         call emit_real(cid, 'out', fi('TdFr_dr_in', ii), Ftx(3))
         call emit_real(cid, 'out', fi('TdFr_dr_00', ii), Ftx(4))
         call emit_real(cid, 'out', fi('TdFr_dT_out', ii), Ftx(5))
         call emit_real(cid, 'out', fi('TdFr_dT_00', ii), Ftx(6))

         call calc_Fr(s, ii, Frx(1), Frx(2), Frx(3), Frx(4), Frx(5), &
            Frx(6), Frx(7), Frx(8), Frx(9), Frx(10))
         call emit_real(cid, 'out', fi('Fr_00', ii), Frx(1))
         call emit_real(cid, 'out', fi('dFr_dr_out', ii), Frx(2))
         call emit_real(cid, 'out', fi('dFr_dr_00', ii), Frx(3))
         call emit_real(cid, 'out', fi('dFr_dr_in', ii), Frx(4))
         call emit_real(cid, 'out', fi('dFr_dVol_out', ii), Frx(5))
         call emit_real(cid, 'out', fi('dFr_dVol_00', ii), Frx(6))
         call emit_real(cid, 'out', fi('dFr_dT_out', ii), Frx(7))
         call emit_real(cid, 'out', fi('dFr_dT_00', ii), Frx(8))
         call emit_real(cid, 'out', fi('dFr_der_out', ii), Frx(9))
         call emit_real(cid, 'out', fi('dFr_der_00', ii), Frx(10))
      end do
      do kk = 1, nzn_val
         call emit_real(cid, 'out', fk('Lt', kk), s% Lt(kk))
         call emit_real(cid, 'out', fk('Lc', kk), s% Lc(kk))
      end do

      call save_start_vars(s)
      do kk = 1, nzn_val
         call emit_real(cid, 'out', fk('T_start', kk), s% T_start(kk))
         call emit_real(cid, 'out', fk('r_start', kk), s% r_start(kk))
         call emit_real(cid, 'out', fk('Pgas_start', kk), s% Pgas_start(kk))
         call emit_real(cid, 'out', fk('Prad_start', kk), s% Prad_start(kk))
         call emit_real(cid, 'out', fk('Pvsc_start', kk), s% Pvsc_start(kk))
         call emit_real(cid, 'out', fk('Vol_start', kk), s% Vol_start(kk))
         call emit_real(cid, 'out', fk('csound_start', kk), s% csound_start(kk))
         call emit_real(cid, 'out', fk('opacity_start', kk), s% opacity_start(kk))
         call emit_real(cid, 'out', fk('egas_start', kk), s% egas_start(kk))
         call emit_real(cid, 'out', fk('erad_start', kk), s% erad_start(kk))
         call emit_real(cid, 'out', fk('RSP_w_start', kk), s% RSP_w_start(kk))
         call emit_real(cid, 'out', fk('Ptrb_start', kk), s% Ptrb_start(kk))
         call emit_real(cid, 'out', fk('Chi_start', kk), s% Chi_start(kk))
         call emit_real(cid, 'out', fk('v_start', kk), s% v_start(kk))
         call emit_real(cid, 'out', fk('Fr_start', kk), s% Fr_start(kk))
         call emit_real(cid, 'out', fk('Lc_start', kk), s% Lc_start(kk))
         call emit_real(cid, 'out', fk('Lt_start', kk), s% Lt_start(kk))
         call emit_real(cid, 'out', fk('COUPL_start', kk), s% COUPL_start(kk))
      end do

      call init_free(s)
   end subroutine run_kernel_case

   subroutine emit_kernel_cases()
      real(dp) :: cfg(NCFG)
      ! Active turbulent convection, time-centred weights, IBOTOM = 2, a
      ! low-w cell (k = 4) for the calc_Lc w < EFL0*1d-8 branch, and set_f_Edd.
      cfg = [1.5d0, 1.0d0, 0.25d0, 0.01d0, 1.0d0, 1.0d0, 1.0d0, 0.0d0, &
         4.0d0, 0.1d0, 1.0d2, 4.0d0, 0.55d0, 0.6d0, 0.7d0, 0.65d0, 0.75d0, &
         0.45d0, 0.35d0, 0.25d0, 0.8d0, 3.7d4, 2.0d5, 3.9d35]
      call run_kernel_case('rk_active', 8, cfg, .true., .false., .false., 4)
      ! Radiative damping (GAMMAR /= 0), non-isotropic f_Edd, IBOTOM = 1,
      ! hydro-only inner flux, strong compression for artificial viscosity.
      cfg = [1.2d0, 0.7d0, 0.3d0, 0.02d0, 0.9d0, 1.1d0, 0.8d0, 1.0d0, &
         2.5d0, 0.05d0, 3.0d1, 8.0d0, 0.5d0, 0.5d0, 0.5d0, 0.5d0, 0.5d0, &
         0.5d0, 0.5d0, 0.5d0, 0.5d0, 1.3d4, 8.0d5, 1.0d34]
      call run_kernel_case('rk_dampr', 8, cfg, .false., .true., .false., 0)
      ! ALFA = 0 (EFL0 forced to 0, every turbulent branch zeroed) with
      ! turn_off_time_weighting and CQ = 0.
      cfg = [0.0d0, 1.0d0, 0.25d0, 0.01d0, 1.0d0, 1.0d0, 1.0d0, 0.5d0, &
         0.0d0, 0.1d0, 1.0d2, 4.0d0, 0.55d0, 0.6d0, 0.7d0, 0.65d0, 0.75d0, &
         0.45d0, 0.35d0, 0.25d0, 0.8d0, 2.0d4, 5.0d5, 2.0d35]
      call run_kernel_case('rk_alfa0', 7, cfg, .false., .false., .true., 0)
      ! ALFAT = 0 and ALFAP = 0 (Lt and Ptrb zero branches), ZSH large enough
      ! that most cells skip artificial viscosity, IBOTOM = 3.
      cfg = [1.8d0, 0.0d0, 0.4d0, 0.0d0, 1.3d0, 0.6d0, 1.4d0, 0.3d0, &
         1.0d0, 3.0d0, 5.0d2, 3.0d0, 0.6d0, 0.4d0, 0.8d0, 0.3d0, 0.9d0, &
         0.2d0, 0.7d0, 0.6d0, 0.1d0, 7.7d3, 3.0d5, 4.4d35]
      call run_kernel_case('rk_noturbflux', 9, cfg, .true., .false., .false., 0)
   end subroutine emit_kernel_cases

   subroutine run_psurf_case(cid, fixed, prad, psurf_ctrl, t1, psurf_atm)
      character(len=*), intent(in) :: cid
      logical, intent(in) :: fixed, prad
      real(dp), intent(in) :: psurf_ctrl, t1, psurf_atm
      real(dp) :: p_surf
      integer :: ier
      call realloc1(s% T, 1)
      s% nz = 1
      s% T(1) = t1
      s% RSP_fixed_Psurf = fixed
      s% RSP_use_atm_grey_with_kap_for_Psurf = .false.
      s% RSP_use_Prad_for_Psurf = prad
      s% RSP_Psurf = psurf_ctrl
      Psurf_from_atm = psurf_atm
      call emit_int(cid, 'in', 'RSP_fixed_Psurf', merge(1, 0, fixed))
      call emit_int(cid, 'in', 'RSP_use_Prad_for_Psurf', merge(1, 0, prad))
      call emit_real(cid, 'in', 'RSP_Psurf', psurf_ctrl)
      call emit_real(cid, 'in', fk('T', 1), t1)
      call emit_real(cid, 'in', 'Psurf_from_atm', psurf_atm)
      p_surf = get_Psurf(s, ier)
      call emit_int(cid, 'out', 'ierr', ier)
      call emit_real(cid, 'out', 'P_surf', p_surf)
   end subroutine run_psurf_case

   subroutine emit_psurf_cases()
      call run_psurf_case('ps_fixed', .true., .true., 5.0d2, 6.1d3, 1.2345d3)
      call run_psurf_case('ps_prad', .false., .true., 5.0d2, 6.1d3, 1.2345d3)
      call run_psurf_case('ps_prad_hot', .false., .true., -1.0d0, 4.7d4, 0d0)
      call run_psurf_case('ps_ctrl', .false., .false., 7.25d2, 6.1d3, 0d0)
      call run_psurf_case('ps_ctrl_zero', .false., .false., 0.0d0, 6.1d3, 0d0)
      call run_psurf_case('ps_none', .false., .false., -1.0d0, 6.1d3, 0d0)
   end subroutine emit_psurf_cases

   subroutine run_sort_case(cid, n, ra_in, rb_in)
      character(len=*), intent(in) :: cid
      integer, intent(in) :: n
      real(dp), intent(in) :: ra_in(n), rb_in(n)
      real(dp) :: ra(n), rb(n)
      integer :: isort(n), j
      ra = ra_in
      rb = rb_in
      call emit_int(cid, 'in', 'n', n)
      do j = 1, n
         call emit_real(cid, 'in', fi('RA', j), ra(j))
         call emit_real(cid, 'in', fi('RB', j), rb(j))
      end do
      call SORT(n, ra, rb, isort)
      do j = 1, n
         call emit_real(cid, 'out', fi('RA', j), ra(j))
         call emit_real(cid, 'out', fi('RB', j), rb(j))
         call emit_int(cid, 'out', fi('ISORT', j), isort(j))
      end do
   end subroutine run_sort_case

   subroutine emit_sort_cases()
      real(dp) :: a(12), b(12), nanv
      integer :: j
      nanv = hexd(int(Z'7FF8000000000000', int64))
      call run_sort_case('so_two', 2, [3.5d0, -1.25d0], [10d0, 20d0])
      call run_sort_case('so_two_sorted', 2, [-1.25d0, 3.5d0], [10d0, 20d0])
      call run_sort_case('so_three', 3, [2d0, 9d0, -4d0], [1d0, 2d0, 3d0])
      do j = 1, 12
         a(j) = real(mod(7*j, 13), dp) - 6.5d0
         b(j) = 100d0 + real(j, dp)
      end do
      call run_sort_case('so_perm12', 12, a, b)
      a = [1d0, -2d0, 1d0, 0d0, -0d0, 5d0, -2d0, 7d0, 1d0, 3d0, 3d0, -9d0]
      call run_sort_case('so_ties12', 12, a, b)
      a = [4d0, nanv, -1d0, 2d0, nanv, 8d0, 0.5d0, -3d0, 6d0, 1d0, 9d0, -7d0]
      call run_sort_case('so_nan12', 12, a, b)
      do j = 1, 12
         a(j) = -1.0d-3*real(j*j, dp)
      end do
      call run_sort_case('so_desc12', 12, a, b)
   end subroutine emit_sort_cases

   include 'pulse_utils_cases.inc'
   include 'step_eqns_cases.inc'
   include 'micro_cases.inc'
   include 'rsp2_cases.inc'
   include 'pulse_cases.inc'

end program gen_star_rsp_r2_oracles
