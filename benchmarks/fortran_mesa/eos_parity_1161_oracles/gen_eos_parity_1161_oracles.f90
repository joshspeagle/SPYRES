! SPDX-License-Identifier: GPL-3.0-or-later
! -----------------------------------------------------------------------------
! Program: gen_eos_parity_1161_oracles
!
! Generates `mesa_26_4_1_eos_parity_1161_oracles.tsv` directly from compiled
! upstream Fortran MESA release 26.4.1 (`libeos.a` and dependencies) for
! Issue #1161:
!   1. `eoscms_eval::include_radiation` `pow4(T) = ((T*T)*T)*T` vs `(t*t)*(t*t)`
!      at `T = 3.33e7` (+ multi-point comparison with/without radiation).
!   2. `eosdt_load_tables::Get_eosDT_Table_Filenames::setstr` (`format_xz_str`)
!      edge formatting on `[0.095, 0.09999]`, `[0.995, 0.99999]`, `< -0.005`, etc.
!   3. `eosdt_eval::{Get1_eosdt_for_X, Get1_eosdt_Results, Locate_logQ,
!      Locate_logT}`, `eoscms_eval::{locate_logT, locate_logRho}`, and
!      `eosdt_load_tables::Check_XEoS_Interpolation_Data`.
!   4. `eos_helm_eval::do_convert_helm_results` (`i_frac_HELM` untouched),
!      `ion_offset::compute_ion_offset` (`norm == 0` -> NaN),
!      `eosPT_eval::{eosPT_get, Get_eosPT_Results}` (`X/Z < tiny_fuzz`, `X > 1.0001`),
!      and `d_dxa` (2-channel `eos_lib` public API vs 26-channel internal).
!
! Optional CLI modes:
!   `gen_eos_parity_1161_oracles <out_tsv>`           (default: generate full TSV)
!   `gen_eos_parity_1161_oracles --probe <tag>`       (run a single edge/error probe)
! -----------------------------------------------------------------------------
program gen_eos_parity_1161_oracles
   use, intrinsic :: iso_fortran_env, only: int64, f90_compiler_version => compiler_version
   use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan, ieee_positive_inf, ieee_negative_inf
   use const_def, only: dp, arg_not_provided, crad, ln10
   use const_lib, only: const_init
   use math_lib, only: MATH_BACKEND, math_init, pow4, exp, exp10, log, log10
   use chem_def, only: num_chem_isos
   use chem_lib, only: chem_init, chem_shutdown, chem_get_iso_id, basic_composition_info
   use eos_def
   use eos_lib
   use eoscms_eval, only: eosCMS_X_Info, eosCMS_X_data, get_CMS_for_eosdt, &
      cms_locate_logT => locate_logT, cms_locate_logRho => locate_logRho
   use eosdt_load_tables, only: Get_eosDT_Table_Filenames, Load1_eosDT_Table
   use eosdt_eval, only: Get_eosDT_Results, get1_for_eosdt, Get1_eosdt_Results, &
      Get1_eosdt_for_X, Locate_logQ, Locate_logT
   use eos_helm_eval, only: get_helm_for_eosdt, do_convert_helm_results
   use eosPT_eval, only: Get_eosPT_Results
   use ion_offset, only: compute_ion_offset
   use eospc_eval, only: Get_PC_Results
   use skye, only: Get_Skye_EOS_Results
   use ideal, only: get_ideal_eos_results
   implicit none

   character(len=512) :: mesa_dir, out_path, sdk_ver, mesa_ver, fflags_str, arg1, arg2
   integer :: ierr, u, rc, nargs

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)

   nargs = command_argument_count()
   arg1 = ''
   arg2 = ''
   if (nargs >= 1) call get_command_argument(1, arg1)
   if (nargs >= 2) call get_command_argument(2, arg2)

   ierr = 0
   call const_init(mesa_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'
   call eos_init(' ', .true., ierr)
   if (ierr /= 0) stop 'eos_init failed'

   if (trim(arg1) == '--probe') then
      call run_probe(trim(arg2))
      call eos_shutdown()
      call chem_shutdown()
      stop 0
   end if

   if (len_trim(arg1) > 0) then
      out_path = arg1
   else
      out_path = 'mesa_26_4_1_eos_parity_1161_oracles.tsv'
   end if

   call read_ver(mesa_dir, mesa_ver)
   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'

   write(u, '(A)') '# SPYRES MESA 26.4.1 eos parity #1161 hex oracle table'
   write(u, '(A)') '# mesa_version: ' // trim(adjustl(mesa_ver))
   write(u, '(A)') '# mesa_git_tag: 26.4.1'
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(adjustl(sdk_ver))
   write(u, '(A)') '# math_backend: ' // trim(adjustl(MATH_BACKEND))
   write(u, '(A)') '# compiler: ' // trim(f90_compiler_version())
   write(u, '(A)') '# fflags: ' // trim(adjustl(fflags_str))
   write(u, '(A)') '# schema_num: NUM	case_id	role	field	part	raw_bits_hex	decimal'
   write(u, '(A)') '# schema_str: STR	case_id	field	input_hex	text'
   write(u, '(A)') '# schema_err: ERR	case_id	ierr_code	aux_int	aux_hex	detail'

   rc = 0
   call emit_item1_cms_radiation(u, rc)
   call emit_item2_format_xz_str(u, rc)
   call emit_item3_table_dt_guards(u, rc)
   call emit_item3_logfree_e_load_oracles(u, rc)
   call emit_item4_helm_ion_eospt(u, rc)
   call emit_item4_d_dxa_channels(u, rc)

   close(u)
   call eos_shutdown()
   call chem_shutdown()
   write(*, '(A,I0,A)') 'Wrote ', rc, ' eos_parity_1161_oracles rows.'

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

   subroutine emit_num(unit_no, rc, cid, role, fld, part, val)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      character(len=*), intent(in) :: cid, role, fld, part
      real(dp), intent(in) :: val
      character(len=20) :: hbuf
      character(len=40) :: dbuf
      write(hbuf, '(A,Z16.16)') '0x', transfer(val, 0_int64)
      write(dbuf, '(ES25.17E3)') val
      write(unit_no, '(A)') 'NUM' // char(9) // trim(cid) // char(9) // trim(role) // &
         char(9) // trim(fld) // char(9) // trim(part) // char(9) // trim(hbuf) // &
         char(9) // trim(adjustl(dbuf))
      rc = rc + 1
   end subroutine emit_num

   subroutine emit_str(unit_no, rc, cid, fld, val, txt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      character(len=*), intent(in) :: cid, fld, txt
      real(dp), intent(in) :: val
      character(len=20) :: hbuf
      write(hbuf, '(A,Z16.16)') '0x', transfer(val, 0_int64)
      write(unit_no, '(A)') 'STR' // char(9) // trim(cid) // char(9) // trim(fld) // &
         char(9) // trim(hbuf) // char(9) // trim(txt)
      rc = rc + 1
   end subroutine emit_str

   subroutine emit_err(unit_no, rc, cid, code, aux_i, aux_v, detail)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      character(len=*), intent(in) :: cid, detail
      integer, intent(in) :: code, aux_i
      real(dp), intent(in) :: aux_v
      character(len=20) :: hbuf
      character(len=64) :: line
      write(hbuf, '(A,Z16.16)') '0x', transfer(aux_v, 0_int64)
      write(line, '(I0,A,I0)') code, char(9), aux_i
      write(unit_no, '(A)') 'ERR' // char(9) // trim(cid) // char(9) // trim(line) // &
         char(9) // trim(hbuf) // char(9) // trim(detail)
      rc = rc + 1
   end subroutine emit_err

   subroutine setup_7sp(cid, niso)
      integer, pointer :: cid(:), niso(:)
      character(len=8), parameter :: names(7) = [ &
         'h1      ', 'he4     ', 'c12     ', 'n14     ', &
         'o16     ', 'ne20    ', 'mg24    ']
      integer :: k
      allocate(cid(7), niso(num_chem_isos))
      niso = 0
      do k = 1, 7
         cid(k) = chem_get_iso_id(names(k))
         if (cid(k) <= 0) stop '7sp isotope not found'
         niso(cid(k)) = k
      end do
   end subroutine setup_7sp

   subroutine setup_solar_xa(x_in, z_in, xa)
      real(dp), intent(in) :: x_in, z_in
      real(dp), intent(out) :: xa(7)
      real(dp), parameter :: zf_c = 0.173312_dp
      real(dp), parameter :: zf_n = 0.053177_dp
      real(dp), parameter :: zf_o = 0.482398_dp
      real(dp), parameter :: zf_ne = 0.098675_dp
      xa(1) = x_in
      xa(2) = 1.0_dp - x_in - z_in
      xa(3) = z_in * zf_c
      xa(4) = z_in * zf_n
      xa(5) = z_in * zf_o
      xa(6) = z_in * zf_ne
      xa(7) = z_in * (1.0_dp - zf_c - zf_n - zf_o - zf_ne)
   end subroutine setup_solar_xa

   subroutine emit_eos_26(unit_no, rc, cid, res, dlnd, dlnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      character(len=*), intent(in) :: cid
      real(dp), intent(in) :: res(num_eos_basic_results)
      real(dp), intent(in) :: dlnd(num_eos_basic_results), dlnt(num_eos_basic_results)
      integer :: k
      character(len=16) :: fld
      do k = 1, num_eos_basic_results
         write(fld, '(A,I0)') 'ch_', k
         call emit_num(unit_no, rc, cid, 'out', trim(fld), 'val', res(k))
         call emit_num(unit_no, rc, cid, 'out', trim(fld), 'dlnd', dlnd(k))
         call emit_num(unit_no, rc, cid, 'out', trim(fld), 'dlnt', dlnt(k))
      end do
   end subroutine emit_eos_26

   ! ---------------------------------------------------------------------------
   ! Item 1: `eoscms_eval::include_radiation` `pow4(T)` vs `(t*t)*(t*t)`
   ! ---------------------------------------------------------------------------
   subroutine emit_item1_cms_radiation(unit_no, rc)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      real(dp) :: t, t2, t4_pow4, t4_t2t2, prad_pow4, prad_t2t2
      real(dp) :: rho, log_rho, log_t, x_c, y_c, z_c, abar, zbar, z2bar, z53bar, ye, mc, sx
      real(dp) :: xa(7), res(num_eos_basic_results), dlnd(num_eos_basic_results), dlnt(num_eos_basic_results)
      real(dp) :: ddxa_26(num_eos_basic_results, 7)
      integer, pointer :: cid(:), niso(:)
      integer :: eh, ierr_loc
      logical :: skip
      type(EoS_General_Info), pointer :: rq

      t = 3.33d7
      t2 = t * t
      t4_pow4 = pow4(t)
      t4_t2t2 = t2 * t2
      prad_pow4 = (crad / 3.0_dp) * t4_pow4
      prad_t2t2 = (crad / 3.0_dp) * t4_t2t2
      call emit_num(unit_no, rc, 'item1_pow4_3p33e7', 'in', 'T', 'val', t)
      call emit_num(unit_no, rc, 'item1_pow4_3p33e7', 'out', 'pow4', 'val', t4_pow4)
      call emit_num(unit_no, rc, 'item1_pow4_3p33e7', 'out', 't2_t2', 'val', t4_t2t2)
      call emit_num(unit_no, rc, 'item1_pow4_3p33e7', 'out', 'prad_pow4', 'val', prad_pow4)
      call emit_num(unit_no, rc, 'item1_pow4_3p33e7', 'out', 'prad_t2t2', 'val', prad_t2t2)

      call setup_7sp(cid, niso)
      call setup_solar_xa(0.70_dp, 0.0_dp, xa)
      call basic_composition_info(7, cid, xa, x_c, y_c, z_c, abar, zbar, z2bar, z53bar, ye, mc, sx)

      eh = alloc_eos_handle(ierr_loc)
      if (ierr_loc /= 0) stop 'alloc_eos_handle failed item1'
      call eos_ptr(eh, rq, ierr_loc)
      if (ierr_loc /= 0) stop 'eos_ptr failed item1'
      rq% use_CMS = .true.
      rq% use_FreeEOS = .false.
      rq% use_OPAL_SCVH = .false.
      rq% use_PC = .false.
      rq% use_Skye = .false.

      rho = 10.0_dp
      log_rho = log10(rho)
      log_t = log10(t)

      rq% include_radiation = .false.
      call get_CMS_for_eosdt(eh, .false., z_c, x_c, abar, zbar, 7, cid, niso, xa, &
         rho, log_rho, t, log_t, 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)
      if (ierr_loc /= 0 .or. skip) stop 'get_CMS_for_eosdt norad failed'
      call emit_eos_26(unit_no, rc, 'item1_cms_norad_3p33e7_rho10', res, dlnd, dlnt)

      rq% include_radiation = .true.
      call get_CMS_for_eosdt(eh, .false., z_c, x_c, abar, zbar, 7, cid, niso, xa, &
         rho, log_rho, t, log_t, 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)
      if (ierr_loc /= 0 .or. skip) stop 'get_CMS_for_eosdt rad failed'
      call emit_eos_26(unit_no, rc, 'item1_cms_rad_3p33e7_rho10', res, dlnd, dlnt)

      ! Also pure H at rho = 1.0, T = 3.33e7
      xa = 0.0_dp
      xa(1) = 1.0_dp
      call basic_composition_info(7, cid, xa, x_c, y_c, z_c, abar, zbar, z2bar, z53bar, ye, mc, sx)
      rho = 1.0_dp
      log_rho = 0.0_dp
      rq% include_radiation = .false.
      call get_CMS_for_eosdt(eh, .false., z_c, x_c, abar, zbar, 7, cid, niso, xa, &
         rho, log_rho, t, log_t, 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)
      if (ierr_loc /= 0 .or. skip) stop 'get_CMS_for_eosdt pureH norad failed'
      call emit_eos_26(unit_no, rc, 'item1_cms_pureH_norad_3p33e7_rho1', res, dlnd, dlnt)

      rq% include_radiation = .true.
      call get_CMS_for_eosdt(eh, .false., z_c, x_c, abar, zbar, 7, cid, niso, xa, &
         rho, log_rho, t, log_t, 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)
      if (ierr_loc /= 0 .or. skip) stop 'get_CMS_for_eosdt pureH rad failed'
      call emit_eos_26(unit_no, rc, 'item1_cms_pureH_rad_3p33e7_rho1', res, dlnd, dlnt)

      call free_eos_handle(eh)
      deallocate(cid, niso)
   end subroutine emit_item1_cms_radiation

   ! ---------------------------------------------------------------------------
   ! Item 2: `eosdt_load_tables::Get_eosDT_Table_Filenames::setstr`
   ! ---------------------------------------------------------------------------
   subroutine emit_item2_format_xz_str(unit_no, rc)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      real(dp), parameter :: vals(16) = [ &
         0.0_dp, 0.02_dp, 0.0949_dp, 0.095_dp, 0.09999_dp, 0.10_dp, &
         0.50_dp, 0.9949_dp, 0.995_dp, 0.99999_dp, 1.0_dp, 1.0001_dp, &
         -0.0049_dp, -0.005_dp, -0.0050001_dp, -0.01_dp ]
      type(DT_xz_Info), target :: xz
      type(DT_xz_Info), pointer :: xz_p
      type(EoS_General_Info), pointer :: rq
      integer :: eh, ierr_loc, i, p1, p2
      character(len=256) :: fname, cname, tcname, z_extracted

      eh = alloc_eos_handle(ierr_loc)
      call eos_ptr(eh, rq, ierr_loc)
      xz_p => xz
      xz% nZs = 1
      xz% nXs_for_Z(1) = 1
      xz% Xs_for_Z(1, 1) = 0.0_dp

      do i = 1, 16
         xz% Zs(1) = vals(i)
         call Get_eosDT_Table_Filenames(rq, eosdt_OPAL_SCVH, xz_p, 1, 1, &
            'MESA', fname, cname, tcname)
         p1 = index(fname, 'mesa-eosDT_')
         if (p1 > 0) then
            p1 = p1 + len('mesa-eosDT_')
            p2 = index(fname(p1:), 'z')
            if (p2 > 0) then
               z_extracted = fname(p1 : p1 + p2 - 2)
            else
               z_extracted = 'PARSE_ERR'
            end if
         else
            z_extracted = 'PREFIX_ERR'
         end if
         call emit_str(unit_no, rc, 'item2_setstr', 'z_str', vals(i), trim(z_extracted))
      end do
      call free_eos_handle(eh)
   end subroutine emit_item2_format_xz_str

   ! ---------------------------------------------------------------------------
   ! Item 3: `Locate_logQ`, `Locate_logT`, CMS `locate_*`, `Get1_eosdt_*`
   ! ---------------------------------------------------------------------------
   subroutine emit_item3_table_dt_guards(unit_no, rc)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      integer :: eh, ierr_loc, iQ, iT, iRho
      type(EoS_General_Info), pointer :: rq
      type(EosDT_XZ_Info), pointer :: ep
      type(eosCMS_X_Info), pointer :: c_cms
      real(dp) :: logQ0, logQ1, logT0, logT1, logRho0, logRho1, x_in
      real(dp) :: nan_v, pinf_v, ninf_v
      real(dp) :: xa(7), res(num_eos_basic_results), dlnd(num_eos_basic_results), dlnt(num_eos_basic_results)
      real(dp) :: ddxa_26(num_eos_basic_results, 7)
      integer, pointer :: cid(:), niso(:)
      logical :: skip

      nan_v = ieee_value(0.0_dp, ieee_quiet_nan)
      pinf_v = ieee_value(0.0_dp, ieee_positive_inf)
      ninf_v = ieee_value(0.0_dp, ieee_negative_inf)

      call setup_7sp(cid, niso)
      ! Load (X=0, Z=0) pure-He composition so FreeEOS_XZ_data(1, 1) and eosCMS_X_data(1) are loaded
      xa = 0.0_dp
      xa(2) = 1.0_dp

      eh = alloc_eos_handle(ierr_loc)
      call eos_ptr(eh, rq, ierr_loc)

      ! Trigger FreeEOS / OPAL_SCVH / CMS table initialization via safe interior calls
      call eosDT_get_component(eh, i_eos_OPAL_SCVH, 7, cid, niso, xa, &
         1.0d-2, -2.0_dp, 1.0d5, 5.0_dp, res, dlnd, dlnt, ddxa_26(1:2, 1:7), ierr_loc)
      if (ierr_loc /= 0) stop 'init OPAL_SCVH failed'
      call eosDT_get_component(eh, i_eos_FreeEOS, 7, cid, niso, xa, &
         1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, res, dlnd, dlnt, ddxa_26(1:2, 1:7), ierr_loc)
      if (ierr_loc /= 0) stop 'init FreeEOS failed'
      rq% use_CMS = .true.
      call get_CMS_for_eosdt(eh, .false., 0.0_dp, 0.0_dp, 4.0_dp, 2.0_dp, 7, cid, niso, xa, &
         10.0_dp, 1.0_dp, 3.33d7, log10(3.33d7), 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)

      ep => FreeEOS_XZ_data(1, 1)
      c_cms => eosCMS_X_data(1)

      ierr_loc = 0; x_in = 0.0_dp
      call Locate_logQ(rq, ep, x_in, iQ, logQ0, logQ1, ierr_loc)
      call emit_err(unit_no, rc, 'item3_locate_logQ_0', ierr_loc, iQ, logQ0, 'nominal')

      ierr_loc = 0; x_in = 1.0d19
      call Locate_logQ(rq, ep, x_in, iQ, logQ0, logQ1, ierr_loc)
      call emit_err(unit_no, rc, 'item3_locate_logQ_1e19', ierr_loc, iQ, logQ0, '1e19')

      ierr_loc = 0; x_in = -1.0d19
      call Locate_logQ(rq, ep, x_in, iQ, logQ0, logQ1, ierr_loc)
      call emit_err(unit_no, rc, 'item3_locate_logQ_neg1e19', ierr_loc, iQ, logQ0, '-1e19')

      ierr_loc = 0; x_in = pinf_v
      call Locate_logQ(rq, ep, x_in, iQ, logQ0, logQ1, ierr_loc)
      call emit_err(unit_no, rc, 'item3_locate_logQ_pinf', ierr_loc, iQ, logQ0, '+Inf')

      ierr_loc = 0; x_in = ninf_v
      call Locate_logQ(rq, ep, x_in, iQ, logQ0, logQ1, ierr_loc)
      call emit_err(unit_no, rc, 'item3_locate_logQ_ninf', ierr_loc, iQ, logQ0, '-Inf')

      ierr_loc = 0; x_in = nan_v
      call Locate_logQ(rq, ep, x_in, iQ, logQ0, logQ1, ierr_loc)
      call emit_err(unit_no, rc, 'item3_locate_logQ_nan', ierr_loc, iQ, logQ0, 'NaN')

      ierr_loc = 0; x_in = 5.0_dp
      call Locate_logT(rq, ep, x_in, iT, logT0, logT1, ierr_loc)
      call emit_err(unit_no, rc, 'item3_locate_logT_5', ierr_loc, iT, logT0, 'nominal')

      ierr_loc = 0; x_in = 1.0d19
      call Locate_logT(rq, ep, x_in, iT, logT0, logT1, ierr_loc)
      call emit_err(unit_no, rc, 'item3_locate_logT_1e19', ierr_loc, iT, logT0, '1e19')

      ierr_loc = 0; x_in = pinf_v
      call Locate_logT(rq, ep, x_in, iT, logT0, logT1, ierr_loc)
      call emit_err(unit_no, rc, 'item3_locate_logT_pinf', ierr_loc, iT, logT0, '+Inf')

      ierr_loc = 0; x_in = nan_v
      call Locate_logT(rq, ep, x_in, iT, logT0, logT1, ierr_loc)
      call emit_err(unit_no, rc, 'item3_locate_logT_nan', ierr_loc, iT, logT0, 'NaN')

      ! CMS locate_logT / locate_logRho with extreme values
      x_in = 5.0_dp
      call cms_locate_logT(c_cms, x_in, iT, logT0, logT1)
      call emit_err(unit_no, rc, 'item3_cms_locate_logT_5', 0, iT, logT0, 'nominal')
      x_in = 1.0d19
      call cms_locate_logT(c_cms, x_in, iT, logT0, logT1)
      call emit_err(unit_no, rc, 'item3_cms_locate_logT_1e19', 0, iT, logT0, '1e19')
      x_in = pinf_v
      call cms_locate_logT(c_cms, x_in, iT, logT0, logT1)
      call emit_err(unit_no, rc, 'item3_cms_locate_logT_pinf', 0, iT, logT0, '+Inf')
      x_in = nan_v
      call cms_locate_logT(c_cms, x_in, iT, logT0, logT1)
      call emit_err(unit_no, rc, 'item3_cms_locate_logT_nan', 0, iT, logT0, 'NaN')

      x_in = 0.0_dp
      call cms_locate_logRho(c_cms, x_in, iRho, logRho0, logRho1)
      call emit_err(unit_no, rc, 'item3_cms_locate_logRho_0', 0, iRho, logRho0, 'nominal')
      x_in = 1.0d19
      call cms_locate_logRho(c_cms, x_in, iRho, logRho0, logRho1)
      call emit_err(unit_no, rc, 'item3_cms_locate_logRho_1e19', 0, iRho, logRho0, '1e19')
      x_in = pinf_v
      call cms_locate_logRho(c_cms, x_in, iRho, logRho0, logRho1)
      call emit_err(unit_no, rc, 'item3_cms_locate_logRho_pinf', 0, iRho, logRho0, '+Inf')
      x_in = nan_v
      call cms_locate_logRho(c_cms, x_in, iRho, logRho0, logRho1)
      call emit_err(unit_no, rc, 'item3_cms_locate_logRho_nan', 0, iRho, logRho0, 'NaN')

      call free_eos_handle(eh)
      deallocate(cid, niso)
   end subroutine emit_item3_table_dt_guards

   ! ---------------------------------------------------------------------------
   ! Item 3b (`logfree_e` max(-4d0, x) maxsd parity + Check_XEoS post-fit zeroing)
   ! ---------------------------------------------------------------------------
   subroutine emit_item3_logfree_e_load_oracles(unit_no, rc)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      integer :: eh, ierr_loc, icase, iu, iqu, iq, jt, k, m
      type(EoS_General_Info), pointer :: rq
      type(DT_xz_Info), target :: xz_bad
      type(DT_xz_Info), pointer :: xz_p
      type(EosDT_XZ_Info), target :: ep_synth
      type(EosDT_XZ_Info), pointer :: ep_p
      real(dp), pointer :: tbl(:,:,:,:)
      real(dp) :: lq, lt, fe_val
      character(len=8) :: toks(5)
      character(len=16) :: tags(5)
      character(len=256) :: tmp_data, tmp_c1, tmp_c2
      character(len=64) :: cid_name, fld_name

      toks = [character(len=8) :: 'NaN', '-Inf', 'Inf', '-0.0', '0.0']
      tags = [character(len=16) :: 'nan', 'ninf', 'pinf', 'nzero', 'pzero']

      eh = alloc_eos_handle(ierr_loc)
      call eos_ptr(eh, rq, ierr_loc)
      if (ierr_loc /= 0) stop 'emit_item3_logfree_e_load_oracles eos_ptr failed'

      xz_bad = eosDT_XZ_struct
      xz_bad% Zs(1) = 0.0_dp
      xz_bad% Xs_for_Z(1, 1) = 0.0_dp
      xz_p => xz_bad

      tmp_data = 'build/synth_logfree_e.data'
      tmp_c1 = 'build/synth_logfree_e_1.bin'
      tmp_c2 = 'build/synth_logfree_e_2.bin'

      do icase = 1, 5
         ep_synth% num_logTs = 0
         ep_synth% num_logQs = 0
         nullify(ep_synth% tbl1, ep_synth% logQs, ep_synth% logTs)
         ep_p => ep_synth

         open(newunit=iu, file=trim(tmp_data), status='replace', action='write')
         write(iu, '(A)') '   version   X   Z   num_logTs   logT_min   logT_max   del_logT   num_logQs   logQ_min   logQ_max   del_logQ'
         write(iu, '(A)') '   51   0.0000   0.0000   5   3.0000   7.0000   1.0000   5   -4.0000   0.0000   1.0000'
         do iq = 1, 5
            lq = -4.0_dp + real(iq - 1, dp)
            if (iq > 1) write(iu, '(A)') ''
            write(iu, '(A)') ''
            write(iu, '(A)') '       logQ = logRho - 2*logT + 12'
            write(iu, '(F15.6)') lq
            write(iu, '(A)') ''
            write(iu, '(A)') 'logT logPgas logE logS chiRho chiT Cp Cv dE_dRho dS_dT dS_dRho mu log_free_e gamma1 gamma3 grad_ad eta'
            do jt = 1, 5
               lt = 3.0_dp + real(jt - 1, dp)
               write(iu, '(F6.2)', advance='no') lt
               do k = 1, 16
                  if (k == 12) then
                     if (iq == 2 .and. jt == 3) then
                        write(iu, '(1X,A)', advance='no') trim(toks(icase))
                     else
                        fe_val = -3.0_dp + 0.25_dp * real(iq - 1, dp) &
                           - 0.125_dp * real(jt - 1, dp) &
                           + 0.0625_dp * real((iq - 1) * (jt - 1), dp)
                        write(iu, '(1X,F10.4)', advance='no') fe_val
                     end if
                  else
                     write(iu, '(1X,F5.1)', advance='no') 2.0_dp
                  end if
               end do
               write(iu, '(A)') ''
            end do
         end do
         close(iu)

         open(newunit=iu, status='scratch')
         close(iu)
         open(newunit=iqu, status='scratch', form='unformatted')
         call Load1_eosDT_Table(rq, eosdt_OPAL_SCVH, ep_p, xz_p, 1, 1, &
            trim(tmp_data), trim(tmp_c1), trim(tmp_c2), iu, iqu, .false., ierr_loc)
         close(iqu)
         open(newunit=iu, file=trim(tmp_data), status='old', iostat=iqu)
         if (iqu == 0) close(iu, status='delete')
         if (ierr_loc /= 0) stop 'Load1_eosDT_Table failed in emit_item3_logfree_e_load_oracles'

         tbl(1:sz_per_eos_point, 1:nv, 1:5, 1:5) => &
            ep_p% tbl1(1:sz_per_eos_point*nv*5*5)
         cid_name = 'item3_logfree_e_' // trim(tags(icase))
         do m = 1, 4
            write(fld_name, '(A,I0)') 'v12_m', m
            call emit_num(unit_no, rc, trim(cid_name), 'out', trim(fld_name), 'val', &
               tbl(m, i_lnfree_e, 2, 3))
            write(fld_name, '(A,I0)') 'nb00_m', m
            call emit_num(unit_no, rc, trim(cid_name), 'out', trim(fld_name), 'val', &
               tbl(m, i_lnfree_e, 1, 1))
         end do
         deallocate(ep_p% tbl1, ep_p% logQs, ep_p% logTs)
      end do

      call free_eos_handle(eh)
   end subroutine emit_item3_logfree_e_load_oracles

   ! ---------------------------------------------------------------------------
   ! Item 4 (non-d_dxa): `do_convert_helm_results`, `compute_ion_offset`, `eosPT`
   ! ---------------------------------------------------------------------------
   subroutine emit_item4_helm_ion_eospt(unit_no, rc)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      real(dp) :: helm_res(num_helm_results)
      real(dp) :: res(num_eos_basic_results), dlnd(num_eos_basic_results), dlnt(num_eos_basic_results)
      real(dp) :: d_dabar(num_eos_basic_results), d_dzbar(num_eos_basic_results)
      real(dp) :: ddxa_26(num_eos_basic_results, 7)
      integer :: eh, ierr_loc, k
      integer, pointer :: cid1(:), cid3(:), cid_n(:), cid(:), niso(:)
      real(dp) :: xa1(1), xa3(3), xa_n(1), off
      real(dp) :: xa(7), x_c, y_c, z_c, abar, zbar, z2bar, z53bar, ye, mc, sx
      real(dp) :: rho_pt, log_rho_pt, dlnr_dlnp, dlnr_dlnt, nan_v
      logical :: skip, off_table
      type(EoS_General_Info), pointer :: rq
      character(len=16) :: fld

      nan_v = ieee_value(0.0_dp, ieee_quiet_nan)

      eh = alloc_eos_handle(ierr_loc)
      call eos_ptr(eh, rq, ierr_loc)

      ! 4a. `do_convert_helm_results` leaves `i_phase:i_frac_ideal` untouched
      call helmeos2_eval(1.0d8, 8.0_dp, 1.0d6, 6.0_dp, 4.0_dp, 2.0_dp, &
         rq% coulomb_temp_cut_HELM, rq% coulomb_den_cut_HELM, &
         helm_res, .false., .true., .true., off_table, ierr_loc)
      if (ierr_loc /= 0 .or. off_table) stop 'helmeos2_eval failed'
      res = -99.0_dp
      dlnd = -99.0_dp
      dlnt = -99.0_dp
      d_dabar = -99.0_dp
      d_dzbar = -99.0_dp
      call do_convert_helm_results(helm_res, 0.0_dp, 4.0_dp, 2.0_dp, 1.0d6, 1.0d8, &
         res, dlnd, dlnt, d_dabar, d_dzbar, ierr_loc)
      if (ierr_loc /= 0) stop 'do_convert_helm_results failed'
      do k = 1, num_eos_basic_results
         write(fld, '(A,I0)') 'ch_', k
         call emit_num(unit_no, rc, 'item4_do_convert_helm_sentinel', 'out', trim(fld), 'val', res(k))
      end do

      call setup_7sp(cid, niso)
      xa = 0.0_dp
      xa(2) = 1.0_dp
      call basic_composition_info(7, cid, xa, x_c, y_c, z_c, abar, zbar, z2bar, z53bar, ye, mc, sx)
      res = -99.0_dp
      dlnd = -99.0_dp
      dlnt = -99.0_dp
      ddxa_26 = -99.0_dp
      call get_helm_for_eosdt(eh, .false., 0.0_dp, 0.0_dp, abar, zbar, &
         7, cid, niso, xa, 1.0d6, 6.0_dp, 1.0d8, 8.0_dp, 1.0_dp, &
         res, dlnd, dlnt, ddxa_26, skip, ierr_loc)
      if (ierr_loc /= 0 .or. skip) stop 'get_helm_for_eosdt failed'
      call emit_num(unit_no, rc, 'item4_get_helm_for_eosdt', 'out', 'ch_frac_helm', 'val', res(i_frac_HELM))

      ! 4b. `compute_ion_offset` when `norm == 0`
      allocate(cid1(1), cid3(3), cid_n(1))
      cid1(1) = chem_get_iso_id('h1      ')
      xa1(1) = 0.0_dp
      off = compute_ion_offset(1, xa1, cid1)
      call emit_num(unit_no, rc, 'item4_ion_offset_zero_h1', 'out', 'offset', 'val', off)

      cid3(1) = chem_get_iso_id('h1      ')
      cid3(2) = chem_get_iso_id('he4     ')
      cid3(3) = chem_get_iso_id('c12     ')
      xa3 = 0.0_dp
      off = compute_ion_offset(3, xa3, cid3)
      call emit_num(unit_no, rc, 'item4_ion_offset_zero_3sp', 'out', 'offset', 'val', off)

      cid_n(1) = chem_get_iso_id('neut    ')
      xa_n(1) = 0.0_dp
      off = compute_ion_offset(1, xa_n, cid_n)
      call emit_num(unit_no, rc, 'item4_ion_offset_zero_neut', 'out', 'offset', 'val', off)
      deallocate(cid1, cid3, cid_n)

      ! 4c. `eosPT_get` and `Get_eosPT_Results` edge `X` / `Z` guards
      ! Case A: X = 5e-7 (< tiny_fuzz = 1e-6), Z = 0.02 in FreeEOS/OPAL regime (logPgas = 11.0, logT = 5.0)
      ! Compare X = 5e-7 vs X = 0.0 (same abar/zbar or via Get_eosPT_Results)
      call setup_solar_xa(5.0d-7, 0.02_dp, xa)
      call eosPT_get(eh, 7, cid, niso, xa, arg_not_provided, 11.0_dp, &
         arg_not_provided, 5.0_dp, rho_pt, log_rho_pt, dlnr_dlnp, dlnr_dlnt, &
         res, dlnd, dlnt, ddxa_26(1:2, 1:7), ierr_loc)
      call emit_err(unit_no, rc, 'item4_eospt_X_lt_tiny', ierr_loc, 0, rho_pt, 'X=5e-7')
      if (ierr_loc == 0) then
         call emit_num(unit_no, rc, 'item4_eospt_X_lt_tiny', 'out', 'rho', 'val', rho_pt)
         call emit_num(unit_no, rc, 'item4_eospt_X_lt_tiny', 'out', 'lnPgas', 'val', res(i_lnPgas))
         call emit_num(unit_no, rc, 'item4_eospt_X_lt_tiny', 'out', 'lnE', 'val', res(i_lnE))
         call emit_num(unit_no, rc, 'item4_eospt_X_lt_tiny', 'out', 'frac_FreeEOS', 'val', res(i_frac_FreeEOS))
         call emit_num(unit_no, rc, 'item4_eospt_X_lt_tiny', 'out', 'frac_OPAL_SCVH', 'val', res(i_frac_OPAL_SCVH))
         call emit_num(unit_no, rc, 'item4_eospt_X_lt_tiny', 'out', 'ddxa1_ch1', 'val', ddxa_26(1, 1))
      end if

      ! Reference: Get_eosPT_Results with identical xa (5e-7, ...), abar/zbar, and X_in = 0.0 vs X_in = 5e-7
      call basic_composition_info(7, cid, xa, x_c, y_c, z_c, abar, zbar, z2bar, z53bar, ye, mc, sx)
      call Get_eosPT_Results(rq, z_c, 0.0_dp, abar, zbar, 7, cid, niso, xa, &
         arg_not_provided, 11.0_dp, arg_not_provided, 5.0_dp, &
         rho_pt, log_rho_pt, dlnr_dlnp, dlnr_dlnt, &
         res, dlnd, dlnt, ddxa_26, ierr_loc)
      call emit_err(unit_no, rc, 'item4_get_eospt_X_0_ref', ierr_loc, 0, rho_pt, 'X_in=0.0 same xa')

      ! Case B: Z = 5e-7 (< tiny_fuzz = 1e-6), X = 0.70 at (logPgas = 11.0, logT = 5.0)
      call setup_solar_xa(0.70_dp, 5.0d-7, xa)
      call eosPT_get(eh, 7, cid, niso, xa, arg_not_provided, 11.0_dp, &
         arg_not_provided, 5.0_dp, rho_pt, log_rho_pt, dlnr_dlnp, dlnr_dlnt, &
         res, dlnd, dlnt, ddxa_26(1:2, 1:7), ierr_loc)
      call emit_err(unit_no, rc, 'item4_eospt_Z_lt_tiny', ierr_loc, 0, rho_pt, 'Z=5e-7')
      if (ierr_loc == 0) then
         call emit_num(unit_no, rc, 'item4_eospt_Z_lt_tiny', 'out', 'rho', 'val', rho_pt)
         call emit_num(unit_no, rc, 'item4_eospt_Z_lt_tiny', 'out', 'lnPgas', 'val', res(i_lnPgas))
         call emit_num(unit_no, rc, 'item4_eospt_Z_lt_tiny', 'out', 'lnE', 'val', res(i_lnE))
         call emit_num(unit_no, rc, 'item4_eospt_Z_lt_tiny', 'out', 'frac_FreeEOS', 'val', res(i_frac_FreeEOS))
         call emit_num(unit_no, rc, 'item4_eospt_Z_lt_tiny', 'out', 'frac_OPAL_SCVH', 'val', res(i_frac_OPAL_SCVH))
      end if
      call basic_composition_info(7, cid, xa, x_c, y_c, z_c, abar, zbar, z2bar, z53bar, ye, mc, sx)
      call Get_eosPT_Results(rq, 0.0_dp, x_c, abar, zbar, 7, cid, niso, xa, &
         arg_not_provided, 11.0_dp, arg_not_provided, 5.0_dp, &
         rho_pt, log_rho_pt, dlnr_dlnp, dlnr_dlnt, &
         res, dlnd, dlnt, ddxa_26, ierr_loc)
      call emit_err(unit_no, rc, 'item4_get_eospt_Z_0_ref', ierr_loc, 0, rho_pt, 'Z_in=0.0 same xa')

      ! Compare eosDT_get at exact same (rho_pt, 1e5) where Z = 5e-7 is NOT clamped to 0.0:
      ! In MESA `eosPT_get`, Z < tiny_fuzz is clamped to 0.0 BEFORE calling `Get_eosDT_Results`,
      ! whereas `eosDT_get` interpolates between Z=0 and Z=0.02 at Z = 5e-7.
      call eosDT_get(eh, 7, cid, niso, xa, rho_pt, log_rho_pt, 1.0d5, 5.0_dp, &
         res, dlnd, dlnt, ddxa_26(1:2, 1:7), ierr_loc)
      call emit_err(unit_no, rc, 'item4_eosdt_Z_5em7_unclamped', ierr_loc, 0, rho_pt, 'eosDT_get Z=5e-7')
      if (ierr_loc == 0) then
         call emit_num(unit_no, rc, 'item4_eosdt_Z_5em7_unclamped', 'out', 'lnPgas', 'val', res(i_lnPgas))
         call emit_num(unit_no, rc, 'item4_eosdt_Z_5em7_unclamped', 'out', 'lnE', 'val', res(i_lnE))
         call emit_num(unit_no, rc, 'item4_eosdt_Z_5em7_unclamped', 'out', 'frac_FreeEOS', 'val', res(i_frac_FreeEOS))
         call emit_num(unit_no, rc, 'item4_eosdt_Z_5em7_unclamped', 'out', 'ddxa3_ch1', 'val', ddxa_26(1, 3))
      end if

      ! Case C: direct Get_eosPT_Results with X_in = 1.00005 (clamped to 1.0) vs X_in = 1.0002 (ierr = -1)
      xa = 0.0_dp
      xa(1) = 1.0_dp
      call basic_composition_info(7, cid, xa, x_c, y_c, z_c, abar, zbar, z2bar, z53bar, ye, mc, sx)
      call Get_eosPT_Results(rq, 0.0_dp, 1.00005_dp, abar, zbar, 7, cid, niso, xa, &
         arg_not_provided, 11.0_dp, arg_not_provided, 5.0_dp, &
         rho_pt, log_rho_pt, dlnr_dlnp, dlnr_dlnt, &
         res, dlnd, dlnt, ddxa_26, ierr_loc)
      call emit_err(unit_no, rc, 'item4_get_eospt_X_1p00005', ierr_loc, 0, rho_pt, 'X=1.00005')
      if (ierr_loc == 0) then
         call emit_num(unit_no, rc, 'item4_get_eospt_X_1p00005', 'out', 'rho', 'val', rho_pt)
         call emit_num(unit_no, rc, 'item4_get_eospt_X_1p00005', 'out', 'lnE', 'val', res(i_lnE))
      end if

      call Get_eosPT_Results(rq, 0.0_dp, 1.0_dp, abar, zbar, 7, cid, niso, xa, &
         arg_not_provided, 11.0_dp, arg_not_provided, 5.0_dp, &
         rho_pt, log_rho_pt, dlnr_dlnp, dlnr_dlnt, &
         res, dlnd, dlnt, ddxa_26, ierr_loc)
      call emit_err(unit_no, rc, 'item4_get_eospt_X_1p0', ierr_loc, 0, rho_pt, 'X=1.0')
      if (ierr_loc == 0) then
         call emit_num(unit_no, rc, 'item4_get_eospt_X_1p0', 'out', 'rho', 'val', rho_pt)
         call emit_num(unit_no, rc, 'item4_get_eospt_X_1p0', 'out', 'lnE', 'val', res(i_lnE))
      end if

      call Get_eosPT_Results(rq, 0.0_dp, 1.0002_dp, abar, zbar, 7, cid, niso, xa, &
         arg_not_provided, 11.0_dp, arg_not_provided, 5.0_dp, &
         rho_pt, log_rho_pt, dlnr_dlnp, dlnr_dlnt, &
         res, dlnd, dlnt, ddxa_26, ierr_loc)
      call emit_err(unit_no, rc, 'item4_get_eospt_X_1p0002', ierr_loc, 0, rho_pt, 'X=1.0002')

      call Get_eosPT_Results(rq, 0.0_dp, nan_v, abar, zbar, 7, cid, niso, xa, &
         arg_not_provided, 11.0_dp, arg_not_provided, 5.0_dp, &
         rho_pt, log_rho_pt, dlnr_dlnp, dlnr_dlnt, &
         res, dlnd, dlnt, ddxa_26, ierr_loc)
      call emit_err(unit_no, rc, 'item4_get_eospt_X_nan', ierr_loc, 0, rho_pt, 'X=NaN')

      xa = 0.0_dp
      xa(1) = 1.00005_dp
      call basic_composition_info(7, cid, xa, x_c, y_c, z_c, abar, zbar, z2bar, z53bar, ye, mc, sx)
      call emit_num(unit_no, rc, 'item4_eospt_get_xa1_1p00005', 'in', 'x_c', 'val', x_c)
      call emit_num(unit_no, rc, 'item4_eospt_get_xa1_1p00005', 'in', 'abar', 'val', abar)
      call eosPT_get(eh, 7, cid, niso, xa, arg_not_provided, 11.0_dp, &
         arg_not_provided, 5.0_dp, rho_pt, log_rho_pt, dlnr_dlnp, dlnr_dlnt, &
         res, dlnd, dlnt, ddxa_26(1:2, 1:7), ierr_loc)
      call emit_err(unit_no, rc, 'item4_eospt_get_xa1_1p00005', ierr_loc, 0, rho_pt, 'eosPT_get xa(1)=1.00005')

      call free_eos_handle(eh)
      deallocate(cid, niso)
   end subroutine emit_item4_helm_ion_eospt

   ! ---------------------------------------------------------------------------
   ! Item 4 (`d_dxa` 2 vs 26 channels): Internal 26-channel vs `eos_lib` 2-channel
   ! ---------------------------------------------------------------------------
   subroutine emit_item4_d_dxa_channels(unit_no, rc)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      integer :: eh, ierr_loc, sp, ch
      integer, pointer :: cid(:), niso(:)
      type(EoS_General_Info), pointer :: rq
      real(dp) :: xa(7), x_c, y_c, z_c, abar, zbar, z2bar, z53bar, ye, mc, sx
      real(dp) :: res(num_eos_basic_results), dlnd(num_eos_basic_results), dlnt(num_eos_basic_results)
      real(dp) :: ddxa_26(num_eos_basic_results, 7), ddxa_2(num_eos_d_dxa_results, 7)
      logical :: skip
      character(len=20) :: fld

      call setup_7sp(cid, niso)
      call setup_solar_xa(0.70_dp, 0.02_dp, xa)
      call basic_composition_info(7, cid, xa, x_c, y_c, z_c, abar, zbar, z2bar, z53bar, ye, mc, sx)

      eh = alloc_eos_handle(ierr_loc)
      call eos_ptr(eh, rq, ierr_loc)

      ! 1. `get1_for_eosdt` (FreeEOS) at rho = 1e-2, T = 1e6 -> emits all 26 channels for species 1, 2, 3
      ddxa_26 = -99.0_dp
      call get1_for_eosdt(eh, eosdt_max_FreeEOS, .false., z_c, x_c, abar, zbar, 7, cid, niso, xa, &
         1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)
      if (ierr_loc /= 0 .or. skip) stop 'get1_for_eosdt FreeEOS failed'
      do sp = 1, 3
         do ch = 1, num_eos_basic_results
            write(fld, '(A,I0,A,I0)') 'sp', sp, '_ch', ch
            call emit_num(unit_no, rc, 'item4_ddxa26_freeeos', 'out', trim(fld), 'val', ddxa_26(ch, sp))
         end do
      end do

      ! 2. `get_helm_for_eosdt` at rho = 1e6, T = 1e8 -> slots 1..16 populated, 17..26 zeroed!
      ddxa_26 = -99.0_dp
      call get_helm_for_eosdt(eh, .false., z_c, x_c, abar, zbar, 7, cid, niso, xa, &
         1.0d6, 6.0_dp, 1.0d8, 8.0_dp, 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)
      if (ierr_loc /= 0 .or. skip) stop 'get_helm_for_eosdt d_dxa failed'
      do sp = 1, 2
         do ch = 1, num_eos_basic_results
            write(fld, '(A,I0,A,I0)') 'sp', sp, '_ch', ch
            call emit_num(unit_no, rc, 'item4_ddxa26_helm', 'out', trim(fld), 'val', ddxa_26(ch, sp))
         end do
      end do

      ! 3. `get_CMS_for_eosdt` (with include_radiation = .true.) -> slots 1..26 (radiation does NOT update d_dxa!)
      rq% use_CMS = .true.
      rq% include_radiation = .true.
      ddxa_26 = -99.0_dp
      call get_CMS_for_eosdt(eh, .false., 0.0_dp, 0.70_dp, abar, zbar, 7, cid, niso, xa, &
         10.0_dp, 1.0_dp, 3.33d7, log10(3.33d7), 1.0_dp, res, dlnd, dlnt, ddxa_26, skip, ierr_loc)
      if (ierr_loc /= 0 .or. skip) stop 'get_CMS_for_eosdt d_dxa failed'
      do ch = 1, num_eos_basic_results
         write(fld, '(A,I0)') 'sp1_ch', ch
         call emit_num(unit_no, rc, 'item4_ddxa26_cms_rad', 'out', trim(fld), 'val', ddxa_26(ch, 1))
      end do

      ! 4. `Get_PC_Results`, `Get_Skye_EOS_Results`, `get_ideal_eos_results` -> all 26 channels zeroed
      ddxa_26 = -99.0_dp
      call Get_PC_Results(rq, z_c, x_c, abar, zbar, 7, cid, niso, xa, 1.0d6, 6.0_dp, 1.0d7, 7.0_dp, &
         res, dlnd, dlnt, ddxa_26, ierr_loc)
      call emit_num(unit_no, rc, 'item4_ddxa26_pc', 'out', 'sp1_ch1', 'val', ddxa_26(1, 1))
      call emit_num(unit_no, rc, 'item4_ddxa26_pc', 'out', 'sp1_ch26', 'val', ddxa_26(26, 1))

      ddxa_26 = -99.0_dp
      call Get_Skye_EOS_Results(rq, z_c, x_c, abar, zbar, 1.0d6, 6.0_dp, 1.0d8, 8.0_dp, &
         7, cid, xa, res, dlnd, dlnt, ddxa_26, ierr_loc)
      call emit_num(unit_no, rc, 'item4_ddxa26_skye', 'out', 'sp1_ch1', 'val', ddxa_26(1, 1))
      call emit_num(unit_no, rc, 'item4_ddxa26_skye', 'out', 'sp1_ch26', 'val', ddxa_26(26, 1))

      ddxa_26 = -99.0_dp
      call get_ideal_eos_results(rq, z_c, x_c, abar, zbar, 1.0d-2, -2.0_dp, 1.0d5, 5.0_dp, &
         7, cid, xa, res, dlnd, dlnt, ddxa_26, ierr_loc)
      call emit_num(unit_no, rc, 'item4_ddxa26_ideal', 'out', 'sp1_ch1', 'val', ddxa_26(1, 1))
      call emit_num(unit_no, rc, 'item4_ddxa26_ideal', 'out', 'sp1_ch26', 'val', ddxa_26(26, 1))

      ! 5. Public `eosDT_get` returns ONLY 2 channels in `ddxa_2(1:2, 1:7)`
      ddxa_2 = -99.0_dp
      call eosDT_get(eh, 7, cid, niso, xa, 1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, &
         res, dlnd, dlnt, ddxa_2, ierr_loc)
      do ch = 1, num_eos_d_dxa_results
         write(fld, '(A,I0)') 'sp1_ch', ch
         call emit_num(unit_no, rc, 'item4_ddxa2_eosDT_get', 'out', trim(fld), 'val', ddxa_2(ch, 1))
      end do

      call free_eos_handle(eh)
      deallocate(cid, niso)
   end subroutine emit_item4_d_dxa_channels

   ! ---------------------------------------------------------------------------
   ! Probe runner for fatal `mesa_error` / direct `Get1_eosdt_*` edge tests
   ! ---------------------------------------------------------------------------
   subroutine run_probe(tag)
      character(len=*), intent(in) :: tag
      integer :: eh, ierr_loc, iu, iqu, iq, jt, n_nan_tbl1
      type(EoS_General_Info), pointer :: rq
      type(DT_xz_Info), target :: xz_bad
      type(DT_xz_Info), pointer :: xz_p
      type(EosDT_XZ_Info), target :: ep_synth
      type(EosDT_XZ_Info), pointer :: ep_p
      real(dp) :: res(num_eos_basic_results), dlnd(num_eos_basic_results), dlnt(num_eos_basic_results)
      real(dp) :: d_dx(num_eos_basic_results), d_dz(num_eos_basic_results)
      real(dp) :: nan_v, lq, lt, val_p
      character(len=256) :: tmp_data, tmp_c1, tmp_c2

      nan_v = ieee_value(0.0_dp, ieee_quiet_nan)
      eh = alloc_eos_handle(ierr_loc)
      call eos_ptr(eh, rq, ierr_loc)

      if (trim(tag) == 'get1_x_nan') then
         xz_bad = FreeEOS_XZ_struct
         xz_p => xz_bad
         call Get1_eosdt_for_X(rq, eosdt_max_FreeEOS, xz_p, 1, nan_v, &
            1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, res, dlnd, dlnt, d_dx, ierr_loc)
         write(*, '(A,I0)') 'PROBE get1_x_nan ierr=', ierr_loc
      else if (trim(tag) == 'get1_res_x_nan') then
         xz_bad = FreeEOS_XZ_struct
         xz_p => xz_bad
         call Get1_eosdt_Results(rq, eosdt_max_FreeEOS, xz_p, 0.02_dp, nan_v, &
            1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, res, dlnd, dlnt, d_dx, d_dz, ierr_loc)
         write(*, '(A,I0)') 'PROBE get1_res_x_nan ierr=', ierr_loc
      else if (trim(tag) == 'get1_res_z_nan') then
         xz_bad = FreeEOS_XZ_struct
         xz_p => xz_bad
         call Get1_eosdt_Results(rq, eosdt_max_FreeEOS, xz_p, nan_v, 0.70_dp, &
            1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, res, dlnd, dlnt, d_dx, d_dz, ierr_loc)
         write(*, '(A,I0,A,Z16.16,A,Z16.16,A,Z16.16)') &
            'PROBE get1_res_z_nan ierr=', ierr_loc, &
            ' res1=0x', transfer(res(1), 0_int64), &
            ' dx1=0x', transfer(d_dx(1), 0_int64), &
            ' dz1=0x', transfer(d_dz(1), 0_int64)
      else if (trim(tag) == 'get1_xs0_nz') then
         xz_bad = FreeEOS_XZ_struct
         xz_bad% Xs_for_Z(1, 1) = 0.1_dp
         xz_p => xz_bad
         call Get1_eosdt_for_X(rq, eosdt_max_FreeEOS, xz_p, 1, 0.5_dp, &
            1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, res, dlnd, dlnt, d_dx, ierr_loc)
         write(*, '(A,I0)') 'PROBE get1_xs0_nz ierr=', ierr_loc
      else if (trim(tag) == 'get1_nzs_2') then
         xz_bad = FreeEOS_XZ_struct
         xz_bad% nZs = 2
         xz_p => xz_bad
         call Get1_eosdt_Results(rq, eosdt_max_FreeEOS, xz_p, 0.01_dp, 0.70_dp, &
            1.0d-2, -2.0_dp, 1.0d6, 6.0_dp, res, dlnd, dlnt, d_dx, d_dz, ierr_loc)
         write(*, '(A,I0)') 'PROBE get1_nzs_2 ierr=', ierr_loc
      else if (trim(tag) == 'check_xeos_nan') then
         xz_bad = eosDT_XZ_struct
         xz_bad% Zs(1) = 0.0_dp
         xz_bad% Xs_for_Z(1, 1) = 0.0_dp
         xz_p => xz_bad
         ep_p => ep_synth
         tmp_data = 'build/synth_bad_xeos.data'
         tmp_c1 = 'build/synth_bad_xeos_1.bin'
         tmp_c2 = 'build/synth_bad_xeos_2.bin'
         open(newunit=iu, file=trim(tmp_data), status='replace', action='write')
         write(iu, '(A)') '   version   X   Z   num_logTs   logT_min   logT_max   del_logT   num_logQs   logQ_min   logQ_max   del_logQ'
         write(iu, '(A)') '   51   0.0000   0.0000   5   3.0000   7.0000   1.0000   5   -4.0000   0.0000   1.0000'
         do iq = 1, 5
            lq = -4.0_dp + real(iq - 1, dp)
            if (iq > 1) write(iu, '(A)') ''
            write(iu, '(A)') ''
            write(iu, '(A)') '       logQ = logRho - 2*logT + 12'
            write(iu, '(F15.6)') lq
            write(iu, '(A)') ''
            write(iu, '(A)') 'logT logPgas logE logS chiRho chiT Cp Cv dE_dRho dS_dT dS_dRho mu log_free_e gamma1 gamma3 grad_ad eta'
            do jt = 1, 5
               lt = 3.0_dp + real(jt - 1, dp)
               val_p = 1.0_dp + 0.1_dp * lt + 0.05_dp * lq
               if (iq == 3 .and. jt == 3) then
                  write(iu, '(F6.2,A,15(1X,ES12.5))') lt, '  1.0E+308', &
                     (2.0_dp, iqu = 2, 16)
               else
                  write(iu, '(F6.2,16(1X,ES12.5))') lt, val_p, (2.0_dp, iqu = 2, 16)
               end if
            end do
         end do
         close(iu)
         open(newunit=iu, status='scratch')
         close(iu)
         open(newunit=iqu, status='scratch', form='unformatted')
         call Load1_eosDT_Table(rq, eosdt_OPAL_SCVH, ep_p, xz_p, 1, 1, &
            trim(tmp_data), trim(tmp_c1), trim(tmp_c2), iu, iqu, .false., ierr_loc)
         close(iqu)
         open(newunit=iu, file=trim(tmp_data), status='old', iostat=iqu)
         if (iqu == 0) close(iu, status='delete')
         n_nan_tbl1 = count(.not. (ep_p% tbl1 == ep_p% tbl1))
         write(*, '(A,I0,A,I0,A,ES23.15,A,ES23.15)') &
            'PROBE check_xeos_nan ierr=', ierr_loc, &
            ' nan_in_tbl1=', n_nan_tbl1, &
            ' tbl1_slot1=', ep_p% tbl1(1), &
            ' tbl1_maxabs=', maxval(abs(ep_p% tbl1))
      else
         write(*, '(A)') 'Unknown probe tag: ' // trim(tag)
      end if

      call free_eos_handle(eh)
   end subroutine run_probe

end program gen_eos_parity_1161_oracles
