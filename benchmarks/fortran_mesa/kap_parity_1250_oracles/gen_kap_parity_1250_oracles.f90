! SPDX-License-Identifier: GPL-3.0-or-later
! -----------------------------------------------------------------------------
! Program: gen_kap_parity_1250_oracles
!
! Generates `mesa_26_4_1_kap_parity_1250_oracles.tsv` directly from compiled
! upstream Fortran MESA release 26.4.1 (`libkap.a` and dependencies) for
! Phase B Wave 2 kap parity (`#1250`: `#700`-`#704`, `#924`, `#1163`,
! `#1164`, `#1215`, `#1148`).
!
! Optional CLI modes:
!   `gen_kap_parity_1250_oracles <out_tsv>`      (default: generate full TSV)
!   `gen_kap_parity_1250_oracles --probe <tag>`  (run an edge / fatal probe)
! -----------------------------------------------------------------------------
program gen_kap_parity_1250_oracles
   use, intrinsic :: iso_fortran_env, only: int64, f90_compiler_version => compiler_version
   use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan, ieee_positive_inf, ieee_negative_inf
   use const_def, only: dp
   use const_lib, only: const_init
   use math_lib, only: MATH_BACKEND, math_init
   use kap_def
   use kap_lib
   use kap_eval, only: get_kap_Results, get_kap_Results_blend_T, &
      combine_rad_with_conduction, Compton_Opacity
   use kap_eval_support, only: locate_logR, locate_logT, do_kap_interpolations
   use kap_eval_fixed, only: Get1_kap_fixed_metal_Results
   use kap_eval_co, only: Get1_kap_CO_Results
   use condint, only: do_electron_conduction
   use kapcn, only: kapCN_get
   use kap_aesopus, only: AESOPUS_get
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
   call chem_init_wrap(ierr)
   if (ierr /= 0) stop 'chem_init failed'
   call kap_init(.false., 'build/kap_cache', ierr)
   if (ierr /= 0) stop 'kap_init failed'

   if (trim(arg1) == '--probe') then
      call run_probe(trim(arg2))
      call kap_shutdown()
      call chem_shutdown_wrap()
      stop 0
   end if

   if (len_trim(arg1) > 0) then
      out_path = arg1
   else
      out_path = 'mesa_26_4_1_kap_parity_1250_oracles.tsv'
   end if

   call read_ver(mesa_dir, mesa_ver)
   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'

   write(u, '(A)') '# SPYRES MESA 26.4.1 kap parity #1250 hex oracle table'
   write(u, '(A)') '# mesa_version: ' // trim(adjustl(mesa_ver))
   write(u, '(A)') '# mesa_git_tag: 26.4.1'
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(adjustl(sdk_ver))
   write(u, '(A)') '# math_backend: ' // trim(adjustl(MATH_BACKEND))
   write(u, '(A)') '# compiler: ' // trim(f90_compiler_version())
   write(u, '(A)') '# fflags: ' // trim(adjustl(fflags_str))
   write(u, '(A)') '# schema_num: NUM	case_id	role	field	raw_bits_hex	decimal'
   write(u, '(A)') '# schema_str: STR	case_id	field	input_hex	err_text'
   write(u, '(A)') '# schema_err: ERR	case_id	ierr_code	aux_int	aux_hex	detail'

   rc = 0
   call emit_get_output_string_cases(u, rc)
   call emit_locate_log_cases(u, rc)
   call emit_conduction_and_compton_cases(u, rc)
   call emit_fixed_and_co_cases(u, rc)
   call emit_lowt_kapcn_and_aesopus_cases(u, rc)
   call emit_blend_and_eval_cases(u, rc)

   close(u)
   call kap_shutdown()
   call chem_shutdown_wrap()
   write(*, '(A,I0,A)') 'Wrote ', rc, ' kap_parity_1250_oracles rows.'

contains

   subroutine chem_init_wrap(err)
      use chem_lib, only: chem_init
      integer, intent(out) :: err
      call chem_init('isotopes.data', err)
   end subroutine chem_init_wrap

   subroutine chem_shutdown_wrap()
      use chem_lib, only: chem_shutdown
      call chem_shutdown()
   end subroutine chem_shutdown_wrap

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

   subroutine emit_num(unit_no, rc, cid, role, fld, val)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      character(len=*), intent(in) :: cid, role, fld
      real(dp), intent(in) :: val
      character(len=20) :: hbuf
      character(len=40) :: dbuf
      write(hbuf, '(A,Z16.16)') '0x', transfer(val, 0_int64)
      write(dbuf, '(ES25.17E3)') val
      write(unit_no, '(A)') 'NUM' // char(9) // trim(cid) // char(9) // trim(role) // &
         char(9) // trim(fld) // char(9) // trim(hbuf) // &
         char(9) // trim(adjustl(dbuf))
      rc = rc + 1
   end subroutine emit_num

   subroutine emit_str(unit_no, rc, cid, fld, val, txt, err_code)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      character(len=*), intent(in) :: cid, fld, txt
      real(dp), intent(in) :: val
      integer, intent(in) :: err_code
      character(len=20) :: hbuf
      character(len=16) :: ebuf
      character(len=16) :: bhex
      integer :: j
      write(hbuf, '(A,Z16.16)') '0x', transfer(val, 0_int64)
      write(ebuf, '(I0)') err_code
      bhex = ''
      do j = 1, 8
         write(bhex(2*j-1:2*j), '(Z2.2)') iachar(txt(j:j))
      end do
      write(unit_no, '(A)') 'STR' // char(9) // trim(cid) // char(9) // trim(fld) // &
         char(9) // trim(hbuf) // char(9) // trim(ebuf) // ':' // '[' // trim(txt) // ']hex=' // bhex
      rc = rc + 1
   end subroutine emit_str

   subroutine emit_err(unit_no, rc, cid, code, aux_i, aux_v, detail)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      character(len=*), intent(in) :: cid, detail
      integer, intent(in) :: code, aux_i
      real(dp), intent(in) :: aux_v
      character(len=20) :: hbuf
      character(len=32) :: cbuf, abuf
      write(hbuf, '(A,Z16.16)') '0x', transfer(aux_v, 0_int64)
      write(cbuf, '(I0)') code
      write(abuf, '(I0)') aux_i
      write(unit_no, '(A)') 'ERR' // char(9) // trim(cid) // char(9) // trim(cbuf) // &
         char(9) // trim(abuf) // char(9) // trim(hbuf) // char(9) // trim(detail)
      rc = rc + 1
   end subroutine emit_err

   subroutine emit_get_output_string_cases(unit_no, rc)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      real(dp) :: vals(10), qnan, pinf, ninf
      character(len=16) :: names(10), xstr
      integer :: k, err

      qnan = ieee_value(0d0, ieee_quiet_nan)
      pinf = ieee_value(0d0, ieee_positive_inf)
      ninf = ieee_value(0d0, ieee_negative_inf)

      vals = [0d0, -0d0, 0.02d0, 0.5d0, 1d0, -0.01d0, 1.01d0, qnan, pinf, ninf]
      names = ['zero      ', 'neg_zero  ', 'p02       ', 'half      ', 'one       ', &
               'neg_p01   ', 'gt_one    ', 'nan       ', 'pos_inf   ', 'neg_inf   ']
      do k = 1, 10
         xstr = '****************'
         call get_output_string(vals(k), xstr, err)
         call emit_str(unit_no, rc, 'str_' // trim(names(k)), 'xstr', vals(k), xstr, err)
      end do
   end subroutine emit_get_output_string_cases

   subroutine emit_locate_log_cases(unit_no, rc)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      integer :: handle, err, idx
      type(Kap_General_Info), pointer :: rq
      real(dp), target :: unif(8), nonunif(6), nan_first(4), nan_last(4)
      real(dp), pointer :: p(:)
      real(dp) :: log0, log1, lfind, qnan, pinf, ninf

      qnan = ieee_value(0d0, ieee_quiet_nan)
      pinf = ieee_value(0d0, ieee_positive_inf)
      ninf = ieee_value(0d0, ieee_negative_inf)

      handle = alloc_kap_handle(err)
      if (err /= 0) stop 'alloc_kap_handle locate failed'
      call kap_ptr(handle, rq, err)
      if (err /= 0) stop 'kap_ptr failed'

      unif = [-8d0, -7d0, -6d0, -5d0, -4d0, -3d0, -2d0, -1d0]
      nonunif = [-8d0, -6.5d0, -5d0, -3.5d0, -2d0, -1d0]
      nan_first = [qnan, -7d0, -6d0, -5d0]
      nan_last = [-8d0, -7d0, -6d0, qnan]

      ! Uniform clipped / unclipped edge & snap (< 1e-7 below max)
      clip_to_kap_table_boundaries = .true.
      p => unif
      lfind = -1d0 - 5d-8
      call locate_logR(rq, 8, -8d0, -1d0, 1, p, lfind, idx, log0, log1, err)
      call emit_err(unit_no, rc, 'loc_unif_snap', err, idx, lfind, 'ok')
      call emit_num(unit_no, rc, 'loc_unif_snap', 'out', 'log0', log0)
      call emit_num(unit_no, rc, 'loc_unif_snap', 'out', 'log1', log1)

      ! Just outside 1e-7 below max: -1d0 - 2d-7
      lfind = -1d0 - 2d-7
      call locate_logR(rq, 8, -8d0, -1d0, 1, p, lfind, idx, log0, log1, err)
      call emit_err(unit_no, rc, 'loc_unif_near_top', err, idx, lfind, 'ok')
      call emit_num(unit_no, rc, 'loc_unif_near_top', 'out', 'log0', log0)
      call emit_num(unit_no, rc, 'loc_unif_near_top', 'out', 'log1', log1)

      ! Out-of-bounds unclipped (`locate_logR` returns before setting `idx`, so do not emit stale `idx`)
      clip_to_kap_table_boundaries = .false.
      lfind = -0.5d0
      call locate_logR(rq, 8, -8d0, -1d0, 1, p, lfind, idx, log0, log1, err)
      call emit_err(unit_no, rc, 'loc_unif_oob_hi', err, 0, 0d0, 'oob_idx_unset')

      ! Non-uniform NaN query (binary_search returns -1 -> ierr = -1)
      clip_to_kap_table_boundaries = .true.
      p => nonunif
      lfind = qnan
      call locate_logT(rq, 6, -8d0, -1d0, 0, p, lfind, idx, log0, log1, err)
      call emit_err(unit_no, rc, 'loc_nonunif_nan', err, idx, lfind, 'binary_search_nan')

      ! Boundary max/min operand order checks with NaN bounds
      p => nan_first
      lfind = -5.5d0
      call locate_logR(rq, 4, -8d0, -5d0, 0, p, lfind, idx, log0, log1, err)
      call emit_err(unit_no, rc, 'loc_logs1_nan', err, idx, lfind, 'maxsd_logs1_nan')

      p => unif
      lfind = -5.5d0
      call locate_logR(rq, 8, qnan, -1d0, 0, p, lfind, idx, log0, log1, err)
      call emit_err(unit_no, rc, 'loc_min_in_nan', err, idx, lfind, 'maxsd_min_in_nan')

      lfind = -5.5d0
      call locate_logR(rq, 8, -8d0, qnan, 0, p, lfind, idx, log0, log1, err)
      call emit_err(unit_no, rc, 'loc_max_in_nan', err, idx, lfind, 'minsd_max_in_nan')

      p => nan_last
      lfind = -5.5d0
      call locate_logR(rq, 4, -8d0, -5d0, 0, p, lfind, idx, log0, log1, err)
      call emit_err(unit_no, rc, 'loc_logsn_nan', err, idx, lfind, 'minsd_logsn_nan')

      lfind = pinf
      p => unif
      call locate_logT(rq, 8, -8d0, -1d0, 1, p, lfind, idx, log0, log1, err)
      call emit_err(unit_no, rc, 'loc_unif_pinf', err, idx, lfind, 'clipped_hi')

      lfind = ninf
      call locate_logT(rq, 8, -8d0, -1d0, 1, p, lfind, idx, log0, log1, err)
      call emit_err(unit_no, rc, 'loc_unif_ninf', err, idx, lfind, 'clipped_lo')

      ! Infinite log_min_in/log_max_in clamped by finite endpoints (#1266)
      p => unif(1:4)
      lfind = -6.5d0
      call locate_logR(rq, 4, ninf, pinf, 1, p, lfind, idx, log0, log1, err)
      call emit_err(unit_no, rc, 'loc_pinf_ninf_ili1', err, idx, lfind, 'pinf_ninf_ili1')
      call emit_num(unit_no, rc, 'loc_pinf_ninf_ili1', 'out', 'log0', log0)
      call emit_num(unit_no, rc, 'loc_pinf_ninf_ili1', 'out', 'log1', log1)

      lfind = -6.5d0
      call locate_logR(rq, 4, ninf, pinf, 0, p, lfind, idx, log0, log1, err)
      call emit_err(unit_no, rc, 'loc_pinf_ninf_ili0', err, idx, lfind, 'pinf_ninf_ili0')
      call emit_num(unit_no, rc, 'loc_pinf_ninf_ili0', 'out', 'log0', log0)
      call emit_num(unit_no, rc, 'loc_pinf_ninf_ili0', 'out', 'log1', log1)

      ! Uniform (ili=1) with NaN endpoint clamped by finite log_min_in/log_max_in
      p => nan_first
      lfind = -6.5d0
      call locate_logT(rq, 4, -8d0, -5d0, 1, p, lfind, idx, log0, log1, err)
      call emit_err(unit_no, rc, 'loc_nan0_ili1', err, idx, lfind, 'nan0_ili1')
      call emit_num(unit_no, rc, 'loc_nan0_ili1', 'out', 'log0', log0)
      call emit_num(unit_no, rc, 'loc_nan0_ili1', 'out', 'log1', log1)

      p => nan_last
      lfind = -6.5d0
      call locate_logT(rq, 4, -8d0, -5d0, 1, p, lfind, idx, log0, log1, err)
      call emit_err(unit_no, rc, 'loc_nan3_ili1', err, idx, lfind, 'nan3_ili1')
      call emit_num(unit_no, rc, 'loc_nan3_ili1', 'out', 'log0', log0)
      call emit_num(unit_no, rc, 'loc_nan3_ili1', 'out', 'log1', log1)

      clip_to_kap_table_boundaries = .true.
      call free_kap_handle(handle)
   end subroutine emit_locate_log_cases

   subroutine emit_conduction_and_compton_cases(unit_no, rc)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      integer :: handle, err
      type(Kap_General_Info), pointer :: rq
      real(dp) :: k, dr, dt, qnan

      qnan = ieee_value(0d0, ieee_quiet_nan)

      handle = alloc_kap_handle(err)
      if (err /= 0) stop 'alloc_kap_handle cond failed'
      call kap_ptr(handle, rq, err)

      ! Potekhin cases (use_blouin_conductive_opacities = .false.)
      rq% use_blouin_conductive_opacities = .false.
      call do_electron_conduction(rq, 1.2d0, 4d0, 7d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'cond_pot_ok', err, 0, k, 'ok')
      call emit_num(unit_no, rc, 'cond_pot_ok', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'cond_pot_ok', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'cond_pot_ok', 'out', 'dlnt', dt)

      call do_electron_conduction(rq, qnan, 4d0, 7d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'cond_pot_zbar_nan', err, 0, k, 'zbar_nan')
      call emit_num(unit_no, rc, 'cond_pot_zbar_nan', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'cond_pot_zbar_nan', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'cond_pot_zbar_nan', 'out', 'dlnt', dt)

      call do_electron_conduction(rq, -1d0, 4d0, 7d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'cond_pot_zbar_neg', err, 0, k, 'zbar_neg')
      call emit_num(unit_no, rc, 'cond_pot_zbar_neg', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'cond_pot_zbar_neg', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'cond_pot_zbar_neg', 'out', 'dlnt', dt)

      call do_electron_conduction(rq, 1d2, 4d0, 7d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'cond_pot_zbar_hi', err, 0, k, 'zbar_hi')
      call emit_num(unit_no, rc, 'cond_pot_zbar_hi', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'cond_pot_zbar_hi', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'cond_pot_zbar_hi', 'out', 'dlnt', dt)

      call do_electron_conduction(rq, 2d0, -8d0, 12d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'cond_pot_clip_lo_rho_hi_t', err, 0, k, 'clipped')
      call emit_num(unit_no, rc, 'cond_pot_clip_lo_rho_hi_t', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'cond_pot_clip_lo_rho_hi_t', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'cond_pot_clip_lo_rho_hi_t', 'out', 'dlnt', dt)

      ! Blouin active vs fallback to Potekhin
      rq% use_blouin_conductive_opacities = .true.
      call do_electron_conduction(rq, 1.5d0, 1d0, 6d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'cond_blouin_active', err, 0, k, 'blouin')
      call emit_num(unit_no, rc, 'cond_blouin_active', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'cond_blouin_active', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'cond_blouin_active', 'out', 'dlnt', dt)

      call do_electron_conduction(rq, 6d0, 4d0, 7d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'cond_blouin_fallback', err, 0, k, 'fallback_pot')
      call emit_num(unit_no, rc, 'cond_blouin_fallback', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'cond_blouin_fallback', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'cond_blouin_fallback', 'out', 'dlnt', dt)

      call kap_get_elect_cond_opacity(handle, 1.5d0, 1d0, 6d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'kap_lib_elect_cond', err, 0, k, 'ok')
      call emit_num(unit_no, rc, 'kap_lib_elect_cond', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'kap_lib_elect_cond', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'kap_lib_elect_cond', 'out', 'dlnt', dt)

      ! Compton opacity + kap_lib wrapper + NaN
      call Compton_Opacity(rq, 1d-4, 1d8, -0.5d0, 0.01d0, -0.02d0, -3d0, 0.5d0, -0.4d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'compton_std', err, 0, k, 'ok')
      call emit_num(unit_no, rc, 'compton_std', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'compton_std', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'compton_std', 'out', 'dlnt', dt)

      call kap_get_compton_opacity(handle, 1d-4, 1d8, -0.5d0, 0.01d0, -0.02d0, -3d0, 0.5d0, -0.4d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'kap_lib_compton', err, 0, k, 'ok')
      call emit_num(unit_no, rc, 'kap_lib_compton', 'out', 'kap', k)

      call do_electron_conduction(rq, -0d0, 4d0, 7d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'cond_blouin_zbar_n0', err, 0, k, 'blouin_n0')
      call emit_num(unit_no, rc, 'cond_blouin_zbar_n0', 'out', 'kap', k)

      call do_electron_conduction(rq, ieee_value(0d0, ieee_negative_inf), 4d0, 7d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'cond_blouin_zbar_ninf', err, 0, k, 'blouin_ninf')
      call emit_num(unit_no, rc, 'cond_blouin_zbar_ninf', 'out', 'kap', k)

      rq% use_blouin_conductive_opacities = .false.
      call do_electron_conduction(rq, -0d0, 4d0, 7d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'cond_pot_zbar_n0', err, 0, k, 'zbar_n0')
      call emit_num(unit_no, rc, 'cond_pot_zbar_n0', 'out', 'kap', k)

      call do_electron_conduction(rq, ieee_value(0d0, ieee_positive_inf), 4d0, 7d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'cond_pot_zbar_pinf', err, 0, k, 'zbar_pinf')
      call emit_num(unit_no, rc, 'cond_pot_zbar_pinf', 'out', 'kap', k)

      call do_electron_conduction(rq, ieee_value(0d0, ieee_negative_inf), 4d0, 7d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'cond_pot_zbar_ninf', err, 0, k, 'zbar_ninf')
      call emit_num(unit_no, rc, 'cond_pot_zbar_ninf', 'out', 'kap', k)

      call Compton_Opacity(rq, 1d-4, qnan, -0.5d0, 0.01d0, -0.02d0, -3d0, 0.5d0, -0.4d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'compton_t_nan', err, 0, k, 'nan_prop')
      call emit_num(unit_no, rc, 'compton_t_nan', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'compton_t_nan', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'compton_t_nan', 'out', 'dlnt', dt)

      call free_kap_handle(handle)
   end subroutine emit_conduction_and_compton_cases

   subroutine emit_fixed_and_co_cases(unit_no, rc)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      integer :: handle, err
      type(Kap_General_Info), pointer :: rq
      real(dp) :: lk, dr, dt, qnan, pinf, v_rho, v_lnd, v_t, v_lnt

      qnan = ieee_value(0d0, ieee_quiet_nan)
      pinf = ieee_value(0d0, ieee_positive_inf)

      handle = alloc_kap_handle(err)
      if (err /= 0) stop 'alloc_kap_handle fixed failed'
      call kap_ptr(handle, rq, err)

      ! Fixed metal: linear vs cubic X/Z
      rq% cubic_interpolation_in_X = .false.
      rq% cubic_interpolation_in_Z = .false.
      v_rho = 1d-6; v_lnd = -6d0; v_t = 1d6; v_lnt = 6d0
      call Get1_kap_fixed_metal_Results( &
         kap_z_tables(rq% kap_option)% ar, num_kap_Zs(rq% kap_option), rq, &
         0.018d0, 0.7d0, v_rho, v_lnd, v_t, v_lnt, lk, dr, dt, err)
      call emit_err(unit_no, rc, 'fixed_gs98_lin', err, 0, lk, 'ok')
      call emit_num(unit_no, rc, 'fixed_gs98_lin', 'out', 'logk', lk)
      call emit_num(unit_no, rc, 'fixed_gs98_lin', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'fixed_gs98_lin', 'out', 'dlnt', dt)

      rq% cubic_interpolation_in_X = .true.
      rq% cubic_interpolation_in_Z = .true.
      v_rho = 1d-6; v_lnd = -6d0; v_t = 1d6; v_lnt = 6d0
      call Get1_kap_fixed_metal_Results( &
         kap_z_tables(rq% kap_option)% ar, num_kap_Zs(rq% kap_option), rq, &
         0.018d0, 0.7d0, v_rho, v_lnd, v_t, v_lnt, lk, dr, dt, err)
      call emit_err(unit_no, rc, 'fixed_gs98_cub', err, 0, lk, 'ok')
      call emit_num(unit_no, rc, 'fixed_gs98_cub', 'out', 'logk', lk)
      call emit_num(unit_no, rc, 'fixed_gs98_cub', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'fixed_gs98_cub', 'out', 'dlnt', dt)

      ! Fixed metal high-R clipping and OOB T error
      v_rho = 1d5; v_lnd = 5d0; v_t = 1d6; v_lnt = 6d0
      call Get1_kap_fixed_metal_Results( &
         kap_z_tables(rq% kap_option)% ar, num_kap_Zs(rq% kap_option), rq, &
         0.02d0, 0.7d0, v_rho, v_lnd, v_t, v_lnt, lk, dr, dt, err)
      call emit_err(unit_no, rc, 'fixed_clip_logr_hi', err, 0, lk, 'clipped_logr')
      call emit_num(unit_no, rc, 'fixed_clip_logr_hi', 'out', 'logk', lk)
      call emit_num(unit_no, rc, 'fixed_clip_logr_hi', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'fixed_clip_logr_hi', 'out', 'dlnt', dt)

      v_rho = 1d-6; v_lnd = -6d0; v_t = 1d9; v_lnt = 9d0
      call Get1_kap_fixed_metal_Results( &
         kap_z_tables(rq% kap_option)% ar, num_kap_Zs(rq% kap_option), rq, &
         0.02d0, 0.7d0, v_rho, v_lnd, v_t, v_lnt, lk, dr, dt, err)
      call emit_err(unit_no, rc, 'fixed_oob_logt_hi', err, 0, lk, 'oob_t')

      v_rho = 1d-6; v_lnd = -6d0; v_t = 1d6; v_lnt = 6d0
      call Get1_kap_fixed_metal_Results( &
         kap_z_tables(rq% kap_option)% ar, num_kap_Zs(rq% kap_option), rq, &
         0.02d0, qnan, v_rho, v_lnd, v_t, v_lnt, lk, dr, dt, err)
      call emit_err(unit_no, rc, 'fixed_x_nan', err, 0, lk, 'largest_x_table')
      call emit_num(unit_no, rc, 'fixed_x_nan', 'out', 'logk', lk)
      call emit_num(unit_no, rc, 'fixed_x_nan', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'fixed_x_nan', 'out', 'dlnt', dt)

      ! CO enhanced: negative/NaN dXC/dXO, excess dXC+dXO
      v_rho = 1d-6; v_lnd = -6d0; v_t = 1d6; v_lnt = 6d0
      call Get1_kap_CO_Results(rq, 0.018d0, 0d0, -0.01d0, -0d0, v_rho, v_lnd, v_t, v_lnt, lk, dr, dt, err)
      call emit_err(unit_no, rc, 'co_neg_dxco_cub', err, 0, lk, 'clamped_zero')
      call emit_num(unit_no, rc, 'co_neg_dxco_cub', 'out', 'logk', lk)
      call emit_num(unit_no, rc, 'co_neg_dxco_cub', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'co_neg_dxco_cub', 'out', 'dlnt', dt)

      v_rho = 1d-6; v_lnd = -6d0; v_t = 1d6; v_lnt = 6d0
      call Get1_kap_CO_Results(rq, 0.018d0, 0d0, qnan, 0.01d0, v_rho, v_lnd, v_t, v_lnt, lk, dr, dt, err)
      call emit_err(unit_no, rc, 'co_dxc_nan', err, 0, lk, 'maxsd_zero_nan')
      call emit_num(unit_no, rc, 'co_dxc_nan', 'out', 'logk', lk)
      call emit_num(unit_no, rc, 'co_dxc_nan', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'co_dxc_nan', 'out', 'dlnt', dt)

      v_rho = 1d-6; v_lnd = -6d0; v_t = 1d6; v_lnt = 6d0
      call Get1_kap_CO_Results(rq, 0.02d0, 0.1d0, 0.7d0, 0.5d0, v_rho, v_lnd, v_t, v_lnt, lk, dr, dt, err)
      call emit_err(unit_no, rc, 'co_renorm_gt_max', err, 0, lk, 'renorm')
      call emit_num(unit_no, rc, 'co_renorm_gt_max', 'out', 'logk', lk)
      call emit_num(unit_no, rc, 'co_renorm_gt_max', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'co_renorm_gt_max', 'out', 'dlnt', dt)

      v_rho = 1d-6; v_lnd = -6d0; v_t = 1d6; v_lnt = 6d0
      call Get1_kap_CO_Results(rq, 0.02d0, 0d0, 0.021d0, 0.019d0, v_rho, v_lnd, v_t, v_lnt, lk, dr, dt, err)
      call emit_err(unit_no, rc, 'co_dxc_gt_dxo', err, 0, lk, 'ok')
      call emit_num(unit_no, rc, 'co_dxc_gt_dxo', 'out', 'logk', lk)
      call emit_num(unit_no, rc, 'co_dxc_gt_dxo', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'co_dxc_gt_dxo', 'out', 'dlnt', dt)

      v_rho = 1d-6; v_lnd = -6d0; v_t = 1d6; v_lnt = 6d0
      call Get1_kap_CO_Results(rq, 0.02d0, 0d0, 0.015d0, 0.035d0, v_rho, v_lnd, v_t, v_lnt, lk, dr, dt, err)
      call emit_err(unit_no, rc, 'co_dxo_gt_dxc', err, 0, lk, 'ok')
      call emit_num(unit_no, rc, 'co_dxo_gt_dxc', 'out', 'logk', lk)
      call emit_num(unit_no, rc, 'co_dxo_gt_dxc', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'co_dxo_gt_dxc', 'out', 'dlnt', dt)

      v_rho = 1d-6; v_lnd = -6d0; v_t = 1d6; v_lnt = 6d0
      call Get1_kap_CO_Results(rq, 0.02d0, 0d0, 0.03d0, 0.03d0, v_rho, v_lnd, v_t, v_lnt, lk, dr, dt, err)
      call emit_err(unit_no, rc, 'co_midline_exact', err, 0, lk, 'ok')
      call emit_num(unit_no, rc, 'co_midline_exact', 'out', 'logk', lk)
      call emit_num(unit_no, rc, 'co_midline_exact', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'co_midline_exact', 'out', 'dlnt', dt)

      v_rho = 1d-6; v_lnd = -6d0; v_t = 1d6; v_lnt = 6d0
      call Get1_kap_CO_Results(rq, 0.02d0, qnan, 0.02d0, 0.02d0, v_rho, v_lnd, v_t, v_lnt, lk, dr, dt, err)
      call emit_err(unit_no, rc, 'co_x_nan', err, 0, lk, 'largest_co_x_table')
      call emit_num(unit_no, rc, 'co_x_nan', 'out', 'logk', lk)
      call emit_num(unit_no, rc, 'co_x_nan', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'co_x_nan', 'out', 'dlnt', dt)

      call free_kap_handle(handle)
   end subroutine emit_fixed_and_co_cases

   subroutine emit_lowt_kapcn_and_aesopus_cases(unit_no, rc)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      integer :: handle_cn, handle_ae, err
      type(Kap_General_Info), pointer :: rq_cn, rq_ae
      real(dp) :: f_low, f_high, f_t2, k, dr, dt, qnan, pinf

      qnan = ieee_value(0d0, ieee_quiet_nan)
      pinf = ieee_value(0d0, ieee_positive_inf)

      ! kapCN setup
      handle_cn = alloc_kap_handle(err)
      if (err /= 0) stop 'alloc kapCN failed'
      call kap_ptr(handle_cn, rq_cn, err)
      rq_cn% kap_lowT_option = kap_lowT_kapCN
      call kap_setup_tables(handle_cn, err)
      if (err /= 0) stop 'setup kapCN failed'

      ! Exact Z match & 4-pt Z interp
      call kapCN_get(0.02d0, 0.7d0, 1d0, 1d0, -8d0, 3.5d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'kapcn_exact_z', err, 0, k, 'ok')
      call emit_num(unit_no, rc, 'kapcn_exact_z', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'kapcn_exact_z', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'kapcn_exact_z', 'out', 'dlnt', dt)

      call kapCN_get(0.015d0, 0.7d0, 1.5d0, 2d0, -8d0, 3.5d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'kapcn_interp_z', err, 0, k, 'ok')
      call emit_num(unit_no, rc, 'kapcn_interp_z', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'kapcn_interp_z', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'kapcn_interp_z', 'out', 'dlnt', dt)

      ! kapCN NaN Z, NaN fC, NaN X, Inf fC, zbase = 0 via blend_T (get_kap_lowT_Results)
      call kapCN_get(qnan, 0.7d0, 1d0, 1d0, -8d0, 3.5d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'kapcn_z_nan', err, 0, k, 'z_nan_max_z')
      call emit_num(unit_no, rc, 'kapcn_z_nan', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'kapcn_z_nan', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'kapcn_z_nan', 'out', 'dlnt', dt)

      call kapCN_get(0.02d0, qnan, qnan, pinf, -8d0, 3.5d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'kapcn_xfc_nan_inf', err, 0, k, 'maxsd_hi')
      call emit_num(unit_no, rc, 'kapcn_xfc_nan_inf', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'kapcn_xfc_nan_inf', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'kapcn_xfc_nan_inf', 'out', 'dlnt', dt)

      call kapCN_get(pinf, -0d0, -0d0, ieee_value(0d0, ieee_negative_inf), -8d0, 3.5d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'kapcn_inf_n0', err, 0, k, 'pinf_n0_ninf')
      call emit_num(unit_no, rc, 'kapcn_inf_n0', 'out', 'kap', k)

      call kapCN_get(ieee_value(0d0, ieee_negative_inf), 0.7d0, 1d0, 1d0, -8d0, 3.5d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'kapcn_z_ninf', err, 0, k, 'z_ninf_lo')
      call emit_num(unit_no, rc, 'kapcn_z_ninf', 'out', 'kap', k)

      rq_cn% Zbase = 0d0
      call get_kap_Results_blend_T(rq_cn, 0.7d0, 0d0, 0d0, 0d0, 0d0, 0d0, -8d0, 3.5d0, &
         f_low, f_high, f_t2, k, dr, dt, err)
      call emit_err(unit_no, rc, 'kapcn_zbase0_xc0', err, 0, k, 'zero_div_zero')
      call emit_num(unit_no, rc, 'kapcn_zbase0_xc0', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'kapcn_zbase0_xc0', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'kapcn_zbase0_xc0', 'out', 'dlnt', dt)

      call get_kap_Results_blend_T(rq_cn, 0.7d0, 0.01d0, 0.005d0, 0.002d0, 0.003d0, 0d0, -8d0, 3.5d0, &
         f_low, f_high, f_t2, k, dr, dt, err)
      call emit_err(unit_no, rc, 'kapcn_zbase0_xcpos', err, 0, k, 'pos_div_zero')
      call emit_num(unit_no, rc, 'kapcn_zbase0_xcpos', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'kapcn_zbase0_xcpos', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'kapcn_zbase0_xcpos', 'out', 'dlnt', dt)

      call kapCN_get(0.02d0, 0.7d0, 1d0, 1d0, -30d0, 3.5d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'kapcn_oob', err, 0, k, 'oob')
      call emit_num(unit_no, rc, 'kapcn_oob', 'out', 'kap', k)

      ! AESOPUS setup
      handle_ae = alloc_kap_handle(err)
      if (err /= 0) stop 'alloc AESOPUS failed'
      call kap_ptr(handle_ae, rq_ae, err)
      rq_ae% kap_option = kap_a09
      rq_ae% kap_CO_option = kap_CO_a09
      rq_ae% kap_lowT_option = kap_lowT_AESOPUS
      aesopus_filename = 'AESOPUS_AGSS09.h5'
      call kap_setup_tables(handle_ae, err)
      if (err /= 0) stop 'setup AESOPUS failed'

      call AESOPUS_get(0.014d0, 0.7d0, 0.003d0, 0.001d0, 0.005d0, -9d0, 3.5d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'aesopus_std', err, 0, k, 'ok')
      call emit_num(unit_no, rc, 'aesopus_std', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'aesopus_std', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'aesopus_std', 'out', 'dlnt', dt)

      call AESOPUS_get(1d-6, 0.7d0, 0.003d0, 0.001d0, 0.005d0, -9d0, 3.5d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'aesopus_z_lo', err, 0, k, 'clip_z_lo')
      call emit_num(unit_no, rc, 'aesopus_z_lo', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'aesopus_z_lo', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'aesopus_z_lo', 'out', 'dlnt', dt)

      call AESOPUS_get(0.5d0, 0.7d0, 0.003d0, 0.001d0, 0.005d0, -9d0, 3.5d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'aesopus_z_hi', err, 0, k, 'clip_z_hi')
      call emit_num(unit_no, rc, 'aesopus_z_hi', 'out', 'kap', k)

      call AESOPUS_get(0.014d0, 0.7d0, 0.003d0, 0.001d0, 0.005d0, -30d0, 3.5d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'aesopus_oob', err, 0, k, 'oob')
      call emit_num(unit_no, rc, 'aesopus_oob', 'out', 'kap', k)

      call AESOPUS_get(0.014d0, 0.7d0, 0d0, 0.001d0, 0.005d0, -9d0, 3.5d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'aesopus_xc0', err, 0, k, 'safe_log10_zero')
      call emit_num(unit_no, rc, 'aesopus_xc0', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'aesopus_xc0', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'aesopus_xc0', 'out', 'dlnt', dt)

      call AESOPUS_get(0.014d0, 0.7d0, 0d0, 0.001d0, 0d0, -9d0, 3.5d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'aesopus_xc0_xo0', err, 0, k, 'safe_log10_nan')
      call emit_num(unit_no, rc, 'aesopus_xc0_xo0', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'aesopus_xc0_xo0', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'aesopus_xc0_xo0', 'out', 'dlnt', dt)

      call AESOPUS_get(qnan, 0.7d0, 0.003d0, 0.001d0, 0.005d0, -9d0, 3.5d0, k, dr, dt, err)
      call emit_err(unit_no, rc, 'aesopus_z_nan', err, 0, k, 'safe_log10_nan_z')
      call emit_num(unit_no, rc, 'aesopus_z_nan', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'aesopus_z_nan', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'aesopus_z_nan', 'out', 'dlnt', dt)

      call free_kap_handle(handle_cn)
      call free_kap_handle(handle_ae)
   end subroutine emit_lowt_kapcn_and_aesopus_cases

   subroutine emit_blend_and_eval_cases(unit_no, rc)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: rc
      integer :: handle, err
      type(Kap_General_Info), pointer :: rq
      real(dp) :: f_low, f_high, f_t2, k, dr, dt, qnan
      real(dp) :: v_kr, v_dr, v_dt
      real(dp) :: k_fracs(num_kap_fracs)

      qnan = ieee_value(0d0, ieee_quiet_nan)

      handle = alloc_kap_handle(err)
      if (err /= 0) stop 'alloc blend failed'
      call kap_ptr(handle, rq, err)

      ! Blend bounds NaN operand order check (kap_eval.o:0x1a67,0x1b53)
      rq% use_Type2_opacities = .false.
      rq% kap_blend_logT_lower_bdy = qnan
      call get_kap_Results_blend_T(rq, 0.7d0, 0.02d0, 0d0, 0d0, 0d0, 0d0, -6d0, 3.84d0, &
         f_low, f_high, f_t2, k, dr, dt, err)
      call emit_err(unit_no, rc, 'blend_lower_bdy_nan', err, 0, k, 'nan_lower')
      call emit_num(unit_no, rc, 'blend_lower_bdy_nan', 'out', 'f_low', f_low)
      call emit_num(unit_no, rc, 'blend_lower_bdy_nan', 'out', 'f_high', f_high)
      call emit_num(unit_no, rc, 'blend_lower_bdy_nan', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'blend_lower_bdy_nan', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'blend_lower_bdy_nan', 'out', 'dlnt', dt)

      rq% kap_blend_logT_lower_bdy = 3.80d0
      rq% kap_blend_logT_upper_bdy = qnan
      call get_kap_Results_blend_T(rq, 0.7d0, 0.02d0, 0d0, 0d0, 0d0, 0d0, -6d0, 3.84d0, &
         f_low, f_high, f_t2, k, dr, dt, err)
      call emit_err(unit_no, rc, 'blend_upper_bdy_nan', err, 0, k, 'nan_upper')
      call emit_num(unit_no, rc, 'blend_upper_bdy_nan', 'out', 'kap', k)
      rq% kap_blend_logT_upper_bdy = 3.88d0

      ! HighT via get_kap_Results_blend_T (logT = 6.0 >= upper_bdy, X=0 triggers active Type 2)
      rq% use_Type2_opacities = .true.
      rq% use_Zbase_for_Type1 = .true.
      rq% Zbase = 0.018d0
      call get_kap_Results_blend_T(rq, 0d0, 0.05d0, 0.02d0, 0.001d0, 0.02d0, 0.001d0, -6d0, 6d0, &
         f_low, f_high, f_t2, k, dr, dt, err)
      call emit_err(unit_no, rc, 'hight_type2_zbase', err, 0, k, 'ok')
      call emit_num(unit_no, rc, 'hight_type2_zbase', 'out', 'f_t2', f_t2)
      call emit_num(unit_no, rc, 'hight_type2_zbase', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'hight_type2_zbase', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'hight_type2_zbase', 'out', 'dlnt', dt)

      ! Type 2 with NaN Z -> frac_dZ = NaN, min(Z, Zbase) = minsd(Z, Zbase) = Zbase -> NaN propagation
      call get_kap_Results_blend_T(rq, 0d0, qnan, 0.02d0, 0.001d0, 0.02d0, 0.001d0, -6d0, 6d0, &
         f_low, f_high, f_t2, k, dr, dt, err)
      call emit_err(unit_no, rc, 'hight_z_nan', err, 0, k, 'z_nan')
      call emit_num(unit_no, rc, 'hight_z_nan', 'out', 'f_t2', f_t2)
      call emit_num(unit_no, rc, 'hight_z_nan', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'hight_z_nan', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'hight_z_nan', 'out', 'dlnt', dt)

      ! Type 2 active (X=0, Z=0.05) with XC=NaN -> maxsd(0d0, NaN) = 0.0 -> valid; +Inf XC -> is_bad(dXC) ierr = -1
      call get_kap_Results_blend_T(rq, 0d0, 0.05d0, qnan, 0.001d0, 0.02d0, 0.001d0, -6d0, 6d0, &
         f_low, f_high, f_t2, k, dr, dt, err)
      call emit_err(unit_no, rc, 'hight_xc_nan', err, 0, k, 'xc_nan_maxsd0')
      call emit_num(unit_no, rc, 'hight_xc_nan', 'out', 'f_t2', f_t2)
      call emit_num(unit_no, rc, 'hight_xc_nan', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'hight_xc_nan', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'hight_xc_nan', 'out', 'dlnt', dt)

      call get_kap_Results_blend_T(rq, 0d0, 0.05d0, ieee_value(0d0, ieee_positive_inf), 0.001d0, 0.02d0, 0.001d0, &
         -6d0, 6d0, f_low, f_high, f_t2, k, dr, dt, err)
      call emit_err(unit_no, rc, 'hight_xc_pinf', err, 0, k, 'is_bad_dxc')

      ! Full get_kap_Results + kap_get_radiative_opacity + IEEE propagation (#1215)
      rq% use_Type2_opacities = .false.
      call kap_get_radiative_opacity(handle, 0.7d0, 0.02d0, 0d0, 0d0, 0d0, 0d0, -6d0, 3.84d0, &
         f_low, f_high, f_t2, k, dr, dt, err)
      call emit_err(unit_no, rc, 'kap_lib_radiative', err, 0, k, 'ok')
      call emit_num(unit_no, rc, 'kap_lib_radiative', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'kap_lib_radiative', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'kap_lib_radiative', 'out', 'dlnt', dt)

      ! get_kap_Results with zbar = NaN + include_electron_conduction = false -> propagates cleanly!
      rq% include_electron_conduction = .false.
      call get_kap_Results(rq, qnan, 0.7d0, 0.02d0, 0d0, 0d0, 0d0, 0d0, -6d0, 6d0, &
         -0.2d0, 0d0, 0d0, -10d0, 0d0, 0d0, k_fracs, k, dr, dt, err)
      call emit_err(unit_no, rc, 'eval_zbar_nan_nocond', err, 0, k, 'ok')
      call emit_num(unit_no, rc, 'eval_zbar_nan_nocond', 'out', 'kap', k)

      ! get_kap_Results with X = NaN and include_electron_conduction = true -> check error/ierr!
      rq% include_electron_conduction = .true.
      call get_kap_Results(rq, 1.1d0, qnan, 0.02d0, 0d0, 0d0, 0d0, 0d0, -6d0, 6d0, &
         -0.2d0, 0d0, 0d0, -10d0, 0d0, 0d0, k_fracs, k, dr, dt, err)
      call emit_err(unit_no, rc, 'eval_x_nan_cond', err, 0, k, 'x_nan_ierr')
      call emit_num(unit_no, rc, 'eval_x_nan_cond', 'out', 'kap', k)
      call emit_num(unit_no, rc, 'eval_x_nan_cond', 'out', 'dlnd', dr)
      call emit_num(unit_no, rc, 'eval_x_nan_cond', 'out', 'dlnt', dt)

      ! Full get_kap_Results with logRho = NaN reaches locate_log(ili=1) int(NaN) SIGSEGV (`#1242`);
      ! covered via `--probe eval_logrho_nan` rather than emitted inside TSV.

      ! combine_rad_with_conduction with NaN kap_rad -> is_bad(kap) -> ierr = -1
      v_kr = qnan; v_dr = 0d0; v_dt = 0d0
      call combine_rad_with_conduction(rq, -6d0, 6d0, 1.1d0, v_kr, v_dr, v_dt, k, dr, dt, err)
      call emit_err(unit_no, rc, 'combine_kaprad_nan', err, 0, k, 'is_bad_kap')

      ! OP_a09_nans_removed_by_hand loader.rs:408 compton_blend_bounds check
      rq% kap_option = kap_OP_a09
      rq% kap_CO_option = kap_CO_a09
      call kap_setup_tables(handle, err)
      if (err /= 0) stop 'setup OP_a09 failed'
      call emit_num(unit_no, rc, 'op_a09_compton_hi', 'out', 'logt_compton_blend_hi', rq% logT_Compton_blend_hi)
      call emit_num(unit_no, rc, 'op_a09_compton_hi', 'out', 'logr_compton_blend_lo', rq% logR_Compton_blend_lo)

      call free_kap_handle(handle)
   end subroutine emit_blend_and_eval_cases

   subroutine run_probe(tag)
      character(len=*), intent(in) :: tag
      integer :: handle, err
      type(Kap_General_Info), pointer :: rq
      real(dp) :: k, dr, dt, qnan, v_kr, v_dr, v_dt
      qnan = ieee_value(0d0, ieee_quiet_nan)
      handle = alloc_kap_handle(err)
      call kap_ptr(handle, rq, err)
      if (tag == 'combine_kap_ec_nan') then
         v_kr = 1d0; v_dr = 0d0; v_dt = 0d0
         call combine_rad_with_conduction(rq, 4d0, 7d0, 1.1d0, v_kr, v_dr, v_dt, k, dr, dt, err)
         write(*,*) 'finite err=', err, 'k=', k
      else if (tag == 'co_dxc_pinf') then
         v_kr = 1d-6; v_dr = -6d0; v_dt = 1d6
         k = 6d0
         call Get1_kap_CO_Results(rq, 0.02d0, 0d0, ieee_value(0d0, ieee_positive_inf), 0.01d0, v_kr, v_dr, v_dt, k, &
            v_kr, v_dr, v_dt, err)
         write(*,*) 'co_dxc_pinf err=', err, 'lk=', v_kr
      else if (tag == 'aesopus_nan_xc0') then
         rq% kap_option = kap_a09
         rq% kap_CO_option = kap_CO_a09
         rq% kap_lowT_option = kap_lowT_AESOPUS
         aesopus_filename = 'AESOPUS_AGSS09.h5'
         call kap_setup_tables(handle, err)
         call AESOPUS_get(0.014d0, 0.7d0, 0d0, 0.001d0, 0.005d0, -9d0, 3.5d0, k, dr, dt, err)
         write(*,*) 'aesopus_xc0 err=', err, 'k=', k, 'dr=', dr, 'dt=', dt
         call AESOPUS_get(qnan, 0.7d0, 0.003d0, 0.001d0, 0.005d0, -9d0, 3.5d0, k, dr, dt, err)
         write(*,*) 'aesopus_z_nan err=', err, 'k=', k, 'dr=', dr, 'dt=', dt
      else if (tag == 'kapcn_logr_nan') then
         rq% kap_lowT_option = kap_lowT_kapCN
         call kap_setup_tables(handle, err)
         call kapCN_get(0.02d0, 0.7d0, 1d0, 1d0, qnan, 3.5d0, k, dr, dt, err)
         write(*,*) 'kapcn_logr_nan err=', err, 'k=', k, 'dr=', dr, 'dt=', dt
      else if (tag == 'eval_logrho_nan') then
         call get_kap_Results(rq, 1.1d0, 0.7d0, 0.02d0, 0d0, 0d0, 0d0, 0d0, qnan, 6d0, &
            -0.2d0, 0d0, 0d0, -10d0, 0d0, 0d0, rq% kap_ctrl(1:num_kap_fracs), k, dr, dt, err)
         write(*,*) 'eval_logrho_nan err=', err, 'k=', k
      else
         write(*,*) 'unknown probe tag:', trim(tag)
      end if
      call free_kap_handle(handle)
   end subroutine run_probe

end program gen_kap_parity_1250_oracles
