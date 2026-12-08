! SPDX-License-Identifier: GPL-3.0-or-later
! Phase B Round 2-A wide MESA 26.4.1 IEEE-754 hex oracle generator for module `net`.
! Uses isolated scratch data & cache directories supplied via ORACLE_DATA_DIR and MESA_CACHES_DIR.

program gen_net_r2_oracles
   use, intrinsic :: iso_fortran_env, only: int64
   use const_def, only: dp, qp, avo, clight, ln10, pi, Qconv, mesa_data_dir
   use const_lib, only: const_init
   use math_lib
   use chem_def
   use chem_lib, only: chem_init, chem_get_iso_id, basic_composition_info
   use rates_def
   use rates_lib, only: rates_init, rates_warning_init, rates_reaction_id, get_weak_rate_id, get_mui_value, get_vs_value
   use eos_lib, only: eos_init, alloc_eos_handle, free_eos_handle, eosDT_get
   use eos_def
   use net_def, only: Net_General_Info, Net_Info, get_net_ptr, &
      do_net_set_fe56ec_fake_factor, do_net_set_logTcut, do_net_set_eps_nuc_cancel
   use net_lib
   use net_initialize, only: neutrino_Q
   use net_screen, only: make_screening_tables, screen_net
   use net_derivs, only: get_derivs, eval_ni56_ec_rate, eval_co56_ec_rate, eval1_weak_rate
   use net_derivs_support, only: do_in_out, do_in_out_neu, check_balance
   use net_eval, only: eval_net, eval_net_approx21_procs, get_weaklib_rates, &
      get_approx21_eps_info, get_Qs_rfe56ec, set_molar_abundances, do_clean1, do_clean_up_fractions
   use net_approx21, only: &
      approx21_pa_pg_fractions, approx21_weak_rates, approx21_special_reactions, &
      approx21_dydt, approx21_eval_PPII_fraction, approx21_eps_info, &
      approx21_d_epsneu_dy, approx21_dfdy, approx21_dfdT_dfdRho, &
      mark_approx21, set_approx21, mark_approx21_isos, set_approx21_isos, &
      mark_approx21_reactions, set_approx21_reactions, eval_fe56ec_fake_factor, &
      a21_num_reactions => num_reactions, &
      a21_num_mesa_reactions => num_mesa_reactions, &
      a21_species => species
   use net_burn_support, only: netint, stifbs, simpr, net_pzextr
   use num_lib, only: solver_option
   use mtx_lib, only: decsol_option

   implicit none

   integer, parameter :: out_unit = 41, diag_unit = 42
   integer(int64), parameter :: BITS_POS_ZERO = int(Z'0000000000000000', int64)
   integer(int64), parameter :: BITS_NEG_ZERO = int(Z'8000000000000000', int64)
   integer(int64), parameter :: BITS_MIN_SUB  = int(Z'0000000000000001', int64)
   integer(int64), parameter :: BITS_MIN_NORM = int(Z'0010000000000000', int64)
   integer(int64), parameter :: BITS_MAX_FIN  = int(Z'7FEFFFFFFFFFFFFF', int64)
   integer(int64), parameter :: BITS_POS_INF  = int(Z'7FF0000000000000', int64)
   integer(int64), parameter :: BITS_NEG_INF  = int(Z'FFF0000000000000', int64)
   integer(int64), parameter :: BITS_POS_QNAN = int(Z'7FF8000000000000', int64)
   integer(int64), parameter :: BITS_NEG_QNAN = int(Z'FFF8000000000001', int64)
   integer(int64), parameter :: BITS_SNAN     = int(Z'7FF4000000000000', int64)

   character(len=512) :: out_path, diag_path, oracle_data_dir, scratch_caches
   character(len=512) :: sdk_ver, fflags_str, states_path, trans_path
   character(len=512) :: custom_net_path, inc_sub_path
   integer :: ierr, row_cnt, diag_cnt, eos_handle, init_max_rxn
   logical :: has_diag

   out_path = 'mesa_26_4_1_net_r2_oracles.tsv'
   diag_path = ''
   if (command_argument_count() >= 1) call get_command_argument(1, out_path)
   if (command_argument_count() >= 2) call get_command_argument(2, diag_path)
   has_diag = len_trim(diag_path) > 0

   call get_environment_variable('ORACLE_DATA_DIR', oracle_data_dir)
   if (len_trim(oracle_data_dir) == 0) call get_environment_variable('MESA_DIR', oracle_data_dir)
   call get_environment_variable('MESA_CACHES_DIR', scratch_caches)
   if (len_trim(scratch_caches) == 0) scratch_caches = trim(oracle_data_dir) // '/caches'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   if (len_trim(fflags_str) == 0) fflags_str = 'default'

   ierr = 0
   call const_init(trim(oracle_data_dir), ierr)
   if (ierr /= 0) error stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) error stop 'chem_init failed'

   states_path = trim(oracle_data_dir) // '/wd_aic/aic.states'
   trans_path  = trim(oracle_data_dir) // '/wd_aic/aic.transitions'
   call rates_init('reactions.list', '', 'rate_tables', .true., .true., &
      trim(states_path), trim(trans_path), trim(scratch_caches) // '/rates_cache', ierr)
   if (ierr /= 0) error stop 'rates_init failed'
   call rates_warning_init(.false., 10.0_dp)
   init_max_rxn = rates_reaction_id_max

   which_mui_coulomb = get_mui_value('PCR2009')
   which_vs_coulomb  = get_vs_value('Itoh2002')
   use_suzuki_tables = .false.
   do_ecapture       = .false.

   call net_init(ierr)
   if (ierr /= 0) error stop 'net_init failed'

   call eos_init('', .false., ierr)
   if (ierr /= 0) error stop 'eos_init failed'
   eos_handle = alloc_eos_handle(ierr)
   if (ierr /= 0) error stop 'alloc_eos_handle failed'

   row_cnt = 0
   diag_cnt = 0
   open(unit=out_unit, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) error stop 'failed to open primary TSV output'
   call write_header(out_unit)

   if (has_diag) then
      open(unit=diag_unit, file=trim(diag_path), status='replace', action='write', iostat=ierr)
      if (ierr /= 0) error stop 'failed to open diag TSV output'
      call write_header(diag_unit)
   end if

   ! Write temporary local custom .net files inside scratch dir to test range add_isos/remove_isos + include
   custom_net_path = trim(scratch_caches) // '/r2_custom_range.net'
   inc_sub_path    = trim(scratch_caches) // '/r2_sub_include.net'
   call write_scratch_net_fixtures(custom_net_path, inc_sub_path)

   ! Phase 1: all clean nets that do NOT invoke `add_isos_and_reactions`,
   ! preventing MESA's global `reverse_reaction_id(:)` leak across nets.
   call emit_util_section(out_unit, row_cnt)
   call emit_init_clean_section(out_unit, row_cnt)
   call emit_screen_clean_section(out_unit, row_cnt)
   call emit_weak_section(out_unit, row_cnt)
   call emit_derivs_clean_section(out_unit, row_cnt)
   call emit_approx21_section(out_unit, row_cnt)
   call emit_stepper_section(out_unit, row_cnt)

   ! Phase 2: nets calling `add_isos_and_reactions` (`h_burn`, `mesa_28`,
   ! `mesa_45`, `scratch_range`) and dynamic REACLIB triples.
   call emit_init_mutating_section(out_unit, row_cnt, custom_net_path)
   call emit_screen_mutating_section(out_unit, row_cnt)
   call emit_derivs_mutating_section(out_unit, row_cnt)

   if (has_diag) then
      call emit_diag_burn_section(diag_unit, diag_cnt, eos_handle)
      close(diag_unit)
   end if

   close(out_unit)
   call free_eos_handle(eos_handle)
   write(*, '(A,I0,A,A)') 'Generated ', row_cnt, ' oracle rows -> ', trim(out_path)
   if (has_diag) write(*, '(A,I0,A,A)') 'Generated ', diag_cnt, ' burn diag rows -> ', trim(diag_path)

contains

   subroutine write_header(u)
      integer, intent(in) :: u
      write(u, '(A,A1,A)') '# mesa_version', char(9), 'r26.4.1'
      write(u, '(A,A1,A)') '# mesa_git_commit', char(9), 'c8c202662922a22b3efefa824473ad615c623afd'
      write(u, '(A,A1,A)') '# mesasdk_version', char(9), trim(sdk_ver)
      write(u, '(A,A1,A)') '# math_backend', char(9), 'CRMATH'
      write(u, '(A,A1,A)') '# compiler', char(9), 'gfortran'
      write(u, '(A,A1,A)') '# fflags', char(9), trim(fflags_str)
      write(u, '(A,A1,A)') '# format', char(9), 'Z16.16 IEEE-754 big-endian uint64 hex words'
      write(u, '(A,A1,A,A1,A,A1,A,A1,A,A1,A,A1,A,A1,A)') &
         'kind', char(9), 'section', char(9), 'case_id', char(9), 'field', &
         char(9), 'ierr', char(9), 'w0', char(9), 'w1', char(9), 'w2'
   end subroutine write_header

   pure real(dp) function fb(bits)
      integer(int64), intent(in) :: bits
      fb = transfer(bits, 0.0_dp)
   end function fb

   pure integer(int64) function hb(x)
      real(dp), intent(in) :: x
      hb = transfer(x, 0_int64)
   end function hb

   subroutine r3(u, cnt, sec, cid_s, fld, iv, v0, v1, v2)
      integer, intent(in) :: u, iv
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: sec, cid_s, fld
      real(dp), intent(in) :: v0, v1, v2
      write(u, '(A,A1,A,A1,A,A1,A,A1,I0,A1,Z16.16,A1,Z16.16,A1,Z16.16)') &
         'REC', char(9), trim(sec), char(9), trim(cid_s), char(9), trim(fld), &
         char(9), iv, char(9), hb(v0), char(9), hb(v1), char(9), hb(v2)
      cnt = cnt + 1
   end subroutine r3

   subroutine r1(u, cnt, sec, cid_s, fld, iv, v0)
      integer, intent(in) :: u, iv
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: sec, cid_s, fld
      real(dp), intent(in) :: v0
      call r3(u, cnt, sec, cid_s, fld, iv, v0, 0.0_dp, 0.0_dp)
   end subroutine r1

   subroutine s1(u, cnt, sec, cid_s, fld, iv, txt)
      integer, intent(in) :: u, iv
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: sec, cid_s, fld, txt
      write(u, '(A,A1,A,A1,A,A1,A,A1,I0,A1,A)') &
         'STR', char(9), trim(sec), char(9), trim(cid_s), char(9), trim(fld), &
         char(9), iv, char(9), trim(txt)
      cnt = cnt + 1
   end subroutine s1

   subroutine i3(u, cnt, sec, cid_s, fld, iv, a0, a1, a2)
      integer, intent(in) :: u, iv, a0, a1, a2
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: sec, cid_s, fld
      character(len=96) :: buf
      write(buf, '(I0,A,I0,A,I0)') a0, ':', a1, ':', a2
      call s1(u, cnt, sec, cid_s, fld, iv, buf)
   end subroutine i3

   subroutine reset_clean_reverses()
      if (associated(reverse_reaction_id)) then
         reverse_reaction_id(1:rates_reaction_id_max) = 0
      end if
   end subroutine reset_clean_reverses

   subroutine write_scratch_net_fixtures(main_p, sub_p)
      character(len=*), intent(in) :: main_p, sub_p
      integer :: iu
      open(newunit=iu, file=trim(sub_p), status='replace', action='write')
      write(iu, '(A)') 'add_isos(neut, h1, he3, he4)'
      write(iu, '(A)') 'add_isos_and_reactions(c12, n14, o16, ne20)'
      close(iu)

      open(newunit=iu, file=trim(main_p), status='replace', action='write')
      write(iu, '(A)') "include '" // trim(sub_p) // "'"
      write(iu, '(A)') 'add_isos(mg 24 26)'
      write(iu, '(A)') 'remove_isos(mg 25 25)'
      write(iu, '(A)') 'remove_isos(ne20)'
      write(iu, '(A)') 'add_isos_and_reactions(c13)'
      write(iu, '(A)') 'add_reactions(r_c12_ag_o16)'
      write(iu, '(A)') 'remove_reactions(r_c13_pg_n14)'
      close(iu)
   end subroutine write_scratch_net_fixtures

   ! -------------------------------------------------------------------------
   ! Section 1: UTIL
   ! -------------------------------------------------------------------------
   subroutine emit_util_section(u, cnt)
      integer, intent(in) :: u
      integer, intent(inout) :: cnt
      integer :: k, iv, species, iz
      integer :: cids(8)
      real(dp) :: xa1(6), xa2(4, 3), vals(10), mint, ff
      character(len=24) :: cid_s
      integer :: h, ierr_loc
      type(Net_General_Info), pointer :: g
      type(Net_Info) :: n
      character(len=8) :: iso_names(8)

      iso_names = ['neut    ', 'h1      ', 'h2      ', 'he3     ', &
                   'he4     ', 'c12     ', 'al26-1  ', 'ni56    ']
      do k = 1, 8
         cids(k) = chem_get_iso_id(trim(iso_names(k)))
         write(cid_s, '(A,A)') 'isob_', trim(iso_names(k))
         call r1(u, cnt, 'UTIL', cid_s, 'isoB', 0, isoB(cids(k)))
      end do

      ! eval_neutrino_Q & neutrino_Q across representative weak pairs
      call r3(u, cnt, 'UTIL', 'neuq_n13_c13', 'q', 0, &
         eval_neutrino_Q(chem_get_iso_id('n13'), chem_get_iso_id('c13')), &
         neutrino_Q(chem_get_iso_id('n13'), chem_get_iso_id('c13')), 0.0_dp)
      call r3(u, cnt, 'UTIL', 'neuq_o15_n15', 'q', 0, &
         eval_neutrino_Q(chem_get_iso_id('o15'), chem_get_iso_id('n15')), &
         neutrino_Q(chem_get_iso_id('o15'), chem_get_iso_id('n15')), 0.0_dp)
      call r3(u, cnt, 'UTIL', 'neuq_be7_li7', 'q', 0, &
         eval_neutrino_Q(chem_get_iso_id('be7'), chem_get_iso_id('li7')), &
         neutrino_Q(chem_get_iso_id('be7'), chem_get_iso_id('li7')), 0.0_dp)
      call r3(u, cnt, 'UTIL', 'neuq_ni56_co56', 'q', 0, &
         eval_neutrino_Q(chem_get_iso_id('ni56'), chem_get_iso_id('co56')), &
         neutrino_Q(chem_get_iso_id('ni56'), chem_get_iso_id('co56')), 0.0_dp)
      call r3(u, cnt, 'UTIL', 'neuq_h1_neut', 'q', 0, &
         eval_neutrino_Q(chem_get_iso_id('h1'), chem_get_iso_id('neut')), &
         neutrino_Q(chem_get_iso_id('h1'), chem_get_iso_id('neut')), 0.0_dp)

      ! approx21 sizes & eval_fe56ec_fake_factor (including IEEE edges)
      call i3(u, cnt, 'UTIL', 'a21_sizes_f', 'nrat_nmesa_nsp', 0, &
         a21_num_reactions(.false.), a21_num_mesa_reactions(.false.), a21_species(.false.))
      call i3(u, cnt, 'UTIL', 'a21_sizes_t', 'nrat_nmesa_nsp', 0, &
         a21_num_reactions(.true.), a21_num_mesa_reactions(.true.), a21_species(.true.))

      ff = 1.0d-4
      mint = 3.0d9
      vals = [0.0_dp, fb(BITS_NEG_ZERO), 2.999999999d9, 3.0d9, 3.000000001d9, &
              fb(BITS_MIN_NORM), fb(BITS_MAX_FIN), fb(BITS_POS_INF), fb(BITS_NEG_INF), fb(BITS_POS_QNAN)]
      do k = 1, 10
         write(cid_s, '(A,I0)') 'fake_fac_', k
         call r3(u, cnt, 'UTIL', cid_s, 'temp_val', 0, &
            vals(k), eval_fe56ec_fake_factor(ff, mint, vals(k)), 0.0_dp)
      end do

      ! clean1 & do_clean1 (including -0.0, <0, tiny, >1, bad sums, NaN with max_sum_abs <= 1)
      species = 6
      xa1 = [fb(BITS_NEG_ZERO), -0.25_dp, 1.0d-100, 0.35_dp, 1.4_dp, 0.0_dp]
      iv = 0
      call clean1(species, xa1, 5.0_dp, 2.0_dp, iv)
      call r3(u, cnt, 'UTIL', 'clean1_clip', 'x012', iv, xa1(1), xa1(2), xa1(3))
      call r3(u, cnt, 'UTIL', 'clean1_clip', 'x345', iv, xa1(4), xa1(5), xa1(6))

      xa1 = [0.2_dp, 0.3_dp, 0.5_dp, 0.0_dp, 0.0_dp, 0.0_dp]
      call do_clean1(3, xa1(1:3), 1, 2.0_dp, 0.05_dp, iv)
      call r3(u, cnt, 'UTIL', 'do_clean1_ok', 'x012', iv, xa1(1), xa1(2), xa1(3))

      ! NaN with max_sum_abs <= 1 (bypasses is_bad check)
      xa1 = [0.5_dp, 0.5_dp, fb(BITS_POS_QNAN), 0.0_dp, 0.0_dp, 0.0_dp]
      call clean1(3, xa1(1:3), 1.0_dp, 1.0_dp, iv)
      call r3(u, cnt, 'UTIL', 'clean1_nan_le1', 'x012', iv, xa1(1), xa1(2), xa1(3))

      ! Out-of-tol error test
      xa1 = [0.1_dp, 0.1_dp, 0.1_dp, 0.0_dp, 0.0_dp, 0.0_dp]
      call clean1(3, xa1(1:3), 2.0_dp, 0.1_dp, iv)
      call r1(u, cnt, 'UTIL', 'clean1_tol_err', 'ierr_only', iv, xa1(1))

      ! max_sum_abs error test
      xa1 = [3.0_dp, 3.0_dp, 3.0_dp, 0.0_dp, 0.0_dp, 0.0_dp]
      call clean1(3, xa1(1:3), 2.0_dp, 0.5_dp, iv)
      call r1(u, cnt, 'UTIL', 'clean1_max_err', 'ierr_only', iv, xa1(1))

      ! clean_up_fractions & do_clean_up_fractions across multiple zones
      xa2(:, 1) = [0.6_dp, 0.4_dp, 0.0_dp, 0.0_dp]
      xa2(:, 2) = [fb(BITS_NEG_ZERO), 0.5_dp, 0.49_dp, 0.01_dp]
      xa2(:, 3) = [0.25_dp, 0.25_dp, 0.25_dp, 0.25_dp]
      call clean_up_fractions(1, 3, 4, 3, xa2, 2.0_dp, 0.1_dp, iv)
      do iz = 1, 3
         write(cid_s, '(A,I0)') 'cuf_z', iz
         call r3(u, cnt, 'UTIL', cid_s, 'x012', iv, xa2(1, iz), xa2(2, iz), xa2(3, iz))
         call r1(u, cnt, 'UTIL', cid_s, 'x3', iv, xa2(4, iz))
      end do
      call do_clean_up_fractions(2, 2, 4, 3, xa2, 1.0_dp, 0.1_dp, iv)
      call r3(u, cnt, 'UTIL', 'docuf_z2', 'x012', iv, xa2(1, 2), xa2(2, 2), xa2(3, 2))

      ! check_balance via initialized Net_Info
      call reset_clean_reverses()
      ierr_loc = 0
      h = alloc_net_handle(ierr_loc)
      call net_start_def(h, ierr_loc)
      call read_net_file('basic.net', h, ierr_loc)
      call net_finish_def(h, ierr_loc)
      call net_setup_tables(h, '', ierr_loc)
      call get_net_ptr(h, g, ierr_loc)
      n% g => g
      call check_balance(n, 1, 12.0_dp, 12.0_dp)
      call check_balance(n, 1, 12.0_dp, 12.0_dp + 5.0d-7)
      call r1(u, cnt, 'UTIL', 'check_balance_ok', 'pass', 0, 1.0_dp)
      call free_net_handle(h)
   end subroutine emit_util_section

   ! -------------------------------------------------------------------------
   ! Section 2: INIT (net_def setters, net_lib builders & getters, net_initialize)
   ! -------------------------------------------------------------------------
   subroutine emit_init_clean_section(u, cnt)
      integer, intent(in) :: u
      integer, intent(inout) :: cnt
      integer :: ierr_loc, h, niso, nrxn, k, j
      integer :: add_isos(3), rem_isos(1), add_rxns(2), rem_rxns(1)
      integer, allocatable :: chem_tbl(:), niso_tbl(:), rxn_tbl(:), nrxn_tbl(:)
      type(Net_General_Info), pointer :: g
      character(len=64) :: cid_s, fld_s
      character(len=32), parameter :: clean_nets(7) = [ &
         'basic.net                     ', &
         'pp_extras.net                 ', &
         'cno_extras.net                ', &
         'co_burn_plus.net              ', &
         'sagb_NeNa_MgAl.net            ', &
         'approx21.net                  ', &
         'approx21_cr60_plus_co56.net   ']

      ! Clean standard built-in nets metadata + tables (no add_isos_and_reactions)
      do k = 1, 7
         call dump_net_meta(u, cnt, 'std_' // trim(clean_nets(k)), trim(clean_nets(k)), .false.)
      end do

      ! Dynamic handle mutation sequence:
      ! net_start_def -> net_add_iso -> net_add_isos -> net_remove_iso -> net_remove_isos
      ! -> net_add_reaction -> net_add_reactions -> net_remove_reaction -> net_remove_reactions
      call reset_clean_reverses()
      ierr_loc = 0
      h = alloc_net_handle(ierr_loc)
      call net_start_def(h, ierr_loc)
      call net_add_iso(h, chem_get_iso_id('h1'), ierr_loc)
      call net_add_iso(h, chem_get_iso_id('neut'), ierr_loc)
      add_isos = [chem_get_iso_id('he3'), chem_get_iso_id('he4'), chem_get_iso_id('c12')]
      call net_add_isos(h, 3, add_isos, ierr_loc)
      call net_add_iso(h, chem_get_iso_id('o16'), ierr_loc)
      call net_add_iso(h, chem_get_iso_id('n14'), ierr_loc)
      call net_remove_iso(h, chem_get_iso_id('neut'), ierr_loc)
      rem_isos = [chem_get_iso_id('he3')]
      call net_remove_isos(h, 1, rem_isos, ierr_loc)

      call net_add_reaction(h, rates_reaction_id('r_c12_ag_o16'), ierr_loc)
      add_rxns = [rates_reaction_id('r_o16_ga_c12'), rates_reaction_id('r_he4_he4_he4_to_c12')]
      call net_add_reactions(h, 2, add_rxns, ierr_loc)
      call net_add_reaction(h, rates_reaction_id('r_c12_to_he4_he4_he4'), ierr_loc)
      call net_add_reaction(h, rates_reaction_id('r_c12_pg_n13'), ierr_loc)
      call net_remove_reaction(h, rates_reaction_id('r_c12_pg_n13'), ierr_loc)
      rem_rxns = [rates_reaction_id('r_o16_ga_c12')]
      call net_remove_reactions(h, 1, rem_rxns, ierr_loc)
      ! Add back reverse before finish
      call net_add_reaction(h, rates_reaction_id('r_o16_ga_c12'), ierr_loc)

      ! Also test control setters via net_lib AND net_def
      call net_set_fe56ec_fake_factor(h, 2.5d-4, 2.8d9, ierr_loc)
      call net_set_logTcut(h, 5.4_dp, 5.6_dp, ierr_loc)
      call net_set_eps_nuc_cancel(h, 9.1_dp, 9.3_dp, ierr_loc)

      call net_finish_def(h, ierr_loc)
      call net_setup_tables(h, '', ierr_loc)
      call net_ptr(h, g, ierr_loc)

      niso = net_num_isos(h, ierr_loc)
      nrxn = net_num_reactions(h, ierr_loc)
      call i3(u, cnt, 'INIT', 'dyn_builder', 'counts', ierr_loc, niso, nrxn, g% num_wk_reactions)
      call r3(u, cnt, 'INIT', 'dyn_builder', 'ctrls_a', 0, &
         g% fe56ec_fake_factor, g% min_T_for_fe56ec_fake_factor, g% logTcut_lo)
      call r3(u, cnt, 'INIT', 'dyn_builder', 'ctrls_b', 0, &
         g% logTcut_lim, g% logT_lo_eps_nuc_cancel, g% logT_hi_eps_nuc_cancel)

      allocate(chem_tbl(niso), niso_tbl(num_chem_isos), &
               rxn_tbl(nrxn), nrxn_tbl(rates_reaction_id_max))
      call get_chem_id_table(h, niso, chem_tbl, ierr_loc)
      call get_net_iso_table(h, niso_tbl, ierr_loc)
      call get_reaction_id_table(h, nrxn, rxn_tbl, ierr_loc)
      call get_net_reaction_table(h, nrxn_tbl, ierr_loc)

      do j = 1, niso
         write(fld_s, '(A,I0)') 'chem_', j
         call s1(u, cnt, 'INIT', 'dyn_builder', fld_s, 0, chem_isos% name(chem_tbl(j)))
         call r3(u, cnt, 'INIT', 'dyn_builder', trim(fld_s)//'_props', 0, &
            g% z158(j), g% z52(j), g% mion(j))
      end do
      do j = 1, nrxn
         write(fld_s, '(A,I0)') 'rxn_', j
         call s1(u, cnt, 'INIT', 'dyn_builder', fld_s, 0, reaction_Name(rxn_tbl(j)))
         call i3(u, cnt, 'INIT', 'dyn_builder', trim(fld_s)//'_meta', 0, &
            g% reaction_reaclib_kind(j), g% reverse_id_for_kind_ne_other(j), g% reaction_max_Z(j))
      end do

      ! Also check direct do_net_set_* from net_def
      call do_net_set_fe56ec_fake_factor(h, 5.0d-4, 3.2d9, ierr_loc)
      call do_net_set_logTcut(h, 5.5_dp, 5.8_dp, ierr_loc)
      call do_net_set_eps_nuc_cancel(h, 9.4_dp, 9.6_dp, ierr_loc)
      call r3(u, cnt, 'INIT', 'dyn_builder', 'do_ctrls_a', ierr_loc, &
         g% fe56ec_fake_factor, g% min_T_for_fe56ec_fake_factor, g% logTcut_lo)
      call r3(u, cnt, 'INIT', 'dyn_builder', 'do_ctrls_b', ierr_loc, &
         g% logTcut_lim, g% logT_lo_eps_nuc_cancel, g% logT_hi_eps_nuc_cancel)

      ! Verify net_iso_table and net_reaction_table spot checks
      call i3(u, cnt, 'INIT', 'dyn_builder', 'tbl_checks', 0, &
         niso_tbl(chem_get_iso_id('c12')), niso_tbl(chem_get_iso_id('neut')), &
         nrxn_tbl(rates_reaction_id('r_c12_ag_o16')))

      ! Also verify global logttab & ttab sample endpoints
      call r3(u, cnt, 'INIT', 'global_logttab', 'lo_mid_hi', 0, &
         g% logttab(1), g% logttab(5001), g% logttab(nrattab))
      call r3(u, cnt, 'INIT', 'global_ttab', 'lo_mid_hi', 0, &
         g% ttab(1), g% ttab(5001), g% ttab(nrattab))

      deallocate(chem_tbl, niso_tbl, rxn_tbl, nrxn_tbl)
      call free_net_handle(h)

      ! Negative read_net_file check -> exercises do_read_net_file::error
      ierr_loc = 0
      h = alloc_net_handle(ierr_loc)
      call net_start_def(h, ierr_loc)
      call read_net_file('nonexistent_r2_net.net', h, ierr_loc)
      call i3(u, cnt, 'INIT', 'bad_net_file', 'ierr_nonzero', merge(1, 0, ierr_loc /= 0), &
         merge(1, 0, ierr_loc /= 0), 0, 0)
      call free_net_handle(h)
   end subroutine emit_init_clean_section

   subroutine emit_init_mutating_section(u, cnt, scratch_net)
      integer, intent(in) :: u
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: scratch_net
      call dump_net_meta(u, cnt, 'std_h_burn.net', 'h_burn.net', .false.)
      call dump_net_meta(u, cnt, 'std_mesa_28.net', 'mesa_28.net', .false.)
      call dump_net_meta(u, cnt, 'scratch_range', trim(scratch_net), .false.)
   end subroutine emit_init_mutating_section

   subroutine dump_net_rxn_meta(u, cnt, cid_s, fld_s, ir_id, kind_val, rev_id, max_z)
      integer, intent(in) :: u, ir_id, kind_val, rev_id, max_z
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: cid_s, fld_s
      call s1(u, cnt, 'INIT', cid_s, fld_s, 0, reaction_Name(ir_id))
      if (rev_id > init_max_rxn) then
         call i3(u, cnt, 'INIT', cid_s, trim(fld_s)//'_meta', 0, kind_val, -1, max_z)
         call s1(u, cnt, 'INIT', cid_s, trim(fld_s)//'_rev', 0, reaction_Name(rev_id))
      else
         call i3(u, cnt, 'INIT', cid_s, trim(fld_s)//'_meta', 0, kind_val, rev_id, max_z)
      end if
   end subroutine dump_net_rxn_meta

   subroutine dump_net_meta(u, cnt, cid_s, net_file, dump_all_rxns)
      integer, intent(in) :: u
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: cid_s, net_file
      logical, intent(in) :: dump_all_rxns
      integer :: h, ierr_loc, j, niso, nrxn
      type(Net_General_Info), pointer :: g
      character(len=48) :: fld_s
      character(len=256) :: iso_names_list

      call reset_clean_reverses()
      ierr_loc = 0
      h = alloc_net_handle(ierr_loc)
      call net_start_def(h, ierr_loc)
      call read_net_file(trim(net_file), h, ierr_loc)
      call net_finish_def(h, ierr_loc)
      call net_setup_tables(h, '', ierr_loc)
      call net_ptr(h, g, ierr_loc)
      niso = g% num_isos
      nrxn = g% num_reactions
      call i3(u, cnt, 'INIT', cid_s, 'counts', ierr_loc, niso, nrxn, g% num_wk_reactions)
      do j = 1, niso
         write(fld_s, '(A,I0)') 'chem_', j
         call s1(u, cnt, 'INIT', cid_s, fld_s, 0, chem_isos% name(g% chem_id(j)))
         call r3(u, cnt, 'INIT', cid_s, trim(fld_s)//'_z', 0, g% z158(j), g% z52(j), g% mion(j))
      end do
      do j = 1, min(nrxn, 12)
         write(fld_s, '(A,I0)') 'rxn_', j
         call dump_net_rxn_meta(u, cnt, cid_s, fld_s, g% reaction_id(j), &
            g% reaction_reaclib_kind(j), g% reverse_id_for_kind_ne_other(j), g% reaction_max_Z(j))
      end do
      if (nrxn > 12) then
         write(fld_s, '(A,I0)') 'rxn_last_', nrxn
         call dump_net_rxn_meta(u, cnt, cid_s, fld_s, g% reaction_id(nrxn), &
            g% reaction_reaclib_kind(nrxn), g% reverse_id_for_kind_ne_other(nrxn), g% reaction_max_Z(nrxn))
      end if
      if (dump_all_rxns) then
         do j = 1, nrxn
            write(fld_s, '(A,I0)') 'rxn_all_', j
            call s1(u, cnt, 'INIT', cid_s, fld_s, 0, reaction_Name(g% reaction_id(j)))
         end do
      end if
      call free_net_handle(h)
   end subroutine dump_net_meta

   ! -------------------------------------------------------------------------
   ! Section 3: SCREEN (net_screen: all 10 routines + modes + cutoffs + edges)
   ! -------------------------------------------------------------------------
   subroutine my_other_screening(sc, z1, z2, a1, a2, screen, dscreendt, dscreendd, ierr)
      use rates_def, only: Screen_Info
      type(Screen_Info) :: sc
      real(dp), intent(in) :: z1, z2, a1, a2
      real(dp), intent(out) :: screen, dscreendt, dscreendd
      integer, intent(out) :: ierr
      ierr = 0
      screen = 1.0_dp + 0.01_dp * z1 * z2 / max(sc% temp * 1.0d-8, 1.0_dp)
      dscreendt = 1.0d-10 * (a1 + a2)
      dscreendd = 1.0d-8 * sc% abar
   end subroutine my_other_screening

   subroutine emit_screen_clean_section(u, cnt)
      integer, intent(in) :: u
      integer, intent(inout) :: cnt
      integer :: modes(4), im, h, ierr_loc, k, ni, nr
      character(len=16) :: mnames(4)
      type(Net_General_Info), pointer :: g
      type(Net_Info) :: n
      real(dp), allocatable :: x(:), y(:), raw(:), raw_dt(:), raw_dd(:)
      real(dp), allocatable, target :: rf(:)
      real(dp), allocatable :: scr(:), scr_dt(:), scr_dd(:)
      real(dp) :: xh, xhe, z, abar, zbar, z2bar, z53bar, ye, mass_corr, xsum
      real(dp) :: lt, lr, temp, den
      character(len=48) :: cid_s, fld_s

      ! Omit `no_screening` from upstream oracle grid: MESA `rates/private/screen.f90:55`
      ! returns early before initializing `sc% logT`, causing `rates_lib.f90:830` to return scor=0.
      modes = [extended_screening, salpeter_screening, chugunov_screening, other_screening]
      mnames = ['extended', 'salpeter', 'chugunov', 'other   ']
      rates_other_screening => my_other_screening

      ! 1. All 5 screening modes + make_screening_tables on basic.net + triple reactions
      call reset_clean_reverses()
      ierr_loc = 0
      h = alloc_net_handle(ierr_loc)
      call net_start_def(h, ierr_loc)
      call read_net_file('basic.net', h, ierr_loc)
      call net_finish_def(h, ierr_loc)
      call net_setup_tables(h, '', ierr_loc)
      call net_ptr(h, g, ierr_loc)
      ni = g% num_isos
      nr = g% num_reactions
      allocate(x(ni), y(ni), rf(nr), raw(nr), raw_dt(nr), raw_dd(nr), scr(nr), scr_dt(nr), scr_dd(nr))
      x = 1.0_dp / dble(ni)
      rf = 1.0_dp
      call basic_composition_info(ni, g% chem_id, x, xh, xhe, z, abar, zbar, z2bar, z53bar, ye, mass_corr, xsum)
      lt = 8.1_dp; lr = 5.5_dp; temp = exp10(lt); den = exp10(lr)

      ! Initialize n via net_get_rates_only, then test make_screening_tables directly
      call net_get_rates_only(h, n, ni, nr, x, temp, lt, den, lr, &
         abar, zbar, z2bar, ye, 0.5_dp, 0.0_dp, 0.0_dp, rf, 1.0_dp, &
         std_reaction_Qs, std_reaction_neuQs, extended_screening, ierr_loc)
      call make_screening_tables(n, ierr_loc)
      call r3(u, cnt, 'SCREEN', 'basic_mkscr', 'sc1_params', ierr_loc, &
         g% zs13(1), g% zhat(1), g% zhat2(1))
      call r3(u, cnt, 'SCREEN', 'basic_mkscr', 'sc1_more', ierr_loc, &
         g% lzav(1), g% aznut(1), g% zs13inv(1))

      raw = n% rate_raw(1:nr)
      raw_dt = n% rate_raw_dT(1:nr)
      raw_dd = n% rate_raw_dRho(1:nr)
      y = n% y(1:ni)

      do im = 1, 4
         call screen_net(g, ni, y, temp, den, lt, lr, .false., &
            raw, raw_dt, raw_dd, scr, scr_dt, scr_dd, modes(im), zbar, abar, z2bar, ye, ierr_loc)
         do k = 1, nr
            write(fld_s, '(A,I0)') 'r_', k
            call r3(u, cnt, 'SCREEN', 'basic_'//trim(mnames(im)), fld_s, ierr_loc, scr(k), scr_dt(k), scr_dd(k))
         end do
      end do

      ! logTcut_lo / logTcut_lim smooth cosine cutoff (mid-ramp, at lo, above lim)
      g% logTcut_lo = 7.9_dp
      g% logTcut_lim = 8.3_dp
      call screen_net(g, ni, y, temp, den, 8.1_dp, lr, .false., &
         raw, raw_dt, raw_dd, scr, scr_dt, scr_dd, chugunov_screening, zbar, abar, z2bar, ye, ierr_loc)
      do k = 1, min(nr, 12)
         write(fld_s, '(A,I0)') 'cut_mid_', k
         call r3(u, cnt, 'SCREEN', 'tcut_mid', fld_s, ierr_loc, scr(k), scr_dt(k), scr_dd(k))
      end do
      call screen_net(g, ni, y, exp10(7.85_dp), den, 7.85_dp, lr, .false., &
         raw, raw_dt, raw_dd, scr, scr_dt, scr_dd, chugunov_screening, zbar, abar, z2bar, ye, ierr_loc)
      call r3(u, cnt, 'SCREEN', 'tcut_lo', 'r_1', ierr_loc, scr(1), scr_dt(1), scr_dd(1))

      ! pp2 / pp3 rsum < 1d-50 synthetic edge (0.5 branch) on pp_extras.net
      call free_net_handle(h)
      deallocate(x, y, rf, raw, raw_dt, raw_dd, scr, scr_dt, scr_dd)

      ! 2. Clean combo branches across sagb_NeNa_MgAl.net + co_burn_extras.net + pp_extras.net
      call dump_screen_combo_net(u, cnt, 'sagb_combo', 'sagb_NeNa_MgAl.net', 8.8_dp, 4.0_dp, .false.)
      call dump_screen_combo_net(u, cnt, 'co_ext_combo', 'co_burn_extras.net', 9.2_dp, 5.5_dp, .false.)
      call dump_screen_combo_net(u, cnt, 'pp_tiny', 'pp_extras.net', 5.4_dp, 1.0_dp, .true.)
   end subroutine emit_screen_clean_section

   subroutine emit_screen_mutating_section(u, cnt)
      integer, intent(in) :: u
      integer, intent(inout) :: cnt
      call dump_screen_combo_net(u, cnt, 'm28_combo', 'mesa_28.net', 9.4_dp, 6.0_dp, .false.)
      call dump_screen_combo_net(u, cnt, 'm28_tiny', 'mesa_28.net', 5.4_dp, 1.0_dp, .true.)
   end subroutine emit_screen_mutating_section

   subroutine dump_screen_combo_net(u, cnt, cid_s, net_file, lt, lr, force_tiny_raw)
      integer, intent(in) :: u
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: cid_s, net_file
      real(dp), intent(in) :: lt, lr
      logical, intent(in) :: force_tiny_raw
      integer :: h, ierr_loc, ni, nr, k
      type(Net_General_Info), pointer :: g
      type(Net_Info) :: n
      real(dp), allocatable :: x(:), y(:), raw(:), raw_dt(:), raw_dd(:), scr(:), scr_dt(:), scr_dd(:)
      real(dp), allocatable, target :: rf(:)
      real(dp) :: xh, xhe, z, abar, zbar, z2bar, z53bar, ye, mass_corr, xsum, temp, den
      character(len=48) :: fld_s

      call reset_clean_reverses()
      ierr_loc = 0
      h = alloc_net_handle(ierr_loc)
      call net_start_def(h, ierr_loc)
      call read_net_file(trim(net_file), h, ierr_loc)
      call net_finish_def(h, ierr_loc)
      call net_setup_tables(h, '', ierr_loc)
      call net_ptr(h, g, ierr_loc)
      ni = g% num_isos; nr = g% num_reactions
      allocate(x(ni), y(ni), rf(nr), raw(nr), raw_dt(nr), raw_dd(nr), scr(nr), scr_dt(nr), scr_dd(nr))
      x = 1.0_dp / dble(ni); rf = 1.0_dp
      call basic_composition_info(ni, g% chem_id, x, xh, xhe, z, abar, zbar, z2bar, z53bar, ye, mass_corr, xsum)
      temp = exp10(lt); den = exp10(lr)
      call net_get_rates_only(h, n, ni, nr, x, temp, lt, den, lr, &
         abar, zbar, z2bar, ye, 0.0_dp, 0.0_dp, 0.0_dp, rf, 1.0_dp, &
         std_reaction_Qs, std_reaction_neuQs, extended_screening, ierr_loc)
      raw = n% rate_raw(1:nr); raw_dt = n% rate_raw_dT(1:nr); raw_dd = n% rate_raw_dRho(1:nr)
      y = n% y(1:ni)
      if (force_tiny_raw) then
         raw = 1.0d-120
         raw_dt = 2.0d-125
         raw_dd = 3.0d-125
      end if
      call screen_net(g, ni, y, temp, den, lt, lr, .false., &
         raw, raw_dt, raw_dd, scr, scr_dt, scr_dd, chugunov_screening, zbar, abar, z2bar, ye, ierr_loc)
      do k = 1, nr
         if (k <= 15 .or. mod(k, 7) == 0) then
            write(fld_s, '(A,I0)') 'scr_', k
            call r3(u, cnt, 'SCREEN', cid_s, fld_s, ierr_loc, scr(k), scr_dt(k), scr_dd(k))
         end if
      end do
      call free_net_handle(h)
      deallocate(x, y, rf, raw, raw_dt, raw_dd, scr, scr_dt, scr_dd)
   end subroutine dump_screen_combo_net

   subroutine dump_custom_screen_triples(u, cnt)
      integer, intent(in) :: u
      integer, intent(inout) :: cnt
      integer :: h, ierr_loc, ni, nr, k
      type(Net_General_Info), pointer :: g
      type(Net_Info) :: n
      real(dp), allocatable :: x(:), y(:), raw(:), raw_dt(:), raw_dd(:), scr(:), scr_dt(:), scr_dd(:)
      real(dp), allocatable, target :: rf(:)
      real(dp) :: xh, xhe, z, abar, zbar, z2bar, z53bar, ye, mass_corr, xsum, temp, den
      character(len=48) :: fld_s
      integer :: iso_list(8)

      ierr_loc = 0
      h = alloc_net_handle(ierr_loc)
      call net_start_def(h, ierr_loc)
      iso_list = [chem_get_iso_id('neut'), chem_get_iso_id('h1'), chem_get_iso_id('h2'), &
                  chem_get_iso_id('he3'), chem_get_iso_id('he4'), chem_get_iso_id('li7'), &
                  chem_get_iso_id('be7'), chem_get_iso_id('b8')]
      call net_add_isos(h, 8, iso_list, ierr_loc)
      ! Include triple neutral+p+x reaction and charged triple he4+he4+he4
      call net_add_iso(h, chem_get_iso_id('c12'), ierr_loc)
      call net_add_iso(h, chem_get_iso_id('n14'), ierr_loc)
      call net_add_iso(h, chem_get_iso_id('o16'), ierr_loc)
      call net_add_reaction(h, rates_reaction_id('r_neut_h1_h1_to_h1_h2'), ierr_loc)
      call net_add_reaction(h, rates_reaction_id('r_h1_h2_to_neut_h1_h1'), ierr_loc)
      call net_add_reaction(h, rates_reaction_id('r_he4_he4_he4_to_c12'), ierr_loc)
      call net_add_reaction(h, rates_reaction_id('r_c12_to_he4_he4_he4'), ierr_loc)
      call net_add_reaction(h, rates_reaction_id('r_he3_he3_to_h1_h1_he4'), ierr_loc)
      call net_add_reaction(h, rates_reaction_id('r_h1_h1_he4_to_he3_he3'), ierr_loc)
      call net_finish_def(h, ierr_loc)
      call net_setup_tables(h, '', ierr_loc)
      call net_ptr(h, g, ierr_loc)
      ni = g% num_isos; nr = g% num_reactions
      allocate(x(ni), y(ni), rf(nr), raw(nr), raw_dt(nr), raw_dd(nr), scr(nr), scr_dt(nr), scr_dd(nr))
      x = 1.0_dp / dble(ni); rf = 1.0_dp
      call basic_composition_info(ni, g% chem_id, x, xh, xhe, z, abar, zbar, z2bar, z53bar, ye, mass_corr, xsum)
      temp = exp10(8.4_dp); den = exp10(5.0_dp)
      call net_get_rates_only(h, n, ni, nr, x, temp, 8.4_dp, den, 5.0_dp, &
         abar, zbar, z2bar, ye, 0.2_dp, 0.0_dp, 0.0_dp, rf, 1.0_dp, &
         std_reaction_Qs, std_reaction_neuQs, salpeter_screening, ierr_loc)
      raw = n% rate_raw(1:nr); raw_dt = n% rate_raw_dT(1:nr); raw_dd = n% rate_raw_dRho(1:nr)
      y = n% y(1:ni)
      call screen_net(g, ni, y, temp, den, 8.4_dp, 5.0_dp, .false., &
         raw, raw_dt, raw_dd, scr, scr_dt, scr_dd, extended_screening, zbar, abar, z2bar, ye, ierr_loc)
      do k = 1, nr
         write(fld_s, '(A,I0)') 'tri_', k
         call r3(u, cnt, 'SCREEN', 'triples_ext', fld_s, ierr_loc, scr(k), scr_dt(k), scr_dd(k))
      end do
      call free_net_handle(h)
      deallocate(x, y, rf, raw, raw_dt, raw_dd, scr, scr_dt, scr_dd)
   end subroutine dump_custom_screen_triples

   ! -------------------------------------------------------------------------
   ! Section 4: WEAK (eval_ni56_ec_rate, eval_co56_ec_rate, eval1_weak_rate, get_weaklib_rates)
   ! -------------------------------------------------------------------------
   subroutine emit_weak_section(u, cnt)
      integer, intent(in) :: u
      integer, intent(inout) :: cnt
      real(dp) :: temps(5), rhos(3), etas(3), wfacs(4)
      real(dp) :: rate, drdt, drdd, q, qneu, dqndt, dqndd
      integer :: it, id, ie, iw, isuz, iecap, ierr_loc, ir_h1n, ir_ne20f20, ir_mg24na24, id_loc
      character(len=64) :: cid_s
      integer :: h, ni, nr, k
      type(Net_General_Info), pointer :: g
      type(Net_Info), allocatable :: n
      real(dp), allocatable :: x(:)
      real(dp), allocatable, target :: rf(:)
      real(dp) :: xh, xhe, z, abar, zbar, z2bar, z53bar, ye, mc, xs

      temps = [5.0d6, 1.5d7, 6.8d7, 5.0d8, 4.0d9]
      rhos  = [1.0d2, 1.0d6, 1.0d9]
      etas  = [-5.0_dp, 1.0_dp, 28.0_dp]
      wfacs = [0.0_dp, 0.5_dp, 1.0_dp, 2.0_dp]

      ir_h1n      = rates_reaction_id('r_h1_wk_neut')
      ir_ne20f20  = rates_reaction_id('r_ne20_wk_f20')
      ir_mg24na24 = rates_reaction_id('r_mg24_wk_na24')

      do isuz = 0, 1
         use_suzuki_tables = (isuz == 1)
         do iecap = 0, 1
            do_ecapture = (iecap == 1)
            do it = 1, 5
               do id = 1, 3
                  ie = id
                  iw = mod(it + id - 2, 4) + 1
                  ierr_loc = 0
                  call eval_ni56_ec_rate(temps(it), rhos(id), 0.5_dp, etas(ie), 20.0_dp, &
                     wfacs(iw), rate, drdt, drdd, q, qneu, ierr_loc)
                  write(cid_s, '(A,I0,A,I0,A,I0,A,I0)') 'ni56_s', isuz, '_e', iecap, '_t', it, '_d', id
                  call r3(u, cnt, 'WEAK', cid_s, 'rate_d', ierr_loc, rate, drdt, drdd)
                  call r3(u, cnt, 'WEAK', cid_s, 'qq', ierr_loc, q, qneu, 0.0_dp)

                  call eval_co56_ec_rate(temps(it), rhos(id), 0.5_dp, etas(ie), 20.0_dp, &
                     wfacs(iw), rate, drdt, drdd, q, qneu, ierr_loc)
                  write(cid_s, '(A,I0,A,I0,A,I0,A,I0)') 'co56_s', isuz, '_e', iecap, '_t', it, '_d', id
                  call r3(u, cnt, 'WEAK', cid_s, 'rate_d', ierr_loc, rate, drdt, drdd)
                  call r3(u, cnt, 'WEAK', cid_s, 'qq', ierr_loc, q, qneu, 0.0_dp)

                  id_loc = get_weak_rate_id('h1', 'neut')
                  call eval1_weak_rate(id_loc, ir_h1n, temps(it), 0.5_dp, rhos(id), etas(ie), 20.0_dp, &
                     wfacs(iw), rate, drdt, drdd, q, qneu, dqndt, dqndd, ierr_loc)
                  write(cid_s, '(A,I0,A,I0,A,I0,A,I0)') 'w1_h1n_s', isuz, '_e', iecap, '_t', it, '_d', id
                  call r3(u, cnt, 'WEAK', cid_s, 'rate_d', ierr_loc, rate, drdt, drdd)
                  call r3(u, cnt, 'WEAK', cid_s, 'q_dq', ierr_loc, q, qneu, dqndt)
                  call r1(u, cnt, 'WEAK', cid_s, 'dqndd', ierr_loc, dqndd)

                  ! Omit `eval1_weak_rate(..., do_ecapture=.true.)` on ne20->f20 & mg24->na24:
                  ! upstream `net/private/net_derivs.f90:1597-1647` passes uninitialized `cc_info` (#894).
                  if (iecap == 0) then
                     id_loc = get_weak_rate_id('ne20', 'f20')
                     call eval1_weak_rate(id_loc, ir_ne20f20, temps(it), 0.5_dp, rhos(id), etas(ie), 20.0_dp, &
                        wfacs(iw), rate, drdt, drdd, q, qneu, dqndt, dqndd, ierr_loc)
                     write(cid_s, '(A,I0,A,I0,A,I0,A,I0)') 'w1_ne20_s', isuz, '_e', iecap, '_t', it, '_d', id
                     call r3(u, cnt, 'WEAK', cid_s, 'rate_d', ierr_loc, rate, drdt, drdd)
                     call r3(u, cnt, 'WEAK', cid_s, 'q_dq', ierr_loc, q, qneu, dqndt)
                     call r1(u, cnt, 'WEAK', cid_s, 'dqndd', ierr_loc, dqndd)

                     id_loc = get_weak_rate_id('mg24', 'na24')
                     call eval1_weak_rate(id_loc, ir_mg24na24, temps(it), 0.5_dp, rhos(id), etas(ie), 20.0_dp, &
                        wfacs(iw), rate, drdt, drdd, q, qneu, dqndt, dqndd, ierr_loc)
                     write(cid_s, '(A,I0,A,I0,A,I0,A,I0)') 'w1_mg24_s', isuz, '_e', iecap, '_t', it, '_d', id
                     call r3(u, cnt, 'WEAK', cid_s, 'rate_d', ierr_loc, rate, drdt, drdd)
                     call r3(u, cnt, 'WEAK', cid_s, 'q_dq', ierr_loc, q, qneu, dqndt)
                     call r1(u, cnt, 'WEAK', cid_s, 'dqndd', ierr_loc, dqndd)
                  end if
               end do
            end do
         end do
      end do

      ! get_weaklib_rates directly on cno_extras_o18_to_mg26_plus_fe56.net + weak_rate_factor < 1 vs > 1
      call reset_clean_reverses()
      ierr_loc = 0
      h = alloc_net_handle(ierr_loc)
      call net_start_def(h, ierr_loc)
      call read_net_file('cno_extras_o18_to_mg26_plus_fe56.net', h, ierr_loc)
      call net_finish_def(h, ierr_loc)
      call net_setup_tables(h, '', ierr_loc)
      call net_ptr(h, g, ierr_loc)
      ni = g% num_isos; nr = g% num_reactions
      allocate(x(ni), rf(nr), n)
      x = 1.0_dp / dble(ni); rf = 1.0_dp
      call basic_composition_info(ni, g% chem_id, x, xh, xhe, z, abar, zbar, z2bar, z53bar, ye, mc, xs)

      do iw = 1, 2
         use_suzuki_tables = (iw == 2)
         do_ecapture = (iw == 2)
         call net_get_rates_only(h, n, ni, nr, x, 1.2d9, log10(1.2d9), 5.0d8, log10(5.0d8), &
            abar, zbar, z2bar, ye, 24.0_dp, -12.0_dp, 5.0_dp, rf, &
            merge(0.6_dp, 1.5_dp, iw == 1), std_reaction_Qs, std_reaction_neuQs, &
            extended_screening, ierr_loc)
         call get_weaklib_rates(n, ierr_loc)
         do k = 1, min(g% num_wk_reactions, 20)
            write(cid_s, '(A,I0,A,I0)') 'wklib_w', iw, '_k', k
            call r3(u, cnt, 'WEAK', cid_s, 'lam', ierr_loc, &
               n% lambda(k), n% dlambda_dlnT(k), n% dlambda_dlnRho(k))
            call r3(u, cnt, 'WEAK', cid_s, 'qq', ierr_loc, &
               n% Q(k), n% Qneu(k), n% dQneu_dlnT(k))
         end do
      end do
      use_suzuki_tables = .false.
      do_ecapture = .false.
      deallocate(n)
      call free_net_handle(h)
      deallocate(x, rf)
   end subroutine emit_weak_section

   ! -------------------------------------------------------------------------
   ! Section 5: DERIVS (net_eval, net_derivs, net_derivs_support, net_get* variants)
   ! -------------------------------------------------------------------------
   subroutine emit_derivs_clean_section(u, cnt)
      integer, intent(in) :: u
      integer, intent(inout) :: cnt
      integer :: h, ierr_loc, ni, nr, k
      type(Net_General_Info), pointer :: g
      type(Net_Info), allocatable :: n
      real(dp), allocatable :: x(:)
      real(dp), allocatable, target :: rf(:)
      real(dp) :: edges_x(10)
      character(len=64) :: cid_s

      ! 1. set_molar_abundances direct edge tests on basic.net
      call reset_clean_reverses()
      ierr_loc = 0
      h = alloc_net_handle(ierr_loc)
      call net_start_def(h, ierr_loc)
      call read_net_file('basic.net', h, ierr_loc)
      call net_finish_def(h, ierr_loc)
      call net_setup_tables(h, '', ierr_loc)
      call net_ptr(h, g, ierr_loc)
      ni = g% num_isos; nr = g% num_reactions
      allocate(x(ni), rf(nr), n)
      x = 1.0_dp / dble(ni); rf = 1.0_dp
      call net_get_rates_only(h, n, ni, nr, x, 1.0d8, 8.0_dp, 100.0_dp, 2.0_dp, &
         1.5_dp, 1.2_dp, 2.0_dp, 0.8_dp, 0.0_dp, 0.0_dp, 0.0_dp, rf, 1.0_dp, &
         std_reaction_Qs, std_reaction_neuQs, extended_screening, ierr_loc)
      edges_x = [0.0_dp, fb(BITS_NEG_ZERO), -1.0_dp, 1.0d-300, 0.25_dp, &
                 1.0_dp, 1.5_dp, fb(BITS_POS_INF), fb(BITS_POS_QNAN), fb(BITS_NEG_QNAN)]
      do k = 1, 10
         n% x(1:ni) = edges_x(mod(k - 1, 10) + 1)
         if (ni >= 8) then
            n% x(1) = edges_x(k)
            n% x(2) = edges_x(mod(k, 10) + 1)
         end if
         call set_molar_abundances(n, .false., ierr_loc)
         write(cid_s, '(A,I0)') 'molar_edge_', k
         call r3(u, cnt, 'DERIVS', cid_s, 'y123', ierr_loc, n% y(1), n% y(2), n% y(3))
      end do
      call free_net_handle(h)
      deallocate(x, rf, n)

      ! 2. Clean DERIVS nets (j=2,3,4; no add_isos_and_reactions)
      call run_derivs_net_grid(u, cnt, 2, 'cno_extras_o18_to_mg26_plus_fe56.net')
      call run_derivs_net_grid(u, cnt, 3, 'co_burn_extras.net')
      call run_derivs_net_grid(u, cnt, 4, 'sagb_NeNa_MgAl.net')
   end subroutine emit_derivs_clean_section

   subroutine emit_derivs_mutating_section(u, cnt)
      integer, intent(in) :: u
      integer, intent(inout) :: cnt
      call run_derivs_net_grid(u, cnt, 1, 'h_burn.net')
      call dump_custom_screen_triples(u, cnt)
      call run_derivs_net_grid(u, cnt, 5, 'mesa_45.net')
   end subroutine emit_derivs_mutating_section

   subroutine run_derivs_net_grid(u, cnt, j, net_file)
      integer, intent(in) :: u, j
      integer, intent(inout) :: cnt
      character(len=*), intent(in) :: net_file
      integer :: h, ierr_loc, ni, nr, k, ilt, ilr, ifl
      type(Net_General_Info), pointer :: g
      type(Net_Info), allocatable :: n
      real(dp), allocatable :: x(:), d_eps_nuc_dx(:), dxdt(:), d_dxdt_dRho(:), d_dxdt_dT(:), d_dxdt_dx(:, :)
      real(dp), allocatable, target :: rf(:), rqs(:), rnqs(:), aqs(:), anqs(:)
      logical, allocatable, target :: from_wk(:), deriv_flgs_data(:)
      real(dp), pointer :: p_aqs(:), p_anqs(:)
      logical, pointer :: deriv_flgs(:), p_fwk(:)
      real(dp) :: eps_nuc_cats(num_categories)
      real(dp) :: eps_nuc, deps_drho, deps_dt, eps_neu
      real(dp) :: xh, xhe, z, abar, zbar, z2bar, z53bar, ye, mc, xs, lt, lr, temp, rho
      real(qp), allocatable :: qdydt(:, :)
      real(qp) :: qeps(num_rvs)
      character(len=64) :: cid_s, fld_s
      real(dp), parameter :: lts(6) = [4.8_dp, 5.30102999566398_dp, 7.6_dp, 8.7_dp, 9.6_dp, 10.15_dp]
      real(dp), parameter :: lrs(4) = [-2.0_dp, 2.0_dp, 6.0_dp, 9.0_dp]

      call reset_clean_reverses()
      ierr_loc = 0
      h = alloc_net_handle(ierr_loc)
      call net_start_def(h, ierr_loc)
      call read_net_file(trim(net_file), h, ierr_loc)
      call net_finish_def(h, ierr_loc)
      call net_setup_tables(h, '', ierr_loc)
      call net_ptr(h, g, ierr_loc)
      ni = g% num_isos; nr = g% num_reactions
      allocate(n, x(ni), rf(nr), rqs(rates_reaction_id_max), rnqs(rates_reaction_id_max), &
         aqs(nr), anqs(nr), from_wk(nr), d_eps_nuc_dx(ni), dxdt(ni), &
         d_dxdt_dRho(ni), d_dxdt_dT(ni), d_dxdt_dx(ni, ni), qdydt(num_rvs, ni))

      do k = 1, ni
         x(k) = dble(mod(k * 7 + j, 19) + 1)
      end do
      x = x / sum(x)
      do k = 1, nr
         rf(k) = 0.75_dp + 0.05_dp * dble(mod(k, 7))
      end do
      if (g% net_reaction(ir34_pp2) > 0 .and. g% net_reaction(ir34_pp3) > 0) then
         rf(g% net_reaction(ir34_pp2)) = 1.15_dp
         rf(g% net_reaction(ir34_pp3)) = 1.15_dp
      end if
      call basic_composition_info(ni, g% chem_id, x, xh, xhe, z, abar, zbar, z2bar, z53bar, ye, mc, xs)
      rqs = std_reaction_Qs
      rnqs = std_reaction_neuQs
      ! Perturb a few Q values for net_get_with_Qs verification
      rqs(g% reaction_id(1))  = rqs(g% reaction_id(1)) * 1.05_dp
      rnqs(g% reaction_id(1)) = rnqs(g% reaction_id(1)) + 0.02_dp

         do ilt = 1, 6
            lt = lts(ilt)
            temp = exp10(lt)
            ilr = mod(ilt + j - 2, 4) + 1
            lr = lrs(ilr)
            rho = exp10(lr)
            ifl = merge(1, 0, mod(ilt + j, 2) == 0)
            g% use_3a_fl87 = (ifl == 1)
            use_suzuki_tables = (j == 2 .and. ilt >= 4)

            write(cid_s, '(A,I0,A,I0,A,I0)') 'net', j, '_t', ilt, '_fl', ifl

            p_aqs => aqs; p_anqs => anqs; p_fwk => from_wk
            ! net_get_with_Qs (full Jacobian + actual_Qs/from_weaklib + unpack_for_export + store_partials)
            call net_get_with_Qs(h, .false., n, ni, nr, x, temp, lt, rho, lr, &
               abar, zbar, z2bar, ye, 1.5_dp, -0.4_dp, 0.3_dp, rf, &
               merge(0.7_dp, 1.2_dp, ilt <= 3), rqs, rnqs, &
               eps_nuc, deps_drho, deps_dt, d_eps_nuc_dx, dxdt, d_dxdt_dRho, d_dxdt_dT, d_dxdt_dx, &
               chugunov_screening, eps_nuc_cats, eps_neu, p_aqs, p_anqs, p_fwk, ierr_loc)

            call r3(u, cnt, 'DERIVS', cid_s, 'eps', ierr_loc, eps_nuc, deps_dt, deps_drho)
            call r1(u, cnt, 'DERIVS', cid_s, 'neu', ierr_loc, eps_neu)
            call r3(u, cnt, 'DERIVS', cid_s, 'cats_012', 0, eps_nuc_cats(1), eps_nuc_cats(2), eps_nuc_cats(3))
            do k = 1, min(ni, 8)
               write(fld_s, '(A,I0)') 'iso_', k
               call r3(u, cnt, 'DERIVS', cid_s, fld_s, 0, dxdt(k), d_dxdt_dT(k), d_dxdt_dRho(k))
               call r1(u, cnt, 'DERIVS', cid_s, trim(fld_s)//'_deps', 0, d_eps_nuc_dx(k))
            end do
            call r3(u, cnt, 'DERIVS', cid_s, 'jac_diag', 0, &
               d_dxdt_dx(1, 1), d_dxdt_dx(min(ni, 2), min(ni, 2)), d_dxdt_dx(ni, ni))
            call r3(u, cnt, 'DERIVS', cid_s, 'aqs_1', 0, &
               aqs(1), anqs(1), merge(1.0_dp, 0.0_dp, from_wk(1)))
            call r3(u, cnt, 'DERIVS', cid_s, 'rates_1', 0, &
               n% rate_raw(1), n% rate_screened(1), n% eps_nuc_rate(1))

            ! net_get_rates_only + net_get_symbolic_d_dxdt_dx on select points
            if (ilt == 3 .or. ilt == 5) then
               call net_get_rates_only(h, n, ni, nr, x, temp, lt, rho, lr, &
                  abar, zbar, z2bar, ye, 1.5_dp, -0.4_dp, 0.3_dp, rf, 1.0_dp, &
                  rqs, rnqs, extended_screening, ierr_loc)
               call r3(u, cnt, 'DERIVS', trim(cid_s)//'_ro', 'r1_last', ierr_loc, &
                  n% rate_raw(1), n% rate_screened(1), n% rate_screened(nr))

               call net_get_symbolic_d_dxdt_dx(h, n, ni, nr, x, temp, lt, rho, lr, &
                  abar, zbar, z2bar, ye, 1.5_dp, -0.4_dp, 0.3_dp, rf, 1.0_dp, rqs, rnqs, &
                  eps_nuc, deps_drho, deps_dt, d_eps_nuc_dx, dxdt, d_dxdt_dRho, d_dxdt_dT, d_dxdt_dx, &
                  extended_screening, eps_nuc_cats, eps_neu, ierr_loc)
               call r3(u, cnt, 'DERIVS', trim(cid_s)//'_sym', 'j11_1n_nn', ierr_loc, &
                  d_dxdt_dx(1, 1), d_dxdt_dx(1, ni), d_dxdt_dx(ni, ni))
            end if
         end do

         ! Direct get_derivs (both just_dxdt=T and F) & update_special_rates & do_in_out / do_in_out_neu
         if (j == 1) then
            g% use_3a_fl87 = .true.
            call net_get_rates_only(h, n, ni, nr, x, 2.0d8, log10(2.0d8), 1.0d5, 5.0_dp, &
               abar, zbar, z2bar, ye, 0.0_dp, 0.0_dp, 0.0_dp, rf, 1.0_dp, &
               rqs, rnqs, extended_screening, ierr_loc)
            n% d_eps_nuc_dy(1:ni) = 0.0_dp; n% d_dydt_dy(1:ni, 1:ni) = 0.0_dp
            n% eps_nuc_categories = 0.0_dp; n% eps_neu_total = 0.0_dp
            qdydt = 0.0_qp; qeps = 0.0_qp
            call get_derivs(n, qdydt, qeps, 0.0_dp, ye, log10(2.0d8), 2.0d8, 1.0d5, &
               abar, zbar, nr, rf, .false., .false., ierr_loc)
            call r3(u, cnt, 'DERIVS', 'direct_get_derivs', 'qeps', ierr_loc, &
               real(qeps(1), dp), real(qeps(2), dp), real(qeps(3), dp))
            call r3(u, cnt, 'DERIVS', 'direct_get_derivs', 'dy1', 0, &
               real(qdydt(1, 1), dp), real(qdydt(2, 1), dp), real(qdydt(3, 1), dp))
            call r3(u, cnt, 'DERIVS', 'direct_get_derivs', 'depsdy', 0, &
               n% d_eps_nuc_dy(1), n% d_dydt_dy(1, 1), n% eps_neu_total)

            ! Direct do_in_out and do_in_out_neu (both normal & r < 1d-99 cutoff)
            allocate(deriv_flgs_data(nr))
            deriv_flgs_data = .false.
            deriv_flgs => deriv_flgs_data
            n% reaction_Qs => rqs
            n% reaction_neuQs => rnqs
            qdydt = 0.0_qp; qeps = 0.0_qp
            n% eps_nuc_categories = 0.0_dp; n% eps_neu_total = 0.0_dp
            n% d_eps_nuc_dy(1:ni) = 0.0_dp; n% d_dydt_dy(1:ni, 1:ni) = 0.0_dp
            call do_in_out(n, qdydt, qeps, 1, 0.25_dp, 2, [1, 2, 0], [1.0_dp, 1.0_dp, 0.0_dp], &
               1, [3, 0, 0], [1.0_dp, 0.0_dp, 0.0_dp], [1, 2, 0], [0.5_dp, 0.5_dp, 0.0_dp], &
               deriv_flgs, .false., .false.)
            call r3(u, cnt, 'DERIVS', 'do_in_out_dir', 'qeps', 0, &
               real(qeps(1), dp), real(qeps(2), dp), real(qeps(3), dp))
            call r3(u, cnt, 'DERIVS', 'do_in_out_dir', 'dy_1_3', 0, &
               real(qdydt(1, 1), dp), real(qdydt(1, 3), dp), n% d_dydt_dy(1, 2))
            call do_in_out_neu(n, qdydt, qeps, 1, 1.0d-100, 1, [1, 0, 0], [1.0_dp, 0.0_dp, 0.0_dp], &
               1, [1, 0, 0], [1.0_dp, 0.0_dp, 0.0_dp], [1, 0, 0], [1.0_dp, 0.0_dp, 0.0_dp], &
               1.5_dp, 0.4_dp, 0.01_dp, 0.02_dp, deriv_flgs, .false., .false.)
            call r3(u, cnt, 'DERIVS', 'do_in_out_neu_floor', 'rates', 0, &
               n% raw_rate(1), n% screened_rate(1), n% eps_nuc_rate(1))
            deallocate(deriv_flgs_data)
         end if

      use_suzuki_tables = .false.
      deallocate(n)
      call free_net_handle(h)
      deallocate(x, rf, rqs, rnqs, aqs, anqs, from_wk, d_eps_nuc_dx, dxdt, d_dxdt_dRho, d_dxdt_dT, d_dxdt_dx, qdydt)
   end subroutine run_derivs_net_grid

   ! -------------------------------------------------------------------------
   ! Section 6: APPROX21 (all 29 routines in net_approx21.f90 + net_eval paths)
   ! -------------------------------------------------------------------------
   subroutine emit_approx21_section(u, cnt)
      integer, intent(in) :: u
      integer, intent(inout) :: cnt
      character(len=32), parameter :: a21_nets(3) = [ &
         'approx21.net                 ', &
         'approx21_plus_co56.net       ', &
         'approx21_cr60_plus_co56.net  ']
      integer :: inet, it, j, k, h, ierr_loc, ni, nr, tot_r
      type(Net_General_Info), pointer :: g
      type(Net_Info), allocatable :: n
      real(dp), allocatable :: x(:)
      real(dp), allocatable, target :: rf(:), rqs(:), rnqs(:), aqs(:), anqs(:)
      real(dp), pointer :: p_aqs(:), p_anqs(:)
      logical, pointer :: p_fwk(:)
      real(dp), allocatable :: d_eps_nuc_dx(:), dxdt(:), d_dxdt_dRho(:), d_dxdt_dT(:), d_dxdt_dx(:, :)
      real(dp), allocatable :: rat0(:), drdt(:), drdd(:), dr1(:), dr2(:), y(:), dydt1(:), dydt2(:)
      real(dp), allocatable :: dfdy(:, :), dfdt(:), dfdrho(:), deps_dy(:), depstot_dy(:)
      logical, allocatable, target :: from_wk(:)
      real(dp) :: eps_nuc_cats(num_categories), eps_nuc, deps_dt, deps_drho, eps_neu, eps_tot
      real(dp) :: qt_fe56ec, qn_fe56ec, fii, xh, xhe, z, abar, zbar, z2bar, z53bar, ye, mc, xs
      real(dp) :: temp, rho, lt, lr, eta, conv_3a
      character(len=64) :: cid_s, fld_s
      real(dp), parameter :: lts(5) = [7.8_dp, 8.9_dp, 9.477121254719663_dp, 9.6_dp, 9.85_dp]
      real(dp), parameter :: lrs(5) = [2.0_dp, 5.5_dp, 6.5_dp, 7.2_dp, 8.4_dp]

      do inet = 1, 3
         call reset_clean_reverses()
         ierr_loc = 0
         h = alloc_net_handle(ierr_loc)
         call net_start_def(h, ierr_loc)
         call read_net_file(trim(a21_nets(inet)), h, ierr_loc)
         call mark_approx21(h, ierr_loc)
         call net_finish_def(h, ierr_loc)
         call net_setup_tables(h, '', ierr_loc)
         call net_ptr(h, g, ierr_loc)
         ni = g% num_isos; nr = g% num_reactions
         tot_r = a21_num_reactions(g% add_co56_to_approx21)
         call set_approx21(h, ierr_loc)

         allocate(n, x(ni), rf(nr), rqs(rates_reaction_id_max), rnqs(rates_reaction_id_max), &
            aqs(nr), anqs(nr), from_wk(nr), d_eps_nuc_dx(ni), dxdt(ni), d_dxdt_dRho(ni), &
            d_dxdt_dT(ni), d_dxdt_dx(ni, ni), rat0(tot_r), drdt(tot_r), drdd(tot_r), &
            dr1(tot_r), dr2(tot_r), y(ni), dydt1(ni), dydt2(ni), dfdy(ni, ni), &
            dfdt(ni), dfdrho(ni), deps_dy(ni), depstot_dy(ni))

         do k = 1, ni
            x(k) = 1.0_dp / dble(ni) + 0.002_dp * dble(k - ni/2)
         end do
         x = max(1.0d-4, x)
         x = x / sum(x)
         rf = 1.0_dp
         rqs = std_reaction_Qs; rnqs = std_reaction_neuQs
         call basic_composition_info(ni, g% chem_id, x, xh, xhe, z, abar, zbar, z2bar, z53bar, ye, mc, xs)

         ! Check get_Qs_rfe56ec directly
         n% g => g
         n% reaction_Qs => rqs
         n% reaction_neuQs => rnqs
         call get_Qs_rfe56ec(n, qt_fe56ec, qn_fe56ec)
         write(cid_s, '(A,I0)') 'a21_qs_', inet
         call r3(u, cnt, 'APPROX21', cid_s, 'rfe56ec_q', 0, qt_fe56ec, qn_fe56ec, dble(g% fe56ec_n_neut))

         do it = 1, 5
            lt = lts(it); lr = lrs(it)
            temp = exp10(lt); rho = exp10(lr)
            eta = merge(-2.0_dp, 4.5_dp, it <= 2)
            g% use_3a_fl87 = (mod(it + inet, 2) == 0)

            write(cid_s, '(A,I0,A,I0)') 'a21_n', inet, '_t', it
            p_aqs => aqs; p_anqs => anqs; p_fwk => from_wk
            ! 1. Full eval_net via net_get_with_Qs (exercises eval_net_approx21_procs, approx21_rates, get_approx21_eps_info, etc.)
            call net_get_with_Qs(h, .false., n, ni, nr, x, temp, lt, rho, lr, &
               abar, zbar, z2bar, ye, eta, 0.2_dp, 0.1_dp, rf, &
               merge(0.5_dp, 1.4_dp, it <= 3), rqs, rnqs, &
               eps_nuc, deps_drho, deps_dt, d_eps_nuc_dx, dxdt, d_dxdt_dRho, d_dxdt_dT, d_dxdt_dx, &
               chugunov_screening, eps_nuc_cats, eps_neu, p_aqs, p_anqs, p_fwk, ierr_loc)

            call r3(u, cnt, 'APPROX21', cid_s, 'eps', ierr_loc, eps_nuc, deps_dt, deps_drho)
            call r1(u, cnt, 'APPROX21', cid_s, 'neu', ierr_loc, eps_neu)
            call r3(u, cnt, 'APPROX21', cid_s, 'cats_pp_cno_3a', 0, &
               eps_nuc_cats(1), eps_nuc_cats(2), eps_nuc_cats(3))
            do k = 1, ni
               if (k <= 6 .or. k >= ni - 3) then
                  write(fld_s, '(A,I0)') 'iso_', k
                  call r3(u, cnt, 'APPROX21', cid_s, fld_s, 0, dxdt(k), d_dxdt_dT(k), d_dxdt_dRho(k))
                  call r1(u, cnt, 'APPROX21', cid_s, trim(fld_s)//'_deps', 0, d_eps_nuc_dx(k))
               end if
            end do
            call r3(u, cnt, 'APPROX21', cid_s, 'jac_corner', 0, &
               d_dxdt_dx(1, 1), d_dxdt_dx(ni, 1), d_dxdt_dx(ni, ni))

            ! 2. Direct approx21_dydt (deriva=F & T), approx21_dfdy, approx21_dfdT_dfdRho,
            !    approx21_eval_PPII_fraction, get_approx21_eps_info (do_cats=F), approx21_d_epsneu_dy
            y = n% y(1:ni)
            rat0 = n% rate_screened(1:tot_r)
            drdt = n% rate_screened_dT(1:tot_r)
            drdd = n% rate_screened_dRho(1:tot_r)
            dr1 = 0.0_dp; dr2 = 0.0_dp
            conv_3a = Qconv * std_reaction_Qs(g% reaction_id(1)) ! matches eval_net when ir3a queried
            do k = 1, nr
               if (reaction_Name(g% reaction_id(k)) == 'r_he4_he4_he4_to_c12') &
                  conv_3a = Qconv * std_reaction_Qs(g% reaction_id(k))
            end do
            call approx21_special_reactions(temp, rho, abar, zbar, y, g% use_3a_fl87, conv_3a, &
               rat0, drdt, drdd, dr1, dr2, g% add_co56_to_approx21, ierr_loc)

            dydt1 = 0.0_dp; dydt2 = 0.0_dp
            call approx21_dydt(y, rat0, rat0, dydt1, .false., g% fe56ec_fake_factor, &
               g% min_T_for_fe56ec_fake_factor, g% fe56ec_n_neut, temp, rho, g% add_co56_to_approx21, ierr_loc)
            call approx21_dydt(y, drdt, rat0, dydt2, .true., g% fe56ec_fake_factor, &
               g% min_T_for_fe56ec_fake_factor, g% fe56ec_n_neut, temp, rho, g% add_co56_to_approx21, ierr_loc)

            dfdy = 0.0_dp
            call approx21_dfdy(y, dfdy, g% fe56ec_fake_factor, g% min_T_for_fe56ec_fake_factor, &
               g% fe56ec_n_neut, rat0, drdt, drdd, dr1, dr2, temp, g% add_co56_to_approx21, ierr_loc)

            dfdt = 0.0_dp; dfdrho = 0.0_dp; depstot_dy = 0.0_dp
            call approx21_dfdT_dfdRho(y, g% mion, dfdy, rat0, drdt, drdd, g% fe56ec_fake_factor, &
               g% min_T_for_fe56ec_fake_factor, g% fe56ec_n_neut, temp, rho, &
               dfdt, dfdrho, depstot_dy, g% add_co56_to_approx21, ierr_loc)

            fii = approx21_eval_PPII_fraction(y, rat0)
            call get_approx21_eps_info(n, dydt1, rat0, .false., eps_tot, eps_neu, g% add_co56_to_approx21, ierr_loc)
            deps_dy = 0.0_dp
            call approx21_d_epsneu_dy(y, rat0, &
               std_reaction_neuQs(rates_reaction_id('rpp_to_he3')), &
               std_reaction_neuQs(rates_reaction_id('r34_pp2')), &
               std_reaction_neuQs(rates_reaction_id('r34_pp3')), &
               std_reaction_neuQs(rates_reaction_id('rc12_to_n14')), &
               std_reaction_neuQs(rates_reaction_id('rn14_to_c12')), &
               std_reaction_neuQs(rates_reaction_id('ro16_to_n14')), &
               deps_dy, g% add_co56_to_approx21, ierr_loc)

            call r3(u, cnt, 'APPROX21', trim(cid_s)//'_dir', 'fii_epstot_neu', ierr_loc, fii, eps_tot, eps_neu)
            call r3(u, cnt, 'APPROX21', trim(cid_s)//'_dir', 'dydt1_123', 0, dydt1(1), dydt1(2), dydt1(3))
            call r3(u, cnt, 'APPROX21', trim(cid_s)//'_dir', 'dydt2_123', 0, dydt2(1), dydt2(2), dydt2(3))
            call r3(u, cnt, 'APPROX21', trim(cid_s)//'_dir', 'dfdt_rho_tot_1', 0, dfdt(1), dfdrho(1), depstot_dy(1))
            call r3(u, cnt, 'APPROX21', trim(cid_s)//'_dir', 'depsneu_123', 0, deps_dy(1), deps_dy(2), deps_dy(4))

            ! Direct approx21_weak_rates
            rat0 = 0.0_dp; drdt = 0.0_dp; drdd = 0.0_dp
            call approx21_weak_rates(y, rat0, drdt, drdd, temp, rho, ye, eta, zbar, &
               merge(0.5_dp, 1.4_dp, it <= 3), g% add_co56_to_approx21, ierr_loc)
            call r3(u, cnt, 'APPROX21', trim(cid_s)//'_wkr', 'wk_tail3', ierr_loc, &
               rat0(tot_r - 2), rat0(tot_r - 1), rat0(tot_r))
         end do

         ! Synthetic edge cases for approx21_pa_pg_fractions (tot <= 1d-30 gives -0.0 in dratrawdt(ifg))
         ! and beta-cap trigger + PPII < 1d-50
         rat0 = 1.0d-40; drdt = 0.0_dp; drdd = 0.0_dp
         call approx21_pa_pg_fractions(rat0, drdt, drdd, ierr_loc)
         fii = approx21_eval_PPII_fraction(y, rat0)
         write(cid_s, '(A,I0,A)') 'a21_n', inet, '_edge_pgpa'
         call r3(u, cnt, 'APPROX21', cid_s, 'fii_05', ierr_loc, fii, rat0(nr+1), drdt(nr+1))

         ! Synthetic large y/rat0 to trigger all 3 beta caps in approx21_special_reactions
         y = 0.02_dp; rat0 = 100.0_dp; drdt = 1.0_dp; drdd = 2.0_dp; dr1 = 0.0_dp; dr2 = 0.0_dp
         call approx21_special_reactions(3.0d9, 1.0d7, abar, zbar, y, .false., 1.0_dp, &
            rat0, drdt, drdd, dr1, dr2, g% add_co56_to_approx21, ierr_loc)
         write(cid_s, '(A,I0,A)') 'a21_n', inet, '_edge_bcap'
         call r3(u, cnt, 'APPROX21', cid_s, 'r1_dr1_dt', ierr_loc, rat0(1), dr1(1), drdt(1))

         ! Check net_get_rates_only + net_get_symbolic_d_dxdt_dx on approx21
         call net_get_rates_only(h, n, ni, nr, x, exp10(8.9_dp), 8.9_dp, exp10(5.5_dp), 5.5_dp, &
            abar, zbar, z2bar, ye, 0.0_dp, 0.0_dp, 0.0_dp, rf, 1.0_dp, &
            rqs, rnqs, extended_screening, ierr_loc)
         call r3(u, cnt, 'APPROX21', trim(a21_nets(inet))//'_ro', 'r_1_end', ierr_loc, &
            n% rate_raw(1), n% rate_screened(1), n% rate_screened(nr))

         call net_get_symbolic_d_dxdt_dx(h, n, ni, nr, x, exp10(8.9_dp), 8.9_dp, exp10(5.5_dp), 5.5_dp, &
            abar, zbar, z2bar, ye, 0.0_dp, 0.0_dp, 0.0_dp, rf, 1.0_dp, rqs, rnqs, &
            eps_nuc, deps_drho, deps_dt, d_eps_nuc_dx, dxdt, d_dxdt_dRho, d_dxdt_dT, d_dxdt_dx, &
            extended_screening, eps_nuc_cats, eps_neu, ierr_loc)
         call r3(u, cnt, 'APPROX21', trim(a21_nets(inet))//'_sym', 'j11_end', ierr_loc, &
            d_dxdt_dx(1, 1), d_dxdt_dx(ni, 1), d_dxdt_dx(ni, ni))

         deallocate(n)
         call free_net_handle(h)
         deallocate(x, rf, rqs, rnqs, aqs, anqs, from_wk, d_eps_nuc_dx, dxdt, d_dxdt_dRho, &
            d_dxdt_dT, d_dxdt_dx, rat0, drdt, drdd, dr1, dr2, y, dydt1, dydt2, dfdy, &
            dfdt, dfdrho, deps_dy, depstot_dy)
      end do
   end subroutine emit_approx21_section

   ! -------------------------------------------------------------------------
   ! Section 7: STEPPER (net_pzextr standalone)
   ! -------------------------------------------------------------------------
   subroutine emit_stepper_section(u, cnt)
      integer, intent(in) :: u
      integer, intent(inout) :: cnt
      integer, parameter :: qcol_imax = 13, kmaxx = 7, stifbs_imax = 8
      integer :: nvar, iest, j, ierr_loc, nok, nbad, nstp
      real(dp) :: qcol(5, qcol_imax), xarr(qcol_imax), yest(5), yz(5), dy(5), xest
      real(dp) :: y2(2), dydx2(2), yout2(2), dfdy2(2, 2), dmat2(2, 2), yscal2(2), x_st, hdid, hnext
      real(dp) :: sb_a(stifbs_imax), sb_alf(kmaxx, kmaxx), sb_epsold, sb_xnew, sb_scale, sb_red
      integer :: sb_kmax, sb_kopt, sb_nseq(stifbs_imax), sb_nvold
      logical :: sb_first
      character(len=32) :: cid_s

      nvar = 5
      qcol = 0.0_dp; xarr = 0.0_dp
      do iest = 1, 7
         xest = 1.0_dp / dble(iest * iest)
         do j = 1, nvar
            yest(j) = sin(dble(j) * 0.3_dp) + dble(j) * xest + 0.1_dp * xest * xest
         end do
         if (iest == 1) yest(5) = fb(BITS_NEG_ZERO)
         call net_pzextr(iest, xest, yest, yz, dy, nvar, qcol, xarr)
         write(cid_s, '(A,I0)') 'pz_iest_', iest
         call r3(u, cnt, 'STEPPER', cid_s, 'yz_012', 0, yz(1), yz(2), yz(3))
         call r3(u, cnt, 'STEPPER', cid_s, 'yz_34', 0, yz(4), yz(5), 0.0_dp)
         call r3(u, cnt, 'STEPPER', cid_s, 'dy_012', 0, dy(1), dy(2), dy(3))
         call r3(u, cnt, 'STEPPER', cid_s, 'dy_34', 0, dy(4), dy(5), 0.0_dp)
      end do

      y2 = [0.7_dp, 0.3_dp]
      dydx2 = [-0.7_dp, -0.6_dp]
      dfdy2 = reshape([-1.0_dp, 0.0_dp, 0.0_dp, -2.0_dp], [2, 2])
      call simpr(y2, dydx2, 2, 0.0_dp, 0.1_dp, 2, yout2, dfdy2, dmat2, diag_lin_derivs, ierr_loc)
      call r3(u, cnt, 'STEPPER', 'simpr_lin2', 'yout', ierr_loc, yout2(1), yout2(2), 0.0_dp)

      y2 = [0.7_dp, 0.3_dp]
      dydx2 = [-0.7_dp, -0.6_dp]
      yscal2 = [1.0_dp, 1.0_dp]
      x_st = 0.0_dp
      sb_first = .true.; sb_epsold = -1.0_dp; sb_nvold = -1
      sb_nseq = [2, 6, 10, 14, 22, 34, 50, 70]
      sb_a = 0.0_dp; sb_alf = 0.0_dp; sb_xnew = 0.0_dp; sb_scale = 0.0_dp; sb_red = 0.0_dp
      sb_kmax = 0; sb_kopt = 0
      call stifbs(y2, dydx2, 2, x_st, 0.05_dp, 1.0d-8, yscal2, hdid, hnext, &
         sb_a, sb_alf, sb_epsold, sb_first, sb_kmax, sb_kopt, sb_nseq, sb_nvold, &
         sb_xnew, sb_scale, sb_red, dfdy2, dmat2, diag_lin_derivs, diag_lin_jakob, 1, ierr_loc)
      call r3(u, cnt, 'STEPPER', 'stifbs_lin2', 'y_hdid', ierr_loc, y2(1), y2(2), hdid)

      y2 = [0.7_dp, 0.3_dp]
      call netint(0.0_dp, 1.0d-3, 1.0d-15, 1000, 0.5_dp, y2, 1.0d-8, 2, 2, nok, nbad, nstp, &
         1.0d-10, dfdy2, dmat2, diag_lin_derivs, diag_lin_jakob, diag_finish_substep, ierr_loc)
      call i3(u, cnt, 'STEPPER', 'netint_lin2', 'cnts', ierr_loc, nok, nbad, nstp)
      call r3(u, cnt, 'STEPPER', 'netint_lin2', 'y', ierr_loc, y2(1), y2(2), 0.0_dp)

      ! Coupled 3x3 ODE (pivoting LU) through simpr & netint
      block
         real(dp) :: y3(3), dy3(3), yout3(3), j3(3, 3), dm3(3, 3)
         y3 = [0.6_dp, 0.3_dp, 0.1_dp]
         call diag_c3_derivs(0.0_dp, y3, dy3, 3, ierr_loc)
         call diag_c3_jakob(0.0_dp, y3, j3, 3, ierr_loc)
         call simpr(y3, dy3, 3, 0.0_dp, 0.05_dp, 4, yout3, j3, dm3, diag_c3_derivs, ierr_loc)
         call r3(u, cnt, 'STEPPER', 'simpr_c3', 'yout', ierr_loc, yout3(1), yout3(2), yout3(3))

         y3 = [0.6_dp, 0.3_dp, 0.1_dp]
         call netint(0.0_dp, 1.0d-2, 1.0d-15, 1000, 0.2_dp, y3, 1.0d-8, 3, 3, nok, nbad, nstp, &
            1.0d-10, j3, dm3, diag_c3_derivs, diag_c3_jakob, diag_finish_substep, ierr_loc)
         call i3(u, cnt, 'STEPPER', 'netint_c3', 'cnts', ierr_loc, nok, nbad, nstp)
         call r3(u, cnt, 'STEPPER', 'netint_c3', 'y', ierr_loc, y3(1), y3(2), y3(3))
      end block
   end subroutine emit_stepper_section

   ! Coupled 3x3 ODE requiring partial pivoting (row swap) to test mtx #740 path
   subroutine diag_c3_derivs(x, y, dydt, nvar, ierr)
      integer, intent(in) :: nvar
      real(dp) :: x, y(:), dydt(:)
      integer, intent(out) :: ierr
      ierr = 0
      dydt(1) = -0.1_dp * y(1) + 2.4_dp * y(2) - 0.7_dp * y(3)
      dydt(2) =  3.1_dp * y(1) - 1.5_dp * y(2) + 0.9_dp * y(3)
      dydt(3) = -0.6_dp * y(1) + 1.8_dp * y(2) - 4.2_dp * y(3)
   end subroutine diag_c3_derivs

   subroutine diag_c3_jakob(x, y, dfdy, nvar, ierr)
      integer, intent(in) :: nvar
      real(dp) :: x, y(:), dfdy(:, :)
      integer, intent(out) :: ierr
      ierr = 0
      dfdy(1, 1:3) = [-0.1_dp,  2.4_dp, -0.7_dp]
      dfdy(2, 1:3) = [ 3.1_dp, -1.5_dp,  0.9_dp]
      dfdy(3, 1:3) = [-0.6_dp,  1.8_dp, -4.2_dp]
   end subroutine diag_c3_jakob

   ! -------------------------------------------------------------------------
   ! Diagnostic Section (DIAG_OUT): simpr / stifbs / netint / burn_1_zone*
   ! -------------------------------------------------------------------------
   subroutine diag_lin_derivs(x, y, dydt, nvar, ierr)
      integer, intent(in) :: nvar
      real(dp) :: x, y(:), dydt(:)
      integer, intent(out) :: ierr
      integer :: i
      ierr = 0
      do i = 1, nvar
         dydt(i) = -dble(i) * y(i)
      end do
   end subroutine diag_lin_derivs

   subroutine diag_lin_jakob(x, y, dfdy, nvar, ierr)
      integer, intent(in) :: nvar
      real(dp) :: x, y(:), dfdy(:, :)
      integer, intent(out) :: ierr
      integer :: i
      ierr = 0
      dfdy(1:nvar, 1:nvar) = 0.0_dp
      do i = 1, nvar
         dfdy(i, i) = -dble(i)
      end do
   end subroutine diag_lin_jakob

   subroutine diag_finish_substep(nstp, time, y, ierr)
      integer, intent(in) :: nstp
      real(dp), intent(in) :: time, y(:)
      integer, intent(out) :: ierr
      ierr = 0
   end subroutine diag_finish_substep

   subroutine diag_const_density_eos(eos_handle_in, species_in, chem_id_in, net_iso_in, &
         xa_in, Rho_in, logRho_in, T_in, logT_in, Cv_out, d_Cv_dlnT_out, eta_out, d_eta_dlnT_out, ierr)
      integer, intent(in) :: eos_handle_in, species_in
      integer, pointer :: chem_id_in(:), net_iso_in(:)
      real(dp), intent(in) :: xa_in(:), Rho_in, logRho_in, T_in, logT_in
      real(dp), intent(out) :: Cv_out, d_Cv_dlnT_out, eta_out, d_eta_dlnT_out
      integer, intent(out) :: ierr
      real(dp) :: res(num_eos_basic_results), d_dlnd(num_eos_basic_results), &
                  d_dlnT(num_eos_basic_results), d_dxa(num_eos_basic_results, species_in)
      real(dp) :: xh, xhe, z, abar, zbar, z2bar, z53bar, ye, mc, xs
      call basic_composition_info(species_in, chem_id_in, xa_in, xh, xhe, z, abar, zbar, z2bar, z53bar, ye, mc, xs)
      call eosDT_get(eos_handle_in, species_in, chem_id_in, net_iso_in, xa_in, &
         Rho_in, logRho_in, T_in, logT_in, res, d_dlnd, d_dlnT, d_dxa, ierr)
      Cv_out = res(i_Cv); d_Cv_dlnT_out = d_dlnT(i_Cv)
      eta_out = res(i_eta); d_eta_dlnT_out = d_dlnT(i_eta)
   end subroutine diag_const_density_eos

   subroutine diag_burn_solout(nr, xold, x, n, y, rwork_y, iwork_y, interp_y, lrpar, rpar, lipar, ipar, irtrn)
      integer, intent(in) :: nr, n, lrpar, lipar
      real(dp), intent(in) :: xold, x
      real(dp), intent(inout) :: y(:)
      real(dp), intent(inout), target :: rwork_y(*)
      integer, intent(inout), target :: iwork_y(*)
      integer, intent(inout), pointer :: ipar(:)
      real(dp), intent(inout), pointer :: rpar(:)
      interface
         include 'num_interp_y.dek'
      end interface
      integer, intent(out) :: irtrn
      irtrn = 0
   end subroutine diag_burn_solout

   subroutine emit_diag_burn_section(u, cnt, e_handle)
      integer, intent(in) :: u, e_handle
      integer, intent(inout) :: cnt
      real(dp) :: y2(2), dydx2(2), yout2(2), dfdy2(2, 2), dmat2(2, 2)
      integer :: ierr_loc, nok, nbad, nstp, h, ni, nr
      integer :: nfcn, njac, nstep, naccpt, nrejct, dec_lapack, solv_rodas4
      type(Net_General_Info), pointer :: g
      real(dp), allocatable, target :: x0(:), end_x(:), rf(:), dxdt_src(:), rtol_arr(:), atol_arr(:)
      real(dp), pointer :: p_endx(:), p_rtol(:), p_atol(:)
      real(dp) :: eps_cats(num_categories), avg_eps, end_neu, end_lt, end_t, end_rho, end_lns, init_rho, init_lns
      real(dp), target :: t_arr(1), lt_arr(1), lr_arr(1), eta_arr(1), lp_arr(1)
      real(dp) :: tnet, teos, stptry_cp

      ! Full 1-zone burn trials (basic.net)
      ierr_loc = 0
      h = alloc_net_handle(ierr_loc)
      call net_start_def(h, ierr_loc)
      call read_net_file('basic.net', h, ierr_loc)
      call net_finish_def(h, ierr_loc)
      call net_setup_tables(h, '', ierr_loc)
      call net_ptr(h, g, ierr_loc)
      ni = g% num_isos; nr = g% num_reactions
      allocate(x0(ni), end_x(ni), rf(nr), dxdt_src(ni), rtol_arr(ni), atol_arr(ni))
      x0 = 1.0_dp / dble(ni); rf = 1.0_dp; dxdt_src = 0.0_dp
      rtol_arr = 1.0d-6; atol_arr = 1.0d-8
      p_endx => end_x; p_rtol => rtol_arr; p_atol => atol_arr
      t_arr = [0.0_dp]; lt_arr = [8.2_dp]; lr_arr = [3.0_dp]; eta_arr = [0.0_dp]
      call net_1_zone_burn(h, e_handle, ni, nr, 0.0_dp, 1.0d4, x0, 1, t_arr, lt_arr, lr_arr, eta_arr, &
         dxdt_src, rf, 1.0_dp, std_reaction_Qs, std_reaction_neuQs, chugunov_screening, &
         0.0_dp, 5000, 1.0d-7, 1.0d-10, .false., .false., .false., diag_finish_substep, &
         end_x, eps_cats, avg_eps, end_neu, nfcn, njac, nstep, naccpt, nrejct, ierr_loc)
      call i3(u, cnt, 'BURN_DIAG', 'burn1_basic', 'cnts', ierr_loc, nfcn, njac, nstep)
      call r3(u, cnt, 'BURN_DIAG', 'burn1_basic', 'x01_avg', ierr_loc, end_x(1), end_x(2), avg_eps)

      call net_1_zone_burn_const_density(h, e_handle, ni, nr, 0.0_dp, 1.0d2, x0, 8.8_dp, 6.0_dp, &
         diag_const_density_eos, rf, 1.0_dp, std_reaction_Qs, std_reaction_neuQs, chugunov_screening, &
         0.0_dp, 5000, 1.0d-6, 1.0d-6, .false., .false., .false., diag_finish_substep, &
         end_x, eps_cats, end_lt, avg_eps, end_neu, nfcn, njac, nstep, naccpt, nrejct, ierr_loc)
      call i3(u, cnt, 'BURN_DIAG', 'burn_cd_basic', 'cnts', ierr_loc, nfcn, njac, nstep)
      call r3(u, cnt, 'BURN_DIAG', 'burn_cd_basic', 'lt_x0_avg', ierr_loc, end_lt, end_x(1), avg_eps)

      dec_lapack = decsol_option('lapack', ierr_loc)
      solv_rodas4 = solver_option('rodas4_solver', ierr_loc)
      lp_arr = [22.0_dp]
      stptry_cp = 1.0d-5
      tnet = -1.0_dp; teos = -1.0_dp
      call net_1_zone_burn_const_P(h, e_handle, ni, nr, solv_rodas4, 1.2d9, x0, .false., &
         1, t_arr, lp_arr, rf, 1.0_dp, std_reaction_Qs, std_reaction_neuQs, extended_screening, &
         stptry_cp, 1.0_dp, 5000, p_rtol, p_atol, 0, -1.0d-10, 1.0_dp, dec_lapack, 0, &
         diag_burn_solout, 0, p_endx, end_t, end_rho, end_lns, init_rho, init_lns, &
         nfcn, njac, nstep, naccpt, nrejct, tnet, teos, ierr_loc)
      call i3(u, cnt, 'BURN_DIAG', 'burn_cp_basic', 'cnts', ierr_loc, nfcn, njac, nstep)
      call r3(u, cnt, 'BURN_DIAG', 'burn_cp_basic', 't_rho_lns', ierr_loc, end_t, end_rho, end_lns)

      call free_net_handle(h)
      deallocate(x0, end_x, rf, dxdt_src, rtol_arr, atol_arr)
   end subroutine emit_diag_burn_section

end program gen_net_r2_oracles
