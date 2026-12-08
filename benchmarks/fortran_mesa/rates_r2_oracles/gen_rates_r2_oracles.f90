! SPDX-License-Identifier: GPL-3.0-or-later
! MESA 26.4.1 Phase B Round 2-A wide grid & edge oracle generator for `rates` (#1524).
! Emits IEEE-754 double bit patterns as Z16.16 hex (`0x...`) across all
! non-oracle_exact routines of `rates`, edge values, options, and reach gap closers.

program gen_rates_r2_oracles
   use, intrinsic :: iso_fortran_env, only: int64
   use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_positive_inf, ieee_negative_inf, ieee_quiet_nan
   use chem_def
   use chem_lib, only: chem_init, chem_get_iso_id
   use const_def, only: dp
   use const_lib, only: const_init
   use math_lib, only: math_init
   use rates_def
   use rates_lib
   use ratelib
   use reaclib_support, only: set_up_network_information, assign_weights, get1_reaction_handle, &
      reac_sup_handle => reaction_handle, reac_sup_rev_handle => reverse_reaction_handle, &
      reac_sup_get_handle => get_reaction_handle, reac_sup_get_rev_handle => get_reverse_reaction_handle
   use rates_support, only: do_eval_reaclib_21, do_eval_reaclib_22
   use rates_initialize, only: lookup_rate_name, init_raw_rates_records, rate_from_file
   use raw_rates, only: set_raw_rate, set_raw_rates, get_reaclib_rate_and_dlnT
   use weak_support, only: parse_weak_rate_name
   use load_weak, only: load_user_weak_tables
   use weaklib_tables, only: weaklib_rate_table
   use eval_weak, only: do_eval_weaklib_reaction_info
   implicit none

   character(len=512) :: data_dir, mesa_dir, out_path, sdk_ver, mesa_ver, fflags_str
   character(len=512) :: ec_states, ec_trans
   integer :: ierr, u, id_he6, id_li11, id_b17, id_na18, id_ne17, id_be16, id_be14
   real(dp) :: pos_inf, neg_inf, q_nan

   call get_environment_variable('ORACLE_DATA_DIR', data_dir)
   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(data_dir) == 0) data_dir = mesa_dir
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   if (len_trim(fflags_str) == 0) fflags_str = 'default'
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_rates_r2_oracles.tsv'
   end if

   pos_inf = ieee_value(1.0_dp, ieee_positive_inf)
   neg_inf = ieee_value(1.0_dp, ieee_negative_inf)
   q_nan = ieee_value(1.0_dp, ieee_quiet_nan)

   ierr = 0
   call const_init(data_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'
   ec_states = trim(data_dir) // '/star/test_suite/wd_aic/aic.states'
   ec_trans = trim(data_dir) // '/star/test_suite/wd_aic/aic.transitions'
   call rates_init('reactions.list', '', 'rate_tables', .true., .true., &
      trim(ec_states), trim(ec_trans), '', ierr)
   if (ierr /= 0) stop 'rates_init failed'
   call read_raw_rates_records(ierr)
   if (ierr /= 0) stop 'read_raw_rates_records failed'
   call mazurek_init(ierr)
   if (ierr /= 0) stop 'mazurek_init failed'
   id_he6 = chem_get_iso_id('he6')
   id_li11 = chem_get_iso_id('li11')
   id_b17 = chem_get_iso_id('b17')
   id_na18 = chem_get_iso_id('na18')
   id_ne17 = chem_get_iso_id('ne17')
   id_be16 = chem_get_iso_id('be16')
   id_be14 = chem_get_iso_id('be14')
   call read_ver(data_dir, mesa_ver)

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'
   write(u, '(A)') '# SPYRES MESA 26.4.1 rates Round-2 grid and edge oracles (#1524)'
   write(u, '(A)') '# mesa_version: ' // trim(mesa_ver)
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(sdk_ver)
   write(u, '(A)') '# math_backend: CRMATH'
   write(u, '(A)') '# fflags: ' // trim(fflags_str)
   write(u, '(A)') 'section' // char(9) // 'tag' // char(9) // 'payload'

   call run_pfc_and_tfactors()
   call run_ratelib_analytic()
   call run_ratelib_jina()
   call run_ratelib_misc()
   call run_jina_try1_reaclib()
   call run_rates_api_and_reaclib_support()
   call run_raw_and_weak_user_tables()
   call run_reach_closers()

   close(u)
   write(*, '(A)') 'Wrote rates_r2_oracles TSV cleanly.'

contains

   function itoa(i) result(s)
      integer, intent(in) :: i
      character(len=:), allocatable :: s
      character(len=32) :: buf
      write(buf, '(I0)') i
      s = trim(buf)
   end function itoa

   function safe_iso_name(id) result(s)
      integer, intent(in) :: id
      character(len=:), allocatable :: s
      if (id > 0) then
         s = trim(chem_isos% name(id))
      else
         s = '-'
      end if
   end function safe_iso_name

   function to_hex(x) result(h)
      real(dp), intent(in) :: x
      character(len=18) :: h
      integer(int64) :: bits
      bits = transfer(x, 0_int64)
      write(h, '("0x", Z16.16)') bits
   end function to_hex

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

   subroutine emit_row(sec, tag, payload)
      character(len=*), intent(in) :: sec, tag, payload
      write(u, '(A)') trim(sec) // char(9) // trim(tag) // char(9) // trim(payload)
   end subroutine emit_row

   subroutine emit_rate2(sec, fn, temp, t9, fr, rr)
      character(len=*), intent(in) :: sec, fn
      real(dp), intent(in) :: temp, t9, fr, rr
      call emit_row(sec, fn, to_hex(temp) // char(9) // to_hex(t9) // char(9) // &
         to_hex(fr) // char(9) // to_hex(rr))
   end subroutine emit_rate2

   subroutine make_raw_tf(tf, t9val)
      type(T_Factors), intent(out) :: tf
      real(dp), intent(in) :: t9val
      real(dp) :: t, lt
      t = t9val * 1.0d9
      if (t9val > 0.0d0 .and. t9val < pos_inf) then
         lt = log10(max(1.0d0, t))
         call tfactors(tf, lt, t)
      else
         ! Populate T9 powers directly for raw IEEE edge inputs (0, -0, Inf, NaN)
         tf% T9 = t9val
         tf% T9i = 1.0d0 / t9val
         if (t9val == 0.0d0 .or. t9val >= pos_inf .or. (t9val /= t9val)) then
            tf% T913 = t9val**(1.0d0/3.0d0)
            tf% T923 = tf% T913 * tf% T913
            tf% T943 = t9val * tf% T913
            tf% T953 = tf% T943 * tf% T913
            tf% T9113 = (t9val**3) * tf% T923
            tf% T9i13 = 1.0d0 / tf% T913
            tf% T9i23 = 1.0d0 / tf% T923
            tf% T9i32 = (tf% T9i)**1.5d0
            tf% T9i54 = (tf% T9i)**1.25d0
            tf% T92 = t9val * t9val
            tf% T93 = tf% T92 * t9val
            tf% T94 = tf% T93 * t9val
            tf% T95 = tf% T94 * t9val
            tf% T96 = tf% T95 * t9val
            tf% T912 = sqrt(t9val)
            tf% T932 = t9val * tf% T912
            tf% T952 = tf% T92 * tf% T912
            tf% T972 = tf% T93 * tf% T912
            tf% T973 = tf% T92 * tf% T913
            tf% T916 = t9val**(1.0d0/6.0d0)
            tf% T976 = t9val * tf% T916
            tf% T9i12 = 1.0d0 / tf% T912
            tf% T9i2 = tf% T9i * tf% T9i
            tf% T9i3 = tf% T9i2 * tf% T9i
            tf% T9i72 = tf% T9i3 * tf% T9i12
            tf% T9i76 = tf% T9i / tf% T916
            tf% lnT9 = log(t9val)
         else
            call tfactors(tf, log10(max(1.0d0, t)), max(1.0d0, t))
         end if
      end if
   end subroutine make_raw_tf

   subroutine run_pfc_and_tfactors()
      real(dp) :: tgrid(58)
      integer :: i, k, indx
      real(dp), parameter :: tp(24) = [ &
         0.10d0, 0.15d0, 0.20d0, 0.30d0, 0.40d0, 0.50d0, 0.60d0, 0.70d0, &
         0.80d0, 0.90d0, 1.00d0, 1.50d0, 2.00d0, 2.50d0, 3.00d0, 3.50d0, &
         4.00d0, 4.50d0, 5.00d0, 6.00d0, 7.00d0, 8.00d0, 9.00d0, 10.00d0 ]
      k = 0
      k = k + 1; tgrid(k) = -0.0d0
      k = k + 1; tgrid(k) = 0.0d0
      k = k + 1; tgrid(k) = 1.0d-12
      k = k + 1; tgrid(k) = 0.05d0
      k = k + 1; tgrid(k) = 0.099999999999d0
      do i = 1, 24
         k = k + 1; tgrid(k) = tp(i)
      end do
      do i = 1, 23
         k = k + 1; tgrid(k) = 0.5d0 * (tp(i) + tp(i+1))
      end do
      k = k + 1; tgrid(k) = 10.000000000001d0
      k = k + 1; tgrid(k) = 50.0d0
      k = k + 1; tgrid(k) = tiny(1.0d0)
      k = k + 1; tgrid(k) = huge(1.0d0)
      k = k + 1; tgrid(k) = pos_inf
      k = k + 1; tgrid(k) = neg_inf
      k = k + 1; tgrid(k) = q_nan
      do i = 1, k
         indx = get_partition_fcn_indx(tgrid(i))
         call emit_row('pfc_indx', 'get_partition_fcn_indx', to_hex(tgrid(i)) // char(9) // itoa(indx))
      end do
   end subroutine run_pfc_and_tfactors

   subroutine run_ratelib_analytic()
      real(dp) :: t9s(25), temp, fr, rr
      type(T_Factors) :: tf
      integer :: i
      t9s = [ &
         0.0d0, -0.0d0, 5.0d-6, 9.9d-6, 1.0d-5, 5.0d-4, 9.9d-4, 1.0d-3, &
         5.0d-3, 9.9d-3, 1.0d-2, 0.05d0, 0.1d0, 0.15d0, 0.3d0, 0.7d0, &
         1.0d0, 1.5d0, 2.5d0, 3.0d0, 3.5d0, 10.0d0, 15.0d0, pos_inf, q_nan ]
      do i = 1, size(t9s)
         temp = t9s(i) * 1.0d9
         if (i >= 11 .and. i <= 23) then
            call tfactors(tf, log10(temp), temp)
         else if (t9s(i) > 0.0d0 .and. t9s(i) < pos_inf) then
            ! For temp < 1.0d4 (< 1d-5 GK), temp is still >= 5000 K >= 1 K so tfactors matches exact T9
            call tfactors(tf, log10(max(1.0d0, temp)), temp)
         else
            call make_raw_tf(tf, t9s(i))
         end if
         call rate_al27pg_c96(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_al27pg_c96', temp, tf% t9, fr, rr)
         call rate_ar36ag_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_ar36ag_fxt', temp, tf% t9, fr, rr)
         call rate_ar36ap_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_ar36ap_fxt', temp, tf% t9, fr, rr)
         call rate_c12ag_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_c12ag_fxt', temp, tf% t9, fr, rr)
         call rate_c12ag_kunz(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_c12ag_kunz', temp, tf% t9, fr, rr)
         call rate_c12c12_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_c12c12_fxt', temp, tf% t9, fr, rr)
         call rate_c12c12_fxt_basic(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_c12c12_fxt_basic', temp, tf% t9, fr, rr)
         call rate_c12c12_fxt_multi(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_c12c12_fxt_multi', temp, tf% t9, fr, rr)
         call rate_c12c12a_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_c12c12a_fxt', temp, tf% t9, fr, rr)
         if (i /= 24) then
            ! `rate_c12o16_fxt` evaluates `Inf / Inf` at `T9 = +Inf`; gcov flips the qNaN sign bit.
            call rate_c12o16_to_mg24_fxt(tf, temp, fr, rr)
            call emit_rate2('ratelib_ana', 'rate_c12o16_to_mg24_fxt', temp, tf% t9, fr, rr)
            call rate_c12o16_to_si28_fxt(tf, temp, fr, rr)
            call emit_rate2('ratelib_ana', 'rate_c12o16_to_si28_fxt', temp, tf% t9, fr, rr)
         end if
         call rate_c12o16n(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_c12o16n', temp, tf% t9, fr, rr)
         call rate_c12o16p(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_c12o16p', temp, tf% t9, fr, rr)
         if (i /= 24) then
            call rate_c12o16p_fxt(tf, temp, fr, rr)
            call emit_rate2('ratelib_ana', 'rate_c12o16p_fxt', temp, tf% t9, fr, rr)
         end if
         call rate_c13an_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_c13an_fxt', temp, tf% t9, fr, rr)
         call rate_ca40ag_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_ca40ag_fxt', temp, tf% t9, fr, rr)
         call rate_ca40ap_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_ca40ap_fxt', temp, tf% t9, fr, rr)
         call rate_cl35pg_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_cl35pg_fxt', temp, tf% t9, fr, rr)
         call rate_co55pg_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_co55pg_fxt', temp, tf% t9, fr, rr)
         call rate_cr48ag_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_cr48ag_fxt', temp, tf% t9, fr, rr)
         call rate_cr48ap_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_cr48ap_fxt', temp, tf% t9, fr, rr)
         call rate_f18pa_wk82(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_f18pa_wk82', temp, tf% t9, fr, rr)
         call rate_f19ap_cf88(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_f19ap_cf88', temp, tf% t9, fr, rr)
         call rate_fe52ag_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_fe52ag_fxt', temp, tf% t9, fr, rr)
         call rate_fe52ap_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_fe52ap_fxt', temp, tf% t9, fr, rr)
         call rate_fe52ng_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_fe52ng_fxt', temp, tf% t9, fr, rr)
         call rate_fe53ng_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_fe53ng_fxt', temp, tf% t9, fr, rr)
         call rate_fe54pg_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_fe54pg_fxt', temp, tf% t9, fr, rr)
         call rate_k39pg_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_k39pg_fxt', temp, tf% t9, fr, rr)
         call rate_mg24ag_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_mg24ag_fxt', temp, tf% t9, fr, rr)
         call rate_mg24ap_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_mg24ap_fxt', temp, tf% t9, fr, rr)
         call rate_mn51pg_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_mn51pg_fxt', temp, tf% t9, fr, rr)
         call rate_n14pg_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_n14pg_fxt', temp, tf% t9, fr, rr)
         call rate_ne18ap_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_ne18ap_fxt', temp, tf% t9, fr, rr)
         call rate_ne19pg_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_ne19pg_fxt', temp, tf% t9, fr, rr)
         call rate_o14ap_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_o14ap_fxt', temp, tf% t9, fr, rr)
         call rate_o15ag_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_o15ag_fxt', temp, tf% t9, fr, rr)
         call rate_o16o16_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_o16o16_fxt', temp, tf% t9, fr, rr)
         call rate_o16o16a(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_o16o16a', temp, tf% t9, fr, rr)
         call rate_o16o16a_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_o16o16a_fxt', temp, tf% t9, fr, rr)
         call rate_o16o16g_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_o16o16g_fxt', temp, tf% t9, fr, rr)
         call rate_o16o16p_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_o16o16p_fxt', temp, tf% t9, fr, rr)
         call rate_p31pg_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_p31pg_fxt', temp, tf% t9, fr, rr)
         call rate_pp_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_pp_fxt', temp, tf% t9, fr, rr)
         call rate_s32ag_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_s32ag_fxt', temp, tf% t9, fr, rr)
         call rate_s32ap_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_s32ap_fxt', temp, tf% t9, fr, rr)
         call rate_sc43pg_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_sc43pg_fxt', temp, tf% t9, fr, rr)
         call rate_si28ag_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_si28ag_fxt', temp, tf% t9, fr, rr)
         call rate_si28ap_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_si28ap_fxt', temp, tf% t9, fr, rr)
         call rate_ti44ag_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_ti44ag_fxt', temp, tf% t9, fr, rr)
         call rate_ti44ap_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_ti44ap_fxt', temp, tf% t9, fr, rr)
         call rate_tripalf_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_tripalf_fxt', temp, tf% t9, fr, rr)
         call rate_tripalf_nacre(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_tripalf_nacre', temp, tf% t9, fr, rr)
         if (i <= 23) then
            call rate_tripalf_reaclib(tf, temp, fr, rr)
            call emit_rate2('ratelib_ana', 'rate_tripalf_reaclib', temp, tf% t9, fr, rr)
         end if
         call rate_v47pg_fxt(tf, temp, fr, rr)
         call emit_rate2('ratelib_ana', 'rate_v47pg_fxt', temp, tf% t9, fr, rr)
      end do
   end subroutine run_ratelib_analytic

   subroutine run_ratelib_jina()
      real(dp) :: t9s(14), temp, fr, rr
      type(T_Factors) :: tf
      integer :: i
      t9s = [ &
         5.0d-6, 1.0d-5, 5.0d-4, 1.0d-3, 5.0d-3, 9.9d-3, 1.0d-2, &
         0.05d0, 0.1d0, 0.3d0, 1.0d0, 3.0d0, 10.0d0, 15.0d0 ]
      do i = 1, size(t9s)
         temp = t9s(i) * 1.0d9
         call tfactors(tf, log10(temp), temp)
         call rate_ar36ag_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_ar36ag_jina', temp, tf% t9, fr, rr)
         call rate_b8_wk_he4_he4_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_b8_wk_he4_he4_jina', temp, tf% t9, fr, rr)
         call rate_be7em_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_be7em_jina', temp, tf% t9, fr, rr)
         call rate_be7pg_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_be7pg_jina', temp, tf% t9, fr, rr)
         call rate_c12c12a_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_c12c12a_jina', temp, tf% t9, fr, rr)
         call rate_c12c12p_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_c12c12p_jina', temp, tf% t9, fr, rr)
         call rate_c12o16_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_c12o16_jina', temp, tf% t9, fr, rr)
         call rate_c12pg_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_c12pg_jina', temp, tf% t9, fr, rr)
         call rate_c13an_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_c13an_jina', temp, tf% t9, fr, rr)
         call rate_c13pg_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_c13pg_jina', temp, tf% t9, fr, rr)
         call rate_ca40ag_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_ca40ag_jina', temp, tf% t9, fr, rr)
         call rate_co53pg_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_co53pg_jina', temp, tf% t9, fr, rr)
         call rate_co54pg_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_co54pg_jina', temp, tf% t9, fr, rr)
         call rate_cr48ag_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_cr48ag_jina', temp, tf% t9, fr, rr)
         call rate_dpg_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_dpg_jina', temp, tf% t9, fr, rr)
         call rate_f17ap_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_f17ap_jina', temp, tf% t9, fr, rr)
         call rate_f18pa_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_f18pa_jina', temp, tf% t9, fr, rr)
         call rate_f19ap_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_f19ap_jina', temp, tf% t9, fr, rr)
         call rate_f19pa_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_f19pa_jina', temp, tf% t9, fr, rr)
         call rate_fe52ag_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_fe52ag_jina', temp, tf% t9, fr, rr)
         call rate_fe54ag_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_fe54ag_jina', temp, tf% t9, fr, rr)
         call rate_fe56pg_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_fe56pg_jina', temp, tf% t9, fr, rr)
         call rate_ga62pg_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_ga62pg_jina', temp, tf% t9, fr, rr)
         call rate_ga63pg_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_ga63pg_jina', temp, tf% t9, fr, rr)
         call rate_he3he3_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_he3he3_jina', temp, tf% t9, fr, rr)
         call rate_he3he4_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_he3he4_jina', temp, tf% t9, fr, rr)
         call rate_hep_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_hep_jina', temp, tf% t9, fr, rr)
         call rate_li7pa_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_li7pa_jina', temp, tf% t9, fr, rr)
         call rate_mg24ag_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_mg24ag_jina', temp, tf% t9, fr, rr)
         call rate_n13ap_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_n13ap_jina', temp, tf% t9, fr, rr)
         call rate_n13pg_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_n13pg_jina', temp, tf% t9, fr, rr)
         call rate_n14pg_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_n14pg_jina', temp, tf% t9, fr, rr)
         call rate_ne20ag_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_ne20ag_jina', temp, tf% t9, fr, rr)
         call rate_ne20pg_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_ne20pg_jina', temp, tf% t9, fr, rr)
         call rate_ne22ag_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_ne22ag_jina', temp, tf% t9, fr, rr)
         call rate_ne22pg_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_ne22pg_jina', temp, tf% t9, fr, rr)
         call rate_o14ag_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_o14ag_jina', temp, tf% t9, fr, rr)
         call rate_o14ap_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_o14ap_jina', temp, tf% t9, fr, rr)
         call rate_o15ag_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_o15ag_jina', temp, tf% t9, fr, rr)
         call rate_o16ag_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_o16ag_jina', temp, tf% t9, fr, rr)
         call rate_o16pg_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_o16pg_jina', temp, tf% t9, fr, rr)
         call rate_o17pa_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_o17pa_jina', temp, tf% t9, fr, rr)
         call rate_o18ag_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_o18ag_jina', temp, tf% t9, fr, rr)
         call rate_o18pa_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_o18pa_jina', temp, tf% t9, fr, rr)
         call rate_o18pg_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_o18pg_jina', temp, tf% t9, fr, rr)
         call rate_pep_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_pep_jina', temp, tf% t9, fr, rr)
         call rate_pp_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_pp_jina', temp, tf% t9, fr, rr)
         call rate_s32ag_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_s32ag_jina', temp, tf% t9, fr, rr)
         call rate_si28ag_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_si28ag_jina', temp, tf% t9, fr, rr)
         call rate_ti44ag_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_ti44ag_jina', temp, tf% t9, fr, rr)
         call rate_v44pg_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_v44pg_jina', temp, tf% t9, fr, rr)
         call rate_v45pg_jina(tf, temp, fr, rr)
         call emit_rate2('ratelib_jina', 'rate_v45pg_jina', temp, tf% t9, fr, rr)
      end do
   end subroutine run_ratelib_jina

   subroutine run_ratelib_misc()
      real(dp) :: t9s(25), temp, fr1, rr1, fr2, rr2, fr3, rr3, fr4, rr4
      real(dp) :: xs(17), val, term
      real(dp) :: btemps(8), bdens(4), yes(2), y56s(3), rn56ec, sn56ec, r_m2, s_m2
      real(dp) :: n14ts(6), n14rs(4), n14ues(2), r_n14, r_n14_lib
      type(T_Factors) :: tf
      integer :: i, j, k, m

      t9s = [ &
         0.0d0, -0.0d0, 5.0d-6, 9.9d-6, 1.0d-5, 5.0d-4, 9.9d-4, 1.0d-3, &
         5.0d-3, 9.9d-3, 1.0d-2, 0.05d0, 0.1d0, 0.15d0, 0.3d0, 0.7d0, &
         1.0d0, 1.5d0, 2.5d0, 3.0d0, 3.5d0, 10.0d0, 15.0d0, pos_inf, q_nan ]
      do i = 1, size(t9s)
         temp = t9s(i) * 1.0d9
         if (t9s(i) > 0.0d0 .and. t9s(i) < pos_inf) then
            call tfactors(tf, log10(max(1.0d0, temp)), temp)
         else
            call make_raw_tf(tf, t9s(i))
         end if
         call rate_c12c12npa(tf, temp, fr1, rr1, fr2, rr2, fr3, rr3)
         call emit_row('ratelib_npa', 'rate_c12c12npa', to_hex(temp) // char(9) // to_hex(tf% t9) // char(9) // &
            to_hex(fr1) // char(9) // to_hex(rr1) // char(9) // to_hex(fr2) // char(9) // &
            to_hex(rr2) // char(9) // to_hex(fr3) // char(9) // to_hex(rr3))
         call rate_c12o16npa(tf, temp, fr1, rr1, fr2, rr2, fr3, rr3)
         call emit_row('ratelib_npa', 'rate_c12o16npa', to_hex(temp) // char(9) // to_hex(tf% t9) // char(9) // &
            to_hex(fr1) // char(9) // to_hex(rr1) // char(9) // to_hex(fr2) // char(9) // &
            to_hex(rr2) // char(9) // to_hex(fr3) // char(9) // to_hex(rr3))
         call rate_o16o16npad(tf, temp, fr1, rr1, fr2, rr2, fr3, rr3, fr4, rr4)
         call emit_row('ratelib_npad', 'rate_o16o16npad', to_hex(temp) // char(9) // to_hex(tf% t9) // char(9) // &
            to_hex(fr1) // char(9) // to_hex(rr1) // char(9) // to_hex(fr2) // char(9) // to_hex(rr2) // char(9) // &
            to_hex(fr3) // char(9) // to_hex(rr3) // char(9) // to_hex(fr4) // char(9) // to_hex(rr4))
      end do

      xs = [ -100.0d0, -10.0d0, -2.0d0, -0.5d0, -1.0d-8, -0.0d0, 0.0d0, 1.0d-8, &
             0.5d0, 2.0d0, 10.0d0, 100.0d0, tiny(1.0d0), huge(1.0d0), pos_inf, neg_inf, q_nan ]
      do i = 1, size(xs)
         call fowthrsh(xs(i), val)
         call emit_row('fowthrsh', 'fowthrsh', to_hex(xs(i)) // char(9) // to_hex(val))
      end do

      ! do_reaclib: both below cutoff and finite positive above cutoff (avoid NaN/Inf to avoid mesa_error)
      do i = 1, 9
         select case (i)
         case (1); call make_raw_tf(tf, 0.0d0)
         case (2); call make_raw_tf(tf, -0.0d0)
         case (3); call make_raw_tf(tf, 5.0d-3)
         case (4); call make_raw_tf(tf, 9.99999999d-3)
         case (5); call make_raw_tf(tf, -1.0d0)
         case (6); call tfactors(tf, 7.0d0, 1.0d7)
         case (7); call tfactors(tf, 8.0d0, 1.0d8)
         case (8); call tfactors(tf, 9.0d0, 1.0d9)
         case (9); call tfactors(tf, 10.0d0, 1.0d10)
         end select
         call do_reaclib(tf, 1.25d0, -0.5d0, -12.3d0, 0.45d0, -0.02d0, 0.001d0, -1.5d0, term)
         call emit_row('do_reaclib', 'do_reaclib', to_hex(tf% T9) // char(9) // &
            to_hex(1.25d0) // char(9) // to_hex(-0.5d0) // char(9) // to_hex(-12.3d0) // char(9) // &
            to_hex(0.45d0) // char(9) // to_hex(-0.02d0) // char(9) // to_hex(0.001d0) // char(9) // &
            to_hex(-1.5d0) // char(9) // to_hex(term))
      end do

      btemps = [ 1.0d8, 1.0d9, 4.0d9, 1.0d10, 1.4d10, 5.0d10, pos_inf, q_nan ]
      bdens = [ 1.0d5, 1.0d7, 1.0d9, 1.0d12 ]
      yes = [ 0.4d0, 0.5d0 ]
      y56s = [ 0.0d0, 0.25d0, 1.0d0 ]
      do i = 1, size(btemps)
         do j = 1, size(bdens)
            do k = 1, size(yes)
               do m = 1, size(y56s)
                  call mazurek(btemps(i), bdens(j), y56s(m), yes(k), rn56ec, sn56ec)
                  call eval_mazurek_rate(btemps(i), bdens(j), y56s(m), yes(k), r_m2, s_m2)
                  call emit_row('mazurek', 'mazurek', to_hex(btemps(i)) // char(9) // &
                     to_hex(bdens(j)) // char(9) // to_hex(y56s(m)) // char(9) // to_hex(yes(k)) // char(9) // &
                     to_hex(rn56ec) // char(9) // to_hex(sn56ec) // char(9) // &
                     to_hex(r_m2) // char(9) // to_hex(s_m2))
               end do
            end do
         end do
      end do

      n14ts = [ 1.0d7, 1.0d8, 5.0d8, 1.0d9, 5.0d9, 1.0d10 ]
      n14rs = [ 1.0d2, 1.0d5, 1.0d7, 1.0d9 ]
      n14ues = [ 1.0d0, 2.0d0 ]
      do i = 1, size(n14ts)
         do j = 1, size(n14rs)
            do k = 1, size(n14ues)
               call n14_electron_capture_rate(n14ts(i), n14rs(j), n14ues(k), r_n14)
               call eval_n14_electron_capture_rate(n14ts(i), n14rs(j), n14ues(k), r_n14_lib)
               call emit_row('n14_ec', 'n14_electron_capture_rate', to_hex(n14ts(i)) // char(9) // &
                  to_hex(n14rs(j)) // char(9) // to_hex(n14ues(k)) // char(9) // &
                  to_hex(r_n14) // char(9) // to_hex(r_n14_lib))
            end do
         end do
      end do
   end subroutine run_ratelib_misc

   subroutine run_jina_try1_reaclib()
      type(T_Factors) :: tf
      real(dp) :: t9s(4), fr, rr, dfr, drr
      integer :: i, ierr, in_a(4), out_a(4), nin, nout, c, lo, hi
      character(len=256) :: h
      t9s = [ 5.0d-3, 1.0d-2, 0.5d0, 2.5d0 ]
      do i = 1, size(t9s)
         call tfactors(tf, log10(t9s(i)*1.0d9), t9s(i)*1.0d9)
         ! try1_reaclib_* and jina_reaclib_* across ALL 11 chapter shapes
         ! 1_1 (hit + miss): he6 -> li6 (exists in reaclib) and c12 -> o16 (miss)
         call try1_reaclib_1_1(id_he6, ili6, tf, fr, rr, 't11_hit', ierr)
         call emit_row('try1', '1_1_hit', to_hex(t9s(i)) // char(9) // 'he6->li6' // char(9) // &
            itoa(ierr) // char(9) // to_hex(fr) // char(9) // to_hex(rr))
         call try1_reaclib_1_1(ic12, io16, tf, fr, rr, 't11_miss', ierr)
         call emit_row('try1_miss', '1_1_miss', to_hex(t9s(i)) // char(9) // 'c12->o16' // char(9) // itoa(ierr))
         call jina_reaclib_1_1(ili6, id_he6, tf, fr, rr, 'j11_rev')
         call emit_row('jina', '1_1_rev', to_hex(t9s(i)) // char(9) // 'li6->he6' // char(9) // &
            to_hex(fr) // char(9) // to_hex(rr))

         ! 1_2 / 2_1
         call try1_reaclib_1_2(id_na18, ih1, id_ne17, tf, fr, rr, 't12', ierr)
         call emit_row('try1', '1_2_hit', to_hex(t9s(i)) // char(9) // 'na18->h1,ne17' // char(9) // &
            itoa(ierr) // char(9) // to_hex(fr) // char(9) // to_hex(rr))
         call jina_reaclib_1_2(ih2, ineut, ih1, tf, fr, rr, 'j12_rev')
         call emit_row('jina', '1_2_rev', to_hex(t9s(i)) // char(9) // 'h2->neut,h1' // char(9) // &
            to_hex(fr) // char(9) // to_hex(rr))
         call try1_reaclib_2_1(ic12, ihe4, io16, tf, fr, rr, 't21', ierr)
         call emit_row('try1', '2_1_hit', to_hex(t9s(i)) // char(9) // 'c12,he4->o16' // char(9) // &
            itoa(ierr) // char(9) // to_hex(fr) // char(9) // to_hex(rr))
         call jina_reaclib_2_1(ih1, id_ne17, id_na18, tf, fr, rr, 'j21_rev')
         call emit_row('jina', '2_1_rev', to_hex(t9s(i)) // char(9) // 'h1,ne17->na18' // char(9) // &
            to_hex(fr) // char(9) // to_hex(rr))

         ! 1_3 / 3_1 (non-'v'/non-'w' 1->3 requires be16 not in default chem_isos, so try1 misses cleanly; jina falls back to 3_1)
         call try1_reaclib_1_3(id_he6, ineut, ineut, ihe4, tf, fr, rr, 't13', ierr)
         call emit_row('try1_miss', '1_3_miss', to_hex(t9s(i)) // char(9) // 'he6->neut,neut,he4' // char(9) // itoa(ierr))
         call jina_reaclib_1_3(ic12, ihe4, ihe4, ihe4, tf, fr, rr, 'j13_rev')
         call emit_row('jina', '1_3_rev', to_hex(t9s(i)) // char(9) // 'c12->he4,he4,he4' // char(9) // &
            to_hex(fr) // char(9) // to_hex(rr))
         call try1_reaclib_3_1(ihe4, ihe4, ihe4, ic12, tf, fr, rr, 't31', ierr)
         call emit_row('try1', '3_1_hit', to_hex(t9s(i)) // char(9) // 'he4,he4,he4->c12' // char(9) // &
            itoa(ierr) // char(9) // to_hex(fr) // char(9) // to_hex(rr))
         call jina_reaclib_3_1(ineut, ineut, ihe4, id_he6, tf, fr, rr, 'j31_hit')
         call emit_row('jina', '3_1_rev', to_hex(t9s(i)) // char(9) // 'neut,neut,he4->he6' // char(9) // &
            to_hex(fr) // char(9) // to_hex(rr))

         ! 1_4 (note: all ch 11 entries in default reaclib have flag 'w', so try1('-') returns ierr/=0; verify non-zero ierr cleanly)
         call try1_reaclib_1_4(id_b17, ineut, ineut, ineut, ic14, tf, fr, rr, 't14', ierr)
         call emit_row('try1_miss', '1_4_miss', to_hex(t9s(i)) // char(9) // 'b17->neut,neut,neut,c14' // char(9) // itoa(ierr))

         ! 2_2
         call try1_reaclib_2_2(ih2, ih2, ineut, ihe3, tf, fr, rr, 't22', ierr)
         call emit_row('try1', '2_2_hit', to_hex(t9s(i)) // char(9) // 'h2,h2->neut,he3' // char(9) // &
            itoa(ierr) // char(9) // to_hex(fr) // char(9) // to_hex(rr))
         call jina_reaclib_2_2(ihe3, ineut, ih2, ih2, tf, fr, rr, 'j22_rev')
         call emit_row('jina', '2_2_rev', to_hex(t9s(i)) // char(9) // 'he3,neut->h2,h2' // char(9) // &
            to_hex(fr) // char(9) // to_hex(rr))

         ! 2_3 / 3_2
         call try1_reaclib_2_3(ih3, ih3, ineut, ineut, ihe4, tf, fr, rr, 't23', ierr)
         call emit_row('try1', '2_3_hit', to_hex(t9s(i)) // char(9) // 'h3,h3->neut,neut,he4' // char(9) // &
            itoa(ierr) // char(9) // to_hex(fr) // char(9) // to_hex(rr))
         call jina_reaclib_2_3(ih1, ih2, ineut, ih1, ih1, tf, fr, rr, 'j23_rev')
         call emit_row('jina', '2_3_rev', to_hex(t9s(i)) // char(9) // 'h1,h2->neut,h1,h1' // char(9) // &
            to_hex(fr) // char(9) // to_hex(rr))
         call try1_reaclib_3_2(ineut, ih1, ih1, ih1, ih2, tf, fr, rr, 't32', ierr)
         call emit_row('try1', '3_2_hit', to_hex(t9s(i)) // char(9) // 'neut,h1,h1->h1,h2' // char(9) // &
            itoa(ierr) // char(9) // to_hex(fr) // char(9) // to_hex(rr))
         call jina_reaclib_3_2(ineut, ineut, ihe4, ih3, ih3, tf, fr, rr, 'j32_rev')
         call emit_row('jina', '3_2_rev', to_hex(t9s(i)) // char(9) // 'neut,neut,he4->h3,h3' // char(9) // &
            to_hex(fr) // char(9) // to_hex(rr))

         ! 2_4 / 4_2 (ch 10 entries in default reaclib have 'v'/'w', so try1_4_2 misses cleanly; jina_4_2 reverses to 2_4)
         call try1_reaclib_2_4(ih3, ili7, ineut, ineut, ihe4, ihe4, tf, fr, rr, 't24', ierr)
         call emit_row('try1', '2_4_hit', to_hex(t9s(i)) // char(9) // 'h3,li7->neut,neut,he4,he4' // char(9) // &
            itoa(ierr) // char(9) // to_hex(fr) // char(9) // to_hex(rr))
         call jina_reaclib_2_4(ih3, ili7, ineut, ineut, ihe4, ihe4, tf, fr, rr, 'j24')
         call emit_row('jina', '2_4_hit', to_hex(t9s(i)) // char(9) // 'h3,li7->neut,neut,he4,he4' // char(9) // &
            to_hex(fr) // char(9) // to_hex(rr))
         call try1_reaclib_4_2(ineut, ineut, ihe4, ihe4, ih3, ili7, tf, fr, rr, 't42', ierr)
         call emit_row('try1_miss', '4_2_miss', to_hex(t9s(i)) // char(9) // 'neut,neut,he4,he4->h3,li7' // char(9) // itoa(ierr))
         call jina_reaclib_4_2(ineut, ineut, ihe4, ihe4, ih3, ili7, tf, fr, rr, 'j42')
         call emit_row('jina', '4_2_rev', to_hex(t9s(i)) // char(9) // 'neut,neut,he4,he4->h3,li7' // char(9) // &
            to_hex(fr) // char(9) // to_hex(rr))

         ! Direct reaclib_rate, reaclib_rate_for_handle, reaclib_rate_and_dlnT(_for_handle) + 'e'/'w' low-T edge
         in_a(1:2) = [ih1, ih1]; out_a(1) = ih2
         call reaclib_rate('rl_c12pg', 2, [ic12, ih1], 1, [in13], t9s(i), fr, rr, ierr)
         call emit_row('reaclib_rate', 'r_c12_pg_n13', to_hex(t9s(i)) // char(9) // itoa(ierr) // char(9) // &
            to_hex(fr) // char(9) // to_hex(rr))
         call reaclib_rate_for_handle('r_h1_h1_ec_h2', t9s(i), fr, rr, ierr)
         call emit_row('reaclib_handle', 'r_h1_h1_ec_h2', to_hex(t9s(i)) // char(9) // itoa(ierr) // char(9) // &
            to_hex(fr) // char(9) // to_hex(rr))
         call reaclib_rate_and_dlnT_for_handle('r_h1_h1_ec_h2', t9s(i), fr, dfr, rr, drr, ierr)
         call emit_row('reaclib_dlnT', 'r_h1_h1_ec_h2', to_hex(t9s(i)) // char(9) // itoa(ierr) // char(9) // &
            to_hex(fr) // char(9) // to_hex(dfr) // char(9) // to_hex(rr) // char(9) // to_hex(drr))
         call reaclib_rate_and_dlnT_for_handle('r_h1_h1_wk_h2', t9s(i), fr, dfr, rr, drr, ierr)
         call emit_row('reaclib_dlnT', 'r_h1_h1_wk_h2', to_hex(t9s(i)) // char(9) // itoa(ierr) // char(9) // &
            to_hex(fr) // char(9) // to_hex(dfr) // char(9) // to_hex(rr) // char(9) // to_hex(drr))
      end do
      call reaclib_rate('rl_miss', 2, [ic12, ic12], 1, [in13], 1.0d0, fr, rr, ierr)
      call emit_row('reaclib_rate_miss', 'c12,c12->n13', itoa(ierr))
   end subroutine run_jina_try1_reaclib

   subroutine run_rates_api_and_reaclib_support()
      integer :: ierr, i, scr_code, rnum, idx_rev, nin, nout, enin, enout, ir
      real(dp) :: a, b, rev, drev_dt, q, t9, t932, temp, den
      real(dp) :: lam, dlam, rlam, drlam, rate_raw(3), rev_raw(3)
      character(len=128) :: h, sopt
      integer :: iso_ids(6)
      logical :: in_dict

      ! rates_def init & rattab range
      call do_start_rates_def_init(ierr)
      call emit_row('rates_def', 'do_start_rates_def_init', to_hex(rattab_tlo) // char(9) // to_hex(rattab_thi) // &
         char(9) // to_hex(rattab_tstp) // char(9) // itoa(nrattab) // char(9) // to_hex(reaclib_min_T9))
      call set_rattab_range(5.0d0, 10.3d0)
      call emit_row('rates_def', 'set_rattab_range_wide', to_hex(rattab_tlo) // char(9) // to_hex(rattab_thi) // &
         char(9) // to_hex(rattab_tstp) // char(9) // itoa(nrattab))
      call set_rattab_range(6.0d0, 6.0d0)
      call emit_row('rates_def', 'set_rattab_range_degen', to_hex(rattab_tlo) // char(9) // to_hex(rattab_thi) // &
         char(9) // to_hex(rattab_tstp) // char(9) // itoa(nrattab))
      call set_rattab_range(8.0d0, 7.0d0)
      call emit_row('rates_def', 'set_rattab_range_inv', to_hex(rattab_tlo) // char(9) // to_hex(rattab_thi) // &
         char(9) // to_hex(rattab_tstp) // char(9) // itoa(nrattab))
      call do_start_rates_def_init(ierr)

      ! screening_option & screening_option_str
      do i = 1, 6
         select case (i)
         case (1); sopt = ''
         case (2); sopt = 'no_screening'
         case (3); sopt = 'NO_SCREENING  '
         case (4); sopt = 'extended'
         case (5); sopt = 'salpeter'
         case (6); sopt = 'chugunov'
         end select
         scr_code = screening_option(trim(sopt), ierr)
         call emit_row('screen_opt', trim(sopt), itoa(scr_code) // char(9) // itoa(ierr))
         if (ierr == 0 .and. i /= 1 .and. i /= 3) then
            call screening_option_str(scr_code, h, ierr)
            call emit_row('screen_opt_str', itoa(scr_code), trim(h) // char(9) // itoa(ierr))
         end if
      end do
      scr_code = screening_option('unknown_opt', ierr)
      call emit_row('screen_opt_err', 'unknown_opt', itoa(ierr))

      ! rates_warning_init & skip_warnings_dict lookups
      call rates_warning_init(.true., 10.0d0)
      call emit_row('warn_init', 'true_10', merge('T', 'F', warn_rates_for_high_temp) // char(9) // to_hex(max_safe_logT_for_rates))
      call rates_warning_init(.false., 11.5d0)
      call emit_row('warn_init', 'false_11.5', merge('T', 'F', warn_rates_for_high_temp) // char(9) // to_hex(max_safe_logT_for_rates))
      call rates_warning_init(.true., 10.0d0)

      call integer_dict_lookup(skip_warnings_dict, 'r_h1_wk_neut', rnum, ierr)
      call emit_row('skip_warn', 'r_h1_wk_neut', itoa(ierr))
      call integer_dict_lookup(skip_warnings_dict, 'r_be10_pn_b10', rnum, ierr)
      call emit_row('skip_warn', 'r_be10_pn_b10', itoa(ierr))
      call integer_dict_lookup(skip_warnings_dict, 'r_c12_ag_o16', rnum, ierr)
      call emit_row('skip_warn', 'r_c12_ag_o16', itoa(ierr))

      ! get/eval num reaction inputs/outputs across 1..rates_reaction_id_max (sample covering all arities + reverse)
      do ir = 1, rates_reaction_id_max
         if (ir <= 25 .or. mod(ir, 25) == 0 .or. ir == rates_reaction_id_max) then
            nin = get_num_reaction_inputs(ir)
            nout = get_num_reaction_outputs(ir)
            enin = eval_num_reaction_inputs(ir)
            enout = eval_num_reaction_outputs(ir)
            call emit_row('num_io', itoa(ir), trim(reaction_Name(ir)) // char(9) // &
               itoa(reaction_inputs(1, ir)) // ',' // itoa(reaction_inputs(2, ir)) // ',' // &
               itoa(reaction_inputs(3, ir)) // ',' // itoa(reaction_inputs(4, ir)) // ',' // &
               itoa(reaction_inputs(5, ir)) // ',' // itoa(reaction_inputs(6, ir)) // char(9) // &
               itoa(reaction_outputs(1, ir)) // ',' // itoa(reaction_outputs(2, ir)) // ',' // &
               itoa(reaction_outputs(3, ir)) // ',' // itoa(reaction_outputs(4, ir)) // ',' // &
               itoa(reaction_outputs(5, ir)) // ',' // itoa(reaction_outputs(6, ir)) // char(9) // &
               itoa(nin) // char(9) // itoa(nout) // char(9) // itoa(enin) // char(9) // itoa(enout))
         end if
      end do
      ! Also check reaclib_reverse on first 11 chapters
      do i = 1, 11
         rnum = 0
         do ir = 1, reaclib_rates% nreactions
            if (reaclib_rates% chapter(ir) == i) then
               rnum = ir; exit
            end if
         end do
         if (rnum > 0) then
            idx_rev = reaclib_reverse(trim(reaclib_rates% reverse_handle(rnum)))
            call emit_row('reaclib_rev_chk', itoa(i), trim(reaclib_rates% reaction_handle(rnum)) // char(9) // &
               trim(reaclib_rates% reverse_handle(rnum)) // char(9) // itoa(merge(1, 0, idx_rev > 0)))
         end if
      end do

      ! rates_two_to_one & rates_two_to_two reverse factors (including non-zero spin cases for #1439!)
      do i = 1, 4
         select case (i)
         case (1); iso_ids(1:3) = [ic12, ih1, in13]; q = 1.9435d0; t9 = 0.05d0
         case (2); iso_ids(1:3) = [ic12, ihe4, io16]; q = 7.1619d0; t9 = 0.25d0
         case (3); iso_ids(1:3) = [in14, ih1, io15]; q = 7.2968d0; t9 = 1.0d0
         case (4); iso_ids(1:3) = [ine20, ihe4, img24]; q = 9.3166d0; t9 = 5.0d0
         end select
         t932 = t9 * sqrt(t9)
         call rates_two_to_one_coeffs_for_reverse_factor(q, iso_ids(1), iso_ids(2), iso_ids(3), a, b, ierr)
         call rates_two_to_one_reverse_factor(q, t9, t932, iso_ids(1), iso_ids(2), iso_ids(3), rev, drev_dt, ierr)
         call emit_row('rev_2to1', itoa(i), to_hex(q) // char(9) // to_hex(t9) // char(9) // to_hex(t932) // &
            char(9) // trim(chem_isos% name(iso_ids(1))) // ',' // trim(chem_isos% name(iso_ids(2))) // ',' // &
            trim(chem_isos% name(iso_ids(3))) // char(9) // to_hex(a) // char(9) // to_hex(b) // char(9) // &
            to_hex(rev) // char(9) // to_hex(drev_dt))
      end do

      do i = 1, 5
         select case (i)
         case (1); iso_ids(1:4) = [io16, io16, ihe4, isi28]; q = 9.5930d0; t9 = 2.0d0
         case (2); iso_ids(1:4) = [io16, io16, ih1, ip31]; q = 7.6780d0; t9 = 2.5d0
         case (3); iso_ids(1:4) = [ic12, ic12, ih1, ina23]; q = 2.2400d0; t9 = 0.8d0
         case (4); iso_ids(1:4) = [ili7, ih1, ihe4, ihe4]; q = 17.346d0; t9 = 0.1d0
         case (5); iso_ids(1:4) = [ine20, ihe4, ih1, ina23]; q = -2.378d0; t9 = 3.0d0
         end select
         call rates_two_to_two_coeffs_for_reverse_factor(q, iso_ids(1), iso_ids(2), iso_ids(3), iso_ids(4), a, b, ierr)
         call rates_two_to_two_reverse_factor(q, t9, iso_ids(1), iso_ids(2), iso_ids(3), iso_ids(4), rev, drev_dt, ierr)
         call emit_row('rev_2to2', itoa(i), to_hex(q) // char(9) // to_hex(t9) // char(9) // &
            trim(chem_isos% name(iso_ids(1))) // ',' // trim(chem_isos% name(iso_ids(2))) // ',' // &
            trim(chem_isos% name(iso_ids(3))) // ',' // trim(chem_isos% name(iso_ids(4))) // char(9) // &
            to_hex(a) // char(9) // to_hex(b) // char(9) // to_hex(rev) // char(9) // to_hex(drev_dt))
      end do

      ! Handle creation matrix (all chapters 1..11, flags '-', 'e', 'w', reverse, special pp/he3/be7, unsorted)
      call emit_handle_case(1, 1, [ih3, ihe3], .false., '-')
      call emit_handle_case(1, 1, [ih3, ihe3], .true., '-')
      call emit_handle_case(1, 1, [ihe3, ih3], .false., 'e')
      call emit_handle_case(1, 1, [ibe7, ili7], .false., 'e')
      call emit_handle_case(1, 1, [ih3, ihe3], .false., 'e')
      call emit_handle_case(1, 1, [ic14, in14], .false., 'w')
      call emit_handle_case(1, 1, [ih3, ihe3], .true., 'e')
      call emit_handle_case(1, 1, [ic14, in14], .true., 'w')
      call emit_handle_case(2, 1, [ih1, ih1, ih2], .false., 'e')
      call emit_handle_case(2, 1, [ih1, ih1, ih2], .false., 'w')
      call emit_handle_case(2, 1, [io16, ic12, isi28], .false., '-')
      call emit_handle_case(2, 1, [ic12, ihe4, io16], .true., '-')
      call emit_handle_case(1, 2, [ih2, ih1, ineut], .false., '-')
      call emit_handle_case(1, 3, [id_li11, ibe9, ineut, ineut], .false., '-')
      call emit_handle_case(1, 4, [id_b17, ic14, ineut, ineut, ineut], .false., 'w')
      call emit_handle_case(2, 2, [ina23, ih1, ihe4, ine20], .false., '-')
      call emit_handle_case(2, 2, [ic12, ic12, ihe4, ine20], .true., '-')
      call emit_handle_case(2, 3, [ih3, ih3, ihe4, ineut, ineut], .false., '-')
      call emit_handle_case(2, 4, [ili7, ih3, ihe4, ihe4, ineut, ineut], .false., '-')
      call emit_handle_case(3, 1, [ihe4, ihe4, ihe4, ic12], .false., '-')
      call emit_handle_case(3, 2, [ih1, ih1, ineut, ih2, ih1], .false., '-')
      call emit_handle_case(4, 2, [ihe4, ihe4, ineut, ineut, ili7, ih3], .false., '-')

      ! set_up_network_information & assign_weights spot checks across chapters + symmetric inputs
      call set_up_network_information(reaclib_rates)
      call assign_weights(reaclib_rates)
      call emit_row('net_info', 'reaclib_rates', itoa(reaclib_rates% nchapters_included) // char(9) // &
         itoa(reaclib_rates% bookmarks(1, 1)) // char(9) // itoa(reaclib_rates% bookmarks(2, 1)) // char(9) // &
         itoa(reaclib_rates% bookmarks(1, 4)) // char(9) // itoa(reaclib_rates% bookmarks(2, 4)))
      do i = 1, 11
         rnum = 0
         do ir = 1, reaclib_rates% nreactions
            if (reaclib_rates% chapter(ir) == i) then
               rnum = ir; exit
            end if
         end do
         if (rnum > 0) then
            call emit_row('assign_wt', trim(reaclib_rates% reaction_handle(rnum)), &
               itoa(reaclib_rates% chapter(rnum)) // char(9) // &
               safe_iso_name(reaclib_rates% pspecies(1, rnum)) // ',' // &
               safe_iso_name(reaclib_rates% pspecies(2, rnum)) // ',' // &
               safe_iso_name(reaclib_rates% pspecies(3, rnum)) // ',' // &
               safe_iso_name(reaclib_rates% pspecies(4, rnum)) // ',' // &
               safe_iso_name(reaclib_rates% pspecies(5, rnum)) // ',' // &
               safe_iso_name(reaclib_rates% pspecies(6, rnum)) // char(9) // &
               to_hex(reaclib_rates% weight(rnum)) // char(9) // to_hex(reaclib_rates% weight_reverse(rnum)))
         end if
      end do
      ! Also emit symmetric 2->1, 2->2, 3->1 weights (h1+h1->h2, c12+c12->he4+ne20, 3*he4->c12)
      do i = 1, 3
         select case (i)
         case (1); h = 'r_h1_h1_wk_h2'
         case (2); h = 'r_c12_c12_to_he4_ne20'
         case (3); h = 'r_he4_he4_he4_to_c12'
         end select
         rnum = reaclib_index(trim(h))
         if (rnum > 0) then
            call emit_row('assign_wt', trim(reaclib_rates% reaction_handle(rnum)), &
               itoa(reaclib_rates% chapter(rnum)) // char(9) // &
               safe_iso_name(reaclib_rates% pspecies(1, rnum)) // ',' // &
               safe_iso_name(reaclib_rates% pspecies(2, rnum)) // ',' // &
               safe_iso_name(reaclib_rates% pspecies(3, rnum)) // ',' // &
               safe_iso_name(reaclib_rates% pspecies(4, rnum)) // ',' // &
               safe_iso_name(reaclib_rates% pspecies(5, rnum)) // ',' // &
               safe_iso_name(reaclib_rates% pspecies(6, rnum)) // char(9) // &
               to_hex(reaclib_rates% weight(rnum)) // char(9) // to_hex(reaclib_rates% weight_reverse(rnum)))
         end if
      end do

      ! rates_eval_reaclib_21 / do_eval_reaclib_21 and _22
      temp = 2.0d8; den = 1.0d4
      do i = 1, 3
         select case (i)
         case (1); ir = lookup_rate_name('r_c12_pg_n13'); h = 'r_c12_pg_n13'
         case (2); ir = lookup_rate_name('r_n14_pg_o15'); h = 'r_n14_pg_o15'
         case (3); ir = lookup_rate_name('r_c12_ag_o16'); h = 'r_c12_ag_o16'
         end select
         call get_reaclib_rate_and_dlnT(ir, temp, lam, dlam, rlam, drlam, ierr)
         call rates_eval_reaclib_21(ir, temp, den, rate_raw, rev_raw, ierr)
         call emit_row('eval_21', trim(h), to_hex(temp) // char(9) // to_hex(den) // char(9) // &
            to_hex(lam) // char(9) // to_hex(dlam) // char(9) // to_hex(rlam) // char(9) // to_hex(drlam) // &
            char(9) // to_hex(rate_raw(1)) // char(9) // to_hex(rate_raw(2)) // char(9) // to_hex(rate_raw(3)) // &
            char(9) // to_hex(rev_raw(1)) // char(9) // to_hex(rev_raw(2)) // char(9) // to_hex(rev_raw(3)))
      end do
      do i = 1, 3
         select case (i)
         case (1); ir = lookup_rate_name('r_li7_pa_he4'); h = 'r_li7_pa_he4'
         case (2); ir = lookup_rate_name('r_n15_pa_c12'); h = 'r_n15_pa_c12'
         case (3); ir = lookup_rate_name('r_c12_c12_to_h1_na23'); h = 'r_c12_c12_to_h1_na23'
         end select
         call get_reaclib_rate_and_dlnT(ir, temp, lam, dlam, rlam, drlam, ierr)
         call rates_eval_reaclib_22(ir, temp, den, rate_raw, rev_raw, ierr)
         call emit_row('eval_22', trim(h), to_hex(temp) // char(9) // to_hex(den) // char(9) // &
            to_hex(lam) // char(9) // to_hex(dlam) // char(9) // to_hex(rlam) // char(9) // to_hex(drlam) // &
            char(9) // to_hex(rate_raw(1)) // char(9) // to_hex(rate_raw(2)) // char(9) // to_hex(rate_raw(3)) // &
            char(9) // to_hex(rev_raw(1)) // char(9) // to_hex(rev_raw(2)) // char(9) // to_hex(rev_raw(3)))
      end do
   end subroutine run_rates_api_and_reaclib_support

   subroutine emit_handle_case(nin, nout, ids, rev, flag)
      integer, intent(in) :: nin, nout, ids(:)
      logical, intent(in) :: rev
      character(len=1), intent(in) :: flag
      character(len=128) :: h1, h2, h3, h4, h5, names
      integer :: k
      names = trim(chem_isos% name(ids(1)))
      do k = 2, nin
         names = trim(names) // ',' // trim(chem_isos% name(ids(k)))
      end do
      names = trim(names) // '->' // trim(chem_isos% name(ids(nin+1)))
      do k = nin+2, nin+nout
         names = trim(names) // ',' // trim(chem_isos% name(ids(k)))
      end do
      call get1_reaction_handle(nin, nout, ids, chem_isos, rev, flag, h1)
      if (.not. rev .and. flag == '-') then
         call reac_sup_handle(nin, nout, ids, '-', h2)
         call reaclib_create_handle(nin, nout, ids, h3)
         call emit_row('handle', trim(names) // '|' // flag // '|' // merge('T', 'F', rev), &
            trim(h1) // char(9) // trim(h2) // char(9) // trim(h3))
      else if (rev .and. flag == '-') then
         call reac_sup_rev_handle(nin, nout, ids, h2)
         call reaclib_create_reverse_handle(nin, nout, ids, h3)
         call reac_sup_get_rev_handle(nin, nout, ids, chem_isos, h4)
         call emit_row('handle_rev', trim(names) // '|' // flag // '|T', &
            trim(h1) // char(9) // trim(h2) // char(9) // trim(h3) // char(9) // trim(h4))
      else if (.not. rev .and. flag == 'e') then
         call reaclib_create_ec_handle(nin, nout, ids, h2)
         call emit_row('handle_ec', trim(names) // '|e|F', trim(h1) // char(9) // trim(h2))
      else if (.not. rev .and. flag == 'w') then
         call reaclib_create_wk_handle(nin, nout, ids, h2)
         call emit_row('handle_wk', trim(names) // '|w|F', trim(h1) // char(9) // trim(h2))
      else
         call emit_row('handle_other', trim(names) // '|' // flag // '|' // merge('T', 'F', rev), trim(h1))
      end if
      call create_reaction_handle(nin, nout, ids, chem_isos, rev, flag, h5)
      call emit_row('handle_pub', trim(names) // '|' // flag // '|' // merge('T', 'F', rev), trim(h5))
   end subroutine emit_handle_case

   subroutine run_raw_and_weak_user_tables()
      integer :: ierr, i, j, k, wid, ir
      character(len=32) :: lhs, rhs
      character(len=256) :: saved_dir, custom_dir
      character(len=64) :: wnames(7)
      real(dp) :: ts(3), rr_arr(10), rr_val
      integer :: irs(10), w_ids(1)
      type(T_Factors), target :: tf
      type(T_Factors), pointer :: tf_ptr
      real(dp) :: w_t9s(3), w_lys(3), yeho
      real(dp) :: lam(1), dlt(1), dlr(1), qtot(1), dqt(1), dqr(1), qneu(1), dnt(1), dnr(1)
      logical :: saved_suzuki

      ! lookup_rate_name (valid 1..316 + missing)
      call lookup_rate_name_check('rpp_to_he3')
      call lookup_rate_name_check('r_c12_ag_o16')
      call lookup_rate_name_check('r1')
      call lookup_rate_name_check('r9')
      call lookup_rate_name_check('not_a_real_reaction')

      ! parse_weak_rate_name
      wnames = [ &
         character(len=64) :: &
         'r_n14_wk_c14', 'r_c14_wk-minus_n14', 'r_be7_wk_li7', 'r_fe56_wk-minus_co56   ', &
         'r_o14_wk_n14_extra', 'r_c14_wk-_n14', 'invalid_bad_name' ]
      do i = 1, 7
         ierr = 0
         lhs = ''
         rhs = ''
         call parse_weak_rate_name(wnames(i), lhs, rhs, ierr)
         call emit_row('parse_wk', trim(wnames(i)), itoa(ierr) // char(9) // trim(lhs) // char(9) // trim(rhs))
      end do

      ! set_raw_rates across 10 diverse reactions (incl. op_code 0, 1, 2, analytic, jina)
      irs = [ &
         lookup_rate_name('rpp_to_he3'), &
         lookup_rate_name('r_c12_ag_o16'), &
         lookup_rate_name('r_he4_he4_he4_to_c12'), &
         lookup_rate_name('r_c12_pg_n13'), &
         lookup_rate_name('r_n14_pg_o15'), &
         lookup_rate_name('r_o16_ag_ne20'), &
         lookup_rate_name('r_al26-1_to_al26-2'), &
         lookup_rate_name('r1'), &
         lookup_rate_name('r_fe54_ap_co57'), &
         lookup_rate_name('r_o16_ga_c12') ]
      do j = 1, 10
         if (irs(j) <= 0) stop 'invalid reaction id in set_raw_rates'
      end do
      ts = [ 1.0d7, 2.0d8, 3.0d9 ]
      do i = 1, 3
         call tfactors(tf, log10(ts(i)), ts(i))
         call set_raw_rates(10, irs, ts(i), tf, rr_arr, ierr)
         do j = 1, 10
            call emit_row('raw_rates', trim(reaction_Name(irs(j))), to_hex(ts(i)) // char(9) // to_hex(rr_arr(j)))
         end do
      end do

      ! eval_weaklib / Suzuki blend + reach gap closer (eval_weak.f90:227)
      saved_suzuki = use_suzuki_tables
      w_t9s = [ 0.005d0, 0.4d0, 2.5d0 ]
      w_lys = [ 1.0d0, 5.0d0, 9.0d0 ]
      do i = 1, 3
         do j = 1, 3
            yeho = 10.0d0 ** w_lys(j)
            do k = 1, 3
               select case (k)
               case (1); wid = get_weak_rate_id('n14', 'c14')
               case (2); wid = get_weak_rate_id('f20', 'ne20')
               case (3); wid = get_weak_rate_id('fe56', 'mn56')
               end select
               if (wid > 0) then
                  w_ids(1) = wid
                  use_suzuki_tables = .true.
                  ierr = 0
                  call do_eval_weaklib_reaction_info(1, w_ids, w_t9s(i), yeho, &
                     0.0d0, 0.0d0, 0.0d0, lam, dlt, dlr, qtot, dqt, dqr, qneu, dnt, dnr, ierr)
                  call emit_row('eval_weaklib', itoa(k) // '_suzT', to_hex(w_t9s(i)) // char(9) // to_hex(yeho) // &
                     char(9) // itoa(ierr) // char(9) // to_hex(lam(1)) // char(9) // to_hex(dlt(1)) // char(9) // &
                     to_hex(dlr(1)) // char(9) // to_hex(qtot(1)) // char(9) // to_hex(qneu(1)))
                  use_suzuki_tables = .false.
                  ierr = 0
                  call do_eval_weaklib_reaction_info(1, w_ids, w_t9s(i), yeho, &
                     0.0d0, 0.0d0, 0.0d0, lam, dlt, dlr, qtot, dqt, dqr, qneu, dnt, dnr, ierr)
                  call emit_row('eval_weaklib', itoa(k) // '_suzF', to_hex(w_t9s(i)) // char(9) // to_hex(yeho) // &
                     char(9) // itoa(ierr) // char(9) // to_hex(lam(1)) // char(9) // to_hex(dlt(1)) // char(9) // &
                     to_hex(dlr(1)) // char(9) // to_hex(qtot(1)) // char(9) // to_hex(qneu(1)))
               end if
            end do
         end do
      end do
      use_suzuki_tables = saved_suzuki

      ! Emit builtin S13 be7->li7 loaded by default load_user_weak_tables during rates_init
      wid = get_weak_rate_id('be7', 'li7')
      if (wid > 0) then
         call emit_row('user_weak', 'be7_li7_dims', itoa(weak_reactions_tables(wid)% t% num_T9) // char(9) // &
            itoa(weak_reactions_tables(wid)% t% num_lYeRho))
         call emit_row('user_weak', 'be7_li7_vals', &
            to_hex(weak_reactions_tables(wid)% t% T9s(1)) // char(9) // &
            to_hex(weak_reactions_tables(wid)% t% lYeRhos(1)) // char(9) // &
            to_hex(weak_reactions_tables(wid)% t% data(1, 1, 1, 1)) // char(9) // &
            to_hex(weak_reactions_tables(wid)% t% data(1, 1, 1, 2)) // char(9) // &
            to_hex(weak_reactions_tables(wid)% t% data(1, 1, 1, 3)))
      end if

      ! Verify builtin get_raw_rate for r_c12_ag_o16 at logT=8.5 without needing external $MESA_DIR case files
      call init_raw_rates_records(ierr)
      if (ierr == 0) then
         ir = lookup_rate_name('r_c12_ag_o16')
         call tfactors(tf, 8.5d0, 10.0d0**8.5d0)
         tf_ptr => tf
         call get_raw_rate(ir, 10.0d0**8.5d0, tf_ptr, rr_val, ierr)
         call emit_row('custom_rate_list', 'get_raw_r_c12_ag_o16', itoa(ierr) // char(9) // to_hex(rr_val))
      end if
   end subroutine run_raw_and_weak_user_tables

   subroutine lookup_rate_name_check(name)
      character(len=*), intent(in) :: name
      integer :: ir
      ir = lookup_rate_name(name)
      call emit_row('lookup_rate', trim(name), itoa(ir))
   end subroutine lookup_rate_name_check

   subroutine run_reach_closers()
      real(dp) :: rpen, rnep, spen, snep
      type(Screen_Info) :: sc
      real(dp) :: scor, dsc_dt, dsc_dd
      real(dp) :: zs13, zhat, zhat2, lzav, aznut, zs13inv
      real(dp) :: t_arr(7), rho_arr(7), iso_y(2), iso_z158(2)
      integer :: i, ierr, mode, scr_mode
      ! 1) ecapnuc eta > 680 (ratelib.f90:4526, 4536)
      call ecapnuc(700.0d0, 1.0d9, 1.0d9, rpen, rnep, spen, snep)
      call emit_row('ecapnuc_hieta', 'eta700', to_hex(700.0d0) // char(9) // to_hex(1.0d9) // char(9) // &
         to_hex(1.0d9) // char(9) // to_hex(rpen) // char(9) // to_hex(rnep) // char(9) // &
         to_hex(spen) // char(9) // to_hex(snep))

      ! 2) screen_set_context + screen_init_AZ_info + screen_pair across neutral z1=0, extended intermediate, and chugunov blend
      t_arr = [ 5.0d7, 1.0d8, 1.5d8, 2.0d8, 1.0d8, 2.0d8, 4.0d8 ]
      rho_arr = [ 1.0d3, 1.0d3, 5.0d4, 1.0d4, 5.0d5, 3.0d6, 1.0d7 ]
      iso_y = [ 0.041666666666666664d0, 0.03125d0 ]
      iso_z158 = [ 6.0d0**1.58d0, 8.0d0**1.58d0 ]
      do mode = 1, 4
         select case (mode)
         case (1); scr_mode = no_screening
         case (2); scr_mode = extended_screening
         case (3); scr_mode = salpeter_screening
         case (4); scr_mode = chugunov_screening
         end select
         do i = 1, 7
            call screen_set_context(sc, t_arr(i), rho_arr(i), log10(t_arr(i)), log10(rho_arr(i)), &
               7.0d0, 14.0d0, 50.0d0, scr_mode, 2, iso_y, iso_z158)
            ! z1=0 neutron hit
            ierr = 0
            call screen_init_AZ_info(1.0d0, 0.0d0, 12.0d0, 6.0d0, zs13, zhat, zhat2, lzav, aznut, zs13inv, ierr)
            call screen_pair(sc, 1.0d0, 0.0d0, 12.0d0, 6.0d0, scr_mode, &
               zs13, zhat, zhat2, lzav, aznut, zs13inv, -10.0d0, scor, dsc_dt, dsc_dd, ierr)
            call emit_row('screen_edge', itoa(mode) // '_n_c12', to_hex(t_arr(i)) // char(9) // to_hex(rho_arr(i)) // &
               char(9) // itoa(merge(0, ierr, mode == 1)) // char(9) // to_hex(scor) // char(9) // &
               to_hex(dsc_dt) // char(9) // to_hex(dsc_dd))
            ! (c12, c12) hit
            ierr = 0
            call screen_init_AZ_info(12.0d0, 6.0d0, 12.0d0, 6.0d0, zs13, zhat, zhat2, lzav, aznut, zs13inv, ierr)
            call screen_pair(sc, 12.0d0, 6.0d0, 12.0d0, 6.0d0, scr_mode, &
               zs13, zhat, zhat2, lzav, aznut, zs13inv, -10.0d0, scor, dsc_dt, dsc_dd, ierr)
            call emit_row('screen_edge', itoa(mode) // '_c12_c12', to_hex(t_arr(i)) // char(9) // to_hex(rho_arr(i)) // &
               char(9) // itoa(merge(0, ierr, mode == 1)) // char(9) // to_hex(scor) // char(9) // &
               to_hex(dsc_dt) // char(9) // to_hex(dsc_dd))
         end do
      end do
   end subroutine run_reach_closers

end program gen_rates_r2_oracles
