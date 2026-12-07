! SPDX-License-Identifier: GPL-3.0-or-later
! Generate extended IEEE-754 hex + decimal nuclear reaction rates (`rates`)
! reference vectors against compiled MESA 26.4.1 (`librates.a` + `CRMATH`)
! covering coulomb, screen context/AZ/chugunov/salpeter, eval_psi, ecapture,
! ecapnuc, pycno, all 58 T_Factors, all 26 analytic ratelib rates, reaclib
! helpers, all 316 raw_rates, RateTable1D forward/reverse, and all 69 Suzuki
! + weaklib tables (#161).

program gen_rates_extended_oracles
   use, intrinsic :: iso_fortran_env, only: int64
   use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan, &
      ieee_positive_inf, ieee_negative_inf
   use auto_diff, only: auto_diff_real_2var_order1
   use chem_def, only: chem_isos, nuclide_data, &
      ih1, ih2, ihe3, ihe4, ic12, in14, io16, isi28, ineut
   use chem_lib, only: chem_init
   use const_def, only: dp
   use const_lib, only: const_init
   use coulomb, only: do_coulomb_set_context
   use eval_coulomb, only: None, DGC1973, I1993, PCR2009, ThomasFermi, Itoh2002, &
      do_mui_coulomb, mui_coulomb_DGC1973, mui_coulomb_I1993, mui_coulomb_PCR2009, &
      do_Vs_coulomb, Vs_coulomb_TF, Vs_coulomb_Itoh
   use eval_ecapture, only: do_eval_ecapture_reaction_info
   use eval_psi, only: fd_integral, do_psi_Iec_and_Jec, do_psi_Iee_and_Jee
   use eval_weak, only: do_eval_weaklib_reaction_info
   use math_lib, only: math_init, exp10, pow
   use pycno, only: FL_epsnuc_3alf
   use ratelib
   use rates_def
   use rates_lib, only: rates_init, rates_warning_init, read_raw_rates_records, &
      read_rate_from_file, screen_set_context, screen_pair, eval_salpeter_screening, &
      coulomb_set_context, eval_tfactors, get_raw_rate, get_raw_rates, &
      rates_reaction_id, get_weak_rate_id, get_weak_info_list_id, &
      get_ecapture_rate_id, get_ecapture_info_list_id, eval_ecapture_reaction_info, &
      eval_FL_epsnuc_3alf, eval_ecapnuc_rate, screening_option, &
      is_weak_reaction, eval_weak_reaction_info, &
      get_mui_value, get_vs_value, reaclib_indices_for_reaction, &
      reaclib_lookup, reaclib_reaction_rates
   use raw_rates, only: set_raw_rate, set_raw_rates, eval_raw_rate, &
      eval_which_raw_rate, eval_table, eval_table_reverse, &
      get_interp_table, get_reaclib_rate_and_dlnT
   use reaclib_eval, only: reaction_rates, compute_some_lambdas, &
      compute_some_inverse_lambdas, do_reaclib_indices_for_reaction, &
      do_reaclib_lookup, do_reaclib_reaction_rates
   use screen, only: do_screen_set_context
   use screen5, only: screen5_init_AZ_info
   use screening_chugunov, only: eval_screen_chugunov
   use suzuki_tables, only: num_suzuki_reactions, suzuki_lhs_nuclide_name, &
      suzuki_rhs_nuclide_name, suzuki_reactions_tables, suzuki_rate_table
   implicit none

   character(len=512) :: mesa_dir, out_path, sdk_ver, mesa_ver, ec_states, ec_trans
   integer :: ierr, u, row_id

   call get_environment_variable('MESA_DIR', mesa_dir)
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_rates_extended_oracles.tsv'
   end if

   ierr = 0
   call const_init(mesa_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'

   ec_states = trim(mesa_dir) // '/star/test_suite/wd_aic/aic.states'
   ec_trans = trim(mesa_dir) // '/star/test_suite/wd_aic/aic.transitions'
   call rates_init('reactions.list', '', 'rate_tables', .true., .true., &
      trim(ec_states), trim(ec_trans), '', ierr)
   if (ierr /= 0) stop 'rates_init failed'
   call rates_warning_init(.false., 10.0_dp)
   call read_raw_rates_records(ierr)
   if (ierr /= 0) stop 'read_raw_rates_records failed'
   call read_ver(mesa_dir, mesa_ver)

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open extended output file'

   write(u, '(A)') '# SPYRES MESA 26.4.1 extended nuclear reaction rates (rates) oracle vectors (#161)'
   write(u, '(A)') '# mesa_version: ' // trim(mesa_ver)
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(sdk_ver)
   write(u, '(A)') '# math_backend: CRMATH'
   write(u, '(A)') 'row_id	section	case_label	in1_hex	in2_hex	in3_hex	in4_hex	in5_hex	out_name	raw_bits_hex	decimal'

   row_id = 0
   call emit_coulomb_extended(u, row_id)
   call emit_screening_extended(u, row_id)
   call emit_eval_psi_section(u, row_id)
   call emit_ecapture_section(u, row_id)
   call emit_ecapnuc_and_pycno_section(u, row_id)
   call emit_tfactors_section(u, row_id)
   call emit_ratelib_analytic_section(u, row_id)
   call emit_reaclib_ext_section(u, row_id)
   call emit_raw_rates_and_tables_section(u, row_id, mesa_dir)
   call emit_weak_ext_section(u, row_id)

   close(u)
   write(*, '(A,I0,A)') 'Wrote ', row_id, ' extended rates oracle rows.'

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

   pure function to_hex(x) result(h)
      real(dp), intent(in) :: x
      character(len=18) :: h
      integer(int64) :: bits
      bits = transfer(x, 0_int64)
      write(h, '("0x", Z16.16)') bits
   end function to_hex

   subroutine write_row(u, row_id, sec, lbl, x1, x2, x3, x4, x5, oname, val)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      character(len=*), intent(in) :: sec, lbl, oname
      real(dp), intent(in) :: x1, x2, x3, x4, x5, val
      row_id = row_id + 1
      write(u, '(I0,A,A,A,A,5(A,A),A,A,A,A,A,ES25.17E3)') &
         row_id, char(9), trim(sec), char(9), trim(lbl), &
         char(9), to_hex(x1), char(9), to_hex(x2), char(9), to_hex(x3), &
         char(9), to_hex(x4), char(9), to_hex(x5), &
         char(9), trim(oname), char(9), to_hex(val), char(9), val
   end subroutine write_row

   subroutine emit_ad3(u, row_id, sec, lbl, x1, x2, x3, x4, x5, base, ad)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      character(len=*), intent(in) :: sec, lbl, base
      real(dp), intent(in) :: x1, x2, x3, x4, x5
      type(auto_diff_real_2var_order1), intent(in) :: ad
      call write_row(u, row_id, sec, lbl, x1, x2, x3, x4, x5, trim(base)//'_val', ad%val)
      call write_row(u, row_id, sec, lbl, x1, x2, x3, x4, x5, trim(base)//'_d1', ad%d1val1)
      call write_row(u, row_id, sec, lbl, x1, x2, x3, x4, x5, trim(base)//'_d2', ad%d1val2)
   end subroutine emit_ad3

   subroutine emit_coulomb_extended(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      type(Coulomb_Info), pointer :: cc
      type(auto_diff_real_2var_order1) :: ad
      real(dp) :: lt, lr, t, d, zb, ab, z2b, z
      integer :: s, k, ierr, opt_id
      real(dp), parameter :: lts(2) = [8.45_dp, 7.50_dp]
      real(dp), parameter :: lrs(2) = [9.35_dp, 16.00_dp]
      real(dp), parameter :: zbs(2) = [10.909090909090908_dp, 12.0_dp]
      real(dp), parameter :: abs_v(2) = [21.818181818181817_dp, 24.0_dp]
      real(dp), parameter :: z2bs(2) = [119.81818181818181_dp, 144.0_dp]
      character(len=16), parameter :: slbls(2) = [character(len=16) :: 'wd_dense', 'ultra_dense']
      integer, parameter :: mui_opts(4) = [None, DGC1973, I1993, PCR2009]
      character(len=16), parameter :: mui_names(4) = [character(len=16) :: 'none', 'DGC1973', 'I1993', 'PCR2009']
      integer, parameter :: vs_opts(3) = [None, ThomasFermi, Itoh2002]
      character(len=16), parameter :: vs_names(3) = [character(len=16) :: 'none', 'ThomasFermi', 'Itoh2002']
      character(len=16), parameter :: sc_names(5) = [ &
         character(len=16) :: '', 'no_screening', 'extended', 'salpeter', 'chugunov']
      character(len=16), parameter :: sc_lbls(5) = [ &
         character(len=16) :: 'blank', 'no_screening', 'extended', 'salpeter', 'chugunov']
      character(len=16), parameter :: sc_case_names(4) = [ &
         character(len=16) :: 'EXtended', 'SALPETER', 'No_Screening  ', 'chugunov  ']
      character(len=24), parameter :: sc_case_lbls(4) = [ &
         character(len=24) :: 'EXtended', 'SALPETER', 'trail_no_screening', 'trail_chugunov']
      character(len=16), parameter :: sc_err_names(3) = [ &
         character(len=16) :: 'off', 'none', '  extended']
      character(len=24), parameter :: sc_err_lbls(3) = [ &
         character(len=24) :: 'off', 'none', 'lead_extended']

      allocate(cc)
      do s = 1, 2
         lt = lts(s); lr = lrs(s)
         t = exp10(lt); d = exp10(lr)
         zb = zbs(s); ab = abs_v(s); z2b = z2bs(s)
         if (s == 1) then
            call do_coulomb_set_context(cc, t, d, lt, lr, zb, ab, z2b)
         else
            call coulomb_set_context(cc, t, d, log10(t), log10(d), zb, ab, z2b)
         end if
         call write_row(u, row_id, 'coulomb_ctx', trim(slbls(s)), t, d, zb, ab, z2b, 'temp', cc%temp)
         call write_row(u, row_id, 'coulomb_ctx', trim(slbls(s)), t, d, zb, ab, z2b, 'den', cc%den)
         call write_row(u, row_id, 'coulomb_ctx', trim(slbls(s)), t, d, zb, ab, z2b, 'logT', cc%logT)
         call write_row(u, row_id, 'coulomb_ctx', trim(slbls(s)), t, d, zb, ab, z2b, 'logRho', cc%logRho)
         call write_row(u, row_id, 'coulomb_ctx', trim(slbls(s)), t, d, zb, ab, z2b, 'zbar', cc%zbar)
         call write_row(u, row_id, 'coulomb_ctx', trim(slbls(s)), t, d, zb, ab, z2b, 'abar', cc%abar)
         call write_row(u, row_id, 'coulomb_ctx', trim(slbls(s)), t, d, zb, ab, z2b, 'z2bar', cc%z2bar)
         call emit_ad3(u, row_id, 'coulomb_ctx', trim(slbls(s)), t, d, zb, ab, z2b, 'gamma_e', cc%gamma_e)
         call emit_ad3(u, row_id, 'coulomb_ctx', trim(slbls(s)), t, d, zb, ab, z2b, 'rs', cc%rs)

         z = 12.0_dp
         do k = 1, 4
            which_mui_coulomb = mui_opts(k)
            ad = do_mui_coulomb(cc, z)
            call emit_ad3(u, row_id, 'coulomb_mui', trim(slbls(s))//':'//trim(mui_names(k)), &
               t, d, zb, ab, z, 'do_mui', ad)
         end do
         call emit_ad3(u, row_id, 'coulomb_mui', trim(slbls(s))//':direct_DGC1973', &
            t, d, zb, ab, z, 'direct', mui_coulomb_DGC1973(cc, z))
         call emit_ad3(u, row_id, 'coulomb_mui', trim(slbls(s))//':direct_I1993', &
            t, d, zb, ab, z, 'direct', mui_coulomb_I1993(cc, z))
         call emit_ad3(u, row_id, 'coulomb_mui', trim(slbls(s))//':direct_PCR2009', &
            t, d, zb, ab, z, 'direct', mui_coulomb_PCR2009(cc, z))

         do k = 1, 3
            which_vs_coulomb = vs_opts(k)
            ad = do_Vs_coulomb(cc, z)
            call emit_ad3(u, row_id, 'coulomb_vs', trim(slbls(s))//':'//trim(vs_names(k)), &
               t, d, zb, ab, z, 'do_vs', ad)
         end do
         call emit_ad3(u, row_id, 'coulomb_vs', trim(slbls(s))//':direct_TF', &
            t, d, zb, ab, z, 'direct', Vs_coulomb_TF(cc, z))
         call emit_ad3(u, row_id, 'coulomb_vs', trim(slbls(s))//':direct_Itoh2002', &
            t, d, zb, ab, z, 'direct', Vs_coulomb_Itoh(cc, z))
      end do

      do k = 1, 4
         opt_id = get_mui_value(trim(mui_names(k)))
         call write_row(u, row_id, 'option_id', 'mui:'//trim(mui_names(k)), &
            0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'id', dble(opt_id))
      end do
      do k = 1, 3
         opt_id = get_vs_value(trim(vs_names(k)))
         call write_row(u, row_id, 'option_id', 'vs:'//trim(vs_names(k)), &
            0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'id', dble(opt_id))
      end do
      do k = 1, 5
         opt_id = screening_option(trim(sc_names(k)), ierr)
         if (ierr /= 0) stop 'screening_option failed'
         call write_row(u, row_id, 'option_id', 'screen:'//trim(sc_lbls(k)), &
            0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'id', dble(opt_id))
      end do
      do k = 1, 4
         opt_id = screening_option(sc_case_names(k), ierr)
         if (ierr /= 0) stop 'screening_option case failed'
         call write_row(u, row_id, 'option_id', 'screen_case:'//trim(sc_case_lbls(k)), &
            0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'id', dble(opt_id))
      end do
      do k = 1, 3
         opt_id = screening_option(trim(sc_err_names(k)), ierr)
         if (ierr == 0) stop 'expected screening_option error'
         call write_row(u, row_id, 'option_id', 'screen_err:'//trim(sc_err_lbls(k)), &
            0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'rejected', 1.0_dp)
      end do

      deallocate(cc)
   end subroutine emit_coulomb_extended

   subroutine emit_screening_extended(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      type(Screen_Info) :: sc
      real(dp) :: y(3), z158(3), xfrac(3), aiso(3), ziso(3)
      real(dp) :: lt, lr, t, d, zb, ab, z2b, ytot
      real(dp) :: a1, z1, a2, z2, zs13, zhat, zhat2, lzav, aznut, zs13inv
      real(dp) :: scor, scordt, scordd, nanv, pinf
      integer :: k, j, ierr
      integer :: p1(6), p2(6)
      character(len=16), parameter :: plbls(6) = [ &
         character(len=16) :: 'h1_h1', 'he4_c12', 'h1_n14', 'c12_c12', 'o16_o16', 'neut_si28']
      character(len=32) :: lbl_az, lbl_sc

      nanv = ieee_value(1.0_dp, ieee_quiet_nan)
      pinf = ieee_value(1.0_dp, ieee_positive_inf)

      p1 = [ih1, ihe4, ih1, ic12, io16, ineut]
      p2 = [ih1, ic12, in14, ic12, io16, isi28]

      ! 1. do_screen_set_context / screen_set_context across He/C/O mix (22 fields)
      xfrac = [0.20_dp, 0.50_dp, 0.30_dp]
      aiso = [chem_isos%W(ihe4), chem_isos%W(ic12), chem_isos%W(io16)]
      ziso = [dble(chem_isos%Z(ihe4)), dble(chem_isos%Z(ic12)), dble(chem_isos%Z(io16))]
      ytot = 0.0_dp
      zb = 0.0_dp
      z2b = 0.0_dp
      do j = 1, 3
         y(j) = xfrac(j) / aiso(j)
         z158(j) = pow(ziso(j), 1.58_dp)
         ytot = ytot + y(j)
         zb = zb + y(j) * ziso(j)
         z2b = z2b + y(j) * ziso(j) * ziso(j)
      end do
      ab = 1.0_dp / ytot
      zb = zb * ab
      z2b = z2b * ab
      lt = 8.15_dp; lr = 5.40_dp
      t = exp10(lt); d = exp10(lr)
      call do_screen_set_context(sc, t, d, lt, lr, zb, ab, z2b, extended_screening, 3, y, z158)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'zbar13', sc%zbar13)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'z1pt58bar', sc%z1pt58bar)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'ytot', sc%ytot)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'rr', sc%rr)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'tempi', sc%tempi)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'dtempi', sc%dtempi)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'deni', sc%deni)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'pp', sc%pp)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'dppdt', sc%dppdt)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'dppdd', sc%dppdd)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'qlam0z', sc%qlam0z)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'qlam0zdt', sc%qlam0zdt)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'qlam0zdd', sc%qlam0zdd)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'taufac', sc%taufac)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'taufacdt', sc%taufacdt)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'xni', sc%xni)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'dxnidd', sc%dxnidd)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'aa', sc%aa)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'daadt', sc%daadt)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'daadd', sc%daadd)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'ntot', sc%ntot)
      call write_row(u, row_id, 'screen_ctx', 'he_c_o', t, d, zb, ab, z2b, 'a_e', sc%a_e)

      ! 2. screen5_init_AZ_info
      do k = 1, 6
         a1 = chem_isos%W(p1(k)); z1 = dble(chem_isos%Z(p1(k)))
         a2 = chem_isos%W(p2(k)); z2 = dble(chem_isos%Z(p2(k)))
         call screen5_init_AZ_info(zs13, zhat, zhat2, lzav, aznut, zs13inv, a1, z1, a2, z2, ierr)
         if (ierr /= 0) stop 'screen5_init_AZ_info failed'
         call write_row(u, row_id, 'screen5_az', trim(plbls(k)), a1, z1, a2, z2, 0.0_dp, 'zs13', zs13)
         call write_row(u, row_id, 'screen5_az', trim(plbls(k)), a1, z1, a2, z2, 0.0_dp, 'zhat', zhat)
         call write_row(u, row_id, 'screen5_az', trim(plbls(k)), a1, z1, a2, z2, 0.0_dp, 'zhat2', zhat2)
         call write_row(u, row_id, 'screen5_az', trim(plbls(k)), a1, z1, a2, z2, 0.0_dp, 'lzav', lzav)
         call write_row(u, row_id, 'screen5_az', trim(plbls(k)), a1, z1, a2, z2, 0.0_dp, 'aznut', aznut)
         call write_row(u, row_id, 'screen5_az', trim(plbls(k)), a1, z1, a2, z2, 0.0_dp, 'zs13inv', zs13inv)
      end do

      ! 2b. screen5_init_AZ_info NaN/Inf/underflow max(1d-99, z1*z2/(z1+z2)) edge cases
      do k = 1, 3
         if (k == 1) then
            a1 = 16.0_dp; z1 = pinf; a2 = 16.0_dp; z2 = pinf
            lbl_az = 'nan_inf_z_posinf'
         else if (k == 2) then
            a1 = 16.0_dp; z1 = nanv; a2 = 16.0_dp; z2 = 8.0_dp
            lbl_az = 'nan_z1'
         else
            a1 = 16.0_dp; z1 = 1.0e-120_dp; a2 = 16.0_dp; z2 = 8.0_dp
            lbl_az = 'underflow_z1'
         end if
         call screen5_init_AZ_info(zs13, zhat, zhat2, lzav, aznut, zs13inv, a1, z1, a2, z2, ierr)
         call write_row(u, row_id, 'screen5_az', trim(lbl_az), a1, z1, a2, z2, 0.0_dp, 'zs13', zs13)
         call write_row(u, row_id, 'screen5_az', trim(lbl_az), a1, z1, a2, z2, 0.0_dp, 'zhat', zhat)
         call write_row(u, row_id, 'screen5_az', trim(lbl_az), a1, z1, a2, z2, 0.0_dp, 'zhat2', zhat2)
         call write_row(u, row_id, 'screen5_az', trim(lbl_az), a1, z1, a2, z2, 0.0_dp, 'lzav', lzav)
         call write_row(u, row_id, 'screen5_az', trim(lbl_az), a1, z1, a2, z2, 0.0_dp, 'aznut', aznut)
         call write_row(u, row_id, 'screen5_az', trim(lbl_az), a1, z1, a2, z2, 0.0_dp, 'zs13inv', zs13inv)
      end do

      ! 3. Screening edge branches (h12 clamp, direct Salpeter, Chugunov zbar<=1, gam>=600)
      ! a) extended h12 > 300 clamp (cold dense O16+O16)
      lt = 6.30_dp; lr = 10.80_dp
      t = exp10(lt); d = exp10(lr)
      a1 = chem_isos%W(io16); z1 = dble(chem_isos%Z(io16))
      call screen5_init_AZ_info(zs13, zhat, zhat2, lzav, aznut, zs13inv, a1, z1, a1, z1, ierr)
      call screen_set_context(sc, t, d, lt, lr, 8.0_dp, 16.0_dp, 64.0_dp, extended_screening, 3, y, z158)
      call screen_pair(sc, a1, z1, a1, z1, extended_screening, zs13, zhat, zhat2, lzav, aznut, zs13inv, &
         rattab_tlo, scor, scordt, scordd, ierr)
      call write_row(u, row_id, 'screen_edge', 'extended:h12_max:o16_o16', t, d, 8.0_dp, 16.0_dp, 64.0_dp, 'scor', scor)
      call write_row(u, row_id, 'screen_edge', 'extended:h12_max:o16_o16', t, d, 8.0_dp, 16.0_dp, 64.0_dp, 'dscor_dt', scordt)
      call write_row(u, row_id, 'screen_edge', 'extended:h12_max:o16_o16', t, d, 8.0_dp, 16.0_dp, 64.0_dp, 'dscor_dd', scordd)

      ! b) direct eval_salpeter_screening
      lt = 7.7110722845770692_dp; lr = 4.5306372623742392_dp
      t = exp10(lt); d = exp10(lr)
      zb = 2.0156203413143605_dp; ab = 4.0312406826287210_dp; z2b = 4.1624054993206103_dp
      call screen_set_context(sc, t, d, lt, lr, zb, ab, z2b, salpeter_screening, 3, y, z158)
      call eval_salpeter_screening(sc, 2.0_dp, 6.0_dp, scor, scordt, scordd, ierr)
      call write_row(u, row_id, 'screen_edge', 'salpeter:direct:he4_c12', t, d, zb, ab, z2b, 'scor', scor)
      call write_row(u, row_id, 'screen_edge', 'salpeter:direct:he4_c12', t, d, zb, ab, z2b, 'dscor_dt', scordt)
      call write_row(u, row_id, 'screen_edge', 'salpeter:direct:he4_c12', t, d, zb, ab, z2b, 'dscor_dd', scordd)

      ! c) Chugunov zbar <= 1 early return + frozen crystal gam >= 600 + low-T tn <= TP1
      a1 = chem_isos%W(ih1); z1 = dble(chem_isos%Z(ih1))
      call screen_set_context(sc, 1.5e7_dp, 1.0e2_dp, log10(1.5e7_dp), 2.0_dp, 1.0_dp, 1.0_dp, 1.0_dp, &
         chugunov_screening, 3, y, z158)
      call eval_screen_chugunov(sc, z1, z1, a1, a1, scor, scordt, scordd, ierr)
      call write_row(u, row_id, 'screen_edge', 'chugunov:zbar_le1:h1_h1', 1.5e7_dp, 1.0e2_dp, 1.0_dp, 1.0_dp, 1.0_dp, 'scor', scor)
      call write_row(u, row_id, 'screen_edge', 'chugunov:zbar_le1:h1_h1', 1.5e7_dp, 1.0e2_dp, 1.0_dp, 1.0_dp, 1.0_dp, 'dscor_dt', scordt)
      call write_row(u, row_id, 'screen_edge', 'chugunov:zbar_le1:h1_h1', 1.5e7_dp, 1.0e2_dp, 1.0_dp, 1.0_dp, 1.0_dp, 'dscor_dd', scordd)

      a1 = chem_isos%W(io16); z1 = dble(chem_isos%Z(io16))
      lt = 6.20_dp; lr = 10.60_dp
      t = exp10(lt); d = exp10(lr)
      call screen_set_context(sc, t, d, lt, lr, 8.0_dp, 16.0_dp, 64.0_dp, chugunov_screening, 3, y, z158)
      call eval_screen_chugunov(sc, z1, z1, a1, a1, scor, scordt, scordd, ierr)
      call write_row(u, row_id, 'screen_edge', 'chugunov:high_gam:o16_o16', t, d, 8.0_dp, 16.0_dp, 64.0_dp, 'scor', scor)
      call write_row(u, row_id, 'screen_edge', 'chugunov:high_gam:o16_o16', t, d, 8.0_dp, 16.0_dp, 64.0_dp, 'dscor_dt', scordt)
      call write_row(u, row_id, 'screen_edge', 'chugunov:high_gam:o16_o16', t, d, 8.0_dp, 16.0_dp, 64.0_dp, 'dscor_dd', scordd)

      ! d) fxt_screen5 h12 = max(min(h12, 300.0), 0.0) on NaN, +Inf, -Inf, -0.0, +0.0
      a1 = chem_isos%W(io16); z1 = dble(chem_isos%Z(io16))
      call screen5_init_AZ_info(zs13, zhat, zhat2, lzav, aznut, zs13inv, a1, z1, a1, z1, ierr)
      do k = 1, 5
         if (k == 1) then
            t = nanv; d = 1.0e5_dp; zb = 8.0_dp; ab = 16.0_dp; z2b = 64.0_dp; lt = 8.0_dp; lr = 5.0_dp
            lbl_sc = 'extended:h12_nan:o16_o16'
         else if (k == 2) then
            t = 1.0e9_dp; d = 1.0e2_dp; zb = 8.0_dp; ab = 16.0_dp; z2b = pinf; lt = 9.0_dp; lr = 2.0_dp
            lbl_sc = 'extended:h12_pinf:o16_o16'
         else if (k == 3) then
            t = -1.0e-300_dp; d = 1.0_dp; zb = 8.0_dp; ab = 16.0_dp; z2b = -100.0_dp; lt = 8.0_dp; lr = 0.0_dp
            lbl_sc = 'extended:h12_ninf:o16_o16'
         else if (k == 4) then
            t = 1.0e8_dp; d = -0.0_dp; zb = 8.0_dp; ab = 16.0_dp; z2b = 64.0_dp; lt = 8.0_dp; lr = -300.0_dp
            lbl_sc = 'extended:h12_nzero:o16_o16'
         else
            t = 1.0e8_dp; d = 0.0_dp; zb = 8.0_dp; ab = 16.0_dp; z2b = 64.0_dp; lt = 8.0_dp; lr = -300.0_dp
            lbl_sc = 'extended:h12_pzero:o16_o16'
         end if
         call screen_set_context(sc, t, d, lt, lr, zb, ab, z2b, extended_screening, 3, y, z158)
         call screen_pair(sc, a1, z1, a1, z1, extended_screening, zs13, zhat, zhat2, lzav, aznut, zs13inv, &
            rattab_tlo, scor, scordt, scordd, ierr)
         call write_row(u, row_id, 'screen_edge', trim(lbl_sc), t, d, zb, ab, z2b, 'scor', scor)
         call write_row(u, row_id, 'screen_edge', trim(lbl_sc), t, d, zb, ab, z2b, 'dscor_dt', scordt)
         call write_row(u, row_id, 'screen_edge', trim(lbl_sc), t, d, zb, ab, z2b, 'dscor_dd', scordd)
      end do
   end subroutine emit_screening_extended

   subroutine emit_eval_psi_section(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      type(auto_diff_real_2var_order1) :: y, f_ad, beta, zeta, eta, i_ad, j_ad
      real(dp) :: dk
      integer :: k
      real(dp), parameter :: y_vals(2) = [-3.2_dp, 8.5_dp]
      real(dp), parameter :: y_d1s(2) = [0.4_dp, -1.2_dp]
      real(dp), parameter :: y_d2s(2) = [-0.7_dp, 0.9_dp]
      real(dp), parameter :: b_ec(3) = [0.6_dp, 1.3_dp, 2.5_dp]
      real(dp), parameter :: z_ec(3) = [-2.0_dp, -4.5_dp, -8.2_dp]
      real(dp), parameter :: e_ec(3) = [4.2_dp, 9.5_dp, 16.0_dp]
      real(dp), parameter :: b_ee(3) = [0.6_dp, 1.3_dp, 2.5_dp]
      real(dp), parameter :: z_ee(3) = [2.2_dp, 4.5_dp, 8.5_dp]
      real(dp), parameter :: e_ee(3) = [0.8_dp, 2.1_dp, 12.0_dp]
      character(len=8) :: klbl

      do k = 0, 5
         dk = dble(k)
         write(klbl, '("dk", I0, "_lo")') k
         y%val = y_vals(1); y%d1val1 = y_d1s(1); y%d1val2 = y_d2s(1)
         call fd_integral(dk, y, f_ad)
         call emit_ad3(u, row_id, 'eval_psi', trim(klbl), dk, y%val, y%d1val1, y%d1val2, 0.0_dp, 'fd', f_ad)
         write(klbl, '("dk", I0, "_hi")') k
         y%val = y_vals(2); y%d1val1 = y_d1s(2); y%d1val2 = y_d2s(2)
         call fd_integral(dk, y, f_ad)
         call emit_ad3(u, row_id, 'eval_psi', trim(klbl), dk, y%val, y%d1val1, y%d1val2, 0.0_dp, 'fd', f_ad)
      end do

      do k = 1, 3
         beta%val = b_ec(k); beta%d1val1 = -b_ec(k); beta%d1val2 = 0.0_dp
         zeta%val = z_ec(k); zeta%d1val1 = -z_ec(k) + 0.15_dp; zeta%d1val2 = -0.04_dp
         eta%val = e_ec(k); eta%d1val1 = -0.8_dp; eta%d1val2 = 1.7_dp
         call do_psi_Iec_and_Jec(beta, zeta, eta, i_ad, j_ad)
         write(klbl, '("ec_", I0)') k
         call emit_ad3(u, row_id, 'eval_psi', trim(klbl), b_ec(k), z_ec(k), e_ec(k), 0.15_dp, -0.04_dp, 'I', i_ad)
         call emit_ad3(u, row_id, 'eval_psi', trim(klbl), b_ec(k), z_ec(k), e_ec(k), 0.15_dp, -0.04_dp, 'J', j_ad)

         beta%val = b_ee(k); beta%d1val1 = -b_ee(k); beta%d1val2 = 0.0_dp
         zeta%val = z_ee(k); zeta%d1val1 = -z_ee(k) + 0.12_dp; zeta%d1val2 = 0.05_dp
         eta%val = e_ee(k); eta%d1val1 = -0.6_dp; eta%d1val2 = 1.4_dp
         call do_psi_Iee_and_Jee(beta, zeta, eta, i_ad, j_ad)
         write(klbl, '("ee_", I0)') k
         call emit_ad3(u, row_id, 'eval_psi', trim(klbl), b_ee(k), z_ee(k), e_ee(k), 0.12_dp, 0.05_dp, 'I', i_ad)
         call emit_ad3(u, row_id, 'eval_psi', trim(klbl), b_ee(k), z_ee(k), e_ee(k), 0.12_dp, 0.05_dp, 'J', j_ad)
      end do
   end subroutine emit_eval_psi_section

   subroutine emit_ecapture_section(u, row_id)
      use utils_lib, only: integer_dict_lookup
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      type(Coulomb_Info), pointer :: cc
      integer :: ids(1), ierr, k, j, m, off, nst, ntr, rid, lid
      real(dp) :: lam(1), dlam_dt(1), dlam_dr(1), q(1), dq_dt(1), dq_dr(1), qn(1), dqn_dt(1), dqn_dr(1)
      real(dp) :: lt, lr, t, d, zb, ab, z2b, t9, yerho, etak, det_dt, det_dr
      character(len=16), parameter :: isos(6) = [character(len=16) :: 'ne20', 'f20', 'o20', 'mg24', 'na24', 'ne24']
      character(len=16), parameter :: lhs_p(8) = [character(len=16) :: &
         'ne20', 'f20', 'mg24', 'na24', 'f20', 'o20', 'na24', 'ne24']
      character(len=16), parameter :: rhs_p(8) = [character(len=16) :: &
         'f20', 'o20', 'na24', 'ne24', 'ne20', 'f20', 'mg24', 'na24']
      character(len=32) :: lbl

      ! 1. Loaded states and transitions from load_ecapture
      do k = 1, 6
         call integer_dict_lookup(ecapture_states_number_dict, trim(isos(k)), nst, ierr)
         if (ierr /= 0) stop 'ecapture_states_number_dict lookup failed'
         call integer_dict_lookup(ecapture_states_offset_dict, trim(isos(k)), off, ierr)
         if (ierr /= 0) stop 'ecapture_states_offset_dict lookup failed'
         call write_row(u, row_id, 'ecapture_tbl', 'state_count:'//trim(isos(k)), &
            0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'count', dble(nst))
         do j = 1, nst
            write(lbl, '("state:",A,":",I0)') trim(isos(k)), j
            call write_row(u, row_id, 'ecapture_tbl', trim(lbl), dble(j), &
               0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'E', ecapture_states_data(off + j, i_E))
            call write_row(u, row_id, 'ecapture_tbl', trim(lbl), dble(j), &
               0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'J', ecapture_states_data(off + j, i_J))
         end do
      end do

      do k = 1, 8
         rid = get_ecapture_rate_id(trim(lhs_p(k)), trim(rhs_p(k)))
         lid = get_ecapture_info_list_id(trim(lhs_p(k)), trim(rhs_p(k)))
         if (rid <= 0 .or. rid /= lid) stop 'ecapture id lookup mismatch'
         call integer_dict_lookup(ecapture_transitions_number_dict, &
            trim(lhs_p(k))//' '//trim(rhs_p(k)), ntr, ierr)
         if (ierr /= 0) stop 'ecapture_transitions_number_dict lookup failed'
         call integer_dict_lookup(ecapture_transitions_offset_dict, &
            trim(lhs_p(k))//' '//trim(rhs_p(k)), off, ierr)
         if (ierr /= 0) stop 'ecapture_transitions_offset_dict lookup failed'
         call write_row(u, row_id, 'ecapture_tbl', 'trans_count:'//trim(lhs_p(k))//'_'//trim(rhs_p(k)), &
            0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'count', dble(ntr))
         do j = 1, ntr
            write(lbl, '("trans:",A,"_",A,":",I0)') trim(lhs_p(k)), trim(rhs_p(k)), j
            call write_row(u, row_id, 'ecapture_tbl', trim(lbl), dble(j), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
               'Si', dble(ecapture_transitions_data(off + j, i_Si)))
            call write_row(u, row_id, 'ecapture_tbl', trim(lbl), dble(j), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
               'Sf', dble(ecapture_transitions_data(off + j, i_Sf)))
            call write_row(u, row_id, 'ecapture_tbl', trim(lbl), dble(j), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
               'logft', ecapture_logft_data(off + j))
         end do
      end do

      ! 2. eval_ecapture_reaction_info / do_eval_ecapture_reaction_info
      allocate(cc)
      lt = 8.45_dp; lr = 9.35_dp
      t = exp10(lt); d = exp10(lr)
      zb = 10.909090909090908_dp; ab = 21.818181818181817_dp; z2b = 119.81818181818181_dp
      call coulomb_set_context(cc, t, d, lt, lr, zb, ab, z2b)
      t9 = t * 1.0e-9_dp
      yerho = (zb / ab) * d
      etak = 30.0_dp; det_dt = -17.2_dp; det_dr = 6.1_dp

      do m = 1, 2
         if (m == 1) then
            which_mui_coulomb = None; which_vs_coulomb = None
         else
            which_mui_coulomb = PCR2009; which_vs_coulomb = Itoh2002
         end if
         do k = 1, 8
            ids(1) = get_weak_rate_id(trim(lhs_p(k)), trim(rhs_p(k)))
            if (ids(1) <= 0) stop 'missing weak rate id for ecapture'
            if (m == 1 .and. mod(k, 2) == 1) then
               call do_eval_ecapture_reaction_info(1, ids, cc, t9, yerho, etak, det_dt, det_dr, &
                  lam, dlam_dt, dlam_dr, q, dq_dt, dq_dr, qn, dqn_dt, dqn_dr, ierr)
            else
               call eval_ecapture_reaction_info(1, ids, cc, t9, yerho, etak, det_dt, det_dr, &
                  lam, dlam_dt, dlam_dr, q, dq_dt, dq_dr, qn, dqn_dt, dqn_dr, ierr)
            end if
            if (ierr /= 0) stop 'ecapture eval failed'
            if (m == 1) then
               lbl = 'none:' // trim(lhs_p(k)) // '_' // trim(rhs_p(k))
            else
               lbl = 'pcr_itoh:' // trim(lhs_p(k)) // '_' // trim(rhs_p(k))
            end if
            call write_weak9_ec(u, row_id, 'ecapture_eval', trim(lbl), t9, etak, det_dt, det_dr, dble(m - 1), &
               lam(1), dlam_dt(1), dlam_dr(1), q(1), dq_dt(1), dq_dr(1), qn(1), dqn_dt(1), dqn_dr(1))
         end do
      end do

      which_mui_coulomb = DGC1973; which_vs_coulomb = ThomasFermi
      ids(1) = get_weak_rate_id('mg24', 'na24')
      call eval_ecapture_reaction_info(1, ids, cc, t9, yerho, etak, det_dt, det_dr, &
         lam, dlam_dt, dlam_dr, q, dq_dt, dq_dr, qn, dqn_dt, dqn_dr, ierr)
      call write_weak9_ec(u, row_id, 'ecapture_eval', 'dgc_tf:mg24_na24', t9, etak, det_dt, det_dr, 2.0_dp, &
         lam(1), dlam_dt(1), dlam_dr(1), q(1), dq_dt(1), dq_dr(1), qn(1), dqn_dt(1), dqn_dr(1))

      which_mui_coulomb = I1993; which_vs_coulomb = Itoh2002
      ids(1) = get_weak_rate_id('na24', 'mg24')
      call eval_ecapture_reaction_info(1, ids, cc, t9, yerho, etak, det_dt, det_dr, &
         lam, dlam_dt, dlam_dr, q, dq_dt, dq_dr, qn, dqn_dt, dqn_dr, ierr)
      call write_weak9_ec(u, row_id, 'ecapture_eval', 'i1993_itoh:na24_mg24', t9, etak, det_dt, det_dr, 3.0_dp, &
         lam(1), dlam_dt(1), dlam_dr(1), q(1), dq_dt(1), dq_dr(1), qn(1), dqn_dt(1), dqn_dr(1))

      which_mui_coulomb = None; which_vs_coulomb = None
      deallocate(cc)
   end subroutine emit_ecapture_section

   subroutine write_weak9_ec(u, row_id, sec, lbl, x1, x2, x3, x4, x5, &
         l, dl_dt, dl_dr, q, dq_dt, dq_dr, qn, dqn_dt, dqn_dr)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      character(len=*), intent(in) :: sec, lbl
      real(dp), intent(in) :: x1, x2, x3, x4, x5, l, dl_dt, dl_dr, q, dq_dt, dq_dr, qn, dqn_dt, dqn_dr
      call write_row(u, row_id, sec, lbl, x1, x2, x3, x4, x5, 'lambda', l)
      call write_row(u, row_id, sec, lbl, x1, x2, x3, x4, x5, 'dlambda_dlnT', dl_dt)
      call write_row(u, row_id, sec, lbl, x1, x2, x3, x4, x5, 'dlambda_dlnRho', dl_dr)
      call write_row(u, row_id, sec, lbl, x1, x2, x3, x4, x5, 'Q', q)
      call write_row(u, row_id, sec, lbl, x1, x2, x3, x4, x5, 'dQ_dlnT', dq_dt)
      call write_row(u, row_id, sec, lbl, x1, x2, x3, x4, x5, 'dQ_dlnRho', dq_dr)
      call write_row(u, row_id, sec, lbl, x1, x2, x3, x4, x5, 'Qneu', qn)
      call write_row(u, row_id, sec, lbl, x1, x2, x3, x4, x5, 'dQneu_dlnT', dqn_dt)
      call write_row(u, row_id, sec, lbl, x1, x2, x3, x4, x5, 'dQneu_dlnRho', dqn_dr)
   end subroutine write_weak9_ec

   subroutine emit_ecapnuc_and_pycno_section(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      real(dp) :: rpen, rnep, spen, snep, eps, deps_dt, deps_dr
      integer :: k
      real(dp), parameter :: etas(5) = [-4.0_dp, 0.0_dp, 8.0_dp, 35.0_dp, 1.0_dp]
      real(dp), parameter :: ts_ec(5) = [5.0e9_dp, 5.0e9_dp, 5.0e9_dp, 5.0e9_dp, 1.0e6_dp]
      real(dp), parameter :: rhos_ec(5) = [1.0e8_dp, 1.0e8_dp, 1.0e9_dp, 1.0e10_dp, 1.0e4_dp]
      character(len=24), parameter :: ec_lbls(5) = [ &
         character(len=24) :: 'neg_eta', 'zero_eta', 'pos_eta_mid', 'pos_eta_hi', 'low_temp']
      real(dp), parameter :: pt(3) = [1.0e7_dp, 8.0e7_dp, 3.0e8_dp]
      real(dp), parameter :: prho(3) = [1.0e10_dp, 3.0e9_dp, 5.0e8_dp]
      real(dp), parameter :: py(3) = [1.0_dp, 0.8_dp, 0.5_dp]
      real(dp), parameter :: pue(3) = [2.0_dp, 2.0_dp, 1.8_dp]
      character(len=24), parameter :: plbls(3) = [ &
         character(len=24) :: 'pycno_u_lt_1', 'strong_u_ge_1', 'high_t_u_ge_1']

      do k = 1, 5
         if (mod(k, 2) == 1) then
            call ecapnuc(etas(k), ts_ec(k), rhos_ec(k), rpen, rnep, spen, snep)
         else
            call eval_ecapnuc_rate(etas(k), ts_ec(k), rhos_ec(k), rpen, rnep, spen, snep)
         end if
         call write_row(u, row_id, 'ecapnuc', trim(ec_lbls(k)), etas(k), ts_ec(k), rhos_ec(k), 0.0_dp, 0.0_dp, 'rpen', rpen)
         call write_row(u, row_id, 'ecapnuc', trim(ec_lbls(k)), etas(k), ts_ec(k), rhos_ec(k), 0.0_dp, 0.0_dp, 'rnep', rnep)
         call write_row(u, row_id, 'ecapnuc', trim(ec_lbls(k)), etas(k), ts_ec(k), rhos_ec(k), 0.0_dp, 0.0_dp, 'spen', spen)
         call write_row(u, row_id, 'ecapnuc', trim(ec_lbls(k)), etas(k), ts_ec(k), rhos_ec(k), 0.0_dp, 0.0_dp, 'snep', snep)
      end do

      do k = 1, 3
         if (k == 1) then
            call FL_epsnuc_3alf(pt(k), prho(k), py(k), pue(k), eps, deps_dt, deps_dr)
         else
            call eval_FL_epsnuc_3alf(pt(k), prho(k), py(k), pue(k), eps, deps_dt, deps_dr)
         end if
         call write_row(u, row_id, 'pycno_ext', trim(plbls(k)), pt(k), prho(k), py(k), pue(k), 0.0_dp, 'eps_nuc', eps)
         call write_row(u, row_id, 'pycno_ext', trim(plbls(k)), pt(k), prho(k), py(k), pue(k), 0.0_dp, 'deps_nuc_dT', deps_dt)
         call write_row(u, row_id, 'pycno_ext', trim(plbls(k)), pt(k), prho(k), py(k), pue(k), 0.0_dp, 'deps_nuc_dRho', deps_dr)
      end do
   end subroutine emit_ecapnuc_and_pycno_section

   subroutine emit_tfactors_section(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      type(T_Factors), target :: tf_rec
      type(T_Factors), pointer :: tf
      real(dp) :: lt, temp, nanv, pinf, ninf
      integer :: k
      real(dp) :: lts(7), ts(7)
      character(len=16), parameter :: lbls(7) = [character(len=16) :: &
         'burn_he', 'clamped_floor', 'nan_logt', 'nan_temp', 'nzero_logt', 'ninf_both', 'pinf_both']

      nanv = ieee_value(1.0_dp, ieee_quiet_nan)
      pinf = ieee_value(1.0_dp, ieee_positive_inf)
      ninf = ieee_value(1.0_dp, ieee_negative_inf)
      lts = [8.35_dp, -2.0_dp, nanv, 8.0_dp, -0.0_dp, ninf, pinf]
      ts = [2.238721138568340e8_dp, 0.25_dp, 1.0e8_dp, nanv, 1.0e8_dp, ninf, pinf]

      tf => tf_rec
      do k = 1, 7
         lt = lts(k); temp = ts(k)
         if (k == 1) then
            call eval_tfactors(tf, lt, temp)
         else
            call tfactors(tf, lt, temp)
         end if
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'lnT9', tf%lnT9)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9', tf%T9)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T92', tf%T92)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T93', tf%T93)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T94', tf%T94)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T95', tf%T95)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T96', tf%T96)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T912', tf%T912)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T932', tf%T932)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T952', tf%T952)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T972', tf%T972)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T913', tf%T913)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T923', tf%T923)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T943', tf%T943)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T953', tf%T953)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T973', tf%T973)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9113', tf%T9113)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T914', tf%T914)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T934', tf%T934)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T954', tf%T954)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T974', tf%T974)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T915', tf%T915)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T935', tf%T935)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T945', tf%T945)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T965', tf%T965)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T916', tf%T916)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T976', tf%T976)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T917', tf%T917)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T927', tf%T927)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T947', tf%T947)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T918', tf%T918)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T938', tf%T938)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T958', tf%T958)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i', tf%T9i)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i2', tf%T9i2)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i3', tf%T9i3)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i12', tf%T9i12)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i32', tf%T9i32)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i52', tf%T9i52)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i72', tf%T9i72)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i13', tf%T9i13)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i23', tf%T9i23)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i43', tf%T9i43)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i53', tf%T9i53)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i14', tf%T9i14)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i34', tf%T9i34)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i54', tf%T9i54)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i15', tf%T9i15)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i35', tf%T9i35)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i45', tf%T9i45)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i65', tf%T9i65)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i76', tf%T9i76)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i17', tf%T9i17)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i27', tf%T9i27)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i47', tf%T9i47)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i18', tf%T9i18)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i38', tf%T9i38)
         call write_row(u, row_id, 'tfactors', trim(lbls(k)), lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'T9i58', tf%T9i58)
      end do
   end subroutine emit_tfactors_section

   subroutine emit_one_analytic(u, row_id, op_code, cname, lt, temp, fr, rr)
      integer, intent(in) :: u, op_code
      integer, intent(inout) :: row_id
      character(len=*), intent(in) :: cname
      real(dp), intent(in) :: lt, temp, fr, rr
      character(len=48) :: lbl
      write(lbl, '(I0,":",A)') op_code, trim(cname)
      call write_row(u, row_id, 'ratelib_analytic', trim(lbl), dble(op_code), lt, temp, 0.0_dp, 0.0_dp, 'fr', fr)
      call write_row(u, row_id, 'ratelib_analytic', trim(lbl), dble(op_code), lt, temp, 0.0_dp, 0.0_dp, 'rr', rr)
   end subroutine emit_one_analytic

   subroutine emit_ratelib_analytic_section(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      type(T_Factors), target :: tf_rec
      type(T_Factors), pointer :: tf
      real(dp) :: lt, temp, fr, rr
      integer :: k
      real(dp), parameter :: logts(5) = [3.70_dp, 5.70_dp, 7.70_dp, 9.08_dp, 9.60_dp]

      tf => tf_rec
      do k = 1, 5
         lt = logts(k)
         temp = exp10(lt)
         call eval_tfactors(tf, lt, temp)

         call rate_b8ep(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 3, 'rate_b8ep', lt, temp, fr, rr)
         call rate_be7em_fxt(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 4, 'rate_be7em_fxt', lt, temp, fr, rr)
         call rate_be7pg_nacre(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 5, 'rate_be7pg_nacre', lt, temp, fr, rr)
         call rate_c12ag_nacre(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 6, 'rate_c12ag_nacre', lt, temp, fr, rr)
         call rate_c12c12_fxt_multi(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 7, 'rate_c12c12_fxt_multi', lt, temp, fr, rr)
         call rate_c12o16_fxt(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 8, 'rate_c12o16_fxt', lt, temp, fr, rr)
         call rate_c12pg_nacre(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 9, 'rate_c12pg_nacre', lt, temp, fr, rr)
         call rate_c13pg_nacre(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 10, 'rate_c13pg_nacre', lt, temp, fr, rr)
         call rate_dpg_fxt(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 11, 'rate_dpg_fxt', lt, temp, fr, rr)
         call rate_dpg_nacre(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 12, 'rate_dpg_nacre', lt, temp, fr, rr)
         call rate_f19pa_nacre(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 13, 'rate_f19pa_nacre', lt, temp, fr, rr)
         call rate_he3he3_nacre(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 14, 'rate_he3he3_nacre', lt, temp, fr, rr)
         call rate_he3he4_nacre(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 15, 'rate_he3he4_nacre', lt, temp, fr, rr)
         call rate_he3ng_fxt(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 16, 'rate_he3ng_fxt', lt, temp, fr, rr)
         call rate_hep_fxt(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 17, 'rate_hep_fxt', lt, temp, fr, rr)
         call rate_li7pa_nacre(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 18, 'rate_li7pa_nacre', lt, temp, fr, rr)
         call rate_n13pg_nacre(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 19, 'rate_n13pg_nacre', lt, temp, fr, rr)
         call rate_n14pg_nacre(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 20, 'rate_n14pg_nacre', lt, temp, fr, rr)
         call rate_ne20pg_nacre(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 21, 'rate_ne20pg_nacre', lt, temp, fr, rr)
         call rate_o16ag_nacre(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 22, 'rate_o16ag_nacre', lt, temp, fr, rr)
         call rate_o16o16g_fxt(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 23, 'rate_o16o16g_fxt', lt, temp, fr, rr)
         call rate_o16pg_nacre(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 24, 'rate_o16pg_nacre', lt, temp, fr, rr)
         call rate_o18pa_nacre(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 25, 'rate_o18pa_nacre', lt, temp, fr, rr)
         call rate_pep_fxt(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 26, 'rate_pep_fxt', lt, temp, fr, rr)
         call rate_png_fxt(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 27, 'rate_png_fxt', lt, temp, fr, rr)
         call rate_pp_nacre(tf, temp, fr, rr)
         call emit_one_analytic(u, row_id, 28, 'rate_pp_nacre', lt, temp, fr, rr)
      end do
   end subroutine emit_ratelib_analytic_section

   subroutine emit_reaclib_ext_section(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      integer :: lo, hi, lo_w, hi_w, num_l, ierr, k, j, idx_e, ir
      integer :: nin(2), nout(1)
      real(dp) :: t9, lam, dlam, rlam, drlam, nanv, pinf, ninf
      real(dp) :: ln_l(20), l_a(20), dl_a(20), inv_a(20), dinv_a(20), edge_vals(5), w_vals(7)
      character(len=max_id_length) :: e_handle
      character(len=16), parameter :: edge_lbls(5) = [ &
         character(len=16) :: 'nan', 'pinf', 'ninf', 'nzero', 'pzero']
      character(len=16), parameter :: w_lbls(7) = [ &
         character(len=16) :: 't0p01', 't1em4', 'nan', 'pinf', 'ninf', 'nzero', 'pzero']
      character(len=32), parameter :: inv_handles(3) = [ &
         character(len=32) :: 'r_c12_ag_o16', 'r_he4_he4_he4_to_c12', 'r_p31_pa_si28']
      character(len=32), parameter :: rev_handles(3) = [ &
         character(len=32) :: 'r_c12_ag_o16', 'r_neut_neut_he4_to_he6', 'r_p31_pa_si28']
      real(dp), parameter :: t9_list(4) = [0.005_dp, 0.25_dp, 2.50_dp, 11.50_dp]

      nanv = ieee_value(1.0_dp, ieee_quiet_nan)
      pinf = ieee_value(1.0_dp, ieee_positive_inf)
      ninf = ieee_value(1.0_dp, ieee_negative_inf)
      edge_vals = [nanv, pinf, ninf, -0.0_dp, 0.0_dp]

      ! Find first 'e' flag reaction handle in reaclib_rates for reaclib_rate_for_handle check_e_flag branch
      e_handle = ''
      do k = 1, reaclib_rates%nreactions
         if (reaclib_rates%reaction_flag(k) == 'e') then
            e_handle = reaclib_rates%reaction_handle(k)
            exit
         end if
      end do
      if (len_trim(e_handle) == 0) stop 'no e-flag reaclib reaction found'

      ! 1. reaclib_rate (chem_ids c12+he4->o16), reaclib_rate_for_handle, reaclib_rate_and_dlnT_for_handle, reaclib_rate_and_dlnT
      nin = [ic12, ihe4]
      nout = [io16]
      do k = 1, 4
         t9 = t9_list(k)
         call reaclib_rate('c12_ag_o16', 2, nin, 1, nout, t9, lam, rlam, ierr)
         if (ierr /= 0) stop 'reaclib_rate failed'
         call write_row(u, row_id, 'reaclib_api', 'reaclib_rate:r_c12_ag_o16', t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'lambda', lam)
         call write_row(u, row_id, 'reaclib_api', 'reaclib_rate:r_c12_ag_o16', t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'rlambda', rlam)

         call reaclib_rate_for_handle(trim(e_handle), t9, lam, rlam, ierr)
         if (ierr /= 0) stop 'reaclib_rate_for_handle failed'
         call write_row(u, row_id, 'reaclib_api', 'rate_for_handle_e:'//trim(e_handle), t9, 1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'lambda', lam)
         call write_row(u, row_id, 'reaclib_api', 'rate_for_handle_e:'//trim(e_handle), t9, 1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'rlambda', rlam)

         call reaclib_rate_and_dlnT_for_handle(trim(e_handle), t9, lam, dlam, rlam, drlam, ierr)
         if (ierr /= 0) stop 'reaclib_rate_and_dlnT_for_handle e failed'
         call write_row(u, row_id, 'reaclib_api', 'rate_dlnT_e:'//trim(e_handle), t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'lambda', lam)
         call write_row(u, row_id, 'reaclib_api', 'rate_dlnT_e:'//trim(e_handle), t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'dlambda', dlam)
         call write_row(u, row_id, 'reaclib_api', 'rate_dlnT_e:'//trim(e_handle), t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'rlambda', rlam)
         call write_row(u, row_id, 'reaclib_api', 'rate_dlnT_e:'//trim(e_handle), t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'drlambda', drlam)

         call reaclib_rate_and_dlnT_for_handle('r_h1_h1_wk_h2', t9, lam, dlam, rlam, drlam, ierr)
         if (ierr /= 0) stop 'reaclib_rate_and_dlnT_for_handle w failed'
         call write_row(u, row_id, 'reaclib_api', 'rate_dlnT_w:r_h1_h1_wk_h2', t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'lambda', lam)
         call write_row(u, row_id, 'reaclib_api', 'rate_dlnT_w:r_h1_h1_wk_h2', t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'dlambda', dlam)
      end do

      ! 2. forward_only = .true. vs .false., compute_some_lambdas, do_reaclib_reaction_rates, lookup
      idx_e = do_reaclib_lookup('r_c12_ag_o16', reaclib_rates%reaction_dict)
      lo = reaclib_lookup('r_c12_ag_o16', reaclib_rates%reaction_dict)
      if (idx_e <= 0 .or. idx_e /= lo) stop 'reaclib_lookup failed'
      call do_reaclib_indices_for_reaction('r_c12_ag_o16', reaclib_rates, lo, hi, ierr)
      if (ierr /= 0) stop 'do_reaclib_indices_for_reaction failed'
      call write_row(u, row_id, 'reaclib_api', 'indices:r_c12_ag_o16', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'term_count', dble(hi - lo + 1))

      do k = 1, 4
         t9 = t9_list(k)
         call do_reaclib_reaction_rates(lo, hi, t9, reaclib_rates, chem_isos, .true., lam, dlam, rlam, drlam, ierr)
         call write_row(u, row_id, 'reaclib_api', 'fwd_only:r_c12_ag_o16', t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'lambda', lam)
         call write_row(u, row_id, 'reaclib_api', 'fwd_only:r_c12_ag_o16', t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'dlambda', dlam)
         call write_row(u, row_id, 'reaclib_api', 'fwd_only:r_c12_ag_o16', t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'rlambda', rlam)
         call write_row(u, row_id, 'reaclib_api', 'fwd_only:r_c12_ag_o16', t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'drlambda', drlam)

         call reaclib_reaction_rates(lo, hi, t9, reaclib_rates, chem_isos, .false., lam, dlam, rlam, drlam, ierr)
         call write_row(u, row_id, 'reaclib_api', 'full_eval:r_c12_ag_o16', t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'lambda', lam)
         call write_row(u, row_id, 'reaclib_api', 'full_eval:r_c12_ag_o16', t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'rlambda', rlam)
      end do

      ! 2b. reaclib_eval NaN/+Inf/-Inf/+-0 edge inputs (reaclib_reaction_rates + compute_some_inverse_lambdas)
      do k = 1, 5
         t9 = edge_vals(k)
         call reaclib_reaction_rates(lo, hi, t9, reaclib_rates, chem_isos, .false., lam, dlam, rlam, drlam, ierr)
         call write_row(u, row_id, 'reaclib_api', 'full_eval_edge:'//trim(edge_lbls(k))//':r_c12_ag_o16', &
            t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'lambda', lam)
         call write_row(u, row_id, 'reaclib_api', 'full_eval_edge:'//trim(edge_lbls(k))//':r_c12_ag_o16', &
            t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'dlambda', dlam)
         call write_row(u, row_id, 'reaclib_api', 'full_eval_edge:'//trim(edge_lbls(k))//':r_c12_ag_o16', &
            t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'rlambda', rlam)
         call write_row(u, row_id, 'reaclib_api', 'full_eval_edge:'//trim(edge_lbls(k))//':r_c12_ag_o16', &
            t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'drlambda', drlam)

         ln_l(1) = 0.0_dp; l_a(1) = edge_vals(k); dl_a(1) = 1.0_dp
         call compute_some_inverse_lambdas(1, lo, lo, 2.5_dp, reaclib_rates, &
            ln_l(1:1), l_a(1:1), dl_a(1:1), inv_a(1:1), dinv_a(1:1))
         call write_row(u, row_id, 'reaclib_inv_lam', trim(edge_lbls(k))//':r_c12_ag_o16', &
            2.5_dp, 0.0_dp, edge_vals(k), 1.0_dp, 0.0_dp, 'inv_lambda', inv_a(1))
         call write_row(u, row_id, 'reaclib_inv_lam', trim(edge_lbls(k))//':r_c12_ag_o16', &
            2.5_dp, 0.0_dp, edge_vals(k), 1.0_dp, 0.0_dp, 'dinv_lambda_dlnT', dinv_a(1))
      end do

      ! 2c. reaclib 'w'-flag weak term edge/clamp parity (#744, #1169)
      call do_reaclib_indices_for_reaction('r_c11_wk_b11', reaclib_rates, lo_w, hi_w, ierr)
      if (ierr /= 0) stop 'do_reaclib_indices_for_reaction r_c11_wk_b11 failed'
      w_vals = [0.01_dp, 1.0e-4_dp, edge_vals(1), edge_vals(2), edge_vals(3), edge_vals(4), edge_vals(5)]
      do k = 1, 7
         t9 = w_vals(k)
         call reaclib_reaction_rates(lo_w, hi_w, t9, reaclib_rates, chem_isos, .false., lam, dlam, rlam, drlam, ierr)
         call write_row(u, row_id, 'reaclib_w_edge', trim(w_lbls(k))//':r_c11_wk_b11', &
            t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'lambda', lam)
         call write_row(u, row_id, 'reaclib_w_edge', trim(w_lbls(k))//':r_c11_wk_b11', &
            t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'dlambda', dlam)
         call write_row(u, row_id, 'reaclib_w_edge', trim(w_lbls(k))//':r_c11_wk_b11', &
            t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'rlambda', rlam)
         call write_row(u, row_id, 'reaclib_w_edge', trim(w_lbls(k))//':r_c11_wk_b11', &
            t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'drlambda', drlam)
      end do

      ! 3. compute_some_lambdas & get_reaclib_rate_and_dlnT (forward + reverse reaction id)
      ir = rates_reaction_id('r_o16_ga_c12')
      if (ir <= 0) stop 'missing r_o16_ga_c12'
      call get_reaclib_rate_and_dlnT(ir, 2.5e9_dp, lam, dlam, rlam, drlam, ierr)
      call write_row(u, row_id, 'reaclib_api', 'get_reaclib_rev:r_o16_ga_c12', 2.5e9_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'lambda', lam)
      call write_row(u, row_id, 'reaclib_api', 'get_reaclib_rev:r_o16_ga_c12', 2.5e9_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'dlambda', dlam)
      call write_row(u, row_id, 'reaclib_api', 'get_reaclib_rev:r_o16_ga_c12', 2.5e9_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'rlambda', rlam)
      call write_row(u, row_id, 'reaclib_api', 'get_reaclib_rev:r_o16_ga_c12', 2.5e9_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'drlambda', drlam)

      ! 4. Direct inverse_ratio (compute_some_inverse_lambdas with ln_lambda=0, lambda=1)
      do k = 1, 3
         call reaclib_indices_for_reaction(trim(inv_handles(k)), reaclib_rates, lo, hi, ierr)
         if (ierr /= 0) stop 'inv handle missing'
         do j = 1, 4
            t9 = t9_list(j)
            ln_l(1) = 0.0_dp; l_a(1) = 1.0_dp; dl_a(1) = 0.0_dp
            call compute_some_inverse_lambdas(1, lo, lo, t9, reaclib_rates, &
               ln_l(1:1), l_a(1:1), dl_a(1:1), inv_a(1:1), dinv_a(1:1))
            call write_row(u, row_id, 'reaclib_inv', trim(inv_handles(k)), t9, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
               'inv_ratio', inv_a(1))
         end do
      end do

      ! 5. compute_rev_ratio stored coefficients & inverse_part
      do k = 1, 3
         call reaclib_indices_for_reaction(trim(rev_handles(k)), reaclib_rates, lo, hi, ierr)
         if (ierr /= 0) stop 'rev handle missing'
         call write_row(u, row_id, 'rev_coeff', trim(rev_handles(k)), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
            'inv_c1', reaclib_rates%inverse_coefficients(1, lo))
         call write_row(u, row_id, 'rev_coeff', trim(rev_handles(k)), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
            'inv_c2', reaclib_rates%inverse_coefficients(2, lo))
         call write_row(u, row_id, 'rev_coeff', trim(rev_handles(k)), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
            'inv_part1', reaclib_rates%inverse_part(1, lo))
         call write_row(u, row_id, 'rev_coeff', trim(rev_handles(k)), 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
            'inv_part24', reaclib_rates%inverse_part(24, lo))
      end do
   end subroutine emit_reaclib_ext_section

   subroutine emit_raw_rates_and_tables_section(u, row_id, mdir)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      character(len=*), intent(in) :: mdir
      type(T_Factors), target :: tf_rec
      type(T_Factors), pointer :: tf
      integer, allocatable :: irs(:)
      real(dp), allocatable :: rvals(:)
      real(dp) :: lt, temp, fr, rr, fr2, rr2
      integer :: ir, k, ierr, ir_c12ag, ir_o16ga, ir_c12pg, n_bundled
      integer :: nT8s
      real(dp), pointer :: T8s(:)=>null(), f1(:)=>null()
      real(dp), parameter :: logts(3) = [7.20_dp, 8.35_dp, 9.45_dp]
      real(dp), parameter :: tbl_ts(4) = [5.0e7_dp, 1.5e8_dp, 8.0e8_dp, 5.0e9_dp]
      character(len=256) :: tbl_path

      tf => tf_rec
      n_bundled = min(rates_reaction_id_max, 316)
      allocate(irs(n_bundled), rvals(n_bundled))
      do ir = 1, n_bundled
         irs(ir) = ir
      end do

      ! 1. All bundled predefined reactions via set_raw_rates / get_raw_rates
      do k = 1, 3
         lt = logts(k)
         temp = exp10(lt)
         call eval_tfactors(tf, lt, temp)
         call set_raw_rates(n_bundled, irs, temp, tf, rvals, ierr)
         if (ierr /= 0) stop 'set_raw_rates sweep failed'
         do ir = 1, n_bundled
            call write_row(u, row_id, 'raw_rate_all', trim(reaction_Name(ir)), dble(ir), lt, temp, &
               0.0_dp, 0.0_dp, 'rate', rvals(ir))
         end do
      end do
      deallocate(irs, rvals)

      ! 2. eval_raw_rate and eval_which_raw_rate directly
      ir_c12pg = rates_reaction_id('r_c12_pg_n13')
      lt = 7.70_dp; temp = exp10(lt)
      call eval_tfactors(tf, lt, temp)
      call eval_raw_rate(ir_c12pg, rate_c12pg_nacre, tf, temp, fr, rr, ierr)
      if (ierr /= 0) stop 'eval_raw_rate failed'
      call eval_which_raw_rate(ir_c12pg, 1, rate_c12pg_nacre, rate_c12pg_nacre, &
         rate_c12pg_nacre, rate_c12pg_nacre, tf, temp, fr2, rr2, ierr)
      if (ierr /= 0) stop 'eval_which_raw_rate failed'
      call write_row(u, row_id, 'raw_rate_fn', 'eval_raw_rate:r_c12_pg_n13', lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'fr', fr)
      call write_row(u, row_id, 'raw_rate_fn', 'eval_which_raw_rate:r_c12_pg_n13', lt, temp, 0.0_dp, 0.0_dp, 0.0_dp, 'fr', fr2)

      ! 3. get_interp_table, read_rate_from_file, eval_table, eval_table_reverse (DeBoer c12ag)
      tbl_path = trim(mdir) // '/data/rates_data/rate_tables/c12ag_deboer_sigma_0p0_2000_Tgrid.dat'
      call get_interp_table(trim(tbl_path), nT8s, T8s, f1, ierr)
      if (ierr /= 0) stop 'get_interp_table failed'
      call write_row(u, row_id, 'rate_table', 'c12ag_deboer_meta', 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'nT8s', dble(nT8s))
      call read_rate_from_file('r_c12_ag_o16', trim(tbl_path), ierr)
      if (ierr /= 0) stop 'read_rate_from_file failed'

      ir_c12ag = rates_reaction_id('r_c12_ag_o16')
      ir_o16ga = rates_reaction_id('r_o16_ga_c12')
      if (ir_c12ag <= 0 .or. ir_o16ga <= 0) stop 'missing c12ag / o16ga ids'
      do k = 1, 4
         temp = tbl_ts(k)
         lt = log10(temp)
         call eval_tfactors(tf, lt, temp)
         call eval_table(ir_c12ag, tf, temp, fr, rr, ierr)
         if (ierr /= 0) stop 'eval_table failed'
         call write_row(u, row_id, 'rate_table', 'eval_table:r_c12_ag_o16', temp, lt, 0.0_dp, 0.0_dp, 0.0_dp, 'rate', fr)

         call eval_table_reverse(ir_o16ga, ir_c12ag, tf, temp, fr, rr, ierr)
         if (ierr /= 0) stop 'eval_table_reverse failed'
         call write_row(u, row_id, 'rate_table', 'eval_table_rev:r_o16_ga_c12', temp, lt, 0.0_dp, 0.0_dp, 0.0_dp, 'rate', fr)
      end do
      deallocate(T8s, f1)
   end subroutine emit_raw_rates_and_tables_section

   subroutine emit_weak_ext_section(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      integer, pointer :: ids(:), rids(:)
      type(Coulomb_Info), target :: cc_tgt
      type(Coulomb_Info), pointer :: cc_ptr
      logical :: saved_do_ec
      real(dp), pointer :: lam(:), dlam_dt(:), dlam_dr(:), q(:), dq_dt(:), dq_dr(:), qn(:), dqn_dt(:), dqn_dr(:)
      integer :: ierr, k, wid, lid, ir_w
      real(dp) :: t9, lyerho, yerho
      real(dp) :: s_lam, s_dlam_dt, s_dlam_dr, s_qn, s_dqn_dt, s_dqn_dr
      character(len=16), parameter :: info_lhs(6) = [character(len=16) :: &
         'o14', 'be7', 'mg24', 'na24', 'f20', 'fe56']
      character(len=16), parameter :: info_rhs(6) = [character(len=16) :: &
         'n14', 'li7', 'na24', 'mg24', 'ne20', 'mn56']
      character(len=32), parameter :: is_wk_rxns(5) = [character(len=32) :: &
         'rni56ec_to_fe54', 'r_be7_wk_li7', 'r_h1_h1_wk_h2', 'r_c12_ag_o16', 'r_al26-1_to_al26-2']
      character(len=64) :: lbl

      allocate(ids(1), rids(1), lam(1), dlam_dt(1), dlam_dr(1), q(1), dq_dt(1), dq_dr(1), qn(1), dqn_dt(1), dqn_dr(1))

      ! 1. weak_info_list & weak_rate_id lookup
      do k = 1, 6
         wid = get_weak_rate_id(trim(info_lhs(k)), trim(info_rhs(k)))
         lid = get_weak_info_list_id(trim(info_lhs(k)), trim(info_rhs(k)))
         call write_row(u, row_id, 'weak_info', trim(info_lhs(k))//'_'//trim(info_rhs(k)), &
            0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'has_weak_id', dble(merge(1, 0, wid > 0)))
         if (lid > 0) then
            call write_row(u, row_id, 'weak_info', trim(info_lhs(k))//'_'//trim(info_rhs(k)), &
               0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'halflife', weak_info_list_halflife(lid))
            call write_row(u, row_id, 'weak_info', trim(info_lhs(k))//'_'//trim(info_rhs(k)), &
               0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'Qneu', weak_info_list_Qneu(lid))
         end if
      end do

      ! 2. do_eval_weaklib_reaction_info (S13 be7->li7, qneu zeroing lambda<1e-30, clamping hi/lo bounds)
      use_suzuki_tables = .false.
      ids(1) = get_weak_rate_id('be7', 'li7')
      call do_eval_weaklib_reaction_info(1, ids, 0.015_dp, 1.0e2_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
         lam, dlam_dt, dlam_dr, q, dq_dt, dq_dr, qn, dqn_dt, dqn_dr, ierr)
      call write_weak9_ec(u, row_id, 'weaklib_ext', 'weaklib:be7_li7', 0.015_dp, 1.0e2_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
         lam(1), dlam_dt(1), dlam_dr(1), q(1), dq_dt(1), dq_dr(1), qn(1), dqn_dt(1), dqn_dr(1))

      ids(1) = get_weak_rate_id('mg24', 'na24')
      call do_eval_weaklib_reaction_info(1, ids, 0.05_dp, 1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
         lam, dlam_dt, dlam_dr, q, dq_dt, dq_dr, qn, dqn_dt, dqn_dr, ierr)
      call write_weak9_ec(u, row_id, 'weaklib_ext', 'qneu_zero:mg24_na24', 0.05_dp, 1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
         lam(1), dlam_dt(1), dlam_dr(1), q(1), dq_dt(1), dq_dr(1), qn(1), dqn_dt(1), dqn_dr(1))

      ids(1) = get_weak_rate_id('fe56', 'mn56')
      if (ids(1) <= 0) stop 'missing fe56->mn56 weak id'
      call do_eval_weaklib_reaction_info(1, ids, 200.0_dp, 1.0e15_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
         lam, dlam_dt, dlam_dr, q, dq_dt, dq_dr, qn, dqn_dt, dqn_dr, ierr)
      call write_weak9_ec(u, row_id, 'weaklib_ext', 'clamp_hi:fe56_mn56', 200.0_dp, 1.0e15_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
         lam(1), dlam_dt(1), dlam_dr(1), q(1), dq_dt(1), dq_dr(1), qn(1), dqn_dt(1), dqn_dr(1))

      use_suzuki_tables = .true.
      ids(1) = get_weak_rate_id('f20', 'ne20')
      call do_eval_weaklib_reaction_info(1, ids, 2.5_dp, 1.0e8_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
         lam, dlam_dt, dlam_dr, q, dq_dt, dq_dr, qn, dqn_dt, dqn_dr, ierr)
      call write_weak9_ec(u, row_id, 'weaklib_ext', 'suzuki:f20_ne20', 2.5_dp, 1.0e8_dp, 1.0_dp, 0.0_dp, 0.0_dp, &
         lam(1), dlam_dt(1), dlam_dr(1), q(1), dq_dt(1), dq_dr(1), qn(1), dqn_dt(1), dqn_dr(1))

      ! 3. All Suzuki2016 tables evaluated directly at an interior (T9, lYeRho) point
      do k = 1, num_suzuki_reactions
         select type (st => suzuki_reactions_tables(k)%t)
         type is (suzuki_rate_table)
            t9 = exp10(0.5_dp * (st%logTs(1) + st%logTs(st%num_T)) - 9.0_dp)
            lyerho = 0.5_dp * (st%lYeRhos(1) + st%lYeRhos(st%num_lYeRho))
            call st%interpolate(t9, lyerho, s_lam, s_dlam_dt, s_dlam_dr, s_qn, s_dqn_dt, s_dqn_dr, ierr)
            if (ierr /= 0) stop 'suzuki interpolate failed'
            lbl = trim(suzuki_lhs_nuclide_name(k)) // '_' // trim(suzuki_rhs_nuclide_name(k))
            call write_row(u, row_id, 'suzuki_all', trim(lbl), t9, lyerho, 0.0_dp, 0.0_dp, 0.0_dp, 'lambda', s_lam)
            call write_row(u, row_id, 'suzuki_all', trim(lbl), t9, lyerho, 0.0_dp, 0.0_dp, 0.0_dp, 'dlambda_dlnT', s_dlam_dt)
            call write_row(u, row_id, 'suzuki_all', trim(lbl), t9, lyerho, 0.0_dp, 0.0_dp, 0.0_dp, 'dlambda_dlnRho', s_dlam_dr)
            call write_row(u, row_id, 'suzuki_all', trim(lbl), t9, lyerho, 0.0_dp, 0.0_dp, 0.0_dp, 'Qneu', s_qn)
            call write_row(u, row_id, 'suzuki_all', trim(lbl), t9, lyerho, 0.0_dp, 0.0_dp, 0.0_dp, 'dQneu_dlnT', s_dqn_dt)
            call write_row(u, row_id, 'suzuki_all', trim(lbl), t9, lyerho, 0.0_dp, 0.0_dp, 0.0_dp, 'dQneu_dlnRho', s_dqn_dr)
         end select
      end do

      ! 4. is_weak_reaction predicates (#745)
      do k = 1, 5
         ir_w = rates_reaction_id(trim(is_wk_rxns(k)))
         if (ir_w <= 0) stop 'missing is_weak_reaction id'
         call write_row(u, row_id, 'is_weak_reaction', trim(is_wk_rxns(k)), &
            0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 'is_weak', dble(merge(1, 0, is_weak_reaction(ir_w))))
      end do

      ! 5. eval_weak_reaction_info low-T weak_lowT_rate blending (Z < 26 and Z >= 26)
      saved_do_ec = do_ecapture
      do_ecapture = .false.
      use_suzuki_tables = .false.
      cc_ptr => cc_tgt
      ids(1) = get_weak_rate_id('be7', 'li7')
      rids(1) = rates_reaction_id('r_be7_wk_li7')
      if (ids(1) <= 0 .or. rids(1) <= 0) stop 'missing be7->li7 ids'
      call eval_weak_reaction_info(1, ids, rids, cc_ptr, 0.015_dp, 1.0e2_dp, &
         0.0_dp, 0.0_dp, 0.0_dp, lam, dlam_dt, dlam_dr, q, dq_dt, dq_dr, qn, dqn_dt, dqn_dr, ierr)
      if (ierr /= 0) stop 'eval_weak_reaction_info be7 failed'
      call write_weak9_ec(u, row_id, 'weak_info_eval', 'be7_li7:r_be7_wk_li7', 0.015_dp, 1.0e2_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
         lam(1), dlam_dt(1), dlam_dr(1), q(1), dq_dt(1), dq_dr(1), qn(1), dqn_dt(1), dqn_dr(1))

      ids(1) = get_weak_rate_id('co56', 'fe56')
      rids(1) = rates_reaction_id('rco56ec_to_fe56')
      if (ids(1) <= 0 .or. rids(1) <= 0) stop 'missing co56->fe56 ids'
      call eval_weak_reaction_info(1, ids, rids, cc_ptr, 0.068_dp, 1.0e7_dp, &
         0.0_dp, 0.0_dp, 0.0_dp, lam, dlam_dt, dlam_dr, q, dq_dt, dq_dr, qn, dqn_dt, dqn_dr, ierr)
      if (ierr /= 0) stop 'eval_weak_reaction_info co56 failed'
      call write_weak9_ec(u, row_id, 'weak_info_eval', 'co56_fe56:rco56ec_to_fe56', 0.068_dp, 1.0e7_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
         lam(1), dlam_dt(1), dlam_dr(1), q(1), dq_dt(1), dq_dr(1), qn(1), dqn_dt(1), dqn_dr(1))
      do_ecapture = saved_do_ec

      deallocate(ids, rids, lam, dlam_dt, dlam_dr, q, dq_dt, dq_dr, qn, dqn_dt, dqn_dr)
   end subroutine emit_weak_ext_section

end program gen_rates_extended_oracles
