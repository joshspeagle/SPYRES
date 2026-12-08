! SPDX-License-Identifier: GPL-3.0-or-later
! Part 1 of gen_star_io_r2_oracles:
!   - star_history_def: history_column_names_init, do_get_history_id
!   - star_profile_def: profile_column_names_init, do_get_profile_id
!   - history_specs: add_history_columns, do1_history_spec, set_history_columns
!   - profile_getval: do1_profile_spec, get_profile_id
!   - profile: set_profile_columns, do_get_num_standard_profile_columns

subroutine emit_defs_and_specs_cases(s, id, u, work_dir)
   use star_history_def
   use star_profile_def
   use history_specs
   use profile, only: set_profile_columns, do_get_num_standard_profile_columns
   use profile_getval, only: do1_profile_spec, get_profile_id
   use net_def, only: Net_General_Info, get_net_ptr
   type(star_info), pointer :: s
   integer, intent(in) :: id, u
   character(len=*), intent(in) :: work_dir

   integer :: i, ierr, iou, n, pos, t, spec, num_cols
   logical :: special_case, exists
   character(len=512) :: buf, str, fpath, inc_path
   character(len=128) :: keybuf
   integer, pointer :: hspecs(:) => null()
   character(len=64) :: qnames(18), pnames(24)

   ! 1. star_history_def: history_column_names_init + all 541 names + do_get_history_id
   call history_column_names_init(ierr)
   call emit_int(u, 'hist_def', 'init', 'out', 'ierr', ierr)
   call emit_int(u, 'hist_def', 'init', 'out', 'h_col_id_max', h_col_id_max)
   do i = 1, h_col_id_max
      write(keybuf, '("col:",I0)') i
      call emit_str(u, 'hist_def', 'names', 'out', trim(keybuf), trim(history_column_name(i)))
      call emit_int(u, 'hist_def', 'id_exact', 'out', trim(keybuf), do_get_history_id(trim(history_column_name(i))))
   end do
   qnames(1) = 'MODEL_NUMBER'
   qnames(2) = 'Log_Star_Age'
   qnames(3) = 'star_age   '
   qnames(4) = 'TDC_num_cells'
   qnames(5) = 'retries'
   qnames(6) = 'nonexistent_history_col'
   qnames(7) = 'apsidal_constant_k2'
   qnames(8) = 'cz_top_max_T'
   qnames(9) = 'mixing_regions'
   qnames(10) = 'burning_regions'
   qnames(11) = ' '
   qnames(12) = 'center_h1'
   qnames(13) = 'v_div_csound_surf'
   qnames(14) = 'he_core_mass'
   qnames(15) = 'fe_core_infall'
   qnames(16) = 'delta_Pg'
   qnames(17) = 'log_L_ergs_s'
   qnames(18) = 'kh_div_mdot_timescales'
   do i = 1, 18
      write(keybuf, '("q:",I0)') i
      call emit_str(u, 'hist_def', 'lookup', 'in', trim(keybuf), trim(qnames(i)))
      call emit_int(u, 'hist_def', 'lookup', 'out', trim(keybuf), do_get_history_id(trim(qnames(i))))
   end do

   ! 2. star_profile_def: profile_column_names_init + all 582 names + do_get_profile_id
   call profile_column_names_init(ierr)
   call emit_int(u, 'prof_def', 'init', 'out', 'ierr', ierr)
   call emit_int(u, 'prof_def', 'init', 'out', 'p_col_id_max', p_col_id_max)
   do i = 1, p_col_id_max
      write(keybuf, '("col:",I0)') i
      call emit_str(u, 'prof_def', 'names', 'out', trim(keybuf), trim(profile_column_name(i)))
      call emit_int(u, 'prof_def', 'id_exact', 'out', trim(keybuf), do_get_profile_id(trim(profile_column_name(i))))
   end do
   pnames(1) = 'ZONE'
   pnames(2) = 'LogR'
   pnames(3) = 'mass   '
   pnames(4) = 'flux_limit_lambda'
   pnames(5) = 'nonexistent_profile_col'
   pnames(6) = 'x_mass_fraction_H'
   pnames(7) = 'brunt_N2'
   pnames(8) = 'k_r_integral'
   pnames(9) = 'brunt_N_div_r_integral'
   pnames(10) = 'conv_vel_div_L_vel'
   pnames(11) = 'dlog_h1_dlogP'
   pnames(12) = 'dlog_pp_dlogP'
   pnames(13) = ' '
   pnames(14) = 'log_j_rot'
   pnames(15) = 'omega'
   pnames(16) = 'w_div_w_roche'
   pnames(17) = 'et_RSP'
   pnames(18) = 'hp'
   pnames(19) = 'tau_eff'
   pnames(20) = 'cell_collapse_time'
   pnames(21) = 'Frad_div_cUrad'
   pnames(22) = 'lum_rad_div_L_Edd_sub_fourPrad_div_PchiT'
   pnames(23) = 'dPdr_info'
   pnames(24) = 'csound'
   do i = 1, 24
      write(keybuf, '("q:",I0)') i
      call emit_str(u, 'prof_def', 'lookup', 'in', trim(keybuf), trim(pnames(i)))
      call emit_int(u, 'prof_def', 'lookup', 'out', trim(keybuf), do_get_profile_id(trim(pnames(i))))
   end do

   ! 3. history_specs: do1_history_spec (covers do1, do1_nuclide, do1_rates_category, do1_rate, do1_color)
   call emit_hist_spec_token(s, u, 'hspec_model_number', 'model_number')
   call emit_hist_spec_token(s, u, 'hspec_mixing_regions', 'mixing_regions')
   call emit_hist_spec_token(s, u, 'hspec_mix_relr_regions', 'mix_relr_regions')
   call emit_hist_spec_token(s, u, 'hspec_burning_regions', 'burning_regions')
   call emit_hist_spec_token(s, u, 'hspec_burn_relr_regions', 'burn_relr_regions')
   call emit_hist_spec_token(s, u, 'hspec_cat_pp', 'pp')
   call emit_hist_spec_token(s, u, 'hspec_cat_cno', 'cno')
   call emit_hist_spec_token(s, u, 'hspec_center_sp', 'center h1')
   call emit_hist_spec_token(s, u, 'hspec_center_us', 'center_h1')
   call emit_hist_spec_token(s, u, 'hspec_surface_us', 'surface_he4')
   call emit_hist_spec_token(s, u, 'hspec_average_sp', 'average c12')
   call emit_hist_spec_token(s, u, 'hspec_total_mass_us', 'total_mass_o16')
   call emit_hist_spec_token(s, u, 'hspec_log_total_mass_us', 'log_total_mass_h1')
   call emit_hist_spec_token(s, u, 'hspec_log_average_sp', 'log_average he4')
   call emit_hist_spec_token(s, u, 'hspec_log_center_us', 'log_center_c12')
   call emit_hist_spec_token(s, u, 'hspec_log_surface_sp', 'log_surface n14')
   call emit_hist_spec_token(s, u, 'hspec_max_eps_us', 'max_eps_nuc_log_xa_h1')
   call emit_hist_spec_token(s, u, 'hspec_cz_top_sp', 'cz_top_log_xa he4')
   call emit_hist_spec_token(s, u, 'hspec_cz_us', 'cz_log_xa_c12')
   call emit_hist_spec_token(s, u, 'hspec_clog_sp', 'c_log_eps_burn pp')
   call emit_hist_spec_token(s, u, 'hspec_clog_us', 'c_log_eps_burn_cno')
   call emit_hist_spec_token(s, u, 'hspec_raw_rate_sp', 'raw_rate rpp_to_he3')
   call emit_hist_spec_token(s, u, 'hspec_screened_rate_us', 'screened_rate rpp_to_he3')
   call emit_hist_spec_token(s, u, 'hspec_eps_nuc_rate_sp', 'eps_nuc_rate rc12_to_n14')
   call emit_hist_spec_token(s, u, 'hspec_eps_neu_rate_us', 'eps_neu_rate rn14_to_o16')
   call emit_hist_spec_token(s, u, 'hspec_bad_iso', 'center bogus_iso')
   call emit_hist_spec_token(s, u, 'hspec_bad_cat', 'c_log_eps_burn bogus_cat')
   call emit_hist_spec_token(s, u, 'hspec_bad_rate', 'raw_rate bogus_rate')
   call emit_hist_spec_token(s, u, 'hspec_bad_color', 'bc V')
   call emit_hist_spec_token(s, u, 'hspec_bad_tok', 'totally_unknown_col')

   ! 4. add_history_columns + set_history_columns (with include, add_abundances, add_*_rates)
   inc_path = trim(work_dir) // '/inc_history.list'
   open(newunit=iou, file=trim(inc_path), status='replace', action='write', iostat=ierr)
   write(iou, '(A)') '! included history cols'
   write(iou, '(A)') 'star_mass'
   write(iou, '(A)') 'center_h1'
   write(iou, '(A)') 'add_center_abundances'
   write(iou, '(A)') 'add_log_center_abundances'
   close(iou)

   fpath = trim(work_dir) // '/main_history.list'
   open(newunit=iou, file=trim(fpath), status='replace', action='write', iostat=ierr)
   write(iou, '(A)') 'model_number'
   write(iou, '(A)') "include '" // trim(inc_path) // "'"
   write(iou, '(A)') 'model_number ! duplicate ignored'
   write(iou, '(A)') 'add_raw_rates'
   write(iou, '(A)') 'add_screened_rates'
   write(iou, '(A)') 'add_eps_nuc_rates'
   write(iou, '(A)') 'add_eps_neu_rates'
   write(iou, '(A)') 'mixing_regions 3'
   write(iou, '(A)') 'mix_relr_regions 2'
   write(iou, '(A)') 'burning_regions 3'
   write(iou, '(A)') 'burn_relr_regions 2'
   close(iou)

   s% log_directory = trim(work_dir)
   s% star_history_name = 'nonexistent_history.data'
   if (associated(s% history_column_spec)) deallocate(s% history_column_spec)
   nullify(s% history_column_spec)
   call set_history_columns(id, trim(fpath), .false., ierr)
   call emit_int(u, 'hist_spec_list', 'main_set', 'out', 'ierr', ierr)
   if (associated(s% history_column_spec)) then
      call emit_int(u, 'hist_spec_list', 'main_set', 'out', 'count', size(s% history_column_spec))
      do i = 1, size(s% history_column_spec)
         write(keybuf, '("spec:",I0)') i
         call emit_int(u, 'hist_spec_list', 'main_set', 'out', trim(keybuf), s% history_column_spec(i))
      end do
   end if

   ! 5. profile_getval: do1_profile_spec + get_profile_id + set_profile_columns + do_get_num_standard_profile_columns
   call emit_prof_spec_token(s, u, 'pspec_zone', 'zone')
   call emit_prof_spec_token(s, u, 'pspec_xadot', 'xadot h1')
   call emit_prof_spec_token(s, u, 'pspec_xaprev', 'xaprev he4')
   call emit_prof_spec_token(s, u, 'pspec_ionization', 'ionization c12')
   call emit_prof_spec_token(s, u, 'pspec_typ_chg', 'typical_charge o16')
   call emit_prof_spec_token(s, u, 'pspec_edv', 'edv h1')
   call emit_prof_spec_token(s, u, 'pspec_ex_diff', 'extra_diffusion_factor he4')
   call emit_prof_spec_token(s, u, 'pspec_v_rad', 'v_rad c12')
   call emit_prof_spec_token(s, u, 'pspec_log_g_rad', 'log_g_rad o16')
   call emit_prof_spec_token(s, u, 'pspec_log_conc', 'log_concentration h1')
   call emit_prof_spec_token(s, u, 'pspec_diff_dX', 'diffusion_dX he4')
   call emit_prof_spec_token(s, u, 'pspec_diff_D', 'diffusion_D c12')
   call emit_prof_spec_token(s, u, 'pspec_log_iso', 'log h1')
   call emit_prof_spec_token(s, u, 'pspec_raw_rate', 'raw_rate rpp_to_he3')
   call emit_prof_spec_token(s, u, 'pspec_scr_rate', 'screened_rate rpp_to_he3')
   call emit_prof_spec_token(s, u, 'pspec_eps_nuc', 'eps_nuc_rate rc12_to_n14')
   call emit_prof_spec_token(s, u, 'pspec_eps_neu', 'eps_neu_rate rn14_to_o16')
   call emit_prof_spec_token(s, u, 'pspec_extra1', 'extra 1')
   call emit_prof_spec_token(s, u, 'pspec_extra100', 'extra 100')
   call emit_prof_spec_token(s, u, 'pspec_extra_bad', 'extra 101')
   call emit_prof_spec_token(s, u, 'pspec_iso_h1', 'h1')
   call emit_prof_spec_token(s, u, 'pspec_cat_pp', 'pp')
   call emit_prof_spec_token(s, u, 'pspec_bad_rate', 'raw_rate bogus_rate')
   call emit_prof_spec_token(s, u, 'pspec_bad_tok', 'totally_unknown_prof_col')

   ! get_profile_id with extra_profile_col_names
   s% num_extra_profile_cols = 2
   if (.not. associated(s% extra_profile_col_names)) then
      allocate(s% extra_profile_col_names(2))
   end if
   s% extra_profile_col_names(1) = 'my_custom_prof_1'
   s% extra_profile_col_names(2) = 'my_custom_prof_2'
   call emit_int(u, 'prof_id', 'std_zone', 'out', 'id', get_profile_id(s, 'zone'))
   call emit_int(u, 'prof_id', 'nuclide_xadot', 'out', 'id', get_profile_id(s, 'xadot h1'))
   call emit_int(u, 'prof_id', 'extra_col_2', 'out', 'id', get_profile_id(s, 'my_custom_prof_2'))
   call emit_int(u, 'prof_id', 'missing', 'out', 'id', get_profile_id(s, 'no_such_col'))
   s% num_extra_profile_cols = 0
   if (associated(s% extra_profile_col_names)) then
      deallocate(s% extra_profile_col_names)
      nullify(s% extra_profile_col_names)
   end if

   ! set_profile_columns + do_get_num_standard_profile_columns
   inc_path = trim(work_dir) // '/inc_profile.list'
   open(newunit=iou, file=trim(inc_path), status='replace', action='write', iostat=ierr)
   write(iou, '(A)') 'zone'
   write(iou, '(A)') 'mass'
   write(iou, '(A)') 'add_abundances'
   close(iou)

   fpath = trim(work_dir) // '/main_profile.list'
   open(newunit=iou, file=trim(fpath), status='replace', action='write', iostat=ierr)
   write(iou, '(A)') "include '" // trim(inc_path) // "'"
   write(iou, '(A)') 'zone ! duplicate ignored'
   write(iou, '(A)') 'logT'
   write(iou, '(A)') 'add_log_abundances'
   write(iou, '(A)') 'add_reaction_categories'
   write(iou, '(A)') 'add_raw_rates'
   write(iou, '(A)') 'add_screened_rates'
   write(iou, '(A)') 'add_eps_nuc_rates'
   write(iou, '(A)') 'add_eps_neu_rates'
   close(iou)

   call set_profile_columns(id, trim(fpath), .false., ierr)
   num_cols = do_get_num_standard_profile_columns(s)
   call emit_int(u, 'prof_spec_list', 'main_set', 'out', 'ierr', ierr)
   call emit_int(u, 'prof_spec_list', 'main_set', 'out', 'num_std_cols', num_cols)
   if (associated(s% profile_column_spec)) then
      call emit_int(u, 'prof_spec_list', 'main_set', 'out', 'spec_count', size(s% profile_column_spec))
      do i = 1, size(s% profile_column_spec)
         write(keybuf, '("spec:",I0)') i
         call emit_int(u, 'prof_spec_list', 'main_set', 'out', trim(keybuf), s% profile_column_spec(i))
      end do
   end if

end subroutine emit_defs_and_specs_cases

subroutine emit_hist_spec_token(s, u, cid, input_str)
   use history_specs, only: do1_history_spec
   use utils_lib, only: token
   use utils_def, only: name_token
   type(star_info), pointer :: s
   integer, intent(in) :: u
   character(len=*), intent(in) :: cid, input_str
   character(len=512) :: buf, str
   integer :: iounit, t, n, pos, ierr, spec
   logical :: special_case

   iounit = -1
   ierr = 0
   buf = input_str
   n = len_trim(buf) + 1
   buf(n:n) = ' '
   pos = 0
   t = token(iounit, n, pos, buf, str)
   special_case = .false.
   if (t /= name_token) then
      spec = -1
      ierr = -1
   else
      spec = do1_history_spec(s, iounit, t, n, pos, str, buf, special_case, .false., ierr)
   end if
   call emit_str(u, 'hist_spec', cid, 'in', 'tok', trim(input_str))
   call emit_int(u, 'hist_spec', cid, 'out', 'ierr', ierr)
   call emit_int(u, 'hist_spec', cid, 'out', 'spec', spec)
   call emit_bool(u, 'hist_spec', cid, 'out', 'special', special_case)
end subroutine emit_hist_spec_token

subroutine emit_prof_spec_token(s, u, cid, input_str)
   use profile_getval, only: do1_profile_spec
   use utils_lib, only: token
   use utils_def, only: name_token
   type(star_info), pointer :: s
   integer, intent(in) :: u
   character(len=*), intent(in) :: cid, input_str
   character(len=512) :: buf, str
   integer :: iounit, t, n, pos, ierr, spec

   iounit = -1
   ierr = 0
   buf = input_str
   n = len_trim(buf) + 1
   buf(n:n) = ' '
   pos = 0
   t = token(iounit, n, pos, buf, str)
   if (t /= name_token) then
      spec = -1
      ierr = -1
   else
      spec = do1_profile_spec(s, iounit, n, pos, str, buf, .false., ierr)
   end if
   call emit_str(u, 'prof_spec', cid, 'in', 'tok', trim(input_str))
   call emit_int(u, 'prof_spec', cid, 'out', 'ierr', ierr)
   call emit_int(u, 'prof_spec', cid, 'out', 'spec', spec)
end subroutine emit_prof_spec_token
