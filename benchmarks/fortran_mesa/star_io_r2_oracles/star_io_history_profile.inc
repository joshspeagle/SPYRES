! SPDX-License-Identifier: GPL-3.0-or-later
! Part 3 of gen_star_io_r2_oracles:
!   - history.f90: get_history_specs, get_history_values, get1_hist_value,
!     do_get_data_for_history_columns, write_history_info, do_history_info,
!     history_getval, get_int_k_r_dr, apsidal_constant, star_avg_x,
!     cz_max_log_x, cz_top_max_log_x, max_eps_nuc_log_x, category_L, if_rot,
!     region pruning / burning region bdy interpolation
!   - profile.f90 / profile_getval.f90: get_profile_val, getval_for_profile,
!     do_get_data_for_profile_columns, write_profile_info, do_save_profiles,
!     get_L_vel, get_k_r_integral, get_brunt_N_div_r_integral, get_dlogX_dlogP,
!     get_dlog_eps_dlogP, if_rot, if_rot_ad

subroutine emit_history_and_profile_cases(s, id, u, work_dir)
   use report, only: do_report, set_power_info
   use history, only: get_history_specs, get_history_values, get1_hist_value, &
      do_get_data_for_history_columns, write_history_info
   use history_specs, only: set_history_columns
   use profile, only: set_profile_columns, do_get_num_standard_profile_columns, &
      do_get_data_for_profile_columns, get_profile_val, write_profile_info, do_save_profiles
   use profile_getval, only: get_profile_id
   use star_history_def, only: maxlen_history_column_name
   use star_profile_def, only: maxlen_profile_column_name
   type(star_info), pointer :: s
   integer, intent(in) :: id, u
   character(len=*), intent(in) :: work_dir

   integer, parameter :: NH = 85, NP = 65
   character(len=64) :: hcols(NH), pcols(NP), cnames(3), keybuf
   integer :: hspecs(NH), pspecs(NP), int_vals(NH)
   logical :: is_int(NH), failed(NH)
   real(dp) :: vals(NH), val1
   logical :: ok1
   integer :: cidx, i, j, k, ierr, iou, nstd, zones_to_check(4)
   character(len=512) :: hlist_path, plist_path, prof_out_path, hlog_dir
   character(len=maxlen_profile_column_name), pointer :: p_names(:) => null()
   real(dp), pointer :: p_vals(:,:) => null()
   logical, pointer :: p_is_int(:) => null()

   hcols = [ character(len=64) :: &
      'model_number', 'num_zones', 'star_age', 'star_age_sec', 'star_age_min', &
      'star_age_hr', 'star_age_day', 'star_age_yr', 'log_star_age', 'log_star_age_sec', &
      'star_mass', 'log_star_mass', 'delta_mass', 'log_xmstar', 'star_mdot', 'log_abs_mdot', &
      'time_step', 'time_step_sec', 'log_dt', 'log_dt_sec', 'time_step_days', 'log_dt_days', &
      'Tsurf_factor', 'tau_factor', 'log_tau_center', 'tau_surface', 'species', &
      'm_center_gm', 'r_center_cm', 'r_center_km', 'm_center', 'r_center', 'L_center', &
      'log_L_center_ergs_s', 'log_L_center', 'v_center', 'v_center_kms', &
      'star_gravitational_mass', 'star_mass_grav_div_mass', &
      'mass_conv_core', 'conv_mx1_top', 'conv_mx1_bot', 'conv_mx2_top', 'conv_mx2_bot', &
      'mx1_top', 'mx1_bot', 'mx2_top', 'mx2_bot', &
      'power_h_burn', 'power_he_burn', 'power_z_burn', 'power_nuc_burn', 'power_photo', &
      'log_LH', 'log_LHe', 'log_LZ', 'log_Lnuc', 'Lnuc', 'pp', 'cno', 'tri_alpha', &
      'he_core_mass', 'co_core_mass', 'one_core_mass', 'fe_core_mass', 'neutron_rich_core_mass', &
      'log_Teff', 'log_L', 'log_R', 'log_g', 'v_div_csound_surf', &
      'log_cntr_P', 'log_cntr_Rho', 'log_cntr_T', 'center_mu', 'center_ye', 'center_abar', &
      'center_h1', 'surface_h1', 'average_h1', 'log_average_h1', 'total_mass_h1', &
      'cz_log_xa_h1', 'cz_top_log_xa_h1', 'max_eps_nuc_log_xa_h1' &
   ]

   pcols = [ character(len=64) :: &
      'zone', 'k', 'L', 'luminosity', 'lum_erg_s', 'log_abs_lum_erg_s', &
      'log_Lrad_div_Ledd', 'log_Lrad_div_L', 'lum_rad', 'lum_conv', 'grav', 'log_g', &
      'r_div_g', 'g_div_r', 'net_nuclear_energy', 'net_energy', 'logL', 'log_Ledd', &
      'lum_div_Ledd', 'log_L_div_Ledd', 'signed_log_power', 'log_abs_v', &
      'v', 'velocity', 'v_kms', 'vel_km_per_s', 'radius_km', 'radius_cm', 'radius', 'rmid', 'logR', &
      'log_q', 'q', 'dq', 'log_dq', 'pgas_div_p', 'prad_div_pgas', 'log_mass', 'mass', 'mass_grams', &
      'mmid', 'dm', 'dm_bar', 'logT', 'logRho', 'logP', 'x_mass_fraction_H', 'y_mass_fraction_He', &
      'z_mass_fraction_metals', 'pp', 'cno', 'tri_alpha', 'brunt_N2', &
      'brunt_N_div_r_integral', 'k_r_integral', 'conv_vel_div_L_vel', &
      'dlog_h1_dlogP', 'dlog_pp_dlogP', 'omega', 'log_j_rot', 'w_div_w_crit_roche', &
      'fp_rot', 'ft_rot', 'log_opacity', 'csound' &
   ]

   cnames(1) = 'ms_16'
   cnames(2) = 'rot_v_16'
   cnames(3) = 'core_u_16'

   hlist_path = trim(work_dir) // '/eval_history.list'
   open(newunit=iou, file=trim(hlist_path), status='replace', action='write', iostat=ierr)
   do i = 1, NH
      write(iou, '(A)') trim(hcols(i))
   end do
   write(iou, '(A)') 'apsidal_constant_k2'
   write(iou, '(A)') 'int_k_r_dr_nu_max_Sl1'
   write(iou, '(A)') 'int_k_r_dr_2pt0_nu_max_Sl1'
   write(iou, '(A)') 'int_k_r_dr_0pt5_nu_max_Sl2'
   write(iou, '(A)') 'grav_dark_L_polar'
   write(iou, '(A)') 'grav_dark_Teff_equatorial'
   write(iou, '(A)') 'mixing_regions 4'
   write(iou, '(A)') 'mix_relr_regions 4'
   write(iou, '(A)') 'burning_regions 4'
   write(iou, '(A)') 'burn_relr_regions 4'
   close(iou)

   plist_path = trim(work_dir) // '/eval_profile.list'
   open(newunit=iou, file=trim(plist_path), status='replace', action='write', iostat=ierr)
   do i = 1, NP
      write(iou, '(A)') trim(pcols(i))
   end do
   write(iou, '(A)') 'h1'
   write(iou, '(A)') 'log h1'
   write(iou, '(A)') 'xadot h1'
   write(iou, '(A)') 'xaprev h1'
   write(iou, '(A)') 'log_concentration h1'
   close(iou)

   do cidx = 1, 3
      call setup_snapshot(s, id, cidx)
      call set_power_info(s)
      call do_report(s, ierr)
      call emit_snapshot_inputs(s, u, 'hist_prof', trim(cnames(cidx)))

      ! 1. get_history_specs + get_history_values
      call get_history_specs(s, NH, hcols, hspecs, .false.)
      call get_history_values(s, NH, hspecs, is_int, int_vals, vals, failed)
      do i = 1, NH
         call emit_int(u, 'hist_eval', trim(cnames(cidx)), 'out', 'spec:'//trim(hcols(i)), hspecs(i))
         call emit_bool(u, 'hist_eval', trim(cnames(cidx)), 'out', 'fail:'//trim(hcols(i)), failed(i))
         call emit_bool(u, 'hist_eval', trim(cnames(cidx)), 'out', 'is_int:'//trim(hcols(i)), is_int(i))
         if (is_int(i)) then
            call emit_int(u, 'hist_eval', trim(cnames(cidx)), 'out', 'val:'//trim(hcols(i)), int_vals(i))
         else
            call emit_real(u, 'hist_eval', trim(cnames(cidx)), 'out', 'val:'//trim(hcols(i)), vals(i))
         end if
      end do

      ! Extra single-call history columns (apsidal_constant_k2, int_k_r_dr_*, grav_dark_*)
      call emit_extra_hist_col(s, u, trim(cnames(cidx)), 'apsidal_constant_k2')
      call emit_extra_hist_col(s, u, trim(cnames(cidx)), 'int_k_r_dr_nu_max_Sl1')
      call emit_extra_hist_col(s, u, trim(cnames(cidx)), 'int_k_r_dr_2pt0_nu_max_Sl1')
      call emit_extra_hist_col(s, u, trim(cnames(cidx)), 'int_k_r_dr_0pt5_nu_max_Sl2')
      call emit_extra_hist_col(s, u, trim(cnames(cidx)), 'grav_dark_L_polar')
      call emit_extra_hist_col(s, u, trim(cnames(cidx)), 'grav_dark_Teff_equatorial')

      ! 2. set_history_columns + do_get_data_for_history_columns + write_history_info + get1_hist_value
      hlog_dir = trim(work_dir) // '/logs_' // trim(cnames(cidx))
      call mkdir(trim(hlog_dir))
      s% log_directory = trim(hlog_dir)
      s% star_history_name = 'history.data'
      s% profiles_index_name = 'profiles.index'
      s% profile_data_prefix = 'profile'
      s% profile_data_suffix = '.data'
      s% profile_data_header_suffix = ''
      s% max_num_profile_models = 5
      s% profile_interval = 1
      s% max_num_profile_zones = -1

      if (associated(s% history_column_spec)) deallocate(s% history_column_spec)
      nullify(s% history_column_spec)
      call set_history_columns(id, trim(hlist_path), .false., ierr)
      s% need_to_set_history_names_etc = .true.
      call do_get_data_for_history_columns(s, ierr)
      call emit_int(u, 'hist_data', trim(cnames(cidx)), 'out', 'do_get_data_ierr', ierr)
      call emit_int(u, 'hist_data', trim(cnames(cidx)), 'out', 'num_hist_cols', s% number_of_history_columns)
      if (associated(s% history_names) .and. associated(s% history_values)) then
         do i = 1, s% number_of_history_columns
            write(keybuf, '("hcol:",I0,":",A)') i, trim(s% history_names(i))
            if (s% history_value_is_integer(i)) then
               call emit_int(u, 'hist_data', trim(cnames(cidx)), 'out', trim(keybuf), nint(s% history_values(i)))
            else
               call emit_real(u, 'hist_data', trim(cnames(cidx)), 'out', trim(keybuf), s% history_values(i))
            end if
         end do
      end if

      call write_history_info(s, ierr)
      call emit_int(u, 'hist_data', trim(cnames(cidx)), 'out', 'write_hist_ierr', ierr)

      ! Exercise get1_hist_value (populates pgstar_hist if needed or hits lookup)
      ok1 = get1_hist_value(s, 'star_mass', val1)
      call emit_bool(u, 'hist_data', trim(cnames(cidx)), 'out', 'get1_star_mass_ok', ok1)
      ok1 = get1_hist_value(s, 'no_such_hist_col', val1)
      call emit_bool(u, 'hist_data', trim(cnames(cidx)), 'out', 'get1_missing_ok', ok1)

      ! 3. get_profile_val across zones 1, 2, 8, 16
      zones_to_check = [1, 2, 8, 16]
      do i = 1, NP
         pspecs(i) = get_profile_id(s, trim(pcols(i)))
         call emit_int(u, 'prof_eval', trim(cnames(cidx)), 'out', 'pid:'//trim(pcols(i)), pspecs(i))
         do j = 1, 4
            k = zones_to_check(j)
            val1 = get_profile_val(s, pspecs(i), k)
            write(keybuf, '(A,":z",I0)') trim(pcols(i)), k
            call emit_real(u, 'prof_eval', trim(cnames(cidx)), 'out', trim(keybuf), val1)
         end do
      end do

      ! 4. set_profile_columns + do_get_data_for_profile_columns + write_profile_info + do_save_profiles
      call set_profile_columns(id, trim(plist_path), .false., ierr)
      nstd = do_get_num_standard_profile_columns(s)
      call emit_int(u, 'prof_data', trim(cnames(cidx)), 'out', 'nstd', nstd)
      allocate(p_names(nstd), p_vals(s% nz, nstd), p_is_int(nstd), stat=ierr)
      call do_get_data_for_profile_columns(s, s% nz, p_names, p_vals, p_is_int, ierr)
      call emit_int(u, 'prof_data', trim(cnames(cidx)), 'out', 'do_get_data_ierr', ierr)
      do i = 1, min(nstd, 12)
         write(keybuf, '("col:",I0,":",A)') i, trim(p_names(i))
         call emit_bool(u, 'prof_data', trim(cnames(cidx)), 'out', 'is_int:'//trim(keybuf), p_is_int(i))
         call emit_real(u, 'prof_data', trim(cnames(cidx)), 'out', 'z1:'//trim(keybuf), p_vals(1, i))
         call emit_real(u, 'prof_data', trim(cnames(cidx)), 'out', 'z16:'//trim(keybuf), p_vals(s% nz, i))
      end do
      deallocate(p_names, p_vals, p_is_int)
      nullify(p_names, p_vals, p_is_int)

      prof_out_path = trim(hlog_dir) // '/profile1.data'
      call write_profile_info(s, trim(prof_out_path), ierr)
      call emit_int(u, 'prof_data', trim(cnames(cidx)), 'out', 'write_prof_ierr', ierr)

      s% do_history_file = .false.
      call do_save_profiles(s, ierr)
      call emit_int(u, 'prof_data', trim(cnames(cidx)), 'out', 'save_profs_ierr', ierr)
   end do
end subroutine emit_history_and_profile_cases

subroutine emit_extra_hist_col(s, u, cid, col_name)
   use history, only: get_history_specs, get_history_values
   type(star_info), pointer :: s
   integer, intent(in) :: u
   character(len=*), intent(in) :: cid, col_name
   character(len=64) :: names(1)
   integer :: specs(1), int_vals(1)
   logical :: is_int(1), failed(1)
   real(dp) :: vals(1)

   names(1) = col_name
   call get_history_specs(s, 1, names, specs, .false.)
   call get_history_values(s, 1, specs, is_int, int_vals, vals, failed)
   call emit_bool(u, 'hist_eval', cid, 'out', 'fail:'//trim(col_name), failed(1))
   if (is_int(1)) then
      call emit_int(u, 'hist_eval', cid, 'out', 'val:'//trim(col_name), int_vals(1))
   else
      call emit_real(u, 'hist_eval', cid, 'out', 'val:'//trim(col_name), vals(1))
   end if
end subroutine emit_extra_hist_col
