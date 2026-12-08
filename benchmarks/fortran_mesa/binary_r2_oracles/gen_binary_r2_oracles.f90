! SPDX-License-Identifier: GPL-3.0-or-later
! Comprehensive MESA 26.4.1 IEEE-754 hex oracle generator for `binary` (#1570).
program gen_binary_r2_oracles
   use, intrinsic :: iso_fortran_env, only: int64, f90_compiler_version => compiler_version
   use const_def
   use const_lib, only: const_init
   use math_lib, only: math_init, MATH_BACKEND
   use chem_lib, only: chem_init
   use chem_def, only: ih1, ihe4, ic12, in14, io16
   use auto_diff_support, only: assignment(=)
   use star_def
   use star_lib
   use star_job_ctrls_io, only: set_default_star_job_controls, store_star_job_controls
   use ctrls_io, only: set_default_controls, store_controls
   use alloc, only: allocate_star_info_arrays, alloc_star_info_old_arrays, set_var_info

   use binary_def
   use binary_lib
   use binary_private_def
   use binary_utils
   use binary_disk
   use binary_wind
   use binary_mdot
   use binary_tides
   use binary_edot
   use binary_jdot
   use binary_irradiation
   use binary_roche_deformation
   use binary_ce
   use binary_timestep
   use binary_evolve
   use binary_history_specs
   use binary_history
   use binary_photos
   use binary_ctrls_io
   use binary_job_ctrls_io
   use run_binary_support, only: worst_result, do_binary_job_controls_after, rbs_binary_controls => binary_controls

   use mod_other_accreted_material_j
   use mod_other_adjust_mdots
   use mod_other_binary_ce
   use mod_other_binary_edot
   use mod_other_binary_extras
   use mod_other_binary_jdot
   use mod_other_binary_photos
   use mod_other_binary_wind_transfer
   use mod_other_e2
   use mod_other_implicit_rlo
   use mod_other_mdot_edd
   use mod_other_rlo_mdot
   use mod_other_sync_spin_to_orbit
   use mod_other_tidal_deformation_switch_function
   use mod_other_tsync

   implicit none

   integer, parameter :: NZ_SYNTH = 6
   integer, parameter :: NSP_SYNTH = 8
   character(len=512) :: env_mesa_dir, out_path, scratch_dir, sdk_ver, mesa_ver, fflags_str
   integer :: ierr, u, rc, bin_id, s1_id, s2_id
   type(binary_info), pointer :: b
   type(star_info), pointer :: s1, s2

   call get_environment_variable('MESA_DIR', env_mesa_dir)
   if (len_trim(env_mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_binary_r2_oracles.tsv'
   end if
   if (command_argument_count() >= 2) then
      call get_command_argument(2, scratch_dir)
   else
      scratch_dir = 'build/scratch'
   end if

   ierr = 0
   call const_init(env_mesa_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'
   call init_binary_data()
   call binary_private_def_init()
   call binary_history_column_names_init(ierr)
   if (ierr /= 0) stop 'binary_history_column_names_init failed'
   call build_roche_interpolators()

   bin_id = alloc_binary(ierr)
   if (ierr /= 0) stop 'alloc_binary failed'
   call binary_ptr(bin_id, b, ierr)
   if (ierr /= 0) stop 'binary_ptr failed'
   nullify(b%theta_co, b%time_co, b%mdot_donor_theta, b%edot_theta, b%e1, b%e2, b%e3)
   nullify(b%CE_m, b%CE_entropy, b%CE_U_in, b%CE_U_out, b%CE_Omega_in, b%CE_Omega_out)
   nullify(b%binary_history_column_spec, b%binary_history_value_is_integer, &
      b%binary_history_values, b%binary_history_names, b%binary_history_names_dict)

   call setup_star_handle(s1_id, s1)
   call setup_star_handle(s2_id, s2)
   call read_ver(env_mesa_dir, mesa_ver)

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'

   write(u, '(A)') '# MESA 26.4.1 binary module parity oracle vectors (#1570)'
   write(u, '(A)') '# mesa_version: ' // trim(adjustl(mesa_ver))
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(adjustl(sdk_ver))
   write(u, '(A)') '# math_backend: ' // trim(adjustl(MATH_BACKEND))
   write(u, '(A)') '# compiler: ' // trim(f90_compiler_version())
   write(u, '(A)') '# fflags: ' // trim(adjustl(fflags_str))
   write(u, '(A)') 'section' // char(9) // 'case_id' // char(9) // 'role' // char(9) // &
      'field' // char(9) // 'kind' // char(9) // 'hex_bits' // char(9) // 'val'

   rc = 0
   call emit_pure_orbit_and_disk()
   call emit_wind_and_mdot_pure()
   call emit_tides_pure()
   call emit_roche_deformation()
   call emit_star_profile_defs()
   call emit_mdot_stateful()
   call emit_jdot_edot_tides_wind_stateful()
   call emit_ce_irradiation_timestep()
   call emit_mutators_and_evolve()
   call emit_history_and_specs()
   call emit_io_photos_def_support_other()

   close(u)
   write(*, '(A,I0,A)') 'Wrote ', rc, ' binary oracle rows.'

   call free_star(s1_id, ierr)
   call free_star(s2_id, ierr)
   call free_binary(b)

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

   subroutine emit_f64(sec, cid, role, fld, val)
      character(len=*), intent(in) :: sec, cid, role, fld
      real(dp), intent(in) :: val
      character(len=20) :: hbuf
      character(len=32) :: dbuf
      write(hbuf, '(A,Z16.16)') '0x', transfer(val, 0_int64)
      write(dbuf, '(ES25.17E3)') val
      write(u, '(A)') trim(sec) // char(9) // trim(cid) // char(9) // trim(role) // &
         char(9) // trim(fld) // char(9) // 'f64' // char(9) // trim(hbuf) // char(9) // trim(adjustl(dbuf))
      rc = rc + 1
   end subroutine emit_f64

   subroutine emit_i64(sec, cid, role, fld, iv)
      character(len=*), intent(in) :: sec, cid, role, fld
      integer, intent(in) :: iv
      character(len=32) :: ibuf
      write(ibuf, '(I0)') iv
      write(u, '(A)') trim(sec) // char(9) // trim(cid) // char(9) // trim(role) // &
         char(9) // trim(fld) // char(9) // 'i64' // char(9) // '-' // char(9) // trim(adjustl(ibuf))
      rc = rc + 1
   end subroutine emit_i64

   subroutine emit_bool(sec, cid, role, fld, flag)
      character(len=*), intent(in) :: sec, cid, role, fld
      logical, intent(in) :: flag
      write(u, '(A)') trim(sec) // char(9) // trim(cid) // char(9) // trim(role) // &
         char(9) // trim(fld) // char(9) // 'bool' // char(9) // '-' // char(9) // &
         trim(merge('true ', 'false', flag))
      rc = rc + 1
   end subroutine emit_bool

   subroutine emit_str(sec, cid, role, fld, txt)
      character(len=*), intent(in) :: sec, cid, role, fld, txt
      write(u, '(A)') trim(sec) // char(9) // trim(cid) // char(9) // trim(role) // &
         char(9) // trim(fld) // char(9) // 'str' // char(9) // '-' // char(9) // trim(txt)
      rc = rc + 1
   end subroutine emit_str

   character(len=48) function idx1(prefix, k)
      character(len=*), intent(in) :: prefix
      integer, intent(in) :: k
      write(idx1, '(A,I0)') trim(prefix), k
   end function idx1

   subroutine setup_star_handle(id_out, sp)
      integer, intent(out) :: id_out
      type(star_info), pointer, intent(out) :: sp
      integer :: ier, nsp
      ier = 0
      call alloc_star(id_out, ier)
      if (ier /= 0) stop 'alloc_star failed'
      call star_ptr(id_out, sp, ier)
      if (ier /= 0) stop 'star_ptr failed'
      call set_default_star_job_controls()
      call store_star_job_controls(sp, ier)
      if (ier /= 0) stop 'store_star_job_controls failed'
      sp%job%mesa_dir = trim(env_mesa_dir)
      sp%inlist_fname = ''
      call starlib_init(sp, ier)
      if (ier /= 0) stop 'starlib_init failed'
      call star_set_kap_and_eos_handles(id_out, ier)
      if (ier /= 0) stop 'star_set_kap_and_eos_handles failed'
      call star_setup(id_out, '', ier)
      if (ier /= 0) stop 'star_setup failed'
      call star_set_net(id_out, 'basic.net', ier)
      if (ier /= 0) stop 'star_set_net failed'
      call set_var_info(sp, ier)
      if (ier /= 0) stop 'set_var_info failed'
      nsp = sp%species
      sp%nz = NZ_SYNTH
      sp%nz_old = NZ_SYNTH
      sp%prev_mesh_nz = NZ_SYNTH
      sp%nvar_chem = nsp
      sp%nvar_total = sp%nvar_hydro + nsp
      sp%zero_when_allocate = .true.
      call allocate_star_info_arrays(sp, ier)
      if (ier /= 0) stop 'allocate_star_info_arrays failed'
      call alloc_star_info_old_arrays(sp, ier)
      if (ier /= 0) stop 'alloc_star_info_old_arrays failed'
   end subroutine setup_star_handle

   subroutine populate_star_profile(sp, conv_env, m_tot_msun, r_phot_rsun, l_phot_lsun, &
         omega_surf_val, rho_surf, peos_surf, t_surf, mu_surf)
      type(star_info), pointer :: sp
      logical, intent(in) :: conv_env
      real(dp), intent(in) :: m_tot_msun, r_phot_rsun, l_phot_lsun, omega_surf_val
      real(dp), intent(in) :: rho_surf, peos_surf, t_surf, mu_surf
      integer :: k, ier, nsp
      real(dp) :: m_tot, r_phot, dm_vals(NZ_SYNTH), m_k, r_k

      call set_default_controls()
      call store_controls(sp, ier)
      if (ier /= 0) stop 'store_controls failed'

      nsp = sp%species
      sp%nz = NZ_SYNTH
      sp%nz_old = NZ_SYNTH
      sp%model_number = 10
      sp%star_age = 1.0d7
      sp%time = 1.0d7 * secyer
      sp%dt = 1.0d5 * secyer
      sp%dt_next = 1.0d5 * secyer
      sp%dt_old = 1.0d5 * secyer
      sp%time_step = 1.0d5
      sp%why_Tlim = 0
      sp%rotation_flag = (omega_surf_val > 0d0)
      sp%doing_first_model_of_run = .false.
      sp%was_in_implicit_wind_limit = .false.
      sp%use_other_torque = .false.
      sp%use_other_torque_implicit = .false.
      sp%use_mass_corrections = .false.
      sp%scale_max_correction = 1d99
      sp%photo_directory = trim(scratch_dir)//'/photos'

      m_tot = m_tot_msun * Msun
      r_phot = r_phot_rsun * Rsun
      sp%mstar = m_tot
      sp%xmstar = m_tot
      sp%mstar_old = m_tot
      sp%xmstar_old = m_tot
      sp%M_center = 0d0
      sp%R_center = 0d0
      sp%L_center = 0d0
      sp%star_mass = m_tot_msun
      sp%photosphere_r = r_phot_rsun
      sp%photosphere_L = l_phot_lsun
      sp%L_phot = l_phot_lsun
      sp%Teff = 6000d0
      sp%mstar_dot = 0d0
      sp%angular_momentum_removed = 0d0
      sp%center_h1 = 0.0d0
      sp%he_core_mass = 0.35d0
      sp%co_core_mass = 0.0d0
      sp%cgrav(1:NZ_SYNTH) = standard_cgrav

      dm_vals = [0.002d0, 0.018d0, 0.08d0, 0.20d0, 0.35d0, 0.35d0] * m_tot
      sp%xa(1:nsp, 1:NZ_SYNTH) = 0d0
      sp%xa(sp%net_iso(ih1), 1:NZ_SYNTH-1) = 0.70d0
      sp%xa(sp%net_iso(ihe4), 1:NZ_SYNTH-1) = 0.28d0
      sp%xa(sp%net_iso(ih1), NZ_SYNTH) = 0.0d0
      sp%xa(sp%net_iso(ihe4), NZ_SYNTH) = 0.98d0
      sp%xa(sp%net_iso(ic12), 1:NZ_SYNTH) = 0.005d0
      sp%xa(sp%net_iso(in14), 1:NZ_SYNTH) = 0.005d0
      sp%xa(sp%net_iso(io16), 1:NZ_SYNTH) = 0.01d0
      sp%surface_h1 = 0.70d0
      sp%xa_removed(1:nsp) = sp%xa(1:nsp, 1)

      m_k = m_tot
      do k = 1, NZ_SYNTH
         r_k = r_phot * (1.0d0 - 0.12d0 * dble(k - 1))
         sp%dm(k) = dm_vals(k)
         sp%dq(k) = dm_vals(k) / m_tot
         sp%m(k) = m_k
         sp%q(k) = m_k / m_tot
         sp%r(k) = r_k
         sp%lnR(k) = log(r_k)
         sp%L(k) = l_phot_lsun * Lsun
         sp%rho(k) = rho_surf * (10.0d0 ** dble(2 * (k - 1)))
         sp%lnd(k) = log(sp%rho(k))
         sp%T(k) = t_surf * (3.0d0 ** dble(k - 1))
         sp%lnT(k) = log(sp%T(k))
         sp%Peos(k) = peos_surf * (10.0d0 ** dble(2 * (k - 1)))
         sp%lnPeos(k) = log(sp%Peos(k))
         sp%mu(k) = mu_surf
         sp%gamma1(k) = 5.0d0 / 3.0d0
         sp%cp(k) = 2.0d8
         sp%cv(k) = 1.2d8
         sp%csound(k) = sqrt(sp%gamma1(k) * sp%Peos(k) / sp%rho(k))
         sp%opacity(k) = 0.34d0
         sp%energy(k) = 1.5d0 * sp%Peos(k) / sp%rho(k)
         sp%lnE(k) = log(sp%energy(k))
         sp%entropy(k) = 1.0d8
         sp%grada(k) = 0.40d0
         if (conv_env .and. k <= 3) then
            sp%gradr(k) = 0.55d0
            sp%mixing_type(k) = convective_mixing
         else
            sp%gradr(k) = 0.25d0
            sp%mixing_type(k) = no_mixing
         end if
         if (k <= 2) then
            sp%omega(k) = omega_surf_val
         else
            sp%omega(k) = omega_surf_val * (1.0d0 + 0.05d0 * dble(k - 2))
         end if
         sp%i_rot(k) = (2.0d0 / 3.0d0) * r_k * r_k * 0.4d0
         sp%j_rot(k) = sp%i_rot(k)%val * sp%omega(k)
         sp%fp_rot(k) = 1.0d0
         sp%ft_rot(k) = 1.0d0
         sp%extra_jdot(k) = 0d0
         sp%extra_omegadot(k) = 0d0
         sp%d_extra_jdot_domega_m1(k) = 0d0
         sp%d_extra_jdot_domega_00(k) = 0d0
         sp%d_extra_jdot_domega_p1(k) = 0d0
         sp%d_extra_omegadot_domega_m1(k) = 0d0
         sp%d_extra_omegadot_domega_00(k) = 0d0
         sp%d_extra_omegadot_domega_p1(k) = 0d0
         m_k = m_k - dm_vals(k)
      end do
      do k = 1, NZ_SYNTH
         if (k == 1) then
            sp%dm_bar(k) = 0.5d0 * sp%dm(1)
         else
            sp%dm_bar(k) = 0.5d0 * (sp%dm(k - 1) + sp%dm(k))
         end if
      end do
      sp%v_rot_avg_surf = omega_surf_val * r_phot
      sp%omega_avg_surf = omega_surf_val
      sp%omega_crit_avg_surf = sqrt(standard_cgrav * m_tot / (r_phot**3))
      sp%rotational_mdot_boost = 1.0d0
      sp%total_angular_momentum = sum(sp%dm_bar(1:NZ_SYNTH) * sp%j_rot(1:NZ_SYNTH))
      sp%total_angular_momentum_old = sp%total_angular_momentum
      sp%irradiation_flux = 0d0
      sp%column_depth_for_irradiation = 1d0
      sp%num_accretion_species = 0
      sp%accretion_species_id = ''
      sp%accretion_species_xa = 0d0
      sp%omega_old(1:NZ_SYNTH) = sp%omega(1:NZ_SYNTH)
      sp%j_rot_old(1:NZ_SYNTH) = sp%j_rot(1:NZ_SYNTH)
   end subroutine populate_star_profile

   subroutine reset_binary_fixture(evolve_both, pm_i, donor_idx, m1_ms, m2_ms, p_days, ecc)
      logical, intent(in) :: evolve_both
      integer, intent(in) :: pm_i, donor_idx
      real(dp), intent(in) :: m1_ms, m2_ms, p_days, ecc
      integer :: ier

      call set_default_binary_job_controls()
      call store_binary_job_controls(b, ier)
      if (ier /= 0) stop 'store_binary_job_controls failed'
      call set_default_binary_controls()
      call store_binary_controls(b, ier)
      if (ier /= 0) stop 'store_binary_controls failed'

      b%binary_id = bin_id
      b%initial_eccentricity = ecc
      b%eccentricity = ecc
      b%eccentricity_old = ecc
      b%anomaly_steps = 100
      call ensure_anomaly_arrays(b%anomaly_steps)

      b%evolve_both_stars = evolve_both
      b%point_mass_i = pm_i
      b%d_i = donor_idx
      b%a_i = 3 - donor_idx
      b%have_star_1 = (pm_i /= 1)
      b%have_star_2 = (pm_i /= 2)
      b%star_ids(1) = merge(s1_id, -1, b%have_star_1)
      b%star_ids(2) = merge(s2_id, -1, b%have_star_2)
      b%s1 => null()
      b%s2 => null()
      if (b%have_star_1) then
         b%s1 => s1
         s1%binary_id = bin_id
      end if
      if (b%have_star_2) then
         b%s2 => s2
         s2%binary_id = bin_id
      end if
      if (b%d_i == 1) then
         b%s_donor => b%s1
         b%s_accretor => b%s2
      else
         b%s_donor => b%s2
         b%s_accretor => b%s1
      end if

      b%m1 = m1_ms
      b%m2 = m2_ms
      b%m(1) = m1_ms * Msun
      b%m(2) = m2_ms * Msun
      b%m_old = b%m
      b%r(1) = merge(Rsun * s1%photosphere_r, 0d0, b%have_star_1)
      b%r(2) = merge(Rsun * s2%photosphere_r, 0d0, b%have_star_2)
      b%r_old = b%r
      b%initial_period_in_days = p_days
      call set_period_eccentricity(b%binary_id, p_days * 86400d0, ecc, ier)
      if (ier /= 0) stop 'set_period_eccentricity failed'
      b%m_old = b%m
      b%r_old = b%r
      b%period_old = b%period
      b%separation_old = b%separation
      b%rl_old = b%rl
      b%rl_relative_gap_old = b%rl_relative_gap
      b%angular_momentum_j_old = b%angular_momentum_j

      b%model_number = 5
      b%model_number_old = 4
      b%binary_age = 1.0d7
      b%binary_age_old = 9.9d6
      b%dt = 1.0d5 * secyer
      b%dt_old = 1.0d5 * secyer
      b%time_step = 1.0d5
      b%max_timestep = 1.0d99
      b%dt_why_reason = 0
      b%generations = 1
      b%number_of_binary_history_columns = 0
      b%doing_first_model_of_run = .false.
      b%warn_binary_extra = .false.
      b%ignore_rlof_flag = .false.
      b%model_twins_flag = .false.
      b%ignore_hard_limits_this_step = .false.
      b%have_to_reduce_timestep_due_to_j = .false.
      b%donor_started_implicit_wind = .false.
      b%CE_flag = .false.
      b%CE_init = .false.
      b%CE_num1 = 0
      b%CE_num2 = 0
      b%CE_lambda1 = 0d0
      b%CE_lambda2 = 0d0
      b%CE_Ebind1 = 0d0
      b%CE_Ebind2 = 0d0
      b%CE_years_detached = 0d0
      b%mtransfer_rate = 0d0
      b%mtransfer_rate_old = 0d0
      b%step_mtransfer_rate = 0d0
      b%fixed_delta_mdot = 0d0
      b%mdot_lo = 0d0
      b%mdot_hi = 0d0
      b%implicit_function_lo = 0d0
      b%implicit_function_hi = 0d0
      b%have_mdot_lo = .false.
      b%have_mdot_hi = .false.
      b%num_tries = 0
      b%change_factor = 1.5d0
      b%change_factor_old = 1.5d0
      b%env = 0d0
      b%env_old = 0d0
      b%eq_initial_bh_mass = b%m(2)
      b%jdot = 0d0
      b%jdot_mb = 0d0
      b%jdot_gr = 0d0
      b%jdot_ml = 0d0
      b%jdot_ls = 0d0
      b%jdot_missing_wind = 0d0
      b%extra_jdot = 0d0
      b%edot = 0d0
      b%edot_tidal = 0d0
      b%edot_enhance = 0d0
      b%extra_edot = 0d0
      b%mdot_system_transfer = 0d0
      b%mdot_system_wind = 0d0
      b%mdot_system_cct = 0d0
      b%mdot_wind_transfer = 0d0
      b%wind_xfer_fraction = 0d0
      b%fixed_xfer_fraction = 1d0
      b%component_mdot = 0d0
      b%mdot_edd = 0d0
      b%mdot_edd_eta = 0d0
      b%accretion_luminosity = 0d0
      b%accretion_mode = 0
      b%acc_am_div_kep_am = 0d0
      b%t_sync_1 = 0d0
      b%t_sync_2 = 0d0
      b%using_jdot_mb = .false.
      b%ritter_h = 0d0
      b%ritter_exponent = 0d0
      b%mdot_thin = 0d0
      b%mdot_thin0 = 0d0
      b%mdot_thick = 0d0
      b%ixtra = 0
      b%xtra = 0d0
      b%lxtra = .false.
      b%log_directory = trim(scratch_dir)//'/LOGS'
      b%photo_directory = trim(scratch_dir)//'/photos'

      b%other_rlo_mdot => null_other_rlo_mdot
      b%other_check_implicit_rlo => null_other_check_implicit_rlo
      b%other_implicit_function_to_solve => null_other_implicit_function_to_solve
      b%other_tsync => null_other_tsync
      b%other_sync_spin_to_orbit => null_other_sync_spin_to_orbit
      b%other_mdot_edd => null_other_mdot_edd
      b%other_adjust_mdots => null_other_adjust_mdots
      b%other_accreted_material_j => null_other_accreted_material_j
      b%other_jdot_mb => null_other_jdot_mb
      b%other_jdot_gr => null_other_jdot_gr
      b%other_jdot_ml => null_other_jdot_ml
      b%other_extra_jdot => null_other_extra_jdot
      b%other_jdot_ls => null_other_jdot_ls
      b%other_jdot_missing_wind => null_other_jdot_missing_wind
      b%other_binary_wind_transfer => null_other_binary_wind_transfer
      b%other_edot_tidal => null_other_edot_tidal
      b%other_edot_enhance => null_other_edot_enhance
      b%other_extra_edot => null_other_extra_edot
      b%other_e2 => null_other_e2
      b%other_tidal_deformation_switch_function => null_other_tidal_deformation_switch_function
      b%other_CE_init => null_other_CE_init
      b%other_CE_rlo_mdot => null_other_CE_rlo_mdot
      b%other_CE_binary_evolve_step => null_other_CE_binary_evolve_step
      b%other_CE_binary_finish_step => null_other_CE_binary_finish_step
      b%extras_binary_startup => null_extras_binary_startup
      b%extras_binary_start_step => null_extras_binary_start_step
      b%extras_binary_check_model => null_extras_binary_check_model
      b%extras_binary_finish_step => null_extras_binary_finish_step
      b%extras_binary_after_evolve => null_extras_binary_after_evolve
      b%how_many_extra_binary_history_columns => null_how_many_extra_binary_history_columns
      b%data_for_extra_binary_history_columns => null_data_for_extra_binary_history_columns
      b%how_many_extra_binary_history_header_items => null_how_many_extra_binary_history_header_items
      b%data_for_extra_binary_history_header_items => null_data_for_extra_binary_history_header_items
      b%d_i_old = b%d_i
      b%a_i_old = b%a_i
      b%point_mass_i_old = b%point_mass_i
      b%ignore_rlof_flag_old = b%ignore_rlof_flag
      b%model_twins_flag_old = b%model_twins_flag
      b%CE_flag_old = b%CE_flag
      b%CE_init_old = b%CE_init
      b%other_binary_photo_write => default_other_binary_photo_write
      b%other_binary_photo_read => default_other_binary_photo_read
   end subroutine reset_binary_fixture

   subroutine ensure_anomaly_arrays(n_steps)
      integer, intent(in) :: n_steps
      integer :: saved_pm, saved_d, saved_a, saved_ids(2)
      logical :: saved_h1, saved_h2
      type(star_info), pointer :: saved_s1, saved_s2, saved_sd, saved_sa
      if (associated(b%theta_co)) deallocate(b%theta_co)
      if (associated(b%time_co)) deallocate(b%time_co)
      if (associated(b%mdot_donor_theta)) deallocate(b%mdot_donor_theta)
      if (associated(b%edot_theta)) deallocate(b%edot_theta)
      if (associated(b%e1)) deallocate(b%e1)
      if (associated(b%e2)) deallocate(b%e2)
      if (associated(b%e3)) deallocate(b%e3)
      saved_pm = b%point_mass_i; saved_d = b%d_i; saved_a = b%a_i
      saved_h1 = b%have_star_1; saved_h2 = b%have_star_2
      saved_ids = b%star_ids
      saved_s1 => b%s1; saved_s2 => b%s2; saved_sd => b%s_donor; saved_sa => b%s_accretor
      b%point_mass_i = 0; b%d_i = 1; b%a_i = 2
      b%have_star_1 = .true.; b%have_star_2 = .true.
      b%star_ids = [s1_id, s2_id]
      b%s1 => s1; b%s2 => s2; b%s_donor => s1; b%s_accretor => s2
      b%anomaly_steps = n_steps
      call binarydata_init(b, .false.)
      b%point_mass_i = saved_pm; b%d_i = saved_d; b%a_i = saved_a
      b%have_star_1 = saved_h1; b%have_star_2 = saved_h2
      b%star_ids = saved_ids
      b%s1 => saved_s1; b%s2 => saved_s2; b%s_donor => saved_sd; b%s_accretor => saved_sa
   end subroutine ensure_anomaly_arrays

   subroutine emit_pure_orbit_and_disk()
      integer :: i
      real(dp) :: q_pairs(12, 2), seps(12), rl_val, rl_pub
      real(dp) :: dm_arr(10, 6), fl2_a, fl2_b
      real(dp) :: k_v

      ! 1. binary_utils::eval_rlobe & binary_lib::binary_eval_rlobe
      q_pairs(1, :) = [1.0d0, 1.0d0] * Msun;       seps(1) = 1.0d11
      q_pairs(2, :) = [0.2d0, 1.8d0] * Msun;       seps(2) = 5.0d10
      q_pairs(3, :) = [1.8d0, 0.2d0] * Msun;       seps(3) = 5.0d10
      q_pairs(4, :) = [15.0d0, 1.4d0] * Msun;      seps(4) = 2.0d12
      q_pairs(5, :) = [1.4d0, 15.0d0] * Msun;      seps(5) = 2.0d12
      q_pairs(6, :) = [1.0d-4, 1.0d0] * Msun;      seps(6) = 1.0d11
      q_pairs(7, :) = [1.0d4, 1.0d0] * Msun;       seps(7) = 1.0d13
      q_pairs(8, :) = [0.05d0, 20.0d0] * Msun;     seps(8) = 3.0d11
      q_pairs(9, :) = [2.0d0, 1.5d0] * Msun;       seps(9) = 0.5045d0
      q_pairs(10,:) = [70.0d0, 65.0d0] * Msun;     seps(10)= 4.0d12
      q_pairs(11,:) = [1.5d0, 1.0d0] * Msun;       seps(11)= 0.0d0
      q_pairs(12,:) = [0.85d0, 0.85d0] * Msun;     seps(12)= 7.5d10

      do i = 1, 12
         rl_val = eval_rlobe(q_pairs(i, 1), q_pairs(i, 2), seps(i))
         rl_pub = binary_eval_rlobe(q_pairs(i, 1), q_pairs(i, 2), seps(i))
         call emit_f64('rlobe', idx1('c', i), 'in', 'm1', q_pairs(i, 1))
         call emit_f64('rlobe', idx1('c', i), 'in', 'm2', q_pairs(i, 2))
         call emit_f64('rlobe', idx1('c', i), 'in', 'a', seps(i))
         call emit_f64('rlobe', idx1('c', i), 'out', 'rl', rl_val)
         call emit_f64('rlobe', idx1('c', i), 'out', 'rl_pub', rl_pub)
      end do

      ! 2. binary_disk::eval_L2_mass_loss_fraction & binary_lib::binary_L2_mass_loss_fraction
      ! Inputs: [donor_mass (Msun), accretor_mass (Msun), mdot (+Msun/yr), sep (Rsun), alpha, mu]
      dm_arr(1, :)  = [1.5d0,  1.0d0, 0.0d0,  10.0d0,  0.1d0, 0.62d0]
      dm_arr(2, :)  = [1.5d0,  1.0d0, 1.0d-8, 10.0d0,  0.1d0, 0.62d0]
      dm_arr(3, :)  = [1.5d0,  1.0d0, 1.0d-4, 20.0d0,  0.1d0, 0.62d0]
      dm_arr(4, :)  = [5.0d0,  1.4d0, 1.0d-3, 30.0d0,  0.1d0, 0.62d0]
      dm_arr(5, :)  = [5.0d0,  1.4d0, 1.0d-2, 40.0d0,  0.1d0, 0.62d0]
      dm_arr(6, :)  = [10.0d0, 2.0d0, 5.0d-2, 15.0d0,  0.05d0, 1.0d0]
      dm_arr(7, :)  = [2.0d0,  1.5d0, 0.1d0,   8.0d0,  0.2d0, 1.3d0]
      dm_arr(8, :)  = [20.0d0,10.0d0, 0.5d0, 150.0d0,  0.01d0, 0.60d0]
      dm_arr(9, :)  = [1.0d0,  1.0d0, 1.0d0,   5.0d0,  0.1d0, 0.62d0]
      dm_arr(10,:)  = [8.0d0,  4.0d0, 5.0d0,  50.0d0,  0.3d0, 0.70d0]

      do i = 1, 10
         call eval_L2_mass_loss_fraction(dm_arr(i,1), dm_arr(i,2), dm_arr(i,3), &
            dm_arr(i,4), dm_arr(i,5), dm_arr(i,6), fl2_a, ierr)
         fl2_b = binary_L2_mass_loss_fraction(dm_arr(i,1), dm_arr(i,2), dm_arr(i,3), &
            dm_arr(i,4), dm_arr(i,5), dm_arr(i,6), ierr)
         call emit_f64('disk', idx1('c', i), 'in', 'm1', dm_arr(i,1))
         call emit_f64('disk', idx1('c', i), 'in', 'm2', dm_arr(i,2))
         call emit_f64('disk', idx1('c', i), 'in', 'mdot', dm_arr(i,3))
         call emit_f64('disk', idx1('c', i), 'in', 'a', dm_arr(i,4))
         call emit_f64('disk', idx1('c', i), 'in', 'alpha', dm_arr(i,5))
         call emit_f64('disk', idx1('c', i), 'in', 'mu', dm_arr(i,6))
         call emit_f64('disk', idx1('c', i), 'out', 'f_l2', fl2_a)
         call emit_f64('disk', idx1('c', i), 'out', 'f_l2_pub', fl2_b)
      end do

      ! 3. binary_disk::kap directly (other helpers covered inside eval_L2_mass_loss_fraction)
      do i = 4, 8
         k_v = kap(4.0d3, dm_arr(i,6))
         call emit_f64('disk_helpers', idx1('c', i), 'in', 't_in', 4.0d3)
         call emit_f64('disk_helpers', idx1('c', i), 'in', 'mu', dm_arr(i,6))
         call emit_f64('disk_helpers', idx1('c', i), 'out', 'kap', k_v)
      end do
   end subroutine emit_pure_orbit_and_disk

   subroutine emit_wind_and_mdot_pure()
      integer :: i, an_steps
      real(dp) :: m1_v, m2_v, r1_v, a_v, ecc_v, xfer_frac, max_xf, alpha_w, beta_w, vwind
      real(dp) :: mdot_w, enh_w, b_tout, m_acc, r_acc, x_surf, m_bh_eq, medd, eta_edd, medd_p, eta_p
      logical :: use_bh
      real(dp) :: m_don, q_k, d_r, rl_k, r_k, m_k, p_k, t_k, gam_k, mk_out

      ! 1. binary_wind::Bondi_Hoyle_wind_transfer & binary_lib::binary_eval_wind_xfer_fractions
      call populate_star_profile(s1, .true., 10.0d0, 4.0d0, 100.0d0, 1.0d-5, 1.0d-7, 1.5d4, 6.2d3, 0.62d0)
      do i = 1, 6
         m1_v = (5.0d0 + 3.0d0 * dble(i))
         m2_v = (1.4d0 + 1.5d0 * dble(mod(i, 3)))
         r1_v = (2.0d0 + dble(i))
         ecc_v = merge(0.0d0, 0.12d0 * dble(i - 2), i <= 2)
         if (ecc_v > 0.75d0) ecc_v = 0.75d0
         alpha_w = 1.5d0
         beta_w = 0.125d0 * dble(i)
         max_xf = 0.5d0
         an_steps = merge(50, 200, mod(i, 2) == 0)
         call reset_binary_fixture(.false., 2, 1, m1_v, m2_v, 30.0d0, ecc_v)
         call ensure_anomaly_arrays(an_steps)
         s1%photosphere_r = r1_v
         b%r(1) = r1_v * Rsun
         b%wind_BH_alpha_1 = alpha_w
         b%wind_BH_beta_1 = beta_w
         b%max_wind_transfer_fraction_1 = max_xf
         b%do_wind_mass_transfer_1 = .true.
         call Bondi_Hoyle_wind_transfer(b%binary_id, 1, ierr)
         xfer_frac = b%wind_xfer_fraction(1)
         b%wind_xfer_fraction(1) = 0d0
         call binary_eval_wind_xfer_fractions(b%binary_id, ierr)
         vwind = b%wind_xfer_fraction(1)
         a_v = b%separation
         call emit_f64('wind_bh', idx1('c', i), 'in', 'm_donor', b%m(1))
         call emit_f64('wind_bh', idx1('c', i), 'in', 'm_acc', b%m(2))
         call emit_f64('wind_bh', idx1('c', i), 'in', 'r_donor', b%r(1))
         call emit_f64('wind_bh', idx1('c', i), 'in', 'a', a_v)
         call emit_f64('wind_bh', idx1('c', i), 'in', 'e', ecc_v)
         call emit_f64('wind_bh', idx1('c', i), 'in', 'alpha', alpha_w)
         call emit_f64('wind_bh', idx1('c', i), 'in', 'beta', beta_w)
         call emit_f64('wind_bh', idx1('c', i), 'in', 'max_xfer', max_xf)
         call emit_i64('wind_bh', idx1('c', i), 'in', 'anomaly_steps', an_steps)
         call emit_f64('wind_bh', idx1('c', i), 'out', 'xfer_frac', xfer_frac)
         call emit_f64('wind_bh', idx1('c', i), 'out', 'xfer_frac_pub', vwind)
      end do

      ! 2. binary_wind::Tout_enhance_wind
      call populate_star_profile(s1, .true., 1.5d0, 4.0d0, 10.0d0, 1.0d-5, 1.0d-7, 1.5d4, 6.2d3, 0.62d0)
      do i = 1, 6
         r1_v = merge(4.0d0, 6.5d0, mod(i, 2) == 1)
         ecc_v = merge(0.0d0, 0.35d0, i <= 3)
         mdot_w = -1.0d-8 * Msun / secyer
         b_tout = 1.0d4
         an_steps = 100
         s1%photosphere_r = r1_v
         call reset_binary_fixture(.false., 2, 1, 1.5d0, 1.0d0, 5.0d0, ecc_v)
         s1%photosphere_r = r1_v
         b%r(1) = r1_v * Rsun
         b%do_enhance_wind_1 = .true.
         b%tout_B_wind_1 = b_tout
         b%anomaly_steps = an_steps
         call ensure_anomaly_arrays(an_steps)
         s1%mstar_dot = mdot_w
         call Tout_enhance_wind(b, s1)
         enh_w = s1%mstar_dot
         call emit_f64('wind_tout', idx1('c', i), 'in', 'm1', b%m(1))
         call emit_f64('wind_tout', idx1('c', i), 'in', 'r1', b%r(1))
         call emit_f64('wind_tout', idx1('c', i), 'in', 'rl1', b%rl(1))
         call emit_f64('wind_tout', idx1('c', i), 'in', 'e', ecc_v)
         call emit_f64('wind_tout', idx1('c', i), 'in', 'mdot_wind', mdot_w)
         call emit_f64('wind_tout', idx1('c', i), 'in', 'b_tout', b_tout)
         call emit_i64('wind_tout', idx1('c', i), 'in', 'anomaly_steps', an_steps)
         call emit_f64('wind_tout', idx1('c', i), 'out', 'mdot_out', enh_w)
      end do

      ! 3. binary_mdot::eval_mdot_edd & binary_lib::binary_eval_mdot_edd
      call populate_star_profile(s1, .true., 1.5d0, 2.0d0, 4.0d0, 1.0d-5, 1.0d-7, 1.5d4, 6.2d3, 0.62d0)
      do i = 1, 6
         m_acc = (1.4d0 + 2.5d0 * dble(i - 1)) * Msun
         r_acc = merge(1.0d6, 0.01d0 * Rsun, i <= 2)
         x_surf = merge(0.70d0, 0.0d0, mod(i, 2) == 1)
         use_bh = (i >= 3)
         select case (i)
         case (3)
            m_bh_eq = m_acc
         case (4)
            m_bh_eq = 0.85d0 * m_acc
         case (5)
            m_bh_eq = 0.55d0 * m_acc
         case default
            m_bh_eq = 0.99d0 * m_acc
         end select
         call reset_binary_fixture(.false., 2, 1, 1.5d0, m_acc/Msun, 1.0d0, 0.0d0)
         b%use_radiation_corrected_transfer_rate = use_bh
         b%use_es_opacity_for_mdot_edd = .true.
         b%eq_initial_bh_mass = m_bh_eq
         s1%surface_h1 = x_surf
         s1%xa(s1%net_iso(ih1), 1) = x_surf
         b%mdot_edd = 0d0; b%mdot_edd_eta = 0d0
         call eval_mdot_edd(b%binary_id, medd, eta_edd, ierr)
         call binary_eval_mdot_edd(b%binary_id, medd_p, eta_p, ierr)
         call emit_f64('mdot_edd', idx1('c', i), 'in', 'm_acc', m_acc)
         call emit_f64('mdot_edd', idx1('c', i), 'in', 'r_acc', r_acc)
         call emit_f64('mdot_edd', idx1('c', i), 'in', 'x_surf', x_surf)
         call emit_bool('mdot_edd', idx1('c', i), 'in', 'use_bh', use_bh)
         call emit_f64('mdot_edd', idx1('c', i), 'in', 'm_bh_eq', m_bh_eq)
         call emit_f64('mdot_edd', idx1('c', i), 'out', 'mdot_edd', medd)
         call emit_f64('mdot_edd', idx1('c', i), 'out', 'eta', eta_edd)
         call emit_f64('mdot_edd', idx1('c', i), 'out', 'mdot_edd_pub', medd_p)
         call emit_f64('mdot_edd', idx1('c', i), 'out', 'eta_pub', eta_p)
      end do

      ! 4. binary_mdot::eval_accreted_material_j & binary_lib::binary_eval_accreted_material_j
      call populate_star_profile(s2, .false., 1.2d0, 0.25d0, 3.0d0, 8.0d-6, 1.5d-7, 1.8d4, 8.5d3, 0.62d0)
      do i = 1, 6
         m_don = 2.0d0
         m_acc = (0.5d0 + 0.8d0 * dble(i - 1))
         r_acc = merge(0.01d0, 0.25d0, mod(i, 2) == 1)
         s2%photosphere_r = r_acc
         call reset_binary_fixture(.true., 0, 1, m_don, m_acc, 0.5d0 + 0.3d0*dble(i), 0.0d0)
         b%r(2) = r_acc * Rsun
         b%do_j_accretion = .true.
         b%mtransfer_rate = -1.0d17
         b%accretion_mode = 0
         b%acc_am_div_kep_am = 0d0
         call eval_accreted_material_j(b%binary_id, ierr)
         call emit_f64('accreted_j', idx1('c', i), 'in', 'm_donor', b%m(1))
         call emit_f64('accreted_j', idx1('c', i), 'in', 'm_acc', b%m(2))
         call emit_f64('accreted_j', idx1('c', i), 'in', 'r_acc', b%r(2))
         call emit_f64('accreted_j', idx1('c', i), 'in', 'a', b%separation)
         call emit_i64('accreted_j', idx1('c', i), 'out', 'accretion_mode', b%accretion_mode)
         call emit_f64('accreted_j', idx1('c', i), 'out', 'acc_am_div_kep_am', b%acc_am_div_kep_am)
         b%accretion_mode = 0
         b%acc_am_div_kep_am = 0d0
         call binary_eval_accreted_material_j(b%binary_id, ierr)
         call emit_i64('accreted_j', idx1('c', i), 'out', 'accretion_mode_pub', b%accretion_mode)
         call emit_f64('accreted_j', idx1('c', i), 'out', 'acc_am_div_kep_am_pub', b%acc_am_div_kep_am)
      end do

      ! 5. binary_mdot::calculate_kolb_mdot_thick (evaluates donor photosphere indexr=1)
      call populate_star_profile(s1, .true., 1.5d0, 1.1d0, 4.0d0, 1.0d-5, 1.0d-6, 1.0d11, 1.0d4, 0.62d0)
      do i = 1, 6
         m_k = 1.5d0 + 0.3d0 * dble(i - 1)
         call reset_binary_fixture(.false., 2, 1, m_k, 1.0d0, 0.55d0, 0.0d0)
         b%r(1) = b%rl(1) * (1.0d0 + 0.002d0 * dble(i))
         s1%r(1) = b%r(1)
         s1%photosphere_r = b%r(1) / Rsun
         mk_out = calculate_kolb_mdot_thick(b, 1, b%rl(1))
         call emit_f64('kolb_thick', idx1('c', i), 'in', 'm_donor', b%m(1))
         call emit_f64('kolb_thick', idx1('c', i), 'in', 'm_acc', b%m(2))
         call emit_f64('kolb_thick', idx1('c', i), 'in', 'rl', b%rl(1))
         call emit_f64('kolb_thick', idx1('c', i), 'in', 'r_donor', b%r(1))
         call emit_f64('kolb_thick', idx1('c', i), 'out', 'mdot_thick', mk_out)
      end do
   end subroutine emit_wind_and_mdot_pure

   subroutine emit_tides_pure()
      integer :: i
      real(dp) :: es(6), e, kt, qr, rp, a, porb, om, ftid, ed_hut, tsync_val
      character(len=strlen) :: stype_full

      es = [0.0d0, 1.0d-6, 0.15d0, 0.45d0, 0.75d0, 0.92d0]
      do i = 1, 6
         e = es(i)
         call emit_f64('tides_f', idx1('c', i), 'in', 'e', e)
         call emit_f64('tides_f', idx1('c', i), 'out', 'f2', f2(e))
         call emit_f64('tides_f', idx1('c', i), 'out', 'f3', f3(e))
         call emit_f64('tides_f', idx1('c', i), 'out', 'f4', f4(e))
         call emit_f64('tides_f', idx1('c', i), 'out', 'f5', f5(e))
      end do

      call populate_star_profile(s1, .true., 1.2d0, 1.5d0, 2.0d0, 1.0d-5, 1.0d-7, 1.0d4, 5.5d3, 0.62d0)
      do i = 1, 6
         e = es(i)
         call reset_binary_fixture(.false., 2, 1, 1.5d0, 1.0d0, 2.5d0, e)
         b%circ_type_1 = 'Hut_conv'
         b%Ftid_1 = 1.5d0
         b%tidal_reduction = 1.0d0
         b%do_tidal_circ = .true.
         ed_hut = edot_tidal_Hut(b, s1, .true., ierr)
         call emit_f64('edot_hut', idx1('c', i), 'in', 'e', e)
         call emit_f64('edot_hut', idx1('c', i), 'in', 'a', b%separation)
         call emit_f64('edot_hut', idx1('c', i), 'in', 'period', b%period)
         call emit_f64('edot_hut', idx1('c', i), 'in', 'omega', s1%omega_avg_surf)
         call emit_f64('edot_hut', idx1('c', i), 'out', 'edot', ed_hut)
      end do

      ! binary_tides::get_tsync & binary_lib::binary_compute_k_div_T (with synthetic star)
      do i = 1, 4
         select case (i)
         case (1)
            stype_full = 'Orb_period'
            ftid = 1.2d0
         case (2)
            stype_full = 'Hut_rad'
            ftid = 1.2d0
         case (3)
            stype_full = 'Hut_conv'
            ftid = 1.2d0
         case default
            stype_full = 'Hut_conv'
            ftid = 2.5d0
         end select
         call reset_binary_fixture(.false., 2, 1, 1.2d0, 1.0d0, 1.5d0, 0.25d0)
         b%sync_type_1 = stype_full
         b%Ftid_1 = ftid
         kt = binary_compute_k_div_T(b%binary_id, .true., .true., ierr)
         call get_tsync(s1%id, stype_full, b%Ftid_1, &
            b%m(2)/b%m(1), b%m(1), b%r(1), b%separation, tsync_val, ierr)
         call emit_str('tides_tsync', idx1('c', i), 'in', 'sync_type', trim(stype_full))
         call emit_f64('tides_tsync', idx1('c', i), 'in', 'ftid', ftid)
         call emit_f64('tides_tsync', idx1('c', i), 'out', 'k_div_t', kt)
         call emit_f64('tides_tsync', idx1('c', i), 'out', 'tsync', tsync_val)
      end do
   end subroutine emit_tides_pure

   subroutine emit_roche_deformation()
      integer :: i
      real(dp) :: lqs(8), ars(8), lq, ar_v, fp, ft, irot, psi
      real(dp) :: sw_res, f_lim, f_w, f_in, r_pol, r_eq
      type(auto_diff_real_star_order1) :: fp_ad, ft_ad, irot_ad
      logical :: use_def

      lqs = [-3.0d0, -1.5d0, -0.5d0, 0.0d0, 0.5d0, 1.5d0, 2.5d0, 2.80d0]
      ars = [0.05d0, 0.15d0, 0.35d0, 0.55d0, 0.70d0, 0.85d0, 0.92d0, 0.95d0]

      do i = 1, 8
         lq = lqs(i)
         ar_v = ars(i)
         fp = eval_fp(lq, ar_v, ierr)
         call emit_f64('roche_eval', idx1('c', i), 'in', 'lq', lq)
         call emit_f64('roche_eval', idx1('c', i), 'in', 'ar', ar_v)
         call emit_f64('roche_eval', idx1('c', i), 'out', 'fp', fp)
         ft = eval_ft(lq, ar_v, ierr)
         call emit_f64('roche_eval', idx1('c', i), 'out', 'ft', ft)
         irot = eval_irot(lq, ar_v, ierr)
         call emit_f64('roche_eval', idx1('c', i), 'out', 'irot', irot)
         ierr = 0
         psi = eval_psi(lq, ar_v, ierr)
         if (ierr == 0) then
            call emit_f64('roche_eval', idx1('c', i), 'out', 'psi', psi)
         end if
      end do

      do i = 1, 6
         use_def = (i /= 6)
         f_in = 0.05d0 + 0.12d0 * dble(i - 1)
         f_lim = 0.35d0
         f_w = 0.15d0
         call reset_binary_fixture(.false., 2, 1, 1.5d0, 1.0d0, 1.2d0, 0.0d0)
         b%use_tidal_deformation = use_def
         b%f_sync_switch_from_rot_defor = 0.25d0
         b%f_sync_switch_lim = f_lim
         b%f_sync_switch_width = f_w
         call synchronicity(s1%id, 1, f_in, sw_res, ierr)
         call emit_bool('roche_sync', idx1('c', i), 'in', 'use_def', use_def)
         call emit_f64('roche_sync', idx1('c', i), 'in', 'f', f_in)
         call emit_f64('roche_sync', idx1('c', i), 'in', 'f_lim', f_lim)
         call emit_f64('roche_sync', idx1('c', i), 'in', 'f_width', f_w)
         call emit_f64('roche_sync', idx1('c', i), 'out', 'switch', sw_res)
      end do

      ! roche_fp_ft & roche_irot on rotating star in binary
      call populate_star_profile(s1, .false., 2.0d0, 1.8d0, 15.0d0, 2.0d-5, 1.0d-7, 2.0d4, 9.0d3, 0.62d0)
      call reset_binary_fixture(.false., 2, 1, 2.0d0, 1.4d0, 1.5d0, 0.0d0)
      b%use_tidal_deformation = .true.
      b%f_sync_switch_from_rot_defor = 0.25d0
      b%f_sync_switch_lim = 0.25d0
      b%f_sync_switch_width = 0.10d0
      do i = 1, NZ_SYNTH
         call roche_fp_ft(s1%id, s1%r(i), fp_ad, ft_ad, r_pol, r_eq, .false., ierr)
         call roche_irot(s1%id, s1%r(i), irot_ad)
         call emit_f64('roche_star', idx1('k', i), 'in', 'r', s1%r(i))
         call emit_f64('roche_star', idx1('k', i), 'in', 'omega', s1%omega(i))
         call emit_f64('roche_star', idx1('k', i), 'out', 'fp', fp_ad%val)
         call emit_f64('roche_star', idx1('k', i), 'out', 'ft', ft_ad%val)
         call emit_f64('roche_star', idx1('k', i), 'out', 'irot', irot_ad%val)
      end do
   end subroutine emit_roche_deformation

   subroutine emit_star_profile_defs()
      integer :: k
      ! Emit canonical synthetic profiles prof_conv (s1) & prof_rad (s2) so Rust matches 1:1
      call populate_star_profile(s1, .true.,  1.5d0, 2.1d0, 4.0d0,  1.2d-5, 2.0d-7, 1.5d4, 6.2d3, 0.62d0)
      call populate_star_profile(s2, .false., 1.2d0, 1.3d0, 3.0d0,  8.0d-6, 1.5d-7, 1.8d4, 8.5d3, 0.62d0)
      do k = 1, NZ_SYNTH
         call emit_f64('profile_conv', idx1('k', k), 'meta', 'm', s1%m(k))
         call emit_f64('profile_conv', idx1('k', k), 'meta', 'dm', s1%dm(k))
         call emit_f64('profile_conv', idx1('k', k), 'meta', 'dm_bar', s1%dm_bar(k))
         call emit_f64('profile_conv', idx1('k', k), 'meta', 'r', s1%r(k))
         call emit_f64('profile_conv', idx1('k', k), 'meta', 'rho', s1%rho(k))
         call emit_f64('profile_conv', idx1('k', k), 'meta', 't', s1%T(k))
         call emit_f64('profile_conv', idx1('k', k), 'meta', 'peos', s1%Peos(k))
         call emit_f64('profile_conv', idx1('k', k), 'meta', 'mu', s1%mu(k))
         call emit_f64('profile_conv', idx1('k', k), 'meta', 'gamma1', s1%gamma1(k))
         call emit_f64('profile_conv', idx1('k', k), 'meta', 'gradr', s1%gradr(k))
         call emit_f64('profile_conv', idx1('k', k), 'meta', 'grada', s1%grada(k))
         call emit_i64('profile_conv', idx1('k', k), 'meta', 'mixing_type', s1%mixing_type(k))
         call emit_f64('profile_conv', idx1('k', k), 'meta', 'omega', s1%omega(k))
         call emit_f64('profile_conv', idx1('k', k), 'meta', 'i_rot', s1%i_rot(k)%val)
         call emit_f64('profile_conv', idx1('k', k), 'meta', 'j_rot', s1%j_rot(k))
         call emit_f64('profile_conv', idx1('k', k), 'meta', 'l', s1%L(k))
         call emit_f64('profile_conv', idx1('k', k), 'meta', 'cp', s1%cp(k))
         call emit_f64('profile_conv', idx1('k', k), 'meta', 'energy', s1%energy(k))
         call emit_f64('profile_conv', idx1('k', k), 'meta', 'entropy', s1%entropy(k))
         call emit_f64('profile_conv', idx1('k', k), 'meta', 'opacity', s1%opacity(k))
      end do
      do k = 1, NZ_SYNTH
         call emit_f64('profile_rad', idx1('k', k), 'meta', 'm', s2%m(k))
         call emit_f64('profile_rad', idx1('k', k), 'meta', 'dm', s2%dm(k))
         call emit_f64('profile_rad', idx1('k', k), 'meta', 'dm_bar', s2%dm_bar(k))
         call emit_f64('profile_rad', idx1('k', k), 'meta', 'r', s2%r(k))
         call emit_f64('profile_rad', idx1('k', k), 'meta', 'rho', s2%rho(k))
         call emit_f64('profile_rad', idx1('k', k), 'meta', 't', s2%T(k))
         call emit_f64('profile_rad', idx1('k', k), 'meta', 'peos', s2%Peos(k))
         call emit_f64('profile_rad', idx1('k', k), 'meta', 'mu', s2%mu(k))
         call emit_f64('profile_rad', idx1('k', k), 'meta', 'gamma1', s2%gamma1(k))
         call emit_f64('profile_rad', idx1('k', k), 'meta', 'gradr', s2%gradr(k))
         call emit_f64('profile_rad', idx1('k', k), 'meta', 'grada', s2%grada(k))
         call emit_i64('profile_rad', idx1('k', k), 'meta', 'mixing_type', s2%mixing_type(k))
         call emit_f64('profile_rad', idx1('k', k), 'meta', 'omega', s2%omega(k))
         call emit_f64('profile_rad', idx1('k', k), 'meta', 'i_rot', s2%i_rot(k)%val)
         call emit_f64('profile_rad', idx1('k', k), 'meta', 'j_rot', s2%j_rot(k))
         call emit_f64('profile_rad', idx1('k', k), 'meta', 'l', s2%L(k))
         call emit_f64('profile_rad', idx1('k', k), 'meta', 'cp', s2%cp(k))
         call emit_f64('profile_rad', idx1('k', k), 'meta', 'energy', s2%energy(k))
         call emit_f64('profile_rad', idx1('k', k), 'meta', 'entropy', s2%entropy(k))
         call emit_f64('profile_rad', idx1('k', k), 'meta', 'opacity', s2%opacity(k))
      end do
   end subroutine emit_star_profile_defs

   subroutine emit_mdot_stateful()
      integer :: i, ret_code
      real(dp) :: md_out, new_mdot_in
      character(len=32) :: schemes(4)

      call populate_star_profile(s1, .true.,  1.5d0, 2.1d0, 4.0d0,  1.2d-5, 2.0d-7, 1.5d4, 6.2d3, 0.62d0)
      call populate_star_profile(s2, .false., 1.2d0, 1.3d0, 3.0d0,  8.0d-6, 1.5d-7, 1.8d4, 8.5d3, 0.62d0)

      ! 1. get_info_for_ritter & get_info_for_ritter_eccentric (near-RLOF finite rate)
      call reset_binary_fixture(.false., 2, 1, 1.5d0, 1.0d0, 0.90d0, 0.0d0)
      b%r(1) = b%rl(1) * 1.00005d0
      s1%r(1) = b%r(1)
      s1%photosphere_r = b%r(1) / Rsun
      b%rl_relative_gap(1) = (b%r(1) - b%rl(1)) / b%rl(1)
      call get_info_for_ritter(b)
      md_out = b%mdot_thin
      call emit_f64('mdot_schemes', 'ritter_circ', 'in', 'r1', b%r(1))
      call emit_f64('mdot_schemes', 'ritter_circ', 'in', 'rl1', b%rl(1))
      call emit_f64('mdot_schemes', 'ritter_circ', 'in', 'a', b%separation)
      call emit_f64('mdot_schemes', 'ritter_circ', 'out', 'mdot', md_out)
      call emit_f64('mdot_schemes', 'ritter_circ', 'out', 'ritter_h', b%ritter_h)

      call reset_binary_fixture(.false., 2, 1, 1.5d0, 1.0d0, 1.25d0, 0.25d0)
      b%r(1) = b%rl(1) * (1.0d0 - b%eccentricity) * 1.00005d0
      s1%r(1) = b%r(1)
      s1%photosphere_r = b%r(1) / Rsun
      b%rl_relative_gap(1) = (b%r(1) - b%rl(1) * (1.0d0 - b%eccentricity)) / (b%rl(1) * (1.0d0 - b%eccentricity))
      b%anomaly_steps = 100
      call ensure_anomaly_arrays(100)
      call get_info_for_ritter_eccentric(b)
      md_out = b%mdot_thin
      call emit_f64('mdot_schemes', 'ritter_ecc', 'in', 'r1', b%r(1))
      call emit_f64('mdot_schemes', 'ritter_ecc', 'in', 'rl1', b%rl(1))
      call emit_f64('mdot_schemes', 'ritter_ecc', 'in', 'a', b%separation)
      call emit_f64('mdot_schemes', 'ritter_ecc', 'out', 'mdot', md_out)

      ! 2. get_info_for_kolb & get_info_for_kolb_eccentric (overflowing donor r > rl)
      call populate_star_profile(s1, .true., 1.5d0, 2.1d0, 4.0d0, 1.2d-5, 2.0d-7, 1.5d4, 6.2d3, 0.62d0)
      call reset_binary_fixture(.false., 2, 1, 1.5d0, 1.0d0, 0.45d0, 0.0d0)
      call get_info_for_kolb(b)
      md_out = b%mdot_thick
      call emit_f64('mdot_schemes', 'kolb_circ', 'in', 'rl1', b%rl(1))
      call emit_f64('mdot_schemes', 'kolb_circ', 'in', 'a', b%separation)
      call emit_f64('mdot_schemes', 'kolb_circ', 'out', 'mdot', md_out)

      call reset_binary_fixture(.false., 2, 1, 1.5d0, 1.0d0, 0.70d0, 0.30d0)
      b%anomaly_steps = 100
      call ensure_anomaly_arrays(100)
      call get_info_for_kolb_eccentric(b)
      md_out = b%mdot_thick
      call emit_f64('mdot_schemes', 'kolb_ecc', 'in', 'rl1', b%rl(1))
      call emit_f64('mdot_schemes', 'kolb_ecc', 'in', 'a', b%separation)
      call emit_f64('mdot_schemes', 'kolb_ecc', 'out', 'mdot', md_out)

      ! 3. get_info_for_arras (near-RLOF finite rate)
      call reset_binary_fixture(.false., 2, 1, 1.5d0, 1.0d0, 0.90d0, 0.0d0)
      b%r(1) = b%rl(1) * 1.00005d0
      s1%r(1) = b%r(1)
      s1%photosphere_r = b%r(1) / Rsun
      b%rl_relative_gap(1) = (b%r(1) - b%rl(1)) / b%rl(1)
      call get_info_for_arras(b)
      md_out = b%mdot_thin
      call emit_f64('mdot_schemes', 'arras_circ', 'in', 'r1', b%r(1))
      call emit_f64('mdot_schemes', 'arras_circ', 'in', 'rl1', b%rl(1))
      call emit_f64('mdot_schemes', 'arras_circ', 'in', 'a', b%separation)
      call emit_f64('mdot_schemes', 'arras_circ', 'out', 'mdot', md_out)

      ! 4. rlo_mdot across schemes & adjust_mdots & set_accretion_composition
      call populate_star_profile(s1, .true., 1.5d0, 2.1d0, 4.0d0, 1.2d-5, 2.0d-7, 1.5d4, 6.2d3, 0.62d0)
      schemes = ['Ritter ', 'Kolb   ', 'Arras  ', 'contact']
      do i = 1, 4
         call reset_binary_fixture(i == 4, merge(0, 2, i == 4), 1, 1.5d0, 1.2d0, 0.90d0, 0.0d0)
         b%r(1) = b%rl(1) * merge(1.00005d0, 1.005d0, i /= 2)
         s1%r(1) = b%r(1)
         s1%photosphere_r = b%r(1) / Rsun
         b%rl_relative_gap(1) = (b%r(1) - b%rl(1)) / b%rl(1)
         b%mdot_scheme = trim(schemes(i))
         b%use_radiation_corrected_transfer_rate = (i == 2)
         b%limit_retention_by_mdot_edd = (i <= 2)
         b%mass_transfer_alpha = 0.1d0
         b%mass_transfer_beta = 0.2d0
         b%mass_transfer_delta = 0.05d0
         b%mass_transfer_gamma = 1.5d0
         b%do_wind_mass_transfer_1 = .true.
         s1%mstar_dot = -1.0d-9 * Msun / secyer
         call rlo_mdot(b%binary_id, md_out, ierr)
         b%mtransfer_rate = md_out
         call adjust_mdots(b)
         call emit_str('rlo_adjust', trim(schemes(i)), 'in', 'scheme', trim(schemes(i)))
         call emit_f64('rlo_adjust', trim(schemes(i)), 'in', 'r1', b%r(1))
         call emit_f64('rlo_adjust', trim(schemes(i)), 'out', 'rlo_mdot', md_out)
         call emit_f64('rlo_adjust', trim(schemes(i)), 'out', 'donor_mdot', s1%mstar_dot)
         call emit_f64('rlo_adjust', trim(schemes(i)), 'out', 'acc_mdot', merge(s2%mstar_dot, b%component_mdot(2), i == 4))
         call emit_f64('rlo_adjust', trim(schemes(i)), 'out', 'sys_tr_1', b%mdot_system_transfer(1))
         call emit_f64('rlo_adjust', trim(schemes(i)), 'out', 'sys_tr_2', b%mdot_system_transfer(2))
         call emit_f64('rlo_adjust', trim(schemes(i)), 'out', 'sys_cct', b%mdot_system_cct)
         call emit_f64('rlo_adjust', trim(schemes(i)), 'out', 'mdot_edd', b%mdot_edd)
         call emit_f64('rlo_adjust', trim(schemes(i)), 'out', 'acc_lum', b%accretion_luminosity)
      end do

      ! 5. set_accretion_composition (donor transfers to accretor s2)
      call populate_star_profile(s1, .true., 1.5d0, 2.1d0, 4.0d0, 1.2d-5, 2.0d-7, 1.5d4, 6.2d3, 0.62d0)
      call reset_binary_fixture(.true., 0, 1, 1.5d0, 1.2d0, 0.50d0, 0.0d0)
      b%mtransfer_rate = -1.0d-7 * Msun / secyer
      b%mdot_wind_transfer(1) = 0d0
      call set_accretion_composition(b, b%a_i)
      call emit_i64('accretion_comp', 'c1', 'out', 'num_species', s2%num_accretion_species)
      call emit_f64('accretion_comp', 'c1', 'out', 'xa_1', s2%accretion_species_xa(1))
      call emit_f64('accretion_comp', 'c1', 'out', 'xa_2', s2%accretion_species_xa(2))

      ! 6. check_implicit_rlo & pick_mdot_for_implicit_rlo (roche_lobe & contact solver_type)
      call reset_binary_fixture(.false., 2, 1, 1.5d0, 1.0d0, 0.45d0, 0.0d0)
      b%mdot_scheme = 'roche_lobe'
      b%solver_type = 'both'
      b%max_tries_to_achieve = 20
      b%implicit_scheme_tolerance = 1.0d-4
      b%implicit_scheme_tiny_factor = 1.0d-6
      b%max_implicit_abs_mdot = 1.0d-1
      b%roche_min_mdot = 1.0d-16
      b%num_tries = 1
      b%mtransfer_rate = -1.0d-9 * Msun / secyer
      new_mdot_in = b%mtransfer_rate
      ret_code = check_implicit_rlo(b%binary_id, new_mdot_in)
      call emit_i64('implicit_rlo', 'roche_try1', 'in', 'ret', ret_code)
      call emit_f64('implicit_rlo', 'roche_try1', 'out', 'new_mdot', new_mdot_in)
      call emit_bool('implicit_rlo', 'roche_try1', 'out', 'have_lo', b%have_mdot_lo)
      call emit_bool('implicit_rlo', 'roche_try1', 'out', 'have_hi', b%have_mdot_hi)

      ! Drive bracketed step directly via pick_mdot_for_implicit_rlo
      b%mdot_lo = -1.0d-10 * Msun / secyer
      b%mdot_hi = -1.0d-6 * Msun / secyer
      b%implicit_function_lo = 1.0d-3
      b%implicit_function_hi = -2.0d-3
      b%have_mdot_lo = .true.
      b%have_mdot_hi = .true.
      b%mtransfer_rate = -2.0d-7 * Msun / secyer
      b%num_tries = 3
      md_out = pick_mdot_for_implicit_rlo(b, -2.5d-4, b%mtransfer_rate, .false., ierr)
      call emit_f64('implicit_rlo', 'pick_quad', 'out', 'next_mdot', md_out)
   end subroutine emit_mdot_stateful

   subroutine emit_jdot_edot_tides_wind_stateful()
      integer :: i, k, st
      real(dp) :: ed_inh, ed_tot, j_tot, qconv_e
      logical :: mb_cond

      call populate_star_profile(s1, .true.,  1.5d0, 2.1d0, 4.0d0,  1.2d-5, 2.0d-7, 1.5d4, 6.2d3, 0.62d0)
      call populate_star_profile(s2, .false., 1.2d0, 1.3d0, 3.0d0,  8.0d-6, 1.5d-7, 1.8d4, 8.5d3, 0.62d0)

      ! 1. binary_wind::eval_wind_xfer_fractions (stateful on binary_id)
      do i = 1, 2
         call reset_binary_fixture(.true., 0, 1, 1.5d0, 1.2d0, 2.5d0, merge(0.0d0, 0.35d0, i == 1))
         b%do_wind_mass_transfer_1 = .true.
         b%do_wind_mass_transfer_2 = .true.
         b%anomaly_steps = 50
         call eval_wind_xfer_fractions(b%binary_id, ierr)
         call emit_f64('wind_xfer', idx1('c', i), 'out', 'xf_1', b%wind_xfer_fraction(1))
         call emit_f64('wind_xfer', idx1('c', i), 'out', 'xf_2', b%wind_xfer_fraction(2))
      end do

      ! 2. binary_tides::sync_spin_orbit_torque & sync_spin_to_orbit
      do i = 1, 2
         call populate_star_profile(s1, .true., 1.5d0, 2.1d0, 4.0d0, 1.2d-5, 2.0d-7, 1.5d4, 6.2d3, 0.62d0)
         call reset_binary_fixture(.false., 2, 1, 1.5d0, 1.0d0, 1.2d0, 0.15d0)
         b%do_tidal_sync = .true.
         b%sync_type_1 = merge('Hut_conv', 'Hut_rad ', i == 1)
         b%sync_mode_1 = 'Uniform'
         b%Ftid_1 = 1.0d0
         b%tidal_reduction = 1.0d0
         call sync_spin_orbit_torque(s1%id, ierr)
         do k = 1, NZ_SYNTH
            call emit_f64('tides_torque', idx1('m', i), 'out', idx1('ex_jdot_', k), s1%extra_jdot(k))
            call emit_f64('tides_torque', idx1('m', i), 'out', idx1('ex_omdot_', k), s1%extra_omegadot(k))
         end do
         call emit_f64('tides_torque', idx1('m', i), 'out', 't_sync_1', b%t_sync_1)
      end do

      ! 3. binary_edot::edot_enhancement_Isotropic, edot_tidal, get_edot
      call populate_star_profile(s1, .true., 1.5d0, 2.1d0, 4.0d0, 1.2d-5, 2.0d-7, 1.5d4, 6.2d3, 0.62d0)
      do i = 1, 2
         call reset_binary_fixture(.false., 2, 1, 1.5d0, 1.0d0, 1.28d0, 0.25d0)
         b%do_tidal_circ = .true.
         b%circ_type_1 = 'Hut_conv'
         b%use_eccentricity_enhancement = .true.
         b%mdot_scheme = merge('Ritter', 'Kolb  ', i == 1)
         b%anomaly_steps = 100
         b%Ftid_1 = 1.5d0
         b%tidal_reduction = 1.0d0
         call ensure_anomaly_arrays(100)
         call get_info_for_ritter_eccentric(b)
         if (i == 2) call get_info_for_kolb_eccentric(b)
         call edot_enhancement_Isotropic(b%binary_id, ierr)
         ed_inh = b%edot_enhance
         call edot_tidal(b%binary_id, ierr)
         st = get_edot(b)
         ed_tot = b%edot
         call emit_f64('edot_get', idx1('c', i), 'out', 'edot_enh_fn', ed_inh)
         call emit_f64('edot_get', idx1('c', i), 'out', 'edot_tidal', b%edot_tidal)
         call emit_f64('edot_get', idx1('c', i), 'out', 'edot_enhance', b%edot_enhance)
         call emit_f64('edot_get', idx1('c', i), 'out', 'edot_total', ed_tot)
      end do

      ! 4. binary_jdot: all 7 routines
      call populate_star_profile(s1, .true.,  1.5d0, 2.1d0, 4.0d0, 1.2d-5, 2.0d-7, 1.5d4, 6.2d3, 0.62d0)
      call populate_star_profile(s2, .false., 1.2d0, 1.3d0, 3.0d0, 8.0d-6, 1.5d-7, 1.8d4, 8.5d3, 0.62d0)
      call reset_binary_fixture(.true., 0, 1, 1.5d0, 1.2d0, 1.5d0, 0.25d0)
      b%do_jdot_gr = .true.
      b%do_jdot_ml = .true.
      b%do_jdot_ls = .true.
      b%do_jdot_missing_wind = .true.
      b%do_jdot_mb = .true.
      b%mdot_system_transfer = [-1.0d17, -5.0d16]
      b%mdot_system_wind = [-2.0d16, -1.0d16]
      b%mdot_system_cct = -3.0d16
      b%mass_transfer_gamma = 1.5d0
      b%wind_xfer_fraction = [0.2d0, 0.1d0]
      s1%angular_momentum_removed = 1.0d45
      s2%angular_momentum_removed = 5.0d44
      qconv_e = 0d0
      call check_jdot_mb_conditions(b, b%s_donor, mb_cond, qconv_e)
      call default_jdot_gr(b%binary_id, ierr)
      call default_jdot_ml(b%binary_id, ierr)
      call default_jdot_ls(b%binary_id, ierr)
      call default_jdot_missing_wind(b%binary_id, ierr)
      call default_jdot_mb(b%binary_id, ierr)
      j_tot = get_jdot(b)
      b%jdot = j_tot
      call emit_bool('jdot', 'c1', 'out', 'mb_cond', mb_cond)
      call emit_f64('jdot', 'c1', 'out', 'jdot_gr', b%jdot_gr)
      call emit_f64('jdot', 'c1', 'out', 'jdot_ml', b%jdot_ml)
      call emit_f64('jdot', 'c1', 'out', 'jdot_ls', b%jdot_ls)
      call emit_f64('jdot', 'c1', 'out', 'jdot_mw', b%jdot_missing_wind)
      call emit_f64('jdot', 'c1', 'out', 'jdot_mb', b%jdot_mb)
      call emit_f64('jdot', 'c1', 'out', 'jdot_tot', j_tot)
   end subroutine emit_jdot_edot_tides_wind_stateful

   subroutine emit_ce_irradiation_timestep()
      integer :: ce_res, ts_res
      real(dp) :: ce_md

      call populate_star_profile(s1, .true., 1.5d0, 2.1d0, 4.0d0, 1.2d-5, 2.0d-7, 1.5d4, 6.2d3, 0.62d0)

      ! 1. binary_ce: CE_init, CE_rlo_mdot, CE_binary_evolve_step, CE_binary_finish_step
      call reset_binary_fixture(.false., 2, 1, 1.5d0, 1.0d0, 0.45d0, 0.0d0)
      b%CE_alpha = 1.0d0
      b%CE_alpha_th = 1.0d0
      b%CE_alpha_core = 0.0d0
      b%CE_mass_loss_rate_high = 1.0d-1
      b%CE_mass_loss_rate_low = 1.0d-4
      b%CE_fixed_lambda = -1.0d0
      b%CE_xa_diff_to_terminate = 0.05d0
      b%CE_terminate_when_core_overflows = .false.
      call CE_init(b, .false., ierr)
      call CE_rlo_mdot(b%binary_id, ce_md, ierr)
      b%mtransfer_rate = ce_md
      b%dt = 1.0d2 * secyer
      ce_res = CE_binary_evolve_step(b)
      ts_res = CE_binary_finish_step(b)
      call emit_i64('ce', 'c1', 'out', 'ce_nz', b%CE_nz)
      call emit_f64('ce', 'c1', 'out', 'ce_ebind1', b%CE_Ebind1)
      call emit_f64('ce', 'c1', 'out', 'ce_lambda1', b%CE_lambda1)
      call emit_f64('ce', 'c1', 'out', 'ce_rlo_mdot', ce_md)
      call emit_i64('ce', 'c1', 'out', 'ce_evolve_res', ce_res)
      call emit_i64('ce', 'c1', 'out', 'ce_finish_res', ts_res)
      call emit_f64('ce', 'c1', 'out', 'ce_sep_after', b%separation)

      ! 2. binary_irradiation::adjust_irradiation
      call reset_binary_fixture(.false., 2, 1, 1.5d0, 1.0d0, 0.45d0, 0.0d0)
      b%accretion_powered_irradiation = .true.
      b%col_depth_for_eps_extra = 2.0d0
      b%mtransfer_rate = -1.0d18
      b%accretion_luminosity = 5.0d34
      call adjust_irradiation(b)
      call emit_f64('irradiation', 'c1', 'out', 'irr_flux', s1%irradiation_flux)
      call emit_f64('irradiation', 'c1', 'out', 'col_depth', s1%column_depth_for_irradiation)

      ! 3. binary_timestep::binary_pick_next_timestep & set_star_timesteps
      call reset_binary_fixture(.false., 2, 1, 1.5d0, 1.0d0, 0.45d0, 0.0d0)
      b%fr = 0.05d0
      b%fr_limit = 1.0d-2
      b%fr_hard = 0.5d0
      b%fa = 0.05d0
      b%fa_hard = 0.5d0
      b%fe = 0.05d0
      b%fe_hard = 0.5d0
      b%fm = 0.05d0
      b%fm_hard = 0.5d0
      b%fj = 0.05d0
      b%fj_hard = 0.5d0
      b%fdm = 0.05d0
      b%fdm_hard = 0.5d0
      b%dt_softening_factor = 0.4d0
      b%rl_relative_gap(1) = 0.04d0
      b%rl_relative_gap_old(1) = 0.035d0
      b%separation = b%separation_old * 1.005d0
      b%dt = 1.0d4 * secyer
      s1%dt = b%dt
      s1%time_step = 1.0d4
      ts_res = binary_pick_next_timestep(b)
      call emit_i64('timestep', 'soft_fr', 'out', 'res', ts_res)
      call emit_f64('timestep', 'soft_fr', 'out', 'max_dt', b%max_timestep)
      call emit_i64('timestep', 'soft_fr', 'out', 'why', b%dt_why_reason)

      b%rl_relative_gap(1) = 0.80d0
      b%rl_relative_gap_old(1) = 0.10d0
      ts_res = binary_pick_next_timestep(b)
      call emit_i64('timestep', 'hard_fr', 'out', 'res', ts_res)

      call set_star_timesteps(b)
      call emit_f64('set_star_dt', 'c1', 'out', 's1_dt_next', s1%dt_next)
      call emit_i64('set_star_dt', 'c1', 'out', 'why_tlim', s1%why_Tlim)
   end subroutine emit_ce_irradiation_timestep

   subroutine emit_mutators_and_evolve()
      integer :: ev_res

      call populate_star_profile(s1, .true.,  1.5d0, 2.1d0, 4.0d0,  1.2d-5, 2.0d-7, 1.5d4, 6.2d3, 0.62d0)
      call populate_star_profile(s2, .false., 1.2d0, 1.3d0, 3.0d0,  8.0d-6, 1.5d-7, 1.8d4, 8.5d3, 0.62d0)

      ! 1. binary_utils + binary_lib mutators
      call reset_binary_fixture(.true., 0, 1, 1.5d0, 1.2d0, 1.0d0, 0.20d0)
      call set_period_eccentricity(b%binary_id, 2.0d0 * 86400d0, 0.25d0, ierr)
      call emit_f64('mutators', 'set_p_e', 'out', 'sep', b%separation)
      call emit_f64('mutators', 'set_p_e', 'out', 'j', b%angular_momentum_j)
      call binary_set_period_eccentricity(b%binary_id, 1.5d0 * 86400d0, 0.15d0, ierr)
      call emit_f64('mutators', 'pub_p_e', 'out', 'sep', b%separation)
      call emit_f64('mutators', 'pub_p_e', 'out', 'j', b%angular_momentum_j)

      call set_separation_eccentricity(b%binary_id, 10.0d0 * Rsun, 0.30d0, ierr)
      call emit_f64('mutators', 'set_a_e', 'out', 'period', b%period)
      call emit_f64('mutators', 'set_a_e', 'out', 'j', b%angular_momentum_j)
      call binary_set_separation_eccentricity(b%binary_id, 12.0d0 * Rsun, 0.10d0, ierr)
      call emit_f64('mutators', 'pub_a_e', 'out', 'period', b%period)

      call reset_binary_fixture(.true., 0, 1, 1.5d0, 1.2d0, 1.0d0, 0.20d0)
      call binary_set_point_mass_i(b%binary_id, 1, ierr)
      call binary_set_m1(b%binary_id, 2.2d0, ierr)
      call emit_f64('mutators', 'pub_m1', 'out', 'm1_g', b%m(1))
      call emit_f64('mutators', 'pub_m1', 'out', 'period', b%period)
      call reset_binary_fixture(.true., 0, 1, 1.5d0, 1.2d0, 1.0d0, 0.20d0)
      call binary_set_point_mass_i(b%binary_id, 2, ierr)
      call binary_set_m2(b%binary_id, 1.4d0, ierr)
      call emit_f64('mutators', 'pub_m2', 'out', 'm2_g', b%m(2))
      call emit_f64('mutators', 'pub_m2', 'out', 'period', b%period)

      call binary_set_ignore_rlof_flag(b%binary_id, .true., ierr)
      call emit_bool('mutators', 'ign_rlof', 'out', 'flag', b%ignore_rlof_flag)
      call binary_set_point_mass_i(b%binary_id, 2, ierr)
      call emit_i64('mutators', 'pm_i', 'out', 'pm_i', b%point_mass_i)
      call set_model_twins_flag(b%binary_id, .true., ierr)
      call emit_bool('mutators', 'twins', 'out', 'flag', b%model_twins_flag)

      ! 2. binary_evolve lifecycle
      call reset_binary_fixture(.true., 0, 1, 1.5d0, 1.2d0, 0.6d0, 0.1d0)
      call binarydata_init(b, .false.)
      call emit_f64('evolve', 'init', 'out', 'sep', b%separation)
      call emit_f64('evolve', 'init', 'out', 'rl1', b%rl(1))
      call emit_f64('evolve', 'init', 'out', 'rl2', b%rl(2))

      ! Test set_donor_star switching when star 2 overflows more than star 1
      b%doing_first_model_of_run = .false.
      b%warn_binary_extra = .false.
      b%keep_donor_fixed = .false.
      b%mdot_scheme = 'roche_lobe'
      b%mtransfer_rate = 0d0
      b%mdot_limit_donor_switch = 1.0d-5
      b%rl_relative_gap(1) = -0.2d0
      b%rl_relative_gap(2) =  0.05d0
      b%rl_relative_gap_old = b%rl_relative_gap
      call set_donor_star(b)
      call emit_i64('evolve', 'donor_sw', 'out', 'd_i', b%d_i)
      call emit_i64('evolve', 'donor_sw', 'out', 'a_i', b%a_i)
      call reset_binary_fixture(.true., 0, 1, 1.5d0, 1.2d0, 0.6d0, 0.1d0)
      b%mdot_scheme = 'Ritter'
      b%max_tries_to_achieve = 0

      ! Evolve, check, prepare redo/retry, set_current_to_old, finish
      ev_res = binary_prepare_to_redo(b)
      ev_res = binary_prepare_to_retry(b)
      b%dt = 1.0d4 * secyer
      b%mtransfer_rate = -1.0d17
      ev_res = binary_evolve_step(b)
      call emit_i64('evolve', 'step', 'out', 'res', ev_res)
      call emit_f64('evolve', 'step', 'out', 'sep', b%separation)
      call emit_f64('evolve', 'step', 'out', 'period', b%period)
      call emit_f64('evolve', 'step', 'out', 'ecc', b%eccentricity)
      call emit_f64('evolve', 'step', 'out', 'j', b%angular_momentum_j)
      ev_res = binary_check_model(b)
      call emit_i64('evolve', 'check', 'out', 'res', ev_res)
      ev_res = binary_finish_step(b)
      call emit_i64('evolve', 'finish', 'out', 'res', ev_res)
      call binary_set_current_to_old(b)
      call emit_f64('evolve', 'cur_old', 'out', 'sep_old', b%separation_old)
   end subroutine emit_mutators_and_evolve

   integer function extra_col_count(id)
      integer, intent(in) :: id
      extra_col_count = 1
   end function extra_col_count

   subroutine extra_col_data(id, n, names, vals, ierr_cb)
      integer, intent(in) :: id, n
      character(len=maxlen_binary_history_column_name) :: names(n)
      real(dp) :: vals(n)
      integer, intent(out) :: ierr_cb
      ierr_cb = 0
      if (n >= 1) then
         names(1) = 'custom_col'
         vals(1) = 42.5d0
      end if
   end subroutine extra_col_data

   subroutine emit_history_and_specs()
      character(len=512) :: hlist_path, hinc_path
      integer :: hunit, i, n_cols
      character(len=maxlen_binary_history_column_name) :: qnames(10)
      integer :: qspecs(10), qintvals(10)
      real(dp) :: qvals(10), val_r, val_single
      logical :: qis_int(10), qfail(10), is_int_c
      integer :: val_i, nhist
      character(len=maxlen_binary_history_column_name) :: cnames(100)
      real(dp) :: cvals(100)
      logical :: found_single

      call populate_star_profile(s1, .true., 1.5d0, 2.1d0, 4.0d0, 1.2d-5, 2.0d-7, 1.5d4, 6.2d3, 0.62d0)
      call reset_binary_fixture(.false., 2, 1, 1.5d0, 1.0d0, 0.8d0, 0.25d0)
      b%model_number = 7
      b%binary_age = 2.5d6
      b%mtransfer_rate = -1.5d17
      b%step_mtransfer_rate = -1.5d17
      b%component_mdot = [-1.5d17, 1.2d17]
      b%mdot_system_transfer = [0d0, -3.0d16]
      b%mdot_system_wind = [-1.0d15, 0d0]
      b%mdot_edd = 1.0d-8
      b%mdot_edd_eta = 0.1d0
      b%accretion_luminosity = 1.0d35
      b%jdot = -1.0d34
      b%jdot_gr = -5.0d33
      b%jdot_mb = -2.0d33
      b%jdot_ml = -1.0d33
      b%jdot_ls = -1.0d33
      b%jdot_missing_wind = -1.0d33
      b%extra_jdot = 0d0
      b%edot = -1.0d-14
      b%edot_tidal = -8.0d-15
      b%edot_enhance = -2.0d-15
      b%accretion_mode = 2
      b%acc_am_div_kep_am = 1.0d0
      b%t_sync_1 = 1.0d12
      b%t_sync_2 = 0d0
      b%eq_initial_bh_mass = 0.9d0 * Msun
      b%limit_retention_by_mdot_edd = .true.
      s1%irradiation_flux = 1.0d11

      b%how_many_extra_binary_history_columns => extra_col_count
      b%data_for_extra_binary_history_columns => extra_col_data
      b%how_many_extra_binary_history_header_items => null_how_many_extra_binary_history_header_items
      b%data_for_extra_binary_history_header_items => null_data_for_extra_binary_history_header_items

      ! Write scratch binary_history_columns.list + include file (all canonical columns)
      hinc_path = trim(scratch_dir)//'/inc_cols.list'
      open(newunit=hunit, file=trim(hinc_path), status='replace', action='write')
      write(hunit, '(A)') 'J_orb'
      write(hunit, '(A)') 'J_spin_1'
      write(hunit, '(A)') 'J_spin_2'
      write(hunit, '(A)') 'J_total'
      write(hunit, '(A)') 'Jdot'
      write(hunit, '(A)') 'jdot_mb'
      write(hunit, '(A)') 'jdot_gr'
      write(hunit, '(A)') 'jdot_ml'
      write(hunit, '(A)') 'jdot_ls'
      write(hunit, '(A)') 'jdot_missing_wind'
      write(hunit, '(A)') 'extra_jdot'
      close(hunit)

      hlist_path = trim(scratch_dir)//'/bin_hist.list'
      open(newunit=hunit, file=trim(hlist_path), status='replace', action='write')
      write(hunit, '(A)') '! test binary history columns'
      write(hunit, '(A)') 'model_number'
      write(hunit, '(A)') 'age'
      write(hunit, '(A)') 'donor_index'
      write(hunit, '(A)') 'period_days'
      write(hunit, '(A)') 'period_hr'
      write(hunit, '(A)') 'period_minutes'
      write(hunit, '(A)') 'lg_separation'
      write(hunit, '(A)') 'binary_separation'
      write(hunit, '(A)') 'eccentricity'
      write(hunit, '(A)') 'star_1_radius'
      write(hunit, '(A)') 'star_2_radius'
      write(hunit, '(A)') 'rl_1'
      write(hunit, '(A)') 'rl_2'
      write(hunit, '(A)') 'rl_overflow_1'
      write(hunit, '(A)') 'rl_overflow_2'
      write(hunit, '(A)') 'rl_relative_overflow_1'
      write(hunit, '(A)') 'rl_relative_overflow_2'
      write(hunit, '(A)') 'P_rot_div_P_orb_1'
      write(hunit, '(A)') 'P_rot_div_P_orb_2'
      write(hunit, '(A)') 'lg_t_sync_1'
      write(hunit, '(A)') 'lg_t_sync_2'
      write(hunit, '(A)') 'star_1_mass'
      write(hunit, '(A)') 'lg_star_1_mass'
      write(hunit, '(A)') 'star_2_mass'
      write(hunit, '(A)') 'lg_star_2_mass'
      write(hunit, '(A)') 'sum_of_masses'
      write(hunit, '(A)') 'mass_ratio'
      write(hunit, '(A)') 'obs_mass_ratio'
      write(hunit, '(A)') 'lg_mtransfer_rate'
      write(hunit, '(A)') 'lg_mstar_dot_1'
      write(hunit, '(A)') 'lg_mstar_dot_2'
      write(hunit, '(A)') 'lg_system_mdot_1'
      write(hunit, '(A)') 'lg_system_mdot_2'
      write(hunit, '(A)') 'lg_wind_mdot_1'
      write(hunit, '(A)') 'lg_wind_mdot_2'
      write(hunit, '(A)') 'star_1_div_star_2_mass'
      write(hunit, '(A)') 'delta_star_1_mass'
      write(hunit, '(A)') 'delta_star_2_mass'
      write(hunit, '(A)') 'fixed_xfer_fraction'
      write(hunit, '(A)') 'eff_xfer_fraction'
      write(hunit, '(A)') 'lg_mdot_edd'
      write(hunit, '(A)') 'mdot_edd_eta'
      write(hunit, '(A)') 'lg_accretion_luminosity'
      write(hunit, '(A)') 'bh_spin'
      write(hunit, '(A)') 'v_orb_1'
      write(hunit, '(A)') 'v_orb_2'
      write(hunit, '(A)') 'lg_F_irr'
      write(hunit, '(A)') 'accretion_mode'
      write(hunit, '(A)') 'acc_am_div_kep_am'
      write(hunit, '(A)') 'edot'
      write(hunit, '(A)') 'edot_tidal'
      write(hunit, '(A)') 'edot_enhance'
      write(hunit, '(A)') 'point_mass_index'
      write(hunit, '(A)') 'ignore_rlof_flag'
      write(hunit, '(A)') 'J_orb'
      write(hunit, '(A)') 'J_spin_1'
      write(hunit, '(A)') 'J_spin_2'
      write(hunit, '(A)') 'J_total'
      write(hunit, '(A)') 'Jdot'
      write(hunit, '(A)') 'jdot_mb'
      write(hunit, '(A)') 'jdot_gr'
      write(hunit, '(A)') 'jdot_ml'
      write(hunit, '(A)') 'jdot_ls'
      write(hunit, '(A)') 'jdot_missing_wind'
      write(hunit, '(A)') 'extra_jdot'
      close(hunit)

      b%open_new_history_file = .true.
      b%history_name = 'binary_history.data'
      open(newunit=hunit, file=trim(b%log_directory)//'/binary_history.data', status='replace', action='write')
      close(hunit, status='delete')
      call set_binary_history_columns(b, '', .true., ierr)
      if (ierr /= 0) stop 'set_binary_history_columns default failed'
      call emit_i64('history_specs', 'default', 'out', 'n_cols', size(b%binary_history_column_spec))

      b%job%binary_history_columns_file = trim(hlist_path)
      b%open_new_history_file = .true.
      call set_binary_history_columns(b, trim(hlist_path), .true., ierr)
      if (ierr /= 0) stop 'set_binary_history_columns failed on bin_hist.list'
      n_cols = size(b%binary_history_column_spec)
      call emit_i64('history_specs', 'list', 'out', 'n_cols', n_cols)
      call emit_i64('history_specs', 'list', 'out', 'n_total', how_many_binary_history_columns(b%binary_id))

      call data_for_binary_history_columns(b%binary_id, n_cols, cnames(1:n_cols), cvals(1:n_cols), ierr)
      call do_get_data_for_binary_history_columns(b, ierr)
      do i = 1, n_cols
         call binary_history_getval(b, b%binary_history_column_spec(i), val_r, val_i, is_int_c, ierr)
         if (is_int_c) then
            call emit_i64('history_vals', trim(cnames(i)), 'out', 'int', val_i)
         else
            call emit_f64('history_vals', trim(cnames(i)), 'out', 'f64', val_r)
         end if
      end do

      qnames(1:6) = ['model_number      ', 'period_days       ', 'obs_mass_ratio    ', &
                     'bh_spin           ', 'J_total           ', 'bogus_col         ']
      call get_binary_history_specs(b, 6, qnames(1:6), qspecs(1:6), .false.)
      call get_binary_history_values(b, 6, qspecs(1:6), qis_int(1:6), qintvals(1:6), qvals(1:6), qfail(1:6))
      do i = 1, 6
         call emit_bool('history_query', idx1('q', i), 'out', 'failed', qfail(i))
         call emit_bool('history_query', idx1('q', i), 'out', 'is_int', qis_int(i))
         call emit_f64('history_query', idx1('q', i), 'out', 'val', &
            merge(dble(qintvals(i)), qvals(i), qis_int(i)))
      end do

      ! Test do_binary_history_info & write_binary_history_info + extra columns
      b%how_many_extra_binary_history_columns => extra_col_count
      b%data_for_extra_binary_history_columns => extra_col_data
      b%open_new_history_file = .true.
      b%need_to_set_binary_history_names_etc = .true.
      b%history_name = 'binary_history.data'
      call write_binary_history_info(b, ierr)
      found_single = get1_binary_hist_value(b, 'custom_col', val_single)
      call emit_bool('history_query', 'extra', 'out', 'found', found_single)
      call emit_f64('history_query', 'extra', 'out', 'val', val_single)
   end subroutine emit_history_and_specs

   subroutine emit_io_photos_def_support_other()
      integer :: i, iounit, res, act, n_ex, wr, photo_ver
      character(len=strlen) :: inl_path, out_ctrl_path, out_job_path, phot_path, c_stype, c_smode
      character(len=256) :: val_str
      real(dp) :: xmdot, fn_sol, ts_v, f_sw, medd_v, eta_v, e2_v, ce_md
      real(dp) :: ex_vals(2)
      character(len=maxlen_binary_history_column_name) :: ex_names(2)
      integer :: ac_m
      real(dp) :: ac_k
      logical :: use_s, det_b

      ! 1. binary_private_def::binary_dt_why_str
      call binary_private_def_init()
      do i = 1, size(binary_dt_why_str)
         call emit_str('private_def', idx1('why_', i), 'out', 'str', trim(binary_dt_why_str(i)))
      end do

      ! 2. binary_ctrls_io, binary_job_ctrls_io, binary_lib namelist IO
      inl_path = trim(scratch_dir)//'/inlist_test'
      open(newunit=iounit, file=trim(inl_path), status='replace', action='write')
      write(iounit, '(A)') '&binary_job'
      write(iounit, '(A)') '   evolve_both_stars = .false.'
      write(iounit, '(A)') '   change_m1 = .true.'
      write(iounit, '(A)') '   new_m1 = 2.5d0'
      write(iounit, '(A)') '/'
      write(iounit, '(A)') '&binary_controls'
      write(iounit, '(A)') '   m1 = 2.5d0'
      write(iounit, '(A)') '   m2 = 1.4d0'
      write(iounit, '(A)') '   initial_period_in_days = 1.25d0'
      write(iounit, '(A)') '   mdot_scheme = "Kolb"'
      write(iounit, '(A)') '/'
      close(iounit)

      call set_default_binary_job_controls()
      call do_read_binary_job(b, trim(inl_path), ierr)
      call do_one_binary_setup(b, trim(inl_path), ierr)
      call binary_set_control_namelist(b%binary_id, 'initial_eccentricity', '0.15d0 ', ierr)
      call set_binary_control(b, 'jdot_multiplier', '2.0d0 ', ierr)
      call binary_get_control_namelist(b%binary_id, 'm1', val_str, ierr)
      call get_binary_control(b, 'jdot_multiplier', val_str, ierr)
      call emit_f64('ctrls_io', 'c1', 'out', 'm1', b%m1)
      call emit_f64('ctrls_io', 'c1', 'out', 'ecc_init', b%initial_eccentricity)
      call emit_f64('ctrls_io', 'c1', 'out', 'jdot_mult', b%jdot_multiplier)
      call emit_str('ctrls_io', 'c1', 'out', 'mdot_scheme', trim(b%mdot_scheme))
      call binary_set_star_job_namelist(b%binary_id, 'new_m2', '1.8d0 ', ierr)
      call set_binary_job(b, 'new_eccentricity', '0.25d0 ', ierr)
      call binary_get_star_job_namelist(b%binary_id, 'new_m2', val_str, ierr)
      call get_binary_job(b, 'new_eccentricity', val_str, ierr)
      call emit_f64('ctrls_io', 'c1', 'out', 'new_m2', b%job%new_m2)
      call emit_f64('ctrls_io', 'c1', 'out', 'new_ecc', b%job%new_eccentricity)

      out_ctrl_path = trim(scratch_dir)//'/ctrl_out.txt'
      open(newunit=iounit, file=trim(out_ctrl_path), status='replace', action='write')
      call set_binary_controls_for_writing(b, ierr)
      call write_binary_controls(iounit, ierr)
      close(iounit)
      out_job_path = trim(scratch_dir)//'/job_out.txt'
      call do_write_binary_job(b, trim(out_job_path), ierr)

      ! 3. binary_photos: do_saves_for_binary, binary_photo_write, binary_photo_read, binary_load_photo
      call populate_star_profile(s1, .true., 1.5d0, 2.1d0, 4.0d0, 1.2d-5, 2.0d-7, 1.5d4, 6.2d3, 0.62d0)
      call reset_binary_fixture(.false., 2, 1, 1.5d0, 1.0d0, 0.8d0, 0.25d0)
      if (associated(b%binary_history_column_spec)) then
         deallocate(b%binary_history_column_spec)
         nullify(b%binary_history_column_spec)
      end if
      b%model_number = 3
      call do_saves_for_binary(b, ierr)
      if (ierr /= 0) stop 'do_saves_for_binary failed'
      phot_path = trim(b%photo_directory)//'/b_x003'
      open(newunit=iounit, file=trim(scratch_dir)//'/raw_photo.bin', form='unformatted', action='write', status='replace')
      call binary_photo_write(b%binary_id, iounit)
      close(iounit)
      b%separation = 1.0d0
      b%eccentricity = 0.0d0
      open(newunit=iounit, file=trim(scratch_dir)//'/raw_photo.bin', form='unformatted', action='read', status='old')
      read(iounit, iostat=ierr) photo_ver
      if (ierr /= 0) stop 'read photo_ver failed'
      call binary_photo_read(b%binary_id, iounit, ierr)
      close(iounit)
      if (ierr /= 0) stop 'binary_photo_read failed'
      call emit_f64('photos', 'rw', 'out', 'sep', b%separation)
      call emit_f64('photos', 'rw', 'out', 'ecc', b%eccentricity)
      b%separation = 2.0d0
      b%eccentricity = 0.0d0
      call binary_load_photo(b, phot_path, ierr)
      if (ierr /= 0) stop 'binary_load_photo failed'
      call emit_f64('photos', 'load', 'out', 'sep', b%separation)
      call emit_f64('photos', 'load', 'out', 'ecc', b%eccentricity)

      ! 4. run_binary_support: worst_result, binary_controls, do_binary_job_controls_after
      do i = 0, 3
         wr = worst_result(i, 3 - i)
         call emit_i64('support', idx1('wr_', i), 'out', 'res', wr)
      end do
      call rbs_binary_controls(s1_id, b%binary_id, ierr)
      call emit_i64('support', 'bctrl', 'out', 'photo_int', s1%photo_interval)
      call do_binary_job_controls_after(b%binary_id, b, .false., ierr)
      call emit_bool('support', 'after', 'out', 'flag', b%ignore_rlof_flag)

      ! 5. binary/other/mod_other_* default null hooks
      call populate_star_profile(s1, .true., 1.5d0, 2.1d0, 4.0d0, 1.2d-5, 2.0d-7, 1.5d4, 6.2d3, 0.62d0)
      call populate_star_profile(s2, .false., 1.2d0, 1.3d0, 3.0d0, 8.0d-6, 1.5d-7, 1.8d4, 8.5d3, 0.62d0)
      call reset_binary_fixture(.true., 0, 1, 1.5d0, 1.2d0, 0.8d0, 0.0d0)
      ac_m = 2; ac_k = 1.5d0
      call null_other_accreted_material_j(b%binary_id, ierr)
      call emit_i64('other_hooks', 'acc_j', 'out', 'ierr', ierr)

      b%mtransfer_rate = -1.0d17
      call null_other_adjust_mdots(b%binary_id, ierr)
      call emit_f64('other_hooks', 'adj_mdots', 'out', 'mdot_edd', b%mdot_edd)

      res = null_other_CE_binary_evolve_step(b%binary_id)
      call emit_i64('other_hooks', 'ce_ev', 'out', 'res', res)
      res = null_other_CE_binary_finish_step(b%binary_id)
      call emit_i64('other_hooks', 'ce_fin', 'out', 'res', res)
      call null_other_CE_init(b%binary_id, .false., ierr)
      call emit_i64('other_hooks', 'ce_init', 'out', 'ierr', ierr)
      ce_md = 0d0
      call null_other_CE_rlo_mdot(b%binary_id, ce_md, ierr)
      call emit_f64('other_hooks', 'ce_mdot', 'out', 'mdot', ce_md)

      b%edot_tidal = 1.0d0; b%edot_enhance = 2.0d0; b%extra_edot = 3.0d0
      call null_other_edot_tidal(b%binary_id, ierr)
      call null_other_edot_enhance(b%binary_id, ierr)
      call null_other_extra_edot(b%binary_id, ierr)
      call emit_f64('other_hooks', 'edot', 'out', 'tidal', b%edot_tidal)

      b%warn_binary_extra = .false.
      res = null_extras_binary_startup(b%binary_id, .false., ierr)
      call emit_i64('other_hooks', 'ex_startup', 'out', 'res', res)
      res = null_extras_binary_start_step(b%binary_id, ierr)
      call emit_i64('other_hooks', 'ex_start', 'out', 'res', res)
      res = null_extras_binary_check_model(b%binary_id)
      call emit_i64('other_hooks', 'ex_check', 'out', 'res', res)
      res = null_extras_binary_finish_step(b%binary_id)
      call emit_i64('other_hooks', 'ex_finish', 'out', 'res', res)
      call null_extras_binary_after_evolve(b%binary_id, ierr)
      call emit_i64('other_hooks', 'ex_after', 'out', 'ierr', ierr)
      n_ex = null_how_many_extra_binary_history_columns(b%binary_id)
      call emit_i64('other_hooks', 'ex_hcols', 'out', 'n', n_ex)
      call null_data_for_extra_binary_history_columns(b%binary_id, 1, ex_names(1:1), ex_vals(1:1), ierr)
      call emit_i64('other_hooks', 'ex_dcols', 'out', 'ierr', ierr)
      n_ex = null_how_many_extra_binary_history_header_items(b%binary_id)
      call emit_i64('other_hooks', 'ex_hhdr', 'out', 'n', n_ex)
      call null_data_for_extra_binary_history_header_items(b%binary_id, 1, ex_names(1:1), ex_vals(1:1), ierr)
      call emit_i64('other_hooks', 'ex_dhdr', 'out', 'ierr', ierr)

      b%jdot_mb = 1d0; b%jdot_gr = 1d0; b%jdot_ml = 1d0; b%jdot_ls = 1d0; b%jdot_missing_wind = 1d0; b%extra_jdot = 1d0
      call null_other_jdot_mb(b%binary_id, ierr)
      call null_other_jdot_gr(b%binary_id, ierr)
      call null_other_jdot_ml(b%binary_id, ierr)
      call null_other_jdot_ls(b%binary_id, ierr)
      call null_other_jdot_missing_wind(b%binary_id, ierr)
      call null_other_extra_jdot(b%binary_id, ierr)
      call emit_f64('other_hooks', 'jdot', 'out', 'mb', b%jdot_mb)

      open(newunit=iounit, status='scratch', form='unformatted')
      call default_other_binary_photo_write(b%binary_id, iounit)
      rewind(iounit)
      call default_other_binary_photo_read(b%binary_id, iounit, ierr)
      close(iounit)
      call emit_i64('other_hooks', 'photo_rw', 'out', 'ierr', ierr)

      b%wind_xfer_fraction(1) = 0.5d0
      call null_other_binary_wind_transfer(b%binary_id, 1, ierr)
      call emit_f64('other_hooks', 'wind_xf', 'out', 'xf1', b%wind_xfer_fraction(1))

      call null_other_e2(s1%id, e2_v, ierr)
      call emit_f64('other_hooks', 'e2', 'out', 'val', e2_v)

      xmdot = -1.0d17
      act = null_other_check_implicit_rlo(b%binary_id, xmdot)
      call emit_i64('other_hooks', 'imp_chk', 'out', 'res', act)
      call emit_f64('other_hooks', 'imp_chk', 'out', 'mdot', xmdot)
      call null_other_implicit_function_to_solve(b%binary_id, fn_sol, use_s, det_b, ierr)
      call emit_f64('other_hooks', 'imp_fn', 'out', 'f', fn_sol)

      call null_other_mdot_edd(b%binary_id, medd_v, eta_v, ierr)
      call emit_f64('other_hooks', 'medd', 'out', 'mdot_edd', medd_v)
      call emit_f64('other_hooks', 'medd', 'out', 'eta', eta_v)

      xmdot = -1.0d17
      call null_other_rlo_mdot(b%binary_id, xmdot, ierr)
      call emit_f64('other_hooks', 'rlo', 'out', 'mdot', xmdot)

      c_stype = 'Hut_conv'
      c_smode = 'Uniform'
      s1%extra_jdot(1:NZ_SYNTH) = 1.0d30
      call null_other_sync_spin_to_orbit(s1%id, NZ_SYNTH, b%separation, 1.0d0, b%rl(1), &
         b%dt, 1.0d0, c_stype, c_smode, ierr)
      call emit_f64('other_hooks', 'sync', 'out', 'jdot1', s1%extra_jdot(1))

      f_sw = 0.5d0
      call null_other_tidal_deformation_switch_function(s1%id, 1, 1.0d-5, f_sw, ierr)
      call emit_i64('other_hooks', 'td_sw', 'out', 'ierr', ierr)

      call null_other_tsync(s1%id, c_stype, 1.0d0, 1.0d0, b%m(1), b%r(1), b%separation, ts_v, ierr)
      call emit_f64('other_hooks', 'tsync', 'out', 'tsync', ts_v)
   end subroutine emit_io_photos_def_support_other

end program gen_binary_r2_oracles
