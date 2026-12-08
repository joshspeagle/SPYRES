! SPDX-License-Identifier: GPL-3.0-or-later
! Generate exact IEEE-754 Z16.16 hex and integer/string MESA 26.4.1 oracles
! for star__io (#1591):
!   - star_history_def, star_profile_def, history_specs
!   - report (do_report, set_power_info, set_min_gamma1, get_core_info,
!     set_core_info, get_info_at_q, clear_core_info, get_mass_info,
!     get_info_at_surface, get_mach1_location_info, get_mixing_regions,
!     get_burn_zone_info)
!   - history, profile, profile_getval
!   - read_model, write_model, ctrls_io, star_job_ctrls_io

program gen_star_io_r2_oracles
   use, intrinsic :: iso_fortran_env, only: int64, f90_compiler_version => compiler_version
   use math_lib, only: MATH_BACKEND, math_exp => exp, math_log => log
   use const_def, only: dp, pi, pi4, ln10, four_thirds_pi, msun, rsun, lsun, &
      secyer, secday, standard_cgrav, crad, clight, avo, kerg, amu, &
      no_mixing, convective_mixing, overshoot_mixing, semiconvective_mixing, thermohaline_mixing
   use chem_def
   use star_def, only: star_info, star_ptr, maxlen_history_column_name, maxlen_profile_column_name
   use star_lib, only: alloc_star, free_star, starlib_init, star_setup, &
      star_set_kap_and_eos_handles, star_set_colors_handles, star_set_net
   use star_job_ctrls_io, only: set_default_star_job_controls, store_star_job_controls
   use ctrls_io, only: set_default_controls, store_controls
   use alloc, only: allocate_star_info_arrays, alloc_star_info_old_arrays, &
      free_star_info_arrays, update_nvar_allocs, set_var_info, set_chem_names
   use star_utils, only: set_qs, set_m_and_dm, set_m_grav_and_grav, set_dm_bar
   use hydro_rotation, only: set_rotation_info
   use num_lib, only: find0
   use utils_lib, only: mkdir
   use other_extras, only: null_how_many_extra_history_columns, null_data_for_extra_history_columns, &
      null_how_many_extra_profile_columns, null_data_for_extra_profile_columns
   implicit none

   character(len=512) :: mesa_dir, out_path, work_dir, sdk_ver, mesa_ver, fflags_str
   integer :: ierr, u, id, rc
   type(star_info), pointer :: s

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   if (command_argument_count() >= 2) then
      call get_command_argument(1, out_path)
      call get_command_argument(2, work_dir)
   else
      stop 'usage: gen_star_io_r2_oracles <out_tsv> <work_dir>'
   end if

   ierr = 0
   call alloc_star(id, ierr)
   if (ierr /= 0) stop 'alloc_star failed'
   call star_ptr(id, s, ierr)
   if (ierr /= 0) stop 'star_ptr failed'
   call set_default_star_job_controls()
   call store_star_job_controls(s, ierr)
   if (ierr /= 0) stop 'store_star_job_controls failed'
   s% job% warn_run_star_extras = .false.
   s% job% mesa_dir = trim(mesa_dir)
   s% inlist_fname = ''
   call starlib_init(s, ierr)
   if (ierr /= 0) stop 'starlib_init failed'
   call star_set_kap_and_eos_handles(id, ierr)
   if (ierr /= 0) stop 'star_set_kap_and_eos_handles failed'
   call star_set_colors_handles(id, ierr)
   if (ierr /= 0) stop 'star_set_colors_handles failed'
   call star_setup(id, '', ierr)
   if (ierr /= 0) stop 'star_setup failed'
   call star_set_net(id, 'basic.net', ierr)
   if (ierr /= 0) stop 'star_set_net failed'
   call read_ver(mesa_dir, mesa_ver)

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'
   write(u, '(A)') '# SPYRES MESA 26.4.1 star__io Round-2 IEEE-754 hex & exact oracles (#1591)'
   write(u, '(A)') '# mesa_version: ' // trim(adjustl(mesa_ver))
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(adjustl(sdk_ver))
   write(u, '(A)') '# math_backend: ' // trim(adjustl(MATH_BACKEND))
   write(u, '(A)') '# compiler: ' // trim(f90_compiler_version())
   write(u, '(A)') '# fflags: ' // trim(adjustl(fflags_str))
   write(u, '(A)') 'section' // char(9) // 'case_id' // char(9) // 'role' // char(9) // &
      'key' // char(9) // 'hex' // char(9) // 'val'

   rc = 0
   call emit_defs_and_specs_cases(s, id, u, trim(work_dir))
   call emit_report_cases(s, id, u)
   call emit_history_and_profile_cases(s, id, u, trim(work_dir))
   call emit_model_and_ctrls_cases(s, id, u, trim(work_dir))

   close(u)
   write(*, '(A,I0,A)') 'Wrote ', rc, ' star__io oracle rows.'
   call free_star(id, ierr)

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

   subroutine emit_real(u_io, sec, cid, role, key, val)
      integer, intent(in) :: u_io
      character(len=*), intent(in) :: sec, cid, role, key
      real(dp), intent(in) :: val
      character(len=20) :: hbuf
      character(len=32) :: dbuf
      write(hbuf, '(A,Z16.16)') '0x', transfer(val, 0_int64)
      write(dbuf, '(ES25.17E3)') val
      write(u_io, '(A)') trim(sec) // char(9) // trim(cid) // char(9) // trim(role) // &
         char(9) // trim(key) // char(9) // trim(hbuf) // char(9) // trim(adjustl(dbuf))
      flush(u_io)
      rc = rc + 1
   end subroutine emit_real

   subroutine emit_int(u_io, sec, cid, role, key, iv)
      integer, intent(in) :: u_io, iv
      character(len=*), intent(in) :: sec, cid, role, key
      character(len=32) :: ibuf
      write(ibuf, '(I0)') iv
      write(u_io, '(A)') trim(sec) // char(9) // trim(cid) // char(9) // trim(role) // &
         char(9) // trim(key) // char(9) // '-' // char(9) // trim(adjustl(ibuf))
      flush(u_io)
      rc = rc + 1
   end subroutine emit_int

   subroutine emit_bool(u_io, sec, cid, role, key, bv)
      integer, intent(in) :: u_io
      character(len=*), intent(in) :: sec, cid, role, key
      logical, intent(in) :: bv
      character(len=1) :: ch
      if (bv) then
         ch = 'T'
      else
         ch = 'F'
      end if
      write(u_io, '(A)') trim(sec) // char(9) // trim(cid) // char(9) // trim(role) // &
         char(9) // trim(key) // char(9) // '-' // char(9) // ch
      rc = rc + 1
   end subroutine emit_bool

   subroutine emit_str(u_io, sec, cid, role, key, sv)
      integer, intent(in) :: u_io
      character(len=*), intent(in) :: sec, cid, role, key, sv
      write(u_io, '(A)') trim(sec) // char(9) // trim(cid) // char(9) // trim(role) // &
         char(9) // trim(key) // char(9) // '-' // char(9) // sv
      rc = rc + 1
   end subroutine emit_str

   subroutine setup_snapshot(s_ptr, star_id, cidx)
      type(star_info), pointer :: s_ptr
      integer, intent(in) :: star_id, cidx
      integer, parameter :: NZ = 16
      integer :: k, j, ierr_l
      real(dp) :: frac, r_surf, r_ctr, rho_val, t_val, p_val, alfa, beta, &
         dg0, dg1, xh1, xhe3, xhe4, xc12, xn14, xo16, xne20, xfe56
      integer :: j_h1, j_he3, j_he4, j_c12, j_n14, j_o16, j_ne20, j_mg24, j_fe56

      call set_default_controls()
      call store_controls(s_ptr, ierr_l)
      if (ierr_l /= 0) stop 'store_controls failed'
      s_ptr% how_many_extra_history_columns => null_how_many_extra_history_columns
      s_ptr% data_for_extra_history_columns => null_data_for_extra_history_columns
      s_ptr% how_many_extra_profile_columns => null_how_many_extra_profile_columns
      s_ptr% data_for_extra_profile_columns => null_data_for_extra_profile_columns

      if (cidx == 3) then
         call star_set_net(star_id, 'approx21.net', ierr_l)
         s_ptr% net_name = 'approx21.net'
      else
         call star_set_net(star_id, 'basic.net', ierr_l)
         s_ptr% net_name = 'basic.net'
      end if
      if (ierr_l /= 0) stop 'star_set_net failed in setup_snapshot'

      s_ptr% v_flag = (cidx == 2)
      s_ptr% u_flag = (cidx == 3)
      s_ptr% rotation_flag = (cidx >= 2)
      s_ptr% have_j_rot = (cidx >= 2)
      s_ptr% D_omega_flag = (cidx == 2)
      s_ptr% am_nu_rot_flag = (cidx == 2)
      s_ptr% RTI_flag = .false.
      s_ptr% RSP_flag = .false.
      s_ptr% RSP2_flag = .false.
      s_ptr% have_mlt_vc = .true.
      s_ptr% calculate_Brunt_N2 = .true.
      s_ptr% use_Ledoux_criterion = .true.
      s_ptr% include_composition_in_eps_grav = .true.
      s_ptr% op_split_burn = (cidx == 3)
      s_ptr% op_split_burn_min_T = 1.0d7
      s_ptr% eps_nuc_factor = 1.0_dp
      s_ptr% non_nuc_neu_factor = 1.0_dp

      call set_var_info(s_ptr, ierr_l)
      if (ierr_l /= 0) stop 'set_var_info failed'
      call set_chem_names(s_ptr)

      s_ptr% nz = NZ
      call free_star_info_arrays(s_ptr)
      call allocate_star_info_arrays(s_ptr, ierr_l)
      if (ierr_l /= 0) stop 'allocate_star_info_arrays failed'

      s_ptr% generations = 1
      s_ptr% model_number = 40 + cidx
      s_ptr% model_number_old = 39 + cidx
      s_ptr% init_model_number = 1
      s_ptr% time = 1.5d15 * real(cidx, dp)
      s_ptr% time_old = s_ptr% time - 1.0d11
      s_ptr% dt = 1.0d11
      s_ptr% dt_old = 9.0d10
      s_ptr% dt_next = 1.1d11
      s_ptr% star_age = s_ptr% time / secyer
      s_ptr% initial_mass = 2.0_dp * real(cidx, dp)
      s_ptr% initial_z = 0.02_dp
      s_ptr% mstar = s_ptr% initial_mass * msun
      s_ptr% mstar_old = s_ptr% mstar
      s_ptr% M_center = 0.0_dp
      if (cidx == 3) s_ptr% M_center = 0.05_dp * msun
      s_ptr% xmstar = s_ptr% mstar - s_ptr% M_center
      s_ptr% xmstar_old = s_ptr% xmstar
      s_ptr% star_mass = s_ptr% mstar / msun
      if (cidx == 1) then
         s_ptr% mstar_dot = 0.0_dp
      else
         s_ptr% mstar_dot = -1.0d-9 * msun / secyer * real(cidx - 1, dp)
      end if
      s_ptr% star_mdot = s_ptr% mstar_dot / (msun / secyer)
      s_ptr% R_center = 1.0d7 * real(cidx, dp)
      s_ptr% L_center = 1.0d30 * real(cidx - 1, dp)
      s_ptr% v_center = 0.0_dp
      s_ptr% tau_factor = 1.0_dp
      s_ptr% Tsurf_factor = 1.0_dp
      s_ptr% opacity_factor = 1.0_dp
      s_ptr% mixing_length_alpha = 2.0_dp
      s_ptr% burn_min1 = 50.0_dp
      s_ptr% burn_min2 = 1000.0_dp
      s_ptr% center_avg_value_dq = 0.1_dp
      s_ptr% surface_avg_abundance_dq = 0.1_dp
      s_ptr% tau_base = 2.0_dp / 3.0_dp
      s_ptr% gamma1_limit_max_q = 0.99_dp
      s_ptr% gamma1_limit_max_v_div_vesc = 0.9_dp
      s_ptr% k_below_const_q = 4
      s_ptr% k_const_mass = 6
      s_ptr% k_below_just_added = 2
      s_ptr% k_for_test_CpT_absMdot_div_L = 8
      s_ptr% num_retries = 2
      s_ptr% total_num_solver_iterations = 15
      s_ptr% total_num_solver_calls_made = 5
      s_ptr% num_hydro_merges = 1
      s_ptr% num_hydro_splits = 2
      s_ptr% total_internal_energy_end = 1.0d48
      s_ptr% total_gravitational_energy_end = -2.0d48
      s_ptr% total_radial_kinetic_energy_end = 1.0d42
      s_ptr% total_turbulent_energy_end = 1.0d40
      s_ptr% total_energy_end = -1.0d48
      s_ptr% cumulative_energy_error = 1.0d38
      s_ptr% fe_core_infall_mass = 0.1_dp
      s_ptr% non_fe_core_infall_mass = 0.1_dp
      s_ptr% report_max_infall_inside_fe_core = .false.
      s_ptr% mixing_D_limit_for_log = 1.0d4
      s_ptr% he_core_boundary_h1_fraction = 0.1_dp
      s_ptr% co_core_boundary_he4_fraction = 0.1_dp
      s_ptr% one_core_boundary_he4_c12_fraction = 0.1_dp
      s_ptr% fe_core_boundary_si28_fraction = 0.1_dp
      s_ptr% neutron_rich_core_boundary_Ye_max = 0.48_dp
      s_ptr% min_boundary_fraction = 0.1_dp
      s_ptr% delta_Pg_traditional = .false.
      s_ptr% delta_Pg_mode_freq = 0.0_dp
      s_ptr% get_delta_nu_from_scaled_solar = .false.
      s_ptr% astero_Teff_sun = 5777.0_dp
      s_ptr% nu_max_sun = 3090.0_dp
      s_ptr% delta_nu_sun = 135.1_dp
      s_ptr% stop_for_bad_nums = .false.

      do k = 1, NZ
         s_ptr% dq(k) = 1.0_dp / real(NZ, dp)
      end do
      ! Slightly non-uniform dq so interp & sums are non-trivial
      s_ptr% dq(1) = 0.02_dp
      s_ptr% dq(2) = 0.03_dp
      s_ptr% dq(3) = 0.05_dp
      s_ptr% dq(4) = 0.06_dp
      s_ptr% dq(5:12) = 0.07_dp
      s_ptr% dq(13) = 0.07_dp
      s_ptr% dq(14) = 0.07_dp
      s_ptr% dq(15) = 0.07_dp
      s_ptr% dq(16) = 1.0_dp - sum(s_ptr% dq(1:15))

      call set_qs(s_ptr, NZ, s_ptr% q, s_ptr% dq, ierr_l)
      call set_m_and_dm(s_ptr)
      s_ptr% cgrav(1:NZ) = standard_cgrav
      call set_m_grav_and_grav(s_ptr)
      call set_dm_bar(s_ptr, NZ, s_ptr% dm, s_ptr% dm_bar)

      r_surf = 2.0_dp * rsun * real(cidx, dp)
      r_ctr = s_ptr% R_center + 0.05_dp * r_surf
      do k = 1, NZ
         frac = real(NZ + 1 - k, dp) / real(NZ, dp)
         s_ptr% r(k) = r_ctr + (r_surf - r_ctr) * frac
         s_ptr% lnR(k) = math_log(s_ptr% r(k))
      end do
      do k = 1, NZ
         if (k < NZ) then
            s_ptr% rmid(k) = 0.5_dp * (s_ptr% r(k) + s_ptr% r(k + 1))
         else
            s_ptr% rmid(k) = 0.5_dp * (s_ptr% r(k) + s_ptr% R_center)
         end if
      end do

      do k = 1, NZ
         frac = real(k, dp) / real(NZ, dp)
         rho_val = 200.0_dp * math_exp(-15.0_dp * (1.0_dp - frac))
         t_val = 6.0d3 * math_exp(8.5_dp * frac)
         p_val = rho_val * kerg * t_val / (0.6_dp * amu) + crad * t_val**4 / 3.0_dp
         s_ptr% rho(k) = rho_val
         s_ptr% lnd(k) = math_log(rho_val)
         s_ptr% T(k) = t_val
         s_ptr% lnT(k) = math_log(t_val)
         s_ptr% Peos(k) = p_val
         s_ptr% lnPeos(k) = math_log(p_val)
         s_ptr% Pgas(k) = rho_val * kerg * t_val / (0.6_dp * amu)
         s_ptr% Prad(k) = crad * t_val**4 / 3.0_dp
         s_ptr% lnS(k) = math_log(1.5_dp * kerg / (0.6_dp * amu) + 4.0_dp * crad * t_val**3 / (3.0_dp * rho_val)) + math_log(avo * kerg)
         s_ptr% entropy(k) = math_exp(s_ptr% lnS(k)) / (avo * kerg)
         s_ptr% gamma1(k) = 5.0_dp / 3.0_dp - 0.05_dp * frac
         s_ptr% gamma3(k) = s_ptr% gamma1(k)
         s_ptr% grada(k) = 0.35_dp + 0.05_dp * frac
         s_ptr% gradr(k) = 0.45_dp - 0.35_dp * sin(pi * frac) + 0.25_dp * frac
         s_ptr% gradl(k) = s_ptr% grada(k) + 0.02_dp
         s_ptr% grada_face(k) = s_ptr% grada(k)
         s_ptr% gradT(k) = min(s_ptr% gradr(k), s_ptr% grada(k) + 0.01_dp)
         s_ptr% cp(k) = 2.5_dp * kerg / (0.6_dp * amu)
         s_ptr% cv(k) = 1.5_dp * kerg / (0.6_dp * amu)
         s_ptr% chiRho(k) = 1.0_dp
         s_ptr% chiT(k) = 1.0_dp
         s_ptr% eta(k) = -3.0_dp + 4.0_dp * frac
         s_ptr% lnfree_e(k) = math_log(0.8_dp)
         s_ptr% csound(k) = sqrt(s_ptr% gamma1(k) * s_ptr% Peos(k) / s_ptr% rho(k))
         if (k == 1) then
            s_ptr% csound_face(1) = s_ptr% csound(1)
         else
            alfa = s_ptr% dq(k - 1) / (s_ptr% dq(k - 1) + s_ptr% dq(k))
            beta = 1.0_dp - alfa
            s_ptr% csound_face(k) = alfa * s_ptr% csound(k) + beta * s_ptr% csound(k - 1)
         end if
         s_ptr% opacity(k) = 0.4_dp + 2.0_dp * (1.0_dp - frac)
         s_ptr% grav(k) = s_ptr% cgrav(k) * s_ptr% m(k) / (s_ptr% r(k) * s_ptr% r(k))
         s_ptr% scale_height(k) = s_ptr% Peos(k) / (s_ptr% rho(k) * max(1.0_dp, s_ptr% grav(k)))
         s_ptr% L(k) = (10.0_dp + 100.0_dp * (1.0_dp - frac)) * lsun
         s_ptr% tau(k) = 0.2_dp * math_exp(10.0_dp * frac)
         s_ptr% mlt_vc(k) = 1.0d4 * (1.5_dp - frac)
         s_ptr% conv_vel(k) = s_ptr% mlt_vc(k)
         s_ptr% D_mix(k) = 1.0d8 * (1.5_dp - frac)
         s_ptr% D_mix_non_rotation(k) = 1.0d6 * (1.5_dp - frac)
         s_ptr% eps_nuc_categories(:, k) = 0.0_dp
         s_ptr% eps_nuc_categories(ipp, k) = 1.0d3 * math_exp(-((frac - 0.9_dp) / 0.15_dp)**2)
         s_ptr% eps_nuc_categories(icno, k) = 2.0d3 * math_exp(-((frac - 0.55_dp) / 0.10_dp)**2)
         s_ptr% eps_nuc_categories(i3alf, k) = 5.0d2 * math_exp(-((frac - 0.95_dp) / 0.10_dp)**2)
         s_ptr% eps_nuc(k) = s_ptr% eps_nuc_categories(ipp, k) + s_ptr% eps_nuc_categories(icno, k) + s_ptr% eps_nuc_categories(i3alf, k)
         s_ptr% burn_avg_epsnuc(k) = s_ptr% eps_nuc(k) * 1.05_dp
         s_ptr% T_start(k) = s_ptr% T(k)
         s_ptr% d_epsnuc_dlnT(k) = 4.0_dp * s_ptr% eps_nuc(k)
         s_ptr% d_epsnuc_dlnd(k) = 1.0_dp * s_ptr% eps_nuc(k)
         s_ptr% eps_nuc_neu_total(k) = 0.02_dp * s_ptr% eps_nuc(k)
         s_ptr% non_nuc_neu(k) = 1.0_dp * frac
         s_ptr% brunt_N2(k) = 1.0d-4 * frac - 2.0d-5
         s_ptr% brunt_N2_composition_term(k) = 1.0d-5 * frac
         s_ptr% extra_heat(k)% val = 0.0_dp
         s_ptr% extra_grav(k)% val = 0.0_dp
         s_ptr% eps_grav_ad(k)% val = 0.0_dp
         s_ptr% eps_mdot(k) = 0.0_dp
         s_ptr% irradiation_heat(k) = 0.0_dp
         s_ptr% alpha_mlt(k) = 2.0_dp

         if (cidx == 2) then
            s_ptr% v(k) = 2.0d7 * (1.0_dp - frac) - 5.0d6 * frac
            s_ptr% u(k) = 0.0_dp
            s_ptr% omega(k) = 2.0d-5 * (1.0_dp + 0.5_dp * frac)
            s_ptr% w_div_w_crit_roche(k) = 0.25_dp
            s_ptr% i_rot(k)% val = (2.0_dp / 3.0_dp) * s_ptr% r(k) * s_ptr% r(k)
            s_ptr% j_rot(k) = s_ptr% omega(k) * s_ptr% i_rot(k)% val
            s_ptr% r_equatorial(k) = s_ptr% r(k)
            s_ptr% r_polar(k) = s_ptr% r(k)
            s_ptr% fp_rot(k)% val = 1.0_dp
            s_ptr% ft_rot(k)% val = 1.0_dp
         else if (cidx == 3) then
            s_ptr% u(k) = -1.5d7 * frac + 2.0d6
            s_ptr% v(k) = 0.0_dp
            s_ptr% u_face_ad(k)% val = s_ptr% u(k)
            s_ptr% omega(k) = 1.0d-5 * (1.0_dp + frac)
            s_ptr% w_div_w_crit_roche(k) = 0.15_dp
            s_ptr% i_rot(k)% val = (2.0_dp / 3.0_dp) * s_ptr% r(k) * s_ptr% r(k)
            s_ptr% j_rot(k) = s_ptr% omega(k) * s_ptr% i_rot(k)% val
            s_ptr% r_equatorial(k) = s_ptr% r(k)
            s_ptr% r_polar(k) = s_ptr% r(k)
            s_ptr% fp_rot(k)% val = 1.0_dp
            s_ptr% ft_rot(k)% val = 1.0_dp
         else
            s_ptr% v(k) = 0.0_dp
            s_ptr% u(k) = 0.0_dp
            s_ptr% omega(k) = 0.0_dp
            s_ptr% r_equatorial(k) = s_ptr% r(k)
            s_ptr% r_polar(k) = s_ptr% r(k)
            s_ptr% w_div_w_crit_roche(k) = 0.0_dp
            s_ptr% fp_rot(k)% val = 1.0_dp
            s_ptr% ft_rot(k)% val = 1.0_dp
            s_ptr% i_rot(k)% val = (2.0_dp / 3.0_dp) * s_ptr% r(k) * s_ptr% r(k)
            s_ptr% j_rot(k) = 0.0_dp
         end if
      end do
      if (s_ptr% rotation_flag) then
         call set_rotation_info(s_ptr, .false., ierr_l)
      end if

      s_ptr% nu_max = 150.0_dp

      ! Mixing types
      s_ptr% mixing_type(1:NZ) = no_mixing
      s_ptr% mixing_type(1:3) = convective_mixing
      s_ptr% mixing_type(5:6) = semiconvective_mixing
      s_ptr% mixing_type(8:9) = thermohaline_mixing
      s_ptr% mixing_type(13:16) = convective_mixing
      if (cidx == 2) then
         s_ptr% mixing_type(10:11) = convective_mixing
         s_ptr% D_mix_non_rotation(5:6) = 1.0d2
         s_ptr% D_mix_non_rotation(8:9) = 5.0d1
         s_ptr% D_mix_non_rotation(10:11) = 1.0d2
      end if

      s_ptr% L_conv(1:NZ) = 0.0_dp
      do k = 1, NZ
         if (s_ptr% mixing_type(k) == convective_mixing) then
            s_ptr% L_conv(k) = 0.6_dp * s_ptr% L(k)
         end if
      end do

      s_ptr% cz_bdy_dq(1:NZ) = 0.0_dp
      do k = 2, NZ
         if (s_ptr% mixing_type(k - 1) == s_ptr% mixing_type(k)) cycle
         if (s_ptr% mixing_type(k) == convective_mixing .or. &
             s_ptr% mixing_type(k - 1) == convective_mixing) then
            dg0 = s_ptr% gradl(k - 1) - s_ptr% gradr(k - 1)
            dg1 = s_ptr% gradl(k) - s_ptr% gradr(k)
         else if (s_ptr% mixing_type(k) == semiconvective_mixing .or. &
                  s_ptr% mixing_type(k - 1) == semiconvective_mixing) then
            dg0 = s_ptr% grada_face(k - 1) - s_ptr% gradr(k - 1)
            dg1 = s_ptr% grada_face(k) - s_ptr% gradr(k)
         else
            cycle
         end if
         if (dg0 * dg1 >= 0.0_dp) cycle
         s_ptr% cz_bdy_dq(k - 1) = find0(0.0_dp, dg0, s_ptr% dq(k - 1), dg1)
      end do

      ! Composition
      j_h1 = s_ptr% net_iso(ih1)
      j_he3 = s_ptr% net_iso(ihe3)
      j_he4 = s_ptr% net_iso(ihe4)
      j_c12 = s_ptr% net_iso(ic12)
      j_n14 = s_ptr% net_iso(in14)
      j_o16 = s_ptr% net_iso(io16)
      j_ne20 = s_ptr% net_iso(ine20)
      j_mg24 = s_ptr% net_iso(img24)
      j_fe56 = s_ptr% net_iso(ife56)

      s_ptr% xa(:, 1:NZ) = 0.0_dp
      do k = 1, NZ
         if (cidx == 3) then
            ! Nested He / CO / ONe / Fe / neutron-rich shells
            if (k <= 3) then
               s_ptr% xa(j_h1, k) = 0.70_dp; s_ptr% xa(j_he4, k) = 0.28_dp; s_ptr% xa(j_c12, k) = 0.02_dp
               s_ptr% ye(k) = 0.85_dp
            else if (k <= 6) then
               s_ptr% xa(j_he4, k) = 0.96_dp; s_ptr% xa(j_c12, k) = 0.04_dp
               s_ptr% ye(k) = 0.50_dp
            else if (k <= 9) then
               s_ptr% xa(j_c12, k) = 0.45_dp; s_ptr% xa(j_o16, k) = 0.55_dp
               s_ptr% ye(k) = 0.50_dp
            else if (k <= 12) then
               s_ptr% xa(j_o16, k) = 0.50_dp; s_ptr% xa(j_ne20, k) = 0.30_dp; s_ptr% xa(j_mg24, k) = 0.20_dp
               s_ptr% ye(k) = 0.50_dp
            else if (k <= 14) then
               s_ptr% xa(j_fe56, k) = 1.00_dp
               s_ptr% ye(k) = 0.49_dp
            else
               s_ptr% xa(j_fe56, k) = 1.00_dp
               s_ptr% ye(k) = 0.45_dp
            end if
         else
            frac = real(k, dp) / real(NZ, dp)
            xh1 = 0.70_dp * (1.0_dp - 0.8_dp * frac)
            xhe4 = 0.28_dp + 0.56_dp * frac
            xhe3 = 1.0d-4
            xc12 = 0.004_dp
            xn14 = 0.002_dp
            xo16 = 0.010_dp
            xne20 = 1.0_dp - (xh1 + xhe3 + xhe4 + xc12 + xn14 + xo16)
            if (j_h1 > 0) s_ptr% xa(j_h1, k) = xh1
            if (j_he3 > 0) s_ptr% xa(j_he3, k) = xhe3
            if (j_he4 > 0) s_ptr% xa(j_he4, k) = xhe4
            if (j_c12 > 0) s_ptr% xa(j_c12, k) = xc12
            if (j_n14 > 0) s_ptr% xa(j_n14, k) = xn14
            if (j_o16 > 0) s_ptr% xa(j_o16, k) = xo16
            if (j_ne20 > 0) s_ptr% xa(j_ne20, k) = xne20
            s_ptr% ye(k) = 0.5_dp * (1.0_dp + xh1)
         end if
         s_ptr% X(k) = 0.0_dp
         if (j_h1 > 0) s_ptr% X(k) = s_ptr% xa(j_h1, k)
         s_ptr% Y(k) = 0.0_dp
         if (j_he3 > 0) s_ptr% Y(k) = s_ptr% Y(k) + s_ptr% xa(j_he3, k)
         if (j_he4 > 0) s_ptr% Y(k) = s_ptr% Y(k) + s_ptr% xa(j_he4, k)
         s_ptr% Z(k) = max(0.0_dp, 1.0_dp - s_ptr% X(k) - s_ptr% Y(k))
         s_ptr% abar(k) = 1.3_dp + 10.0_dp * (1.0_dp - s_ptr% X(k))
         s_ptr% zbar(k) = s_ptr% abar(k) * s_ptr% ye(k)
         s_ptr% mu(k) = 1.0_dp / max(0.25_dp, 2.0_dp * s_ptr% X(k) + 0.75_dp * s_ptr% Y(k) + 0.5_dp * s_ptr% Z(k))
      end do
      s_ptr% xa_start(:, 1:NZ) = 0.99_dp * s_ptr% xa(:, 1:NZ)

      ! Populate xh for write_model
      do k = 1, NZ
         if (s_ptr% i_lnd > 0) s_ptr% xh(s_ptr% i_lnd, k) = s_ptr% lnd(k)
         if (s_ptr% i_lnT > 0) s_ptr% xh(s_ptr% i_lnT, k) = s_ptr% lnT(k)
         if (s_ptr% i_lnR > 0) s_ptr% xh(s_ptr% i_lnR, k) = s_ptr% lnR(k)
         if (s_ptr% i_lum > 0) s_ptr% xh(s_ptr% i_lum, k) = s_ptr% L(k)
         if (s_ptr% v_flag .and. s_ptr% i_v > 0) s_ptr% xh(s_ptr% i_v, k) = s_ptr% v(k)
         if (s_ptr% u_flag .and. s_ptr% i_u > 0) s_ptr% xh(s_ptr% i_u, k) = s_ptr% u(k)
      end do
   end subroutine setup_snapshot

   subroutine emit_snapshot_inputs(s_ptr, u_io, sec, cid)
      type(star_info), pointer :: s_ptr
      integer, intent(in) :: u_io
      character(len=*), intent(in) :: sec, cid
      integer :: k, j
      character(len=64) :: keybuf

      call emit_int(u_io, sec, cid, 'in', 'nz', s_ptr% nz)
      call emit_int(u_io, sec, cid, 'in', 'species', s_ptr% species)
      call emit_str(u_io, sec, cid, 'in', 'net_name', trim(s_ptr% net_name))
      call emit_int(u_io, sec, cid, 'in', 'model_number', s_ptr% model_number)
      call emit_bool(u_io, sec, cid, 'in', 'v_flag', s_ptr% v_flag)
      call emit_bool(u_io, sec, cid, 'in', 'u_flag', s_ptr% u_flag)
      call emit_bool(u_io, sec, cid, 'in', 'rotation_flag', s_ptr% rotation_flag)
      call emit_bool(u_io, sec, cid, 'in', 'op_split_burn', s_ptr% op_split_burn)
      call emit_real(u_io, sec, cid, 'in', 'time', s_ptr% time)
      call emit_real(u_io, sec, cid, 'in', 'dt', s_ptr% dt)
      call emit_real(u_io, sec, cid, 'in', 'mstar', s_ptr% mstar)
      call emit_real(u_io, sec, cid, 'in', 'xmstar', s_ptr% xmstar)
      call emit_real(u_io, sec, cid, 'in', 'M_center', s_ptr% M_center)
      call emit_real(u_io, sec, cid, 'in', 'R_center', s_ptr% R_center)
      call emit_real(u_io, sec, cid, 'in', 'L_center', s_ptr% L_center)
      call emit_real(u_io, sec, cid, 'in', 'v_center', s_ptr% v_center)
      call emit_real(u_io, sec, cid, 'in', 'initial_mass', s_ptr% initial_mass)
      call emit_real(u_io, sec, cid, 'in', 'initial_z', s_ptr% initial_z)
      call emit_real(u_io, sec, cid, 'in', 'mstar_dot', s_ptr% mstar_dot)
      call emit_real(u_io, sec, cid, 'in', 'nu_max', s_ptr% nu_max)

      do j = 1, s_ptr% species
         write(keybuf, '("chem_id:",I0)') j
         call emit_int(u_io, sec, cid, 'in', trim(keybuf), s_ptr% chem_id(j))
      end do

      do k = 1, s_ptr% nz
         call emit_k_real(u_io, sec, cid, 'dq', k, s_ptr% dq(k))
         call emit_k_real(u_io, sec, cid, 'q', k, s_ptr% q(k))
         call emit_k_real(u_io, sec, cid, 'm', k, s_ptr% m(k))
         call emit_k_real(u_io, sec, cid, 'dm', k, s_ptr% dm(k))
         call emit_k_real(u_io, sec, cid, 'dm_bar', k, s_ptr% dm_bar(k))
         call emit_k_real(u_io, sec, cid, 'r', k, s_ptr% r(k))
         call emit_k_real(u_io, sec, cid, 'lnR', k, s_ptr% lnR(k))
         call emit_k_real(u_io, sec, cid, 'rmid', k, s_ptr% rmid(k))
         call emit_k_real(u_io, sec, cid, 'lnd', k, s_ptr% lnd(k))
         call emit_k_real(u_io, sec, cid, 'lnT', k, s_ptr% lnT(k))
         call emit_k_real(u_io, sec, cid, 'lnPeos', k, s_ptr% lnPeos(k))
         call emit_k_real(u_io, sec, cid, 'rho', k, s_ptr% rho(k))
         call emit_k_real(u_io, sec, cid, 'T', k, s_ptr% T(k))
         call emit_k_real(u_io, sec, cid, 'Peos', k, s_ptr% Peos(k))
         call emit_k_real(u_io, sec, cid, 'Pgas', k, s_ptr% Pgas(k))
         call emit_k_real(u_io, sec, cid, 'Prad', k, s_ptr% Prad(k))
         call emit_k_real(u_io, sec, cid, 'lnS', k, s_ptr% lnS(k))
         call emit_k_real(u_io, sec, cid, 'L', k, s_ptr% L(k))
         call emit_k_real(u_io, sec, cid, 'v', k, s_ptr% v(k))
         call emit_k_real(u_io, sec, cid, 'u', k, s_ptr% u(k))
         call emit_k_real(u_io, sec, cid, 'omega', k, s_ptr% omega(k))
         call emit_k_real(u_io, sec, cid, 'j_rot', k, s_ptr% j_rot(k))
         call emit_k_real(u_io, sec, cid, 'i_rot', k, s_ptr% i_rot(k)% val)
         call emit_k_real(u_io, sec, cid, 'r_eq', k, s_ptr% r_equatorial(k))
         call emit_k_real(u_io, sec, cid, 'r_pol', k, s_ptr% r_polar(k))
         call emit_k_real(u_io, sec, cid, 'w_div_wc', k, s_ptr% w_div_w_crit_roche(k))
         call emit_k_real(u_io, sec, cid, 'fp_rot', k, s_ptr% fp_rot(k)% val)
         call emit_k_real(u_io, sec, cid, 'ft_rot', k, s_ptr% ft_rot(k)% val)
         call emit_k_real(u_io, sec, cid, 'csound', k, s_ptr% csound(k))
         call emit_k_real(u_io, sec, cid, 'csound_face', k, s_ptr% csound_face(k))
         call emit_k_real(u_io, sec, cid, 'brunt_N2', k, s_ptr% brunt_N2(k))
         call emit_k_real(u_io, sec, cid, 'brunt_N2_comp', k, s_ptr% brunt_N2_composition_term(k))
         call emit_k_real(u_io, sec, cid, 'gradr', k, s_ptr% gradr(k))
         call emit_k_real(u_io, sec, cid, 'grada', k, s_ptr% grada(k))
         call emit_k_real(u_io, sec, cid, 'gradl', k, s_ptr% gradl(k))
         call emit_k_real(u_io, sec, cid, 'gradT', k, s_ptr% gradT(k))
         call emit_k_real(u_io, sec, cid, 'opacity', k, s_ptr% opacity(k))
         call emit_k_real(u_io, sec, cid, 'grav', k, s_ptr% grav(k))
         call emit_k_real(u_io, sec, cid, 'scale_height', k, s_ptr% scale_height(k))
         call emit_k_real(u_io, sec, cid, 'tau', k, s_ptr% tau(k))
         call emit_k_real(u_io, sec, cid, 'gamma1', k, s_ptr% gamma1(k))
         call emit_k_real(u_io, sec, cid, 'cp', k, s_ptr% cp(k))
         call emit_k_real(u_io, sec, cid, 'cv', k, s_ptr% cv(k))
         call emit_k_real(u_io, sec, cid, 'eta', k, s_ptr% eta(k))
         call emit_k_real(u_io, sec, cid, 'abar', k, s_ptr% abar(k))
         call emit_k_real(u_io, sec, cid, 'zbar', k, s_ptr% zbar(k))
         call emit_k_real(u_io, sec, cid, 'mu', k, s_ptr% mu(k))
         call emit_k_real(u_io, sec, cid, 'ye', k, s_ptr% ye(k))
         call emit_k_real(u_io, sec, cid, 'lnfree_e', k, s_ptr% lnfree_e(k))
         call emit_k_real(u_io, sec, cid, 'mlt_vc', k, s_ptr% mlt_vc(k))
         call emit_k_real(u_io, sec, cid, 'conv_vel', k, s_ptr% conv_vel(k))
         call emit_k_real(u_io, sec, cid, 'L_conv', k, s_ptr% L_conv(k))
         call emit_k_real(u_io, sec, cid, 'D_mix', k, s_ptr% D_mix(k))
         call emit_k_real(u_io, sec, cid, 'D_mix_non_rot', k, s_ptr% D_mix_non_rotation(k))
         call emit_k_real(u_io, sec, cid, 'eps_nuc', k, s_ptr% eps_nuc(k))
         call emit_k_real(u_io, sec, cid, 'burn_avg_epsnuc', k, s_ptr% burn_avg_epsnuc(k))
         call emit_k_real(u_io, sec, cid, 'T_start', k, s_ptr% T_start(k))
         call emit_k_real(u_io, sec, cid, 'd_epsnuc_dlnT', k, s_ptr% d_epsnuc_dlnT(k))
         call emit_k_real(u_io, sec, cid, 'd_epsnuc_dlnd', k, s_ptr% d_epsnuc_dlnd(k))
         call emit_k_real(u_io, sec, cid, 'eps_nuc_neu_tot', k, s_ptr% eps_nuc_neu_total(k))
         call emit_k_real(u_io, sec, cid, 'non_nuc_neu', k, s_ptr% non_nuc_neu(k))
         call emit_k_real(u_io, sec, cid, 'eps_pp', k, s_ptr% eps_nuc_categories(ipp, k))
         call emit_k_real(u_io, sec, cid, 'eps_cno', k, s_ptr% eps_nuc_categories(icno, k))
         call emit_k_real(u_io, sec, cid, 'eps_3alf', k, s_ptr% eps_nuc_categories(i3alf, k))
         write(keybuf, '("mixing_type:",I0)') k
         call emit_int(u_io, sec, cid, 'in', trim(keybuf), s_ptr% mixing_type(k))
         do j = 1, s_ptr% species
            write(keybuf, '("xa:",I0,":",I0)') k, j
            call emit_real(u_io, sec, cid, 'in', trim(keybuf), s_ptr% xa(j, k))
            write(keybuf, '("xa_start:",I0,":",I0)') k, j
            call emit_real(u_io, sec, cid, 'in', trim(keybuf), s_ptr% xa_start(j, k))
         end do
      end do
   end subroutine emit_snapshot_inputs

   subroutine emit_k_real(u_io, sec, cid, fld, k, val)
      integer, intent(in) :: u_io, k
      character(len=*), intent(in) :: sec, cid, fld
      real(dp), intent(in) :: val
      character(len=64) :: kb
      write(kb, '(A,":",I0)') trim(fld), k
      call emit_real(u_io, sec, cid, 'in', trim(kb), val)
   end subroutine emit_k_real

include 'star_io_defs_specs.inc'
include 'star_io_report.inc'
include 'star_io_history_profile.inc'
include 'star_io_model_ctrls.inc'

end program gen_star_io_r2_oracles
