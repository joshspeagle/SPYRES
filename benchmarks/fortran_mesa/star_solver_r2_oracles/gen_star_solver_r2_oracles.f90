! SPDX-License-Identifier: GPL-3.0-or-later
! Generate MESA 26.4.1 IEEE-754 big-endian hex (Z16.16) reference vectors (#1573)
! covering the star__solver Phase B R2-B oracle gap across:
!   - auto_diff_support (all 33-lane & RSP2/TDC/momentum/energy wrappers, wrap, unwrap, shift_m1/p1, weights, etrb, cv)
!   - atm_support (T_tau fixed/iterated/varying, table in/off-table, irradiated fixed/iterated, legacy, tau_base, build_atm)
!   - brunt, ionization_potentials, mod_typical_charge, neu
!   - eos_support (get_eos + all 7 inverse solvers), kap_support, micro, net
!   - tdc_hydro (set_viscosity_vars_TDC, density-form d_v_div_r, Chi, Eq, Uq), tdc_hydro_support (remesh_for_TDC_pulsations)
!   - hydro_vars, turb_support, hydro_energy, hydro_momentum, hydro_riemann, hydro_temperature, hydro_eqns
!   - star_bcyclic (LU & DGESVX), solver_support, star_solver
program gen_star_solver_r2_oracles
   use, intrinsic :: iso_fortran_env, only: int64, f90_compiler_version => compiler_version
   use math_lib, only: MATH_BACKEND, math_exp => exp, math_log => log
   use const_def, only: dp, pi, pi4, ln10, msun, rsun, lsun, secyer, standard_cgrav, crad
   use chem_def, only: ih1, ihe3, ihe4, ic12, in14, io16, ife56, num_chem_isos
   use eos_def, only: i_lnPgas, i_lnE, i_lnS, i_lnfree_e, i_eta, num_eos_basic_results, num_eos_d_dxa_results
   use kap_def, only: num_kap_fracs
   use star_def, only: star_info, star_ptr, strlen
   use star_lib, only: starlib_alloc => alloc_star, starlib_free => free_star, &
      starlib_init, star_setup, star_set_kap_and_eos_handles, &
      star_set_colors_handles, star_set_net, star_load_zams, &
      star_set_RSP2_flag, star_set_RTI_flag, star_set_v_flag, &
      star_set_u_flag, star_set_rotation_flag, star_set_w_div_wc_flag
   use star_job_ctrls_io, only: set_default_star_job_controls, store_star_job_controls
   use alloc, only: allocate_star_info_arrays, alloc_star_info_old_arrays, set_var_info
   use auto_diff
   use auto_diff_support
   use atm_def
   use atm_support, only: get_atm_PT, get_atm_PT_legacy_grey_and_kap, get_atm_tau_base, get_T_tau_id, build_atm
   use pulse_fgong, only: get_fgong_data
   use brunt, only: do_brunt_B, do_brunt_N2
   use ionization_potentials, only: set_ionization_potentials, ip
   use mod_typical_charge, only: eval_typical_charge
   use neu, only: do_neu_for_cell, do_clear_neu_for_cell
   use eos_support, only: get_eos, solve_eos_given_DE, solve_eos_given_DEgas, &
      solve_eos_given_DP, solve_eos_given_DS, solve_eos_given_PT, &
      solve_eos_given_PgasT, solve_eos_given_PgasT_auto
   use kap_support, only: prepare_kap, setup_for_op_mono, fraction_of_op_mono, frac_op_mono, get_kap
   use micro, only: set_micro_vars, set_eos_with_mask, do_eos_for_cell, store_eos_for_cell, do_kap_for_cell
   use net, only: set_net, do_net, do1_net, do_micro_change_net, default_set_rate_factors, default_set_op_mono_factors
   use tdc_hydro, only: compute_tdc_Uq_face, compute_tdc_Eq_div_w_face, &
      get_TDC_alfa_beta_face_weights, set_viscosity_vars_TDC, compute_tdc_Uq_dm_cell
   use mix_info, only: set_mixing_info
   use tdc_hydro_support, only: remesh_for_TDC_pulsations
   use hydro_vars, only: set_vars_if_needed, set_vars, set_final_vars, update_vars, &
      set_cgrav, set_hydro_vars, unpack_xh, set_Teff_info_for_eqns, set_Teff, get_surf_PT, set_grads
   use turb_support, only: get_gradT, do1_mlt_eval, Get_results
   use hydro_energy, only: do1_energy_eqn
   use hydro_momentum, only: do1_momentum_eqn, do_surf_momentum_eqn, do1_radius_eqn, expected_HSE_grav_term
   use hydro_riemann, only: do_surf_Riemann_dudt_eqn, do1_Riemann_momentum_eqn, do_uface_and_Pface
   use hydro_temperature, only: do1_alt_dlnT_dm_eqn, do1_gradT_eqn, do1_dlnT_dm_eqn
   use hydro_eqns, only: eval_equ
   use hydro_rsp2, only: set_RSP2_vars, Hp_face_for_rsp2_val, Hp_face_for_rsp2_eqn, &
      do1_rsp2_L_eqn, do1_rsp2_Hp_eqn, do1_turbulent_energy_eqn
   use star_bcyclic, only: bcyclic_factor, bcyclic_solve, clear_storage
   use solver_support, only: force_another_iteration, eval_equations, set_xscale_info, &
      sizequ, sizeB, inspectB, Bdomain
   use star_solver, only: solver
   implicit none

   character(len=512) :: mesa_dir, out_path, sdk_ver, mesa_ver, fflags_str
   integer :: ierr, u, rc

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_star_solver_r2_oracles.tsv'
   end if

   call read_ver(mesa_dir, mesa_ver)

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'
   write(u, '(A)') '# SPYRES MESA 26.4.1 star__solver R2-B oracle vectors (#1573)'
   write(u, '(A)') '# mesa_version: ' // trim(adjustl(mesa_ver))
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(adjustl(sdk_ver))
   write(u, '(A)') '# math_backend: ' // trim(adjustl(MATH_BACKEND))
   write(u, '(A)') '# compiler: ' // trim(f90_compiler_version())
   write(u, '(A)') '# fflags: ' // trim(adjustl(fflags_str))
   write(u, '(A)') 'case_id' // char(9) // 'role' // char(9) // 'field' // char(9) // &
      'part' // char(9) // 'raw_bits_hex' // char(9) // 'decimal'

   rc = 0
   call emit_auto_diff_cases()
   call emit_atm_brunt_ion_neu_cases()
   call emit_eos_kap_micro_net_cases()
   call emit_tdc_and_remesh_cases()
   call emit_vars_mlt_hydro_cases()
   call emit_bcyclic_and_solver_cases()
   close(u)
   write(*, '(A,I0,A)') 'Wrote ', rc, ' star__solver R2 oracle rows.'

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

   subroutine emit_real(cid, role, field, part, val)
      character(len=*), intent(in) :: cid, role, field, part
      real(dp), intent(in) :: val
      integer(int64) :: bits
      bits = transfer(val, 0_int64)
      write(u, '(A,A,A,A,A,A,A,A,Z16.16,A,ES26.17E3)') &
         trim(cid), char(9), trim(role), char(9), trim(field), char(9), &
         trim(part), char(9), bits, char(9), val
      rc = rc + 1
   end subroutine emit_real

   subroutine emit_int(cid, role, field, val)
      character(len=*), intent(in) :: cid, role, field
      integer, intent(in) :: val
      write(u, '(A,A,A,A,A,A,A,I0,A,I0)') &
         trim(cid), char(9), trim(role), char(9), trim(field), char(9), &
         'int' // char(9), val, char(9), val
      rc = rc + 1
   end subroutine emit_int

   subroutine emit_bool(cid, role, field, val)
      character(len=*), intent(in) :: cid, role, field
      logical, intent(in) :: val
      integer :: iv
      iv = merge(1, 0, val)
      write(u, '(A,A,A,A,A,A,A,I0,A,I0)') &
         trim(cid), char(9), trim(role), char(9), trim(field), char(9), &
         'bool' // char(9), iv, char(9), iv
      rc = rc + 1
   end subroutine emit_bool

   subroutine emit_str(cid, role, field, val)
      character(len=*), intent(in) :: cid, role, field, val
      write(u, '(A,A,A,A,A,A,A,A,A)') &
         trim(cid), char(9), trim(role), char(9), trim(field), char(9), &
         'str' // char(9), trim(val), char(9) // trim(val)
      rc = rc + 1
   end subroutine emit_str

   function idx_name(prefix, idx) result(out)
      character(len=*), intent(in) :: prefix
      integer, intent(in) :: idx
      character(len=64) :: out
      write(out, '(A,I0)') trim(prefix), idx
   end function idx_name

   subroutine emit_ad33(cid, field, ad)
      character(len=*), intent(in) :: cid, field
      type(auto_diff_real_star_order1), intent(in) :: ad
      integer :: j
      call emit_real(cid, 'out', field, 'val', ad%val)
      do j = 1, auto_diff_star_num_vars
         call emit_real(cid, 'out', field, idx_name('d', j - 1), ad%d1Array(j))
      end do
   end subroutine emit_ad33

   subroutine emit_ad24_mapped(cid, field, ad)
      character(len=*), intent(in) :: cid, field
      type(auto_diff_real_star_order1), intent(in) :: ad
      integer, parameter :: m24(24) = [ &
         i_lnd_m1, i_lnd_00, i_lnd_p1, &
         i_lnT_m1, i_lnT_00, i_lnT_p1, &
         i_w_m1, i_w_00, i_w_p1, &
         i_lnR_m1, i_lnR_00, i_lnR_p1, &
         i_v_m1, i_v_00, i_v_p1, &
         i_L_m1, i_L_00, i_L_p1, &
         i_Hp_m1, i_Hp_00, i_Hp_p1, &
         i_w_div_wc_m1, i_w_div_wc_00, i_w_div_wc_p1 ]
      integer :: j
      call emit_real(cid, 'out', field, 'val', ad%val)
      do j = 1, 24
         call emit_real(cid, 'out', field, idx_name('d24_', j - 1), ad%d1Array(m24(j)))
      end do
   end subroutine emit_ad24_mapped

   subroutine init_bare_star(id, s, net_name)
      integer, intent(out) :: id
      type(star_info), pointer, intent(out) :: s
      character(len=*), intent(in) :: net_name
      integer :: err
      err = 0
      call starlib_alloc(id, err)
      if (err /= 0) stop 'alloc_star failed'
      call star_ptr(id, s, err)
      if (err /= 0) stop 'star_ptr failed'
      call set_default_star_job_controls()
      call store_star_job_controls(s, err)
      if (err /= 0) stop 'store_star_job_controls failed'
      s%job%mesa_dir = trim(mesa_dir)
      s%inlist_fname = ''
      call starlib_init(s, err)
      if (err /= 0) stop 'starlib_init failed'
      call star_set_kap_and_eos_handles(id, err)
      if (err /= 0) stop 'star_set_kap_and_eos_handles failed'
      call star_set_colors_handles(id, err)
      if (err /= 0) stop 'star_set_colors_handles failed'
      call star_setup(id, '', err)
      if (err /= 0) stop 'star_setup failed'
      call star_set_net(id, trim(net_name), err)
      if (err /= 0) stop 'star_set_net failed'
      s%report_ierr = .false.
      s%stop_for_bad_nums = .false.
      s%solver_test_partials_k = -1
      s%initial_mass = 1.0d0
      s%initial_z = 0.02d0
      s%initial_y = 0.28d0
      s%kap_rq%Zbase = 0.02d0
   end subroutine init_bare_star

   subroutine alloc_nz_star(id, s, nz, do_v, do_u, do_rsp2, do_rti, do_w_div_wc, do_rot)
      integer, intent(in) :: id
      type(star_info), pointer :: s
      integer, intent(in) :: nz
      logical, intent(in) :: do_v, do_u, do_rsp2, do_rti, do_w_div_wc, do_rot
      integer :: err
      err = 0
      s%nz = nz
      s%nz_old = nz
      s%prev_mesh_nz = nz
      s%zero_when_allocate = .true.
      s%v_flag = do_v
      s%u_flag = do_u
      s%RSP2_flag = do_rsp2
      s%RTI_flag = do_rti
      s%w_div_wc_flag = do_w_div_wc
      s%rotation_flag = do_rot
      call set_var_info(s, err)
      if (err /= 0) stop 'set_var_info failed'
      call allocate_star_info_arrays(s, err)
      if (err /= 0) stop 'allocate_star_info_arrays failed'
      call alloc_star_info_old_arrays(s, err)
      if (err /= 0) stop 'alloc_star_info_old_arrays failed'
   end subroutine alloc_nz_star

   subroutine downsample_zams_to(id_src, s_src, nz_dst, id_dst, s_dst)
      integer, intent(in) :: id_src, nz_dst
      type(star_info), pointer, intent(in) :: s_src
      integer, intent(out) :: id_dst
      type(star_info), pointer, intent(out) :: s_dst
      integer :: nz_src, k, b, k0, k1, prev, max_idx, j, err
      integer :: bounds(nz_dst + 1)
      real(dp) :: lnp_min, lnp_max, target_lnp, dm_tot, vol_sum, lnt_sum, x_sum

      call init_bare_star(id_dst, s_dst, s_src%net_name)
      nz_src = s_src%nz
      lnp_min = s_src%lnPeos(1)
      lnp_max = s_src%lnPeos(nz_src)
      bounds(1) = 1
      prev = 1
      do b = 2, nz_dst
         target_lnp = lnp_min + dble(b - 1) * (lnp_max - lnp_min) / dble(nz_dst)
         max_idx = nz_src - (nz_dst - b)
         k1 = max_idx
         do k = prev + 1, max_idx
            if (s_src%lnPeos(k) >= target_lnp) then
               k1 = k
               exit
            end if
         end do
         bounds(b) = min(max(k1, prev + 1), max_idx)
         prev = bounds(b)
      end do
      bounds(nz_dst + 1) = nz_src + 1

      call alloc_nz_star(id_dst, s_dst, nz_dst, .false., .false., .false., .false., .false., .false.)
      s_dst%mstar = s_src%mstar
      s_dst%mstar_old = s_src%mstar
      s_dst%xmstar = s_src%xmstar
      s_dst%xmstar_old = s_src%xmstar
      s_dst%r_center = s_src%r_center
      s_dst%M_center = s_src%M_center
      s_dst%L_center = s_src%L_center
      s_dst%v_center = 0d0
      s_dst%dt = 1d2 * secyer
      s_dst%dt_next = s_dst%dt
      s_dst%dt_old = s_dst%dt
      s_dst%initial_z = s_src%initial_z
      s_dst%initial_y = s_src%initial_y

      do k = 1, nz_dst
         k0 = bounds(k)
         k1 = bounds(k + 1) - 1
         dm_tot = sum(s_src%dm(k0:k1))
         vol_sum = 0d0
         lnt_sum = 0d0
         do j = k0, k1
            vol_sum = vol_sum + s_src%dm(j) / max(math_exp(s_src%lnd(j)), 1d-30)
            lnt_sum = lnt_sum + s_src%dm(j) * s_src%lnT(j)
         end do
         s_dst%dq(k) = sum(s_src%dq(k0:k1))
         s_dst%lnd(k) = math_log(dm_tot / max(vol_sum, 1d-30))
         s_dst%rho(k) = math_exp(s_dst%lnd(k))
         s_dst%lnT(k) = lnt_sum / max(dm_tot, 1d-30)
         s_dst%T(k) = math_exp(s_dst%lnT(k))
         s_dst%lnR(k) = s_src%lnR(k0)
         s_dst%r(k) = math_exp(s_dst%lnR(k))
         s_dst%L(k) = s_src%L(k0)
         do j = 1, s_dst%species
            x_sum = sum(s_src%dm(k0:k1) * s_src%xa(j, k0:k1))
            s_dst%xa(j, k) = x_sum / max(dm_tot, 1d-30)
         end do
      end do
      call finish_compact_star(s_dst)
      err = 0
      call set_vars(s_dst, s_dst%dt, err)
      if (err /= 0) stop 'set_vars failed in downsample_zams_to'
      call init_start_state(s_dst)
      s_dst%xh_old(:, 1:nz_dst) = s_dst%xh(:, 1:nz_dst)
      s_dst%xa_old(:, 1:nz_dst) = s_dst%xa(:, 1:nz_dst)
      s_dst%dq_old(1:nz_dst) = s_dst%dq(1:nz_dst)
      s_dst%q_old(1:nz_dst) = s_dst%q(1:nz_dst)
   end subroutine downsample_zams_to

   subroutine init_start_state(s)
      type(star_info), pointer :: s
      integer :: nz, k, j
      nz = s%nz
      do k = 1, nz
         s%lnd_start(k) = s%lnd(k)
         s%rho_start(k) = s%rho(k)
         s%T_start(k) = s%T(k)
         s%lnT_start(k) = s%lnT(k)
         s%r_start(k) = s%r(k)
         s%rmid_start(k) = s%rmid(k)
         if (s%v_flag) s%v_start(k) = s%v(k)
         s%u_start(k) = s%u(k)
         s%csound_start(k) = s%csound(k)
         s%lnPeos_start(k) = s%lnPeos(k)
         s%Peos_start(k) = s%Peos(k)
         s%Peos_face_start(k) = s%Peos(k)
         s%lnPgas_start(k) = s%lnPgas(k)
         s%energy_start(k) = s%energy(k)
         s%lnR_start(k) = s%lnR(k)
         s%L_start(k) = s%L(k)
         s%omega_start(k) = s%omega(k)
         s%ye_start(k) = s%ye(k)
         s%j_rot_start(k) = s%j_rot(k)
         s%eps_nuc_start(k) = s%eps_nuc(k)
         s%non_nuc_neu_start(k) = s%non_nuc_neu(k)
         s%grada_start(k) = s%grada(k)
         s%chiT_start(k) = s%chiT(k)
         s%chiRho_start(k) = s%chiRho(k)
         s%cp_start(k) = s%cp(k)
         s%Cv_start(k) = s%Cv(k)
         s%dE_dRho_start(k) = s%dE_dRho(k)
         s%gam_start(k) = s%gam(k)
         s%lnS_start(k) = s%lnS(k)
         s%zbar_start(k) = s%zbar(k)
         s%mu_start(k) = s%mu(k)
         s%phase_start(k) = s%phase(k)
         s%latent_ddlnT_start(k) = s%latent_ddlnT(k)
         s%latent_ddlnRho_start(k) = s%latent_ddlnRho(k)
         s%opacity_start(k) = s%opacity(k)
         s%m_grav_start(k) = s%m_grav(k)
         do j = 1, s%species
            s%dxdt_nuc_start(j, k) = s%dxdt_nuc(j, k)
            s%xa_start(j, k) = s%xa(j, k)
         end do
         do j = 1, s%nvar_hydro
            s%xh_start(j, k) = s%xh(j, k)
         end do
      end do
      s%total_internal_energy_start = sum(s%dm(1:nz) * s%energy_start(1:nz))
      s%total_internal_energy_old = s%total_internal_energy_start
      s%total_energy_start = s%total_internal_energy_start
      s%total_energy_old = s%total_internal_energy_start
      if (s%RSP2_flag) then
         s%w_start(1:nz) = s%w(1:nz)
         s%Hp_face_start(1:nz) = s%Hp_face(1:nz)
         s%Lt_start(1:nz) = 0d0
      end if
      if (s%RTI_flag) then
         s%alpha_RTI_start(1:nz) = s%alpha_RTI(1:nz)
      end if
   end subroutine init_start_state

   subroutine finish_compact_star(s)
      use star_utils, only: set_qs, set_m_and_dm, set_dm_bar
      type(star_info), pointer :: s
      integer :: k, j, nz, err
      real(dp) :: r3_inner, dm_k, rho_k
      nz = s%nz
      call set_qs(s, nz, s%q, s%dq, err)
      call set_m_and_dm(s)
      call set_dm_bar(s, nz, s%dm, s%dm_bar)
      r3_inner = s%r_center**3
      do k = nz, 1, -1
         rho_k = s%rho(k)
         dm_k = s%dm(k)
         r3_inner = r3_inner + dm_k / ((4d0 / 3d0) * pi * rho_k)
         s%r(k) = r3_inner**(1d0 / 3d0)
         s%lnR(k) = math_log(s%r(k))
      end do
      do k = 1, nz
         s%rmid(k) = 0.5d0 * (s%r(k) + merge(s%r_center, s%r(min(k + 1, nz)), k == nz))
         s%cgrav(k) = standard_cgrav
         s%grav(k) = standard_cgrav * s%m(k) / (s%r(k) * s%r(k))
         s%xh(s%i_lnd, k) = s%lnd(k)
         s%xh(s%i_lnT, k) = s%lnT(k)
         s%xh(s%i_lnR, k) = s%lnR(k)
         s%xh(s%i_lum, k) = s%L(k)
      end do
      s%lnd_start(1:nz) = s%lnd(1:nz)
      s%lnT_start(1:nz) = s%lnT(1:nz)
      s%lnR_start(1:nz) = s%lnR(1:nz)
      s%L_start(1:nz) = s%L(1:nz)
      s%rho_start(1:nz) = s%rho(1:nz)
      s%T_start(1:nz) = s%T(1:nz)
      s%r_start(1:nz) = s%r(1:nz)
      s%xh_start(:, 1:nz) = s%xh(:, 1:nz)
      s%xa_start(:, 1:nz) = s%xa(:, 1:nz)
      if (associated(s%energy)) s%energy_start(1:nz) = s%energy(1:nz)
      if (associated(s%dm) .and. associated(s%energy_start)) &
         s%total_internal_energy_old = sum(s%dm(1:nz) * s%energy_start(1:nz))
   end subroutine finish_compact_star

   subroutine emit_star_inputs(cid, s, k_target)
      character(len=*), intent(in) :: cid
      type(star_info), pointer, intent(in) :: s
      integer, intent(in), optional :: k_target
      integer :: k, j, nz, sp, idx
      nz = s%nz
      sp = s%species
      call emit_int(cid, 'in', 'nz', nz)
      call emit_int(cid, 'in', 'species', sp)
      if (present(k_target)) call emit_int(cid, 'in', 'k0', k_target - 1)
      call emit_real(cid, 'in', 'dt', 'val', s%dt)
      call emit_real(cid, 'in', 'mstar', 'val', s%mstar)
      call emit_real(cid, 'in', 'xmstar', 'val', s%xmstar)
      call emit_real(cid, 'in', 'm_center', 'val', s%M_center)
      call emit_real(cid, 'in', 'r_center', 'val', s%r_center)
      call emit_real(cid, 'in', 'l_center', 'val', s%L_center)
      call emit_real(cid, 'in', 'v_center', 'val', s%v_center)
      do k = 1, nz
         call emit_real(cid, 'in', idx_name('q_', k - 1), 'val', s%q(k))
         call emit_real(cid, 'in', idx_name('dq_', k - 1), 'val', s%dq(k))
         call emit_real(cid, 'in', idx_name('m_', k - 1), 'val', s%m(k))
         call emit_real(cid, 'in', idx_name('dm_', k - 1), 'val', s%dm(k))
         call emit_real(cid, 'in', idx_name('dm_bar_', k - 1), 'val', s%dm_bar(k))
         call emit_real(cid, 'in', idx_name('lnd_', k - 1), 'val', s%lnd(k))
         call emit_real(cid, 'in', idx_name('lnT_', k - 1), 'val', s%lnT(k))
         call emit_real(cid, 'in', idx_name('lnR_', k - 1), 'val', s%lnR(k))
         call emit_real(cid, 'in', idx_name('r_', k - 1), 'val', s%r(k))
         call emit_real(cid, 'in', idx_name('L_', k - 1), 'val', s%L(k))
         call emit_real(cid, 'in', idx_name('rho_', k - 1), 'val', s%rho(k))
         call emit_real(cid, 'in', idx_name('T_', k - 1), 'val', s%T(k))
         call emit_real(cid, 'in', idx_name('peos_', k - 1), 'val', s%Peos(k))
         call emit_real(cid, 'in', idx_name('lnpeos_', k - 1), 'val', s%lnPeos(k))
         call emit_real(cid, 'in', idx_name('opacity_', k - 1), 'val', s%opacity(k))
         call emit_real(cid, 'in', idx_name('cgrav_', k - 1), 'val', s%cgrav(k))
         call emit_real(cid, 'in', idx_name('grav_', k - 1), 'val', s%grav(k))
      end do
      idx = 0
      do k = 1, nz
         do j = 1, sp
            call emit_real(cid, 'in', idx_name('xa_', idx), 'val', s%xa(j, k))
            idx = idx + 1
         end do
      end do
   end subroutine emit_star_inputs

   ! =======================================================================
   ! Group A: auto_diff_support + tdc_hydro wrappers + rsp2_ad + star_ad
   ! =======================================================================
   subroutine emit_auto_diff_cases()
      integer :: id, k, nz, j, err, nvar
      type(star_info), pointer :: s
      type(auto_diff_real_star_order1) :: ad, ad_shift_p1, ad_shift_m1, ad_wrap
      real(dp) :: val_u, d_arr(33), alfa, beta, eq_div_w_out, uq_out, saved_hp(6)
      character(len=32) :: cid

      call init_bare_star(id, s, 'basic.net')
      nz = 6
      call alloc_nz_star(id, s, nz, .true., .true., .true., .false., .true., .true.)
      s%dt = 1.0d4
      s%mstar = msun
      s%xmstar = msun
      s%M_center = 0.0d0
      s%r_center = 1.5d9
      s%v_center = 1.2d5
      s%L_center = 2.0d32

      do k = 1, nz
         s%dq(k) = (1.0d0 + 0.1d0 * dble(k)) / 8.1d0
         s%T(k) = 1.0d6 * (1.0d0 + 0.4d0 * dble(k))
         s%lnT(k) = math_log(s%T(k))
         s%rho(k) = 0.5d0 * dble(k)
         s%lnd(k) = math_log(s%rho(k))
         s%rho_start(k) = s%rho(k) * 0.97d0
         s%lnd_start(k) = math_log(s%rho_start(k))
         s%r(k) = 6.0d10 - 0.5d10 * dble(k - 1)
         s%lnR(k) = math_log(s%r(k))
         s%r_start(k) = s%r(k) * 0.99d0
         s%L(k) = 3.0d33 - 2.0d32 * dble(k - 1)
         s%L_start(k) = s%L(k) * 0.98d0
         s%v(k) = 1.5d5 * dble(k)
         s%v_start(k) = s%v(k) * 0.95d0
         s%u(k) = -2.2d5 * dble(k)
         s%u_start(k) = s%u(k) * 0.96d0
         s%u_face_ad(k) = 1.1d5 * dble(k)
         s%u_face_ad(k)%d1Array(i_v_00) = 0.5d0 * dble(k)
         s%u_face_ad(k)%d1Array(i_lnR_00) = 1.0d2 * dble(k)
         s%w(k) = 3.0d4 * dble(k)
         s%w_start(k) = s%w(k) * 0.92d0
         s%Hp_face(k) = 2.0d9 * dble(k)
         s%scale_height(k) = 2.1d9 * dble(k)
         s%w_div_w_crit_roche(k) = 0.1d0 * dble(k)
         s%j_rot(k) = 1.0d15 * dble(k)
         s%i_rot(k) = 1.0d22 * dble(k)
         s%omega(k) = 2.0d-5 * dble(k)
         s%dxh_lnd(k) = 0.01d0 * dble(k)
         s%dxh_lnT(k) = -0.02d0 * dble(k)
         s%dxh_lnR(k) = 0.005d0 * dble(k)
         s%dxh_v(k) = 100.0d0 * dble(k)
         s%dxh_u(k) = -120.0d0 * dble(k)
         s%fp_rot(k) = 0.99d0
         s%ft_rot(k) = 0.98d0

         s%opacity(k) = 0.4d0 + 0.05d0 * dble(k)
         s%d_opacity_dlnd(k) = 0.12d0 * dble(k)
         s%d_opacity_dlnT(k) = -0.35d0 * dble(k)
         s%lnS(k) = 18.0d0 + 0.1d0 * dble(k)
         s%entropy(k) = math_exp(s%lnS(k))
         s%d_eos_dlnd(i_lnS, k) = -0.25d0
         s%d_eos_dlnT(i_lnS, k) = 1.5d0
         s%dS_dRho_for_partials(k) = s%d_eos_dlnd(i_lnS, k) * s%entropy(k) / s%rho(k)
         s%dS_dT_for_partials(k) = s%d_eos_dlnT(i_lnS, k) * s%entropy(k) / s%T(k)
         s%energy(k) = 1.0d14 * dble(k)
         s%lnE(k) = math_log(s%energy(k))
         s%d_eos_dlnd(i_lnE, k) = 0.15d0
         s%d_eos_dlnT(i_lnE, k) = 1.1d0
         s%dE_dRho_for_partials(k) = s%d_eos_dlnd(i_lnE, k) * s%energy(k) / s%rho(k)
         s%Cv_for_partials(k) = s%d_eos_dlnT(i_lnE, k) * s%energy(k) / s%T(k)
         s%Peos(k) = 1.0d15 * dble(k)
         s%lnPeos(k) = math_log(s%Peos(k))
         s%chiRho_for_partials(k) = 1.02d0
         s%chiT_for_partials(k) = 1.15d0
         s%d_eos_dlnd(i_lnPgas, k) = 1.01d0
         s%d_eos_dlnT(i_lnPgas, k) = 1.12d0
         s%chiRho(k) = 1.02d0
         s%chiT(k) = 1.15d0
         s%cp(k) = 2.0d8 * dble(k)
         s%grada(k) = 0.25d0 + 0.01d0 * dble(k)
         s%gamma1(k) = 1.65d0
         s%latent_ddlnT(k) = 1.0d-4 * dble(k)
         s%latent_ddlnRho(k) = -2.0d-4 * dble(k)
         s%d_eos_dlnd(:, k) = 0.05d0
         s%d_eos_dlnT(:, k) = 0.08d0
         s%d_eos_dlnd(i_lnS, k) = -0.25d0
         s%d_eos_dlnT(i_lnS, k) = 1.5d0
         s%d_eos_dlnd(i_lnE, k) = 0.15d0
         s%d_eos_dlnT(i_lnE, k) = 1.1d0
         s%cgrav(k) = standard_cgrav
         s%m(k) = msun * (1.0d0 - 0.1d0 * dble(k - 1))
         s%m_grav(k) = s%m(k)
         s%dm(k) = 0.1d0 * msun
         s%dm_bar(k) = 0.1d0 * msun
         s%Pgas(k) = 0.9d0 * s%Peos(k)
         s%Prad(k) = 0.1d0 * s%Peos(k)
      end do

      cid = 'ad_wrappers_all'
      call emit_int(cid, 'in', 'nz', nz)
      call emit_real(cid, 'in', 'mstar', 'val', s%mstar)
      call emit_real(cid, 'in', 'm_center', 'val', s%M_center)
      call emit_real(cid, 'in', 'r_center', 'val', s%r_center)
      call emit_real(cid, 'in', 'v_center', 'val', s%v_center)
      call emit_real(cid, 'in', 'l_center', 'val', s%L_center)
      do k = 1, nz
         call emit_real(cid, 'in', idx_name('dq_', k - 1), 'val', s%dq(k))
         call emit_real(cid, 'in', idx_name('T_', k - 1), 'val', s%T(k))
         call emit_real(cid, 'in', idx_name('lnT_', k - 1), 'val', s%lnT(k))
         call emit_real(cid, 'in', idx_name('rho_', k - 1), 'val', s%rho(k))
         call emit_real(cid, 'in', idx_name('lnd_', k - 1), 'val', s%lnd(k))
         call emit_real(cid, 'in', idx_name('rho_start_', k - 1), 'val', s%rho_start(k))
         call emit_real(cid, 'in', idx_name('lnd_start_', k - 1), 'val', s%lnd_start(k))
         call emit_real(cid, 'in', idx_name('r_', k - 1), 'val', s%r(k))
         call emit_real(cid, 'in', idx_name('lnR_', k - 1), 'val', s%lnR(k))
         call emit_real(cid, 'in', idx_name('r_start_', k - 1), 'val', s%r_start(k))
         call emit_real(cid, 'in', idx_name('L_', k - 1), 'val', s%L(k))
         call emit_real(cid, 'in', idx_name('L_start_', k - 1), 'val', s%L_start(k))
         call emit_real(cid, 'in', idx_name('v_', k - 1), 'val', s%v(k))
         call emit_real(cid, 'in', idx_name('v_start_', k - 1), 'val', s%v_start(k))
         call emit_real(cid, 'in', idx_name('u_', k - 1), 'val', s%u(k))
         call emit_real(cid, 'in', idx_name('u_start_', k - 1), 'val', s%u_start(k))
         call emit_real(cid, 'in', idx_name('w_', k - 1), 'val', s%w(k))
         call emit_real(cid, 'in', idx_name('w_start_', k - 1), 'val', s%w_start(k))
         call emit_real(cid, 'in', idx_name('Hp_', k - 1), 'val', s%Hp_face(k))
         call emit_real(cid, 'in', idx_name('scale_height_', k - 1), 'val', s%scale_height(k))
         call emit_real(cid, 'in', idx_name('w_div_wc_', k - 1), 'val', s%w_div_w_crit_roche(k))
         call emit_real(cid, 'in', idx_name('j_rot_', k - 1), 'val', s%j_rot(k))
         call emit_real(cid, 'in', idx_name('i_rot_', k - 1), 'val', s%i_rot(k)%val)
         call emit_real(cid, 'in', idx_name('omega_', k - 1), 'val', s%omega(k))
         call emit_real(cid, 'in', idx_name('dxh_lnd_', k - 1), 'val', s%dxh_lnd(k))
         call emit_real(cid, 'in', idx_name('dxh_lnT_', k - 1), 'val', s%dxh_lnT(k))
         call emit_real(cid, 'in', idx_name('dxh_lnR_', k - 1), 'val', s%dxh_lnR(k))
         call emit_real(cid, 'in', idx_name('dxh_v_', k - 1), 'val', s%dxh_v(k))
         call emit_real(cid, 'in', idx_name('dxh_u_', k - 1), 'val', s%dxh_u(k))
         call emit_real(cid, 'in', idx_name('opacity_', k - 1), 'val', s%opacity(k))
         call emit_real(cid, 'in', idx_name('d_opacity_dlnd_', k - 1), 'val', s%d_opacity_dlnd(k))
         call emit_real(cid, 'in', idx_name('d_opacity_dlnT_', k - 1), 'val', s%d_opacity_dlnT(k))
         call emit_real(cid, 'in', idx_name('lnS_', k - 1), 'val', s%lnS(k))
         call emit_real(cid, 'in', idx_name('entropy_', k - 1), 'val', s%entropy(k))
         call emit_real(cid, 'in', idx_name('energy_', k - 1), 'val', s%energy(k))
         call emit_real(cid, 'in', idx_name('lnE_', k - 1), 'val', s%lnE(k))
         call emit_real(cid, 'in', idx_name('dE_dRho_fp_', k - 1), 'val', s%dE_dRho_for_partials(k))
         call emit_real(cid, 'in', idx_name('Cv_fp_', k - 1), 'val', s%Cv_for_partials(k))
         call emit_real(cid, 'in', idx_name('Peos_', k - 1), 'val', s%Peos(k))
         call emit_real(cid, 'in', idx_name('lnPeos_', k - 1), 'val', s%lnPeos(k))
         call emit_real(cid, 'in', idx_name('chiRho_', k - 1), 'val', s%chiRho(k))
         call emit_real(cid, 'in', idx_name('chiT_', k - 1), 'val', s%chiT(k))
         call emit_real(cid, 'in', idx_name('cp_', k - 1), 'val', s%cp(k))
         call emit_real(cid, 'in', idx_name('grada_', k - 1), 'val', s%grada(k))
         call emit_real(cid, 'in', idx_name('gamma1_', k - 1), 'val', s%gamma1(k))
         call emit_real(cid, 'in', idx_name('latent_T_', k - 1), 'val', s%latent_ddlnT(k))
         call emit_real(cid, 'in', idx_name('latent_R_', k - 1), 'val', s%latent_ddlnRho(k))
         call emit_real(cid, 'in', idx_name('m_', k - 1), 'val', s%m(k))
         call emit_real(cid, 'in', idx_name('dm_', k - 1), 'val', s%dm(k))
      end do

      ! Test wrap + unwrap + shift_m1 + shift_p1 directly
      call wrap(ad_wrap, 42.5d0, &
         1.1d0, 1.2d0, 1.3d0, 2.1d0, 2.2d0, 2.3d0, 3.1d0, 3.2d0, 3.3d0, &
         4.1d0, 4.2d0, 4.3d0, 5.1d0, 5.2d0, 5.3d0, 6.1d0, 6.2d0, 6.3d0, &
         7.1d0, 7.2d0, 7.3d0, 8.1d0, 8.2d0, 8.3d0, 9.1d0, 9.2d0, 9.3d0, &
         10.1d0, 10.2d0, 10.3d0, 11.1d0, 11.2d0, 11.3d0)
      call emit_ad33(cid, 'wrap_full', ad_wrap)
      call unwrap(ad_wrap, val_u, &
         d_arr(1), d_arr(2), d_arr(3), d_arr(4), d_arr(5), d_arr(6), &
         d_arr(7), d_arr(8), d_arr(9), d_arr(10), d_arr(11), d_arr(12), &
         d_arr(13), d_arr(14), d_arr(15), d_arr(16), d_arr(17), d_arr(18), &
         d_arr(19), d_arr(20), d_arr(21), d_arr(22), d_arr(23), d_arr(24), &
         d_arr(25), d_arr(26), d_arr(27), d_arr(28), d_arr(29), d_arr(30), &
         d_arr(31), d_arr(32), d_arr(33))
      call emit_real(cid, 'out', 'unwrap_full', 'val', val_u)
      do j = 1, 33
         call emit_real(cid, 'out', 'unwrap_full', idx_name('d', j - 1), d_arr(j))
      end do
      call wrap(ad, -3.25d0, &
         0d0, 0.25d0, 0d0, 0d0, -0.5d0, 0d0, 0d0, 0d0, 0d0, &
         0d0, 0.75d0, 0d0, 0d0, 0d0, 0d0, 0d0, 1.5d0, 0d0, &
         0d0, 0d0, 0d0, 0d0, 0d0, 0d0, 0d0, 0d0, 0d0, 0d0, 0d0, 0d0, 0d0, 0d0, 0d0)
      call emit_ad24_mapped(cid, 'wrap_surf_bc_test', ad)
      ad_shift_m1 = shift_m1(ad_wrap)
      ad_shift_p1 = shift_p1(ad_wrap)
      call emit_ad33(cid, 'shift_m1', ad_shift_m1)
      call emit_ad33(cid, 'shift_p1', ad_shift_p1)
      call emit_ad24_mapped(cid, 'shift24_m1', ad_shift_m1)
      call emit_ad24_mapped(cid, 'shift24_p1', ad_shift_p1)

      ! Emit interior (k=3) and boundary (k=1, k=6) wrappers
      k = 3
      call get_face_weights_ad_support(s, k, alfa, beta)
      call emit_real(cid, 'out', 'face_weights_k3', 'alfa', alfa)
      call emit_real(cid, 'out', 'face_weights_k3', 'beta', beta)
      call emit_real(cid, 'out', 'get_etrb_k3', 'val', get_etrb(s, k))
      call emit_real(cid, 'out', 'get_etrb_start_k3', 'val', get_etrb_start(s, k))
      call emit_real(cid, 'out', 'get_w_k3', 'val', get_w(s, k))
      call emit_real(cid, 'out', 'get_w_start_k3', 'val', get_w_start(s, k))
      saved_hp(1:nz) = s%scale_height(1:nz)
      s%scale_height(1:nz) = s%Hp_face(1:nz)
      s%okay_to_set_mixing_info = .true.
      call set_mixing_info(s, .true., err)
      if (err /= 0) stop 'set_mixing_info failed in ad_wrappers_all'
      call emit_real(cid, 'out', 'get_rsp2_cv_k1', 'val', s%conv_vel(1))
      call emit_real(cid, 'out', 'get_rsp2_cv_k3', 'val', s%conv_vel(3))
      s%scale_height(1:nz) = saved_hp(1:nz)

      call emit_ad33(cid, 'wrap_T_m1_k3', wrap_T_m1(s, k))
      call emit_ad33(cid, 'wrap_T_00_k3', wrap_T_00(s, k))
      call emit_ad33(cid, 'wrap_T_p1_k3', wrap_T_p1(s, k))
      call emit_ad33(cid, 'wrap_T_m1_k1', wrap_T_m1(s, 1))
      call emit_ad33(cid, 'wrap_T_p1_k6', wrap_T_p1(s, nz))
      call emit_ad33(cid, 'wrap_lnT_m1_k3', wrap_lnT_m1(s, k))
      call emit_ad33(cid, 'wrap_lnT_00_k3', wrap_lnT_00(s, k))
      call emit_ad33(cid, 'wrap_lnT_p1_k3', wrap_lnT_p1(s, k))
      call emit_ad33(cid, 'wrap_dxh_lnT_k3', wrap_dxh_lnT(s, k))

      call emit_ad24_mapped(cid, 'wrap_d_00_k3', wrap_d_00(s, k))
      call emit_ad24_mapped(cid, 'wrap_d_m1_k3', wrap_d_m1(s, k))
      call emit_ad33(cid, 'wrap_d_p1_k3', wrap_d_p1(s, k))
      call emit_ad33(cid, 'wrap_d_m1_start_k3', wrap_d_m1_start(s, k))
      call emit_ad33(cid, 'wrap_d_00_start_k3', wrap_d_00_start(s, k))
      call emit_ad33(cid, 'wrap_d_p1_start_k3', wrap_d_p1_start(s, k))
      call emit_ad33(cid, 'wrap_lnd_m1_k3', wrap_lnd_m1(s, k))
      call emit_ad33(cid, 'wrap_lnd_00_k3', wrap_lnd_00(s, k))
      call emit_ad33(cid, 'wrap_lnd_p1_k3', wrap_lnd_p1(s, k))
      call emit_ad33(cid, 'wrap_dxh_lnd_k3', wrap_dxh_lnd(s, k))

      call emit_ad33(cid, 'wrap_w_m1_k3', wrap_w_m1(s, k))
      call emit_ad33(cid, 'wrap_w_m1_k1', wrap_w_m1(s, 1))
      call emit_ad33(cid, 'wrap_w_00_k3', wrap_w_00(s, k))
      call emit_ad33(cid, 'wrap_w_p1_k3', wrap_w_p1(s, k))
      call emit_ad33(cid, 'wrap_etrb_m1_k3', wrap_etrb_m1(s, k))
      call emit_ad33(cid, 'wrap_etrb_00_k3', wrap_etrb_00(s, k))
      call emit_ad33(cid, 'wrap_etrb_p1_k3', wrap_etrb_p1(s, k))
      call emit_ad33(cid, 'wrap_kap_m1_k3', wrap_kap_m1(s, k))
      call emit_ad33(cid, 'wrap_kap_00_k3', wrap_kap_00(s, k))
      call emit_ad33(cid, 'wrap_kap_p1_k3', wrap_kap_p1(s, k))
      call emit_ad33(cid, 'wrap_s_m1_k3', wrap_s_m1(s, k))
      call emit_ad33(cid, 'wrap_s_00_k3', wrap_s_00(s, k))
      call emit_ad33(cid, 'wrap_s_p1_k3', wrap_s_p1(s, k))
      call emit_ad33(cid, 'wrap_e_m1_k3', wrap_e_m1(s, k))
      call emit_ad24_mapped(cid, 'wrap_e_00_k3', wrap_e_00(s, k))
      call emit_ad33(cid, 'wrap_e_p1_k3', wrap_e_p1(s, k))
      call emit_ad24_mapped(cid, 'wrap_Peos_00_k3', wrap_Peos_00(s, k))
      call emit_ad24_mapped(cid, 'wrap_Peos_m1_k3', wrap_Peos_m1(s, k))
      call emit_ad33(cid, 'wrap_Peos_p1_k3', wrap_Peos_p1(s, k))
      call emit_ad33(cid, 'wrap_lnPeos_m1_k3', wrap_lnPeos_m1(s, k))
      call emit_ad33(cid, 'wrap_lnPeos_00_k3', wrap_lnPeos_00(s, k))
      call emit_ad33(cid, 'wrap_lnPeos_p1_k3', wrap_lnPeos_p1(s, k))
      call emit_ad33(cid, 'wrap_ChiRho_p1_k3', wrap_ChiRho_p1(s, k))
      call emit_ad33(cid, 'wrap_ChiT_p1_k3', wrap_ChiT_p1(s, k))
      call emit_ad33(cid, 'wrap_Cp_p1_k3', wrap_Cp_p1(s, k))
      call emit_ad33(cid, 'wrap_grad_ad_p1_k3', wrap_grad_ad_p1(s, k))
      call emit_ad33(cid, 'wrap_ChiRho_m1_k3', wrap_ChiRho_m1(s, k))
      call emit_ad33(cid, 'wrap_ChiRho_m1_k1', wrap_ChiRho_m1(s, 1))
      call emit_ad33(cid, 'wrap_ChiT_m1_k3', wrap_ChiT_m1(s, k))
      call emit_ad33(cid, 'wrap_ChiT_m1_k1', wrap_ChiT_m1(s, 1))
      call emit_ad33(cid, 'wrap_Cp_m1_k3', wrap_Cp_m1(s, k))
      call emit_ad33(cid, 'wrap_Cp_m1_k1', wrap_Cp_m1(s, 1))
      call emit_ad33(cid, 'wrap_grad_ad_m1_k3', wrap_grad_ad_m1(s, k))
      call emit_ad33(cid, 'wrap_grad_ad_m1_k1', wrap_grad_ad_m1(s, 1))
      call emit_ad33(cid, 'wrap_gamma1_m1_k3', wrap_gamma1_m1(s, k))
      call emit_ad33(cid, 'wrap_gamma1_00_k3', wrap_gamma1_00(s, k))
      call emit_ad33(cid, 'wrap_gamma1_p1_k3', wrap_gamma1_p1(s, k))
      call emit_ad33(cid, 'wrap_latent_T_m1_k3', wrap_latent_ddlnT_m1(s, k))
      call emit_ad33(cid, 'wrap_latent_T_00_k3', wrap_latent_ddlnT_00(s, k))
      call emit_ad33(cid, 'wrap_latent_T_p1_k3', wrap_latent_ddlnT_p1(s, k))
      call emit_ad33(cid, 'wrap_latent_R_m1_k3', wrap_latent_ddlnRho_m1(s, k))
      call emit_ad33(cid, 'wrap_latent_R_00_k3', wrap_latent_ddlnRho_00(s, k))
      call emit_ad33(cid, 'wrap_latent_R_p1_k3', wrap_latent_ddlnRho_p1(s, k))

      call emit_ad33(cid, 'wrap_L_m1_k3', wrap_L_m1(s, k))
      call emit_ad33(cid, 'wrap_L_00_k3', wrap_L_00(s, k))
      call emit_ad33(cid, 'wrap_L_p1_k3', wrap_L_p1(s, k))
      call emit_ad24_mapped(cid, 'wrap_r_00_k3', wrap_r_00(s, k))
      call emit_ad33(cid, 'wrap_lnR_m1_k3', wrap_lnR_m1(s, k))
      call emit_ad33(cid, 'wrap_lnR_00_k3', wrap_lnR_00(s, k))
      call emit_ad33(cid, 'wrap_lnR_p1_k3', wrap_lnR_p1(s, k))
      call emit_ad33(cid, 'wrap_dxh_lnR_k3', wrap_dxh_lnR(s, k))
      call emit_ad33(cid, 'wrap_dxh_v_face_k3', wrap_dxh_v_face(s, k))
      call emit_ad33(cid, 'wrap_geff_face_k3', wrap_geff_face(s, k))
      call emit_ad33(cid, 'wrap_dxh_u_face_k3', wrap_dxh_u_face(s, k))
      call emit_ad33(cid, 'wrap_u_face_m1_k3', wrap_u_face_m1(s, k))
      call emit_ad33(cid, 'wrap_u_face_00_k3', wrap_u_face_00(s, k))
      call emit_ad33(cid, 'wrap_u_face_p1_k3', wrap_u_face_p1(s, k))
      call emit_ad33(cid, 'wrap_u_p1_k3', wrap_u_p1(s, k))
      call emit_ad33(cid, 'wrap_Hp_m1_k3', wrap_Hp_m1(s, k))
      call emit_ad33(cid, 'wrap_Hp_00_k3', wrap_Hp_00(s, k))
      call emit_ad33(cid, 'wrap_Hp_p1_k3', wrap_Hp_p1(s, k))
      call emit_ad33(cid, 'wrap_Hp_p1_k6', wrap_Hp_p1(s, nz))
      call emit_ad33(cid, 'wrap_w_div_wc_m1_k3', wrap_w_div_wc_m1(s, k))
      call emit_ad33(cid, 'wrap_w_div_wc_00_k3', wrap_w_div_wc_00(s, k))
      call emit_ad33(cid, 'wrap_w_div_wc_p1_k3', wrap_w_div_wc_p1(s, k))
      call emit_ad33(cid, 'wrap_jrot_m1_k3', wrap_jrot_m1(s, k))
      call emit_ad33(cid, 'wrap_jrot_00_k3', wrap_jrot_00(s, k))
      call emit_ad33(cid, 'wrap_jrot_p1_k3', wrap_jrot_p1(s, k))
      call emit_ad33(cid, 'wrap_omega_m1_k3', wrap_omega_m1(s, k))
      call emit_ad33(cid, 'wrap_omega_00_k3', wrap_omega_00(s, k))
      call emit_ad33(cid, 'wrap_omega_p1_k3', wrap_omega_p1(s, k))
      call emit_ad33(cid, 'wrap_xtra1_m1_k3', wrap_xtra1_m1(s, k))
      call emit_ad33(cid, 'wrap_xtra1_00_k3', wrap_xtra1_00(s, k))
      call emit_ad33(cid, 'wrap_xtra1_p1_k3', wrap_xtra1_p1(s, k))
      call emit_ad33(cid, 'wrap_xtra2_m1_k3', wrap_xtra2_m1(s, k))
      call emit_ad33(cid, 'wrap_xtra2_00_k3', wrap_xtra2_00(s, k))
      call emit_ad33(cid, 'wrap_xtra2_p1_k3', wrap_xtra2_p1(s, k))

      ! tdc_hydro AD wrappers (time centering .false. then .true.)
      s%using_velocity_time_centering = .false.
      call emit_ad24_mapped(cid, 'tdc_wrap_r_m1_k3', wrap_r_m1(s, k))
      call emit_ad24_mapped(cid, 'tdc_wrap_r_p1_k3', wrap_r_p1(s, k))
      call emit_ad24_mapped(cid, 'tdc_wrap_v_00_k3', wrap_v_00(s, k))
      call emit_ad24_mapped(cid, 'tdc_wrap_v_m1_k3', wrap_v_m1(s, k))
      call emit_ad24_mapped(cid, 'tdc_wrap_v_p1_k3', wrap_v_p1(s, k))
      call emit_ad24_mapped(cid, 'tdc_wrap_u_00_k3', wrap_u_00(s, k))
      call emit_ad24_mapped(cid, 'tdc_wrap_u_m1_k3', wrap_u_m1(s, k))
      call emit_ad24_mapped(cid, 'tdc_otc_off_r_m1_k3', wrap_opt_time_center_r_m1(s, k))
      call emit_ad24_mapped(cid, 'tdc_otc_off_r_00_k3', wrap_opt_time_center_r_00(s, k))
      call emit_ad24_mapped(cid, 'tdc_otc_off_r_p1_k3', wrap_opt_time_center_r_p1(s, k))
      call emit_ad24_mapped(cid, 'tdc_otc_off_v_m1_k3', wrap_opt_time_center_v_m1(s, k))
      call emit_ad24_mapped(cid, 'tdc_otc_off_v_00_k3', wrap_opt_time_center_v_00(s, k))
      call emit_ad24_mapped(cid, 'tdc_otc_off_v_p1_k3', wrap_opt_time_center_v_p1(s, k))
      call emit_ad24_mapped(cid, 'tdc_otc_off_u_m1_k3', wrap_opt_time_center_u_m1(s, k))
      call emit_ad24_mapped(cid, 'tdc_otc_off_u_00_k3', wrap_opt_time_center_u_00(s, k))
      call emit_ad33(cid, 'otc_off_u_p1_k3', wrap_opt_time_center_u_p1(s, k))

      s%using_velocity_time_centering = .true.
      call emit_ad24_mapped(cid, 'tdc_otc_on_r_m1_k3', wrap_opt_time_center_r_m1(s, k))
      call emit_ad24_mapped(cid, 'tdc_otc_on_r_00_k3', wrap_opt_time_center_r_00(s, k))
      call emit_ad24_mapped(cid, 'tdc_otc_on_r_p1_k3', wrap_opt_time_center_r_p1(s, k))
      call emit_ad24_mapped(cid, 'tdc_otc_on_v_m1_k3', wrap_opt_time_center_v_m1(s, k))
      call emit_ad24_mapped(cid, 'tdc_otc_on_v_00_k3', wrap_opt_time_center_v_00(s, k))
      call emit_ad24_mapped(cid, 'tdc_otc_on_v_p1_k3', wrap_opt_time_center_v_p1(s, k))
      call emit_ad24_mapped(cid, 'tdc_otc_on_u_m1_k3', wrap_opt_time_center_u_m1(s, k))
      call emit_ad24_mapped(cid, 'tdc_otc_on_u_00_k3', wrap_opt_time_center_u_00(s, k))
      call emit_ad33(cid, 'otc_on_u_p1_k3', wrap_opt_time_center_u_p1(s, k))

      ! Exercise remaining 12 auto_diff_support wrappers used by hydro_rsp2 (`rsp2_ad.rs`)
      ! on a real RSP2 cell/face model using set_RSP2_vars + do1_rsp2_Hp_eqn + do1_turbulent_energy_eqn
      call starlib_free(id, err)
      call emit_rsp2_ad_case()
   end subroutine emit_auto_diff_cases

   subroutine emit_rsp2_ad_case()
      integer :: id_z, id_r, nz, k, j, err, nvar
      type(star_info), pointer :: s_z, s_r
      real(dp), allocatable, target :: eq_lblk(:), eq_dblk(:), eq_ublk(:)
      type(auto_diff_real_star_order1) :: hp_ad
      character(len=32) :: cid

      call init_bare_star(id_z, s_z, 'basic.net')
      call star_load_zams(id_z, err)
      if (err /= 0) stop 'star_load_zams failed in emit_rsp2_ad_case'
      call downsample_zams_to(id_z, s_z, 8, id_r, s_r)
      call starlib_free(id_z, err)

      ! Rebuild with RSP2_flag enabled
      nz = s_r%nz
      s_r%RSP2_nz = nz
      s_r%RSP2_remesh_when_load = .false.
      s_r%have_mlt_vc = .true.
      call star_set_RSP2_flag(id_r, .true., err)
      if (err /= 0) stop 'star_set_RSP2_flag failed'
      s_r%mixing_length_alpha = 1.5d0
      s_r%RSP_alfap = 1.0d0
      s_r%RSP_alfas = 1.0d0
      s_r%RSP_alfac = 1.0d0
      s_r%RSP_alfam = 1.0d0
      s_r%RSP_alfat = 1.0d0
      s_r%RSP_alfad = 1.0d0
      s_r%RSP2_alfap = 1.0d0
      s_r%RSP2_alfam = 1.0d0
      s_r%RSP2_alfat = 1.0d0
      s_r%RSP2_alfad = 1.0d0
      s_r%dedt_eqn_r_scale = -1.0d0
      s_r%RSP2_use_L_eqn_at_surface = .true.
      s_r%RSP2_assume_HSE = .false.
      s_r%RSP2_nz_div_IBOTOM = 4
      do k = 1, nz
         s_r%w(k) = 1.0d4 * dble(k)
         s_r%xh(s_r%i_w, k) = s_r%w(k)
         s_r%w_start(k) = s_r%w(k) * 0.95d0
         s_r%xh_start(s_r%i_w, k) = s_r%w_start(k)
         s_r%Hp_face(k) = s_r%scale_height(k)
         s_r%xh(s_r%i_Hp, k) = s_r%Hp_face(k)
         s_r%xh_start(s_r%i_Hp, k) = s_r%Hp_face(k)
      end do
      err = 0
      call set_vars(s_r, s_r%dt, err)
      if (err /= 0) stop 'set_vars failed for rsp2'
      s_r%L_start(1:nz) = s_r%L(1:nz)
      s_r%lnd_start(1:nz) = s_r%lnd(1:nz)
      s_r%rho_start(1:nz) = s_r%rho(1:nz)
      s_r%r_start(1:nz) = s_r%r(1:nz)
      s_r%energy_start(1:nz) = s_r%energy(1:nz)
      s_r%total_internal_energy_old = sum(s_r%dm(1:nz) * s_r%energy_start(1:nz))
      s_r%Lt_start(1:nz) = 0d0
      do k = 1, nz
         s_r%w_start(k) = s_r%w(k) * 0.95d0
      end do

      nvar = s_r%nvar_hydro
      allocate(s_r%equ1(nvar * nz), eq_lblk(nvar * nvar * nz), eq_dblk(nvar * nvar * nz), eq_ublk(nvar * nvar * nz))
      s_r%equ(1:nvar, 1:nz) => s_r%equ1(1:nvar * nz)
      s_r%lblk(1:nvar, 1:nvar, 1:nz) => eq_lblk(1:nvar * nvar * nz)
      s_r%dblk(1:nvar, 1:nvar, 1:nz) => eq_dblk(1:nvar * nvar * nz)
      s_r%ublk(1:nvar, 1:nvar, 1:nz) => eq_ublk(1:nvar * nvar * nz)
      s_r%equ1 = 0d0
      eq_lblk = 0d0
      eq_dblk = 0d0
      eq_ublk = 0d0
      s_r%x_scale = 1d0

      cid = 'rsp2_ad_wrappers'
      call emit_star_inputs(cid, s_r)
      call emit_real(cid, 'in', 'total_internal_energy_old', 'val', s_r%total_internal_energy_old)
      call emit_int(cid, 'in', 'nvar', nvar)
      do k = 1, nz
         call emit_real(cid, 'in', idx_name('energy_start_', k - 1), 'val', s_r%energy_start(k))
         call emit_real(cid, 'in', idx_name('rho_start_', k - 1), 'val', s_r%rho_start(k))
         call emit_real(cid, 'in', idx_name('csound_', k - 1), 'val', s_r%csound(k))
         call emit_real(cid, 'in', idx_name('w_', k - 1), 'val', s_r%w(k))
         call emit_real(cid, 'in', idx_name('w_start_', k - 1), 'val', s_r%w_start(k))
         call emit_real(cid, 'in', idx_name('hp_face_', k - 1), 'val', s_r%Hp_face(k))
         call emit_real(cid, 'in', idx_name('l_start_', k - 1), 'val', s_r%L_start(k))
         call emit_real(cid, 'in', idx_name('lnd_start_', k - 1), 'val', s_r%lnd_start(k))
         call emit_real(cid, 'in', idx_name('r_start_', k - 1), 'val', s_r%r_start(k))
         call emit_real(cid, 'in', idx_name('lnpeos_00_', k - 1), 'val', s_r%lnPeos(k))
         call emit_real(cid, 'in', idx_name('chiRho_', k - 1), 'val', s_r%chiRho(k))
         call emit_real(cid, 'in', idx_name('chiT_', k - 1), 'val', s_r%chiT(k))
         call emit_real(cid, 'in', idx_name('cp_', k - 1), 'val', s_r%cp(k))
         call emit_real(cid, 'in', idx_name('grada_', k - 1), 'val', s_r%grada(k))
         call emit_real(cid, 'in', idx_name('d_chiRho_dlnd_', k - 1), 'val', s_r%d_eos_dlnd(4, k))
         call emit_real(cid, 'in', idx_name('d_chiRho_dlnT_', k - 1), 'val', s_r%d_eos_dlnT(4, k))
         call emit_real(cid, 'in', idx_name('d_chiT_dlnd_', k - 1), 'val', s_r%d_eos_dlnd(5, k))
         call emit_real(cid, 'in', idx_name('d_chiT_dlnT_', k - 1), 'val', s_r%d_eos_dlnT(5, k))
         call emit_real(cid, 'in', idx_name('d_cp_dlnd_', k - 1), 'val', s_r%d_eos_dlnd(6, k))
         call emit_real(cid, 'in', idx_name('d_cp_dlnT_', k - 1), 'val', s_r%d_eos_dlnT(6, k))
         call emit_real(cid, 'in', idx_name('d_grada_dlnd_', k - 1), 'val', s_r%d_eos_dlnd(8, k))
         call emit_real(cid, 'in', idx_name('d_grada_dlnT_', k - 1), 'val', s_r%d_eos_dlnT(8, k))
         call emit_real(cid, 'in', idx_name('d_kap_dlnd_', k - 1), 'val', s_r%d_opacity_dlnd(k))
         call emit_real(cid, 'in', idx_name('d_kap_dlnT_', k - 1), 'val', s_r%d_opacity_dlnT(k))
         call emit_real(cid, 'in', idx_name('d_lnpeos_dlnd_', k - 1), 'val', s_r%chiRho_for_partials(k))
         call emit_real(cid, 'in', idx_name('d_lnpeos_dlnT_', k - 1), 'val', s_r%chiT_for_partials(k))
      end do

      call set_RSP2_vars(s_r, err)
      if (err /= 0) stop 'set_RSP2_vars failed'
      do k = 1, nz
         call do1_rsp2_L_eqn(s_r, k, nvar, err)
         if (err /= 0) stop 'do1_rsp2_L_eqn failed'
         call do1_rsp2_Hp_eqn(s_r, k, nvar, err)
         if (err /= 0) stop 'do1_rsp2_Hp_eqn failed'
         call do1_turbulent_energy_eqn(s_r, k, nvar, err)
         if (err /= 0) stop 'do1_turbulent_energy_eqn failed'
         hp_ad = Hp_face_for_rsp2_eqn(s_r, k, err)
         call emit_ad24_mapped(cid, idx_name('hp_face_ad_', k - 1), hp_ad)
         call emit_real(cid, 'out', idx_name('COUPL_', k - 1), 'val', s_r%COUPL(k))
         call emit_real(cid, 'out', idx_name('Lr_', k - 1), 'val', s_r%Lr(k))
         call emit_real(cid, 'out', idx_name('Lc_', k - 1), 'val', s_r%Lc(k))
         call emit_real(cid, 'out', idx_name('Lt_', k - 1), 'val', s_r%Lt(k))
         do j = 1, nvar
            call emit_real(cid, 'out', idx_name('equ_', (k - 1) * nvar + j - 1), 'val', s_r%equ(j, k))
         end do
      end do
      deallocate(s_r%equ1, eq_lblk, eq_dblk, eq_ublk)
      call starlib_free(id_r, err)
   end subroutine emit_rsp2_ad_case

   ! =======================================================================
   ! Group B: atm_support + brunt + ionization_potentials + typical_charge + neu
   ! =======================================================================
   subroutine emit_atm_brunt_ion_neu_cases()
      integer :: id_z, id, k, j, err, rel_id, i_z, i_n
      type(star_info), pointer :: s_z, s
      real(dp) :: tau_base, lnT_s, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap
      real(dp) :: lnP_s, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap, kap_out
      real(dp) :: Teff, L, R, M, cgrav, tau_surf, rho_val, t_val, charge_out
      real(dp), allocatable :: global_data(:), point_data(:,:)
      character(len=64) :: cid
      character(len=32), parameter :: rels(4) = [character(len=32) :: &
         'Eddington', 'Krishna_Swamy', 'solar_Hopf', 'Trampedach_solar']
      character(len=32), parameter :: ops(3) = [character(len=32) :: &
         'fixed', 'iterated', 'varying']
      integer :: iso_cids(5)

      ! 1. Ionization potentials
      call set_ionization_potentials()
      cid = 'ionization_potentials'
      do i_z = 1, 30
         do i_n = 1, i_z
            call emit_real(cid, 'out', idx_name('ip_', i_z * 100 + i_n), 'val', ip(i_z, i_n))
         end do
      end do

      ! 2. Typical charge
      call init_bare_star(id_z, s_z, 'basic.net')
      iso_cids = [ih1, ihe4, ic12, io16, ife56]
      cid = 'typical_charge_grid'
      do j = 1, 5
         if (j == 1) then
            t_val = 5.0d3; rho_val = 1.0d-7
         else if (j == 2) then
            t_val = 5.0d4; rho_val = 1.0d-4
         else if (j == 3) then
            t_val = 2.0d5; rho_val = 1.0d-1
         else if (j == 4) then
            t_val = 1.0d6; rho_val = 1.0d1
         else
            t_val = 2.0d7; rho_val = 1.0d2
         end if
         do k = 1, 5
            charge_out = eval_typical_charge( &
               iso_cids(k), 4.0d0, 0.85d0, t_val, log10(t_val), rho_val, log10(rho_val))
            call emit_real(cid, 'out', idx_name('tc_', (j - 1) * 5 + k - 1), 'val', charge_out)
         end do
      end do

      ! 3. Atmosphere & Brunt & Neu on ZAMS model
      call star_load_zams(id_z, err)
      if (err /= 0) stop 'star_load_zams failed in emit_atm_brunt'
      call downsample_zams_to(id_z, s_z, 12, id, s)
      call starlib_free(id_z, err)

      ! Populate composition gradient for non-zero Brunt B
      do k = 1, s%nz
         s%xa(1, k) = 0.70d0 - 0.03d0 * dble(k - 1)
         s%xa(3, k) = 0.28d0 + 0.03d0 * dble(k - 1)
         s%xa(4, k) = 0.005d0
         s%xa(6, k) = 0.010d0
         s%xa(7, k) = 0.005d0
         s%xa_start(:, k) = s%xa(:, k)
      end do
      s%calculate_Brunt_B = .true.
      s%calculate_Brunt_N2 = .true.
      s%num_cells_for_smooth_brunt_B = 3
      s%threshold_for_smooth_brunt_B = 1.0d-4
      s%min_magnitude_brunt_B = 1.0d-12
      s%brunt_N2_coefficient = 1.0d0
      s%solver_iter = 0
      call set_vars(s, s%dt, err)
      if (err /= 0) stop 'set_vars failed for brunt zams'

      L = s%L(1)
      R = s%r(1)
      M = s%m(1)
      cgrav = s%cgrav(1)
      call set_Teff(s, err)
      if (err /= 0) stop 'set_Teff failed'
      Teff = s%Teff

      cid = 'atm_t_tau_and_ids'
      call emit_star_inputs(cid, s)
      call emit_real(cid, 'in', 'Teff', 'val', Teff)
      do j = 1, 4
         call get_T_tau_id(rels(j), rel_id, err)
         call emit_int(cid, 'out', idx_name('t_tau_id_', j - 1), rel_id)
      end do
      s%atm_option = 'T_tau'
      s%atm_T_tau_relation = 'Eddington'
      call get_atm_tau_base(s, tau_base, err)
      call emit_real(cid, 'out', 'tau_base_t_tau', 'val', tau_base)
      do j = 1, 3
         s%atm_T_tau_opacity = ops(j)
         tau_surf = s%tau_factor * tau_base
         s%tau_base = tau_base
         call get_atm_PT(s, tau_surf, L, R, M, cgrav, .false., Teff, &
            lnT_s, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap, &
            lnP_s, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap, err)
         call emit_int(cid, 'out', idx_name('ttau_ierr_', j - 1), err)
         call emit_real(cid, 'out', idx_name('ttau_lnT_', j - 1), 'val', lnT_s)
         call emit_real(cid, 'out', idx_name('ttau_lnP_', j - 1), 'val', lnP_s)
         call emit_real(cid, 'out', idx_name('ttau_dlnT_dL_', j - 1), 'val', dlnT_dL)
         call emit_real(cid, 'out', idx_name('ttau_dlnP_dL_', j - 1), 'val', dlnP_dL)
      end do

      ! Legacy grey_and_kap
      call get_atm_PT_legacy_grey_and_kap(s, tau_surf, L, R, M, cgrav, .false., Teff, &
         kap_out, lnT_s, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap, &
         lnP_s, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap, err)
      call emit_int(cid, 'out', 'legacy_ierr', err)
      call emit_real(cid, 'out', 'legacy_kap', 'val', kap_out)
      call emit_real(cid, 'out', 'legacy_lnT', 'val', lnT_s)
      call emit_real(cid, 'out', 'legacy_lnP', 'val', lnP_s)

      ! Table atmosphere: in-table + off-table fallback to T_tau
      s%atm_option = 'table'
      s%atm_table = 'photosphere'
      s%atm_off_table_option = 'T_tau'
      call get_atm_tau_base(s, tau_base, err)
      call emit_real(cid, 'out', 'tau_base_table', 'val', tau_base)
      s%tau_base = tau_base
      s%tau_factor = 1.0d0
      call get_atm_PT(s, s%tau_base, L, R, M, cgrav, .false., Teff, &
         lnT_s, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap, &
         lnP_s, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap, err)
      call emit_int(cid, 'out', 'tbl_in_ierr', err)
      call emit_real(cid, 'out', 'tbl_in_lnT', 'val', lnT_s)
      call emit_real(cid, 'out', 'tbl_in_lnP', 'val', lnP_s)
      ! Off-table high Teff to force alfa > 0
      call get_atm_PT(s, s%tau_base, 1.0d6 * L, R, M, cgrav, .false., 1.2d5, &
         lnT_s, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap, &
         lnP_s, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap, err)
      call emit_int(cid, 'out', 'tbl_off_ierr', err)
      call emit_real(cid, 'out', 'tbl_off_lnT', 'val', lnT_s)
      call emit_real(cid, 'out', 'tbl_off_lnP', 'val', lnP_s)

      ! Irradiated grey: fixed + iterated (triggers both eos_proc_for_get_irradiated and kap_proc_for_get_irradiated)
      s%atm_option = 'irradiated_grey'
      s%atm_irradiated_T_eq = 1500.0d0
      s%atm_irradiated_P_surf = 1.0d6
      s%atm_irradiated_kap_v = 4.0d-3
      s%atm_irradiated_kap_v_div_kap_th = 0.5d0
      s%atm_irradiated_errtol = 1.0d-6
      s%atm_irradiated_max_iters = 50
      call get_atm_tau_base(s, tau_base, err)
      call emit_real(cid, 'out', 'tau_base_irr', 'val', tau_base)
      s%tau_base = tau_base
      s%tau_factor = 1.0d0
      s%atm_irradiated_opacity = 'fixed'
      call get_atm_PT(s, tau_base, L, R, M, cgrav, .false., Teff, &
         lnT_s, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap, &
         lnP_s, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap, err)
      call emit_int(cid, 'out', 'irr_fixed_ierr', err)
      call emit_real(cid, 'out', 'irr_fixed_lnT', 'val', lnT_s)
      call emit_real(cid, 'out', 'irr_fixed_lnP', 'val', lnP_s)
      s%atm_irradiated_opacity = 'iterated'
      call get_atm_PT(s, tau_base, L, R, M, cgrav, .false., Teff, &
         lnT_s, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap, &
         lnP_s, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap, err)
      call emit_int(cid, 'out', 'irr_iter_ierr', err)
      call emit_real(cid, 'out', 'irr_iter_lnT', 'val', lnT_s)
      call emit_real(cid, 'out', 'irr_iter_lnP', 'val', lnP_s)

      ! Build atmosphere via pulse_fgong::get_fgong_data(..., add_atmosphere=.true.)
      s%atm_option = 'T_tau'
      s%atm_T_tau_relation = 'Eddington'
      s%atm_T_tau_opacity = 'iterated'
      s%tau_base = 2d0 / 3d0
      s%tau_factor = 1d0
      s%add_atmosphere_to_pulse_data = .true.
      call set_vars(s, s%dt, err)
      if (err /= 0) stop 'set_vars failed before fgong'
      call get_fgong_data(id, .true., .false., .true., global_data, point_data, err)
      if (err /= 0) stop 'get_fgong_data failed'
      cid = 'fgong_build_atm'
      call emit_star_inputs(cid, s)
      do k = 1, s%nz
         call emit_real(cid, 'in', idx_name('dxdt_h1_', k - 1), 'val', s%dxdt_nuc(1, k))
         call emit_real(cid, 'in', idx_name('brunt_N2_', k - 1), 'val', s%brunt_N2(k))
         call emit_real(cid, 'in', idx_name('gamma1_', k - 1), 'val', s%gamma1(k))
         call emit_real(cid, 'in', idx_name('chiRho_', k - 1), 'val', s%chiRho(k))
         call emit_real(cid, 'in', idx_name('chiT_', k - 1), 'val', s%chiT(k))
         call emit_real(cid, 'in', idx_name('grada_', k - 1), 'val', s%grada(k))
         call emit_real(cid, 'in', idx_name('eps_grav_', k - 1), 'val', s%eps_grav_ad(k)%val)
      end do
      call emit_real(cid, 'in', 'Teff', 'val', s%Teff)
      call emit_real(cid, 'in', 'photosphere_r', 'val', s%photosphere_r)
      call emit_int(cid, 'out', 'nn', size(point_data, 2))
      call emit_int(cid, 'out', 'n_atm', s%atm_structure_num_pts)
      call emit_real(cid, 'out', 'g1', 'val', global_data(1))
      call emit_real(cid, 'out', 'g2', 'val', global_data(2))
      call emit_real(cid, 'out', 'p0_r', 'val', point_data(1, 1))
      call emit_real(cid, 'out', 'p0_P', 'val', point_data(4, 1))
      call emit_real(cid, 'out', 'p0_rho', 'val', point_data(5, 1))
      call emit_real(cid, 'out', 'p0_T', 'val', point_data(6, 1))
      if (allocated(global_data)) deallocate(global_data)
      if (allocated(point_data)) deallocate(point_data)

      ! Also emit Brunt + Neu outputs explicitly
      cid = 'brunt_and_neu'
      call emit_star_inputs(cid, s)
      do k = 1, s%nz
         call emit_real(cid, 'in', idx_name('gradT_', k - 1), 'val', s%gradT(k))
         call emit_real(cid, 'in', idx_name('grada_face_', k - 1), 'val', s%grada_face(k))
         call emit_real(cid, 'in', idx_name('gradT_sub_grada_', k - 1), 'val', s%gradT_sub_grada(k))
         call emit_real(cid, 'in', idx_name('chiRho_', k - 1), 'val', s%chiRho(k))
         call emit_real(cid, 'in', idx_name('chiT_', k - 1), 'val', s%chiT(k))
         call emit_real(cid, 'in', idx_name('energy_', k - 1), 'val', s%energy(k))
      end do
      call do_brunt_B(s, 1, s%nz, err)
      if (err /= 0) stop 'do_brunt_B failed'
      call do_brunt_N2(s, 1, s%nz, err)
      if (err /= 0) stop 'do_brunt_N2 failed'
      do k = 1, s%nz
         call emit_real(cid, 'out', idx_name('brunt_B_', k - 1), 'val', s%brunt_B(k))
         call emit_real(cid, 'out', idx_name('unsmoothed_B_', k - 1), 'val', s%unsmoothed_brunt_B(k))
         call emit_real(cid, 'out', idx_name('brunt_N2_', k - 1), 'val', s%brunt_N2(k))
         call emit_real(cid, 'out', idx_name('brunt_N2_comp_', k - 1), 'val', s%brunt_N2_composition_term(k))
      end do
      ! Clear neu + eval neu at core cell & cool cell
      s%non_nuc_neu_factor = 1.0d0
      call do_clear_neu_for_cell(s, 1, err)
      call emit_real(cid, 'out', 'neu_clear_1', 'val', s%non_nuc_neu(1))
      s%T(s%nz) = 1.5d8
      s%lnT(s%nz) = math_log(s%T(s%nz))
      s%rho(s%nz) = 1.0d3
      s%lnd(s%nz) = math_log(s%rho(s%nz))
      call do_neu_for_cell(s, s%nz, err)
      call emit_real(cid, 'in', 'hot_T', 'val', s%T(s%nz))
      call emit_real(cid, 'in', 'hot_rho', 'val', s%rho(s%nz))
      call emit_real(cid, 'out', 'neu_hot', 'val', s%non_nuc_neu(s%nz))
      call emit_real(cid, 'out', 'neu_hot_dlnd', 'val', s%d_nonnucneu_dlnd(s%nz))
      call emit_real(cid, 'out', 'neu_hot_dlnT', 'val', s%d_nonnucneu_dlnT(s%nz))
      call starlib_free(id, err)
   end subroutine emit_atm_brunt_ion_neu_cases

   ! =======================================================================
   ! Group C: eos_support + kap_support + micro + net
   ! =======================================================================
   subroutine emit_eos_kap_micro_net_cases()
      integer :: id, k, j, nz, err
      type(star_info), pointer :: s
      real(dp) :: res(num_eos_basic_results), res0(num_eos_basic_results), &
         d_dlnd(num_eos_basic_results), d_dlnT(num_eos_basic_results)
      real(dp) :: d_dxa(num_eos_d_dxa_results, 8)
      real(dp) :: logRho_0, logT_0, rho_0, t_0, out_logT, out_logRho
      real(dp) :: kap_fracs(num_kap_fracs), kap_val, dkap_d, dkap_t, beta_op
      type(auto_diff_real_2var_order1) :: frac_ad
      logical :: mask(6)
      real(dp), parameter :: logts(6) = [3.8d0, 4.2d0, 5.2d0, 6.2d0, 6.8d0, 4.0d0]
      character(len=32) :: cid

      call init_bare_star(id, s, 'basic.net')
      nz = 6
      call alloc_nz_star(id, s, nz, .false., .false., .false., .false., .false., .false.)
      s%mstar = msun
      s%xmstar = msun
      do k = 1, nz
         s%dq(k) = 1.0d0 / dble(nz)
         s%xa(:, k) = [0.70d0, 1.0d-4, 0.28d0, 0.005d0, 0.002d0, 0.008d0, 0.004d0, 0.0009d0]
         s%xa_start(:, k) = s%xa(:, k)
         s%rho(k) = 10.0d0**(dble(k - 4))
         s%lnd(k) = s%rho(k)
         s%lnd(k) = math_log(s%rho(k))
         if (k <= 2) then
            s%T(k) = 2.0d5 * dble(k) ! < Tmin_neu (1d7) -> hits do_clear_neu_for_cell
         else
            s%T(k) = 1.5d7 * dble(k - 1) ! > Tmin_neu (1d7) -> hits do_neu_for_cell
         end if
         s%lnT(k) = math_log(s%T(k))
         s%r(k) = 6.0d10 - 0.5d10 * dble(k)
         s%lnR(k) = math_log(s%r(k))
         s%L(k) = 3.0d33
         s%cgrav(k) = standard_cgrav
      end do
      call finish_compact_star(s)

      ! 1. eos_support: get_eos + all 7 solvers
      cid = 'eos_support_all8'
      k = 3
      logRho_0 = s%lnd(k) / ln10
      logT_0 = s%lnT(k) / ln10
      rho_0 = s%rho(k)
      t_0 = s%T(k)
      call emit_int(cid, 'in', 'species', s%species)
      call emit_real(cid, 'in', 'rho', 'val', rho_0)
      call emit_real(cid, 'in', 'logRho', 'val', logRho_0)
      call emit_real(cid, 'in', 'T', 'val', t_0)
      call emit_real(cid, 'in', 'logT', 'val', logT_0)
      do j = 1, s%species
         call emit_real(cid, 'in', idx_name('xa_', j - 1), 'val', s%xa(j, k))
      end do

      call get_eos(s, k, s%xa(:, k), rho_0, logRho_0, t_0, logT_0, res, d_dlnd, d_dlnT, d_dxa, err)
      res0 = res
      call emit_int(cid, 'out', 'get_eos_ierr', err)
      call emit_real(cid, 'out', 'get_eos_lnPgas', 'val', res0(i_lnPgas))
      call emit_real(cid, 'out', 'get_eos_lnE', 'val', res0(i_lnE))
      call emit_real(cid, 'out', 'get_eos_lnS', 'val', res0(i_lnS))
      call emit_real(cid, 'in', 'Pgas_target', 'val', math_exp(res0(i_lnPgas)))
      call emit_real(cid, 'in', 'Ptot_target', 'val', math_exp(res0(i_lnPgas)) + crad * t_0**4 / 3d0)
      call emit_real(cid, 'in', 'E_target', 'val', math_exp(res0(i_lnE)))
      call emit_real(cid, 'in', 'S_target', 'val', math_exp(res0(i_lnS)))

      call solve_eos_given_DE(s, k, s%xa(:, k), logRho_0, res0(i_lnE)/ln10, logT_0 - 0.05d0, 1d-8, 1d-8, out_logT, res, d_dlnd, d_dlnT, d_dxa, err)
      call emit_real(cid, 'out', 'sol_DE_logT', 'val', out_logT)
      call solve_eos_given_DEgas(s, k, s%xa(:, k), logRho_0, math_exp(res0(i_lnE))*0.99d0, logT_0 - 0.05d0, 1d-8, 1d-8, out_logT, res, d_dlnd, d_dlnT, d_dxa, err)
      call emit_real(cid, 'out', 'sol_DEgas_logT', 'val', out_logT)
      call solve_eos_given_DP(s, k, s%xa(:, k), logRho_0, log10(math_exp(res0(i_lnPgas)) + crad * t_0**4 / 3d0), logT_0 - 0.05d0, 1d-8, 1d-8, out_logT, res, d_dlnd, d_dlnT, d_dxa, err)
      call emit_real(cid, 'out', 'sol_DP_logT', 'val', out_logT)
      call solve_eos_given_DS(s, k, s%xa(:, k), logRho_0, res0(i_lnS)/ln10, logT_0 - 0.05d0, 1d-8, 1d-8, out_logT, res, d_dlnd, d_dlnT, d_dxa, err)
      call emit_real(cid, 'out', 'sol_DS_logT', 'val', out_logT)
      call solve_eos_given_PT(s, k, s%xa(:, k), logT_0, log10(math_exp(res0(i_lnPgas)) + crad * t_0**4 / 3d0), logRho_0 - 0.05d0, 1d-8, 1d-8, out_logRho, res, d_dlnd, d_dlnT, d_dxa, err)
      call emit_real(cid, 'out', 'sol_PT_logRho', 'val', out_logRho)
      call solve_eos_given_PgasT(s, k, s%xa(:, k), logT_0, res0(i_lnPgas)/ln10, logRho_0 - 0.05d0, 1d-8, 1d-8, out_logRho, res, d_dlnd, d_dlnT, d_dxa, err)
      call emit_real(cid, 'out', 'sol_PgasT_logRho', 'val', out_logRho)
      call solve_eos_given_PgasT_auto(s, k, s%xa(:, k), logT_0, res0(i_lnPgas)/ln10, 1d-8, 1d-8, out_logRho, res, d_dlnd, d_dlnT, d_dxa, err)
      call emit_real(cid, 'out', 'sol_PgasT_auto_logRho', 'val', out_logRho)

      ! 2. micro + kap_support + net
      ! Match set_basic_vars: ensure rho = exp(lnd) and T = exp(lnT) bit-for-bit
      do k = 1, nz
         s%rho(k) = math_exp(s%lnd(k))
         s%T(k) = math_exp(s%lnT(k))
      end do
      cid = 'micro_kap_net'
      call emit_star_inputs(cid, s)
      mask = [.true., .false., .true., .false., .true., .false.]
      call set_eos_with_mask(s, 1, nz, mask, err)
      if (err /= 0) stop 'set_eos_with_mask failed'
      call emit_real(cid, 'out', 'mask_peos_0', 'val', s%Peos(1))
      call emit_real(cid, 'out', 'mask_peos_2', 'val', s%Peos(3))

      call do_eos_for_cell(s, 2, err)
      if (err /= 0) stop 'do_eos_for_cell failed'
      call emit_real(cid, 'out', 'cell2_peos', 'val', s%Peos(2))
      call emit_real(cid, 'out', 'cell2_energy', 'val', s%energy(2))

      ! store_eos_for_cell directly with cell 4 res
      logRho_0 = s%lnd(4) / ln10
      logT_0 = s%lnT(4) / ln10
      call get_eos(s, 4, s%xa(:, 4), s%rho(4), logRho_0, s%T(4), logT_0, res, d_dlnd, d_dlnT, d_dxa, err)
      call store_eos_for_cell(s, 4, res, d_dlnd, d_dlnT, d_dxa, err)
      call emit_real(cid, 'out', 'store4_gamma1', 'val', s%gamma1(4))

      ! kap_support: prepare_kap + setup_for_op_mono (off-range so no file load), fraction_of_op_mono, frac_op_mono, get_kap
      s%op_mono_method = 'hu'
      s%high_logT_op_mono_full_off = 3.0d0
      s%high_logT_op_mono_full_on = 2.5d0
      s%low_logT_op_mono_full_on = 2.0d0
      s%low_logT_op_mono_full_off = 1.5d0
      call prepare_kap(s, err)
      call emit_int(cid, 'out', 'prep_kap_hu_off_ierr', err)

      s%op_mono_method = 'mombarg'
      s%high_logT_op_mono_full_off = 6.5d0
      s%high_logT_op_mono_full_on = 6.0d0
      s%low_logT_op_mono_full_on = 4.5d0
      s%low_logT_op_mono_full_off = 4.0d0
      do j = 1, 6
         frac_ad = frac_op_mono(s, -3.0d0, logts(j))
         call emit_real(cid, 'out', idx_name('frac_op_val_', j - 1), 'val', frac_ad%val)
         call emit_real(cid, 'out', idx_name('frac_op_dlt_', j - 1), 'val', frac_ad%d1val2)
      end do
      beta_op = fraction_of_op_mono(s, 1) ! k=1 with 'mombarg' returns 0.0
      call emit_real(cid, 'out', 'frac_op_cell1_mombarg', 'val', beta_op)
      beta_op = fraction_of_op_mono(s, 3) ! k=3 returns frac_op_mono
      call emit_real(cid, 'out', 'frac_op_cell3_mombarg', 'val', beta_op)

      ! Reset op_mono inactive before do_kap_for_cell / set_micro_vars / get_kap
      s%op_mono_method = ''
      s%high_logT_op_mono_full_off = -1.0d99
      s%high_logT_op_mono_full_on = -1.0d99
      s%low_logT_op_mono_full_on = -1.0d99
      s%low_logT_op_mono_full_off = -1.0d99
      call get_kap(s, 3, s%zbar(3), s%xa(:, 3), s%lnd(3)/ln10, s%lnT(3)/ln10, &
         s%lnfree_e(3), s%d_eos_dlnd(i_lnfree_e,3), s%d_eos_dlnT(i_lnfree_e,3), &
         s%eta(3), s%d_eos_dlnd(i_eta,3), s%d_eos_dlnT(i_eta,3), &
         kap_fracs, kap_val, dkap_d, dkap_t, err)
      call emit_int(cid, 'out', 'get_kap_ierr', err)
      call emit_real(cid, 'out', 'get_kap_val', 'val', kap_val)
      call emit_real(cid, 'out', 'get_kap_dlnd', 'val', dkap_d)
      call emit_real(cid, 'out', 'get_kap_dlnT', 'val', dkap_t)

      s%extra_opacity_factor(1:nz) = s%opacity_factor
      call do_kap_for_cell(s, 3, err)
      call emit_real(cid, 'out', 'kap3_op', 'val', s%opacity(3))

      ! set_micro_vars (runs do_eos, do1_neu_kap -> do_neu/do_clear_neu + do_kap_for_cell, do_net -> do1_net + save_rates)
      s%eps_nuc_factor = 1.0d0
      s%dxdt_nuc_factor = 1.0d0
      call default_set_rate_factors(id, err)
      call default_set_op_mono_factors(id, err)
      call set_micro_vars(s, 1, nz, .false., .false., .false., .false., err)
      if (err /= 0) stop 'set_micro_vars failed'
      do k = 1, nz
         call emit_real(cid, 'out', idx_name('smv_peos_', k - 1), 'val', s%Peos(k))
         call emit_real(cid, 'out', idx_name('smv_kap_', k - 1), 'val', s%opacity(k))
         call emit_real(cid, 'out', idx_name('smv_neu_', k - 1), 'val', s%non_nuc_neu(k))
         call emit_real(cid, 'out', idx_name('smv_eps_', k - 1), 'val', s%eps_nuc(k))
      end do
      call emit_real(cid, 'out', 'save_rates_raw0', 'val', s%raw_rate(1, 4))
      call emit_real(cid, 'out', 'save_rates_scr0', 'val', s%screened_rate(1, 4))

      ! Zero-factor do_net branch + direct do1_net + do_micro_change_net
      s%eps_nuc_factor = 0.0d0
      s%dxdt_nuc_factor = 0.0d0
      call do_net(s, 1, nz, err)
      call emit_real(cid, 'out', 'net_zero_eps4', 'val', s%eps_nuc(4))
      s%eps_nuc_factor = 1.5d0
      s%dxdt_nuc_factor = 1.0d0
      call do1_net(s, 4, s%species, s%num_reactions, .false., err)
      call emit_real(cid, 'out', 'do1_net_eps4', 'val', s%eps_nuc(4))

      call do_micro_change_net(s, 'pp_extras.net', err)
      if (err /= 0) stop 'do_micro_change_net failed'
      call emit_int(cid, 'out', 'ch_net_species', s%species)
      call emit_real(cid, 'out', 'ch_net_xa0', 'val', s%xa(1, 1))
      call set_net(s, 'basic.net', err)
      if (err /= 0) stop 'set_net back failed'
      call emit_int(cid, 'out', 'reset_net_species', s%species)
      call starlib_free(id, err)
   end subroutine emit_eos_kap_micro_net_cases

   ! =======================================================================
   ! Group D: tdc_hydro + tdc_hydro_support (remesh_for_TDC_pulsations)
   ! =======================================================================
   subroutine emit_tdc_and_remesh_cases()
      integer :: id_z, id, id_rem, k, nz, err, pass
      type(star_info), pointer :: s_z, s, s_rem
      type(auto_diff_real_star_order1) :: eq_w, uq_f, uq_c
      real(dp) :: alfa, beta
      character(len=32) :: cid

      call init_bare_star(id_z, s_z, 'basic.net')
      call star_load_zams(id_z, err)
      if (err /= 0) stop 'star_load_zams failed in emit_tdc'

      ! 1. tdc_hydro viscosity + density-form variants on compacted 8-zone ZAMS
      call downsample_zams_to(id_z, s_z, 8, id, s)
      nz = s%nz
      do pass = 1, 6
         if (pass == 1) then
            cid = 'tdc_visc_v_std'
            call star_set_v_flag(id, .true., err)
            call star_set_u_flag(id, .false., err)
            s%TDC_use_density_form_for_eddy_viscosity = .false.
            s%using_velocity_time_centering = .false.
         else if (pass == 2) then
            cid = 'tdc_visc_v_otc'
            call star_set_v_flag(id, .true., err)
            call star_set_u_flag(id, .false., err)
            s%TDC_use_density_form_for_eddy_viscosity = .false.
            s%using_velocity_time_centering = .true.
         else if (pass == 3) then
            cid = 'tdc_visc_u_std'
            call star_set_v_flag(id, .false., err)
            call star_set_u_flag(id, .true., err)
            s%TDC_use_density_form_for_eddy_viscosity = .false.
            s%using_velocity_time_centering = .false.
         else if (pass == 4) then
            cid = 'tdc_visc_u_otc'
            call star_set_v_flag(id, .false., err)
            call star_set_u_flag(id, .true., err)
            s%TDC_use_density_form_for_eddy_viscosity = .false.
            s%using_velocity_time_centering = .true.
         else if (pass == 5) then
            cid = 'tdc_visc_u_rho_std'
            call star_set_v_flag(id, .false., err)
            call star_set_u_flag(id, .true., err)
            s%TDC_use_density_form_for_eddy_viscosity = .true.
            s%using_velocity_time_centering = .false.
         else
            cid = 'tdc_visc_u_rho_tc'
            call star_set_v_flag(id, .false., err)
            call star_set_u_flag(id, .true., err)
            s%TDC_use_density_form_for_eddy_viscosity = .true.
            s%using_velocity_time_centering = .true.
         end if
         s%TDC_alpha_M = 0.45d0
         s%mixing_length_alpha = 1.6d0
         s%TDC_num_outermost_cells_forced_nonturbulent = 1
         do k = 1, nz
            s%v(k) = -1.0d4 * dble(k)
            s%v_start(k) = -0.8d4 * dble(k)
            s%u(k) = -1.2d4 * dble(k)
            s%u_start(k) = -0.9d4 * dble(k)
            if (s%v_flag .and. s%i_v /= 0) s%xh(s%i_v, k) = s%v(k)
            if (s%u_flag .and. s%i_u /= 0) s%xh(s%i_u, k) = s%u(k)
            s%xh_start(:, k) = s%xh(:, k)
            s%Hp_face(k) = s%scale_height(k)
         end do
         call set_vars(s, s%dt, err)
         do k = 1, nz
            s%dxh_lnd(k) = -0.02d0 * dble(k)
         end do
         call emit_star_inputs(cid, s)
         call emit_bool(cid, 'in', 'v_flag', s%v_flag)
         call emit_bool(cid, 'in', 'u_flag', s%u_flag)
         call emit_bool(cid, 'in', 'rho_form', s%TDC_use_density_form_for_eddy_viscosity)
         call emit_bool(cid, 'in', 'vel_tc', s%using_velocity_time_centering)
         do k = 1, nz
            call emit_real(cid, 'in', idx_name('v_', k - 1), 'val', s%v(k))
            call emit_real(cid, 'in', idx_name('v_start_', k - 1), 'val', s%v_start(k))
            call emit_real(cid, 'in', idx_name('u_', k - 1), 'val', s%u(k))
            call emit_real(cid, 'in', idx_name('u_start_', k - 1), 'val', s%u_start(k))
            call emit_real(cid, 'in', idx_name('dxh_lnd_', k - 1), 'val', s%dxh_lnd(k))
            call emit_real(cid, 'in', idx_name('hp_face_', k - 1), 'val', s%Hp_face(k))
            call emit_real(cid, 'in', idx_name('chiRho_', k - 1), 'val', s%chiRho(k))
            call emit_real(cid, 'in', idx_name('chiT_', k - 1), 'val', s%chiT(k))
            call emit_real(cid, 'in', idx_name('gamma1_', k - 1), 'val', s%gamma1(k))
         end do

         call set_viscosity_vars_TDC(s, err)
         if (err /= 0) stop 'set_viscosity_vars_TDC failed'
         do k = 1, nz
            call emit_real(cid, 'out', idx_name('Chi_', k - 1), 'val', s%Chi(k))
            call emit_real(cid, 'out', idx_name('Eq_', k - 1), 'val', s%Eq(k))
            call emit_real(cid, 'out', idx_name('Uq_', k - 1), 'val', s%Uq(k))
         end do
         k = 4
         call get_TDC_alfa_beta_face_weights(s, k, alfa, beta)
         call emit_real(cid, 'out', 'tdc_alfa_k4', 'val', alfa)
         call emit_real(cid, 'out', 'tdc_beta_k4', 'val', beta)
         eq_w = compute_tdc_Eq_div_w_face(s, k, err)
         call emit_ad24_mapped(cid, 'tdc_Eq_div_w_k4', eq_w)
         if (s%v_flag) then
            uq_f = compute_tdc_Uq_face(s, k, err)
            call emit_ad24_mapped(cid, 'tdc_Uq_face_k4', uq_f)
         else
            uq_c = compute_tdc_Uq_dm_cell(s, k, err)
            call emit_ad24_mapped(cid, 'tdc_Uq_dm_k4', uq_c)
         end if
      end do
      call starlib_free(id, err)

      ! 2. tdc_hydro_support::remesh_for_TDC_pulsations on ZAMS compacted cleanly first
      ! Remesh full ZAMS down to 80 zones first, then test 80 -> 30 (emits 80 'in' + 30 'out')
      call init_bare_star(id_rem, s_rem, 'basic.net')
      call downsample_zams_to(id_z, s_z, 80, id, s)
      call starlib_free(id_rem, err)
      call starlib_free(id_z, err)

      s%TDC_hydro_nz = 30
      s%TDC_hydro_nz_outer = 10
      s%TDC_hydro_T_anchor = 1.1d4
      s%TDC_hydro_dq_1_factor = 2.0d0
      s%remesh_for_TDC_pulsations_log_core_zoning = .false.
      s%TDC_hydro_use_mass_interp_face_values = .false.
      cid = 'tdc_remesh_80_to_30'
      call emit_star_inputs(cid, s)
      call remesh_for_TDC_pulsations(s, err)
      if (err /= 0) stop 'remesh_for_TDC_pulsations failed'
      call emit_int(cid, 'out', 'nz_new', s%nz)
      do k = 1, s%nz
         call emit_real(cid, 'out', idx_name('q_', k - 1), 'val', s%q(k))
         call emit_real(cid, 'out', idx_name('dq_', k - 1), 'val', s%dq(k))
         call emit_real(cid, 'out', idx_name('lnd_', k - 1), 'val', s%lnd(k))
         call emit_real(cid, 'out', idx_name('lnT_', k - 1), 'val', s%lnT(k))
         call emit_real(cid, 'out', idx_name('lnR_', k - 1), 'val', s%lnR(k))
         call emit_real(cid, 'out', idx_name('L_', k - 1), 'val', s%L(k))
         call emit_real(cid, 'out', idx_name('peos_out_', k - 1), 'val', s%Peos(k))
         call emit_real(cid, 'out', idx_name('Hp_', k - 1), 'val', s%Hp_face(k))
      end do
      call starlib_free(id, err)
   end subroutine emit_tdc_and_remesh_cases

   ! =======================================================================
   ! Group E: hydro_vars + turb_support + hydro_eqns + momentum/energy/riemann/temp
   ! =======================================================================
   subroutine emit_vars_mlt_hydro_cases()
      integer :: id_z, id, k, j, nz, err, nvar, mix_type
      type(star_info), pointer :: s_z, s
      real(dp), allocatable, target :: eq_lblk(:), eq_dblk(:), eq_ublk(:)
      type(auto_diff_real_star_order1) :: &
         r_ad, L_ad, T_ad, P_ad, op_ad, rho_ad, dv_ad, cr_ad, ct_ad, cp_ad, gr_ad, ga_ad, &
         hp_ad, en_ad, gt_ad, yf_ad, vc_ad, d_ad, gam_ad, p_surf_ad, &
         gradr_in_ad, grada_in_ad, hp_in_ad
      real(dp) :: gt_s, yf_s, vc_s, d_s, gam_s, r_surf, l_surf, teff, &
         lnt_s, dlnt_l, dlnt_r, dlnt_m, dlnt_k, lnp_s, dlnp_l, dlnp_r, dlnp_m, dlnp_k, hse_term
      character(len=32) :: cid

      call init_bare_star(id_z, s_z, 'basic.net')
      call star_load_zams(id_z, err)
      if (err /= 0) stop 'star_load_zams failed in emit_vars'
      call downsample_zams_to(id_z, s_z, 8, id, s)
      call starlib_free(id_z, err)
      nz = s%nz

      ! 1. hydro_vars + turb_support
      s%calculate_Brunt_B = .true.
      s%calculate_Brunt_N2 = .true.
      s%num_cells_for_smooth_brunt_B = 2
      s%okay_to_set_mixing_info = .true.
      s%have_new_generation = .true.
      call set_cgrav(s, err)
      call unpack_xh(s, err)
      call set_Teff(s, err)
      call set_Teff_info_for_eqns(s, .false., .true., .true., r_surf, l_surf, teff, &
         lnt_s, dlnt_l, dlnt_r, dlnt_m, dlnt_k, lnp_s, dlnp_l, dlnp_r, dlnp_m, dlnp_k, err)
      call get_surf_PT(s, .false., .true., .true., &
         lnt_s, dlnt_l, dlnt_r, dlnt_m, dlnt_k, lnp_s, dlnp_l, dlnp_r, dlnp_m, dlnp_k, err)
      call set_hydro_vars(s, 1, nz, .false., .false., .false., .false., .false., &
         .false., .false., .false., .false., .false., .false., .false., .false., .false., err)
      call set_grads(s, err)
      s%need_to_setvars = .true.
      call set_vars_if_needed(s, s%dt, 'test', err)
      s%need_to_setvars = .false.
      call set_vars_if_needed(s, s%dt, 'skip', err)
      call update_vars(s, .false., .false., .false., .false., .false., .false., .false., &
         .false., .false., .false., .false., .false., .false., .false., .false., s%dt, err)
      call set_final_vars(s, s%dt, err)

      cid = 'hydro_vars_suite'
      call emit_star_inputs(cid, s)
      call emit_real(cid, 'out', 'teff', 'val', s%Teff)
      call emit_real(cid, 'out', 'surf_lnT', 'val', lnt_s)
      call emit_real(cid, 'out', 'surf_lnP', 'val', lnp_s)
      do k = 1, nz
         call emit_real(cid, 'out', idx_name('gradr_', k - 1), 'val', s%gradr(k))
         call emit_real(cid, 'out', idx_name('gradT_', k - 1), 'val', s%gradT(k))
         call emit_real(cid, 'out', idx_name('brunt_B_', k - 1), 'val', s%brunt_B(k))
      end do

      ! turb_support: do1_mlt_eval, Get_results (with set_superad_reduction), get_gradT
      s%use_superad_reduction = .true.
      s%superad_reduction_Gamma_limit = 0.1d0
      s%superad_reduction_Gamma_limit_scale = 2.0d0
      s%superad_reduction_diff_grads_limit = 1.0d-4
      s%superad_reduction_limit = 4.0d0
      s%mstar_dot = -1.0d20
      s%k_const_mass = 3
      k = 2
      gradr_in_ad = s%gradr(k)
      grada_in_ad = s%grada(k)
      hp_in_ad = s%scale_height(k)
      call do1_mlt_eval(s, k, 'Cox', 0.0d0, gradr_in_ad, grada_in_ad, &
         hp_in_ad, 1.5d0, mix_type, gt_ad, yf_ad, vc_ad, d_ad, gam_ad, err)
      ! Super-Eddington Get_results trigger for set_superad_reduction
      r_ad = 7.0d10; L_ad = 5.0d38; T_ad = 1.5d5; P_ad = 2.0d8; op_ad = 0.4d0
      rho_ad = 1.0d-6; dv_ad = 0d0; cr_ad = 1.0d0; ct_ad = 1.2d0; cp_ad = 2.0d8
      gr_ad = 0.8d0; ga_ad = 0.25d0; hp_ad = 5.0d9; en_ad = 1.0d13
      call Get_results(s, k, 'Cox', r_ad, L_ad, T_ad, P_ad, op_ad, rho_ad, dv_ad, &
         cr_ad, ct_ad, cp_ad, gr_ad, ga_ad, hp_ad, 1, 0.7d0, standard_cgrav, msun, &
         0d0, 1.5d0, 0.0d0, 0.0d0, mix_type, gt_ad, yf_ad, vc_ad, d_ad, gam_ad, en_ad, err)
      call get_gradT(s, 'Cox', 7.0d10, 3.8d33, 1.5d5, 2.0d11, 0.4d0, 1.0d-4, &
         1.0d0, 1.2d0, 2.0d8, 0.5d0, 0.25d0, 5.0d9, 1, 0.7d0, standard_cgrav, msun, &
         0d0, 1.5d0, mix_type, gt_s, yf_s, vc_s, d_s, gam_s, err)
      call emit_real(cid, 'out', 'superad_gradT', 'val', gt_ad%val)
      call emit_real(cid, 'out', 'get_gradT_val', 'val', gt_s)

      ! 2. hydro_eqns::eval_equ (with rotation + w_div_wc + dj_rot_dt + alt_dlnT + dxa fix) + surface BCs
      s%calculate_Brunt_B = .false.
      s%calculate_Brunt_N2 = .false.
      s%mstar_dot = 0d0
      s%use_superad_reduction = .false.
      call star_set_rotation_flag(id, .true., err)
      call star_set_w_div_wc_flag(id, .true., err)
      s%do_burn = .true.
      s%do_mix = .false.
      do k = 1, nz
         s%omega(k) = 1.0d-5 * dble(k)
         s%j_rot(k) = 1.0d15 * dble(k)
         s%j_rot_start(k) = s%j_rot(k) * 0.99d0
         s%w_div_w_crit_roche(k) = 0.05d0
         if (s%i_w_div_wc /= 0) s%xh(s%i_w_div_wc, k) = 0.05d0
      end do
      ! Make zone 4 have ideal fraction > 0 + dxa >= 1e-4 to hit fix_d_eos_dxa_partials & check_dxa
      s%lnd(4) = -11.0d0 * ln10
      s%rho(4) = math_exp(s%lnd(4))
      s%lnT(4) = 3.8d0 * ln10
      s%T(4) = math_exp(s%lnT(4))
      s%xh(s%i_lnd, 4) = s%lnd(4)
      s%xh(s%i_lnT, 4) = s%lnT(4)
      call set_vars(s, s%dt, err)
      call init_start_state(s)
      do k = 1, nz
         s%j_rot_start(k) = s%j_rot(k) * 0.99d0
      end do
      s%xa_start(1, 4) = s%xa(1, 4) - 0.005d0
      s%xa_start(3, 4) = s%xa(3, 4) + 0.005d0

      nvar = s%nvar_total
      allocate(s%equ1(nvar * nz), eq_lblk(nvar * nvar * nz), eq_dblk(nvar * nvar * nz), eq_ublk(nvar * nvar * nz))
      s%equ(1:nvar, 1:nz) => s%equ1(1:nvar * nz)
      s%lblk(1:nvar, 1:nvar, 1:nz) => eq_lblk(1:nvar * nvar * nz)
      s%dblk(1:nvar, 1:nvar, 1:nz) => eq_dblk(1:nvar * nvar * nz)
      s%ublk(1:nvar, 1:nvar, 1:nz) => eq_ublk(1:nvar * nvar * nz)
      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%x_scale = 1d0
      s%alt_scale_height_flag = .false.
      s%use_flux_limiting_with_dPrad_dm_form = .true.

      cid = 'hydro_eqns_eval_full'
      call emit_star_inputs(cid, s)
      do k = 1, nz
         call emit_real(cid, 'in', idx_name('omega_', k - 1), 'val', s%omega(k))
         call emit_real(cid, 'in', idx_name('j_rot_', k - 1), 'val', s%j_rot(k))
         call emit_real(cid, 'in', idx_name('j_rot_start_', k - 1), 'val', s%j_rot_start(k))
         call emit_real(cid, 'in', idx_name('w_div_wc_', k - 1), 'val', s%w_div_w_crit_roche(k))
         call emit_real(cid, 'in', idx_name('lnd_start_', k - 1), 'val', s%lnd_start(k))
         call emit_real(cid, 'in', idx_name('lnT_start_', k - 1), 'val', s%lnT_start(k))
         call emit_real(cid, 'in', idx_name('lnR_start_', k - 1), 'val', s%lnR_start(k))
         call emit_real(cid, 'in', idx_name('L_start_', k - 1), 'val', s%L_start(k))
         call emit_real(cid, 'in', idx_name('energy_start_', k - 1), 'val', s%energy_start(k))
         call emit_real(cid, 'in', idx_name('lnS_start_', k - 1), 'val', s%lnS_start(k))
         call emit_real(cid, 'in', idx_name('peos_start_', k - 1), 'val', s%Peos_start(k))
         call emit_real(cid, 'in', idx_name('lnpeos_start_', k - 1), 'val', s%lnPeos_start(k))
         call emit_real(cid, 'in', idx_name('lnpgas_start_', k - 1), 'val', s%lnPgas_start(k))
         call emit_real(cid, 'in', idx_name('eps_nuc_start_', k - 1), 'val', s%eps_nuc_start(k))
         call emit_real(cid, 'in', idx_name('non_nuc_neu_start_', k - 1), 'val', s%non_nuc_neu_start(k))
         call emit_real(cid, 'in', idx_name('opacity_start_', k - 1), 'val', s%opacity_start(k))
         do j = 1, s%species
            call emit_real(cid, 'in', idx_name('xa_start_', (k - 1) * s%species + j - 1), 'val', s%xa_start(j, k))
            call emit_real(cid, 'in', idx_name('dxdt_start_', (k - 1) * s%species + j - 1), 'val', s%dxdt_nuc_start(j, k))
         end do
      end do
      call eval_equ(s, nvar, err)
      call emit_int(cid, 'out', 'eval_equ_ierr', err)
      call emit_real(cid, 'out', 'dlnE_dxa_4_0', 'val', s%dlnE_dxa_for_partials(1, 4))
      do k = 1, nz
         call emit_real(cid, 'out', idx_name('equ_lnd_', k - 1), 'val', s%equ(s%i_dlnd_dt, k))
      end do

      ! Outer BCs: momentum (v), compression, fixed_vsurf
      deallocate(s%equ1, eq_lblk, eq_dblk, eq_ublk)
      call starlib_free(id, err)
      call emit_surface_bc_and_riemann_cases()

   end subroutine emit_vars_mlt_hydro_cases

   subroutine emit_surface_bc_and_riemann_cases()
      integer :: id_z, id, k, nz, err, nvar
      type(star_info), pointer :: s_z, s
      real(dp), allocatable, target :: eq_lblk(:), eq_dblk(:), eq_ublk(:)
      type(auto_diff_real_star_order1) :: p_surf_ad, hse_grav_ad, hse_area_ad
      character(len=32) :: cid

      call init_bare_star(id_z, s_z, 'basic.net')
      call star_load_zams(id_z, err)
      if (err /= 0) stop 'star_load_zams failed in emit_surface_bc'
      call downsample_zams_to(id_z, s_z, 6, id, s)
      call starlib_free(id_z, err)
      nz = s%nz

      ! Add v_flag and test momentum, compression, fixed_vsurf + work/energy/riemann
      call star_set_v_flag(id, .true., err)
      s%do_burn = .false.
      s%do_mix = .false.
      do k = 1, nz
         s%v(k) = -1.0d4 * dble(k)
         s%xh(s%i_v, k) = s%v(k)
         s%v_start(k) = s%v(k) * 0.95d0
         s%xh_start(s%i_v, k) = s%v_start(k)
         s%dxh_lnd(k) = 1.0d-3 * dble(k)
         s%csound_start(k) = 1.0d7
      end do
      call set_vars(s, s%dt, err)
      call init_start_state(s)
      do k = 1, nz
         s%u_start(k) = s%u(k) * 0.95d0
         if (s%u_flag .and. s%i_u /= 0) s%xh_start(s%i_u, k) = s%u_start(k)
      end do
      nvar = s%nvar_total
      allocate(s%equ1(nvar * nz), eq_lblk(nvar * nvar * nz), eq_dblk(nvar * nvar * nz), eq_ublk(nvar * nvar * nz))
      s%equ(1:nvar, 1:nz) => s%equ1(1:nvar * nz)
      s%lblk(1:nvar, 1:nvar, 1:nz) => eq_lblk(1:nvar * nvar * nz)
      s%dblk(1:nvar, 1:nvar, 1:nz) => eq_dblk(1:nvar * nvar * nz)
      s%ublk(1:nvar, 1:nvar, 1:nz) => eq_ublk(1:nvar * nvar * nz)
      s%x_scale = 1d0

      cid = 'hydro_bcs_and_work'
      call emit_star_inputs(cid, s)
      do k = 1, nz
         call emit_real(cid, 'in', idx_name('v_', k - 1), 'val', s%v(k))
         call emit_real(cid, 'in', idx_name('v_start_', k - 1), 'val', s%v_start(k))
         call emit_real(cid, 'in', idx_name('dxh_lnd_', k - 1), 'val', s%dxh_lnd(k))
         call emit_real(cid, 'in', idx_name('csound_', k - 1), 'val', s%csound(k))
         call emit_real(cid, 'in', idx_name('energy_', k - 1), 'val', s%energy(k))
         call emit_real(cid, 'in', idx_name('energy_start_', k - 1), 'val', s%energy_start(k))
      end do

      s%eps_grav_form_for_energy_eqn = .false.
      s%equ1 = 0d0
      call do1_energy_eqn(s, 3, .false., nvar, err)
      if (err /= 0) stop 'do1_energy_eqn failed'
      call emit_real(cid, 'out', 'dwork_en_k3', 'val', s%equ(s%i_dlnE_dt, 3))
      s%using_velocity_time_centering = .true.
      s%use_P_d_1_div_rho_form_of_work_when_time_centering_velocity = .true.
      s%equ1 = 0d0
      call do1_energy_eqn(s, 3, .false., nvar, err)
      if (err /= 0) stop 'do1_energy_eqn pdv failed'
      call emit_real(cid, 'out', 'dwork_pdv_k3', 'val', s%equ(s%i_dlnE_dt, 3))
      s%using_velocity_time_centering = .false.
      s%use_P_d_1_div_rho_form_of_work_when_time_centering_velocity = .false.
      s%use_dPrad_dm_form_of_T_gradient_eqn = .true.
      call do1_alt_dlnT_dm_eqn(s, 3, nvar, err)
      if (err /= 0) stop 'do1_alt_dlnT_dm_eqn failed'
      call emit_real(cid, 'out', 'alt_dlnt_k3', 'val', s%equ(s%i_equL, 3))
      s%use_dPrad_dm_form_of_T_gradient_eqn = .false.
      call expected_HSE_grav_term(s, 3, hse_grav_ad, hse_area_ad, err)
      call emit_ad24_mapped(cid, 'hse_grav_k3', hse_grav_ad)
      call do1_momentum_eqn(s, 3, nvar, err)
      call emit_real(cid, 'out', 'mom_k3', 'val', s%equ(s%i_dv_dt, 3))
      p_surf_ad = wrap_Peos_00(s, 1)
      call do_surf_momentum_eqn(s, p_surf_ad, nvar, err)
      call emit_real(cid, 'out', 'surf_mom_k1', 'val', s%equ(s%i_dv_dt, 1))

      ! Test set_momentum_BC, set_compression_BC, set_fixed_vsurf_outer_BC via eval_equ
      s%use_momentum_outer_BC = .true.
      call eval_equ(s, nvar, err)
      call emit_real(cid, 'out', 'bc_mom_v', 'val', s%equ(s%i_dv_dt, 1))
      s%use_momentum_outer_BC = .false.

      s%use_compression_outer_BC = .true.
      call eval_equ(s, nvar, err)
      call emit_real(cid, 'out', 'bc_comp', 'val', s%equ(s%i_dv_dt, 1))
      s%use_compression_outer_BC = .false.

      s%use_fixed_vsurf_outer_BC = .true.
      s%fixed_vsurf = -5.0d3
      call eval_equ(s, nvar, err)
      call emit_real(cid, 'out', 'bc_vsurf', 'val', s%equ(s%i_dv_dt, 1))
      s%use_fixed_vsurf_outer_BC = .false.

      ! Riemann u_flag case
      deallocate(s%equ1, eq_lblk, eq_dblk, eq_ublk)
      call star_set_v_flag(id, .false., err)
      call star_set_u_flag(id, .true., err)
      do k = 1, nz
         s%u(k) = -1.0d4 * dble(k)
         s%xh(s%i_u, k) = s%u(k)
         s%u_start(k) = s%u(k) * 0.95d0
         s%xh_start(s%i_u, k) = s%u_start(k)
      end do
      call set_vars(s, s%dt, err)
      call init_start_state(s)
      do k = 1, nz
         s%u_start(k) = s%u(k) * 0.95d0
         if (s%u_flag .and. s%i_u /= 0) s%xh_start(s%i_u, k) = s%u_start(k)
      end do
      nvar = s%nvar_total
      allocate(s%equ1(nvar * nz), eq_lblk(nvar * nvar * nz), eq_dblk(nvar * nvar * nz), eq_ublk(nvar * nvar * nz))
      s%equ(1:nvar, 1:nz) => s%equ1(1:nvar * nz)
      s%lblk(1:nvar, 1:nvar, 1:nz) => eq_lblk(1:nvar * nvar * nz)
      s%dblk(1:nvar, 1:nvar, 1:nz) => eq_dblk(1:nvar * nvar * nz)
      s%ublk(1:nvar, 1:nvar, 1:nz) => eq_ublk(1:nvar * nvar * nz)
      s%x_scale = 1d0
      s%use_momentum_outer_BC = .true.
      call eval_equ(s, nvar, err)
      call emit_real(cid, 'out', 'bc_mom_u', 'val', s%equ(s%i_du_dt, 1))
      call do1_Riemann_momentum_eqn(s, 3, nvar, err)
      call emit_real(cid, 'out', 'riemann_k3', 'val', s%equ(s%i_du_dt, 3))
      call do_surf_Riemann_dudt_eqn(s, wrap_Peos_00(s, 1), nvar, err)
      call emit_real(cid, 'out', 'riemann_k1', 'val', s%equ(s%i_du_dt, 1))
      deallocate(s%equ1, eq_lblk, eq_dblk, eq_ublk)
      call starlib_free(id, err)
   end subroutine emit_surface_bc_and_riemann_cases

   ! =======================================================================
   ! Group F: star_bcyclic + solver_support + star_solver::solver
   ! =======================================================================
   subroutine emit_bcyclic_and_solver_cases()
      integer :: id_z, id, k, j, nz, nvar, err, neq, iter, force_res, max_k, max_j
      type(star_info), pointer :: s_z, s
      real(dp), allocatable, target :: b_buf(:), b1(:), eq_lblk(:), eq_dblk(:), eq_ublk(:)
      real(dp), pointer :: B_ptr(:,:)
      real(dp) :: max_corr, corr_norm, eq_norm, eq_max, corr_fac
      logical :: conv_fail
      character(len=64) :: cid

      call init_bare_star(id_z, s_z, 'basic.net')
      call star_load_zams(id_z, err)
      if (err /= 0) stop 'star_load_zams failed in emit_solver'
      call downsample_zams_to(id_z, s_z, 8, id, s)
      call starlib_free(id_z, err)
      nz = s%nz

      ! 1. solver_support: Bdomain (with rsp2_flag + rti_flag clipping), force_another_iteration,
      !    set_xscale_info, eval_equations (solver_iter=1 -> set_solver_vars -> set_vars_for_solver),
      !    sizeB, sizequ, inspectB
      s%RSP2_nz = nz
      s%RSP2_remesh_when_load = .false.
      s%have_mlt_vc = .true.
      call star_set_RSP2_flag(id, .true., err)
      call star_set_RTI_flag(id, .true., err)
      s%alt_scale_height_flag = .false.
      s%mixing_length_alpha = 1.5d0
      s%RSP_alfap = 0.0d0
      s%RSP_alfas = 1.0d0
      s%RSP_alfac = 1.0d0
      s%RSP_alfam = 1.0d0
      s%RSP_alfat = 1.0d0
      s%RSP_alfad = 1.0d0
      s%RSP2_alfap = 0.0d0
      s%RSP2_alfam = 1.0d0
      s%RSP2_alfat = 1.0d0
      s%RSP2_alfad = 1.0d0
      s%RSP2_nz_div_IBOTOM = 4
      s%dedt_eqn_r_scale = -1.0d0
      s%RSP2_use_L_eqn_at_surface = .true.
      s%RSP2_assume_HSE = .false.
      s%do_burn = .true.
      s%do_mix = .false.
      s%scale_max_correction_for_negative_surf_lum = .true.
      s%max_frac_for_negative_surf_lum = 0.5d0
      s%do_solver_damping_for_neg_xa = .true.
      do k = 1, nz
         s%w(k) = 1.0d4
         s%xh(s%i_w, k) = s%w(k)
         s%xh_start(s%i_w, k) = s%w(k)
         s%alpha_RTI(k) = 0.2d0
         s%xh(s%i_alpha_RTI, k) = s%alpha_RTI(k)
         s%xh_start(s%i_alpha_RTI, k) = s%alpha_RTI(k)
         s%Hp_face(k) = s%scale_height(k)
         s%xh(s%i_Hp, k) = s%Hp_face(k)
         s%xh_start(s%i_Hp, k) = s%Hp_face(k)
      end do
      call set_vars(s, s%dt, err)
      call init_start_state(s)
      nvar = s%nvar_total
      neq = nvar * nz
      allocate(s%equ1(neq), eq_lblk(nvar * neq), eq_dblk(nvar * neq), eq_ublk(nvar * neq), b1(neq))
      s%equ(1:nvar, 1:nz) => s%equ1(1:neq)
      s%lblk(1:nvar, 1:nvar, 1:nz) => eq_lblk(1:nvar * neq)
      s%dblk(1:nvar, 1:nvar, 1:nz) => eq_dblk(1:nvar * neq)
      s%ublk(1:nvar, 1:nvar, 1:nz) => eq_ublk(1:nvar * neq)
      B_ptr(1:nvar, 1:nz) => b1(1:neq)

      cid = 'solver_support_suite'
      call emit_star_inputs(cid, s)
      call emit_int(cid, 'in', 'nvar', nvar)
      call set_xscale_info(s, nvar, err)
      do k = 1, nz
         do j = 1, nvar
            call emit_real(cid, 'out', idx_name('xscale_', (k - 1) * nvar + j - 1), 'val', s%x_scale(j, k))
         end do
      end do

      s%solver_iter = 1
      s%solver_dx = 0d0
      s%solver_dx(1, 3) = 1.0d-4
      call eval_equations(s, nvar, err)
      call emit_int(cid, 'out', 'eval_eq_ierr', err)
      call sizequ(s, nvar, eq_norm, eq_max, max_k, max_j, err)
      do k = 1, nz
         do j = 1, 8
            call emit_real(cid, 'out', idx_name('equ_', (k - 1) * 8 + j - 1), 'val', s%equ(j, k))
         end do
      end do
      call emit_real(cid, 'out', 'sizequ_norm', 'val', eq_norm)
      call emit_real(cid, 'out', 'sizequ_max', 'val', eq_max)
      call emit_int(cid, 'out', 'sizequ_kmax', max_k)
      call emit_int(cid, 'out', 'sizequ_jmax', max_j)

      b1 = 0d0
      B_ptr(s%i_w, 2) = -2.0d0 * s%xh_start(s%i_w, 2) / max(s%x_scale(s%i_w, 2), 1d0)
      B_ptr(s%i_alpha_RTI, 2) = -2.0d0 * s%xh_start(s%i_alpha_RTI, 2) / max(s%x_scale(s%i_alpha_RTI, 2), 1d0)
      B_ptr(s%i_lum, 1) = -2.0d0 * s%xh_start(s%i_lum, 1) / max(s%x_scale(s%i_lum, 1), 1d0)
      corr_fac = 1.0d0
      call Bdomain(s, nvar, B_ptr, corr_fac, err)
      call emit_real(cid, 'out', 'bdomain_corr_fac', 'val', corr_fac)
      call emit_real(cid, 'out', 'bdomain_w_clip', 'val', B_ptr(s%i_w, 2))
      call emit_real(cid, 'out', 'bdomain_arti_clip', 'val', B_ptr(s%i_alpha_RTI, 2))
      call sizeB(s, nvar, B_ptr, max_corr, corr_norm, max_k, max_j, err)
      call emit_real(cid, 'out', 'sizeB_max', 'val', max_corr)
      call emit_real(cid, 'out', 'sizeB_norm', 'val', corr_norm)
      call emit_int(cid, 'out', 'sizeB_kmax', max_k)
      call emit_int(cid, 'out', 'sizeB_jmax', max_j)
      call inspectB(s, nvar, B_ptr, err)
      call emit_int(cid, 'out', 'inspectB_ierr', err)

      ! force_another_iteration
      s%k_below_just_added = 3
      s%num_surf_revisions = 0
      s%max_num_surf_revisions = 3
      s%surf_lnS = s%lnS(1) + 0.5d0
      s%max_abs_rel_change_surf_lnS = 1.0d-4
      force_res = force_another_iteration(s, 1, 3)
      call emit_int(cid, 'out', 'force_iter_min', force_res)
      force_res = force_another_iteration(s, 3, 2)
      call emit_int(cid, 'out', 'force_iter_surf', force_res)

      deallocate(s%equ1, eq_lblk, eq_dblk, eq_ublk, b1)
      call starlib_free(id, err)

      ! 2. star_solver::solver cases (converging + fail-give-up)
      call emit_full_solver_case('star_solver_converge_exact', .false., 30)
      call emit_full_solver_case('star_solver_converge_lu', .false., 15)
      call emit_full_solver_case('star_solver_converge_dgesvx', .true., 15)
      call emit_full_solver_case('star_solver_fail_max_tries', .false., 1)
   end subroutine emit_bcyclic_and_solver_cases

   subroutine emit_full_solver_case(cid, use_dgesvx, max_tries)
      character(len=*), intent(in) :: cid
      logical, intent(in) :: use_dgesvx
      integer, intent(in) :: max_tries
      integer :: id_z, id, k, j, nz, nvar, err, neq
      type(star_info), pointer :: s_z, s
      logical :: conv_fail
      real(dp), allocatable, target :: eq_lblk(:), eq_dblk(:), eq_ublk(:)

      call init_bare_star(id_z, s_z, 'basic.net')
      call star_load_zams(id_z, err)
      if (err /= 0) stop 'star_load_zams failed in emit_full_solver_case'
      call downsample_zams_to(id_z, s_z, merge(48, 8, max_tries > 1), id, s)
      call starlib_free(id_z, err)

      nz = s%nz
      s%model_number = 1
      s%do_burn = .true.
      s%do_mix = .false.
      s%scale_max_correction_for_negative_surf_lum = .true.
      s%max_frac_for_negative_surf_lum = 0.5d0
      s%corr_coeff_limit = 1.0d-6
      s%use_DGESVX_in_bcyclic = use_dgesvx
      s%use_equilibration_in_DGESVX = use_dgesvx
      s%report_min_rcond_from_DGESXV = use_dgesvx
      s%solver_itermin = 1
      s%solver_max_tries_before_reject = max_tries
      s%max_tries1 = max_tries
      s%gold_tol_residual_norm1 = merge(1d-1, 1d-4, max_tries == 30)
      s%gold_tol_max_residual1 = merge(1d0, 1d-2, max_tries == 30)
      s%tol_residual_norm1 = merge(1d-1, 1d-4, max_tries == 30)
      s%tol_max_residual1 = merge(1d0, 1d-2, max_tries == 30)
      nvar = s%nvar_total
      neq = nvar * nz
      if (allocated(s%equ1)) deallocate(s%equ1)
      allocate(s%equ1(neq), eq_lblk(nvar * neq), eq_dblk(nvar * neq), eq_ublk(nvar * neq))
      s%equ(1:nvar, 1:nz) => s%equ1(1:neq)
      s%lblk(1:nvar, 1:nvar, 1:nz) => eq_lblk(1:nvar * neq)
      s%dblk(1:nvar, 1:nvar, 1:nz) => eq_dblk(1:nvar * neq)
      s%ublk(1:nvar, 1:nvar, 1:nz) => eq_ublk(1:nvar * neq)
      ! For converging cases (max_tries > 1), pre-relax 1 step onto the
      ! discrete Henyey fixed point so conv_fail == .false. cleanly;
      ! keep fail_max_tries failing with large perturbation and max_tries = 1.
      if (max_tries > 1) then
         s%dt = 1.0d2 * secyer
         s%solver_max_tries_before_reject = 80
         s%max_tries1 = 80
         s%gold_tol_residual_norm1 = 1.0d-4
         s%gold_tol_max_residual1 = 1.0d-2
         s%tol_residual_norm1 = 1.0d-4
         s%tol_max_residual1 = 1.0d-2
         s%solver_call_number = 1
         s%doing_solver_iterations = .true.
         s%solver_dx(1:s%nvar_hydro, 1:nz) = s%xh(1:s%nvar_hydro, 1:nz) - s%xh_start(1:s%nvar_hydro, 1:nz)
         s%xa_sub_xa_start(1:s%species, 1:nz) = s%xa(1:s%species, 1:nz) - s%xa_start(1:s%species, 1:nz)
         s%solver_dx(s%nvar_hydro+1:nvar, 1:nz) = s%xa_sub_xa_start(1:s%species, 1:nz)
         call solver(s, nvar, .false., 0, 1.0d-3, 1.0d-4, conv_fail, err)
         s%doing_solver_iterations = .false.
         write(*, '(A,A,A,L1,A,I0,A,I0,A,A)') 'Pre-relax1 ', trim(cid), ' conv_fail=', conv_fail, &
            ' iter=', s%solver_iter, ' err=', err, ' msg=', trim(s%retry_message)
         if (.not. conv_fail .and. err == 0) then
            s%xh(1:s%nvar_hydro, 1:nz) = s%xh_start(1:s%nvar_hydro, 1:nz) + s%solver_dx(1:s%nvar_hydro, 1:nz)
            call unpack_xh(s, err)
         end if
         call set_vars(s, s%dt, err)
         call init_start_state(s)
         s%solver_max_tries_before_reject = max_tries
         s%max_tries1 = max_tries
         s%gold_tol_residual_norm1 = merge(1d-1, 1d-4, max_tries == 30)
         s%gold_tol_max_residual1 = merge(1d0, 1d-2, max_tries == 30)
         s%tol_residual_norm1 = s%gold_tol_residual_norm1
         s%tol_max_residual1 = s%gold_tol_max_residual1
      end if
      ! Slight perturbation from equilibrium so Newton takes >= 1 step
      if (max_tries == 30) then
         s%lnd(3) = s%lnd(3) + 1.0d-6
         s%xh(s%i_lnd, 3) = s%lnd(3)
      else
         do k = 1, nz
            s%lnd(k) = s%lnd(k) + merge(1.0d-1, 1.0d-4, max_tries == 1)
            s%lnT(k) = s%lnT(k) - merge(5.0d-2, 5.0d-5, max_tries == 1)
            s%xh(s%i_lnd, k) = s%lnd(k)
            s%xh(s%i_lnT, k) = s%lnT(k)
         end do
      end if
      call unpack_xh(s, err)

      call emit_star_inputs(cid, s)
      do k = 1, nz
         call emit_real(cid, 'in', idx_name('lnd_start_', k - 1), 'val', s%lnd_start(k))
         call emit_real(cid, 'in', idx_name('lnT_start_', k - 1), 'val', s%lnT_start(k))
         call emit_real(cid, 'in', idx_name('lnR_start_', k - 1), 'val', s%lnR_start(k))
         call emit_real(cid, 'in', idx_name('L_start_', k - 1), 'val', s%L_start(k))
         call emit_real(cid, 'in', idx_name('energy_start_', k - 1), 'val', s%energy_start(k))
         call emit_real(cid, 'in', idx_name('lnS_start_', k - 1), 'val', s%lnS_start(k))
         call emit_real(cid, 'in', idx_name('peos_start_', k - 1), 'val', s%Peos_start(k))
         call emit_real(cid, 'in', idx_name('lnpeos_start_', k - 1), 'val', s%lnPeos_start(k))
         call emit_real(cid, 'in', idx_name('lnpgas_start_', k - 1), 'val', s%lnPgas_start(k))
         call emit_real(cid, 'in', idx_name('eps_nuc_start_', k - 1), 'val', s%eps_nuc_start(k))
         call emit_real(cid, 'in', idx_name('non_nuc_neu_start_', k - 1), 'val', s%non_nuc_neu_start(k))
         call emit_real(cid, 'in', idx_name('opacity_start_', k - 1), 'val', s%opacity_start(k))
         do j = 1, s%species
            call emit_real(cid, 'in', idx_name('xa_start_', (k - 1) * s%species + j - 1), 'val', s%xa_start(j, k))
            call emit_real(cid, 'in', idx_name('dxdt_start_', (k - 1) * s%species + j - 1), 'val', s%dxdt_nuc_start(j, k))
         end do
      end do
      call emit_bool(cid, 'in', 'use_dgesvx', use_dgesvx)
      call emit_int(cid, 'in', 'max_tries', max_tries)

      s%solver_call_number = 1
      s%report_solver_progress = .false.
      s%doing_solver_iterations = .true.
      s%solver_dx(1:s%nvar_hydro, 1:nz) = s%xh(1:s%nvar_hydro, 1:nz) - s%xh_start(1:s%nvar_hydro, 1:nz)
      s%xa_sub_xa_start(1:s%species, 1:nz) = s%xa(1:s%species, 1:nz) - s%xa_start(1:s%species, 1:nz)
      s%solver_dx(s%nvar_hydro+1:nvar, 1:nz) = s%xa_sub_xa_start(1:s%species, 1:nz)
      call solver(s, nvar, .false., 0, 1.0d-3, 1.0d-4, conv_fail, err)
      s%doing_solver_iterations = .false.
      if (.not. conv_fail .and. err == 0) then
         s%xh(1:s%nvar_hydro, 1:nz) = s%xh_start(1:s%nvar_hydro, 1:nz) + s%solver_dx(1:s%nvar_hydro, 1:nz)
      end if
      write(*, '(A,A,A,L1,A,I0,A,I0,A,A)') 'Post-solve ', trim(cid), ' conv_fail=', conv_fail, &
         ' iter=', s%solver_iter, ' err=', err, ' msg=', trim(s%retry_message)
      call emit_int(cid, 'out', 'ierr', err)
      call emit_bool(cid, 'out', 'conv_fail', conv_fail)
      call emit_int(cid, 'out', 'solver_iter', s%solver_iter)
      do k = 1, nz
         call emit_real(cid, 'out', idx_name('lnd_', k - 1), 'val', s%lnd(k))
         call emit_real(cid, 'out', idx_name('lnT_', k - 1), 'val', s%lnT(k))
         call emit_real(cid, 'out', idx_name('lnR_', k - 1), 'val', s%lnR(k))
         call emit_real(cid, 'out', idx_name('L_', k - 1), 'val', s%L(k))
         call emit_real(cid, 'out', idx_name('xa0_', k - 1), 'val', s%xa(1, k))
      end do

      deallocate(s%equ1, eq_lblk, eq_dblk, eq_ublk)
      call clear_storage(s)
      call starlib_free(id, err)
   end subroutine emit_full_solver_case

end program gen_star_solver_r2_oracles
